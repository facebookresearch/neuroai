# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Neuraltrain wrapper for REVE (El Ouahidi et al., NeurIPS 2025)."""

import logging
import typing as tp

import torch
import torch.nn as nn

from .base import BaseBrainDecodeModel, RequiredBuildField
from .common import (
    INVALID_POS_VALUE,
    parse_bipolar_name,
    remap_chs_info,
    resolve_with_anode_fallback,
)

logger = logging.getLogger(__name__)


class _ReveWrapper(nn.Module):
    """Thin wrapper around REVE for channel handling and encoder-only output.

    Combines three adaptations in a single module:

    * **Channel subsetting** -- when *channel_indices* is not ``None``, the EEG
      tensor and the channel positions are sliced along the channel dimension
      before forwarding to REVE.  No-op when ``None``.
    * **Channel positions** -- when the build named every channel,
      *bank_positions* wins: those are the coordinates REVE was pretrained
      with, and using them keeps a result independent of how the montage was
      digitized.  Otherwise the batch's ``channel_positions`` become REVE's
      ``pos``; they must be in the bank's frame (standard_1005's native frame,
      ``coord_frame: mni`` in REVE's configs), each moved to its nearest
      *snap_bank* entry when one is given, and channels the montage could
      not place (they arrive as ``INVALID_POS_VALUE``) are dropped.  A bank only lines up with the montage it was built from, so
      an instance that must span montages of the same width should be built
      without ``chs_info``.  In training mode the positions get the authors'
      Gaussian jitter (2.5 mm, one draw per batch).
    * **Encoder-only output** -- when *encoder_only* is ``True``, the
      forward call passes ``return_output=True`` to REVE and returns the
      final transformer layer output (index ``-1``), bypassing REVE's
      ``final_layer``.  When ``False``, forwards normally.
    """

    channel_indices: torch.Tensor | None
    bank_positions: torch.Tensor | None
    snap_bank: torch.Tensor | None

    def __init__(
        self,
        model: nn.Module,
        channel_indices: list[int] | None = None,
        encoder_only: bool = False,
        bank_positions: torch.Tensor | None = None,
        snap_bank: torch.Tensor | None = None,
    ):
        super().__init__()
        self.model = model
        self.encoder_only = encoder_only
        self.register_buffer("bank_positions", bank_positions)
        self.register_buffer("snap_bank", snap_bank, persistent=False)
        if channel_indices is not None:
            self.register_buffer(
                "channel_indices",
                torch.tensor(channel_indices, dtype=torch.long),
            )
        else:
            self.register_buffer("channel_indices", None)

    def forward(
        self,
        eeg: torch.Tensor,
        channel_positions: torch.Tensor | None = None,
        **kwargs: tp.Any,
    ) -> torch.Tensor:
        if self.channel_indices is not None:
            eeg = eeg[:, self.channel_indices]
            if channel_positions is not None:
                channel_positions = channel_positions[:, self.channel_indices]
        bank = self.bank_positions
        if bank is not None and eeg.shape[1] == bank.shape[0]:
            channel_positions = bank.to(eeg).expand(eeg.shape[0], -1, -1)
        elif channel_positions is not None:
            unplaced = (channel_positions == INVALID_POS_VALUE).all(dim=-1)
            keep = ~unplaced.any(dim=0)
            eeg, channel_positions = eeg[:, keep], channel_positions[:, keep]
            if self.snap_bank is not None:  # each sensor at its nearest entry
                snap = self.snap_bank.to(channel_positions)
                nearest = torch.cdist(channel_positions, snap.expand(len(eeg), -1, -1))
                channel_positions = snap[nearest.argmin(dim=-1)]
        if self.training and channel_positions is not None:  # authors' noise_ratio
            channel_positions = channel_positions + 0.0025 * torch.randn_like(
                channel_positions[:1]
            )
        if self.encoder_only:
            return self.model(eeg, pos=channel_positions, return_output=True, **kwargs)[
                -1
            ]
        return self.model(eeg, pos=channel_positions, **kwargs)


class NtReve(BaseBrainDecodeModel):
    """Config for the braindecode REVE model.

    Extends :class:`BaseBrainDecodeModel` with:

    1. **Channel handling** -- channels are placed by name in REVE's position
       bank (case-insensitively, after ``channel_mapping``; a bipolar name at
       its electrodes' midpoint, or its anode when only that one is known)
       and the others are dropped.  A montage the
       bank names less than three quarters of, or one the build was not given,
       is placed by the batch's ``channel_positions`` (in the bank's frame)
       instead, so one instance serves montages it was not built for.
    2. **Pretrained loading** -- forwards ``n_times`` on the pretrained path,
       since REVE needs it to size its ``final_layer``.
    3. **Encoder-only output** -- when ``n_outputs`` is ``None``, returns the
       final transformer layer output, bypassing ``final_layer``.

    Parameters
    ----------
    channel_mapping : dict or None
        Explicit mapping from dataset channel names to REVE position-bank
        names.  Useful for EEG systems whose naming convention is absent
        from the bank (e.g. Neuromag ``"EEG 005"`` or a numbered cap's
        ``"2"``).
    snap_to_bank : bool
        Move each channel the batch places to its nearest bank entry (MEG
        sensors at REVE's electrode positions, per recording).
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.REVE"
    required_fields: tp.ClassVar[list[RequiredBuildField]] = ["ch_names", "n_times"]
    channel_mapping: dict[str, str] | None = None
    snap_to_bank: bool = False

    @staticmethod
    def _bank_lookup(bank: tp.Any) -> tp.Callable[[str], torch.Tensor | None]:
        """Build a case-insensitive position lookup into *bank*.

        REVE's bank mixes casings (``Fp1``, ``AFz``) and duplicates only some of
        them in upper case, so an exact-match lookup drops channels that arrive
        in all caps.  Case variants share coordinates, so folding case cannot
        select a wrong position.  A bipolar name whose two electrodes are known
        resolves to their midpoint, unless it is referred to an ear or mastoid.
        Returns ``None`` for an unknown name.
        """
        by_upper = {name.upper(): name for name in bank.mapping}

        def lookup(name: str) -> torch.Tensor | None:
            canonical = by_upper.get(name.upper())
            if canonical is not None:
                return bank.embedding[bank.mapping[canonical]]
            pair = parse_bipolar_name(name)
            ends = [by_upper.get(n.upper()) for n in pair or ()]
            # a scalp pair at its midpoint (authors' position_utils); ear/mastoid refs: anode
            if (
                pair
                and pair[1].upper() not in {"M1", "M2", "A1", "A2"}
                and None not in ends
            ):
                return bank.embedding[[bank.mapping[n] for n in ends]].mean(0)
            return None

        return lookup

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        chs_info: list[dict[str, tp.Any]] | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        if chs_info is not None:
            chs_info = remap_chs_info(chs_info, self.channel_mapping)

        # Spatial size the model receives (already the adapter target when a
        # channel adapter is present).  Reduced below if some channels cannot
        # be resolved.
        n_chans = n_spatial_locations

        channel_indices: list[int] | None = None
        bank_positions: torch.Tensor | None = None
        n_derived = 0
        exact_bank_match = True  # REVE's own chs_info lookup is case-sensitive

        if chs_info is not None:
            from braindecode.models.reve import RevePositionBank

            bank = RevePositionBank()
            n_original = len(chs_info)
            lookup = self._bank_lookup(bank)

            valid_indices: list[int] = []
            valid_chs: list[dict[str, tp.Any]] = []
            positions: list[torch.Tensor] = []
            dropped: list[str] = []

            for i, ch in enumerate(chs_info):
                name = ch["ch_name"]
                position, used_anode = resolve_with_anode_fallback(name, lookup)
                if position is None:
                    dropped.append(name)
                    continue
                valid_indices.append(i)
                valid_chs.append(ch)
                positions.append(position)
                if used_anode:
                    n_derived += 1

            # names of another montage: 4D MEG A1-A248, EGI-256 E1-E256, numbered caps
            if 4 * len(valid_chs) < 3 * n_original:
                logger.warning(
                    "REVE's position bank names %d of %d channels: the batch's "
                    "channel_positions place all of them instead.",
                    len(valid_chs),
                    n_original,
                )
                chs_info = None
            else:
                if dropped:
                    logger.warning(
                        "Dropping %d channel(s) not resolvable from REVE position bank: %s",
                        len(dropped),
                        dropped,
                    )
                if n_derived:
                    logger.info(
                        "Mapped %d bipolar channel(s) to REVE via anode fallback.",
                        n_derived,
                    )

                if len(valid_chs) < n_original:
                    channel_indices = valid_indices
                    chs_info = valid_chs
                    n_chans = len(chs_info)

                logger.info(
                    "[REVE_CHANNELS] n_dataset=%d n_resolved=%d (n_derived=%d)",
                    n_original,
                    len(valid_chs),
                    n_derived,
                )

                bank_positions = torch.stack(positions)
                exact_bank_match = all(ch["ch_name"] in bank.mapping for ch in valid_chs)

        build_kwargs: dict[str, tp.Any] = {
            "n_chans": n_chans,
            "n_times": n_temporal_samples,
        }
        # crop an untiled window, as the reference REVE; 2.0's default warns
        if "on_non_divisible" not in self.kwargs:
            build_kwargs["on_non_divisible"] = "crop"
        if chs_info is not None and exact_bank_match:
            build_kwargs["chs_info"] = chs_info

        encoder_only = n_outputs is None

        if self.from_pretrained_name is not None:
            build_kwargs["n_outputs"] = n_outputs if n_outputs is not None else 2
        elif n_outputs is not None:
            build_kwargs["n_outputs"] = n_outputs

        model = self._construct(**build_kwargs)

        if bank_positions is not None and not exact_bank_match:
            model.default_pos = bank_positions

        snap_bank = None
        if self.snap_to_bank:
            from braindecode.models.reve import RevePositionBank

            snap_bank = RevePositionBank().embedding
        return _ReveWrapper(
            model, channel_indices, encoder_only, bank_positions, snap_bank
        )
