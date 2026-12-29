# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Neuraltrain wrapper for AXON (Jain et al., 2026)."""

import functools
import logging
import re
import typing as tp

import numpy as np
import torch
import torch.nn as nn

from .base import BaseBrainDecodeModel, RequiredBuildField
from .common import EAR_REFERENCES, parse_bipolar_name, remap_chs_info

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def _position_bank() -> dict[str, np.ndarray]:
    """Head-frame position (m) of each ``standard_1005`` and ``GSN-HydroCel-129`` name."""
    import mne  # optional: neuraltrain[models]
    from braindecode.util import resolve_montage_name

    bank: dict[str, np.ndarray] = {}
    for name in (resolve_montage_name("standard_1005"), "GSN-HydroCel-129"):
        montage = mne.channels.make_standard_montage(name)
        montage.apply_trans(mne.channels.compute_native_head_t(montage))
        for ch_name, position in montage.get_positions()["ch_pos"].items():
            bank.setdefault(ch_name, position)  # Cz: standard_1005's
    return bank


class _AxonWrapper(nn.Module):
    """AXON on the channels it could place; its token grid when *encoder_only*."""

    channel_indices: torch.Tensor | None

    def __init__(
        self, model: nn.Module, channel_indices: list[int] | None, encoder_only: bool
    ) -> None:
        super().__init__()
        self.model = model
        self.encoder_only = encoder_only
        if encoder_only:
            model.final_layer = nn.Identity()
        indices = None if channel_indices is None else torch.tensor(channel_indices)
        self.register_buffer("channel_indices", indices)

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        if self.channel_indices is not None:
            eeg = eeg[:, self.channel_indices]
        if self.encoder_only:
            return self.model.encode(eeg)  # type: ignore[operator]
        return self.model(eeg)


class NtAxon(BaseBrainDecodeModel):
    """Config for the braindecode AXON model, its electrodes placed by channel name.

    Each name, after ``channel_mapping``, takes its ``standard_1005`` or
    ``GSN-HydroCel-129`` position in the head frame, through
    :func:`braindecode.modules.channels.resolve_channel_positions` (case, ``EEG``
    prefix, ``-REF`` suffix, ``T3`` -> ``T7``, bipolar ``A-B`` at the midpoint, or at
    ``A`` when ``B`` is an ear or mastoid); the channels it cannot place are dropped.
    When ``n_outputs`` is ``None``, the model returns the token grid
    ``(batch, channels, patches, embed_dim)``.

    Parameters
    ----------
    channel_mapping : dict or None
        Renames from dataset channel names to montage names (e.g. Neuromag
        ``"EEG 005"``).
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.AXON"
    required_fields: tp.ClassVar[list[RequiredBuildField]] = ["ch_names", "n_times"]
    channel_mapping: dict[str, str] | None = None

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        chs_info: list[dict[str, tp.Any]] | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        from braindecode.modules.channels import resolve_channel_positions

        if chs_info is None:
            raise ValueError("NtAxon places electrodes by name: it needs channel names.")
        names = [ch["ch_name"] for ch in remap_chs_info(chs_info, self.channel_mapping)]
        # without the suffixes braindecode ignores: C3-M2-REF is C3-M2
        bare = [re.sub(r"(?i)-(ref|le|ar)$", "", name.strip()) for name in names]
        pairs = [parse_bipolar_name(name) for name in bare]
        sites = [
            pair[0] if pair and pair[1].upper() in EAR_REFERENCES else name
            for name, pair in zip(names, pairs)
        ]
        try:
            positions, kept = resolve_channel_positions(
                [{"ch_name": site} for site in sites],
                bank=_position_bank(),
                on_missing="drop",
            )
        except ValueError as err:
            err.add_note("NtAxon: add the montage's names to `channel_mapping`.")
            raise
        logger.info("[AXON_CHANNELS] n_dataset=%d n_resolved=%d", len(names), len(kept))
        model = self._construct(
            n_chans=len(kept),
            n_times=n_temporal_samples,
            chs_info=[
                {"ch_name": names[i], "loc": pos} for i, pos in zip(kept, positions)
            ],
            n_outputs=2 if n_outputs is None else n_outputs,  # the checkpoint has no head
        )
        channel_indices = None if len(kept) == len(names) else kept
        return _AxonWrapper(model, channel_indices, encoder_only=n_outputs is None)
