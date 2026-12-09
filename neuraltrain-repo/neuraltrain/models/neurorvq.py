# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Neuraltrain wrapper for NeuroRVQ (Barmpas et al., 2025)."""

import logging
import typing as tp

import torch
import torch.nn as nn

from neuraltrain.models.base import BaseBrainDecodeModel, RequiredBuildField
from neuraltrain.models.common import resolve_with_anode_fallback

logger = logging.getLogger(__name__)


def _resolve_channels(
    ch_names: list[str],
    channel_mapping: dict[str, str] | None = None,
) -> tuple[list[int], list[str]]:
    """Indices of the *ch_names* NeuroRVQ keeps, and their NeuroRVQ names.

    Per channel: ``channel_mapping`` (explicit override), else a
    case-insensitive match against ``NEURORVQ_CHANNELS``, else the anode of a
    bipolar name.  Channels resolving to no slot, or to a slot an earlier
    channel already took, are dropped.
    """
    # absent from braindecode <= 1.8.1, so not imported at module level
    from braindecode.models.neurorvq import NEURORVQ_CHANNELS

    def lookup(name: str) -> str | None:
        return name.lower() if name.lower() in NEURORVQ_CHANNELS else None

    indices: list[int] = []
    names: list[str] = []
    dropped: list[str] = []
    for i, name in enumerate(ch_names):
        if channel_mapping and name in channel_mapping:
            resolved = lookup(channel_mapping[name])
        else:
            resolved, _ = resolve_with_anode_fallback(name, lookup)
        if resolved is None or resolved in names:
            dropped.append(name)
            continue
        indices.append(i)
        names.append(resolved)

    if not names:
        raise ValueError(
            f"None of the {len(ch_names)} channel(s) {ch_names} resolve to a "
            "NeuroRVQ pretrained slot (NEURORVQ_CHANNELS). Consider adding a "
            "`channel_mapping`."
        )
    if dropped:
        logger.warning(
            "Dropping %d channel(s) with no free NeuroRVQ pretrained slot: %s",
            len(dropped),
            dropped,
        )
    return indices, names


class _NeuroRVQWrapper(nn.Module):
    """Slices the input to the resolved channels and, when *encoder_only*,
    returns the encoder tokens ``(B, n_tokens, n_scales * embed_dim)``.

    braindecode's EEG head flattens every token through a ``LayerNorm``
    (``fc_norm``) sized to the build-time montage and window, then a linear
    layer; encoder-only mode replaces ``final_layer`` with ``nn.Identity`` so
    the downstream wrapper can pool the tokens, and ``fc_norm`` too unless
    *keep_fc_norm*.  The reference head normalizes the flattened tokens first
    (frozen backbone included): without it, the tokens are ~0.01 per value.
    """

    channel_indices: torch.Tensor | None

    def __init__(
        self,
        model: nn.Module,
        channel_indices: list[int] | None = None,
        encoder_only: bool = False,
        keep_fc_norm: bool = False,
    ) -> None:
        super().__init__()
        if encoder_only:
            if not keep_fc_norm:
                model.fc_norm = nn.Identity()
            model.final_layer = nn.Identity()
        self.model = model
        self.encoder_only = encoder_only
        # NeuroRVQ concatenates its 4 temporal scales per token
        self.token_dim: int = 4 * model.embed_dim  # type: ignore[operator,assignment]
        self.register_buffer(
            "channel_indices",
            None if channel_indices is None else torch.tensor(channel_indices),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.channel_indices is not None:
            x = x[:, self.channel_indices]
        out = self.model(x)
        if self.encoder_only:
            out = out.reshape(x.shape[0], -1, self.token_dim)
        return out


class NtNeuroRVQ(BaseBrainDecodeModel):
    """Config for the braindecode NeuroRVQ model.

    Extends :class:`BaseBrainDecodeModel` with:

    1. **Channel handling** -- channels are matched by name to
       ``NEURORVQ_CHANNELS`` (see :func:`_resolve_channels`) and the others
       are dropped.
    2. **Encoder-only output** -- when ``n_outputs`` is ``None``, returns the
       per-token features instead of the shape-specific head input (see
       :class:`_NeuroRVQWrapper`).

    The pretrained weights are released under CC BY-NC 4.0.

    Parameters
    ----------
    channel_mapping : dict or None
        Explicit mapping from dataset channel names to NeuroRVQ channel names.
        Useful for EEG systems with known correspondences (e.g. Geodesic
        E-number to 10-10).
    keep_fc_norm : bool
        In encoder-only mode, keep the head's ``LayerNorm`` over the flattened
        tokens (see :class:`_NeuroRVQWrapper`), as the reference fine-tuning
        does.  Off by default so existing configs keep their uids.
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.NeuroRVQ"
    required_fields: tp.ClassVar[list[RequiredBuildField]] = ["ch_names", "n_times"]
    channel_mapping: dict[str, str] | None = None
    keep_fc_norm: bool = False

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        chs_info: list[dict[str, tp.Any]] | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        encoder_only = n_outputs is None
        build_kwargs: dict[str, tp.Any] = {
            "n_chans": n_spatial_locations,
            "n_times": n_temporal_samples,
            # final_layer is replaced in the encoder-only case
            "n_outputs": 1 if encoder_only else n_outputs,
        }
        channel_indices: list[int] | None = None
        if chs_info is not None:
            channel_indices, names = _resolve_channels(
                [ch["ch_name"] for ch in chs_info], self.channel_mapping
            )
            build_kwargs["n_chans"] = len(names)
            build_kwargs["channel_names"] = names
            if channel_indices == list(range(n_spatial_locations)):
                channel_indices = None

        model = self._construct(**build_kwargs)
        return _NeuroRVQWrapper(model, channel_indices, encoder_only, self.keep_fc_norm)
