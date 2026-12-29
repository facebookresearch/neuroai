# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Neuraltrain wrapper for STEEGFormer (Yang et al., ICLR 2026)."""

import functools
import logging
import typing as tp

import torch
from torch import nn

from neuraltrain.models.base import BaseBrainDecodeModel, RequiredBuildField
from neuraltrain.models.common import remap_chs_info, resolve_with_anode_fallback

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def _vocab_slots() -> dict[str, int]:
    """Return the case-insensitive ``{ch_name: slot}`` map of the 145-slot vocabulary."""
    from braindecode.models import steegformer  # heavy; fetches the vocab from the Hub

    return {
        name.upper(): i for i, name in enumerate(steegformer.STEEGFORMER_CHANNEL_ORDER)
    }


class _SteegformerEncoderWrapper(nn.Module):
    """Select the vocabulary-resolved channels and return STEEGFormer's patch tokens.

    Output shape: ``(B, seq * n_kept_chans, embed_dim)``.
    """

    keep: torch.Tensor

    def __init__(self, model: nn.Module, keep: list[int]) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("keep", torch.tensor(keep), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x[:, self.keep], return_features=True)["features"]


class NtSteegformer(BaseBrainDecodeModel):
    """Config for the braindecode STEEGFormer model.

    Extends :class:`BaseBrainDecodeModel` with:

    1. **Channel handling** -- channels are matched by name to a slot of
       STEEGFormer's montage vocabulary (case-insensitively, after
       ``channel_mapping``, falling back to the anode of bipolar names) and
       the others are dropped.
    2. **Encoder-only output** -- returns the normalized patch tokens
       ``(B, seq * n_chans, embed_dim)``, bypassing ``final_layer``.

    Parameters
    ----------
    channel_mapping : dict or None
        Optional mapping from dataset channel names to vocabulary names,
        applied before the lookup.
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.STEEGFormer"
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
        build_kwargs = self._bd_shape_kwargs(
            n_spatial_locations=n_spatial_locations,
            n_temporal_samples=n_temporal_samples,
            n_outputs=n_outputs,
            chs_info=chs_info,
            frequency=frequency,
        )
        slots = _vocab_slots()
        remapped = remap_chs_info(build_kwargs["chs_info"], self.channel_mapping)
        keep: list[int] = []
        chan_pos_idx: list[int] = []
        dropped: list[str] = []
        for i, (ch, mapped) in enumerate(zip(build_kwargs["chs_info"], remapped)):
            slot, _ = resolve_with_anode_fallback(
                mapped["ch_name"], lambda name: slots.get(name.upper())
            )
            if slot is None:
                dropped.append(ch["ch_name"])
            else:
                keep.append(i)
                chan_pos_idx.append(slot)
        if not keep:
            raise ValueError(
                f"STEEGFormer: none of the channels {dropped} (or their bipolar "
                "anodes) is in the montage vocabulary; provide a channel_mapping "
                "to vocabulary names."
            )
        if dropped:
            logger.warning(
                "STEEGFormer: dropping %d channel(s) absent from the montage "
                "vocabulary: %s",
                len(dropped),
                dropped,
            )
        build_kwargs.update(
            n_chans=len(keep),
            chs_info=[remapped[i] for i in keep],
            chan_pos_idx=chan_pos_idx,
        )
        return _SteegformerEncoderWrapper(self._construct(**build_kwargs), keep)
