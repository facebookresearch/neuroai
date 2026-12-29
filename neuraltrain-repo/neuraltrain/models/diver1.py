# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import numpy as np
import torch
from torch import nn

from neuraltrain.models.base import BaseBrainDecodeModel, RequiredBuildField
from neuraltrain.models.common import (
    CHANNEL_TYPES,
    INVALID_CHANNEL_TYPE,
    INVALID_POS_VALUE,
    real_channels,
)

Diver1ChType = tp.Literal["eeg", "ecog", "seeg", "dbs"]


class _Diver1Wrapper(nn.Module):
    """Wraps a braindecode ``DIVER1`` to read per-sample channel metadata and
    mask zero padding.

    ``channel_positions`` ``(B, n_chans, 3)`` and ``channel_types``
    ``(B, n_chans)`` (indices in ``ChannelType.CH_TYPES``) become each sample's
    channel metadata.  Channels without a type fall back to the build-time
    modality; without ``channel_positions``, a batch as wide as the build takes
    the build-time positions.  A channel that is zero over the window is padding
    (``channel_order: per_recording`` zero-pads a batch to its widest recording)
    and is masked through ``ch_mask``, which needs ``pooling="mean"``.
    ``head_to_mni``, a ``(4, 4)`` affine in meters, maps ``channel_positions``
    to the frame DIVER-1 embeds.  With ``encoder_only`` the output is DIVER-1's
    tokens instead of the head's.
    """

    type_slots: torch.Tensor
    head_to_mni: torch.Tensor | None

    def __init__(
        self,
        model: nn.Module,
        encoder_only: bool,
        type_slots: torch.Tensor,
        head_to_mni: torch.Tensor | None = None,
    ):
        super().__init__()
        self.model = model
        self.encoder_only = encoder_only
        self.register_buffer("type_slots", type_slots, persistent=False)
        self.register_buffer("head_to_mni", head_to_mni, persistent=False)

    def _chan_metadata(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor | None,
        channel_types: torch.Tensor | None,
    ) -> torch.Tensor:
        shape = x.shape[:2]
        default: torch.Tensor = self.model.default_chan_metadata  # type: ignore[assignment]
        if channel_positions is not None:
            if channel_positions.shape != (*shape, 3):
                raise ValueError(
                    f"channel_positions has shape {tuple(channel_positions.shape)}, "
                    f"expected {(*shape, 3)}; set data.channel_positions to "
                    f"n_spatial_dims=3, include_ref_eeg=False"
                )
            unplaced = (channel_positions == INVALID_POS_VALUE).all(dim=-1, keepdim=True)
            if self.head_to_mni is not None:
                trans = self.head_to_mni.to(channel_positions)
                channel_positions = channel_positions @ trans[:3, :3].T + trans[:3, 3]
            coords_mm = torch.where(unplaced, torch.nan, 1e3 * channel_positions)
        elif len(default) == shape[1]:
            coords_mm = default[:, :3].expand(*shape, -1)
        else:
            coords_mm = torch.full((*shape, 3), torch.nan, device=x.device)

        slots = default[:1, 3:].expand(*shape, -1)
        if channel_types is not None:
            if channel_types.shape != shape:
                raise ValueError(
                    f"channel_types has shape {tuple(channel_types.shape)}, expected "
                    f"{tuple(shape)}; set data.channel_types to "
                    f"{{name: ChannelType}}"
                )
            types = channel_types.long()
            typed = (types != INVALID_CHANNEL_TYPE).unsqueeze(-1)
            slots = torch.where(typed, self.type_slots[types.clamp(min=0)], slots)
            unsupported = slots.isnan().any(dim=-1)
            if bool(unsupported.any()):
                names = sorted({CHANNEL_TYPES[t] for t in types[unsupported].tolist()})
                raise ValueError(
                    f"channel types {names} have no DIVER-1 encoding, which covers "
                    f"{list(tp.get_args(Diver1ChType))}; pick them out in data.neuro"
                )
        return torch.cat([coords_mm, slots.to(coords_mm)], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor | None = None,
        channel_types: torch.Tensor | None = None,
    ) -> torch.Tensor:
        real = real_channels(x)
        ch_mask = None if bool(real.all()) else real
        metadata = self._chan_metadata(x, channel_positions, channel_types)
        if self.encoder_only:
            return self.model(x, metadata, ch_mask=ch_mask, return_features=True)[
                "tokens"
            ]
        return self.model(x, metadata, ch_mask=ch_mask)


class NtDiver1(BaseBrainDecodeModel):
    """Config for the braindecode DIVER-1 model.

    ``DIVER1`` reads each channel's modality and position from ``chs_info``,
    but the build context carries at most channel names (none under
    ``channel_order: per_recording`` or behind a channel adapter), which DIVER-1
    does not read: ``ch_type`` sets every channel's modality at build time.
    Per sample, ``channel_types``
    (``data.channel_types: {name: ChannelType}``) overrides it for the channels
    they type, and positions come from ``channel_positions``
    (``data.channel_positions`` with ``n_spatial_dims=3`` and
    ``normalize=False``, i.e. head frame in meters).  ``pooling`` defaults to
    ``"mean"``, which reads zero-padded batches of any width; the checkpoints'
    ``"flatten"`` ties the read-out to one montage.  Without ``n_outputs`` the
    head is replaced by an identity and the model returns DIVER-1's tokens
    without its registers, ``(B, n_chans, n_patches, d_model)``, zero for padded
    channels.

    Parameters
    ----------
    ch_type : {"eeg", "ecog", "seeg", "dbs"}
        MNE channel type of every channel at build time, and of channels
        ``channel_types`` leaves untyped.
    head_to_mni : bool
        Map ``channel_positions`` from MNE's head frame to the MNI frame of the
        Colin27 template, where DIVER-1 places scalp electrodes (FieldTrip's
        ``standard_1005.elc``, MNE's ``colin27_1005``), through the fiducial
        alignment MNE gives that montage.  Exact for montages set from this
        template, a template-based approximation for other positions.
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.DIVER1"
    required_fields: tp.ClassVar[list[RequiredBuildField]] = ["n_times"]
    ch_type: Diver1ChType = "seeg"
    head_to_mni: bool = False

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        chs_info: list[dict[str, tp.Any]] | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        from braindecode.models.diver1 import channel_metadata_from_chs_info  # heavy

        build_kwargs = self._bd_shape_kwargs(
            n_spatial_locations=n_spatial_locations,
            n_temporal_samples=n_temporal_samples,
            n_outputs=n_outputs,
            chs_info=chs_info,
            frequency=frequency,
        )
        if chs_info is None:
            chs_info = [{"ch_name": f"ch{i}"} for i in range(n_spatial_locations)]
        build_kwargs["chs_info"] = [{**ch, "kind": self.ch_type} for ch in chs_info]
        if "pooling" not in self.kwargs:
            build_kwargs["pooling"] = "mean"
        encoder_only = n_outputs is None
        if encoder_only:
            build_kwargs["n_outputs"] = 1

        model = self._construct(**build_kwargs)
        if encoder_only:
            model.final_layer = nn.Identity()

        supported = tp.get_args(Diver1ChType)
        type_slots = torch.full((len(CHANNEL_TYPES), 2), torch.nan)
        type_slots[[CHANNEL_TYPES.index(t) for t in supported]] = (
            channel_metadata_from_chs_info([{"kind": t} for t in supported])[:, 3:]
        )
        head_to_mni = _colin27_head_to_mni() if self.head_to_mni else None
        return _Diver1Wrapper(model, encoder_only, type_slots, head_to_mni)


def _colin27_head_to_mni() -> torch.Tensor:
    """Affine from MNE's head frame to the MNI frame of the Colin27 10-05 montage."""
    import mne

    # renamed from standard_1005 in MNE 1.13
    name = "colin27_1005"
    if name not in mne.channels.get_builtin_montages():
        name = "standard_1005"
    montage = mne.channels.make_standard_montage(name)
    mni_to_head = mne.channels.compute_native_head_t(montage)["trans"]
    return torch.from_numpy(np.linalg.inv(mni_to_head)).float()
