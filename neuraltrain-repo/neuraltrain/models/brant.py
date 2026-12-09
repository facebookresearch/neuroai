# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import inspect
import json
import typing as tp
from pathlib import Path

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from neuraltrain.models.base import BaseBrainDecodeModel, RequiredBuildField

from .common import real_channels, require

_MATH_SDPA: list[contextlib.AbstractContextManager[None]] = []


def _enter_math_sdpa(module: nn.Module, args: tp.Any) -> None:
    _MATH_SDPA.append(sdpa_kernel(SDPBackend.MATH))
    _MATH_SDPA[-1].__enter__()


def _exit_math_sdpa(module: nn.Module, args: tp.Any, output: tp.Any) -> None:
    _MATH_SDPA.pop().__exit__(None, None, None)


class _BrantWrapper(nn.Module):
    """Wraps a braindecode ``Brant`` to mask zero padding.

    A channel that is zero over the window is padding (``channel_order:
    per_recording`` zero-pads a batch to its widest recording) and is masked
    through ``ch_mask``.  With ``encoder_only`` the output is Brant's tokens
    instead of the head's.
    """

    def __init__(self, model: nn.Module, encoder_only: bool) -> None:
        super().__init__()
        # one sequence of <= 15 patches per channel; fused-kernel backward overflows
        encoder = model.get_submodule("temporal_encoder")
        encoder.register_forward_pre_hook(_enter_math_sdpa)
        encoder.register_forward_hook(_exit_math_sdpa, always_call=True)
        # no nested tensors from padding masks in eval mode: torchinfo cannot size them
        setattr(
            model.get_submodule("spatial_encoder.trans_enc"), "use_nested_tensor", False
        )
        self.model = model
        self.encoder_only = encoder_only

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        real = real_channels(x)
        ch_mask = None if bool(real.all()) else real
        if self.encoder_only:
            return self.model(x, return_features=True, ch_mask=ch_mask)["tokens"]
        return self.model(x, ch_mask=ch_mask)


class NtBrant(BaseBrainDecodeModel):
    """Config for the braindecode Brant model.

    Brant reads any channel count, and :class:`_BrantWrapper` masks zero-padded
    channels.  Its learned temporal positions are sized from ``n_times``: the
    samples past the window's last whole patch are cropped, and a window
    shorter than one patch is zero-padded to one.  On the pretrained path the
    checkpoint keeps its leading positions.  Without ``n_outputs`` the head is
    dropped and the model returns Brant's tokens, ``(B, n_chans, seq_len,
    embed_dim)``, zero for padded channels.  The pretrained weights are released
    under Apache-2.0, for medical or research purposes only (the authors' terms).
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.Brant"
    required_fields: tp.ClassVar[list[RequiredBuildField]] = ["n_times"]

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
        encoder_only = n_outputs is None
        build_kwargs["n_outputs"] = 1 if encoder_only else n_outputs
        build_kwargs |= self._tiling(build_kwargs["n_times"])
        model = self._construct(**build_kwargs)
        if encoder_only:
            model.final_layer = nn.Identity()
        return _BrantWrapper(model, encoder_only)

    def _tiling(self, n_times: int) -> dict[str, str]:
        """``on_non_divisible`` for the window: crop its tail, or pad it to one patch."""
        if "on_non_divisible" in self.kwargs:
            return {}
        return {"on_non_divisible": "crop" if n_times >= self._patch_size() else "pad"}

    def _patch_size(self) -> int:
        """``patch_size`` of the model this config builds."""
        if "patch_size" in self.kwargs:
            return self.kwargs["patch_size"]
        if self.from_pretrained_name is None:
            type(self)._ensure_model_class()
            return inspect.signature(self._MODEL_CLASS).parameters["patch_size"].default
        config = Path(self.from_pretrained_name) / "config.json"
        if not config.is_file():
            require("huggingface_hub")
            import huggingface_hub

            config = Path(
                huggingface_hub.hf_hub_download(
                    self.from_pretrained_name,
                    "config.json",
                    revision=self.from_pretrained_revision,
                )
            )
        return json.loads(config.read_text("utf8"))["patch_size"]
