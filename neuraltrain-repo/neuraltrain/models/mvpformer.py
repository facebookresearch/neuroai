# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import inspect
import typing as tp

import torch
from torch import nn

from neuraltrain.models.base import BaseBrainDecodeModel, RequiredBuildField

from .common import real_channels

OutputSegments = tp.Literal["last", "all"]


class _MVPFormerWrapper(nn.Module):
    """Wraps a braindecode ``MVPFormer`` to feed it a batch's first
    ``channel_embedding`` rows of channels, with zero padding masked.

    A channel that is zero over the window is padding (``channel_order:
    per_recording`` zero-pads a batch to its widest recording) and is masked
    through ``ch_mask``.  ``output_segments=None`` returns the head's output.
    ``"last"`` gives MVPFormer's own embedding of the final segment, pooled over
    the real channels: ``(B, d_model)`` with ``pooling="mean"``.  ``"all"`` gives
    the tokens of every segment, ``(B, n_chans, n_segments, d_model)``, zero for
    padded channels.
    """

    def __init__(self, model: nn.Module, output_segments: OutputSegments | None = "all"):
        super().__init__()
        self.model = model
        self.output_segments = output_segments

    def forward(self, x: torch.Tensor, **kwargs: tp.Any) -> torch.Tensor:
        model = self.model
        channel_embedding = tp.cast(nn.Embedding, model.channel_embedding)
        x = x[:, : channel_embedding.num_embeddings]
        pools = self.output_segments != "all"
        if pools and model.pooling == "concat" and x.shape[1] != model.n_chans:
            raise ValueError(
                f"pooling='concat' sizes the head for n_chans={model.n_chans} "
                f"channels, but this batch has {x.shape[1]}. Use pooling='mean', "
                f"which handles varying channel counts (channel_order: per_recording)."
            )
        real = real_channels(x)
        ch_mask = None if bool(real.all()) else real
        if self.output_segments is None:
            return model(x, ch_mask=ch_mask)
        features = model(x, return_features=True, ch_mask=ch_mask)
        return features["features" if self.output_segments == "last" else "tokens"]


class NtMVPFormer(BaseBrainDecodeModel):
    """Config for the braindecode MVPFormer model.

    Forwards ``n_times`` and ``sfreq`` from the build context: MVPFormer sizes
    its segment grid from ``n_times``, and its ``EEGModuleMixin`` refuses to
    construct without ``sfreq``.  The model is built for at most ``max_channels``
    channels (128), its pretrained ``channel_embedding`` rows, and wrapped in
    :class:`_MVPFormerWrapper`, which keeps a wider batch's first
    ``max_channels`` channels and masks zero padding.  Without ``n_outputs`` the
    wrapper returns the encoder output instead of the head's; the inner model
    stays a plain braindecode ``MVPFormer``.  The pretrained weights are released
    under Apache-2.0, for research only and not for diagnosis (the authors' terms).

    Parameters
    ----------
    output_segments : {"all", "last"}
        Output of the encoder-only path.  ``"all"`` returns the tokens of every
        segment and channel, including early segments that attended to a
        truncated past.  ``"last"`` is MVPFormer's own pooled embedding of the
        final segment, which its causal head reads, computed over each sample's
        real channels.
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.MVPFormer"
    required_fields: tp.ClassVar[list[RequiredBuildField]] = ["n_times", "sfreq"]
    output_segments: OutputSegments = "all"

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
        type(self)._ensure_model_class()
        max_channels = self.kwargs.get(
            "max_channels",
            inspect.signature(self._MODEL_CLASS).parameters["max_channels"].default,
        )
        build_kwargs["n_chans"] = min(build_kwargs["n_chans"], max_channels)
        encoder_only = n_outputs is None
        # head is built in __init__ but never called on the encoder-only path
        build_kwargs["n_outputs"] = 1 if encoder_only else n_outputs

        model = self._construct(**build_kwargs)
        return _MVPFormerWrapper(model, self.output_segments if encoder_only else None)
