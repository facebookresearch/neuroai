# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import torch
from torch import nn

from neuraltrain.models.base import BaseBrainDecodeModel, RequiredBuildField

from .common import real_channels

EncoderOutput = tp.Literal["tokens", "features"]


class _BrainBERTWrapper(nn.Module):
    """Wraps a braindecode ``BrainBERT`` to mask zero padding.

    A channel that is zero over the window is padding (``channel_order:
    per_recording`` zero-pads a batch to its widest recording) and is masked
    through ``ch_mask``.  ``output`` names the ``return_features`` entry to
    return, ``None`` for the head's output.  Given ``channel_spectra``
    (:class:`~neuralset.extractors.ChannelSpectra` of the STFT), each frequency
    is z-scored with the channel's recording statistics instead of the window's.
    """

    def __init__(self, model: nn.Module, output: EncoderOutput | None):
        super().__init__()
        self.model = model
        self.output = output
        self._spectra: torch.Tensor | None = None
        # braindecode's forward takes no statistics: z-score its spectrogram's output
        tp.cast(nn.Module, model.spectrogram).register_forward_hook(self._zscore)

    def _zscore(self, module: nn.Module, args: tp.Any, mag: torch.Tensor) -> torch.Tensor:
        if self._spectra is None:
            return mag
        mean, std = self._spectra.unbind(dim=1)  # (n_real, n_freqs) each
        return (mag - mean[:, None]) / std[:, None]

    def forward(
        self, x: torch.Tensor, channel_spectra: torch.Tensor | None = None
    ) -> torch.Tensor:
        real = real_channels(x)
        ch_mask = None if bool(real.all()) else real
        # braindecode stacks the real channels in this order before its STFT
        self._spectra = None if channel_spectra is None else channel_spectra[real]
        spectrogram = tp.cast(tp.Any, self.model.spectrogram)
        spectrogram.normalizing = "zscore" if channel_spectra is None else "none"
        if self.output is None:
            return self.model(x, ch_mask=ch_mask)
        return self.model(x, return_features=True, ch_mask=ch_mask)[self.output]


class NtBrainBERT(BaseBrainDecodeModel):
    """Config for the braindecode BrainBERT model.

    Forwards ``n_times`` and ``sfreq`` from the build context.  BrainBERT was
    pretrained at 2048 Hz on an STFT of ``nperseg=400`` and ``noverlap=350``:
    5.12 Hz bins, of which the 40 lowest (up to 199.68 Hz) are kept.  Unless
    ``kwargs`` set ``nperseg`` or ``noverlap``, both are scaled to ``sfreq``, to
    whole samples.  At 512 Hz, the documented rate, ``nperseg=100`` and
    ``noverlap=88`` keep the pretrained bins, with a hop of 12 samples for 12.5.
    BrainBERT zero-pads the STFT frames of a window too short for its pooling,
    and warns when ``sfreq`` differs from 2048 Hz.

    BrainBERT encodes each channel independently, so ``n_chans`` may vary
    between calls, and :class:`_BrainBERTWrapper` masks zero-padded channels.
    Without ``n_outputs`` the head is replaced by an identity and the model
    returns ``encoder_output``.  The pretrained weights state no license (the
    authors' repository has none).

    Parameters
    ----------
    encoder_output : {"tokens", "features"}
        Output of the encoder-only path.  ``"tokens"`` is every frame of every
        channel, ``(B, n_chans, n_frames, hidden_dim)``, zero for padded
        channels.  ``"features"`` is BrainBERT's pooled embedding, ``(B,
        hidden_dim)``: the ``pool_n_frames`` center frames (all frames if
        ``None``) averaged over the real channels.
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.BrainBERT"
    required_fields: tp.ClassVar[list[RequiredBuildField]] = ["n_times", "sfreq"]
    encoder_output: EncoderOutput = "tokens"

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
        if not {"nperseg", "noverlap"} & set(self.kwargs):
            sfreq = build_kwargs["sfreq"]
            scale = sfreq / 2048.0
            nperseg = round(400 * scale)
            n_bins = self.kwargs.get("idx_freq_cutoff", 40)
            if nperseg // 2 + 1 < n_bins:
                raise ValueError(
                    f"BrainBERT reads {n_bins} STFT bins of 5.12 Hz, past the Nyquist "
                    f"frequency of sfreq={sfreq} Hz (nperseg={nperseg} gives "
                    f"{nperseg // 2 + 1}); set data.neuro.frequency to 512 Hz, the "
                    f"documented rate, or at least 400 Hz"
                )
            build_kwargs |= {"nperseg": nperseg, "noverlap": nperseg - round(50 * scale)}
        encoder_only = n_outputs is None
        if encoder_only:
            build_kwargs["n_outputs"] = 1
        model = self._construct(**build_kwargs)
        if encoder_only:
            model.final_layer = nn.Identity()
        return _BrainBERTWrapper(model, self.encoder_output if encoder_only else None)
