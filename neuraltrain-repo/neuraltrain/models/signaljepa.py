# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Neuraltrain wrapper for Signal-JEPA (Guetschel et al., Graz BCI 2024)."""

import functools
import logging
import typing as tp

import torch
from torch import nn
from torch.nn import functional as F

from neuraltrain.models.base import BaseBrainDecodeModel, RequiredBuildField
from neuraltrain.models.common import remap_chs_info, resolve_with_anode_fallback

logger = logging.getLogger(__name__)


def _receptive_field(conv_layers_spec: tp.Sequence[tuple[int, int, int]]) -> int:
    """Minimum input length (samples) for the conv stack to emit >=1 frame.

    This equals the temporal receptive field of a single output frame of a
    stack of strided 1-D convolutions with no padding:
    ``rf = 1 + sum_i (k_i - 1) * prod_{j<i} s_j`` where ``k_i`` / ``s_i`` are the
    kernel and stride of layer ``i``. For Signal-JEPA's default spec this is
    152 samples (1.1875 s at 128 Hz).
    """
    rf = 1
    jump = 1
    for _dim, k, s in conv_layers_spec:
        rf += (k - 1) * jump
        jump *= s
    return rf


class _MinLengthPad(nn.Module):
    """Right-zero-pad windows shorter than ``min_n_times`` so they yield >=1 token."""

    def __init__(self, model: nn.Module, min_n_times: int) -> None:
        super().__init__()
        self.model = model
        self.min_n_times = int(min_n_times)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = self.min_n_times - x.shape[-1]
        if pad > 0:
            x = F.pad(x, (0, pad))
        return self.model(x)


class _LocalTokens(nn.Module):
    """Signal-JEPA's local (convolutional) encoder alone: ``(B, n_chans * T', D)``.

    The encoder of the paper's "pre-local" and "post-local" downstream
    architectures, which discard the contextual encoder.  Calling
    ``feature_encoder`` directly also skips the channel/time position code that
    ``SignalJEPA.forward`` adds to its output.  With ``normalize``, each token is
    layer-normalized over its features, without parameters.
    """

    def __init__(self, model: nn.Module, normalize: bool = False) -> None:
        super().__init__()
        self.feature_encoder = tp.cast(nn.Module, model.feature_encoder)
        self.normalize = normalize

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.feature_encoder(x)
        if self.normalize:
            tokens = F.layer_norm(tokens, tokens.shape[-1:])
        return tokens


@functools.lru_cache(maxsize=1)
def _positions_by_name() -> dict[str, list[float]]:
    """Return a case-insensitive ``{ch_name: [x, y, z]}`` map from standard_1005."""
    import mne

    montage = mne.channels.make_standard_montage("standard_1005")
    ch_pos = montage.get_positions()["ch_pos"]
    mapping: dict[str, list[float]] = {}
    for name, loc in ch_pos.items():
        mapping[name.upper()] = [float(v) for v in loc[:3]]
    return mapping


class NtSignalJepa(BaseBrainDecodeModel):
    """Config for the braindecode Signal-JEPA model.

    Extends :class:`BaseBrainDecodeModel` with:

    1. **Channel handling** -- each channel's 3-D position is looked up by
       name in MNE's ``standard_1005`` montage (after ``channel_mapping``,
       falling back to the anode of bipolar names) and the channel-embedding
       table is initialized from it (``channel_embedding="scratch"``).
       Channels absent from the montage get a zero-initialized row.  Without
       channel names (the virtual channels of a downstream channel adapter),
       ``readout="local"`` builds on placeholder channels: the local encoder
       reads no position.
    2. **Time padding** -- right-zero-pads windows shorter than the encoder's
       receptive field so they yield one token.
    3. **Encoder-only output** -- the SSL ``final_layer`` is ``Identity``, so
       the model returns its contextual tokens, or its local-encoder tokens
       with ``readout="local"``.

    Parameters
    ----------
    channel_mapping : dict or None
        Optional mapping from dataset channel names to montage names, applied
        before the position lookup.
    channel_embedding : str
        ``"scratch"`` (default) or ``"pretrain_aligned"`` -- forwarded to the
        Signal-JEPA constructor.
    readout : {"contextual", "local"}
        Tokens the model returns: the contextual encoder's (default) or the
        local encoder's (the paper's "post-local" architecture, see
        :class:`_LocalTokens`).  The published 16 s checkpoint's contextual
        output barely depends on the input (the paper reports contextual heads
        at chance level with it), so its probes need ``"local"``.
    normalize_tokens : bool
        Layer-normalize each local token over its features, without
        parameters (``readout="local"`` only).  The published checkpoint's
        local tokens are about 0.01 per value, 60 times smaller than the
        position code its transformer adds to them, so a probe on them barely
        leaves its initialization within a fine-tuning budget of a few hundred
        steps.
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.SignalJEPA"
    required_fields: tp.ClassVar[list[RequiredBuildField]] = ["ch_names"]
    channel_mapping: dict[str, str] | None = None
    channel_embedding: str = "scratch"
    readout: tp.Literal["contextual", "local"] = "contextual"
    normalize_tokens: bool = False

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        if self.normalize_tokens and self.readout != "local":
            raise ValueError("normalize_tokens applies to readout='local' only.")

    def _chs_info_with_loc(
        self,
        chs_info: list[dict[str, tp.Any]],
    ) -> list[dict[str, tp.Any]]:
        """Attach 3-D positions (from standard_1005) to each channel dict."""
        positions = _positions_by_name()
        remapped = remap_chs_info(chs_info, self.channel_mapping)

        def locate(name: str) -> list[float] | None:
            return positions.get(name.upper())

        out: list[dict[str, tp.Any]] = []
        missing: list[str] = []
        n_bipolar_fallback = 0
        for ch, mapped in zip(chs_info, remapped):
            name = ch["ch_name"]
            loc, used_anode = resolve_with_anode_fallback(mapped["ch_name"], locate)
            if used_anode:
                n_bipolar_fallback += 1
            if loc is None:
                missing.append(name)
            out.append({**ch, "ch_name": name, "loc": loc})
        if n_bipolar_fallback:
            logger.info(
                "Signal-JEPA: located %d bipolar channel(s) via anode fallback.",
                n_bipolar_fallback,
            )
        if missing:
            logger.warning(
                "Signal-JEPA: %d channel(s) absent from standard_1005; their "
                "channel-embedding row is zero-initialized: %s",
                len(missing),
                missing,
            )
        if all(ch["loc"] is None for ch in out):
            raise ValueError(
                "Signal-JEPA: no channel could be located in standard_1005; "
                "cannot initialize the channel-embedding table. Provide a "
                "channel_mapping to montage names."
            )
        return out

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        chs_info: list[dict[str, tp.Any]] | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        virtual = chs_info is None
        if virtual:
            if self.readout != "local":
                raise ValueError(
                    "Signal-JEPA's contextual encoder embeds channel positions, so it "
                    "needs channel names (a channel adapter's outputs have none); "
                    "use readout='local'."
                )
            chs_info = [{"ch_name": f"virtual{i}"} for i in range(n_spatial_locations)]
        build_kwargs = self._bd_shape_kwargs(
            n_spatial_locations=n_spatial_locations,
            n_temporal_samples=n_temporal_samples,
            n_outputs=None,  # SSL final_layer is Identity
            chs_info=chs_info,
            frequency=frequency,
        )
        build_kwargs["chs_info"] = (
            [{**ch, "loc": None} for ch in build_kwargs["chs_info"]]
            if virtual
            else self._chs_info_with_loc(build_kwargs["chs_info"])
        )
        build_kwargs["channel_embedding"] = self.channel_embedding
        model = self._construct(**build_kwargs)
        conv_spec = tp.cast(
            "tp.Sequence[tuple[int, int, int]]",
            model.feature_encoder.conv_layers_spec,  # type: ignore[union-attr]
        )
        if self.readout == "local":
            model = _LocalTokens(model, normalize=self.normalize_tokens)
        return _MinLengthPad(model, _receptive_field(conv_spec))
