# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import inspect
import typing as tp

import torch
from torch import nn

from .base import BaseBrainDecodeModel, BaseBrainModelConfig, RequiredBuildField
from .common import INVALID_POS_VALUE


def chromophore_index(ch_names: list[str] | None) -> torch.Tensor:
    """``(2, n_pairs)`` indices of the ``"<pair> hbo"`` (row 0) and matching
    ``"<pair> hbr"`` (row 1) channels in *ch_names*."""
    if ch_names is None:
        raise ValueError("ch_names are needed to pair HbO with HbR channels")
    hbo = [name for name in ch_names if name.endswith(" hbo")]
    hbr = [name.removesuffix("hbo") + "hbr" for name in hbo]
    if 2 * len(hbo) != len(ch_names) or not set(hbr) <= set(ch_names):
        raise ValueError(
            f"Expected matching '<pair> hbo' / '<pair> hbr' channels, got {ch_names}"
        )
    return torch.tensor(
        [[ch_names.index(name) for name in names] for names in (hbo, hbr)]
    )


def _load_encoder(model: nn.Module, repo: str, revision: str) -> None:
    """Loads braindecode's Hugging Face copy of a released encoder (``repo`` at the
    pinned ``revision``) into *model*; only its head keeps its initialization."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    weights = load_file(hf_hub_download(repo, "model.safetensors", revision=revision))
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if unexpected or any(not k.startswith("final_layer.") for k in missing):
        raise RuntimeError(f"{repo}: missing {missing}, unexpected {unexpected}")


class _StackedChannels(nn.Module):
    """Feeds a model built on stacked HbO/HbR channels from the dataset's order."""

    order: torch.Tensor

    def __init__(self, model: nn.Module, order: list[int]) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("order", torch.tensor(order), persistent=False)

    def forward(self, x: torch.Tensor, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        return self.model(x[:, self.order], *args, **kwargs)


class _PairedFnirsModel(BaseBrainDecodeModel):
    """braindecode fNIRS model with HbO/HbR paired by channel name: built on the
    stacked order, its input permuted to match (braindecode takes only stacked or
    HbO-first interleaved orders, not e.g. the HbR-first order of some SNIRF files)."""

    required_fields: tp.ClassVar[list[RequiredBuildField]] = ["ch_names"]

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        chs_info: list[dict[str, tp.Any]] | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        assert chs_info is not None, f"{type(self).__name__} needs the channel names"
        # every HbO channel, then the HbR channel of each pair in the same order
        order = chromophore_index([c["ch_name"] for c in chs_info]).flatten().tolist()
        model = self._construct(
            **self._bd_shape_kwargs(
                n_spatial_locations=n_spatial_locations,
                n_temporal_samples=n_temporal_samples,
                n_outputs=n_outputs,
                chs_info=[chs_info[i] for i in order],
                frequency=frequency,
            )
        )
        return _StackedChannels(model, order)


class NtFnirsT(_PairedFnirsModel):
    """braindecode's ``FNIRST`` (fNIRS-T), HbO/HbR paired by channel name."""

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.FNIRST"


class NtFnirsPreT(_PairedFnirsModel):
    """braindecode's ``FNIRSPreT`` (fNIRS-PreT), HbO/HbR paired by channel name."""

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.FNIRSPreT"


class NtFnirs4D(_PairedFnirsModel):
    """braindecode's ``FNIRS4D`` (HbT = HbO + HbR), HbO/HbR paired by channel name."""

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.FNIRS4D"


class NtMtReNirs(BaseBrainDecodeModel):
    """MtReNIRS (Chae et al., 2026): braindecode's ``MtReNIRS`` with the released
    ``mtrenirs_10s.pt`` encoder (MIT, ``microsoft/MtReNIRS``; braindecode's copy on the
    Hugging Face Hub), returning its window tokens ``(B, n_windows * n_chans,
    d_model)``.  The channel midpoints (head frame, meters) are snapped to the 10-05
    montage (:func:`align_to_1005`), then standardized with the checkpoint's center
    and scale; channels without a position are masked out.

    Parameters
    ----------
    checkpoint : {"10s"} or None
        Released checkpoint (10 s windows at 10 Hz); ``None`` keeps the random
        initialization.
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.MtReNIRS"
    required_fields: tp.ClassVar[list[RequiredBuildField]] = ["ch_names"]
    #: Hugging Face repository and pinned revision of each checkpoint
    _CHECKPOINTS: tp.ClassVar[dict[str, tuple[str, str]]] = {
        "10s": (
            "braindecode/mtrenirs-pretrained",
            "1854b66359ca4252d535807eef97a417d4d77b9e",
        )
    }
    _FREQUENCY: tp.ClassVar[float] = 10.0  # the checkpoint's: 10 s windows of 100 samples
    checkpoint: tp.Literal["10s"] | None = "10s"

    def build(  # type: ignore[override]
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        chs_info: list[dict[str, tp.Any]] | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        type(self)._ensure_model_class()
        assert chs_info is not None, "MtReNIRS needs the channel names (HbO / HbR)"
        names = [ch["ch_name"] for ch in chs_info]
        is_hbr = [name.endswith(" hbr") for name in names]
        if not all(name.endswith((" hbo", " hbr")) for name in names):
            raise ValueError(f"MtReNIRS takes HbO/HbR channels, got {names}")
        # the checkpoint's coordinate standardization is braindecode's default
        signature = inspect.signature(self._MODEL_CLASS).parameters
        center = signature["coordinate_center"].default
        scale = signature["coordinate_scale"].default
        if self.checkpoint is not None and frequency != self._FREQUENCY:
            raise ValueError(
                f"MtReNIRS was pretrained at {self._FREQUENCY} Hz, got "
                f"frequency={frequency}; set data.neuro.frequency."
            )
        model = self._construct(
            n_chans=n_spatial_locations,
            n_times=n_temporal_samples,
            n_outputs=n_outputs or 1,
            sfreq=frequency,
        )
        if self.checkpoint is not None:
            _load_encoder(model, *self._CHECKPOINTS[self.checkpoint])
        model.final_layer = nn.Identity()  # the downstream probe replaces it
        return _MtReNirsEncoder(
            model, torch.tensor(is_hbr), torch.tensor(center), scale, _positions_1005()
        )


def _positions_1005() -> torch.Tensor:
    """``(343, 3)`` positions of MNE's standard 10-05 montage, as MtSi1005 reads them."""
    import mne
    from braindecode.util import resolve_montage_name  # "colin27_1005" on MNE >= 1.13

    montage = mne.channels.make_standard_montage(resolve_montage_name("standard_1005"))
    positions = montage.get_positions()["ch_pos"]
    return torch.tensor([positions[name] for name in montage.ch_names])


def align_to_1005(
    positions: torch.Tensor, valid: torch.Tensor, reference: torch.Tensor
) -> torch.Tensor:
    """MtSi1005's ``isotropic_3d_nearest`` alignment, per sample: the valid
    ``(B, C, 3)`` positions are centered and RMS-scaled onto the ``(N, 3)`` reference
    positions, then each takes the coordinates of its nearest reference position."""
    weight = valid.unsqueeze(-1).to(positions.dtype)
    n_valid = weight.sum(1, keepdim=True).clamp_min(1)  # (B, 1, 1)
    center = (positions * weight).sum(1, keepdim=True) / n_valid
    squared = ((positions - center).square().sum(-1, keepdim=True) * weight).sum(1)
    rms = (squared.unsqueeze(1) / n_valid).sqrt()  # (B, 1, 1)
    ref_center = reference.mean(0)
    ref_rms = (reference - ref_center).square().sum(-1).mean().sqrt()
    # MtSi1005 raises on fewer than two distinct positions; they map to the center here
    aligned = (positions - center) / rms.clamp_min(1e-12) * ref_rms + ref_center
    slots = torch.cdist(aligned, reference.expand(len(positions), -1, -1)).argmin(-1)
    return reference[slots]


class _MtReNirsEncoder(nn.Module):
    model: tp.Any  # braindecode's MtReNIRS
    is_hbr: torch.Tensor
    center: torch.Tensor
    positions_1005: torch.Tensor

    def __init__(
        self,
        model: nn.Module,
        is_hbr: torch.Tensor,
        center: torch.Tensor,
        scale: float,
        positions_1005: torch.Tensor,
    ) -> None:
        super().__init__()
        self.model = model
        self.scale = scale
        self.register_buffer("is_hbr", is_hbr)
        self.register_buffer("center", center)
        self.register_buffer("positions_1005", positions_1005, persistent=False)

    def forward(self, x: torch.Tensor, channel_positions: torch.Tensor) -> torch.Tensor:
        """``(B, C, T)`` signals and ``(B, C, 3)`` positions -> ``(B, W * C, D)``."""
        valid = (channel_positions != INVALID_POS_VALUE).all(-1)  # (B, C)
        # float64 like MtSi1005, so that the nearest 10-05 position matches its choice
        slots = align_to_1005(
            channel_positions.double(), valid, self.positions_1005.double()
        )
        xyz = (slots.to(x.dtype) - self.center.to(x.dtype)) / self.scale
        xyz = xyz * valid.unsqueeze(-1).to(x.dtype)
        hbr = self.is_hbr.to(x.dtype).expand(len(x), -1).unsqueeze(-1)
        coordinates = torch.cat([xyz, hbr], -1)
        tokens = self.model.encode(x, coordinates=coordinates, ch_mask=valid)
        return tokens["foundation"].flatten(1, 2)


# --- GeoNIRS and Jung-MAE ---------------------------------------------------------

#: braindecode's Hugging Face copies (pinned revisions) of the checkpoints released in
#: GeoNIRS/GeoNIRS@81f8995 (``checkpoint/geonirs_base.pt``, ``geonirs_large.pt``,
#: ``jung_mae.pt``)
_GEONIRS_CHECKPOINTS = {
    "base": (
        "braindecode/geonirs-base-pretrained",
        "12dd709593b035f8510d90fdb4a19df6a1d5a9c8",
    ),
    "large": (
        "braindecode/geonirs-large-pretrained",
        "3926c7e0546281f451b3ff9f69055b7543a2d816",
    ),
    "jung_mae": (
        "braindecode/jungmae-pretrained",
        "812892cae3be16620bd1fb8a0d91b7b1c61ce0ca",
    ),
}
#: pretraining data of both checkpoints: 5 Hz, at most 30 s (GeoNIRS time embedding)
_GEONIRS_FREQUENCY, _GEONIRS_MAX_SAMPLES = 5.0, 150
#: braindecode ``GeoNIRS`` arguments of each checkpoint (base: the defaults)
_GEONIRS_VARIANTS: dict[str, dict[str, tp.Any]] = {
    "base": {},
    "large": dict(
        embed_dim=384,
        num_heads=12,
        depth=6,
        geometry_hidden_dim=384,
        geometry_heads=12,
        compressor_heads=12,
        feature_dim=128,
        projection_dims=(192, 96),
    ),
}
_SCALE_M = 0.025460582556839242  # the geometry scale GeoNIRS was pretrained on
_MAX_ATTENTION_BATCH = 65535  # sequences per call of CUDA mem-efficient attention


def _geonirs_encoder(
    cls: tp.Any,
    checkpoint: str | None,
    n_times: int,
    ch_names: list[str] | None,
    frequency: float | None,
    **kwargs: tp.Any,
) -> tuple[nn.Module, torch.Tensor]:
    """braindecode's *cls* (GeoNIRS or Jung-MAE) on the HbO/HbR pairs of *ch_names*,
    with the released *checkpoint* (a key of ``_GEONIRS_CHECKPOINTS``; ``None``:
    random initialization), and the pairs' ``chromophore_index``.  braindecode itself
    rejects windows that are not a whole number of patches."""
    if frequency != _GEONIRS_FREQUENCY:
        raise ValueError(
            f"{cls.__name__} was pretrained at {_GEONIRS_FREQUENCY} Hz, "
            f"got frequency={frequency}"
        )
    chromophore_idx = chromophore_index(ch_names)
    encoder = cls(
        n_chans=chromophore_idx.numel(),
        n_times=n_times,
        n_outputs=1,
        sfreq=frequency,
        channel_order="stacked",  # the forward reorders the channels by name
        **kwargs,
    )
    if checkpoint is not None:  # the encoder: no pretraining decoders
        _load_encoder(encoder, *_GEONIRS_CHECKPOINTS[checkpoint])
    encoder.final_layer = nn.Identity()  # the downstream probe replaces it
    return encoder, chromophore_idx


def _in_chunks(
    encode: tp.Callable[..., torch.Tensor], n_pairs: int, *inputs: torch.Tensor
) -> torch.Tensor:
    """``encode(*inputs)``, over equal slices of the batch small enough that the
    per-pair attention batch (samples x pairs) stays within CUDA's limit; samples
    are independent, so the outputs are those of one call."""
    size = max(1, _MAX_ATTENTION_BATCH // max(1, n_pairs))
    n_chunks = -(-len(inputs[0]) // size)
    if n_chunks == 1:
        return encode(*inputs)
    chunks = zip(*(t.tensor_split(n_chunks) for t in inputs))
    return torch.cat([encode(*chunk) for chunk in chunks])


class GeoNirs(BaseBrainModelConfig):
    """GeoNIRS (Li et al., 2026): braindecode's ``GeoNIRS`` with the checkpoints
    released in https://github.com/GeoNIRS/GeoNIRS (braindecode's copies on the Hugging
    Face Hub), HbO and HbR paired by channel name.  The model returns the encoder's
    ``foundation`` features as tokens, of shape
    ``(B, 2 * n_latent_sources * n_patches, feature_dim)`` (chromophore, latent
    source and patch flattened, in that order), so that every downstream
    aggregation (flatten, mean, attentive) applies.
    Its ``channel_positions`` must hold source then detector positions in
    meters (``include_optodes=True``, ``normalize=None``).

    Parameters
    ----------
    variant : {"base", "large"}
        Released checkpoint, GeoNIRS-Base or GeoNIRS-Large.
    pretrained : bool
        Load the checkpoint; ``False`` keeps the random initialization.
    center_positions : bool
        Center the optodes on those of the channels it reads; ``False`` takes them
        centered already, e.g. on the recording's whole montage, as GeoNIRS was
        pretrained (``ChannelPositions(center_on_montage=True)``).
    """

    variant: tp.Literal["base", "large"] = "base"
    pretrained: bool = True
    center_positions: bool = True

    def build(
        self,
        n_temporal_samples: int,
        ch_names: list[str] | None,
        frequency: float | None = None,
    ) -> nn.Module:
        from braindecode.models import GeoNIRS

        if n_temporal_samples > _GEONIRS_MAX_SAMPLES:
            raise ValueError(
                f"GeoNIRS takes up to {_GEONIRS_MAX_SAMPLES} samples, got {n_temporal_samples}"
            )
        checkpoint = self.variant if self.pretrained else None
        args = GeoNIRS, checkpoint, n_temporal_samples, ch_names, frequency
        encoder = _geonirs_encoder(*args, **_GEONIRS_VARIANTS[self.variant])
        return GeoNirsModel(*encoder, center_positions=self.center_positions)


class _PairedEncoder(nn.Module):
    """braindecode's GeoNIRS or JungMAE, fed the HbO/HbR pairs of ``chromophore_idx``
    stacked: every HbO channel, then the HbR channel of each pair."""

    chromophore_idx: torch.Tensor
    encoder: tp.Any

    def __init__(self, encoder: nn.Module, chromophore_idx: torch.Tensor) -> None:
        super().__init__()
        self.encoder = encoder
        self.register_buffer("chromophore_idx", chromophore_idx)


class GeoNirsModel(_PairedEncoder):
    """``nn.Module`` implementation of :class:`GeoNirs`."""

    def __init__(
        self, encoder: nn.Module, chromophore_idx: torch.Tensor, center_positions: bool
    ) -> None:
        super().__init__(encoder, chromophore_idx)
        self.center_positions = center_positions

    def forward(self, x: torch.Tensor, channel_positions: torch.Tensor) -> torch.Tensor:
        """``(B, C, T)`` signals and ``(B, C, 6)`` optode positions -> tokens."""
        stacked = x[:, self.chromophore_idx.flatten()]  # HbO pairs, then HbR pairs
        optodes = channel_positions[:, self.chromophore_idx[0]]
        channel_valid = (optodes != INVALID_POS_VALUE).all(-1)
        source, detector = optodes.unflatten(-1, (2, 3)).unbind(-2)
        weight = channel_valid[..., None].to(x.dtype)
        center = ((source + detector) * weight).sum(1) / (2 * weight.sum(1)).clamp_min(1)
        center = center * self.center_positions  # False: montage centered upstream
        source = (source - center[:, None]) / _SCALE_M
        detector = (detector - center[:, None]) / _SCALE_M
        geometry = torch.cat([(source + detector) / 2, detector - source], -1) * weight
        n_pairs = self.chromophore_idx.shape[1]
        # (B, 2, n_latent_sources, n_patches, D) -> (B, tokens, D)
        return _in_chunks(self._encode, n_pairs, stacked, geometry, channel_valid)

    def _encode(
        self, x: torch.Tensor, geometry: torch.Tensor, channel_valid: torch.Tensor
    ) -> torch.Tensor:
        mask = channel_valid.repeat(1, 2)  # x is stacked: HbO pairs, then HbR pairs
        out = self.encoder.encode(x, geometry=geometry, ch_mask=mask)
        return out["foundation"].flatten(1, 3)


class JungMae(BaseBrainModelConfig):
    """Jung-MAE: braindecode's ``JungMAE``, the GeoNIRS authors' implementation of the
    masked autoencoder of Jung, Lee and An (BCI 2025), with their released
    ``jung_mae.pt`` (braindecode's copy on the Hugging Face Hub).

    HbO and HbR are paired by channel name; the model returns the encoder's tokens,
    each followed by the code of its pair,
    ``(B, n_pairs * n_patches, encoder_dim + pair_code_dim)``, zero for the pairs a
    recording lacks.

    Parameters
    ----------
    pretrained : bool
        Load the checkpoint; ``False`` keeps the random initialization.
    pair_code_dim : int
        Width of a fixed sinusoidal code of the pair index appended to each token
        (0: none).  The encoder sees no channel position, and the authors' flatten
        head tells the pairs apart by their place in its input: a probe that pools
        the tokens can do so only through this code.
    """

    pretrained: bool = True
    pair_code_dim: int = 0

    def build(
        self,
        n_temporal_samples: int,
        ch_names: list[str] | None,
        frequency: float | None = None,
    ) -> nn.Module:
        from braindecode.functional import sinusoidal_positional_encoding
        from braindecode.models import JungMAE

        checkpoint = "jung_mae" if self.pretrained else None
        # the checkpoint's architecture is braindecode's default
        args = JungMAE, checkpoint, n_temporal_samples, ch_names, frequency
        encoder, chromophore_idx = _geonirs_encoder(*args)
        n_pairs = chromophore_idx.shape[1]
        code = torch.zeros(n_pairs, 0)
        if self.pair_code_dim > 0:
            code = sinusoidal_positional_encoding(n_pairs, self.pair_code_dim)
        return JungMaeModel(encoder, chromophore_idx, code)


class JungMaeModel(_PairedEncoder):
    """``nn.Module`` implementation of :class:`JungMae`."""

    pair_code: torch.Tensor

    def __init__(
        self, encoder: nn.Module, chromophore_idx: torch.Tensor, pair_code: torch.Tensor
    ) -> None:
        super().__init__(encoder, chromophore_idx)
        self.register_buffer("pair_code", pair_code, persistent=False)

    def forward(
        self, x: torch.Tensor, channel_positions: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``(B, C, T)`` signals -> ``(B, n_pairs * n_patches, encoder_dim +
        pair_code_dim)``.  The positions, when the dataset has them, only mark the
        channels a recording lacks: missing samples, as braindecode's ``ch_mask``, so
        the tokens of their pairs are zero, code included."""
        order = self.chromophore_idx.flatten()  # HbO pairs, then HbR pairs
        stacked = x[:, order]
        if channel_positions is not None:
            missing = (channel_positions[:, order] == INVALID_POS_VALUE).all(-1)
            # a recording without any position (its dataset has none): every channel is read
            missing &= ~missing.all(-1, keepdim=True)
            stacked = stacked.masked_fill(missing.unsqueeze(-1), float("nan"))
        tokens = _in_chunks(self._encode, self.chromophore_idx.shape[1], stacked)
        n_patches = tokens.shape[1] // len(self.pair_code)
        code = self.pair_code.repeat_interleave(n_patches, 0).to(tokens.dtype)
        present = tokens.abs().amax(-1, keepdim=True) > 0
        return torch.cat([tokens, present * code], -1)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder.encode(x)["foundation"].flatten(1, 2)
