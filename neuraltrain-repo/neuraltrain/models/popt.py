# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import typing as tp

import pydantic
import torch
from torch import nn

from neuraltrain.models.base import (
    BaseBrainDecodeModel,
    BaseBrainModelConfig,
    BrainModelBuildContext,
)
from neuraltrain.models.common import INVALID_POS_VALUE, real_channels

logger = logging.getLogger(__name__)


class _FrozenChannelFeatures(nn.Module):
    """Runs ``encoder`` frozen, in eval mode, on each real channel alone.

    Returns the ``(B, n_chans, D)`` stack of its per-channel embeddings, zero for
    the channels that are zero over the window.
    """

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()

    def train(self, mode: bool = True) -> "_FrozenChannelFeatures":
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(
        self, x: torch.Tensor, channel_spectra: torch.Tensor | None = None
    ) -> torch.Tensor:
        real = real_channels(x)
        spectra = None if channel_spectra is None else channel_spectra[real].unsqueeze(1)
        kwargs = {} if spectra is None else {"channel_spectra": spectra}
        with torch.no_grad():
            features = self.encoder(x[real].unsqueeze(1), **kwargs)  # (n_real, D)
        out = features.new_zeros(*x.shape[:2], features.shape[-1])
        out[real] = features
        return out


class _PopTWrapper(nn.Module):
    """Runs a braindecode ``PopulationTransformer`` on the batch's electrode positions.

    ``coord_offset - (x, z, y) * coord_scale``, rounded, become PopT's integer
    (left, inferior, posterior) coordinates, zero for the channels the montage
    could not place and for those outside PopT's coordinate table (with a warning).
    Channels that are zero over the window (``channel_order: per_recording``
    zero-pads a batch to its widest recording) are masked through ``ch_mask``.
    Without ``channel_positions`` the model's build-time coordinates are used.
    ``channel_spectra`` goes to the feature encoder.  With ``encoder_only`` the
    output is PopT's CLS and electrode tokens instead of the head's.
    """

    def __init__(
        self,
        model: nn.Module,
        encoder_only: bool,
        coord_scale: float,
        coord_offset: tuple[float, float, float],
        features: nn.Module | None = None,
    ):
        super().__init__()
        self.features = features
        self.model = model
        self.encoder_only = encoder_only
        self.coord_scale = coord_scale
        self.coord_offset = coord_offset
        self._warned = False

    def _coords(self, channel_positions: torch.Tensor) -> torch.Tensor:
        if channel_positions.shape[-1] != 3:
            raise ValueError(
                f"PopT reads 3D electrode positions, got channel_positions of shape "
                f"{tuple(channel_positions.shape)}; set ChannelPositions(n_spatial_dims=3, "
                f"normalize=None, include_ref_eeg=False)"
            )
        unplaced = (channel_positions == INVALID_POS_VALUE).all(dim=-1)
        # (right, anterior, superior) -> (left, inferior, posterior)
        scaled = channel_positions[..., [0, 2, 1]] * self.coord_scale
        lip = scaled.new_tensor(self.coord_offset) - scaled
        coords = lip.round().long()
        max_len: int = self.model.max_len  # type: ignore[assignment]
        outside = ((coords < 0) | (coords >= max_len)).any(dim=-1) & ~unplaced
        if bool(outside.any()) and not self._warned:
            logger.warning(
                "%d contacts outside PopT's coordinate table [0, %d] (coord_offset=%s - "
                "channel_positions (x, z, y) * coord_scale=%s) count as unplaced: their "
                "positions are not in the MNI frame the table spans",
                int(outside.sum()),
                max_len - 1,
                self.coord_offset,
                self.coord_scale,
            )
            self._warned = True
        return coords.masked_fill((unplaced | outside).unsqueeze(-1), 0)

    def forward(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor | None = None,
        channel_spectra: torch.Tensor | None = None,
    ) -> torch.Tensor:
        real = real_channels(x)
        if self.features is not None:
            x = self.features(x, channel_spectra)
        coords = None if channel_positions is None else self._coords(channel_positions)
        ch_mask = None if bool(real.all()) else real
        if self.encoder_only:
            out = self.model(x, coords=coords, return_features=True, ch_mask=ch_mask)
            # CLS first: PopT's own read-out
            return torch.cat([out["cls_token"][:, None, None], out["tokens"]], dim=1)
        return self.model(x, coords=coords, ch_mask=ch_mask)


class NtPopulationTransformer(BaseBrainDecodeModel):
    """Config for the braindecode PopulationTransformer (PopT) model.

    PopT aggregates one feature vector per electrode and reads any channel
    count.  Without ``feature_encoder`` the input itself is that vector
    (``n_times`` is its width); with one, the encoder runs frozen on each real
    channel of the raw signal alone, and its embedding is fed to PopT.  The
    pretrained checkpoint reads 768-dim BrainBERT features.  Without
    ``n_outputs`` the head is replaced by an identity and the model returns the
    CLS token followed by the electrode tokens, ``(B, 1 + n_chans, 1,
    hidden_dim)``, zero for padded channels.  The pretrained weights state no
    license (the authors' repository has none).

    Parameters
    ----------
    feature_encoder : BaseBrainModelConfig or None
        Brain model whose encoder-only output for one channel is a
        ``(B, n_features)`` embedding, e.g. ``NtBrainBERT(encoder_output="features")``.
    coord_scale : float
        Factor applied to ``channel_positions`` before rounding them to PopT's
        integer coordinates.  The default reads meters
        (``ChannelPositions(normalize=None)``, not its min-max default) as
        millimetres, as braindecode's ``coord_units="m"``.
    coord_offset : tuple of float
        PopT was pretrained on voxel indices along left, inferior and
        posterior: a position ``(x, y, z)`` (right, anterior, superior)
        becomes ``coord_offset - (x, z, y) * coord_scale``.  The default is
        the mean of ``L + x``, ``I + z`` and ``P + y`` over its pretraining
        data's contacts, with ``(x, y, z)`` their MNI152 mm.
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.PopulationTransformer"
    feature_encoder: BaseBrainModelConfig | None = None
    coord_scale: float = pydantic.Field(1000.0, gt=0)
    coord_offset: tuple[float, float, float] = (127.0, 119.0, 122.0)

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        chs_info: list[dict[str, tp.Any]] | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        features = None
        n_features = n_temporal_samples
        if self.feature_encoder is not None:
            features, n_features = _build_features(
                self.feature_encoder, n_temporal_samples, frequency
            )

        build_kwargs = self._bd_shape_kwargs(
            n_spatial_locations=n_spatial_locations,
            n_temporal_samples=n_features,
            n_outputs=n_outputs,
            chs_info=chs_info,
            frequency=frequency,
        )
        encoder_only = n_outputs is None
        build_kwargs["n_outputs"] = 1 if encoder_only else n_outputs

        model = self._construct(**build_kwargs)
        if model.n_times != n_features:
            raise ValueError(
                f"{self.from_pretrained_name!r} projects {model.n_times}-dim "
                f"electrode features, but gets {n_features} per channel; set a "
                f"feature_encoder emitting {model.n_times} (e.g. NtBrainBERT with "
                f"encoder_output='features') or drop from_pretrained_name"
            )
        if encoder_only:
            model.final_layer = nn.Identity()
        # torchinfo's summary cannot size the nested tensors of the eval fast path
        model.transformer_encoder.use_nested_tensor = False  # type: ignore[union-attr]
        return _PopTWrapper(
            model, encoder_only, self.coord_scale, self.coord_offset, features
        )


def _build_features(
    encoder: BaseBrainModelConfig,
    n_temporal_samples: int,
    frequency: float | None,
) -> tuple[_FrozenChannelFeatures, int]:
    """Build ``encoder`` frozen for one channel, with the embedding width it emits."""
    ctx = BrainModelBuildContext(
        n_spatial_locations=1,
        n_temporal_samples=n_temporal_samples,
        n_outputs=None,
        frequency=frequency,
    )
    features = _FrozenChannelFeatures(encoder.build_from_context(ctx))
    with torch.no_grad():
        shape = features.encoder(torch.randn(1, 1, n_temporal_samples)).shape
    if len(shape) != 2:
        raise ValueError(
            f"feature_encoder {type(encoder).__name__} returned {tuple(shape)} for "
            f"one channel; PopT needs one (B, n_features) embedding per channel, "
            f"so build it encoder-only with a pooled output (e.g. NtBrainBERT with "
            f"encoder_output='features')"
        )
    return features, shape[-1]
