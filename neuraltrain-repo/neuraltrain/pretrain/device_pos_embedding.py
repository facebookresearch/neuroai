# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Positional embeddings of MEG sensors (position, direction and coil class, or name)
and of iEEG channels (position, region and type).

The MEG embeddings pair with ``neuralset.extractors.MegChannelPositions`` (or
:class:`.extractors.MegChannelNames` for the name encoding), the iEEG ones with
:class:`.extractors.ChannelFeatures`, whose ``FEATURE_LAYOUT`` sets the column counts;
importing this module registers both extractors.
"""

import functools
import typing as tp

import torch
from torch import nn

from neuralset.extractors import ChannelType, MegChannelPositions
from neuralset.extractors.channels import DKT_ATLAS

from . import extractors, named
from .pos_embedding import (
    ChannelPositionEmbeddings,
    _ChannelPositionEmbeddingModule,
    _PositionalEmbeddingModule,
)


def _meg_sensor_columns(
    tokens: named.NamedTensor, dim_name: str, n_features: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the float32 sensor columns of ``dim_name`` and its invalid-channel mask."""
    from neuralset.extractors import ChannelPositions

    positions = tokens.dim_positions.get(dim_name)
    if positions is None:
        raise ValueError(f"MEG sensor embeddings require positions for {dim_name!r}")
    if positions.ndim != 3 or positions.shape[-1] != n_features:
        raise ValueError(
            f"MEG sensor embeddings expected positions of shape (batch, channels, "
            f"{n_features}), got {tuple(positions.shape)}"
        )
    positions = positions.to(device=tokens.tensor.device, dtype=torch.float32)
    return positions, (positions == ChannelPositions.INVALID_VALUE).all(dim=-1)


def _add_channel_embedding(
    tokens: named.NamedTensor,
    dim_name: str,
    embedding: torch.Tensor,  # (batch, channels, hidden)
) -> named.NamedTensor:
    """Add a per-channel embedding to every token of that channel."""
    other_dims = tokens.dims_except(named.BATCH, dim_name, named.HIDDEN)
    aligned = tokens.align_to(named.BATCH, dim_name, *other_dims, named.HIDDEN)
    shape = (*embedding.shape[:2], *([1] * len(other_dims)), embedding.shape[-1])
    embedding = embedding.to(tokens.tensor.dtype).reshape(shape)
    summed = aligned.like(aligned.tensor + embedding)
    return tokens.like(summed.align_to(*tokens.dims).tensor)


class _MegSensorEmbeddingModule(_ChannelPositionEmbeddingModule):
    """Fourier embeddings of position and direction, learned coil-class ones."""

    def __init__(
        self,
        hidden: int,
        n_geometry_features: int,
        coordinate_scale: float,
        min_frequency: float,
        max_frequency: float,
        n_coil_classes: int,
    ) -> None:
        super().__init__(
            hidden=hidden,
            n_spatial_dims=n_geometry_features,
            coordinate_scale=coordinate_scale,
            min_frequency=min_frequency,
            max_frequency=max_frequency,
        )
        self.n_coil_classes = n_coil_classes
        self.coil_class_proj = nn.Linear(n_coil_classes, hidden, bias=False)

    def add(
        self,
        tokens: named.NamedTensor,
        dim_name: str,
    ) -> named.NamedTensor:
        n_geometry = self.n_spatial_dims
        positions, invalid = _meg_sensor_columns(
            tokens, dim_name, n_geometry + self.n_coil_classes
        )
        geometry = tokens.dim_positions[dim_name][..., :n_geometry]
        dim_positions = {**tokens.dim_positions, dim_name: geometry}
        out = super().add(
            tokens.like(tokens.tensor, dim_positions=dim_positions), dim_name
        )
        coil = positions[..., n_geometry:].to(self.coil_class_proj.weight.dtype)
        embedding = self.coil_class_proj(coil).masked_fill(invalid.unsqueeze(-1), 0.0)
        return _add_channel_embedding(tokens.like(out.tensor), dim_name, embedding)


class _MegSensorXyzEmbeddingModule(_PositionalEmbeddingModule):
    """The fixed Fourier embedding of the position alone (``positions``), as other
    devices', plus a learned linear one of direction and coil class."""

    def __init__(
        self,
        hidden: int,
        n_spatial_dims: int,
        n_direction_features: int,
        n_coil_classes: int,
        coordinate_scale: float,
        min_frequency: float,
        max_frequency: float,
        unknown_position: bool = False,
    ) -> None:
        super().__init__()
        self.n_spatial_dims = n_spatial_dims
        self.n_sensor_features = n_direction_features + n_coil_classes
        self.positions = _ChannelPositionEmbeddingModule(
            hidden=hidden,
            n_spatial_dims=n_spatial_dims,
            coordinate_scale=coordinate_scale,
            min_frequency=min_frequency,
            max_frequency=max_frequency,
            unknown_position=unknown_position,
        )
        self.sensor_proj = nn.Linear(self.n_sensor_features, hidden, bias=False)

    def add(
        self,
        tokens: named.NamedTensor,
        dim_name: str,
    ) -> named.NamedTensor:
        n_xyz = self.n_spatial_dims
        positions, invalid = _meg_sensor_columns(
            tokens, dim_name, n_xyz + self.n_sensor_features
        )
        xyz = tokens.dim_positions[dim_name][..., :n_xyz]
        dim_positions = {**tokens.dim_positions, dim_name: xyz}
        out = self.positions.add(
            tokens.like(tokens.tensor, dim_positions=dim_positions), dim_name
        )
        embedding = self.sensor_proj(
            positions[..., n_xyz:].to(self.sensor_proj.weight.dtype)
        )
        embedding = embedding.masked_fill(invalid.unsqueeze(-1), 0.0)
        return _add_channel_embedding(tokens.like(out.tensor), dim_name, embedding)


class _MegSensorMlpEmbeddingModule(_PositionalEmbeddingModule):
    """Learned sensor embeddings following BrainOmni's sensor encoder.

    An MLP embeds position and direction, a linear layer the coil-class one-hot;
    their sum goes through a residual feed-forward block and an RMSNorm.
    """

    def __init__(
        self,
        hidden: int,
        n_spatial_dims: int,
        n_direction_features: int,
        n_coil_classes: int,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.n_geometry_features = n_spatial_dims + n_direction_features
        self.n_coil_classes = n_coil_classes
        self.geometry_mlp = nn.Sequential(
            nn.Linear(self.n_geometry_features, hidden // 2),
            nn.SELU(),
            nn.Linear(hidden // 2, hidden),
        )
        self.coil_class_proj = nn.Linear(n_coil_classes, hidden, bias=False)
        self.aggregate_mlp = nn.Sequential(
            nn.Linear(hidden, 4 * hidden),
            nn.SELU(),
            nn.Linear(4 * hidden, hidden),
        )
        self.norm = nn.RMSNorm(hidden, eps=1e-6)

    def add(
        self,
        tokens: named.NamedTensor,
        dim_name: str,
    ) -> named.NamedTensor:
        n_geometry = self.n_geometry_features
        positions, invalid = _meg_sensor_columns(
            tokens, dim_name, n_geometry + self.n_coil_classes
        )
        if tokens.size(named.HIDDEN) != self.hidden:
            raise ValueError(
                f"MegSensorEmbeddings was built for hidden={self.hidden}, "
                f"got {tokens.size(named.HIDDEN)}"
            )
        positions = positions.to(self.coil_class_proj.weight.dtype)
        embedding = self.geometry_mlp(positions[..., :n_geometry])
        embedding = embedding + self.coil_class_proj(positions[..., n_geometry:])
        embedding = self.norm(embedding + self.aggregate_mlp(embedding))
        embedding = embedding.masked_fill(invalid.unsqueeze(-1), 0.0)
        return _add_channel_embedding(tokens, dim_name, embedding)


class _MegChannelNameEmbeddingModule(_PositionalEmbeddingModule):
    """Learned embedding per channel name, indexed by a hashed name id."""

    def __init__(self, hidden: int, n_spatial_dims: int, n_name_buckets: int) -> None:
        super().__init__()
        self.n_spatial_dims = n_spatial_dims
        self.n_name_buckets = n_name_buckets
        self.name_embed = nn.Embedding(n_name_buckets, hidden)
        nn.init.normal_(self.name_embed.weight, std=0.02)

    def add(
        self,
        tokens: named.NamedTensor,
        dim_name: str,
    ) -> named.NamedTensor:
        positions, invalid = _meg_sensor_columns(
            tokens, dim_name, self.n_spatial_dims + 1
        )
        ids = positions[..., self.n_spatial_dims].long() % self.n_name_buckets
        embedding = self.name_embed(ids.masked_fill(invalid, 0))
        embedding = embedding.masked_fill(invalid.unsqueeze(-1), 0.0)
        return _add_channel_embedding(tokens, dim_name, embedding)


class MegSensorEmbeddings(ChannelPositionEmbeddings):
    """Embeddings of MEG sensor position, direction and coil class.

    Expects positions from ``neuralset.extractors.MegChannelPositions``, laid out
    as ``[position, direction, coil class]``, except for ``encoding="name"``.
    ``encoding`` selects how the ``n_spatial_dims`` position and
    ``n_direction_features`` direction columns are embedded:

    - ``"fourier"``: the fixed Fourier embedding of
      :class:`ChannelPositionEmbeddings`, shared by position and direction (which
      suits positions centered and scaled per recording), plus a learned linear
      embedding of the ``n_coil_classes`` one-hot columns;
    - ``"xyz"``: the fixed Fourier embedding of the position alone, the
      :class:`ChannelPositionEmbeddings` of the same settings that other devices use
      (so that a sensor and, e.g., an EEG electrode at the same place share a position
      code, with positions in one frame such as ``coord_frame="mni"``), plus a
      learned linear embedding of the direction and coil-class columns;
    - ``"mlp"``: BrainOmni's sensor encoder (arXiv:2505.18185), where an MLP embeds
      position and direction, a linear layer the coil class, and their sum goes
      through a residual feed-forward block and an RMSNorm. The Fourier fields are
      unused;
    - ``"name"``: positions from ``.extractors.MegChannelNames``, laid out as
      ``[position, name id]``; a learned embedding table indexed by the name id
      modulo ``n_name_buckets``. Position is not embedded.

    Column counts default to the extractor's ``FEATURE_LAYOUT``.
    """

    encoding: tp.Literal["fourier", "xyz", "mlp", "name"] = "fourier"
    n_spatial_dims: int = MegChannelPositions.FEATURE_LAYOUT["position"]
    n_direction_features: int = MegChannelPositions.FEATURE_LAYOUT["direction"]
    n_coil_classes: int = MegChannelPositions.FEATURE_LAYOUT["coil_class"]
    n_name_buckets: int = 4096

    def build(
        self,
        hidden: int,
        token_frequency: float | None = None,
        source_frequency: float | None = None,
    ) -> _PositionalEmbeddingModule:
        del token_frequency, source_frequency
        if self.encoding == "name":
            return _MegChannelNameEmbeddingModule(
                hidden=hidden,
                n_spatial_dims=extractors.MegChannelNames.FEATURE_LAYOUT["position"],
                n_name_buckets=self.n_name_buckets,
            )
        if self.encoding == "xyz":
            return _MegSensorXyzEmbeddingModule(
                hidden=hidden,
                n_spatial_dims=self.n_spatial_dims,
                n_direction_features=self.n_direction_features,
                n_coil_classes=self.n_coil_classes,
                coordinate_scale=self.coordinate_scale,
                min_frequency=self.min_frequency,
                max_frequency=self.max_frequency,
                unknown_position=self.unknown_position,
            )
        if self.encoding == "mlp":
            return _MegSensorMlpEmbeddingModule(
                hidden=hidden,
                n_spatial_dims=self.n_spatial_dims,
                n_direction_features=self.n_direction_features,
                n_coil_classes=self.n_coil_classes,
            )
        return _MegSensorEmbeddingModule(
            hidden=hidden,
            n_geometry_features=self.n_spatial_dims + self.n_direction_features,
            coordinate_scale=self.coordinate_scale,
            min_frequency=self.min_frequency,
            max_frequency=self.max_frequency,
            n_coil_classes=self.n_coil_classes,
        )


# background and scattered lesions: no centroid, never interpolated from or to
UNLOCATED_LABELS = ("Unknown", "non-WM-hypointensities")
# FreeSurfer 7 names of the labels MNE's LUT still calls by their FreeSurfer 6 name
_LUT_NAMES = {
    "Left-Thalamus": "Left-Thalamus-Proper",
    "Right-Thalamus": "Right-Thalamus-Proper",
}


@functools.cache
def dkt_centroids() -> dict[str, list[float]]:
    """MNI152 centroid (mm, rounded to 0.01) of every :data:`DKT_ATLAS` label but
    :data:`UNLOCATED_LABELS`, from MNE's fsaverage ``aparc+aseg.mgz``, whose Desikan
    parcels hold every DKT one."""
    import mne
    import nibabel
    import numpy as np

    from neuralfetch.utils.fnirs_placement import MNI152_TO_MNI305

    path = mne.datasets.fetch_fsaverage(verbose=False) / "mri" / "aparc+aseg.mgz"
    image = nibabel.load(path)
    assert isinstance(image, nibabel.MGHImage)
    data = np.asarray(image.dataobj)
    voxels = np.argwhere(data > 0)
    codes = data[tuple(voxels.T)].astype(np.int64)
    counts = np.bincount(codes)
    sums = np.stack([np.bincount(codes, weights=column) for column in voxels.T], axis=1)
    lut, _ = mne.read_freesurfer_lut()
    # fsaverage's scanner RAS is MNI305
    to_mni152 = np.linalg.inv(MNI152_TO_MNI305) @ image.affine
    centroids = {}
    for label in DKT_ATLAS:
        if label in UNLOCATED_LABELS:
            continue
        code = lut[_LUT_NAMES.get(label, label)]
        if code >= len(counts) or not counts[code]:
            raise ValueError(f"{path} holds no voxel of the DKT_ATLAS label {label!r}")
        mm = nibabel.affines.apply_affine(to_mni152, sums[code] / counts[code])
        centroids[label] = [round(float(c), 2) for c in mm]
    return centroids


class _ChannelFeatureEmbeddingModule(_PositionalEmbeddingModule):
    """Runtime module of :class:`ChannelFeatureEmbeddings`."""

    def __init__(
        self,
        hidden: int,
        positions: _ChannelPositionEmbeddingModule,
        n_regions: int,
        region_centroids: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.positions = positions
        self.n_regions = n_regions
        self.region_centroids: torch.Tensor | None
        # shape: (n_regions, 3), NaN for UNLOCATED_LABELS
        self.register_buffer("region_centroids", region_centroids, persistent=False)
        # last row: learned embedding of an unknown region / type
        self.region_embed = nn.Embedding(n_regions + 1, hidden)
        self.type_embed = nn.Embedding(len(ChannelType.CH_TYPES) + 1, hidden)
        for embed in (self.region_embed, self.type_embed):
            nn.init.normal_(embed.weight, std=0.02)

    @staticmethod
    def _ids_embedding(embed: nn.Embedding, ids: torch.Tensor) -> torch.Tensor:
        """Mean of the embeddings of the known ``(..., k)`` *ids*, else the
        unknown embedding."""
        unknown = embed.num_embeddings - 1
        known = ids != extractors.ChannelFeatures.INVALID_VALUE
        ids = ids.long().masked_fill(~known, unknown)
        if known.any() and int(ids[known].max()) >= unknown:
            raise ValueError(
                f"channel feature id {int(ids[known].max())} outside the {unknown} "
                f"known ids; set n_regions to len(ChannelFeatures.atlas)"
            )
        weight = known.float()
        weight[..., 0] += ~known.any(-1)
        weight = weight / weight.sum(-1, keepdim=True)
        return (embed(ids) * weight.unsqueeze(-1)).sum(-2)

    @torch.no_grad()
    def _interpolate(self, features: torch.Tensor) -> torch.Tensor:
        """*features* with a region-only channel placed at the mean centroid of
        its regions; a position-only channel keeps an unknown region."""
        assert self.region_centroids is not None
        invalid = extractors.ChannelFeatures.INVALID_VALUE
        n_position = extractors.ChannelFeatures.FEATURE_LAYOUT["position"]
        n_type = n_position + extractors.ChannelFeatures.FEATURE_LAYOUT["region"]
        positions = features[..., :n_position]
        regions = features[..., n_position:n_type]
        known_codes = regions != invalid
        centroids = self.region_centroids
        if known_codes.any() and int(regions[known_codes].max()) >= len(centroids):
            raise ValueError(
                f"channel feature id {int(regions[known_codes].max())} outside the "
                f"{len(centroids)} atlas labels with a centroid row"
            )
        located = ~centroids.isnan().any(-1)
        ids = regions.long().clamp(min=0)
        weight = (known_codes & located[ids]).float()
        n_located = weight.sum(-1)
        # shape: (B, C, K, 3) * (B, C, K, 1) -> (B, C, 3), K codes per channel
        mean = (centroids.nan_to_num()[ids] * weight.unsqueeze(-1)).sum(-2)
        mean = mean / n_located.clamp(min=1).unsqueeze(-1)
        has_position = (positions != invalid).any(-1) & (positions != 0).any(-1)
        out = features.clone()
        out[..., :n_position][~has_position] = invalid  # zero_unknown's zeros too
        fill = ~has_position & (n_located > 0)
        out[..., :n_position][fill] = mean[fill]
        return out

    def add(
        self,
        tokens: named.NamedTensor,
        dim_name: str,
    ) -> named.NamedTensor:
        features = tokens.dim_positions.get(dim_name)
        if features is None or features.ndim != 3:
            raise ValueError(
                f"ChannelFeatureEmbeddings requires (batch, channels, "
                f"{extractors.ChannelFeatures.N_FEATURES}) positions for {dim_name!r} from "
                f"ChannelFeatures, got "
                f"{None if features is None else tuple(features.shape)}"
            )
        if features.shape[-1] != extractors.ChannelFeatures.N_FEATURES:
            raise ValueError(
                f"ChannelFeatureEmbeddings expected {extractors.ChannelFeatures.FEATURE_LAYOUT} "
                f"columns for {dim_name!r}, got {features.shape[-1]}; set the "
                f"patchifier's position_extractor to ChannelFeatures"
            )
        features = features.to(device=tokens.tensor.device, dtype=torch.float32)
        invalid = extractors.ChannelFeatures.INVALID_VALUE
        channels = (features != invalid).any(-1)  # not padding
        if self.region_centroids is not None:
            features = self._interpolate(features)
        n_position = extractors.ChannelFeatures.FEATURE_LAYOUT["position"]
        n_type = n_position + extractors.ChannelFeatures.FEATURE_LAYOUT["region"]
        positions = features[..., :n_position]
        if self.positions.unknown is not None:  # a channel without a position: unknown
            located = (positions != invalid).any(-1) & (positions != 0).any(-1)
            positions = positions.masked_fill((channels & ~located).unsqueeze(-1), 0.0)
        dim_positions = {**tokens.dim_positions, dim_name: positions}
        out = self.positions.add(
            tokens.like(tokens.tensor, dim_positions=dim_positions), dim_name
        )
        out = tokens.like(out.tensor)
        embedding = self._ids_embedding(
            self.region_embed, features[..., n_position:n_type]
        ) + self._ids_embedding(self.type_embed, features[..., n_type : n_type + 1])
        other_dims = out.dims_except(named.BATCH, dim_name, named.HIDDEN)
        aligned = out.align_to(named.BATCH, dim_name, *other_dims, named.HIDDEN)
        shape = (*embedding.shape[:2], *([1] * len(other_dims)), embedding.shape[-1])
        summed = aligned.like(aligned.tensor + embedding.to(out.tensor.dtype).view(shape))
        return out.like(summed.align_to(*out.dims).tensor)


class ChannelFeatureEmbeddings(ChannelPositionEmbeddings):
    """Embeddings of the channel features of :class:`.extractors.ChannelFeatures`.

    Sums the fixed Fourier embedding of the channel's position (as
    :class:`ChannelPositionEmbeddings`, where the channel has one), a learned
    embedding of its region (one row per label of the extractor's ``atlas``,
    ``n_regions`` long; the mean of both hemispheres' rows for a hemisphere-less
    label) and a learned embedding of its type; an unknown region or type takes
    its own learned embedding.

    ``interpolate=True`` places a region-only channel at the mean MNI152
    centroid of its regions (both hemispheres' for a hemisphere-less label), from
    the fixed centroids of the :data:`DKT_ATLAS` labels (:func:`dkt_centroids`).
    A position-only channel keeps an unknown region: studies label their contacts
    themselves (their own labels crosswalked to ``DKT_ATLAS``, else the
    parcellation voxel nearest an MNI position), which a nearest centroid would
    only approximate, and wrongly for positions in a native space. A position is
    missing where it is ``INVALID_VALUE`` or all zeros (``zero_unknown=True``),
    and becomes ``INVALID_VALUE`` where no region fills it in. ``position_factor``
    is the ``factor`` the :class:`ChannelFeatures` positions (meters) were scaled by.
    """

    n_spatial_dims: int = extractors.ChannelFeatures.FEATURE_LAYOUT["position"]
    n_regions: int = len(DKT_ATLAS)
    interpolate: bool = False
    position_factor: float = 1.0

    def model_post_init(self, __context: object) -> None:
        super().model_post_init(__context)
        if self.n_spatial_dims != extractors.ChannelFeatures.FEATURE_LAYOUT["position"]:
            raise ValueError(
                f"ChannelFeatures rows hold {extractors.ChannelFeatures.FEATURE_LAYOUT['position']} "
                f"coordinates, got n_spatial_dims={self.n_spatial_dims}"
            )
        if self.n_regions <= 0:
            raise ValueError(f"n_regions must be positive, got {self.n_regions}")
        if self.interpolate and self.n_regions != len(DKT_ATLAS):
            raise ValueError(
                f"interpolate requires n_regions={len(DKT_ATLAS)} (DKT_ATLAS), "
                f"the labels dkt_centroids locates, got {self.n_regions}"
            )

    def build(
        self,
        hidden: int,
        token_frequency: float | None = None,
        source_frequency: float | None = None,
    ) -> _PositionalEmbeddingModule:
        del token_frequency, source_frequency
        positions = _ChannelPositionEmbeddingModule(
            hidden=hidden,
            n_spatial_dims=self.n_spatial_dims,
            coordinate_scale=self.coordinate_scale,
            min_frequency=self.min_frequency,
            max_frequency=self.max_frequency,
            unknown_position=self.unknown_position,
        )
        centroids = None
        if self.interpolate:
            mm = dkt_centroids()
            nan = [float("nan")] * self.n_spatial_dims
            rows = [mm.get(label, nan) for label in DKT_ATLAS]
            centroids = torch.tensor(rows) * self.position_factor / 1000
        return _ChannelFeatureEmbeddingModule(
            hidden=hidden,
            positions=positions,
            n_regions=self.n_regions,
            region_centroids=centroids,
        )
