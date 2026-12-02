# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import json
import logging
import typing as tp
from pathlib import Path

import mne
import numpy as np
import pydantic
import torch
from exca import MapInfra

from neuralset import utils
from neuralset.events import etypes

from . import batch_transforms
from ._atlases import DKT_ATLAS
from .base import BaseStatic
from .neuro import (
    DataframeOrEventsOrSegments,
    MegExtractor,
    MneRaw,
    MneTimedArray,
)

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def fsaverage_head_to_mni() -> np.ndarray:
    """4 x 4 transform (meters) from MNE's head frame to MNI305, the surface RAS
    coordinates of fsaverage: MNE's ``fsaverage-trans.fif``, which places the head
    frame's nasion and preauricular points on fsaverage's."""
    path = Path(mne.__file__).parent / "data" / "fsaverage" / "fsaverage-trans.fif"
    return np.array(mne.read_trans(path)["trans"], dtype=np.float64)


class _PerChannelStatic(BaseStatic):
    """One row per channel slot of ``neuro``, computed from each recording.

    Subclasses compute the rows of a recording's own channels in
    :meth:`_per_recording`. These are cached per recording and laid out on the
    channel slots of ``neuro`` at call time, so the cache does not depend on the
    recordings ``neuro`` was prepared on. Slots the recording lacks get
    ``INVALID_VALUE``.
    """

    event_types: tp.Literal["MneRaw", "Meg", "Eeg", "Ecg", "Emg", "Fnirs", "Ieeg"] = (
        "MneRaw"
    )
    neuro: MneRaw | None = None

    _neuro: MneRaw = pydantic.PrivateAttr()

    INVALID_VALUE: tp.ClassVar[float]

    infra: MapInfra = MapInfra(version="2")

    def model_post_init(self, log__: tp.Any) -> None:
        if self.neuro is not None:
            if self.event_types == "MneRaw":
                self.event_types = self.neuro.event_types
            if self.event_types != self.neuro.event_types:
                msg = f"event_types={self.event_types} must match "
                msg += f"neuro.event_types={self.neuro.event_types}."
                raise ValueError(msg)
            self._neuro = self.neuro
        super().model_post_init(log__)

    def build(self, neuro: MneRaw) -> tp.Self:
        return self.__class__(**{**self.model_dump(), "neuro": neuro})

    def prepare(self, obj: DataframeOrEventsOrSegments) -> None:
        events = self._event_types_helper.extract(obj)
        if not hasattr(self, "_neuro"):
            raise ValueError(
                "The neuro extractor is not set. Either set it in the config or call build."
            )
        self._neuro.prepare(events)  # Ensure the Raw objects have been precomputed
        super().prepare(events)

    def collate(self, outputs: batch_transforms.Outputs) -> dict[str, torch.Tensor]:
        if self._neuro.channel_order == "per_recording":
            outputs = batch_transforms.Padding(dim=0, value=self.INVALID_VALUE).run(
                outputs
            )
        return super().collate(outputs)

    def _exclude_from_cache_uid(self) -> list[str]:
        ex = super()._exclude_from_cache_uid()
        if not hasattr(self, "_neuro"):
            raise RuntimeError("Should not happen")
        return ex + [f"neuro.{n}" for n in self._neuro._exclude_from_cache_uid()]

    def _per_recording(self, event: etypes.MneRaw, ta: MneTimedArray) -> torch.Tensor:
        """Rows of the recording's channels, in the order of ``ta.ch_names``."""
        raise NotImplementedError

    @infra.apply(
        item_uid=lambda e: e.study_relative_path(),
        exclude_from_cache_uid="method:_exclude_from_cache_uid",
    )
    def _get_data(self, events: list[etypes.MneRaw]) -> tp.Iterator[torch.Tensor]:
        if not hasattr(self, "_neuro"):
            raise ValueError(
                "The neuro extractor is not set. Either set it in the config or call build."
            )
        for event, ta in zip(events, self._neuro._get_data(events)):
            yield self._per_recording(event, ta)

    def get_static(self, event: etypes.MneRaw) -> torch.Tensor:
        rows = next(self._get_data([event]))
        ch_names = next(self._neuro._get_data([event])).ch_names
        channel_idx = self._neuro._get_channels(ch_names)  # first: fills an empty map
        n_slots = self._neuro._n_channel_slots(len(ch_names))
        out = torch.full((n_slots, *rows.shape[1:]), self.INVALID_VALUE, dtype=rows.dtype)
        out[channel_idx] = rows
        return out


class ChannelPositions(_PerChannelStatic):
    """Channel positions in 2D or 3D, extracted from a Raw object's mne.Info.

    3D positions (``n_spatial_dims=3``) are returned by default in MNE's **head coordinate
    frame**, which is defined by the LPA, RPA, and nasion fiducial landmarks (origin at the
    midpoint of LPA–RPA, x-axis toward RPA, y-axis toward nasion, z-axis upward). This holds
    regardless of whether positions come from a named standard montage or from the raw data's
    channel locations. MNE stores MEG sensor locations in the **device** (helmet) frame; they are
    mapped to the head frame with the recording's ``dev_head_t`` unless ``coord_frame="device"``.
    See https://mne.tools/stable/documentation/implementation.html#coordinate-systems for details.

    Note
    ----
    Temporary: this standalone extractor will be replaced by per-channel features computed by
    the neuro extractor itself, so that positions no longer need a separate extractor kept
    aligned with it.

    Parameters
    ----------
    neuro:
        Extractor that defines the preprocessing steps applied to the Raw objects.
        This can either be specified in the config, or built with the `build` method.
    n_spatial_dims: int
        Number of spatial dimensions (i.e. coordinates) to extract for each channel. For
        `n_spatial_dims=2`, the 2D projection of the channel positions as obtained through
        `mne.Layout` will be used. For `n_spatial_dims=3`, the 3D positions are extracted from
        a standard `mne.Montage` or from the recording's channel locations.
    layout_or_montage_name:
        Name of the Layout or Montage to use. See `mne.channels.read_layout()` for a list of valid
        layouts and `mne.channels.get_builtin_montages()` for standard montages. If not provided,
        the function will look for a layout in the `Raw.info` object or for a montage in the `Raw`
        object.
        **Note**: MNE's standard montages are only for EEG systems; MEG montages must be loaded from
        the raw data.
    include_ref_eeg:
        If True, additionally try to extract the position of the anode of bipolar EEG channel (e.g.
        for the channel name "P3-Cz", return position of both "P3" and "Cz"), yielding and output
        of shape (n_channels, n_spatial_dims * 2). If True, `event_types` must be one of
        Eeg or Ieeg.
    normalize:
        Normalization of each recording's channel positions, computed over its valid channels.
        ``"min_max"`` rescales each dimension separately to [0, 1], which distorts the geometry.
        ``"center_and_scale"`` subtracts the mean position and divides by
        ``sqrt(n_spatial_dims * mean squared norm)``, as in BrainOmni (arXiv:2505.18185), which
        preserves the geometry. ``None`` keeps 2D positions in the arbitrary units of the
        mne.Layout projection and 3D positions in meters (approximately in [-0.1, 0.1]). Booleans
        are accepted for backward compatibility: ``True`` is ``"min_max"`` and ``False`` is
        ``None``.
    factor:
        Factor to scale the channel positions by, after ``normalize``. E.g. set it to 10.0 to get
        3D coordinates in decimeters, which yields values approximately in the range [-1, 1].
    coord_frame:
        Frame of 3D positions. ``"head"`` maps MEG sensors (``mag``, ``grad`` and ``ref_meg``
        channels read from the recording's channel locations) to the head frame with each
        recording's ``dev_head_t`` (positions through the full transform, coil orientations
        through its rotation), so that they follow the head pose and share the frame of EEG
        electrodes; other channels are always in the head frame. Recordings without
        ``dev_head_t`` stay in the device frame, with a warning, and MEG neuro caches written
        before neuralset stored ``dev_head_t`` raise an error. ``"device"`` keeps the frame of
        the MEG helmet, in which a sensor has the same coordinates in every recording of a
        system, wherever the head sits. ``"mni"`` maps the head-frame positions of every
        channel (and the coil orientations of MEG sensors) to MNI305, the coordinates of
        fsaverage, in meters (:func:`fsaverage_head_to_mni`), so that positions compare across
        devices, montages and MNI-placed channels (e.g. intracranial contacts). It is exact for
        MNE's ``colin27_*`` (formerly ``standard_*``) and ``fsaverage_*`` montages, whose
        fiducials are fsaverage's, and a rigid approximation (head size ignored) for digitized
        positions and spherical templates (e.g. ``biosemi64``: about 2 cm off). It requires
        ``n_spatial_dims=3`` and ``normalize=None``. The MEG sensors of a recording without
        ``dev_head_t`` have no position in it.
    zero_unknown:
        If True, channels of the recording without a position are filled with 0 instead of
        ``INVALID_VALUE``. Padding channels (absent from the recording) keep ``INVALID_VALUE``.
    """

    n_spatial_dims: tp.Literal[2, 3] = 2
    layout_or_montage_name: str | None = None
    include_ref_eeg: bool = False
    normalize: tp.Literal["min_max", "center_and_scale"] | None = "min_max"
    factor: float = 1.0
    coord_frame: tp.Literal["head", "device", "mni"] = "head"
    zero_unknown: bool = False

    # Value to use for channels that are not found in the layout
    INVALID_VALUE: tp.ClassVar[float] = -0.1

    @pydantic.field_validator("normalize", mode="before")
    @classmethod
    def _normalize_from_bool(cls, value: tp.Any) -> tp.Any:
        if isinstance(value, bool):
            return "min_max" if value else None
        return value

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self.coord_frame == "mni" and (
            self.n_spatial_dims != 3 or self.normalize is not None
        ):
            raise ValueError(
                'coord_frame="mni" places 3D positions in an absolute frame: it requires '
                f"n_spatial_dims=3 and normalize=None, got {self.n_spatial_dims} and "
                f"{self.normalize!r}."
            )

        if self.neuro is not None:
            eegs = {"Eeg", "Ieeg"}
            if self.include_ref_eeg and self.neuro.event_types not in eegs:
                msg = "include_ref_eeg=True is only supported for events_types "
                msg += f"Eeg and Ieeg, got {self.event_types}."
                raise ValueError(msg)
            if self.n_spatial_dims == 2 and isinstance(self.neuro, MegExtractor):
                raise NotImplementedError(
                    "n_spatial_dims=2 is not supported for MEG data. "
                )

    def build(self, neuro: MneRaw) -> tp.Self:
        config = self.model_dump()
        config["neuro"] = neuro
        if config.get("include_ref_eeg") and neuro.event_types not in {"Eeg", "Ieeg"}:
            logger.warning(
                "include_ref_eeg=True is not supported for event_types=%s; "
                "overriding to False.",
                neuro.event_types,
            )
            config["include_ref_eeg"] = False
        return self.__class__(**config)

    def _get_layout_positions(self, ta: MneTimedArray) -> dict[str, list[float]]:
        if self.layout_or_montage_name is not None:
            layout = mne.channels.read_layout(self.layout_or_montage_name)
        else:
            try:
                layout = mne.find_layout(ta.to_info())
            except RuntimeError as err:
                msg = "No valid layout found. Please specify a layout to load with argument "
                msg += "`layout_name` or explicitly set a montage in the study class (e.g. with "
                msg += "`raw.set_montage()`)."
                raise ValueError(msg) from err

        mapping = {name: pos[:2].tolist() for name, pos in zip(layout.names, layout.pos)}
        return mapping

    def _get_ch_locs(self, ta: MneTimedArray) -> np.ndarray:
        """Channel ``loc`` arrays of a cached recording, of shape ``(n_channels, 12)``, with MEG
        sensors in the frame set by ``coord_frame``."""
        ch_locs = np.array(ta.header["ch_locs"], dtype=np.float64)
        if self.coord_frame == "device":
            return ch_locs
        # MNE stores the loc of MEG sensors in the device frame, and that of other
        # channels in the head frame; [0, 0, 0] positions are unknown
        known = ~np.all(ch_locs[:, :3] == 0, axis=1)
        moved = np.isin(ta.ch_types, ("mag", "grad", "ref_meg")) & known
        if moved.any():
            if "dev_head_t" not in ta.header:
                raise ValueError(
                    "The cached header of this MEG recording has no dev_head_t, likely "
                    "because it was written before neuralset stored it, so its sensors "
                    "cannot be mapped to the head frame. Recompute the neuro extractor "
                    "cache (e.g. by changing its infra.version), or set "
                    'coord_frame="device".'
                )
            if ta.header["dev_head_t"] is None and self.coord_frame == "mni":
                utils.warn_once(
                    "MEG recording without dev_head_t: its sensors have no position in "
                    "the MNI frame."
                )
                ch_locs[moved] = np.nan
            elif ta.header["dev_head_t"] is None:
                utils.warn_once(
                    "MEG recording without dev_head_t: its sensor locations stay in the "
                    "device frame."
                )
            else:
                trans = np.array(ta.header["dev_head_t"], dtype=np.float64)
                ch_locs[moved, :3] = mne.transforms.apply_trans(trans, ch_locs[moved, :3])
                ch_locs[moved, 3:] = mne.transforms.apply_trans(
                    trans, ch_locs[moved, 3:].reshape(-1, 3), move=False
                ).reshape(-1, 9)
        if self.coord_frame == "mni":
            to_mni = fsaverage_head_to_mni()
            ch_locs[known, :3] = mne.transforms.apply_trans(to_mni, ch_locs[known, :3])
            # coil orientations of MEG sensors turn with the frame
            ch_locs[moved, 3:] = mne.transforms.apply_trans(
                to_mni, ch_locs[moved, 3:].reshape(-1, 3), move=False
            ).reshape(-1, 9)
        return ch_locs

    def _get_positions_from_ch_locs(
        self, ta: MneTimedArray, ch_locs: np.ndarray | None = None
    ) -> dict[str, list[float]]:
        """Extract 3D channel positions from cached ch_locs, filtering out zero positions."""
        if ch_locs is None:
            ch_locs = self._get_ch_locs(ta)
        mapping: dict[str, list[float]] = {}
        for i, name in enumerate(ta.ch_names):
            loc = ch_locs[i, :3]
            # [0, 0, 0] means the position is unknown. This shouldn't happen for
            # MEG sensors or when ch_locs are properly set, but we filter
            # defensively for robustness.
            if not np.all(loc == 0):
                mapping[name] = loc.tolist()
        if not mapping:
            raise RuntimeError(
                "No valid channel positions found in the cached TimedArray header. "
                "Please specify a layout_or_montage_name."
            )
        return mapping

    def _get_montage_positions(
        self, ta: MneTimedArray, ch_locs: np.ndarray | None = None
    ) -> dict[str, list[float]]:
        if self.layout_or_montage_name is not None:
            montage = mne.channels.make_standard_montage(self.layout_or_montage_name)
            trans = mne.channels.compute_native_head_t(montage)["trans"]
            if self.coord_frame == "mni":
                trans = fsaverage_head_to_mni() @ trans
            ch_pos = montage.get_positions()["ch_pos"]
            # Standard montages shouldn't contain [0, 0, 0] positions, but we
            # filter defensively for consistency with _get_positions_from_ch_locs.
            mapping = {
                name: mne.transforms.apply_trans(trans, pos).tolist()
                for name, pos in ch_pos.items()
                if not np.all(pos == 0)
            }
            if not mapping:
                raise RuntimeError(
                    "No valid montage positions found (all positions were zero). "
                    "Please check the montage name."
                )
            return mapping
        return self._get_positions_from_ch_locs(ta, ch_locs)

    def _compute_positions(
        self, ta: MneTimedArray, ch_locs: np.ndarray | None = None
    ) -> torch.Tensor:
        """Get scaled channel positions from a cached MneTimedArray.

        Parameters
        ----------
        ta :
            Cached recording.
        ch_locs :
            Output of ``self._get_ch_locs(ta)``, computed if not provided.

        Returns
        -------
        torch.Tensor :
            Positions for each channel of the recording, in the order of ``ta.ch_names``,
            of shape (n_channels, n_spatial_dims). When including
            reference channel (self.include_ref_eeg is True), output shape is
            (n_channels, n_spatial_dims * 2) where each row contains the coordinates of the cathode
            channel followed by the coordinates of the anode.
        """
        pos_mapping: dict[str, list[float]] = {}
        is_meg = isinstance(self._neuro, MegExtractor)
        if self.n_spatial_dims == 2:
            pos_mapping = self._get_layout_positions(ta)
        elif self.n_spatial_dims == 3:
            if is_meg:
                pos_mapping = self._get_positions_from_ch_locs(ta, ch_locs)
            else:
                pos_mapping = self._get_montage_positions(ta, ch_locs)

        ta_ch_names = ta.ch_names
        ch_names: list[str] = []
        for ch_name in ta_ch_names:
            if self.include_ref_eeg:
                parts = ch_name.split("-", 1)
                ch_names.append(parts[0])
                ch_names.append(parts[1] if len(parts) == 2 else "")
            elif ch_name in pos_mapping:
                ch_names.append(ch_name)
            else:
                ch_names.append(ch_name.split("-")[0])
        valid_inds = [i for i, n in enumerate(ch_names) if n in pos_mapping]
        invalid_names = [n for n in ch_names if n and n not in pos_mapping]

        if not valid_inds:
            raise ValueError(
                f"No channel has valid positions: {ta_ch_names}. Positions come "
                f"from {self.layout_or_montage_name or 'the recording ch_locs'}; "
                "set layout_or_montage_name to a montage naming these channels, "
                "or to None to read them off the recording."
            )

        if len(valid_inds) < 0.1 * len(ch_names):
            unique_invalid_names = set(invalid_names)
            msg = f"Fewer than 10% of the channels have valid positions: {unique_invalid_names}."
            logger.warning(msg)

        positions = np.array(
            [
                (
                    pos_mapping[name]
                    if name in pos_mapping
                    else [np.nan] * self.n_spatial_dims
                )
                for name in ch_names
            ]
        )

        if self.normalize == "min_max":
            ptp = np.nanmax(positions, axis=0, keepdims=True) - np.nanmin(
                positions, axis=0, keepdims=True
            )
            if (ptp == 0.0).any():
                ptp[ptp == 0.0] = 1.0
            positions = (positions - np.nanmin(positions, axis=0, keepdims=True)) / ptp
        elif self.normalize == "center_and_scale":
            valid = ~np.isnan(positions).any(axis=1)
            positions -= positions[valid].mean(axis=0)
            sq_norm = (positions[valid] ** 2).sum(axis=1).mean()
            positions /= np.sqrt(self.n_spatial_dims * sq_norm)

        positions *= self.factor
        unknown_value = 0.0 if self.zero_unknown else self.INVALID_VALUE
        positions = np.nan_to_num(positions, nan=unknown_value)

        if self.include_ref_eeg:
            positions = positions.reshape(len(ta_ch_names), 2 * self.n_spatial_dims)
        return torch.from_numpy(positions).float()

    def _per_recording(self, event: etypes.MneRaw, ta: MneTimedArray) -> torch.Tensor:
        return self._compute_positions(ta)


class MegChannelPositions(ChannelPositions):
    """MEG channel positions augmented with sensor direction and coil class.

    Channels of a Neuromag triplet (one magnetometer, two planar gradiometers)
    share the same location, so positions alone cannot tell them apart. Each row
    is laid out as :attr:`FEATURE_LAYOUT`:

    - ``position`` (3): the 3D position of :class:`ChannelPositions`, in the frame
      set by ``coord_frame``. ``normalize`` defaults to ``"center_and_scale"``
      and cannot be ``"min_max"``, which would distort positions relative to
      directions;
    - ``direction`` (3): the gradient direction ``ex`` (``loc[3:6]``) for planar
      gradiometers and the coil normal ``ez`` (``loc[9:12]``) otherwise, which
      separates the three channels of a triplet, in the frame of ``position``;
    - ``coil_class`` (2): one-hot of the channel type over :attr:`COIL_CLASSES`.

    Everything is read from the neuro extractor's cached channel header, like
    :class:`ChannelPositions`. Channels without a valid position get
    ``INVALID_VALUE`` on the whole row; channels with a valid position but no
    finite coil orientation, or a type outside :attr:`COIL_CLASSES`, raise.
    """

    event_types: tp.Literal["Meg"] = "Meg"
    n_spatial_dims: tp.Literal[3] = 3
    normalize: tp.Literal["min_max", "center_and_scale"] | None = "center_and_scale"

    # MNE channel types of MEG head sensors. CTF and KIT axial gradiometers are
    # typed "mag", so they count as magnetometers here.
    COIL_CLASSES: tp.ClassVar[tuple[str, ...]] = ("mag", "grad")
    FEATURE_LAYOUT: tp.ClassVar[dict[str, int]] = {
        "position": 3,
        "direction": 3,
        "coil_class": len(COIL_CLASSES),
    }
    N_FEATURES: tp.ClassVar[int] = sum(FEATURE_LAYOUT.values())

    def model_post_init(self, log__: tp.Any) -> None:
        if self.neuro is not None and not isinstance(self.neuro, MegExtractor):
            raise ValueError(
                "MegChannelPositions requires a MegExtractor as neuro, got "
                f"{type(self.neuro).__name__}."
            )
        super().model_post_init(log__)
        if self.include_ref_eeg:
            raise ValueError("include_ref_eeg is not supported for MEG")
        if self.zero_unknown:
            raise ValueError(
                "zero_unknown=True is not supported for MegChannelPositions, which "
                "detects channels without a position by their INVALID_VALUE rows."
            )
        if self.normalize == "min_max":
            raise ValueError(
                "normalize='min_max' scales each axis separately, which distorts "
                "positions relative to coil directions; use 'center_and_scale' or None."
            )

    def _compute_positions(
        self, ta: MneTimedArray, ch_locs: np.ndarray | None = None
    ) -> torch.Tensor:
        if ch_locs is None:
            ch_locs = self._get_ch_locs(ta)
        positions = super()._compute_positions(ta, ch_locs)
        invalid = (positions == self.INVALID_VALUE).all(dim=-1)
        valid = ~invalid.numpy()
        ch_locs = ch_locs.astype(np.float32)
        missing = valid & ~np.isfinite(ch_locs[:, 3:12]).all(axis=1)
        if missing.any():
            names = [ta.ch_names[i] for i in np.flatnonzero(missing)]
            raise ValueError(
                f"{len(names)} MEG channels have no finite coil orientation "
                f"(e.g. {names[:5]}); the study should provide the full sensor "
                "geometry in each channel's loc."
            )
        ch_types = ta.ch_types
        unknown = {ch_types[i] for i in np.flatnonzero(valid)} - set(self.COIL_CLASSES)
        if unknown:
            raise ValueError(
                f"MEG channel types {sorted(unknown)} are not among {self.COIL_CLASSES}"
            )
        features = np.zeros((len(ta.ch_names), self.N_FEATURES - 3), np.float32)
        for i in np.flatnonzero(valid):
            is_grad = ch_types[i] == "grad"
            features[i, :3] = ch_locs[i, 3:6] if is_grad else ch_locs[i, 9:12]
            features[i, 3 + self.COIL_CLASSES.index(ch_types[i])] = 1.0
        out = torch.cat([positions, torch.from_numpy(features)], dim=-1)
        out[invalid] = self.INVALID_VALUE
        return out


class ChannelType(_PerChannelStatic):
    """Index in :attr:`CH_TYPES` of each channel's MNE type, from a Raw object's mne.Info.

    Channels whose type is not in :attr:`CH_TYPES` get :attr:`INVALID_VALUE`.

    Parameters
    ----------
    neuro:
        Extractor that defines the preprocessing steps applied to the Raw objects.
        This can either be specified in the config, or built with the `build` method.
    """

    CH_TYPES: tp.ClassVar[tuple[str, ...]] = (
        "eeg",
        "ecog",
        "seeg",
        "dbs",
        "mag",
        "grad",
        "eog",
        "ecg",
        "emg",
        "misc",
    )
    INVALID_VALUE: tp.ClassVar[int] = -1

    def _per_recording(self, event: etypes.MneRaw, ta: MneTimedArray) -> torch.Tensor:
        return torch.tensor(
            [
                self.CH_TYPES.index(t) if t in self.CH_TYPES else self.INVALID_VALUE
                for t in ta.ch_types
            ]
        )


def _parse_ch_regions(description: str | None) -> dict[str, str]:
    """The ``ch_regions`` map a study left in ``info["description"]``, if any."""
    if not (description or "").lstrip().startswith("{"):
        return {}
    try:
        payload = json.loads(description or "")
    except json.JSONDecodeError:
        return {}
    regions = payload.get("ch_regions") if isinstance(payload, dict) else None
    if regions is None:
        return {}
    if not isinstance(regions, dict):
        raise ValueError(
            f'info["description"] holds ch_regions={regions!r} '
            f"({type(regions).__name__}); expected a {{channel: label}} dict"
        )
    return {str(ch): str(region) for ch, region in regions.items()}


class ChannelRegions(_PerChannelStatic):
    """Anatomical label of every channel, as its index in ``atlas``.

    Labels come from the ``{"ch_regions": {channel: label}}`` map a study writes,
    as JSON, to the Raw object's ``info["description"]``. A bipolar channel
    ``anode-cathode`` takes the label of its anode, as in :class:`ChannelPositions`.

    Parameters
    ----------
    neuro:
        Extractor that defines the preprocessing steps applied to the Raw objects.
        This can either be specified in the config, or built with the `build` method.
    atlas:
        Every label a study may name; a channel labelled ``atlas[i]`` is coded
        ``i``, and ``INVALID_VALUE`` where the study names no label. Defaults
        to :data:`DKT_ATLAS`, whose order the codes a model learns depend on.
    """

    atlas: list[str] = list(DKT_ATLAS)

    _codes: dict[str, int] = pydantic.PrivateAttr()

    INVALID_VALUE: tp.ClassVar[int] = -1

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        repeated = sorted({label for label in self.atlas if self.atlas.count(label) > 1})
        if not self.atlas or repeated or "" in self.atlas:
            raise ValueError(
                f"atlas must list distinct, non-empty labels, got {len(self.atlas)} "
                f"with repeats {repeated}"
            )
        self._codes = {label: code for code, label in enumerate(self.atlas)}

    def _per_recording(self, event: etypes.MneRaw, ta: MneTimedArray) -> torch.Tensor:
        # event.read(): the cached TimedArray header has no field for a label
        regions = _parse_ch_regions(event.read().info["description"])
        labels = []
        for ch in ta.ch_names:
            # bipolar "anode-cathode": the longest labelled prefix is the anode
            ends = [i for i, c in enumerate(ch) if c == "-"] + [len(ch)]
            anodes = [ch[:i] for i in ends if ch[:i] in regions]
            labels.append(regions[anodes[-1]] if anodes else "")
        if not any(labels):
            logger.warning(
                f"No channel of {event.study_relative_path()} is labelled, so all get "
                f"INVALID_VALUE: channels {ta.ch_names[:5]}, labels for "
                f"{list(regions)[:5]}. The study should write "
                '{"ch_regions": {channel: label}} as JSON to raw.info["description"], '
                "keyed by the names of the raw channels"
            )
        unknown = sorted({label for label in labels if label} - set(self._codes))
        if unknown:
            raise ValueError(
                f"{len(unknown)} labels missing from the atlas: {unknown[:5]}; set "
                f"ChannelRegions.atlas to the atlas the study labels its channels in"
            )
        return torch.tensor(
            [self._codes.get(label, self.INVALID_VALUE) for label in labels]
        )
