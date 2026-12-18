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
from neuralset.base import TimedArray
from neuralset.events import etypes

from . import batch_transforms
from ._atlases import DKT_ATLAS
from .base import BaseStatic
from .neuro import (
    DataframeOrEventsOrSegments,
    MegExtractor,
    MneRaw,
    MneTimedArray,
    SpikesExtractor,
    _nwb_unit_names,
)

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def fsaverage_head_to_mni() -> np.ndarray:
    """4 x 4 transform (meters) from MNE's head frame to MNI305, the surface RAS
    coordinates of fsaverage: MNE's ``fsaverage-trans.fif``, which places the head
    frame's nasion and preauricular points on fsaverage's."""
    path = Path(mne.__file__).parent / "data" / "fsaverage" / "fsaverage-trans.fif"
    return np.array(mne.read_trans(path)["trans"], dtype=np.float64)


def _ch_names(ta: TimedArray) -> list[str]:
    """Channel names of a neuro extractor's cached recording: an MNE header's, or the
    ``ch_names`` header of a SpikesExtractor's (its units)."""
    if isinstance(ta, MneTimedArray):
        return list(ta.ch_names)
    assert ta.header is not None
    return ta.header["ch_names"].split(",")


def _nwb_unit_electrodes(nwb_file: tp.Any, ch_names: list[str]) -> list[np.ndarray]:
    """The electrodes-table rows of each unit of an open NWB file named in
    *ch_names* (a SpikesExtractor's channels), empty where it names none; a unit on
    several electrodes is ragged, with an index."""
    units = nwb_file["units"]
    if "electrodes" not in units:
        return [np.zeros(0, dtype=int)] * len(ch_names)
    rows = units["electrodes"][:]
    stops = (
        units["electrodes_index"][:]
        if "electrodes_index" in units
        else np.arange(1, len(rows) + 1)
    )
    starts = np.concatenate([[0], stops[:-1]])
    unit = {name: i for i, name in enumerate(_nwb_unit_names(nwb_file))}
    return [rows[starts[unit[n]] : stops[unit[n]]] for n in ch_names]


def _unit_positions(recording: tp.Any, ch_names: list[str]) -> np.ndarray:
    """Position (x, y, z) of each unit of a SpikesExtractor's recording, as stored,
    NaN where unknown: its channel location in a Raw, its electrode's (the mean of its
    electrodes') in an NWB file's electrodes table."""
    if isinstance(recording, mne.io.BaseRaw):
        locs = {ch["ch_name"]: ch["loc"][:3] for ch in recording.info["chs"]}
        positions = np.array([locs[n] for n in ch_names], dtype=float)
        positions[(positions == 0).all(axis=1)] = np.nan  # MNE's unset location
        return positions
    with recording as nwb_file:
        positions = np.full((len(ch_names), 3), np.nan)
        table = nwb_file.get("general/extracellular_ephys/electrodes")
        if table is not None and set("xyz") <= set(table):
            xyz = np.stack([table[k][:] for k in "xyz"], axis=1).astype(float)
            for i, rows in enumerate(_nwb_unit_electrodes(nwb_file, ch_names)):
                if len(rows):
                    positions[i] = xyz[rows].mean(axis=0)
    return positions


def _nwb_unit_locations(recording: tp.Any, ch_names: list[str]) -> list[str]:
    """``location`` of each unit of an NWB file in its electrodes table (its first
    electrode's), ``""`` where none; units naming no electrode take the location all
    the electrodes share, if they share one."""
    with recording as nwb_file:
        table = nwb_file.get("general/extracellular_ephys/electrodes")
        if table is None or "location" not in table:
            return [""] * len(ch_names)
        column = [
            v.decode() if isinstance(v, bytes) else str(v) for v in table["location"][:]
        ]
        shared = column[0] if len(set(column)) == 1 else ""
        return [
            column[rows[0]] if len(rows) else shared
            for rows in _nwb_unit_electrodes(nwb_file, ch_names)
        ]


class _PerChannelStatic(BaseStatic):
    """One row per channel slot of ``neuro``, computed from each recording.

    Subclasses compute the rows of a recording's own channels in
    :meth:`_per_recording`. These are cached per recording file (a subclass computed
    from the signal must key per crop) and laid out on the channel slots of ``neuro``
    at call time, so the cache does not depend on the recordings ``neuro`` was
    prepared on. Slots the recording lacks get ``INVALID_VALUE``.
    """

    event_types: tp.Literal[
        "MneRaw", "Meg", "Eeg", "Ecg", "Emg", "Fnirs", "Ieeg", "Spikes"
    ] = "MneRaw"
    neuro: MneRaw | SpikesExtractor | None = None

    _neuro: MneRaw | SpikesExtractor = pydantic.PrivateAttr()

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

    def build(self, neuro: MneRaw | SpikesExtractor) -> tp.Self:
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
        yield from self._rows(events)

    def _rows(self, events: list[etypes.MneRaw]) -> tp.Iterator[torch.Tensor]:
        if not hasattr(self, "_neuro"):
            raise ValueError(
                "The neuro extractor is not set. Either set it in the config or call build."
            )
        # a SpikesExtractor's recordings are Spikes events and plain TimedArrays
        for event, ta in zip(events, self._neuro._get_data(events)):  # type: ignore[arg-type]
            yield self._per_recording(event, ta)  # type: ignore[arg-type]

    def get_static(self, event: etypes.MneRaw) -> torch.Tensor:
        rows = next(self._get_data([event]))
        ch_names = _ch_names(next(self._neuro._get_data([event])))  # type: ignore[list-item]
        channel_idx = self._neuro._get_channels(ch_names)  # first: fills an empty map
        n_slots = self._neuro._n_channel_slots(len(ch_names))
        out = torch.full((n_slots, *rows.shape[1:]), self.INVALID_VALUE, dtype=rows.dtype)
        out[channel_idx] = rows
        return out


class _PositionOptions(pydantic.BaseModel):
    """Options of :class:`ChannelPositions`, and positions computed from the
    channel header of a recording with them."""

    model_config = pydantic.ConfigDict(extra="forbid")

    n_spatial_dims: tp.Literal[2, 3] = 2
    layout_or_montage_name: str | None = None
    include_ref_eeg: bool = False
    include_optodes: bool = False
    normalize: tp.Literal["min_max", "center_and_scale"] | None = "min_max"
    factor: float = 1.0
    coord_frame: tp.Literal["head", "device", "mni"] = "head"
    zero_unknown: bool = False
    unknown_recordings: bool = False

    INVALID_VALUE: tp.ClassVar[float] = -0.1  # channels without a position, and padding

    @pydantic.field_validator("normalize", mode="before")
    @classmethod
    def _normalize_from_bool(cls, value: tp.Any) -> tp.Any:
        if isinstance(value, bool):
            return "min_max" if value else None
        return value

    @pydantic.model_validator(mode="after")
    def _check_mni(self) -> tp.Self:
        if self.coord_frame == "mni" and (
            self.n_spatial_dims != 3 or self.normalize is not None
        ):
            raise ValueError(
                'coord_frame="mni" places 3D positions in an absolute frame: it requires '
                f"n_spatial_dims=3 and normalize=None, got {self.n_spatial_dims} and "
                f"{self.normalize!r}."
            )
        return self

    def _get_layout_positions(self, ta: MneTimedArray) -> dict[str, list[float]]:
        if self.layout_or_montage_name is not None:
            layout = mne.channels.read_layout(self.layout_or_montage_name)
        else:
            try:
                layout = mne.find_layout(ta.to_info())
            except RuntimeError as err:
                msg = "No valid layout found. Please specify a layout to load with argument "
                msg += "`layout_or_montage_name` or explicitly set a montage in the "
                msg += "study class (e.g. with `raw.set_montage()`)."
                raise ValueError(msg) from err

        mapping = {name: pos[:2].tolist() for name, pos in zip(layout.names, layout.pos)}
        return mapping

    def _get_ch_locs(self, ta: MneTimedArray) -> np.ndarray:
        """Channel ``loc`` arrays of a cached recording, of shape ``(n_channels, 12)``,
        with MEG sensors in the frame set by ``coord_frame``."""
        ch_locs = np.array(ta.header["ch_locs"], dtype=np.float64)
        if self.coord_frame == "device":
            return ch_locs
        # MNE: MEG sensor locs in the device frame, others in the head frame
        known = ~np.all(ch_locs[:, :3] == 0, axis=1)  # [0, 0, 0]: unknown
        moved = np.isin(ta.ch_types, ("mag", "grad", "ref_meg")) & known
        if moved.any():
            if "dev_head_t" not in ta.header:
                raise ValueError(
                    "The cached header of this MEG recording has no dev_head_t (cache "
                    "written by a neuralset version that did not store it), so its "
                    "sensors cannot be mapped to the head frame. Recompute the neuro "
                    "extractor cache (e.g. by changing its infra.version), or set "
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
        """3D channel positions from cached ch_locs, without the zero (unknown) ones."""
        if ch_locs is None:
            ch_locs = self._get_ch_locs(ta)
        mapping: dict[str, list[float]] = {}
        for i, name in enumerate(ta.ch_names):
            loc = ch_locs[i, :3]
            if not np.all(loc == 0):
                mapping[name] = loc.tolist()
        if not mapping and not self.unknown_recordings:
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
            # [0, 0, 0] = unknown, as for ch_locs; none expected in standard montages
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
        """Scaled channel positions of a cached MneTimedArray.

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
            of shape (n_channels, n_spatial_dims). With ``include_ref_eeg``, of shape
            (n_channels, n_spatial_dims * 2): each row holds the coordinates of the first
            channel of a bipolar name ``"P3-Cz"`` (``P3``), then of its reference
            (``Cz``). Likewise with source then detector with ``include_optodes``.
        """
        if self.include_optodes:
            ch_locs = self._get_ch_locs(ta) if ch_locs is None else ch_locs
            # unknown optodes are NaN; [0, 0, 0] is a valid optode position
            positions = ch_locs[:, 3:9].reshape(-1, 3)
        else:
            positions = self._named_positions(ta, ch_locs)
        out = self._scale_positions(positions)
        if self.include_ref_eeg or self.include_optodes:
            out = out.reshape(len(ta.ch_names), 2 * self.n_spatial_dims)
        return out

    def _scale_positions(self, positions: np.ndarray) -> torch.Tensor:
        """``normalize`` and ``factor`` applied to *positions* (one row per position,
        NaN where unknown), unknown ones filled."""
        if self.unknown_recordings and np.isnan(positions).all():
            positions = np.zeros_like(positions)  # unknown, not padding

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
        return torch.from_numpy(positions).float()

    def _named_positions(
        self, ta: MneTimedArray, ch_locs: np.ndarray | None
    ) -> np.ndarray:
        """Positions looked up by channel name (two rows per channel with
        include_ref_eeg), NaN where unknown."""
        pos_mapping: dict[str, list[float]] = {}
        is_meg = bool({"mag", "grad", "ref_meg"} & set(ta.ch_types))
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

        if not valid_inds and self.unknown_recordings:
            utils.warn_once("Recording without channel positions: every channel unknown.")
        elif not valid_inds:
            raise ValueError(
                f"No channel has valid positions: {ta_ch_names}. Positions come "
                f"from {self.layout_or_montage_name or 'the recording ch_locs'}; "
                "set layout_or_montage_name to a montage naming these channels, "
                "or to None to read them off the recording."
            )

        if len(valid_inds) < 0.1 * len(ch_names):
            unique_invalid_names = set(invalid_names)
            msg = "Fewer than 10% of the channels have valid positions; without one: "
            logger.warning(msg + f"{unique_invalid_names}.")

        return np.array(
            [
                (
                    pos_mapping[name]
                    if name in pos_mapping
                    else [np.nan] * self.n_spatial_dims
                )
                for name in ch_names
            ]
        )


class ChannelPositions(_PerChannelStatic, _PositionOptions):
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
        This can either be specified in the config, or built with the ``build`` method.
    n_spatial_dims: int
        Number of spatial dimensions (i.e. coordinates) to extract for each channel. For
        ``n_spatial_dims=2``, the 2D projection of the channel positions as obtained
        through ``mne.Layout`` will be used. For ``n_spatial_dims=3``, the 3D positions
        are extracted from a standard ``mne.Montage`` or from the recording's channel
        locations.
    layout_or_montage_name:
        Name of the Layout or Montage to use. See ``mne.channels.read_layout()`` for a
        list of valid layouts and ``mne.channels.get_builtin_montages()`` for standard
        montages. If not provided, the function will look for a layout in the
        ``Raw.info`` object or for a montage in the ``Raw`` object. MNE's standard
        montages are only for EEG systems; MEG montages must be loaded from the raw data.
    include_ref_eeg:
        If True, additionally extract the position of the reference of bipolar EEG
        channels (e.g. for the channel name "P3-Cz", return the positions of "P3" then
        "Cz"), yielding an output of shape (n_channels, n_spatial_dims * 2). If True,
        ``event_types`` must be one of Eeg or Ieeg.
    include_optodes:
        If True, return the source then the detector position of each fNIRS channel instead
        of its midpoint, yielding an output of shape (n_channels, 6). Requires Fnirs events
        and ``n_spatial_dims=3``; ``normalize`` applies to all optodes jointly.
    center_on_montage:
        If True (with ``include_optodes`` and ``normalize=None``), subtract the mean optode
        position of all fNIRS channels of the recording file, including those the neuro
        extractor drops (GeoNIRS centers its geometry on the whole montage).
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
        ``dev_head_t`` have no position in it (see ``unknown_recordings``).
    zero_unknown:
        If True, channels of the recording without a position are filled with 0 instead of
        ``INVALID_VALUE``. Padding channels (absent from the recording) keep ``INVALID_VALUE``.
    unknown_recordings:
        If True, a recording in which no channel has a position (none in its channel
        locations or the montage; with ``coord_frame="mni"``, MEG sensors without
        ``dev_head_t``) gives every channel 0, a position known to be unknown that models
        can embed as such, instead of raising (or ``INVALID_VALUE``, the value of padding
        channels, which models drop).
    """

    center_on_montage: bool = False

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self.neuro is not None:
            eegs = {"Eeg", "Ieeg"}
            if self.include_ref_eeg and self.neuro.event_types not in eegs:
                msg = "include_ref_eeg=True is only supported for event_types "
                msg += f"Eeg and Ieeg, got {self.event_types}."
                raise ValueError(msg)
            if self.include_optodes and (
                self.neuro.event_types != "Fnirs" or self.n_spatial_dims != 3
            ):
                msg = "include_optodes=True requires Fnirs events and n_spatial_dims=3, "
                msg += f"got {self.neuro.event_types} and {self.n_spatial_dims}."
                raise ValueError(msg)
            if self.center_on_montage and (
                not self.include_optodes or self.normalize is not None
            ):
                raise ValueError(
                    "center_on_montage=True requires include_optodes=True and normalize=None"
                )
            if self.n_spatial_dims == 2 and isinstance(self.neuro, MegExtractor):
                raise NotImplementedError("n_spatial_dims=2 is not supported for MEG")

    def build(self, neuro: MneRaw | SpikesExtractor) -> tp.Self:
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

    def _per_recording(self, event: etypes.MneRaw, ta: MneTimedArray) -> torch.Tensor:
        if isinstance(self._neuro, SpikesExtractor):
            # sorted units: their electrodes' positions, where the recording has them
            units = _unit_positions(event.read(), _ch_names(ta))
            return self._scale_positions(units[:, : self.n_spatial_dims])
        positions = self._compute_positions(ta)
        if self.center_on_montage:
            # the file's whole montage: also the channels the neuro extractor drops
            info = event.read().info
            chs = [info["chs"][i] for i in mne.pick_types(info, fnirs=True, exclude=())]
            optodes = np.array([ch["loc"][3:9] for ch in chs]).reshape(-1, 3)
            center = optodes[np.isfinite(optodes).all(1)].mean(0) * self.factor
            known = (positions != self.INVALID_VALUE).all(-1)
            positions[known] -= torch.from_numpy(np.tile(center, 2)).float()
        return positions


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
    - ``coil_class`` (2): one-hot over :attr:`COIL_CLASSES` of the MNE channel
      type, or with ``coil_class_source="coil_type"`` of the FIFF coil type: a coil
      named ``*MAG*`` is a magnetometer, as in BrainOmni and MEG-XL, so that CTF and
      KIT axial gradiometers, typed ``"mag"`` by MNE, are gradiometers.

    Everything is read from the neuro extractor's cached channel header, like
    :class:`ChannelPositions`. Channels without a valid position get
    ``INVALID_VALUE`` on the whole row (with ``unknown_recordings``, the sensors of a
    recording without any position get 0 instead, their coil class and no direction);
    channels with a valid position but no finite coil orientation, or a type outside
    :attr:`COIL_CLASSES`, raise.
    """

    event_types: tp.Literal["Meg"] = "Meg"
    n_spatial_dims: tp.Literal[3] = 3
    normalize: tp.Literal["min_max", "center_and_scale"] | None = "center_and_scale"
    coil_class_source: tp.Literal["channel_type", "coil_type"] = "channel_type"

    # MNE types of MEG head sensors (CTF and KIT axial gradiometers are typed "mag")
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
        self,
        ta: MneTimedArray,
        ch_locs: np.ndarray | None = None,
        coil_types: list[int] | None = None,
    ) -> torch.Tensor:
        if ch_locs is None:
            ch_locs = self._get_ch_locs(ta)
        positions = super()._compute_positions(ta, ch_locs)
        invalid = (positions == self.INVALID_VALUE).all(dim=-1)
        # unknown (all 0, unknown_recordings) non-sensor channels: as padding
        sensors = torch.from_numpy(np.isin(ta.ch_types, self.COIL_CLASSES))
        invalid |= (positions == 0).all(dim=-1) & ~sensors
        valid = ~invalid.numpy()
        # sensors without a frame (no dev_head_t, coord_frame="mni"): no direction
        frameless = np.isnan(ch_locs[:, :3]).any(axis=1)
        ch_locs = ch_locs.astype(np.float32)
        missing = valid & ~frameless & ~np.isfinite(ch_locs[:, 3:12]).all(axis=1)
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
        classes = ch_types
        if self.coil_class_source == "coil_type":
            if coil_types is None:
                coil_types = [int(c) for c in ta.header["ch_coil_types"].split(",")]
            classes = [
                "mag" if t == "mag" and c in _MAG_COILS else "grad"
                for t, c in zip(ch_types, coil_types)
            ]
        features = np.zeros((len(ta.ch_names), self.N_FEATURES - 3), np.float32)
        for i in np.flatnonzero(valid):
            is_grad = ch_types[i] == "grad"
            if not frameless[i]:
                features[i, :3] = ch_locs[i, 3:6] if is_grad else ch_locs[i, 9:12]
            features[i, 3 + self.COIL_CLASSES.index(classes[i])] = 1.0
        out = torch.cat([positions, torch.from_numpy(features)], dim=-1)
        out[invalid] = self.INVALID_VALUE
        return out

    def _per_recording(self, event: etypes.MneRaw, ta: MneTimedArray) -> torch.Tensor:
        coil_types = None
        if self.coil_class_source == "coil_type" and "ch_coil_types" not in ta.header:
            # cache written before its header kept coil types
            coils = {
                ch["ch_name"]: int(ch["coil_type"]) for ch in event.read().info["chs"]
            }
            coil_types = [coils[name] for name in ta.ch_names]
        return self._compute_positions(ta, coil_types=coil_types)


_MAG_COILS = {
    int(code)
    for name, code in mne.io.constants.FIFF.items()
    if name.startswith("FIFFV_COIL_") and "MAG" in name
}


class ChannelType(_PerChannelStatic):
    """Index in :attr:`CH_TYPES` of each channel's MNE type, from a Raw object's mne.Info.

    Channels whose type is not in :attr:`CH_TYPES` get :attr:`INVALID_VALUE`, and
    so does every channel of a recording whose study marked its MNE types as
    placeholders (see :func:`_parse_ch_types_unknown`).

    Parameters
    ----------
    neuro:
        Extractor that defines the preprocessing steps applied to the Raw objects.
        This can either be specified in the config, or built with the ``build`` method.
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
        # event.read(): the cached TimedArray header has no field for the marker
        if _parse_ch_types_unknown(event.read().info["description"]):
            return torch.full((len(ta.ch_types),), self.INVALID_VALUE)
        return torch.tensor(
            [
                self.CH_TYPES.index(t) if t in self.CH_TYPES else self.INVALID_VALUE
                for t in ta.ch_types
            ]
        )


def _description_payload(description: str | None) -> dict[str, tp.Any]:
    """The JSON object a study left in ``info["description"]``, if any."""
    if not (description or "").lstrip().startswith("{"):
        return {}
    try:
        payload = json.loads(description or "")
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _parse_ch_types_unknown(description: str | None) -> bool:
    """Whether a study marked its MNE channel types as placeholders.

    A study that cannot tell its channels' types apart (e.g. an undocumented mix
    of ``ecog`` and ``seeg``) still types them for MNE, and writes
    ``{"ch_types_unknown": true}`` to ``info["description"]``.
    """
    unknown = _description_payload(description).get("ch_types_unknown", False)
    if not isinstance(unknown, bool):
        raise ValueError(
            f'info["description"] holds ch_types_unknown={unknown!r} '
            f"({type(unknown).__name__}); expected a bool"
        )
    return unknown


def _lateral_labels(label: str) -> tuple[str, str]:
    """Left- and right-hemisphere FreeSurfer labels of a hemisphere-less one:
    ``ctx-{parcel}`` for a cortical parcel, the bare name for an aseg structure."""
    if label.startswith("ctx-"):
        parcel = label.removeprefix("ctx-")
        return f"ctx-lh-{parcel}", f"ctx-rh-{parcel}"
    return f"Left-{label}", f"Right-{label}"


def _parse_ch_regions(description: str | None) -> dict[str, str]:
    """The ``ch_regions`` map a study left in ``info["description"]``, if any."""
    regions = _description_payload(description).get("ch_regions")
    if regions is None:
        return {}
    if not isinstance(regions, dict):
        raise ValueError(
            f'info["description"] holds ch_regions={regions!r} '
            f"({type(regions).__name__}); expected a {{channel: label}} dict"
        )
    return {str(ch): str(region) for ch, region in regions.items()}


def _channel_labels(ch_names: tp.Sequence[str], regions: dict[str, str]) -> list[str]:
    """The ``regions`` label of each channel, ``""`` where none; a bipolar channel
    ``anode-cathode`` takes the label of its anode, its longest labeled prefix."""
    labels = []
    for ch in ch_names:
        ends = [i for i, c in enumerate(ch) if c == "-"] + [len(ch)]
        anodes = [ch[:i] for i in ends if ch[:i] in regions]
        labels.append(regions[anodes[-1]] if anodes else "")
    return labels


class ChannelRegions(_PerChannelStatic):
    """Anatomical label of every channel, as up to :attr:`MAX_CODES` indices in ``atlas``.

    Labels come from the ``{"ch_regions": {channel: label}}`` map a study writes,
    as JSON, to the Raw object's ``info["description"]``; over a ``SpikesExtractor``
    reading an NWB file, each unit takes its electrode's ``location`` in the
    electrodes table. A bipolar channel
    ``anode-cathode`` takes the label of its anode, as in :class:`ChannelPositions`.
    A label the atlas lacks, but whose two hemispheres it holds (``ctx-precentral``
    for ``ctx-lh-precentral`` and ``ctx-rh-precentral``, ``Hippocampus`` for
    ``Left-Hippocampus`` and ``Right-Hippocampus``), takes both their codes; any
    other label takes one, and ``INVALID_VALUE`` pads the rest.

    Parameters
    ----------
    neuro:
        Extractor that defines the preprocessing steps applied to the Raw objects.
        This can either be specified in the config, or built with the ``build`` method.
    atlas:
        Every label a study may name; a channel labeled ``atlas[i]`` is coded
        ``i``, and ``INVALID_VALUE`` where the study names no label. Defaults
        to :data:`DKT_ATLAS`, whose order the codes a model learns depend on.
    """

    atlas: list[str] = list(DKT_ATLAS)

    _codes: dict[str, int] = pydantic.PrivateAttr()

    INVALID_VALUE: tp.ClassVar[int] = -1
    MAX_CODES: tp.ClassVar[int] = 2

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
        recording, ch_names = event.read(), _ch_names(ta)
        if isinstance(recording, mne.io.BaseRaw):
            description = recording.info["description"]
            labels = _channel_labels(ch_names, _parse_ch_regions(description))
        else:  # a SpikesExtractor's NWB file of sorted units
            labels = _nwb_unit_locations(recording, ch_names)
        if not any(labels):
            logger.warning(
                f"No channel of {event.study_relative_path()} is labeled, so all get "
                f"INVALID_VALUE: channels {ch_names[:5]}. The study should write "
                '{"ch_regions": {channel: label}} as JSON to raw.info["description"], '
                "keyed by the names of the raw channels (for an NWB file of units: the "
                "location column of its electrodes table)"
            )
        codes = {label: self._label_codes(label) for label in set(labels) if label}
        unknown = sorted(label for label, label_codes in codes.items() if not label_codes)
        if unknown:
            raise ValueError(
                f"{len(unknown)} labels missing from the atlas, with or without a "
                f"hemisphere: {unknown[:5]}; set ChannelRegions.atlas to the atlas "
                f"the study labels its channels in"
            )
        rows = torch.full((len(labels), self.MAX_CODES), self.INVALID_VALUE)
        for row, label in enumerate(labels):
            label_codes = codes.get(label, [])
            rows[row, : len(label_codes)] = torch.tensor(label_codes, dtype=rows.dtype)
        return rows

    def _label_codes(self, label: str) -> list[int]:
        if label in self._codes:
            return [self._codes[label]]
        lateral = _lateral_labels(label)
        if all(side in self._codes for side in lateral):
            return [self._codes[side] for side in lateral]
        return []


class ChannelSpectra(_PerChannelStatic):
    """Statistics over its recording (a trial, when a file holds several) of each
    channel's short-time Fourier magnitudes, as ``(2, n_bins)``: e.g. to z-score a
    window's spectrogram with its recording's statistics rather than its own.

    The cached signal, resampled to ``sample_rate`` if set (``torchaudio``'s
    default kernel), is cut into periodic Hann frames of each ``nperseg`` every
    ``hop`` samples, from its start or, with ``center``, centered on every ``hop``
    after reflect-padding half a frame at each end (``torch.stft``'s ``center``;
    a signal shorter than a frame is first zero-padded to one). The magnitudes of
    the one-sided spectrum's ``bins`` of each STFT are kept, scaled by the
    window's sum with ``scaling="spectrum"`` (``scipy.signal.stft``'s), and
    concatenated.

    ``statistic`` gives each bin's mean and standard deviation (``"mean_std"``; a
    zero standard deviation, a flat channel, becomes 1), or its median and
    ``1.4826`` times its median absolute deviation (``"median_mad"``, the median
    as ``torch.median``: the lower middle value; the scale is kept as is).

    Parameters
    ----------
    nperseg:
        Frame length of each STFT, in samples (of ``sample_rate``).
    bins:
        First and last one-sided frequency bin kept of each STFT.
    hop:
        Samples between consecutive frames; ``None``: each STFT's ``nperseg``
        (disjoint frames).
    center:
        Frames centered on every ``hop``, as ``torch.stft(center=True)``.
    sample_rate:
        Rate the cached signal is resampled to first; ``None``: as cached.
    scaling:
        ``"spectrum"`` divides the magnitudes by the window's sum, ``"none"``
        keeps them as the FFT gives them.
    statistic:
        The statistics of each bin over the frames, see above.
    """

    nperseg: list[pydantic.PositiveInt]
    bins: list[tuple[pydantic.NonNegativeInt, pydantic.NonNegativeInt]]
    hop: pydantic.PositiveInt | None = None
    center: bool = False
    sample_rate: pydantic.PositiveFloat | None = None
    scaling: tp.Literal["spectrum", "none"] = "spectrum"
    statistic: tp.Literal["mean_std", "median_mad"] = "mean_std"

    INVALID_VALUE: tp.ClassVar[float] = 1.0  # padding: z-scores stay finite
    #: samples held per block of channels and per time slice read (1 GiB of float32)
    _READ_SAMPLES: tp.ClassVar[int] = 2**28
    #: frames per FFT: bounded memory
    _FFT_FRAMES: tp.ClassVar[int] = 2**16

    infra: MapInfra = MapInfra(version="2")

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if len(self.nperseg) != len(self.bins):
            raise ValueError(
                f"one (first, last) bins per STFT: {len(self.nperseg)} nperseg, "
                f"{len(self.bins)} bins"
            )
        for nperseg, (first, last) in zip(self.nperseg, self.bins):
            if not first <= last <= nperseg // 2:
                raise ValueError(f"bins ({first}, {last}) out of nperseg={nperseg}'s")
        neuro = self.neuro
        if neuro is not None and (neuro.scale_factor, neuro.clamp) != (None, None):
            raise ValueError(
                f"ChannelSpectra describes the cached signal, so windows rescaled "
                f"(scale_factor={neuro.scale_factor}) or clamped (clamp={neuro.clamp}) "
                f"would not match it; unset both"
            )

    # per crop, as the neuro cache: a file can hold several trials
    @infra.apply(
        item_uid=lambda e: e._splittable_event_uid(),
        exclude_from_cache_uid="method:_exclude_from_cache_uid",
    )
    def _get_data(self, events: list[etypes.MneRaw]) -> tp.Iterator[torch.Tensor]:
        yield from self._rows(events)

    def _per_recording(self, event: etypes.MneRaw, ta: MneTimedArray) -> torch.Tensor:
        # whole channels (a median has no running sum), via slices of the time-first cache
        n_chans, n_times = ta.data.shape
        block = max(1, self._READ_SAMPLES // n_times)
        step = max(1, self._READ_SAMPLES // n_chans)  # samples per time slice
        rows = []
        for first in range(0, n_chans, block):
            last = min(first + block, n_chans)
            signal = np.empty((last - first, n_times), dtype=np.float32)
            for start in range(0, n_times, step):
                chunk = np.asarray(ta.data[:, start : start + step], dtype=np.float32)
                signal[:, start : start + step] = chunk[first:last]
            for channel in torch.from_numpy(signal):
                rows.append(self._channel_statistics(channel, float(ta.frequency)))
        return torch.stack(rows).float()

    def _channel_statistics(self, signal: torch.Tensor, frequency: float) -> torch.Tensor:
        """``(2, n_bins)`` statistics of one channel's ``signal``."""
        if self.sample_rate is not None and self.sample_rate != frequency:
            import torchaudio  # noqa: PLC0415  (optional: neuralset[all])

            rates = (frequency, self.sample_rate)
            if any(rate != round(rate) for rate in rates):
                raise ValueError(f"resampling takes integer rates, got {rates}")
            resample = torchaudio.transforms.Resample(
                *map(int, rates), dtype=signal.dtype
            )
            signal = resample(signal)
        stats = []
        for nperseg, (first, last) in zip(self.nperseg, self.bins):
            mag = self._magnitudes(signal, nperseg)[:, first : last + 1]
            if self.statistic == "mean_std":
                mean, std = mag.mean(dim=0), mag.std(dim=0, correction=0)
                stats.append(torch.stack([mean, std.masked_fill(std == 0, 1)]))
            else:
                median = mag.median(dim=0).values
                sigma = 1.4826 * (mag - median).abs().median(dim=0).values
                stats.append(torch.stack([median, sigma]))
        return torch.cat(stats, dim=1)

    def _magnitudes(self, signal: torch.Tensor, nperseg: int) -> torch.Tensor:
        """``(n_frames, nperseg // 2 + 1)`` STFT magnitudes of ``signal``."""
        hop = self.hop or nperseg
        if self.center:
            if signal.shape[-1] < nperseg:
                signal = torch.nn.functional.pad(signal, (0, nperseg - signal.shape[-1]))
            half = nperseg // 2
            signal = torch.nn.functional.pad(signal[None], (half, half), mode="reflect")[
                0
            ]
        window = torch.hann_window(nperseg, dtype=signal.dtype)
        scale = window.sum() if self.scaling == "spectrum" else 1.0
        n_frames = max((signal.shape[-1] - nperseg) // hop + 1, 0)
        mags = []
        for first in range(0, n_frames, self._FFT_FRAMES):
            count = min(self._FFT_FRAMES, n_frames - first)
            span = signal[first * hop : first * hop + (count - 1) * hop + nperseg]
            mags.append(torch.fft.rfft(span.unfold(-1, nperseg, hop) * window).abs())
        return torch.cat(mags) / scale
