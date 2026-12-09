# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Extractors of the pretraining configs: MEG channel names, iEEG channel features and
fNIRS paired channels and head positions."""

import hashlib
import logging
import re
import typing as tp
from pathlib import Path

import mne
import numpy as np
import pydantic
import torch

import neuralset as ns
from neuralfetch.utils import fnirs_placement
from neuralset import utils
from neuralset.events import etypes
from neuralset.extractors import ChannelPositions
from neuralset.extractors.channels import (
    DKT_ATLAS,
    _channel_labels,
    _parse_ch_regions,
    _parse_ch_types_unknown,
    fsaverage_head_to_mni,
)
from neuralset.extractors.neuro import MegExtractor, MneTimedArray

logger = logging.getLogger(__name__)

# Name ids stay below 2**24 so float32 position tensors hold them exactly.
_NAME_ID_RANGE = 2**24


def normalize_channel_name(name: str) -> str:
    """Return ``system:name`` for a MEG channel name, comparable across datasets.

    Whitespace and CTF site suffixes are dropped (``MEG 0111`` -> ``MEG0111``,
    ``MLC11-4304`` -> ``MLC11``), and the system inferred from the name format is
    prepended, because several systems number their channels ``MEG<digits>``.
    """
    name = re.sub(r"\s+", "", name)
    if re.fullmatch(r"M[LRZ][A-Z]\d{2}(-\d+)?", name):
        return "ctf:" + name.split("-")[0]
    match = re.fullmatch(r"MEG(\d+)", name)
    if match is not None:
        digits = match.group(1)
        if len(digits) == 3:
            return f"kit:{name}"
        if len(digits) == 4:
            return f"{'megin' if int(digits) < 3000 else 'babymeg'}:{name}"
    return f"other:{name}"


def channel_name_id(name: str) -> int:
    """Stable hash of :func:`normalize_channel_name`, in ``[0, 2**24)``."""
    digest = hashlib.md5(normalize_channel_name(name).encode()).digest()
    return int.from_bytes(digest[:8], "little") % _NAME_ID_RANGE


def whitening_matrix(cov: np.ndarray, shrinkage: float, truncate: bool) -> np.ndarray:
    """Symmetric (ZCA) whitening matrix ``((1 - g) C + g tr(C)/n I)^(-1/2)``.

    With ``truncate``, the eigendirections of ``C`` below the floor ``g tr(C)/n`` are
    dropped instead of being amplified, and the matrix is rescaled by ``sqrt(n / k)``
    (``k`` directions kept) so that the mean output channel variance stays 1.
    """
    n = len(cov)
    floor = shrinkage * np.trace(cov) / n
    eigval, eigvec = np.linalg.eigh((1 - shrinkage) * cov + floor * np.eye(n))
    keep = eigval >= (2 - shrinkage) * floor if truncate else np.ones(n, bool)
    if not keep.any():
        raise ValueError("No covariance direction above the shrinkage floor")
    vecs = eigvec[:, keep]
    gain = np.sqrt(n / keep.sum()) if truncate else 1.0
    return gain * (vecs / np.sqrt(eigval[keep])) @ vecs.T


class NeuralbindMegExtractor(MegExtractor):
    """MEG extractor with optional Maxwell filtering and per-recording spatial (ZCA) whitening.

    After the per-channel ``scaler``, the recording is clipped at ``clamp`` (so that
    artifacts neither dominate the covariance nor spread across channels), its
    channel covariance is estimated over the whole recording, and the mean-centered
    data are multiplied by the symmetric whitening matrix of
    :func:`whitening_matrix`. Spatially broad, high-variance fields (environmental
    interference, cardiac and ocular artifacts) are attenuated and every spatial
    direction gets unit variance; being symmetric, the transform keeps the data in
    sensor space, so channel positions keep their meaning. ``truncate`` drops the
    directions below the shrinkage floor, such as the null space left by Maxwell
    filtering (a rank of about 70 of 306 on Neuromag data). ``clamp`` applies again
    to segments, after whitening.

    With ``apply_sss``, bad channels are detected and Maxwell filtering (SSS) is
    applied before any other preprocessing, on Elekta/MEGIN recordings only; it is
    required for recordings made with Internal Active Shielding (MaxShield).
    Recordings from other systems, or already Maxwell-filtered, are left untouched.
    Fine-calibration and cross-talk files are taken from the BIDS
    ``acq-calibration`` / ``acq-crosstalk`` siblings of the raw file when present.
    The covariance is then estimated on the SSS output: keep ``truncate`` on.
    """

    shrinkage: float = 0.01
    truncate: bool = True
    apply_sss: bool = False

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self.scaler is None:
            raise ValueError(
                "NeuralbindMegExtractor needs a scaler to equalize channel units"
            )
        if not 0 < self.shrinkage < 1:
            raise ValueError(f"shrinkage must be in (0, 1), got {self.shrinkage}")

    def _exclude_from_cache_uid(self) -> list[str]:
        # clamp also clips the cached recording before whitening
        return [name for name in super()._exclude_from_cache_uid() if name != "clamp"]

    def _preprocess_raw(self, raw: mne.io.Raw, event: etypes.MneRaw) -> MneTimedArray:
        if self._needs_sss(raw):
            raw = self._maxwell_filter(raw)
        elif raw.info.get("maxshield", False) and self.allow_maxshield:
            utils.warn_once(
                "Processing MaxShield recordings without SSS: their active-shielding "
                "compensation signals are left in the data. Set apply_sss=True on "
                "NeuralbindMegExtractor to remove them."
            )
        ta = super()._preprocess_raw(raw, event)
        data = np.asarray(ta.data, dtype=np.float32)
        if self.clamp is not None:
            np.clip(data, -self.clamp, self.clamp, out=data)
        finite = np.isfinite(data).all(axis=0)
        if not finite.any():
            raise ValueError(f"No finite sample to whiten {event!r}")
        mean = data[:, finite].mean(axis=1, keepdims=True, dtype=np.float64)
        centered = data[:, finite] - mean.astype(np.float32)
        cov = (centered @ centered.T).astype(np.float64) / finite.sum()
        whiten = whitening_matrix(cov, self.shrinkage, self.truncate).astype(np.float32)
        ta.data = whiten @ (data - mean.astype(np.float32))
        return ta

    def _needs_sss(self, raw: mne.io.Raw) -> bool:
        info = raw.info
        if not self.apply_sss:
            return False
        # Elekta/MEGIN Vectorview/TRIUX coils are the 30xx family
        meg = [
            ch for ch in info["chs"] if ch["kind"] == mne.io.constants.FIFF.FIFFV_MEG_CH
        ]
        if not any(ch["coil_type"] // 1000 == 3 for ch in meg):
            return False
        # Skip recordings already Maxwell-filtered (e.g. by MaxFilter at
        # acquisition), which MNE records in the processing history.
        if any(p.get("max_info", {}).get("sss_info") for p in info["proc_history"]):
            return False
        # Some exports drop the processing history (e.g. LibriBrain), so also
        # check the data rank: SSS output spans ~80 dimensions out of 306
        # sensors, while unfiltered data is full rank.
        picks = mne.pick_types(info, meg=True, exclude="bads")
        stop = min(raw.n_times, int(10 * info["sfreq"]))
        data = raw.get_data(picks=picks, stop=stop)
        sv = np.linalg.svd(data - data.mean(1, keepdims=True), compute_uv=False)
        return int((sv > sv[0] * 1e-6).sum()) > len(picks) // 2

    @staticmethod
    def _maxwell_filter(raw: mne.io.Raw) -> mne.io.Raw:
        raw.load_data()
        cal = ctc = None
        # raw.filenames is the file actually read, also behind special loaders
        if raw.filenames and raw.filenames[0] is not None:
            folder = Path(raw.filenames[0]).parent
            cal = next(folder.glob("*acq-calibration_meg.dat"), None)
            ctc = next(folder.glob("*acq-crosstalk_meg.fif"), None)
        frame = "head" if raw.info["dev_head_t"] is not None else "meg"
        kwargs: dict[str, tp.Any] = dict(
            calibration=cal, cross_talk=ctc, coord_frame=frame, verbose=False
        )
        noisy, flat = mne.preprocessing.find_bad_channels_maxwell(raw, **kwargs)[:2]
        raw.info["bads"] = sorted(set(raw.info["bads"]) | set(noisy) | set(flat))
        return mne.preprocessing.maxwell_filter(raw, **kwargs)


class MegChannelNames(ChannelPositions):
    """MEG channel positions plus a hashed channel-name id.

    Each row is laid out as :attr:`FEATURE_LAYOUT`: the 3D ``position`` of
    :class:`ChannelPositions` (kept for channel selection and monitoring), then a
    ``name`` id from :func:`channel_name_id`, so that a learned embedding can be
    indexed by channel name across recordings and datasets of the same system.
    Channels without a valid position get ``INVALID_VALUE`` on the whole row.
    """

    event_types: tp.Literal["Meg"] = "Meg"
    neuro: MegExtractor | None = None  # type: ignore[assignment]
    n_spatial_dims: tp.Literal[3] = 3

    FEATURE_LAYOUT: tp.ClassVar[dict[str, int]] = {"position": 3, "name": 1}
    N_FEATURES: tp.ClassVar[int] = sum(FEATURE_LAYOUT.values())

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self.include_ref_eeg:
            raise ValueError("include_ref_eeg is not supported for MEG")

    def _compute_positions(
        self, ta: MneTimedArray, ch_locs: np.ndarray | None = None
    ) -> torch.Tensor:
        positions = super()._compute_positions(ta, ch_locs)
        invalid = (positions == self.INVALID_VALUE).all(dim=-1)
        name_ids = torch.tensor([[float(channel_name_id(name))] for name in ta.ch_names])
        out = torch.cat([positions, name_ids], dim=-1)
        out[invalid] = self.INVALID_VALUE
        return out


class ChannelFeatures(ns.extractors.ChannelPositions):
    """3D channel positions followed by region and type ids, each where known.

    Each row is laid out as :attr:`FEATURE_LAYOUT`: the ``position`` of
    :class:`~neuralset.extractors.ChannelPositions`, the ``region`` codes of the
    channel's label in ``atlas`` (as :class:`~neuralset.extractors.ChannelRegions`:
    the anode's for a bipolar channel, both hemispheres' for a hemisphere-less
    label such as ``ctx-precentral``),
    and the ``type`` index in :attr:`~neuralset.extractors.ChannelType.CH_TYPES`
    unless the study wrote ``{"ch_types_unknown": true}``. Features a recording
    does not provide are ``INVALID_VALUE``. See ``ChannelFeatureEmbeddings``.
    """

    n_spatial_dims: tp.Literal[3] = 3
    normalize: tp.Literal["min_max", "center_and_scale"] | None = None
    atlas: list[str] = list(DKT_ATLAS)

    FEATURE_LAYOUT: tp.ClassVar[dict[str, int]] = {
        "position": 3,
        "region": ns.extractors.ChannelRegions.MAX_CODES,
        "type": 1,
    }
    N_FEATURES: tp.ClassVar[int] = sum(FEATURE_LAYOUT.values())

    _regions: ns.extractors.ChannelRegions = pydantic.PrivateAttr()

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self.include_ref_eeg:
            raise ValueError(
                "ChannelFeatures holds one channel per row; set include_ref_eeg=False"
            )
        self._regions = ns.extractors.ChannelRegions(atlas=self.atlas)

    def _label_codes(self, label: str) -> list[int]:
        if codes := self._regions._label_codes(label):
            return codes
        raise ValueError(
            f"label {label!r} is missing from the atlas, with or without a "
            "hemisphere; set ChannelFeatures.atlas to the atlas the study labels its "
            "channels in"
        )

    def _positions(
        self, event: etypes.MneRaw, ta: MneTimedArray, info: mne.Info
    ) -> torch.Tensor:
        """``(channels, 3)`` positions of the recording's channels (``info``: its raw's)."""
        return self._compute_positions(ta)

    def _per_recording(self, event: etypes.MneRaw, ta: MneTimedArray) -> torch.Tensor:
        # event.read(): the cached TimedArray header has no field for a label
        info = event.read().info
        n_position = self.FEATURE_LAYOUT["position"]
        n_type = n_position + self.FEATURE_LAYOUT["region"]
        rows = torch.full((len(ta.ch_names), self.N_FEATURES), self.INVALID_VALUE)
        rows[:, :n_position] = self._positions(event, ta, info)
        regions = _parse_ch_regions(info["description"])
        for row, label in enumerate(_channel_labels(ta.ch_names, regions)):
            if label:
                codes = self._label_codes(label)
                rows[row, n_position : n_position + len(codes)] = torch.tensor(
                    codes, dtype=rows.dtype
                )
        if not _parse_ch_types_unknown(info["description"]):
            ch_types = ns.extractors.ChannelType.CH_TYPES
            rows[:, n_type] = torch.tensor(
                [
                    ch_types.index(t) if t in ch_types else self.INVALID_VALUE
                    for t in ta.ch_types
                ]
            )
        return rows


class PairedFnirsExtractor(ns.extractors.FnirsExtractor):
    """:class:`~neuralset.extractors.FnirsExtractor` whose HbO and HbR channels of
    each source-detector pair are consecutive: ``S1_D1 hbo``, ``S1_D1 hbr``,
    ``S1_D2 hbo``, ...

    MNE pairs a source-detector pair's wavelengths by name, whatever their order
    in the recording, and writes its HbO and HbR over them in place (HbO over the
    shortest wavelength), so the recording's order carries over: most deposits list
    every pair at one wavelength, then at the other, which puts each HbO channel
    half a montage away from its HbR. Sorting the channels by name first keeps the
    wavelengths of a pair, then its HbO and HbR, side by side, as
    ``SourceDetectorPairs`` reads them.

    ``max_pairs`` keeps, of a recording with more source-detector pairs (high-density
    montages: hundreds to over 8,000), that many spread over the montage: the
    farthest-point sample of their midpoints, from the pair farthest from the
    centroid. Windows of such recordings then load a fraction of their channels.

    A recording that holds HbO and HbR already, not light intensities (deposits
    such as Shin2018SimultaneousFnirs), skips optical density and Beer-Lambert:
    its other steps (TDDR, filter, resampling, scaling) are the same.

    ``distance_threshold`` / ``max_distance`` drop, among the ``picks``, the
    source-detector pairs whose measured separation lies outside them (e.g.
    short-separation channels), before ``max_pairs``. A pair without a measured separation (no optode positions, or
    the source and detector at one point: Shin2018SimultaneousFnirs stores one
    position per channel) stays: dropping it would wipe out its recording, where
    :class:`~neuralset.extractors.FnirsExtractor` raises on the first and drops the
    second.
    """

    max_pairs: int | None = pydantic.Field(default=None, ge=1)

    def _preprocess_raw(
        self, raw: mne.io.Raw, event: etypes.MneRaw
    ) -> ns.extractors.neuro.MneTimedArray:
        raw = self._pick_channels(raw, self.picks)
        # a space sorts before any digit: "S1_D1 760" < "S1_D1 850" < "S1_D10 760"
        raw = raw.reorder_channels(sorted(raw.ch_names))
        # the pairs spread over the montage are drawn among those the
        # source-detector distance band keeps, not among every pair
        raw = self._distance_band(raw)
        if self.max_pairs is not None:
            raw = self._spread_pairs(raw, self.max_pairs)
        update: dict[str, tp.Any] = {
            "picks": "all",
            "distance_threshold": None,
            "max_distance": None,
        }
        fnirs = mne.pick_types(raw.info, fnirs=True)
        types = set(raw.get_channel_types(picks=fnirs)) if len(fnirs) else set()
        if self.compute_optical_density and types and types <= {"hbo", "hbr"}:
            update.update(compute_optical_density=False, compute_heamo_response=False)
        # picks and band applied: not again by the base class
        base = self.model_copy(update=update)
        return ns.extractors.FnirsExtractor._preprocess_raw(base, raw, event)

    def _distance_band(self, raw: mne.io.Raw) -> mne.io.Raw:
        """``raw`` without the fNIRS channels whose measured source-detector
        separation lies outside ``distance_threshold`` / ``max_distance``; channels
        without one (NaN or 0) stay."""
        if self.distance_threshold is None and self.max_distance is None:
            return raw
        fnirs = mne.pick_types(raw.info, fnirs=True)
        dists = mne.preprocessing.nirs.source_detector_distances(raw.info, picks=fnirs)
        dists = np.where(np.isfinite(dists) & (dists > 0), dists, np.nan)
        outside = np.zeros(len(fnirs), dtype=bool)
        if self.distance_threshold is not None:
            outside |= dists <= self.distance_threshold
        if self.max_distance is not None:
            outside |= dists >= self.max_distance
        drop = [raw.ch_names[i] for i, out in zip(fnirs, outside) if out]
        return raw.drop_channels(drop) if drop else raw

    @staticmethod
    def _spread_pairs(raw: mne.io.Raw, max_pairs: int) -> mne.io.Raw:
        """``raw`` with the fNIRS channels of ``max_pairs`` source-detector pairs
        spread over its montage (pairs without a position last), in its order."""
        fnirs = [raw.ch_names[i] for i in mne.pick_types(raw.info, fnirs=True)]
        pairs: dict[str, list[str]] = {}
        for name in fnirs:
            pairs.setdefault(name.split(" ")[0], []).append(name)
        if len(pairs) <= max_pairs:
            return raw
        names = list(pairs)
        index = {name: i for i, name in enumerate(raw.ch_names)}
        mids = np.array([raw.info["chs"][index[pairs[n][0]]]["loc"][:3] for n in names])
        located = np.isfinite(mids).all(axis=1)
        located_names = [name for name, ok in zip(names, located) if ok]
        chosen = [located_names[i] for i in _farthest_points(mids[located], max_pairs)]
        if len(chosen) < max_pairs:  # too few located pairs: unlocated ones too
            unlocated = [name for name, ok in zip(names, located) if not ok]
            chosen += unlocated[: max_pairs - len(chosen)]
        drop = {ch for name in set(names) - set(chosen) for ch in pairs[name]}
        return raw.pick([ch for ch in raw.ch_names if ch not in drop])


def _farthest_points(points: np.ndarray, n: int) -> list[int]:
    """Indices of ``n`` of ``points`` spread by farthest-point sampling, from the
    point farthest from their centroid."""
    if len(points) <= n:
        return list(range(len(points)))
    first = int(((points - points.mean(axis=0)) ** 2).sum(axis=1).argmax())
    chosen = [first]
    distance = ((points - points[first]) ** 2).sum(axis=1)
    for _ in range(n - 1):
        nxt = int(distance.argmax())
        chosen.append(nxt)
        distance = np.minimum(distance, ((points - points[nxt]) ** 2).sum(axis=1))
    return chosen


#: How each study's fNIRS channel positions reach MNE's head frame (origin between
#: LPA and RPA, x towards RPA, y towards the nasion, z up), for
#: :class:`FnirsHeadPositions`; the other studies keep per-recording relative
#: positions. ``"landmarks"``: the recording's own nasion / LPA / RPA (MNE's
#: ``get_ras_to_neuromag_trans``), after a power-of-10 unit fix: identity for
#: positions already in the head frame (Luke2021Analysis, Ds004514, Ds004541,
#: Ds005963, Nm000175; two studies whose study classes
#: move their left-handed SNIRF frame there); fsaverage's MNI fiducials labeled head
#: for MNI positions (Gao2023Short, Ajra2026Multimodal, Ds007714); SNIRF landmarks
#: that MNE reads 1e6 times too large (the others).
#: ``"mni"``: MNI coordinates that MNE kept as they are
#: (a ``mni_tal`` montage without fiducials gets an identity transform), moved with
#: fsaverage's MNI fiducials. ``"colin27"``: 10-05 positions in the native frame of
#: MNE's ``colin27_1005`` montage, moved with its fiducials
#: (``compute_native_head_t``). Left-handed landmark frames get their up axis
#: flipped (:class:`FnirsHeadPositions`). Ds007719 (Cambridge) stays relative: its positions
#: lie 0.25 m from the head origin after the landmark transform, which no unit or
#: frame explains.
HEAD_FRAMES: dict[str, str] = {
    **dict.fromkeys(
        (
            "Luke2021Analysis",
            "Ds004514",
            "Ds004541",
            "Ds005963",
            "Nm000175",
            "Gao2023Short",
            "Ajra2026Multimodal",
            "Ds007714",
            "Satish2026Subjective",
            "Yucel2025Quantifying",
            "Ds006459",
            "Geisler2026Profound",
            "Carlton2026Surface",
            "Duwadi2026Decoding",
            "Ds006460",
            "Dubois2024Reliability",
            "Fogarty2025Functional",
            "Ds007473",
            "Ds008798",
        ),
        "landmarks",
    ),
    "Goodrick2026Multimodal": "mni",
    "Guevara2026Resident": "mni",
    "Shin2017OpenFnirs": "colin27",
    "Shin2018SimultaneousFnirs": "colin27",
}


class _NoFiducials(ValueError):
    pass


class _LandmarkUnit(ValueError):
    """Landmarks in no power-of-10 relation to the channel positions that the unit fix
    knows (1 or 1e6)."""


class FnirsHeadPositions(ns.extractors.ChannelPositions):
    """fNIRS channel positions in MNE's head frame, in decimetres, for the studies
    of ``head_frames`` (study name -> method, see :data:`HEAD_FRAMES`), without
    per-recording centring or scaling, so that positions compare across studies;
    the channels of the other studies keep ``normalize`` (relative positions).

    A recording of such a study without nasion / LPA / RPA keeps relative
    positions, with a warning. Head-frame midpoints lie 0.085-0.145 m from the head
    origin (median per recording, :attr:`RADIUS`); a recording outside it but within
    :attr:`PLAUSIBLE` (e.g. 5 of the 63 Ds007714 recordings, down to 0.056 m) keeps
    relative positions too, with a warning; one outside :attr:`PLAUSIBLE` raises, as
    it would mean a wrong unit or frame. In decimetres (``head_factor``), coordinates span about -1.3 to
    1.3, the range of the relative positions (``center_and_scale``: unit mean
    squared norm over 3 coordinates).
    """

    n_spatial_dims: tp.Literal[2, 3] = 3
    normalize: tp.Literal["min_max", "center_and_scale"] | None = "center_and_scale"
    head_frames: dict[str, tp.Literal["landmarks", "mni", "colin27"]] = {}
    head_factor: float = 10.0
    RADIUS: tp.ClassVar[tuple[float, float]] = (0.085, 0.145)
    PLAUSIBLE: tp.ClassVar[tuple[float, float]] = (0.04, 0.2)

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self.n_spatial_dims != 3 or self.include_optodes:
            raise ValueError("FnirsHeadPositions gives 3-D channel midpoints")

    def _per_recording(self, event: etypes.MneRaw, ta: tp.Any) -> torch.Tensor:
        study = (event.extra or {}).get("study")
        method = None if study is None else self.head_frames.get(study)
        if method is None:
            return super()._per_recording(event, ta)
        positions = self._named_positions(ta, None)
        valid = ~np.isnan(positions).any(axis=1)
        try:
            trans = self._head_trans(method, event, positions[valid])
        except _NoFiducials:  # e.g. 2 of Yucel2025Quantifying's 552: relative ones
            logger.warning(
                "%s: a recording without fiducials keeps relative positions", study
            )
            return super()._per_recording(event, ta)
        positions[valid] = mne.transforms.apply_trans(trans, positions[valid])
        if method == "landmarks" and np.median(positions[valid, 2]) < 0:
            # a left-handed source frame (millimetres with x left, y inferior, z anterior,
            # as Carlton2026Surface's SNIRFs store it) keeps x (LPA -> RPA) and
            # y (-> nasion) but turns z = x cross y down: scalp channels lie above the
            # plane of the fiducials
            positions[valid, 2] *= -1
        radius = float(np.median(np.linalg.norm(positions[valid], axis=1)))
        if not self.PLAUSIBLE[0] <= radius <= self.PLAUSIBLE[1]:
            raise ValueError(
                f"{study} ({method}): channels {radius:.3f} m from the head origin "
                f"(median), outside {self.PLAUSIBLE}: wrong unit or frame"
            )
        if not self.RADIUS[0] <= radius <= self.RADIUS[1]:
            logger.warning(
                "%s: a recording %.3f m from the head origin (median, outside %s) "
                "keeps relative positions",
                study,
                radius,
                self.RADIUS,
            )
            return super()._per_recording(event, ta)
        positions = np.nan_to_num(positions * self.head_factor, nan=self.INVALID_VALUE)
        return torch.from_numpy(positions).float()

    @staticmethod
    def _head_trans(
        method: str, event: etypes.MneRaw, positions: np.ndarray
    ) -> np.ndarray:
        """4 x 4 transform of ``positions`` (m, as the recording stores them) to MNE's
        head frame."""
        if method == "colin27":
            montage = mne.channels.make_standard_montage("colin27_1005")
            return mne.channels.compute_native_head_t(montage)["trans"]
        if method == "mni":
            fids = {
                int(f["ident"]): f["r"] for f in mne.coreg.get_mni_fiducials("fsaverage")
            }
        else:  # landmarks
            return _landmark_head_trans(event.read().info["dig"], positions)
        # LPA 1, nasion 2, RPA 3 (FIFFV_POINT_LPA / NASION / RPA)
        return mne.transforms.get_ras_to_neuromag_trans(fids[2], fids[1], fids[3])


def _landmark_head_trans(dig: list | None, positions: np.ndarray) -> np.ndarray:
    """4 x 4 transform of ``positions`` (m, as the recording stores them) to MNE's
    head frame, from the nasion / LPA / RPA of ``dig`` after a power-of-10 unit fix."""
    fids = {int(d["ident"]): d["r"] for d in dig or [] if int(d["kind"]) == 1}
    if not {1, 2, 3} <= set(fids):
        raise _NoFiducials("no nasion / LPA / RPA in the recording's dig")
    ratio = np.median(np.linalg.norm([fids[i] for i in (1, 2, 3)], axis=1))
    ratio /= np.median(np.linalg.norm(positions, axis=1))
    scale = 10.0 ** round(float(np.log10(ratio)))
    if scale not in (1.0, 1e6):
        raise _LandmarkUnit(f"landmarks {ratio:.3g} times the channel positions")
    fids = {i: r / scale for i, r in fids.items()}
    # LPA 1, nasion 2, RPA 3 (FIFFV_POINT_LPA / NASION / RPA)
    return mne.transforms.get_ras_to_neuromag_trans(fids[2], fids[1], fids[3])


class FnirsChannelFeatures(ChannelFeatures):
    """:class:`ChannelFeatures` of fNIRS
    channels: each channel's MNI305 position (its source-detector midpoint, in meters:
    the frame of every device's ``coord_frame="mni"``), region and type, each where
    known.

    ``frames`` (method -> studies) sets how a study's stored positions reach MNI305:

    - ``"mni"``: they are there (MNI-native exports, NEMAR's estimated placements, 10-05
      positions of MNE's ``colin27_1005``, whose native frame is fsaverage's);
    - ``"mni_cortex"``: MNI305 positions projected onto the cortex (published
      per-channel coordinates, at most :attr:`CORTEX_DEPTH` below the scalp), moved to
      the nearest point of fsaverage's scalp, where the other studies' midpoints lie;
    - ``"mni152_cortex"``: the same in MNI152 (the SPM / AAL frame most fNIRS
      registration tools report), first moved to MNI305 by FreeSurfer's affine
      (:data:`neuralfetch.utils.fnirs_placement.MNI152_TO_MNI305`, 2-3 mm);
    - ``"head"``: MNE's head frame, moved by
      :func:`neuralset.extractors.channels.fsaverage_head_to_mni` (as EEG's
      ``coord_frame="mni"``), the frame of the paper placements the study classes
      write into flat probe drawings (their ``FNIRS_PLACEMENT``,
      :func:`neuralfetch.utils.fnirs_placement.place`);
    - ``"landmarks"``: the head frame of the recording's own nasion / LPA / RPA (after a
      power-of-10 unit fix; a left-handed frame gets its up axis flipped), then as
      ``"head"``;
    - ``"nemar_montage"``: not the stored positions but the study's
      ``fsaverage_optodes(timeline)`` (NEMAR's fnirs-montage derivative: registered
      or reported positions, else estimates at the region the dataset states).

    ``anchors`` and ``channel_coordinates``: ignored (the study classes place flat
    drawings); kept so that earlier checkpoints' configs load.

    The channels of the other studies (flat drawings included), and
    those of a recording whose midpoints lie more than ``max_scalp_distance`` (m,
    median) from fsaverage's scalp (a wrong frame or unit; with a warning), get no
    position: zeros with ``zero_unknown``, a position known to be unknown (the learned
    code of ``ChannelPositionEmbeddings(unknown_position=True)``). No fNIRS study
    labels regions (``ch_regions``), and the fNIRS types (``hbo``, ``hbr``) are not in
    ``ChannelType.CH_TYPES``: region and type are unknown.
    """

    coord_frame: tp.Literal["mni"] = "mni"
    zero_unknown: bool = True
    frames: dict[
        tp.Literal[
            "mni", "mni_cortex", "mni152_cortex", "head", "landmarks", "nemar_montage"
        ],
        list[str],
    ] = {}
    # deprecated: anchors, channel_coordinates
    anchors: dict[str, list[str]] = {}
    channel_coordinates: dict[str, dict[str, tuple[float, float, float]]] = {}
    max_scalp_distance: float = 0.02
    CORTEX_DEPTH: tp.ClassVar[float] = 0.05

    _methods: dict[str, str] = pydantic.PrivateAttr()

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        self._methods = {}
        for method, studies in self.frames.items():
            for study in studies:
                if self._methods.setdefault(study, method) != method:
                    raise ValueError(f"{study} in two frames of {self.frames}")

    def _positions(
        self, event: etypes.MneRaw, ta: tp.Any, info: mne.Info
    ) -> torch.Tensor:
        study = (event.extra or {}).get("study")
        method = None if study is None else self._methods.get(study)
        locs = np.array(ta.header["ch_locs"], dtype=np.float64)
        if method == "nemar_montage":
            mids = self._nemar_midpoints(event, ta.ch_names)
        else:
            mids = locs[:, :3]
        located = np.isfinite(mids).all(axis=1) & (mids != 0).any(axis=1)
        out = np.full_like(mids, np.nan)
        flat = located.any() and np.ptp(mids[located, 2]) < 1e-6
        if method is not None and located.any() and not flat:
            try:
                out[located] = self._to_mni(method, mids[located], info)
            except (_NoFiducials, _LandmarkUnit) as error:  # landmarks
                # e.g. 6 of the 63 Ds007714 recordings: landmarks 3.3-3.6 times
                # the positions' scale
                logger.warning("%s: a recording has no positions (%s)", study, error)
            else:
                distances, nearest = fnirs_placement.fsaverage_scalp().query(out[located])
                limit = (
                    self.CORTEX_DEPTH
                    if method in fnirs_placement.CORTEX_FRAMES
                    else self.max_scalp_distance
                )
                if not float(np.median(distances)) <= limit:
                    logger.warning(
                        "%s (%s): a recording %.3f m from fsaverage's scalp (median) "
                        "has no positions",
                        study,
                        method,
                        float(np.median(distances)),
                    )
                    out[:] = np.nan
                elif method in fnirs_placement.CORTEX_FRAMES:
                    out[located] = fnirs_placement.fsaverage_scalp().data[nearest]
        unknown = 0.0 if self.zero_unknown else self.INVALID_VALUE
        return torch.from_numpy(np.nan_to_num(out * self.factor, nan=unknown)).float()

    @staticmethod
    def _to_mni(method: str, mids: np.ndarray, info: mne.Info) -> np.ndarray:
        """``mids`` (m) in MNI305 (on the cortex for a cortex frame)."""
        if method in ("mni", "mni_cortex", "nemar_montage"):
            return mids
        if method == "mni152_cortex":
            return fnirs_placement.mni152_to_mni305(mids)
        if method == "landmarks":
            trans = _landmark_head_trans(info["dig"], mids)
            mids = mne.transforms.apply_trans(trans, mids)
            if np.median(mids[:, 2]) < 0:  # a left-handed frame: z = x cross y down
                mids[:, 2] *= -1
        return mne.transforms.apply_trans(fsaverage_head_to_mni(), mids)

    @staticmethod
    def _nemar_midpoints(event: etypes.MneRaw, ch_names: list[str]) -> np.ndarray:
        """``(channels, 3)`` midpoints of the recording's source-detector pairs
        (``S1_D2 hbo``: ``S1`` and ``D2``) between the study's ``fsaverage_optodes``,
        NaN where it has none."""
        loader = ns.events.study.SpecialLoader.from_json(str(event.filepath))
        study = loader.method.__self__  # type: ignore[attr-defined]  # its study
        try:
            optodes = study.fsaverage_optodes(loader.timeline)
        except FileNotFoundError:  # a recording without an estimated montage
            optodes = {}
        nan = np.full(3, np.nan)
        out = []
        for name in ch_names:
            source, _, detector = name.split(" ")[0].partition("_")
            pair = [optodes.get(source, nan), optodes.get(detector, nan)]
            out.append(np.mean(pair, axis=0))
        return np.array(out).reshape(-1, 3)
