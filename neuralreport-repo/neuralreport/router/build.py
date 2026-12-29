# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Config builders: route a (device, task) or built events into a config.

Turns the taxonomy from :mod:`.classify` into a validation TOML dict /
:class:`StudyValidation` (``build_validation_data_config`` / ``build_validation``)
and routes a built events DataFrame the same way (``select_data_config`` /
``select``) by first classifying it.
"""

import copy
import typing as tp

import pandas as pd

from neuralset import extractors

from ..analysis import participant_target_values
from ..config import ConfigMapping, StudyValidation
from ..transforms import DropDuplicateOnsets, FilterReadingEvents
from . import _fmri_source, classify, defaults

# The NON-fMRI router defaults (device extractors, the fast set, the per-task
# event taxonomy, the fast-front-end frequency/clamp, and the compute
# infra/tier blocks) are sourced from the shared, tracked TOMLs under
# ``router/defaults/`` (see :mod:`.defaults`) so they live in one transparent
# place.  The fMRI constants below (mesh vertex counts, source-space preference,
# connectivity parcellation, HRF window/offset) stay hardcoded here: they are the
# authoritative fMRI behaviour and are a superset of what ``fmri.toml`` carries.
_ROUTER_DEFAULT_TIER: str = defaults.tiers()["default_tier"]


# device alias -> canonical device, and canonical device -> extractor class.  The
# alias map is logic (kept here); the extractor name per device is read from each
# device's default TOML.
_DEVICE_EXTRACTOR: dict[str, str] = {
    device: defaults.neural(device)["extractor"] for device in defaults.CANONICAL_DEVICES
}
for _alias, _canon in defaults.DEVICE_ALIASES.items():
    _DEVICE_EXTRACTOR[_alias] = _DEVICE_EXTRACTOR[_canon]


_FAST_EXTRACTORS: frozenset[str] = frozenset(
    defaults.neural(device)["extractor"]
    for device in defaults.CANONICAL_DEVICES
    if defaults.neural(device)["frontend"] == "fast"
)

# shared presets of the fast front-ends (``preset`` in the device TOMLs)
_DEVICE_PRESET: dict[str, str] = {
    defaults.neural(device)["extractor"]: defaults.neural(device)["preset"]
    for device in defaults.CANONICAL_DEVICES
    if "preset" in defaults.neural(device)
}


def _preset(preset: str) -> ConfigMapping:
    """Config of shared *preset*, from the defaults (see :func:`.defaults.preset`)."""
    return defaults.preset(preset)


def _device_preset(
    extractor_name: str,
    *,
    frequency: float | None,
    bandpass: tuple[float, float] | None | tp.Literal["default"],
) -> ConfigMapping:
    """A fast device's preset, with the caller's explicit rate and band on top.

    The preset is the default: an explicit *frequency* or *bandpass* is
    intentional and wins (``bandpass=None`` drops the band-pass, keeping the
    notch and scaler), at the cost of a cache entry of its own rather than the
    shared preset's.
    """
    neuro = _preset(_DEVICE_PRESET[extractor_name])
    if frequency is not None:
        neuro["frequency"] = float(frequency)
    if bandpass is None:
        neuro.pop("filter", None)
    elif bandpass != "default":
        neuro["filter"] = [float(bandpass[0]), float(bandpass[1])]
    return neuro


# Per-device epoch front-end overrides, read from each device TOML so every
# neural type is independently editable.  Keyed by extractor class name -- what
# ``_neuro_frontend`` receives.  ``frequency`` is omitted for the
# haemodynamic/native devices (fMRI/fNIRS resample at ``"native"``).
# ``_DEVICE_BASELINE`` is *optional*: a device that declares a fixed
# ``(start, end)`` window baseline-corrects on it verbatim (iEEG); a device
# without one falls back to the epoch's pre-onset slice (see
# ``_pre_onset_baseline`` / ``_resolve_baseline``).  ``_DEVICE_CHUNK`` is the
# per-device video ChunkEvents duration (max, min): a hemodynamic device
# (fMRI/fNIRS) declares long 60/30 s clips because the slow BOLD/haemodynamic
# response needs them; a fast device falls back to the 2/1 s ``video.toml``
# default.  ``_DEVICE_TRF_WINDOW`` is the per-device TRF lag window, taken from a
# hemodynamic device's own analysis ``window`` so the TRF scans the device
# response timescale; fast devices fall back to ``audio.toml``'s TRF window.
_DEVICE_FREQUENCY: dict[str, float] = {}
_DEVICE_CLAMP: dict[str, float] = {}
_DEVICE_BASELINE: dict[str, tuple[float, float]] = {}
_DEVICE_CHUNK: dict[str, tuple[float, float]] = {}
_DEVICE_TRF_WINDOW: dict[str, tuple[float, float]] = {}
for _device in defaults.CANONICAL_DEVICES:
    _spec = defaults.neural(_device)
    _ext = _spec["extractor"]
    _freq = _spec.get("frequency")
    if isinstance(_freq, (int, float)):
        _DEVICE_FREQUENCY[_ext] = float(_freq)
    if "clamp" in _spec:
        _DEVICE_CLAMP[_ext] = float(_spec["clamp"])
    if "baseline" in _spec:
        _bl = _spec["baseline"]
        _DEVICE_BASELINE[_ext] = (float(_bl[0]), float(_bl[1]))
    if "chunk_max_duration" in _spec and "chunk_min_duration" in _spec:
        _DEVICE_CHUNK[_ext] = (
            float(_spec["chunk_max_duration"]),
            float(_spec["chunk_min_duration"]),
        )
    # Hemodynamic front-ends (non-``fast``) default the TRF lag window to their
    # own analysis window; fast electrophysiology keeps the audio.toml fallback.
    if _spec.get("frontend") != "fast":
        _win = _spec["window"]
        _DEVICE_TRF_WINDOW[_ext] = (float(_win[0]), float(_win[1]))


# Total vertex counts (both hemispheres) for the fsaverage surface meshes the
# fMRI ``SurfaceProjector`` can target, read from ``fmri.toml``'s ``[mesh.*]``
# table -- the single source of truth, shared with :func:`defaults.resolve_mesh`.
# Used to stamp ``fmri_meta.n_vertices`` and to recognise a source template that
# is already a mesh (see ``_choose_fmri_mesh``).
_MESH_N_VERTICES: dict[str, int] = {
    _mesh_name: int(_mesh_spec["n_vertices"])
    for _mesh_name, _mesh_spec in defaults.neural("fmri")["mesh"].items()
}


#: Number of Schaefer-2018 parcels the connectivity route reduces an fMRI scan
#: to.  1000 ROIs keep the connectivity matrix under ``MAX_CONNECTIVITY_FEATURES``,
#: and match the shared ``fmri_schaefer1000`` preset (shared cache).
_CONNECTIVITY_N_ROIS: int = 1000


#: Devices whose subject-level label (``diagnosis``/``group``) is routed to a
#: connectivity classification.  fMRI reduces to comparable Schaefer ROIs; EEG
#: and MEG use sensor-space connectivity over all channels.  iEEG (and EMG) are
#: excluded: subject-specific electrode montages give no comparable
#: cross-subject node space, so vectorised connectivity features aren't aligned.
_CONNECTIVITY_DEVICES: frozenset[str] = frozenset({"fmri", "eeg", "meg"})


def _connectivity_roi_projection() -> ConfigMapping:
    """The ``AtlasProjector`` reducing a volumetric fMRI scan to Schaefer ROIs.

    A subject-level connectivity classification (e.g. ``diagnosis``) needs a
    tractable node count: full fsaverage vertices make the correlation matrix
    (``O(n^2)``) and its vectorised upper triangle enormous.  A volumetric
    Schaefer parcellation collapses the MNI scan to ``_CONNECTIVITY_N_ROIS``
    parcel timeseries, so connectivity is computed over ROIs rather than voxels.

    ``resampling_target="labels"`` resamples each scan onto the fixed 2 mm atlas
    grid (rather than the atlas onto each scan), so every subject yields the same
    ``_CONNECTIVITY_N_ROIS`` parcels -- a prerequisite for stacking each subject's
    upper-triangle vector.  The 2 mm atlas keeps that resample affordable.
    """
    return {
        "name": "AtlasProjector",
        "atlas": "schaefer_2018",
        "atlas_kwargs": {"n_rois": _CONNECTIVITY_N_ROIS, "resolution_mm": 2},
        "resampling_target": "labels",
    }


# Preferred fMRI *source* templates, most-preferred first.
#
# The fMRI front-end pairs a volumetric source space with a ``SurfaceProjector``
# that resamples it onto an fsaverage mesh, so the source we want is a
# projectable *volumetric* template.  neuralset's deprecated ``from_space="auto"``
# got this backwards for surface meshes (it only searched for ``fsaverage*``
# *source* spaces and raised "No matching space" on the usual MNI/T1w data), so
# the router instead detects the study's available spaces and picks the first
# match here, emitting an explicit ``query`` (the modern, non-deprecated
# selector).  MNI templates win over the subject-native ``T1w`` because they are
# the canonical group space fmriprep emits.
_FMRI_SPACE_PREFERENCE: tuple[str, ...] = (
    "MNI152NLin2009cAsym",
    "MNI152NLin2009aSym",
    "MNI152NLin6Asym",
)

# Default source template when a study's available spaces cannot be sniffed at
# routing time (e.g. the classification slice carries no ``space`` column): the
# standard fmriprep group template.
_FMRI_DEFAULT_SPACE: str = "MNI152NLin2009cAsym"

# Per-study fMRI source-space *overrides*, keyed by lowercased study name.  This
# is only an escape hatch for studies where the generic detection + preference
# above picks the wrong template; normal studies need no entry here.
_FMRI_SOURCE_SPACE: dict[str, str] = {}

# Studies whose fMRI data is already reduced below a volume or an fsaverage
# surface (atlas parcels, or a flattened / ROI voxel vector), keyed by lowercased
# study name.  ``SurfaceProjector`` takes only a 4-D volume or a 2-D
# fsaverage-sized surface and raises on anything else, and the router cannot see
# a recording's shape from the events: they report ``space="custom"``, as do
# most plain volumes. They are scored on their own dimensions, unprojected,
# until the study classes emit a space label that marks the data as reduced and
# the router can check that instead.
_FMRI_UNPROJECTED: frozenset[str] = frozenset(
    {
        "gifford2025algonauts",  # Schaefer-1000 parcels
        "hebart2023thingsbetas",  # flattened voxel betas
        "allen2022massive",  # NSD ROI voxels
        "allen2022massivesample",
    }
)


# Default fMRI *target* mesh: the fsaverage5 surface the ``SurfaceProjector``
# samples a volumetric (MNI / T1w / custom-volume) source onto, as in the shared
# ``fmri_fs5`` preset (shared cache).
_FMRI_DEFAULT_MESH: str = "fsaverage5"

# User-selectable fMRI projections (the ``--projection`` axis, orthogonal to the
# scope ``--tier``).  Each resolves to a shared preset so its features land in
# the team cache:
#   ``"schaefer1000"`` -> the ``fmri_schaefer1000`` ``AtlasProjector`` (~1k cortical
#       parcels, ~fsaverage3 cost); the lighter default where an MNI volume exists.
#   ``"fs5"``          -> the ``fmri_fs5`` ``SurfaceProjector`` on ``fsaverage5``.
# ``None`` (auto) picks ``schaefer1000`` for a volumetric source and the study's
# own (capped) surface mesh for a surface-native source -- see
# :func:`_resolve_fmri_projection`.  An atlas needs a volume, so a surface-only
# study cannot take ``schaefer1000``.
_FMRI_PROJECTIONS: tuple[str, ...] = (
    "schaefer1000",
    "schaefer100",
    "fs5",
    *defaults.neural("fmri")["mesh"],
)

# Default functional-network parcellation for the encoding breakdown of an atlas
# (Schaefer) projection.  Parcels have no per-vertex surface, so the breakdown
# (per-network score bars + a network-coloured brain) is their primary map and
# is defaulted on; the ``--network-atlas`` flag still overrides it.  CAB-NP (Ji
# et al. 2019) is the recognisable 12-network community partition.
_FMRI_DEFAULT_PARCEL_NETWORK_ATLAS: str = "cabnp"

# Surface source templates that alias to a ``SurfaceProjector`` mesh name:
# fmriprep emits ``fsaverage`` for the 164k mesh, which the projector (and
# :data:`_MESH_N_VERTICES`) name ``fsaverage7``.
_FMRI_MESH_ALIASES: dict[str, str] = {"fsaverage": "fsaverage7"}

# Per-study fMRI *target-mesh* overrides, keyed by lowercased study name.  Escape
# hatch for a study whose native surface template can't be sniffed from the
# routing events' ``space`` column; the value must be an fsaverage mesh the
# projector supports (see :data:`_MESH_N_VERTICES`).
_FMRI_MESH: dict[str, str] = {}


# Hemodynamic (fMRI) analysis window, relative to stimulus onset.  The BOLD
# response peaks ~4-6 s after onset and decays over ~12-20 s, so 0-12 s samples
# the full rise-peak-decay and leaves the informative HRF peak in the window's
# interior (not clipped at an edge) and inside the (3, 8) s verdict band.
_HEMO_WINDOW: tuple[float, float] = (0.0, 12.0)


# Hemodynamic lag applied as ``FmriExtractor.offset``.  Kept at 0 so the axis
# stays stimulus-relative (the delayed BOLD is captured by the wide _HEMO_WINDOW,
# not by shifting the axis); a non-zero offset would push the peak out of the
# stimulus-relative (3, 8) s verdict band.
_HEMO_OFFSET: float = 0.0


# fNIRS is haemodynamic but *sensor*-based (an MneRaw subclass), not a surface
# projection like fMRI: the response is slow (peaks ~5-7 s post-onset) and the
# recording rate is low (~5 Hz), so it keeps the native rate + a haemodynamic
# band-pass and epochs over a wide window rather than the fast M/EEG one.  Both
# are read from ``fnirs.toml`` (``window`` / ``band``).
_fnirs_defaults = defaults.neural("fnirs")
_FNIRS_WINDOW: tuple[float, float] = (
    float(_fnirs_defaults["window"][0]),
    float(_fnirs_defaults["window"][1]),
)


_FNIRS_BAND: tuple[float, float] = (
    float(_fnirs_defaults["band"][0]),
    float(_fnirs_defaults["band"][1]),
)


class _TaskSpec(tp.NamedTuple):
    """Static taxonomy of a canonical task name."""

    family: str
    timing: str  # "" for categorical / none
    stimulus: str  # embedding stimulus key ("image"/"word"/"audio"); "" otherwise


# Static taxonomy per canonical task, read from each event type's default TOML
# (``family`` / ``timing`` / ``stimulus``).
_TASK_SPECS: dict[str, _TaskSpec] = {
    task: _TaskSpec(
        defaults.event(task)["family"],
        defaults.event(task)["timing"],
        defaults.event(task)["stimulus"],
    )
    for task in defaults.CANONICAL_EVENTS
}


_TASK_ALIASES: dict[str, str] = {
    # embedding / discrete -- image
    "image": "image",
    "picture": "image",
    "rsvp": "image",
    "visual": "image",
    # embedding / discrete -- word
    "word": "word",
    "reading": "word",
    "language": "word",
    # embedding / discrete -- video
    "video": "video",
    "movie": "video",
    "clip": "video",
    "film": "video",
    # embedding / continuous -- heard audio (speech/music/sound; any `Audio` event)
    "audio": "audio",
    "speech": "audio",
    "listening": "audio",
    "sound": "audio",
    # embedding / discrete -- read multi-word text
    "sentence": "sentence",
    "text": "sentence",
    # categorical
    "categorical": "categorical",
    "classification": "categorical",
    "oddball": "categorical",
    "p300": "categorical",
    "erp": "categorical",
    "binary": "categorical",
    "condition": "categorical",
    # description (free-text label decoding via DescriptionToWord -> SpacyEmbedding)
    "description": "description",
    "desc": "description",
}


# Per-task epoch window, read from each event type's default TOML.  These are the
# fast-front-end windows (the fMRI / fNIRS front-ends override the window on the
# device side).
_DEFAULT_WINDOW: dict[str, tuple[float, float]] = {
    task: tuple(defaults.event(task)["window"])  # type: ignore[misc]
    for task in defaults.CANONICAL_EVENTS
}


# Video clips are chunked to a fixed ~2 s length before embedding (matches
# neuro_benchmarks' ChunkEvents on Shirazi2024HbnVideo): long movies become many
# short clips so the decode has enough events, and every clip is long enough for
# the VideoMAE 16-frame sampler.  The video epoch window (``_DEFAULT_WINDOW``)
# spans a single chunk.  These are the fast-device durations read from
# ``video.toml``; hemodynamic devices override them via ``_DEVICE_CHUNK``.
_video_defaults = defaults.event("video")
_VIDEO_CHUNK_MAX_S: float = float(_video_defaults["chunk_max_duration"])
_VIDEO_CHUNK_MIN_S: float = float(_video_defaults["chunk_min_duration"])


# Per-task default trigger event type used by the (device, task) build API.
# The events-based ``select`` path overrides ``categorical`` with the concrete
# detected type ("Stimulus" or "Action"); "Stimulus" is only the fallback when
# no events are available to sniff.
_DEFAULT_EVENT_TYPE: dict[str, str] = {
    task: defaults.event(task)["event_type"] for task in defaults.CANONICAL_EVENTS
}


# Resample rate (Hz) for the fast electrophysiology front-end (M/EEG/iEEG/EMG),
# read from the EEG device TOML (the fast devices share one rate).  fNIRS ignores
# this (native ~5 Hz) and fMRI is ``frequency="native"`` (1/TR).  Used as the
# fallback when a device TOML declares no ``frequency`` (see ``_DEVICE_FREQUENCY``).
_DEFAULT_FREQUENCY: float = float(defaults.neural("eeg")["frequency"])

#: Cross-validation folds when the study ships no train/test split of its own.
_DEFAULT_N_SPLITS: int = 5

#: Participants in the light tier, per class for subject-label routes.
_LIGHT_N_SUBJECTS: int = 3


# Outlier cap (in RobustScaler-scaled units) applied last in the neuro
# preprocessing chain (shared fallback for the fast + fNIRS front-ends), read from
# the EEG device TOML.  Per-device overrides live in ``_DEVICE_CLAMP``.
_CLAMP: float = float(defaults.neural("eeg")["clamp"])


# Per-task epoch decimation for the decoding step, read from each epoch event
# type's default TOML (``decoding_time_decimation``).  Continuous heard audio has
# no epoch decimation and so is absent here.
_DECODING_TIME_DECIMATION: dict[str, int] = {
    _task: int(_td)
    for _task in defaults.CANONICAL_EVENTS
    if (_td := defaults.event(_task).get("decoding_time_decimation")) is not None
}


# Mel filter-bank size for the continuous-speech log-Mel target, matching the
# neuro_benchmarks ``audio.n_mels`` (and MelSpectrum's own default), read from
# ``audio.toml``.
_N_MELS: int = int(defaults.event("audio")["n_mels"])


# Embedding extractors that run a torch model and therefore want a GPU worker:
# the ones the router emits (image DINOv2 / video VideoMAE / sentence
# multilingual BERT) plus Wav2VecBert, which a hand-written encoding override may
# use.  Keep it in sync with the analysis heads in
# ``build_validation_data_config``.  The routed speech target is absent: its
# log-Mel is a torchaudio transform that runs fine on CPU.
_GPU_BOUND_EXTRACTORS: frozenset[str] = frozenset(
    {
        "HuggingFaceImage",
        "HuggingFaceSentence",
        "HuggingFaceText",
        "HuggingFaceVideo",
        "Wav2VecBert",
    }
)


def _config_needs_gpu(config: ConfigMapping) -> bool:
    """Return ``True`` when any extractor in *config* is GPU-bound.

    Walks the assembled config recursively so nested extractor specs -- e.g.
    ``ToStatic``'s wrapped ``extractor`` and the ``encoding`` override's
    extractor -- are all inspected against :data:`_GPU_BOUND_EXTRACTORS`.
    """

    def _scan(node: tp.Any) -> bool:
        if isinstance(node, dict):
            name = node.get("name")
            if isinstance(name, str) and name in _GPU_BOUND_EXTRACTORS:
                return True
            return any(_scan(v) for v in node.values())
        if isinstance(node, (list, tuple)):
            return any(_scan(v) for v in node)
        return False

    return _scan(config)


def _deep_merge(base: ConfigMapping, override: tp.Mapping[str, tp.Any]) -> None:
    """Recursively merge *override* into *base* in place (override wins)."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)


def _iter_extractor_names(node: tp.Any) -> tp.Iterator[str]:
    """Yield every ``name`` discriminator value nested anywhere in *node*."""
    if isinstance(node, dict):
        name = node.get("name")
        if isinstance(name, str):
            yield name
        for value in node.values():
            yield from _iter_extractor_names(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from _iter_extractor_names(value)


def _apply_embedding_override(
    extractor: ConfigMapping, embedding: str | ConfigMapping
) -> None:
    """Apply an open embedding override to the head *extractor* in place.

    A string sets ``model_name`` on the primary embedding extractor (the inner
    extractor for a ``ToStatic`` video head); a dict is deep-merged over the
    extractor block (so it can target nested keys or swap the ``name``).  Every
    resulting ``name`` discriminator must be a neuralset-registered extractor
    (:func:`defaults.validate_extractor_name`); field-level validation (e.g. a
    model id) is left to neuralset.
    """
    if isinstance(embedding, str):
        target = extractor
        if target.get("name") == "ToStatic" and isinstance(target.get("extractor"), dict):
            target = target["extractor"]
        target["model_name"] = embedding
    elif isinstance(embedding, dict):
        _deep_merge(extractor, embedding)
    else:
        raise classify.RouteError(
            "embedding override must be a model_name string or an extractor dict, "
            f"got {type(embedding).__name__}."
        )
    for name in _iter_extractor_names(extractor):
        defaults.validate_extractor_name(name)


def _release_gpu_on_cpu_extractors(config: ConfigMapping) -> None:
    """Keep CPU extractors off a shared GPU tier, respecting explicit overrides.

    Only registered infra-capable extractors accept an override; wrappers are
    traversed to their children. GPU-backed classes retain their GPU defaults.
    """

    def visit(node: tp.Any) -> None:
        if isinstance(node, dict):
            name = node.get("name")
            cls = (
                extractors.BaseExtractor._CLASSES.get(name)
                if isinstance(name, str)
                else None
            )
            field = getattr(cls, "model_fields", {}).get("infra")
            if field is not None and name not in _GPU_BOUND_EXTRACTORS:
                if not getattr(field.default, "gpus_per_node", None):
                    node.setdefault("infra", {}).setdefault("gpus_per_node", 0)
            for value in node.values():
                visit(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                visit(value)

    visit(config)


def _default_slurm_infra(gpus_per_node: int | None = None) -> ConfigMapping:
    """The default SLURM ``[infra]`` block stamped onto routed tier overlays.

    Both tiers run on SLURM -- they differ only in *scope* (light = a few
    participants for fast iteration, full = all participants), never in compute
    executor.  Running light on SLURM is what lets the per-participant decoding /
    encoding SlidingWindow fits fan out across workers (one job per participant) and
    the dense-embedding extractor claim its own GPU, instead of being serialised
    on the submitting host.  A single local participant's 550 (timepoints x folds)
    RidgeCV fits alone take hours; locality, not science, was the bottleneck.
    The cluster is ``"auto"``: SLURM where ``sbatch`` is reachable, else a capped
    local process pool (``_placement._resolve_cluster``), so a routed config also
    runs on a machine without SLURM. CLI flags (e.g. ``--cluster local``) still
    win, so a genuinely local run remains one flag away.

    No partition / QOS / account is stamped here, so the routed TOML stays
    site-agnostic: each job's placement is resolved when it is built, from the
    ``NEURALREPORT_DEFAULT_SLURM_*`` variables (separate CPU and GPU partition /
    QOS, see :func:`neuralreport._placement.site_slurm_defaults`), else SLURM's own
    cluster defaults.

    ``gpus_per_node`` (when set) requests that many GPUs per worker.  The router
    passes ``1`` for configs whose extractor runs a torch model (HuggingFace
    image/video/speech embeddings), so ``--tier light`` lands the embedding /
    GPU-capable decoding on a GPU node instead of crashing a CPU-only worker
    with ``No CUDA GPUs are available``; CPU-only routes leave it unset.

    The resource values (``cluster``/``timeout_min``/``mem_gb``/
    ``cpus_per_task``) are read from ``infra.toml``; the derived
    ``gpus_per_node`` is appended last.
    """
    infra: ConfigMapping = defaults.infra()
    if gpus_per_node:
        infra["gpus_per_node"] = int(gpus_per_node)
    return infra


def _default_tiers(
    light_n_subjects: int,
    *,
    gpus_per_node: int | None = None,
    light_query: str | None = None,
    light_description: str | None = None,
) -> ConfigMapping:
    """The ``[tier.light]`` / ``[tier.full]`` overlays stamped onto routed configs.

    ``light`` caps the cohort for a fast iteration; ``full`` runs every
    participant.  Both run on SLURM (see :func:`_default_slurm_infra`) so a
    routed config is immediately tier-runnable via ``--tier light`` /
    ``--tier full``.  ``gpus_per_node`` is forwarded to both overlays' infra (the
    extractor is GPU-bound regardless of cohort size), so a GPU-bound route
    requests a GPU under either tier.

    By default ``light`` keeps the first ``light_n_subjects`` participants
    (``subject_index < N``).  A caller may override the light selection via
    ``light_query`` (e.g. a class-stratified ``subject in [...]`` for a
    subject-level label route, where a plain first-N slice can be single-class);
    ``light_description`` labels that overlay.  The tier descriptions / query
    template are read from ``tier.toml`` and formatted with the effective
    ``light_n_subjects``.  ``full`` also carries the tier's decoding
    ``time_decimation`` (every sample), so the coarser per-task default only
    speeds up ``light``.
    """
    tier = defaults.tiers()
    light, full = tier["light"], tier["full"]
    return {
        "light": {
            "description": light_description
            or light["description"].format(n=light_n_subjects),
            "query": light_query or light["query"].format(n=light_n_subjects),
            "infra": _default_slurm_infra(gpus_per_node),
        },
        "full": {
            "description": full["description"],
            "time_decimation": full["time_decimation"],
            "infra": _default_slurm_infra(gpus_per_node),
        },
    }


def _normalize_device(device: str) -> str:
    key = device.lower().strip() if isinstance(device, str) else ""
    if key not in _DEVICE_EXTRACTOR:
        raise classify.RouteError(
            f"Unknown device {device!r}. Known: {sorted(_DEVICE_EXTRACTOR)}."
        )
    return key


def _normalize_task(task: str) -> str:
    """Resolve a free-form task alias to its canonical task name."""
    key = _TASK_ALIASES.get(task.lower().strip() if isinstance(task, str) else "")
    if key is None:
        raise classify.RouteError(
            f"Unknown task {task!r}. Known aliases: {sorted(_TASK_ALIASES)}."
        )
    return key


def build_validation_data_config(
    study_name: str,
    device: str,
    task: str,
    *,
    response_type: tp.Literal["transient", "induced"] = "transient",
    description: str | None = None,
    event_type: str | None = None,
    window: tuple[float, float] | None = None,
    frequency: float | None = None,
    bandpass: tuple[float, float] | None | tp.Literal["default"] = "default",
    field: str = "code",
    trigger_event: str = "Stimulus",
    description_field: str = "description",
    n_splits: int | None = None,
    split_column: str | None = None,
    split_train_labels: tp.Sequence[str] | None = None,
    chance_level: float | None = None,
    n_classes: int | None = None,
    light_n_subjects: int = 3,
    light_query: str | None = None,
    light_description: str | None = None,
    mesh: str | None = _FMRI_DEFAULT_MESH,
    from_space: str = "auto",
    projection: ConfigMapping | None = None,
    connectivity: ConfigMapping | None = None,
    fmri_frequency: float | None = None,
    fmri_meta: ConfigMapping | None = None,
    embedding: str | ConfigMapping | None = None,
    speech_encoding: tp.Literal["stepwise_mapper", "trf"] = "stepwise_mapper",
    include_infra: bool = True,
    include_tiers: bool = True,
) -> ConfigMapping:
    """Route ``(device, task)`` to a validation TOML dict (incl. ``study_name``).

    The returned dict round-trips: ``tomllib``-equivalent structure that, with
    ``study_name`` popped, validates as a :class:`StudyValidation`.

    Parameters
    ----------
    study_name : str
        Registered study class name (the TOML's ``study_name`` key).
    device : str
        Neural device alias.  Fast-neural (``eeg`` / ``meg`` / ``ieeg`` / ``emg``)
        and hemodynamic ``fmri`` are supported; ``fnirs`` raises
        :class:`RouteError` (no grounded template yet).
    task : str
        Task alias.  Resolves to an ``embedding`` route (``image`` / ``word`` /
        ``speech`` + synonyms) or a ``categorical`` route (``oddball`` / ``p300``
        / ``categorical`` + synonyms).
    response_type : {"transient", "induced"}
        For ``categorical`` tasks: ``transient`` (phase-locked, the grounded
        route) or ``induced`` (oscillatory power; not grounded -> raises).
        Ignored for ``embedding`` tasks.
    description : str or None
        Report description; a sensible default is generated when ``None``.
    event_type : str or None
        Trigger event type; defaults per task.
    window : (float, float) or None
        Epoch ``(start, stop)`` in seconds; defaults per task.
    frequency : float or None
        Fast-electrophysiology resample rate in Hz.  ``None`` (the default) uses
        the device's shared preset rate; a value overrides it (and leaves the
        shared cache).  Ignored for the fMRI/fNIRS front-ends (``"native"``).
    bandpass : (float, float) or None or "default"
        Neuro filter band.  ``"default"`` (the default) uses the fast device's
        shared preset band, or ``fnirs.toml``'s band for fNIRS; ``None`` disables
        the band-pass; a ``(low, high)`` tuple overrides it.
    field : str
        For ``categorical``: the ``Stimulus`` field whose label is classified.
    trigger_event : str
        For ``description``: the categorical event type whose free-text label is
        turned into a synthetic ``Word`` by ``DescriptionToWord`` (``"Stimulus"``
        by default; ``"Action"`` for self-paced motor cues).  Ignored otherwise.
    description_field : str
        For ``description``: the event field ``DescriptionToWord`` reads the label
        from (``"description"`` by default; the transform falls back to
        ``state`` / ``code`` / ``label`` when it is empty).  Ignored otherwise.
    n_splits : int or None
        Cross-validation folds, defaulting to :data:`_DEFAULT_N_SPLITS`.
        Mutually exclusive with *split_column*, which needs no folds.
    split_column : str or None
        Column holding the dataset's own ``train``/``test`` designation.  When
        set, the emitted ``[cv]`` is a ``PresetSplit`` on that column instead of
        shuffled k-fold; see :func:`_dataset_split_column` for why that matters.
    split_train_labels : sequence of str or None
        With *split_column*: the labels ``PresetSplit`` trains on, when not just
        ``train`` (see :func:`_split_train_labels`).
    chance_level : float or None
        For ``categorical``: explicit chance level for the decoding plots /
        verdict.  When ``None``, it is derived as ``1 / n_classes`` if
        ``n_classes`` is given, else left unset for the runner to set from the
        classes actually scored (see :func:`neuralreport.verdict.with_decoding_chance`).
    n_classes : int or None
        For ``categorical``: number of classes, used to derive the chance level
        (``1 / n_classes``) when ``chance_level`` is not passed explicitly.  A
        multiclass task (``n_classes > 2``) therefore gets ``1/C``, not ``0.5``.
    light_n_subjects : int
        Participant cap for the emitted ``[tier.light]`` overlay
        (``subject_index < light_n_subjects``).
    light_query : str or None
        Overrides the default first-N ``[tier.light]`` selection (e.g. a
        class-stratified ``subject in [...]`` for a subject-level label route).
    light_description : str or None
        Description label for the ``[tier.light]`` overlay.
    mesh : str or None
        For ``fmri``: the fsaverage surface the ``SurfaceProjector`` targets
        (also the ``fmri_meta.space``).  ``None`` emits no projection, for data
        already reduced below a volume or surface; ``fmri_meta.space`` is then
        the source space.
    from_space : str
        For ``fmri``: the ``FmriExtractor`` source space (``"auto"`` by default).
    projection : dict or None
        For ``fmri``: an explicit ``[neuro.projection]`` block that overrides the
        default ``SurfaceProjector`` at *mesh* (e.g. an ``AtlasProjector`` that
        reduces the scan to ROIs for a connectivity route).
    connectivity : dict or None
        When set, emit a ``[connectivity]`` block (subject-level connectivity
        analysis / prediction) and *skip* the epoch-locked analysis head
        (extractor / model / scoring / decoding + encoding / evoked / sensor_3d).
        The route then classifies (or regresses) a per-subject target from the
        vectorised connectivity features instead of decoding stimulus events.
    fmri_frequency : float or None
        For ``fmri``: an explicit resample rate in Hz.  ``None`` (the default)
        keeps ``frequency="native"`` (1/TR); a value pins one rate so mixed-TR
        studies resample onto a single grid.
    fmri_meta : dict or None
        For ``fmri``: extra ``[fmri_meta]`` fields (e.g. ``tr``, ``device``,
        ``raw_space``, ``fmriprep``) merged over the auto-filled ``space`` /
        ``n_vertices``.  Ignored for non-fMRI devices.
    embedding : str or dict or None
        Open embedding override for ``embedding`` / ``description`` routes.  A
        string sets the primary embedding extractor's ``model_name`` (the inner
        extractor for the ``ToStatic`` video head); a dict is deep-merged over the
        default extractor block (so it can target nested keys / swap ``name``).
        Any ``name`` present must be a neuralset-registered extractor
        (:func:`defaults.validate_extractor_name`); field-level validation is left
        to neuralset.  ``None`` (default) keeps the route's default embedding.
    speech_encoding : {"stepwise_mapper", "trf"}
        For the continuous heard-audio head: the encoding engine.
        ``"stepwise_mapper"`` (the default, marginal per-lag) or the curated joint
        ``"trf"`` temporal response function (``method="trf"`` with
        device-aware ``tmin``/``tmax``).  Decoding always stays on the stepwise
        mapper (TRF is encoding-only).
    include_infra : bool
        Emit a default SLURM ``[infra]`` block (the "full" compute default).
    include_tiers : bool
        Emit ``[tier.light]`` (few participants, SLURM) and ``[tier.full]`` (all
        participants, SLURM) overlays so the generated TOML is immediately
        tier-runnable.  Both tiers run on SLURM and differ only in scope; pass
        ``--cluster local`` to override for a purely local run.
    """
    dev = _normalize_device(device)
    canon = _normalize_task(task)
    spec = _TASK_SPECS[canon]
    rt = classify._normalize_response_type(response_type)

    extractor_name = _DEVICE_EXTRACTOR[dev]
    if spec.family == classify._FAMILY_CATEGORICAL and rt == classify._RESPONSE_INDUCED:
        raise classify.RouteError(
            "Induced categorical tasks (oscillatory power, e.g. motor imagery / "
            "sleep staging) need a Hilbert/power [neuro] template that is not "
            "grounded yet. Author the validation TOML by hand; see "
            "skills/07_neuralyze.md."
        )

    # Three device classes with distinct front-ends: fMRI (surface projection,
    # HRF window), fNIRS (sensor-based but slow haemodynamic band + wide window),
    # and fast M/EEG/iEEG/EMG (band-pass epoch front-end).
    is_fmri = extractor_name == "FmriExtractor"
    is_fnirs = extractor_name == "FnirsExtractor"

    # Curated fMRI mesh: reject an unknown mesh name (the target mesh is a curated
    # choice, not a free-form value).  ``_MESH_N_VERTICES`` is the authoritative
    # set of fsaverage meshes the ``SurfaceProjector`` supports.
    if is_fmri and mesh is not None and mesh not in _MESH_N_VERTICES:
        raise classify.RouteError(
            f"Unknown fMRI mesh {mesh!r}. Curated options: {sorted(_MESH_N_VERTICES)}."
        )

    if window is not None:
        start, stop = window
    elif is_fmri:
        start, stop = _HEMO_WINDOW
    elif is_fnirs:
        start, stop = _FNIRS_WINDOW
    else:
        start, stop = _DEFAULT_WINDOW[canon]
    evt = event_type or _DEFAULT_EVENT_TYPE[canon]
    if event_type is None and task.lower().strip() == "text":
        evt = "Text"
    if spec.stimulus == "sentence" and evt not in classify._SENTENCE_EVENT_TYPES:
        raise classify.RouteError("Sentence embedding requires Text or Sentence events.")
    events_transforms: list[ConfigMapping] = []
    if spec.stimulus == "sentence":
        events_transforms.append({"name": "FilterReadingEvents"})
    if spec.stimulus == "sentence" and evt == "Text":
        # Exclude existing Sentence annotations so Text and Sentence stay
        # separate targets, even when both occur on the same timeline.
        events_transforms.extend(
            [
                {"name": "QueryEvents", "query": "type != 'Sentence'"},
                {
                    "name": "CreateColumn",
                    "column": "type",
                    "query_row": "type == 'Text'",
                    "query_value": "Sentence",
                    "on_column_exists": "ignore",
                },
            ]
        )
        evt = "Sentence"

    data_config: ConfigMapping = {
        "study_name": study_name,
        "description": description or _default_description(canon, device, evt),
        "event_type": evt,
        "start": float(start),
        "stop": float(stop),
    }
    if events_transforms:
        data_config["events_transforms"] = events_transforms

    # Neuro front-end (device-class dependent): hemodynamic HRF vs fast epoch.
    # The pre-onset slice of the resolved epoch window is the baseline-correction
    # window (fast + fNIRS only; the surface front-end ignores it).
    data_config["neuro"] = _neuro_frontend(
        extractor_name,
        canon,
        frequency=frequency,
        bandpass=bandpass,
        mesh=mesh,
        from_space=from_space,
        baseline=_pre_onset_baseline(start),
        fmri_frequency=fmri_frequency,
        projection=projection,
    )

    # Connectivity route: predict a subject-level target from vectorised
    # connectivity features off the [neuro] timeseries, so the epoch-locked
    # analysis head (extractor / model / scoring / decoding + extras) is skipped.
    if connectivity is not None:
        data_config["connectivity"] = dict(connectivity)
        if is_fmri:
            # An ROI front-end reduces the scan to parcels, so record the
            # parcellation as the space; only a surface front-end stamps a mesh.
            conn_fm = _fmri_meta_space(mesh, from_space, projection)
            if fmri_meta:
                conn_fm.update(fmri_meta)
            data_config["fmri_meta"] = conn_fm
        if include_tiers:
            data_config["tier"] = _default_tiers(
                light_n_subjects,
                light_query=light_query,
                light_description=light_description,
            )
            data_config["default_tier"] = _ROUTER_DEFAULT_TIER
        elif include_infra:
            data_config["infra"] = _default_slurm_infra()
        return data_config

    if split_column and n_splits is not None:
        msg = (
            f"n_splits={n_splits} is meaningless alongside split_column={split_column!r}"
        )
        raise ValueError(msg)
    preset: ConfigMapping = {"name": "PresetSplit", "split_column": split_column}
    if split_train_labels:
        preset["train_labels"] = list(split_train_labels)
    cv: ConfigMapping = (
        preset
        if split_column
        else {
            "name": "Cv",
            "n_splits": _DEFAULT_N_SPLITS if n_splits is None else int(n_splits),
            "shuffle": True,
        }
    )

    # Analysis head (family/stimulus dependent): extractor / model / scoring +
    # the [decoding] step.  Shared by fast and hemodynamic front-ends.
    if spec.family == classify._FAMILY_EMBEDDING and spec.stimulus in (
        "image",
        "sentence",
    ):
        data_config["extractor"] = {
            **(
                _preset("image_dinov2_large")
                if spec.stimulus == "image"
                else defaults.event("sentence")["extractor"]
            ),
            "aggregation": "trigger",
        }
        data_config["model"] = {
            "estimator": {"name": "RidgeCV", "y_scaler": "StandardScaler"}
        }
        data_config["cv"] = cv
        data_config["scoring"] = {"name": "corr", "metric_name": "Pearson r"}
        data_config["decoding"] = {"time_decimation": _DECODING_TIME_DECIMATION[canon]}
    elif spec.family == classify._FAMILY_EMBEDDING and spec.stimulus == "video":
        # Native HuggingFace video-model embedding of the watched clip, snapped to
        # the clip onset via ``ToStatic`` so the (time-resolved) clip embedding
        # becomes one static target per epoch -- the image-decode shape for video
        # stimuli (``HuggingFaceImage`` was the removed frame-by-frame path).
        #
        # Chunk long movies into ~2 s clips first (matches neuro_benchmarks): a
        # study that presents a handful of multi-minute movies (e.g.
        # Shirazi2024HbnVideo, 170-303 s each) would otherwise yield only ~4 events
        # per subject -- far too few to decode.  ``tiling="max"`` tiles each movie
        # into back-to-back ``max_duration`` clips and drops a trailing sub-
        # ``min_duration`` remainder.  For studies already presenting short clips
        # (e.g. Liu2024Eeg2video, 2 s) this is a near no-op.
        # ChunkEvents clip durations are device-aware: a hemodynamic device
        # (fMRI/fNIRS) needs long clips (60/30 s) for the slow BOLD/haemodynamic
        # response, while a fast device keeps the 2/1 s default (see _DEVICE_CHUNK).
        data_config["events_transforms"] = _resolve_chunk(
            extractor_name,
            [
                {
                    "name": "ChunkEvents",
                    "event_type_to_chunk": "Video",
                    "max_duration": _VIDEO_CHUNK_MAX_S,
                    "min_duration": _VIDEO_CHUNK_MIN_S,
                    "tiling": "max",
                }
            ],
        )
        data_config["extractor"] = {
            "name": "ToStatic",
            "extractor": {
                "name": "HuggingFaceVideo",
                "model_name": "MCG-NJU/videomae-base",
                "num_frames": 16,
                "frequency": 2.0,
                # one window of 16 frames per output sample
                "context": {"duration": 0.5, "overlap": 0.0},
                "aggregation": "single",  # ToStatic requires single-aggregation
            },
        }
        data_config["model"] = {
            "estimator": {"name": "RidgeCV", "y_scaler": "StandardScaler"}
        }
        data_config["cv"] = cv
        data_config["scoring"] = {"name": "corr", "metric_name": "Pearson r"}
        data_config["decoding"] = {"time_decimation": _DECODING_TIME_DECIMATION[canon]}
    elif (
        spec.family == classify._FAMILY_EMBEDDING
        and spec.timing == classify._TIMING_CONTINUOUS
    ):
        # Continuous speech: the log-Mel spectrum of the heard audio mapped to the
        # ongoing signal via a lag-scanning StepwiseMapper (the marginal counterpart
        # of a TRF), matching the neuro_benchmarks audio families.  Both decoding and
        # encoding run on the same continuous setup with ``method="stepwise_mapper"``;
        # ``time_decimation`` is epoch-only, so it is omitted here.
        #
        data_config["extractor"] = {
            "name": "MelSpectrum",
            "n_mels": _N_MELS,
            "aggregation": "mean",
        }
        data_config["model"] = {
            "estimator": {"name": "RidgeCV", "y_scaler": "StandardScaler"}
        }
        data_config["cv"] = cv
        data_config["scoring"] = {"name": "corr", "metric_name": "Pearson r"}
        data_config["decoding"] = {"method": "stepwise_mapper"}
    elif spec.family == classify._FAMILY_EMBEDDING:  # discrete word
        # Word uses two different feature sets for the two directions (the
        # encoding step overrides the extractor below):
        #   * decoding (neuro -> WordFrequency scalar): a lag/alignment sanity
        #     check.  Word frequencies are autocorrelated across neighbouring
        #     words, so if events are correctly aligned the decoding curve rises
        #     around (and even slightly before) the trigger; a flat/mis-timed
        #     curve flags an alignment problem.
        #   * encoding (SpacyEmbedding ~300-d -> neuro): a spatial check -- does
        #     the lexical/semantic content drive the expected sensor topography?
        #     A scalar frequency regressor cannot, so encoding uses the richer
        #     embedding.
        # WordFrequency reads its language per-event (event.language); no
        # language/model key is emitted here on purpose.
        data_config["extractor"] = {"name": "WordFrequency", "aggregation": "trigger"}
        data_config["model"] = {"estimator": {"name": "RidgeCV"}}
        data_config["cv"] = cv
        data_config["scoring"] = {"name": "corr", "metric_name": "Pearson r"}
        data_config["decoding"] = {"time_decimation": _DECODING_TIME_DECIMATION[canon]}
    elif spec.family == classify._FAMILY_DESCRIPTION:
        # Free-text-description analysis: a DescriptionToWord events-transform
        # copies each categorical trigger event's label onto a synthetic Word, so
        # the unchanged SpacyEmbedding (~300-d GloVe, locked to Word.text) can embed
        # it. The neural epoch then relates to that semantic embedding -- the
        # word-decode shape, but for BCI/motor-imagery/ERP labels.
        data_config["events_transforms"] = [
            {
                "name": "DescriptionToWord",
                "trigger_event": trigger_event,
                "description_field": description_field,
            }
        ]
        data_config["extractor"] = {"name": "SpacyEmbedding", "aggregation": "trigger"}
        data_config["cv"] = cv
        data_config["scoring"] = {"name": "corr", "metric_name": "Pearson r"}
        if is_fmri:
            # fMRI: *encode* the BOLD from the label's spaCy embedding, event-related
            # (epoch-locked over the HRF window). Encode-only, mirroring the scratch
            # fmri_desc family; the standardised neuro target matches the image /
            # word fMRI encoding heads.
            data_config["model"] = {
                "estimator": {"name": "RidgeCV", "y_scaler": "StandardScaler"}
            }
            data_config["encoding"] = {}
        else:
            # fast M/EEG/iEEG or (sensor-based haemodynamic) fNIRS: *decode* the
            # label's embedding from the epoch. y_scaler defaults to None -- the
            # ~300-d target is decoded whole (mirrors the scratch electrophy_desc).
            data_config["model"] = {"estimator": {"name": "RidgeCV"}}
            data_config["decoding"] = {
                "time_decimation": _DECODING_TIME_DECIMATION[canon]
            }
    else:  # categorical / transient
        data_config["extractor"] = {
            "name": "LabelEncoder",
            "event_types": evt,
            "event_field": field,
            "aggregation": "trigger",
        }
        data_config["model"] = {
            "estimator": {"name": "RidgeClassifierCV", "class_weight": "balanced"}
        }
        data_config["cv"] = cv
        data_config["scoring"] = {
            "name": "BalancedAccuracy",
            "metric_name": "Balanced accuracy",
        }
        data_config["decoding"] = {
            "show_peak_table": True,
            "time_decimation": _DECODING_TIME_DECIMATION[canon],
        }
        if chance_level is not None:
            data_config["decoding"]["chance_level"] = float(chance_level)
        elif n_classes is not None and n_classes >= 2:
            data_config["decoding"]["chance_level"] = 1.0 / n_classes

    # Open embedding override: swap the model / size (or the whole extractor) on
    # the primary embedding extractor to any neuralset-registered extractor.
    if embedding is not None and spec.family in (
        classify._FAMILY_EMBEDDING,
        classify._FAMILY_DESCRIPTION,
    ):
        _apply_embedding_override(data_config["extractor"], embedding)

    # Extra step blocks: encoding for discrete embedding (image + word); evoked
    # only for fast devices (hemodynamic has no phase-locked ERP/ERF); fmri_meta
    # for the hemodynamic surface front-end.
    if spec.family == classify._FAMILY_EMBEDDING:
        # Continuous embedding encodes with the same lag-scanning mapper as its
        # decoding; discrete embedding uses the default epoch-locked engine.
        if spec.timing == classify._TIMING_CONTINUOUS:
            if speech_encoding == "trf":
                # Curated joint TRF: a device-aware lag window (hemodynamic devices
                # scan their own analysis window -- fMRI [0.0, 12.0] / fNIRS
                # [-2.0, 15.0]; fast devices keep audio.toml's [-0.2, 0.5]).
                data_config["encoding"] = _resolve_trf(
                    extractor_name,
                    defaults.event("audio")["encoding_options"]["trf"],
                )
            else:
                data_config["encoding"] = {"method": "stepwise_mapper"}
        elif spec.stimulus == "word":
            # Decoding stays on WordFrequency (alignment check); encoding swaps to
            # the ~300-d SpacyEmbedding so the features->neuro map is well-posed.
            # The embedding reads event.language, so the spaCy model matches the
            # stimulus language automatically.  y_scaler standardises the neuro
            # target (306 channels) as in the image encoding head.
            data_config["encoding"] = {
                "extractor": {"name": "SpacyEmbedding", "aggregation": "trigger"},
                "model": {"estimator": {"name": "RidgeCV", "y_scaler": "StandardScaler"}},
            }
        else:
            data_config["encoding"] = {}
    if extractor_name in _FAST_EXTRACTORS:
        data_config["evoked"] = {}
        # Descriptive interactive 3D scatter of the sensor / electrode
        # locations.  Reads positions straight from the prepared mne.Info, so no
        # extra config is needed (a channel set without positions renders an
        # empty section and is skipped gracefully).
        data_config["sensor_3d"] = {}
    elif is_fnirs:
        # fNIRS optodes carry positions, so the descriptive 3D sensor plot
        # applies; the evoked (phase-locked ERP/ERF) section does not -- the
        # haemodynamic response is not a fast evoked potential.
        data_config["sensor_3d"] = {}
    if is_fmri:
        fm = _fmri_meta_space(mesh, from_space, projection)
        # Schaefer parcels have no per-vertex surface, so the encoding section's
        # map is the functional-network breakdown; default it on (the
        # ``--network-atlas`` flag, applied later, still overrides).
        if (
            isinstance(projection, dict)
            and projection.get("name") == "AtlasProjector"
            and "schaefer" in str(projection.get("atlas") or "").lower()
        ):
            fm.setdefault("network_atlas", _FMRI_DEFAULT_PARCEL_NETWORK_ATLAS)
        if fmri_meta:
            fm.update(fmri_meta)
        data_config["fmri_meta"] = fm
    decoding = data_config.get("decoding") or {}
    if extractor_name in _DEVICE_PRESET and "time_decimation" in decoding:
        # train on as many time points as at the device rate
        ratio = data_config["neuro"]["frequency"] / _DEVICE_FREQUENCY[extractor_name]
        # at least 1: an explicit rate below the analysis rate keeps every sample
        decoding["time_decimation"] = max(1, round(decoding["time_decimation"] * ratio))

    # Narrow the trigger mask to one event per (type, timeline, start): the
    # Segmenter rejects duplicate-onset triggers of the same type (ambiguous
    # segments), and several studies collide on their trigger -- WhisperX snapping
    # neighbouring words to one onset (Accou2024Sparrkulee), DescriptionToWord
    # co-locating synthetic words on >1 trigger per onset (Hinss2023Open), or
    # competing-talker Audio streams sharing an onset (Fuglsang2017Noise).  Append
    # it after DescriptionToWord / ChunkEvents on ``evt`` (which
    # is exactly the route's Segmenter trigger type). A reading route then
    # checks subject eligibility on those final triggers. A route with no collisions
    # (the common case) leaves the events untouched.
    data_config.setdefault("events_transforms", [])
    if spec.family == classify._FAMILY_CATEGORICAL and field == "code":
        # An ignored marker must not displace a labelled trigger at the same onset.
        data_config["events_transforms"].append(
            {"name": "FilterCategoricalEvents", "event_type": evt}
        )
    data_config["events_transforms"].append(
        {"name": "DropDuplicateOnsets", "event_type": evt}
    )
    if spec.stimulus == "sentence":
        data_config["events_transforms"].append(
            {
                "name": "KeepUsableReadingSubjects",
                "device": dev,
                "event_type": evt,
                "min_targets": max(2, int(cv.get("n_splits", 2))),
            }
        )

    # Compute defaults (see _default_slurm_infra / _default_tiers): both tiers
    # run on SLURM and differ only in scope, so the routed config is immediately
    # tier-runnable.  CLI flags (e.g. ``--cluster local``) still win.  A route
    # whose extractor runs a torch model (HuggingFace image/video/speech) also
    # requests a GPU so ``--tier light`` "just works" on a GPU node; CPU-only
    # routes leave ``gpus_per_node`` unset.
    gpus = 1 if _config_needs_gpu(data_config) else None
    if gpus:
        _release_gpu_on_cpu_extractors(data_config)
    if include_tiers:
        data_config["tier"] = _default_tiers(
            light_n_subjects,
            gpus_per_node=gpus,
            light_query=light_query,
            light_description=light_description,
        )
        data_config["default_tier"] = _ROUTER_DEFAULT_TIER
    elif include_infra:
        data_config["infra"] = _default_slurm_infra(gpus)
    return data_config


def _pre_onset_baseline(start: float) -> tuple[float, float] | None:
    """Pre-onset baseline window for an epoch whose window begins at ``start``.

    ``MneRaw`` baseline is ``(start, end)`` relative to the analysis-window start,
    so the pre-stimulus slice of a window opening at ``start`` (s, negative) is
    ``(0.0, -start)``.  Returns ``None`` when the window has no pre-onset segment
    (``start >= 0``), so there is nothing to baseline-correct against.
    """
    return (0.0, float(-start)) if start < 0 else None


def _add_clamp_baseline(
    neuro: ConfigMapping,
    baseline: tuple[float, float] | None,
    *,
    clamp: float,
) -> None:
    """Add the per-device ``clamp`` (+ optional ``baseline``) to a fast / fNIRS
    ``[neuro]`` block in place."""
    neuro["clamp"] = float(clamp)
    if baseline is not None:
        neuro["baseline"] = [float(baseline[0]), float(baseline[1])]


def _resolve_baseline(
    extractor_name: str, fallback: tuple[float, float] | None
) -> tuple[float, float] | None:
    """Baseline window for a device's epoch front-end.

    A device whose TOML declares a fixed ``baseline`` (e.g. iEEG's ``[0.0, 0.2]``)
    uses it verbatim; otherwise the caller's *fallback* (the epoch's pre-onset
    slice, see :func:`_pre_onset_baseline`) applies.
    """
    return _DEVICE_BASELINE.get(extractor_name, fallback)


def _resolve_chunk(
    extractor_name: str, events_transforms: tp.Sequence[tp.Any]
) -> list[tp.Any]:
    """Device-aware copy of the video ``events_transforms`` (ChunkEvents sizing).

    Deep-copies the ``events_transforms`` so the literal defaults are never
    mutated, then -- for a device that declares a ``_DEVICE_CHUNK`` entry
    (hemodynamic fMRI/fNIRS, 60/30 s) -- overrides each ``ChunkEvents`` block's
    ``max_duration`` / ``min_duration`` while keeping ``tiling="max"``.  A fast
    device has no entry, so the ``video.toml`` default (2/1 s) is kept verbatim.
    """
    resolved = copy.deepcopy(list(events_transforms))
    chunk = _DEVICE_CHUNK.get(extractor_name)
    if chunk is not None:
        max_duration, min_duration = chunk
        for transform in resolved:
            if isinstance(transform, dict) and transform.get("name") == "ChunkEvents":
                transform["max_duration"] = max_duration
                transform["min_duration"] = min_duration
    return resolved


def _resolve_trf(extractor_name: str, trf: ConfigMapping) -> ConfigMapping:
    """Device-aware copy of the continuous-audio TRF encoding spec.

    Deep-copies ``audio.toml``'s ``[encoding_options.trf]`` so the cached defaults
    are never mutated, then -- for a hemodynamic device (``_DEVICE_TRF_WINDOW``
    entry) -- patches ``tmin`` / ``tmax`` to the device's analysis window (fMRI
    ``[0.0, 12.0]`` / fNIRS ``[-2.0, 15.0]``) so the lag scan matches the device
    response timescale.  A fast device has no entry, so the audio.toml fallback
    (``[-0.2, 0.5]``) is kept verbatim.
    """
    resolved = copy.deepcopy(dict(trf))
    window = _DEVICE_TRF_WINDOW.get(extractor_name)
    if window is not None:
        resolved["tmin"], resolved["tmax"] = window
    return resolved


def _apply_fmri_space(neuro: ConfigMapping, from_space: str | None) -> None:
    """Select the fMRI source space on a ``[neuro]`` block.

    A concrete template name emits the modern, non-deprecated selector
    ``query = "space == '<name>'"`` (which the ``SurfaceProjector`` then projects
    onto its mesh).  ``"auto"`` / ``None`` fall back to neuralset's *deprecated*
    projection-aware auto-selection -- kept only so a direct
    ``build_validation(..., from_space="auto")`` call still round-trips; the
    events-based router always resolves a concrete space (see
    :func:`select_data_config`), so production configs never take that path.
    """
    if from_space and from_space != "auto":
        neuro["query"] = f"space == {from_space!r}"
    else:
        neuro["from_space"] = "auto"


def _neuro_frontend(
    extractor_name: str,
    canon: str,
    *,
    frequency: float | None = None,
    bandpass: tuple[float, float] | None | tp.Literal["default"],
    mesh: str | None,
    from_space: str,
    baseline: tuple[float, float] | None = None,
    fmri_frequency: float | None = None,
    projection: ConfigMapping | None = None,
) -> ConfigMapping:
    """Build the device-class ``[neuro]`` block.

    Hemodynamic ``FmriExtractor`` emits an HRF surface front-end (``offset`` /
    ``frequency`` / ``from_space`` + a ``SurfaceProjector``); fast-neural
    (M/EEG/iEEG/EMG) and sensor-based haemodynamic ``FnirsExtractor`` emit the
    epoch front-end (``filter``/``scaler`` + an outlier ``clamp`` and a
    ``baseline``).

    A fast device starts from its shared preset (band, rate, scaler), then takes
    the device TOML's ``clamp`` and ``baseline`` policy (``_DEVICE_CLAMP`` /
    ``_DEVICE_BASELINE``): a device TOML that declares a fixed ``baseline``
    (iEEG) uses it, otherwise the *baseline* kwarg (the epoch's pre-onset slice)
    applies. An explicit *frequency* or *bandpass* overrides the preset's.
    ``baseline`` is ``(start, end)`` relative to the *analysis-window* start (see
    ``MneRaw``).  ``bandpass``/``baseline`` are ignored for the surface (fMRI)
    front-end.  The fMRI rate is ``"native"`` (1/TR) unless *fmri_frequency* pins
    an explicit Hz (mixed-TR studies).

    ``projection`` overrides the default ``SurfaceProjector`` for the
    hemodynamic front-end (e.g. an ``AtlasProjector`` reducing the scan to ROIs
    for a connectivity route).
    """
    if extractor_name == "FmriExtractor":
        fmri_neuro: ConfigMapping = {
            "name": extractor_name,
            "offset": _HEMO_OFFSET,
            "frequency": "native" if fmri_frequency is None else float(fmri_frequency),
        }
        if projection is not None:
            fmri_neuro["projection"] = dict(projection)
        elif mesh is not None:
            fmri_neuro["projection"] = {"name": "SurfaceProjector", "mesh": mesh}
        else:
            # Subject-native voxel vectors differ in length across subjects;
            # per-subject scores must share one ``dim`` size to be gathered.
            fmri_neuro["padding"] = "auto"
        # shared presets (shared cache), unless the deprecated ``from_space="auto"``
        # (unlike ``query``) changes the cache uid
        if fmri_frequency is None and from_space not in (None, "auto"):
            if projection is None and mesh == _FMRI_DEFAULT_MESH:
                fmri_neuro = _preset("fmri_fs5")
            elif projection == _connectivity_roi_projection():
                fmri_neuro = _preset(f"fmri_schaefer{_CONNECTIVITY_N_ROIS}")
        _apply_fmri_space(fmri_neuro, from_space)
        return fmri_neuro
    clamp = _DEVICE_CLAMP.get(extractor_name, _CLAMP)
    effective_baseline = _resolve_baseline(extractor_name, baseline)
    if extractor_name == "FnirsExtractor":
        # Sensor-based haemodynamic front-end (an MneRaw subclass): keep the native
        # ~5 Hz rate and band-pass to the slow haemodynamic band -- the fast M/EEG
        # 0.1-20 Hz @ 20 Hz would upsample 4x and lowpass above Nyquist. Same
        # RobustScaler + clamp + pre-onset baseline as the fast epoch front-end.
        band = _FNIRS_BAND if bandpass == "default" else bandpass
        neuro: ConfigMapping = {"name": extractor_name, "frequency": "native"}
        if band is not None:
            neuro["filter"] = [float(band[0]), float(band[1])]
            neuro["scaler"] = "RobustScaler"
        _add_clamp_baseline(neuro, effective_baseline, clamp=clamp)
        return neuro
    # Fast electrophysiology: the device's shared preset, explicit rate/band on top
    neuro = _device_preset(extractor_name, frequency=frequency, bandpass=bandpass)
    _add_clamp_baseline(neuro, effective_baseline, clamp=clamp)
    if canon == "image":
        neuro["aggregation"] = "first"
    if extractor_name == "MegExtractor":
        # MEGIN/Elekta recordings with Internal Active Shielding (MaxShield)
        # otherwise hard-fail the extractor.  Allow them through: the flag is a
        # no-op for already-MaxFiltered data (the extractor only checks it when
        # ``raw.info["maxshield"]`` is set) and is uid-excluded, so it does not
        # affect cache identity.
        neuro["allow_maxshield"] = True
    return neuro


def _default_description(canon: str, device: str, event_type: str) -> str:
    dev = device.upper()
    if canon == "image":
        return f"Encode/decode DINOv2 image embeddings from {dev} ({event_type} events)"
    if canon == "word":
        return (
            f"Decode word frequency / encode spaCy embeddings from {dev} "
            f"({event_type} events)"
        )
    if canon == "video":
        return f"Encode/decode VideoMAE clip embeddings from {dev} ({event_type} events)"
    if canon == "sentence":
        return (
            f"Encode/decode multilingual BERT sentence embeddings from {dev} "
            f"({event_type} events)"
        )
    if canon == "audio":
        return (
            f"Encode/decode the log-Mel spectrum of heard audio from {dev} "
            f"({event_type}) via a lag-scanning stepwise mapper"
        )
    if canon == "description":
        verb = "Encode" if device.lower() in ("fmri", "bold") else "Decode"
        return (
            f"{verb} spaCy embeddings of each trial's free-text description "
            f"from {dev} (DescriptionToWord -> SpacyEmbedding)"
        )
    return f"Classification of {event_type} ({device} categorical)"


def build_validation(
    study_name: str, device: str, task: str, **kwargs: tp.Any
) -> StudyValidation:
    """Route ``(device, task)`` to a validated :class:`StudyValidation`.

    Convenience wrapper over :func:`build_validation_data_config` that drops
    ``study_name`` and validates the remainder, so callers get a typed config
    (and any schema error surfaces immediately).
    """
    data_config = build_validation_data_config(study_name, device, task, **kwargs)
    data_config = dict(data_config)
    data_config.pop("study_name")
    return StudyValidation.model_validate(data_config)


def _metadata_only_body(
    device: str,
    *,
    frequency: float | None = None,
    bandpass: tuple[float, float] | None | tp.Literal["default"],
    from_space: str = "auto",
    fmri_frequency: float | None = None,
    mesh: str | None = None,
    projection: ConfigMapping | None = None,
) -> ConfigMapping:
    """Build the metadata-only config body (``[neuro]`` + ``data_quality``).

    Renders a data-quality report from the ``[neuro]`` signal alone, matching
    the hand-written metadata-only corpus -- fast devices mirror
    ``schalk2004bci2000.toml`` (filter + scaler) and fMRI mirrors
    ``allen2022massive.toml`` (``FmriExtractor``, no surface projection).  The
    returned dict has no ``study_name`` key (callers add it when serialising).
    *fmri_frequency* pins an explicit fMRI rate (Hz) for mixed-TR studies; fMRI
    keeps ``"native"`` when it is ``None``.
    """
    dev = _normalize_device(device)
    extractor_name = _DEVICE_EXTRACTOR[dev]
    if extractor_name == "FmriExtractor":
        neuro: ConfigMapping = {
            "name": extractor_name,
            "offset": 0,
            "frequency": "native" if fmri_frequency is None else float(fmri_frequency),
        }
        if projection is not None:
            neuro["projection"] = copy.deepcopy(projection)
        elif mesh is not None:
            neuro["projection"] = {"name": "SurfaceProjector", "mesh": mesh}
        _apply_fmri_space(neuro, from_space)
    elif extractor_name == "FnirsExtractor":
        band = _FNIRS_BAND if bandpass == "default" else bandpass
        neuro = {"name": extractor_name, "frequency": "native"}
        if band is not None:
            neuro["filter"] = [float(band[0]), float(band[1])]
            neuro["scaler"] = "RobustScaler"
        # Per-device outlier clamp; no baseline (metadata-only has no epoch window
        # to baseline-correct against).
        neuro["clamp"] = _DEVICE_CLAMP.get(extractor_name, _CLAMP)
    else:
        neuro = _device_preset(extractor_name, frequency=frequency, bandpass=bandpass)
        # Per-device outlier clamp; no baseline (no epoch window).
        neuro["clamp"] = _DEVICE_CLAMP.get(extractor_name, _CLAMP)
    body: ConfigMapping = {
        "description": (
            f"{dev.upper()} data-quality overview (no actionable stimulus events)"
        ),
        "neuro": neuro,
        "data_quality": True,
    }
    if extractor_name == "FmriExtractor" and (projection is not None or mesh is not None):
        body["fmri_meta"] = _fmri_meta_space(mesh, from_space, projection)
    # Fast-neural + fNIRS metadata-only reports benefit from the descriptive 3D
    # sensor-location plot (surface fMRI has no discrete sensors).
    if extractor_name in _FAST_EXTRACTORS or extractor_name == "FnirsExtractor":
        body["sensor_3d"] = {}
    return body


#: Column holding a dataset's own ``train``/``test`` designation.  Studies use
#: ``split``; the BIDS file-level ``split-`` entity is read as ``file_split``,
#: so the two never collide.
_SPLIT_COLUMN: str = "split"

#: Labels of :data:`_SPLIT_COLUMN` a validation run trains on.
_TRAIN_LABELS: tuple[str, ...] = ("train", "val")


def _scoreable_events(events: pd.DataFrame, recording_type: str | None) -> pd.DataFrame:
    """Drop rows on timelines that carry no *recording_type* recording.

    A trigger becomes a segment only if the loader finds the response alongside
    it, and it drops the rest, so a study whose held-out side ships no recording
    at all -- Gifford2025AlgonautsBold withholds the fMRI for its competition
    season -- would otherwise look like a usable split and then collapse to
    ``train`` before ``PresetSplit`` ever sees it.  Both the split decision and
    the fold cap read the result, so they agree on how much data is scoreable.

    Coverage is per timeline rather than per row, because a continuous recording
    spans many segments: one session-long EEG row still covers every trigger in
    its timeline.  That is coarser than ``Segmenter``, which also wants the
    recording's ``[start, start + duration)`` to overlap each segment, so a
    timeline whose recording covers only part of its triggers still slips
    through.  A frame with no recording rows is no evidence either way and is
    returned untouched.
    """
    cols = getattr(events, "columns", ())
    if not recording_type or "type" not in cols or "timeline" not in cols:
        return events
    covered = events.loc[events["type"] == recording_type, "timeline"].unique()
    if not len(covered):
        return events
    return events[events["timeline"].isin(covered)]


def _dataset_split_column(
    events: pd.DataFrame, trigger_type: str | None = None
) -> str | None:
    """Return :data:`_SPLIT_COLUMN` when *events* carry a usable split.

    A study that ships a designated split should be evaluated on it rather than
    on shuffled k-fold: shuffled folds scatter temporally adjacent (and, for
    repeated stimuli, *identical*) trials across train and test, which inflates
    scores into the verdict's ``leakage_suspect`` band.

    Only a column carrying ``test`` and a training label qualifies, because
    ``PresetSplit`` raises otherwise -- studies labelling their held-out data
    ``hold-out`` / ``eval``, or marking everything ``train``, keep k-fold.
    ``val`` counts as a training label (see :func:`_split_train_labels`), so a
    subject whose only sessions are ``val`` and ``test`` still qualifies.

    The check matches where the split is actually consumed.  ``PresetSplit``
    sees ``dset.triggers`` -- one row per segment, all of *trigger_type* -- so
    only those rows are inspected; a label carried on the recording rows but
    missing from the triggers would otherwise pass here and raise there.  And
    it is per subject, because ``get_subject_score`` scatters the dataset by
    subject and builds the split on that slice alone: a study assigning whole
    participants to train or test, or leaving one participant's triggers
    unlabelled, must keep k-fold rather than raise on that subject.  Subjects
    absent from the routing slice cannot be checked, so a split that is ragged
    beyond it still reaches ``PresetSplit``.

    *events* is expected to be pre-filtered by :func:`_scoreable_events`, so
    triggers the loader will drop for want of a recording are already gone.
    """
    cols = getattr(events, "columns", ())
    if _SPLIT_COLUMN not in cols:
        return None

    def has_both(labels: pd.Series) -> bool:
        present = set(labels.dropna().astype(str))
        return "test" in present and not present.isdisjoint(_TRAIN_LABELS)

    def complete(rows: pd.DataFrame) -> bool:
        if rows.empty:
            return False
        if "subject" in rows.columns:
            # Group over every routed row, not just the labelled ones, so a
            # subject carrying no label at all counts as incomplete.
            return bool(rows.groupby("subject")[_SPLIT_COLUMN].agg(has_both).all())
        return has_both(rows[_SPLIT_COLUMN])

    if trigger_type and "type" in cols:
        rows = events[events["type"] == trigger_type]
    else:
        rows = events
    if not complete(rows):
        return None
    return _SPLIT_COLUMN


def _split_train_labels(
    events: pd.DataFrame, trigger_type: str | None = None
) -> tuple[str, ...] | None:
    """Return :data:`_TRAIN_LABELS` when the routed triggers carry ``val``.

    A validation run fits one estimator per fold and tunes nothing on a
    validation set, so ``val`` rows are held-out data it would otherwise leave
    unused.  Training on them keeps the dataset's ``test`` side as the scored
    side and scores subjects whose release ships only ``val`` and ``test`` --
    Mantegna2026Libribrain100's broad cohort, whose ``train`` sessions are
    embargoed.  ``None`` keeps ``PresetSplit``'s default, so a study without a
    ``val`` label emits the same config as before.
    """
    if _SPLIT_COLUMN not in getattr(events, "columns", ()):
        return None
    rows = events
    if trigger_type and "type" in events.columns:
        rows = events[events["type"] == trigger_type]
    if "val" not in set(rows[_SPLIT_COLUMN].dropna().astype(str)):
        return None
    return _TRAIN_LABELS


def _max_cv_splits(
    events: pd.DataFrame, trigger_type: str | None, n_splits: int, *, floor: int = 2
) -> int:
    """Cap ``n_splits`` to the per-subject trigger-segment count.

    Count trigger rows within each subject and cap by the smallest count, so
    discovering a wider cohort cannot inflate any subject's fold budget. The
    existing ``floor`` is retained for routes that expand trigger events during
    preprocessing. Leave the requested value unchanged when no triggers exist.
    """
    if not trigger_type or "type" not in getattr(events, "columns", ()):
        return int(n_splits)
    triggers = events.loc[events["type"] == trigger_type]
    n_segments = (
        int(triggers.groupby("subject").size().min())
        if "subject" in triggers and not triggers.empty
        else len(triggers)
    )
    if n_segments <= 0:
        return int(n_splits)
    return max(int(floor), min(int(n_splits), n_segments))


def _metadata_only_validation(
    device: str,
    *,
    frequency: float | None = None,
    bandpass: tuple[float, float] | None | tp.Literal["default"],
    from_space: str = "auto",
) -> StudyValidation:
    """Validated metadata-only config for the no-event passthrough."""
    return StudyValidation.model_validate(
        _metadata_only_body(
            device, frequency=frequency, bandpass=bandpass, from_space=from_space
        )
    )


def _available_fmri_spaces(events: pd.DataFrame) -> list[str]:
    """Distinct non-empty ``space`` values across the study's ``Fmri`` events.

    ``Fmri`` events carry a ``space`` field (the fmriprep output template), which
    surfaces as a ``space`` column on the built events, so the router can read the
    available source templates without coupling to any study class.  Returns
    ``[]`` when the (single-subject) classification slice carries no usable
    spaces (no ``space`` column, or no ``Fmri`` rows).
    """
    cols = getattr(events, "columns", ())
    if "type" not in cols or "space" not in cols:
        return []
    fmri = events[events["type"] == "Fmri"]
    if fmri.empty:
        return []
    return [
        s for s in fmri["space"].dropna().unique().tolist() if isinstance(s, str) and s
    ]


def _choose_fmri_space(available: tp.Sequence[str]) -> str:
    """Pick a projectable fMRI source template from *available*.

    Preference: the canonical volumetric templates in
    :data:`_FMRI_SPACE_PREFERENCE`, then any other ``MNI*`` template, then an
    fsaverage surface, then the subject-native ``T1w``, then whatever remains;
    :data:`_FMRI_DEFAULT_SPACE` when nothing is available.  Shared templates win
    because ``SurfaceProjector`` only lines up across subjects for them.
    This corrects neuralset's deprecated auto-picker, which refused volumetric
    sources for an fsaverage-mesh ``SurfaceProjector``.
    """
    avail = list(available)
    for pref in _FMRI_SPACE_PREFERENCE:
        if pref in avail:
            return pref
    mni = sorted(s for s in avail if s.lower().startswith("mni"))
    if mni:
        return mni[0]
    surf = sorted(s for s in avail if _FMRI_MESH_ALIASES.get(s, s) in _MESH_N_VERTICES)
    if surf:
        return surf[0]
    if "T1w" in avail:
        return "T1w"
    return avail[0] if avail else _FMRI_DEFAULT_SPACE


def _choose_fmri_mesh(source_space: str, study_name: str) -> str:
    """Pick the fMRI ``SurfaceProjector`` target mesh.

    A per-study :data:`_FMRI_MESH` override wins.  Otherwise, when the resolved
    *source_space* is itself an fsaverage surface template (fmriprep already
    sampled the data onto a mesh), en/decoding runs on that same mesh at its
    native resolution rather than being down-projected; volumetric sources
    (MNI / T1w / custom volume) fall back to :data:`_FMRI_DEFAULT_MESH`.
    """
    key = study_name.lower()
    if key in _FMRI_MESH:
        return _FMRI_MESH[key]
    mesh = _FMRI_MESH_ALIASES.get(source_space, source_space)
    return mesh if mesh in _MESH_N_VERTICES else _FMRI_DEFAULT_MESH


def _cap_surface_mesh(mesh: str) -> str:
    """Cap a surface *mesh* at ``fsaverage5`` so a native fs6/fs7 study stays light.

    A surface-native study runs en/decoding on its own mesh, but ``fsaverage6``
    (81,924 verts) / ``fsaverage7`` (327,684) would make the default pass the
    *heaviest* run of all -- the opposite of a quick first pass.  Capping at
    ``fsaverage5`` (the lightest shared surface preset) bounds that cost; meshes
    at or below ``fsaverage5`` are left untouched.
    """
    cap = _FMRI_DEFAULT_MESH  # fsaverage5
    if _MESH_N_VERTICES.get(mesh, 0) > _MESH_N_VERTICES[cap]:
        return cap
    return mesh


def _resolve_fmri_projection(
    selector: str | None,
    *,
    source_space: str,
    study_name: str,
    unprojected: bool,
    explicit_mesh: str | None,
) -> tuple[str | None, ConfigMapping | None]:
    """Resolve the fMRI ``(mesh, projection)`` for a ``--projection`` *selector*.

    Returns a ``(mesh, projection)`` pair to feed the builder: a surface mesh
    with no explicit projection (a ``SurfaceProjector``), or a ``None`` mesh with
    an ``AtlasProjector`` dict (Schaefer parcels).  Already-reduced studies
    (:data:`_FMRI_UNPROJECTED`) get ``(None, None)`` (scored unprojected), and an
    explicit ``--mesh`` wins as a surface override.

    The default (``selector is None``) keeps the quick first pass cheap: a
    volumetric (MNI) source projects to the lighter shared ``schaefer1000`` atlas,
    while a surface-native source stays on its own mesh capped at ``fsaverage5``
    (:func:`_cap_surface_mesh`).  ``"fs5"`` forces the ``fsaverage5`` surface
    everywhere (the richer pass); ``"schaefer1000"`` forces the atlas and raises
    for a surface-only source, which has no volume to parcellate. Volumetric
    sources must explicitly identify an MNI template; native or unspecified
    custom spaces require a hand-authored, scientifically validated config.
    """
    if selector is not None and selector not in _FMRI_PROJECTIONS:
        raise classify.RouteError(
            f"Unknown fMRI projection {selector!r}. Options: {sorted(_FMRI_PROJECTIONS)}."
        )
    if unprojected:
        if selector is not None or explicit_mesh is not None:
            raise classify.RouteError(
                f"{study_name} already has reduced fMRI features; "
                "cannot reconstruct a volume or surface with --projection or --mesh."
            )
        return None, None
    source_mesh = _FMRI_MESH_ALIASES.get(source_space, source_space)
    is_surface = source_mesh in _MESH_N_VERTICES
    if not is_surface and not source_space.lower().startswith("mni"):
        raise classify.RouteError(
            f"{study_name}: standard fMRI projections require an MNI-registered "
            f"volume, not source space {source_space!r}. Resampling does not "
            "register anatomy. Select a known MNI source or use --config with "
            "a scientifically validated projection for custom data."
        )
    if explicit_mesh is not None:
        defaults.resolve_mesh(explicit_mesh)
        if selector is not None:
            selected_mesh = "fsaverage5" if selector == "fs5" else selector
            if selected_mesh != explicit_mesh:
                raise classify.RouteError(
                    "Conflicting --projection and --mesh selections."
                )
        if is_surface and _MESH_N_VERTICES[explicit_mesh] > _MESH_N_VERTICES[source_mesh]:
            raise classify.RouteError(
                f"Cannot upsample surface {source_space!r} to mesh {explicit_mesh!r}."
            )
        return explicit_mesh, None
    # A curated per-study mesh override (:data:`_FMRI_MESH`) is a deliberate
    # surface target, so it behaves like an explicit ``--mesh`` even for a
    # volumetric source: auto honours it instead of defaulting to the atlas.
    has_mesh_override = study_name.lower() in _FMRI_MESH
    if selector is not None and not selector.startswith("schaefer"):
        target = _FMRI_DEFAULT_MESH if selector == "fs5" else selector
        defaults.resolve_mesh(target)
        if is_surface and _MESH_N_VERTICES[target] > _MESH_N_VERTICES[source_mesh]:
            raise classify.RouteError(
                f"Cannot upsample surface {source_space!r} to projection {target!r}."
            )
        return target, None
    if selector in ("schaefer1000", "schaefer100"):
        if is_surface:
            raise classify.RouteError(
                f"projection {selector!r} needs a volumetric (MNI) source, but "
                f"{study_name} is on the surface template {source_space!r} (no "
                "volume to parcellate); use --projection fs5 or its native mesh."
            )
        projection = _connectivity_roi_projection()
        if selector == "schaefer100":
            projection["atlas_kwargs"]["n_rois"] = 100
        return None, projection
    # auto (selector is None): a surface-native source (or a curated mesh
    # override) runs on that surface mesh, capped so it stays a light first pass;
    # a plain volumetric source defaults to the lighter shared Schaefer atlas.
    if is_surface or has_mesh_override:
        return _cap_surface_mesh(_choose_fmri_mesh(source_space, study_name)), None
    return None, _connectivity_roi_projection()


def _fmri_meta_space(
    mesh: str | None, from_space: str, projection: ConfigMapping | None
) -> ConfigMapping:
    """``fmri_meta`` ``space`` / ``n_vertices`` for the resolved front-end.

    An ``AtlasProjector`` reduces the scan to parcels, recorded as
    ``"MNI / <atlas>"`` with the parcel count; a ``SurfaceProjector`` (or an
    unprojected source) records the mesh / source space and its vertex count when
    the mesh is a known fsaverage surface.  Shared by the connectivity route and
    the epoch-locked head so both label the feature space the same way.
    """
    proj = projection or {}
    if proj.get("name") == "AtlasProjector":
        atlas = str(proj.get("atlas") or "atlas")
        n_rois = (proj.get("atlas_kwargs") or {}).get("n_rois")
        fm: ConfigMapping = {"space": f"MNI / {atlas}"}
        if n_rois:
            fm["n_vertices"] = int(n_rois)
        return fm
    fm = {"space": mesh or from_space}
    if mesh in _MESH_N_VERTICES:
        fm["n_vertices"] = _MESH_N_VERTICES[mesh]
    return fm


def _available_fmri_frequencies(events: pd.DataFrame) -> list[float]:
    """Distinct positive native rates (Hz) across the study's ``Fmri`` events.

    ``Fmri`` events carry a per-record ``frequency`` (1/TR), which surfaces as a
    ``frequency`` column, so the router can spot a study that mixes acquisition
    rates (e.g. multi-field-strength data) without coupling to any study class.
    Returns ``[]`` when there is no usable rate (no columns, or no ``Fmri`` rows).
    """
    cols = getattr(events, "columns", ())
    if "type" not in cols or "frequency" not in cols:
        return []
    fmri = events[events["type"] == "Fmri"]
    if fmri.empty:
        return []
    out: list[float] = []
    for v in fmri["frequency"].dropna().unique().tolist():
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if f > 0 and f not in out:
            out.append(f)
    return out


def _choose_fmri_frequency(available: tp.Sequence[float]) -> float | None:
    """Pick an explicit fMRI resample rate, or ``None`` to keep ``"native"``.

    Homogeneous data (0 or 1 distinct rate) keeps ``"native"`` (``None``), so the
    parity default is untouched.  When rates differ, return the *coarsest*
    (minimum) so every subject downsamples onto one grid and none is upsampled --
    letting the per-subject decoding scores stack (``ScatterDataset.gather``
    ``xr.concat(..., join="override")`` needs equal ``time`` sizes).  A study that
    mixes acquisition rates (e.g. multi-field-strength 1.5T/3T/7T fMRI) is thus
    resampled to one grid instead of raising ``cannot align ... 'time' ...``.
    """
    distinct = sorted(set(available))
    if len(distinct) <= 1:
        return None
    return distinct[0]


def _stratified_light_query(
    events: pd.DataFrame, field: str, *, per_class: int
) -> tuple[str | None, str | None]:
    """Class-stratified light-tier query for a subject-level label route.

    Picks up to ``per_class`` subjects from each class of *field*, spread evenly
    across that class's (subject-sorted) members, and returns an explicit
    ``subject in [...]`` query (plus a human description).  Returns
    ``(None, None)`` when the events lack the needed columns or fewer than two
    subjects qualify, so the caller keeps the default first-N slice.
    """
    per_subject = pd.Series(participant_target_values(events, field), dtype=str)
    picks: list[str] = []
    for _, members in per_subject.groupby(per_subject):
        subs = list(members.index)
        if len(subs) <= per_class:
            chosen = subs
        else:
            # Evenly spaced across this class's subject-sorted members so the
            # light sample is broad within the class, not just its first few.
            step = len(subs) / per_class
            chosen = [subs[min(len(subs) - 1, int(i * step))] for i in range(per_class)]
        picks.extend(chosen)
    if len(picks) < 2:
        return None, None
    n_classes = per_subject.nunique()
    quoted = ", ".join(repr(s) for s in picks)
    desc = (
        f"{len(picks)} subjects ({per_class}/class x {n_classes} classes), "
        "SLURM, fast iteration"
    )
    return f"subject in [{quoted}]", desc


def select_data_config(
    events: pd.DataFrame,
    study_name: str,
    *,
    response_type: tp.Literal["transient", "induced"] = "transient",
    frequency: float | None = None,
    bandpass: tuple[float, float] | None | tp.Literal["default"] = "default",
    window: tuple[float, float] | None = None,
    field: str = "code",
    n_splits: int = _DEFAULT_N_SPLITS,
    chance_level: float | None = None,
    light_n_subjects: int = 3,
    from_space: str | None = None,
    fmri_frequency: float | None = None,
    mesh: str | None = None,
    fmri_projection: str | None = None,
    embedding: str | ConfigMapping | None = None,
    speech_encoding: tp.Literal["stepwise_mapper", "trf"] = "stepwise_mapper",
) -> ConfigMapping:
    """Route a built events DataFrame to a validation TOML dict.

    The events-based analogue of :func:`build_validation_data_config`: it
    :func:`classify`-s the events into the taxonomy and delegates to the matching
    route, returning the dict (incl. ``study_name``) that serialises to TOML and,
    with ``study_name`` popped, validates as a :class:`StudyValidation`.

    * ``embedding`` + ``discrete`` -> stimulus-embedding encode/decode (fast or
      fMRI front-end),
    * ``categorical`` + ``transient`` -> classification (chance defaults to
      ``1 / n_classes``),
    * ``embedding`` + ``continuous`` (heard Audio) -> a continuous lag-scanning
      route (stepwise mapper); ``categorical`` + ``induced``
      raises :class:`RouteError` (not grounded; author by hand),
    * ``fnirs`` routes through a sensor-based haemodynamic front-end (native rate,
      slow band-pass, wide window),
    * ``none`` (no actionable stimulus events) *passes through* to a
      device-aware metadata-only config so a data-quality report still renders.

    Parameters
    ----------
    events : pandas.DataFrame
        Output of ``study.build()`` (must have a ``type`` column; ``code`` when
        Stimulus events are present).
    study_name : str
        Registered study class name (the TOML's ``study_name``).
    response_type : {"transient", "induced"}
        For categorical routes (see :func:`classify`).  Defaults to
        ``transient``.
    frequency, bandpass, window, field, n_splits, chance_level, light_n_subjects
        Forwarded to :func:`build_validation_data_config` (see there).
    from_space : str or None
        Explicit fMRI source template.  ``None`` (the default) resolves the space
        automatically for fMRI routes: the per-study :data:`_FMRI_SOURCE_SPACE`
        override, else the study's available spaces picked by
        :func:`_choose_fmri_space`, else :data:`_FMRI_DEFAULT_SPACE`.  The chosen
        template is emitted as a ``[neuro] query`` (the modern selector), not the
        deprecated ``from_space``.  Ignored for non-fMRI routes.  The target
        ``SurfaceProjector`` mesh is resolved from the same source
        (:func:`_choose_fmri_mesh`): a study already on an fsaverage surface
        template runs en/decoding on that mesh; volumetric sources use
        :data:`_FMRI_DEFAULT_MESH`.
    fmri_frequency : float or None
        Explicit fMRI resample rate (Hz).  ``None`` (the default) resolves it
        automatically for fMRI routes: the coarsest rate when the events carry
        several distinct native rates (:func:`_choose_fmri_frequency`), else
        ``"native"`` (1/TR).  Ignored for non-fMRI routes.
    mesh : str or None
        Curated fMRI target mesh override.  ``None`` (the default) auto-resolves
        the mesh for fMRI routes (:func:`_resolve_fmri_projection`); an explicit
        value (e.g. ``"fsaverage5"``) selects that surface mesh instead (and wins
        over *fmri_projection*).  Ignored for non-fMRI routes.
    fmri_projection : str or None
        fMRI projection selector (the ``--projection`` axis, orthogonal to the
        scope tier), one of :data:`_FMRI_PROJECTIONS`.  ``None`` (the default)
        resolves per source type: a volumetric (MNI) source uses the lighter
        shared ``"schaefer1000"`` atlas, a surface-native source its own mesh
        capped at ``fsaverage5``.  ``"fs5"`` forces the ``fsaverage5`` surface;
        ``"schaefer1000"`` forces the atlas and raises for a surface-only source
        (no volume to parcellate).  Ignored for non-fMRI routes.
    embedding : str or dict or None
        Open embedding override forwarded to
        :func:`build_validation_data_config` (a ``model_name`` string or an
        extractor dict); ``None`` keeps the route's default embedding.
    speech_encoding : {"stepwise_mapper", "trf"}
        Continuous heard-audio encoding step forwarded to
        :func:`build_validation_data_config` (default ``"stepwise_mapper"``, or the
        curated ``"trf"``).  They *select* a curated/registered option; they do not
        hand-set arbitrary extractor fields.
    """
    route = classify.classify(events, response_type=response_type)
    return _select_config_for_route(
        events,
        study_name,
        route,
        response_type=response_type,
        frequency=frequency,
        bandpass=bandpass,
        window=window,
        field=field,
        n_splits=n_splits,
        chance_level=chance_level,
        light_n_subjects=light_n_subjects,
        from_space=from_space,
        fmri_frequency=fmri_frequency,
        mesh=mesh,
        fmri_projection=fmri_projection,
        embedding=embedding,
        speech_encoding=speech_encoding,
    )


def _select_config_for_route(
    events: pd.DataFrame,
    study_name: str,
    route: classify.TaskRoute,
    *,
    response_type: tp.Literal["transient", "induced"] = "transient",
    frequency: float | None = None,
    bandpass: tuple[float, float] | None | tp.Literal["default"] = "default",
    window: tuple[float, float] | None = None,
    field: str = "code",
    n_splits: int = _DEFAULT_N_SPLITS,
    chance_level: float | None = None,
    light_n_subjects: int = 3,
    from_space: str | None = None,
    fmri_frequency: float | None = None,
    mesh: str | None = None,
    fmri_projection: str | None = None,
    embedding: str | ConfigMapping | None = None,
    speech_encoding: tp.Literal["stepwise_mapper", "trf"] = "stepwise_mapper",
    cohort_complete: bool = False,
) -> ConfigMapping:
    """Build the validation config dict for an already-:func:`classify`-ed *route*.

    The route-dispatch half of :func:`select_data_config`, split out so the
    multi-event-type :func:`select_all_data_config` can reuse the exact per-route
    assembly -- fMRI source-space / resample-rate / mesh resolution plus the
    family-specific :func:`build_validation_data_config` call -- that the
    single-route path uses.  All keyword arguments carry the semantics documented
    on :func:`select_data_config`; *route* is the pre-computed :class:`TaskRoute`.
    """
    # fMRI source-space resolution (ignored for other devices): an explicit
    # ``from_space`` kwarg wins, then the per-study override registry, then the
    # study's own available spaces (preference-ordered), then the default
    # template.  ``_apply_fmri_space`` emits the chosen space as a modern
    # ``query`` -- the deprecated ``from_space="auto"`` auto-picker is never used
    # for real routes (it mis-handles the volumetric->surface projection).
    resolved_from_space = "auto"
    # fMRI resample-rate resolution (ignored for other devices): an explicit
    # ``fmri_frequency`` kwarg wins, else the coarsest rate when the routing
    # events carry several distinct native rates (:func:`_choose_fmri_frequency`),
    # else ``None`` -> ``frequency="native"``.  Detection needs the events to span
    # the study's acquisition rates, so ``route_study`` sniffs a multi-subject
    # slice for fMRI (see ``runner._FMRI_ROUTING_QUERY``).
    resolved_fmri_frequency: float | None = None
    # fMRI target-mesh resolution (ignored for other devices): a study whose data
    # is already sampled on an fsaverage surface template runs en/decoding on that
    # mesh at native resolution; volumetric sources project to the default mesh
    # (see :func:`_choose_fmri_mesh`).
    resolved_mesh: str | None = _FMRI_DEFAULT_MESH
    # fMRI projection (the ``--projection`` axis): auto picks the lighter
    # ``schaefer1000`` atlas for a volumetric source and the (capped) native mesh
    # for a surface source; see :func:`_resolve_fmri_projection`.
    resolved_projection: ConfigMapping | None = None
    reduced_source = False
    fmri_meta: ConfigMapping = {}
    if _DEVICE_EXTRACTOR.get(route.device) == "FmriExtractor":
        if from_space is not None and from_space != "auto":
            resolved_from_space = from_space
        elif study_name.lower() in _FMRI_SOURCE_SPACE:
            resolved_from_space = _FMRI_SOURCE_SPACE[study_name.lower()]
        else:
            available = _available_fmri_spaces(events)
            # The known parcel loader omits space; match Fmri's parsed default.
            resolved_from_space = (
                "custom"
                if not available and study_name.lower() == "gifford2025algonauts"
                else _choose_fmri_space(available)
            )
        source_atlas = _fmri_source.source_atlas(events, resolved_from_space)
        reduced_source = (
            source_atlas is not None or study_name.lower() in _FMRI_UNPROJECTED
        )
        parcellation = _fmri_source.source_parcellation(source_atlas, study_name)
        if (
            source_atlas is not None
            and parcellation is None
            and _FMRI_MESH_ALIASES.get(resolved_from_space, resolved_from_space)
            in _MESH_N_VERTICES
        ):
            raise classify.RouteError(
                "Unsupported source atlas parcels cannot be rendered as surface vertices."
            )
        if parcellation is not None:
            fmri_meta["parcellation"] = parcellation
            fmri_meta["n_vertices"] = parcellation["n_rois"]
        if (
            route.family == classify._FAMILY_NONE
            and fmri_projection is None
            and mesh is None
        ):
            resolved_mesh, resolved_projection = None, None
        else:
            resolved_mesh, resolved_projection = _resolve_fmri_projection(
                fmri_projection,
                source_space=resolved_from_space,
                study_name=study_name,
                unprojected=reduced_source,
                explicit_mesh=mesh,
            )

        if fmri_frequency is not None:
            resolved_fmri_frequency = float(fmri_frequency)
        else:
            frequency_events = events
            if route.stimulus_type == "Audio" and "space" in events:
                frequency_events = events.loc[
                    events["space"].fillna("custom") == resolved_from_space
                ]
            resolved_fmri_frequency = _choose_fmri_frequency(
                _available_fmri_frequencies(frequency_events)
            )

    if route.family == classify._FAMILY_NONE:
        body = _metadata_only_body(
            route.device,
            frequency=frequency,
            bandpass=bandpass,
            from_space=resolved_from_space,
            fmri_frequency=resolved_fmri_frequency,
            mesh=resolved_mesh
            if route.device == "fmri"
            and (fmri_projection is not None or mesh is not None)
            else None,
            projection=resolved_projection if fmri_projection is not None else None,
        )
        # Stamp the same light/full tiers as the analysis routes so a no-event
        # data-quality config is still ``--tier``-runnable (``resolve_tier``
        # raises on an undeclared tier, so an un-tiered config would reject
        # ``--tier light``).
        body["tier"] = _default_tiers(light_n_subjects)
        body["default_tier"] = _ROUTER_DEFAULT_TIER
        if fmri_meta:
            body["fmri_meta"] = {"space": resolved_from_space, **fmri_meta}
        return {"study_name": study_name, **body}

    # Preserve the concrete detected event type rather than relying on the
    # per-task default, so the trigger always matches an event type the study
    # actually emits: an embedding stimulus (e.g. "Audio") or the categorical
    # event carrying the class label ("Stimulus" or "Action").
    event_type: str | None = route.stimulus_type or None
    trigger_event = "Stimulus"
    if route.family == classify._FAMILY_EMBEDDING:
        task = route.stimulus_type.lower()
    elif route.family == classify._FAMILY_DESCRIPTION:
        # The detected categorical trigger (Stimulus / Action) becomes
        # DescriptionToWord's ``trigger_event``; the Segmenter fires on the
        # synthetic ``Word`` the builder defaults to, so leave ``event_type`` unset.
        task = "description"
        trigger_event = route.stimulus_type or "Stimulus"
        event_type = None
    else:  # categorical
        task = "categorical"

    chance = chance_level
    if (
        route.family == classify._FAMILY_CATEGORICAL
        and chance is None
        and route.n_classes
    ):
        chance = 1.0 / route.n_classes

    # Triggers the loader will drop for want of a recording are not scoreable,
    # so neither the split decision nor the fold cap below should count them
    # (see :func:`_scoreable_events`).
    # A narrow modality sniff cannot define either the light or full cohort.
    eligible = classify._subjects_for_route(events, route) if cohort_complete else None
    routing_events = events
    if eligible is not None:
        routing_events = events.loc[events["subject"].astype(str).isin(eligible)]
    scoreable = classify._recording_covered_events(routing_events, route.device)
    if route.stimulus_type in classify._SENTENCE_EVENT_TYPES:
        scoreable = DropDuplicateOnsets.filter(
            FilterReadingEvents.filter(scoreable), route.stimulus_type
        )
        scoreable_subjects = classify._subjects_for_route(scoreable, route)
        if scoreable_subjects is not None:
            scoreable = scoreable.loc[
                scoreable["subject"].astype(str).isin(scoreable_subjects)
            ]

    # A dataset-designated train/test split beats k-fold when the study ships
    # one (see :func:`_dataset_split_column`).
    split_column = _dataset_split_column(scoreable, route.stimulus_type)

    # Cross-validation splits over the trigger segments *within* a subject: a
    # study with only a handful of trials per subject (e.g. a naturalistic movie
    # with 4 clips) cannot support the default 5-fold CV. Cap n_splits to the
    # per-subject segment count sniffed from the (single-subject) events so the CV
    # is always well-posed.  Skipped entirely for a preset split, which has no
    # folds to size.
    capped = (
        None if split_column else _max_cv_splits(scoreable, route.stimulus_type, n_splits)
    )

    # Subject-level categorical label (diagnosis/group): one label per subject
    # makes within-subject stimulus decoding degenerate, so classify it *across*
    # subjects from functional connectivity (vectorised upper triangle of each
    # subject's ROI correlation matrix; see ConnectivityConfig), reducing the
    # scan to Schaefer ROIs rather than fsaverage vertices.
    # ``field`` is threaded via the explicit ``field=field`` kwarg on the call
    # below (reassigned in the connectivity-classification branch), so it is
    # deliberately kept out of ``label_kwargs`` to avoid a duplicate kwarg.
    label_kwargs: dict[str, tp.Any] = {}
    if route.family == classify._FAMILY_CATEGORICAL and route.label_field:
        if route.device not in _CONNECTIVITY_DEVICES:
            # iEEG / EMG: no comparable cross-subject connectivity node space
            # (subject-specific montages), and no stimulus event to lock to, so
            # a subject-level label isn't decodable -- fall back to a
            # device-aware metadata-only data-quality config.
            body = _metadata_only_body(
                route.device,
                frequency=frequency,
                bandpass=bandpass,
                from_space=resolved_from_space,
                fmri_frequency=resolved_fmri_frequency,
            )
            body["tier"] = _default_tiers(light_n_subjects)
            body["default_tier"] = _ROUTER_DEFAULT_TIER
            return {"study_name": study_name, **body}
        # Subject-level connectivity classification locks the analysis to the
        # label field (overriding the default trigger ``field``); passed via the
        # explicit ``field=field`` kwarg below rather than ``label_kwargs`` so it
        # doesn't collide with it.
        field = route.label_field
        connectivity: dict[str, tp.Any] = {
            "target_field": route.label_field,
            "target_type": "categorical",
        }
        if route.device == "fmri":
            if reduced_source:
                raise classify.RouteError(
                    "fMRI subject-label connectivity cannot reproject reduced source features; use a validated config for their source atlas/order."
                )
            # fMRI reduces the volumetric scan to comparable Schaefer-1000 parcels;
            # those parcels carry a Yeo 7-network grouping used to order the
            # grand-average matrix.  Correlation is bounded [-1, 1] as required by
            # the network-organised matrix plot.
            if mesh is not None or (
                fmri_projection is not None and not fmri_projection.startswith("schaefer")
            ):
                raise classify.RouteError(
                    "fMRI subject-label connectivity requires a Schaefer ROI projection; "
                    "surface projections produce an unsupported dense connectivity matrix."
                )
            if (
                _FMRI_MESH_ALIASES.get(resolved_from_space, resolved_from_space)
                in _MESH_N_VERTICES
            ):
                raise classify.RouteError(
                    "fMRI subject-label connectivity needs a volumetric source, not surface-only data."
                )
            label_kwargs["projection"] = (
                resolved_projection or _connectivity_roi_projection()
            )
            connectivity["matrix_kind"] = "correlation"
            connectivity["atlas"] = "schaefer_2018"
            connectivity["n_networks"] = 7
        # EEG/MEG: sensor-space connectivity over all channels; no ROI
        # projection and no a-priori network ordering, so ``matrix_kind`` is
        # left unset (auto-selects covariance for the subject-level features).
        label_kwargs["connectivity"] = connectivity
        label_kwargs["description"] = (
            f"Connectivity classification of {route.label_field} "
            f"({route.n_classes}-class) from {route.device.upper()}"
        )
        # A subject-level label is often grouped in cohort order (all controls
        # then all patients), so a first-N slice can be single-class; use a
        # class-stratified light query so the fast tier still spans classes.
        light_query, light_desc = _stratified_light_query(
            events, route.label_field, per_class=light_n_subjects
        )
        if light_query is not None:
            label_kwargs["light_query"] = light_query
            label_kwargs["light_description"] = light_desc

    # Forward the resolved projection (an ``AtlasProjector`` for ``schaefer1000``);
    # the connectivity route sets its own, so don't clobber it.
    if resolved_projection is not None:
        label_kwargs.setdefault("projection", resolved_projection)

    data_config = build_validation_data_config(
        study_name,
        route.device,
        task,
        response_type=response_type,
        event_type=event_type,
        trigger_event=trigger_event,
        frequency=frequency,
        bandpass=bandpass,
        window=window,
        field=field,
        n_splits=capped,
        split_column=split_column,
        split_train_labels=(
            _split_train_labels(scoreable, route.stimulus_type) if split_column else None
        ),
        chance_level=chance,
        n_classes=route.n_classes or None,
        light_n_subjects=light_n_subjects,
        mesh=resolved_mesh,
        from_space=resolved_from_space,
        fmri_frequency=resolved_fmri_frequency,
        fmri_meta=fmri_meta or None,
        embedding=embedding,
        speech_encoding=speech_encoding,
        **label_kwargs,
    )
    if eligible is not None and set(eligible) != set(
        events["subject"].dropna().astype(str)
    ):
        data_config["events_transforms"] = [
            {"name": "QueryEvents", "query": f"subject in {eligible!r}"},
            *data_config.get("events_transforms", []),
        ]
    if eligible:
        picks = eligible[:light_n_subjects]
        data_config["tier"]["light"]["query"] = f"subject in {picks!r}"
        data_config["tier"]["light"]["description"] = (
            f"Up to {light_n_subjects} usable subjects for {route.stimulus_type}."
        )
    return data_config


#: Device-/study-level blocks hoisted to the top level of a merged multi-task
#: config.  These are *not* :class:`~neuralreport.config.TaskConfig` fields
#: (``extra="forbid"``), so they can only live at the top, and they are identical
#: across every route of one study (same device / source space), so taking them
#: from the first route is lossless.  ``tier`` / ``default_tier`` are *rebuilt*
#: (not copied) so a GPU request reflects *any* task's need, not the first
#: route's; ``infra`` is only present when tiers are disabled.
_MULTITASK_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "fmri_meta",
    "sensor_3d",
    "infra",
)

#: Per-route config keys threaded into each ``[tasks.<name>]`` table.  They vary
#: by event type -- a categorical ``LabelEncoder`` + ``BalancedAccuracy`` head vs
#: an embedding ``RidgeCV`` + Pearson-r head, different triggers / windows /
#: transforms, and even a different ``[neuro]`` baseline (the pre-onset slice is
#: window-dependent) or ``aggregation`` -- so each is emitted per task and
#: inherited from the parent by :func:`~neuralreport.config._merge_task_config`
#: only when a task leaves it unset.
_MULTITASK_TASK_KEYS: tuple[str, ...] = (
    "description",
    "event_type",
    "start",
    "stop",
    "events_transforms",
    "neuro",
    "extractor",
    "model",
    "cv",
    "scoring",
    "decoding",
    "encoding",
    "evoked",
)


def _merge_route_configs(
    study_name: str,
    routes: list[classify.TaskRoute],
    configs: list[ConfigMapping],
    *,
    light_n_subjects: int,
    light_query: str | None = None,
) -> ConfigMapping:
    """Fold per-route single-task configs into one multi-task config dict.

    The non-``TaskConfig`` device blocks (:data:`_MULTITASK_TOP_LEVEL_KEYS`) are
    hoisted to the top from the first route (identical across routes by
    construction); every per-event-type block (:data:`_MULTITASK_TASK_KEYS`,
    including the per-window ``[neuro]`` front-end) becomes one
    ``[tasks.<event_type>]`` table, so the runner's per-task merge reproduces
    exactly the config the single-route path would have built for that type.  The
    tier overlays are rebuilt so a GPU is requested whenever *any* task is
    GPU-bound; registered CPU-only feature and neuro extractors opt out of
    that shared request, including nested/per-step extractor overrides.
    """
    base = configs[0]
    merged: ConfigMapping = {
        "study_name": study_name,
        "description": (
            "Auto-routed multi-event-type validation: "
            + ", ".join(route.stimulus_type for route in routes)
        ),
    }
    for key in _MULTITASK_TOP_LEVEL_KEYS:
        if key in base:
            merged[key] = copy.deepcopy(base[key])

    gpus = 1 if any(_config_needs_gpu(cfg) for cfg in configs) else None
    tasks: ConfigMapping = {}
    for route, cfg in zip(routes, configs):
        table: ConfigMapping = {
            key: copy.deepcopy(cfg[key]) for key in _MULTITASK_TASK_KEYS if key in cfg
        }
        if gpus:
            _release_gpu_on_cpu_extractors(table)
        tasks[route.stimulus_type.lower()] = table
    merged["tasks"] = tasks

    merged["tier"] = _default_tiers(
        light_n_subjects,
        gpus_per_node=gpus,
        light_query=light_query,
        light_description="Representative light cohort covering all discovered task types."
        if light_query
        else None,
    )
    merged["default_tier"] = _ROUTER_DEFAULT_TIER
    return merged


def select_all_data_config(
    events: pd.DataFrame,
    study_name: str,
    *,
    response_type: tp.Literal["transient", "induced"] = "transient",
    frequency: float | None = None,
    bandpass: tuple[float, float] | None | tp.Literal["default"] = "default",
    window: tuple[float, float] | None = None,
    field: str = "code",
    n_splits: int = _DEFAULT_N_SPLITS,
    chance_level: float | None = None,
    light_n_subjects: int = 3,
    from_space: str | None = None,
    fmri_frequency: float | None = None,
    mesh: str | None = None,
    fmri_projection: str | None = None,
    embedding: str | ConfigMapping | None = None,
    speech_encoding: tp.Literal["stepwise_mapper", "trf"] = "stepwise_mapper",
) -> ConfigMapping:
    """Route *every* present event type to one multi-task validation config.

    The multi-event-type counterpart of :func:`select_data_config`: it
    :func:`classify_all`-s the events into one :class:`TaskRoute` per present,
    routable, non-degenerate event type and assembles a single config whose
    ``[tasks.<event_type>]`` tables each hold the exact route the single-route
    path would build (via the shared :func:`_select_config_for_route`), with the
    device-level blocks hoisted to the top (see :func:`_merge_route_configs`).  So
    a movie study that also carries button-press ``Action`` events yields both a
    ``video`` embedding task and an ``action`` task, rather than the one route
    precedence picks.

    With one routable type, build its flat config directly so an unusable
    higher-priority marker cannot hide it. With none, delegate to
    :func:`select_data_config` for subject-label and metadata-only fallbacks.

    Keyword arguments carry the semantics documented on :func:`select_data_config`
    and are forwarded verbatim to each route.
    """
    kwargs: dict[str, tp.Any] = dict(
        response_type=response_type,
        frequency=frequency,
        bandpass=bandpass,
        window=window,
        field=field,
        n_splits=n_splits,
        chance_level=chance_level,
        light_n_subjects=light_n_subjects,
        from_space=from_space,
        fmri_frequency=fmri_frequency,
        mesh=mesh,
        fmri_projection=fmri_projection,
        embedding=embedding,
        speech_encoding=speech_encoding,
    )
    routes = classify.classify_all(events, response_type=response_type)
    if not routes:
        return select_data_config(events, study_name, **kwargs)
    if len(routes) == 1:
        return _select_config_for_route(
            events, study_name, routes[0], cohort_complete=True, **kwargs
        )
    configs = [
        _select_config_for_route(
            events, study_name, route, cohort_complete=True, **kwargs
        )
        for route in routes
    ]
    representatives = sorted(
        {
            subject
            for route in routes
            for subject in (classify._subjects_for_route(events, route) or [])[
                :light_n_subjects
            ]
        }
    )
    return _merge_route_configs(
        study_name,
        routes,
        configs,
        light_n_subjects=light_n_subjects,
        light_query=f"subject in {representatives!r}" if representatives else None,
    )


def select(
    events: pd.DataFrame,
    study_name: str,
    **kwargs: tp.Any,
) -> StudyValidation:
    """Route a built events DataFrame to a validated :class:`StudyValidation`.

    Thin wrapper over :func:`select_data_config` that drops ``study_name`` and
    validates the remainder (see :func:`select_data_config` for the routing
    semantics and keyword arguments).
    """
    data_config = dict(select_data_config(events, study_name, **kwargs))
    data_config.pop("study_name")
    return StudyValidation.model_validate(data_config)


def select_all(
    events: pd.DataFrame,
    study_name: str,
    **kwargs: tp.Any,
) -> StudyValidation:
    """Route a built events DataFrame to a validated multi-task :class:`StudyValidation`.

    Thin wrapper over :func:`select_all_data_config` that drops ``study_name`` and
    validates the remainder (see :func:`select_all_data_config` for the routing
    semantics and keyword arguments).
    """
    data_config = dict(select_all_data_config(events, study_name, **kwargs))
    data_config.pop("study_name")
    return StudyValidation.model_validate(data_config)
