# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Builders for analysis chain pipelines and neuro extractors from validation configs."""

from __future__ import annotations

import logging
import os
import typing as tp
from pathlib import Path

from . import _placement, config

logger = logging.getLogger(__name__)

if tp.TYPE_CHECKING:
    import mne
    import pandas as pd

    import neuralset as ns
    from neuralreport._analysis.estimators import StepwiseMapper, Trf
    from neuralset.extractors import BaseExtractor

    # Any continuous estimator accepted by ``_build_continuous_chain``.
    ContinuousEstimator = Trf | StepwiseMapper

# Keys stored inside scoring dicts for report labelling that must not be
# forwarded to the estimator (which would reject unknown keys).
_SCORING_METADATA_KEYS = ("metric_name",)

# Extractors / events-transforms whose ``.prepare()`` fits state pooled across
# the whole queried cohort (label->index maps, PCA bases, vectorizer vocab, or a
# global train/test split), so a per-subject result can depend on which *other*
# subjects the study ``query`` selected. Their presence anywhere in a study's
# config means the per-subject cache must stay selection-specific (i.e. we must
# NOT enable ``ScatterDataset.inherit_upstream_branch_excludes``), otherwise
# ``tier.light`` and ``tier.full`` could share a per-subject entry that was
# actually computed against a different cohort.
_COHORT_DEPENDENT_NAMES = frozenset(
    {
        "LabelEncoder",
        "ExtractorPCA",
        "HuggingFacePCA",
        "TextVectorizer",
        "SklearnSplit",
    }
)

# neuralset.extractors.neuro.MneRaw subclasses: their default
# ``channel_order="unique"`` accumulates a name->index map on a *stateful*
# private attribute (``_channels``) as each branch is processed, so a given
# subject's channel-dim width can depend on which *other* subjects shared its
# extractor instance/dispatch batch (e.g. a heterogeneous-montage cohort where
# an earlier-processed subject introduces new channel names). That makes the
# per-subject result cohort-dependent -- same criterion as
# ``_COHORT_DEPENDENT_NAMES`` above, just conditional on the field value
# instead of the name alone. ``channel_order="per_recording"`` has no such
# pooling (each recording is laid out at its own width) and stays
# cohort-independent.
_CHANNEL_ORDER_EXTRACTOR_NAMES = frozenset(
    {
        "MegExtractor",
        "EegExtractor",
        "EmgExtractor",
        "IeegExtractor",
        "FnirsExtractor",
    }
)


def _iter_config_names(cfg: object) -> tp.Iterator[str]:
    """Yield every ``name`` discriminator value nested anywhere in *cfg*.

    Extractors nest (e.g. ``ExtractorPCA`` / ``HuggingFacePCA`` wrap an inner
    feature extractor), so a shallow ``cfg.get("name")`` would miss a
    cohort-dependent extractor buried a level down. Recurses dicts and lists.
    """
    for name, _ in _iter_named_configs(cfg):
        yield name


def _iter_named_configs(cfg: object) -> tp.Iterator[tuple[str, config.ConfigMapping]]:
    """Like :func:`_iter_config_names`, but also yields each dict itself.

    Lets callers inspect a nested config's *other* fields (e.g.
    ``channel_order``), not just its ``name`` discriminator.
    """
    if isinstance(cfg, dict):
        name = cfg.get("name")
        if isinstance(name, str):
            yield name, cfg
        for value in cfg.values():
            yield from _iter_named_configs(value)
    elif isinstance(cfg, (list, tuple)):
        for item in cfg:
            yield from _iter_named_configs(item)


def _is_cohort_independent(
    validation: config.StudyValidation,
    step_cfg: config.DecodingConfig | config.EncodingConfig,
    mode: str = "decod",
) -> bool:
    """Whether a study's per-subject results are independent of cohort membership.

    Returns ``True`` only when nothing between the ``Study`` (which applies the
    tier ``query``) and the per-subject ``ScatterDataset`` fan-out pools data
    across the selected cohort -- i.e. none of the resolved feature/neuro
    extractors or ``events_transforms`` is in :data:`_COHORT_DEPENDENT_NAMES`,
    and no ungrouped ``AssignKSplits`` (whose split boundaries shift with the
    pooled row count). Only such studies may reuse per-subject caches across
    different tier queries.

    ``mode`` additionally gates the ``channel_order`` check
    (:data:`_CHANNEL_ORDER_EXTRACTOR_NAMES`): an ``MneRaw`` neuro extractor left
    on its stateful default ``channel_order="unique"`` only makes the result
    cohort-dependent when it's the *scored* side of the chain -- ``validation.neuro``
    in ``mode="encod"`` (features -> neuro, scored per-channel), not
    ``mode="decod"`` (neuro -> features, scored per-feature; neuro is just the
    model input there, so an inconsistent per-subject channel count/order from
    the stateful union doesn't touch the scored axis).  The same gate covers an
    ``FmriExtractor`` with ``padding="auto"``, whose padded width is the largest
    feature count among the *selected* subjects.
    """
    configs: list[config.ConfigMapping] = [
        dict(step_cfg.extractor or validation.extractor),
        dict(validation.neuro),
    ]
    configs.extend(validation.events_transforms or [])
    for cfg in configs:
        for name in _iter_config_names(cfg):
            if name in _COHORT_DEPENDENT_NAMES:
                return False
    if mode == "encod":
        for name, subcfg in _iter_named_configs(dict(validation.neuro)):
            if (
                name in _CHANNEL_ORDER_EXTRACTOR_NAMES
                and subcfg.get("channel_order", "unique") != "per_recording"
            ):
                return False
            if name == "FmriExtractor" and subcfg.get("padding") == "auto":
                return False
    # AssignKSplits without an explicit ``groupby`` splits over the pooled
    # cohort, so its assignment shifts with which subjects were selected.
    for cfg in validation.events_transforms or []:
        if (
            isinstance(cfg, dict)
            and cfg.get("name") == "AssignKSplits"
            and not cfg.get("groupby")
        ):
            return False
    return True


def _estimator_wants_gpu(estimator: tp.Any) -> bool:
    """Whether *estimator* will actually compute on a GPU.

    The estimators all take a ``device``, but only the builders that can dispatch
    through the Array API set it (the continuous TRF and lag scan, see
    :func:`_use_job_gpu`); elsewhere it stays ``None`` and the fit runs on the CPU.
    """
    device = getattr(estimator, "device", None)
    return device is not None and str(device) != "cpu"


def _use_job_gpu(
    estimator_kwargs: config.ConfigMapping,
    infra: config.ConfigMapping | None,
    *,
    scale_x: bool,
) -> None:
    """Point TRF and lag-scan scoring at an allocated GPU, resolving on the worker.

    Without a visible GPU, "auto" falls back to numpy with a warning.
    The compute device is excluded from the estimator cache identity.
    """
    if infra and int(infra.get("gpus_per_node") or 0) >= 1:
        if os.environ.get("SCIPY_ARRAY_API") == "0":
            logger.warning("SCIPY_ARRAY_API=0; scoring on numpy")
            return
        scoring = estimator_kwargs.get("scoring", {}).get("name", "Correlation")
        if scoring not in ("Correlation", "corr"):
            logger.warning(
                "%s scoring stays on numpy; no automatic GPU dispatch", scoring
            )
            return
        model_config = estimator_kwargs.get("model", {})
        if scale_x and model_config.get("x_scaler") == "RobustScaler":
            logger.warning(
                "Input RobustScaler has no Array API dispatch; scoring on numpy"
            )
            return
        model = model_config.get("estimator", {})
        ridge_backend = model.get("backend", "blockwise")
        if model.get("y_scaler") == "RobustScaler" and ridge_backend != "blockwise":
            logger.warning("RobustScaler has no Array API dispatch; scoring on numpy")
            return
        if (
            ridge_backend == "sklearn"
            and model.get("cv_alpha")
            and model.get("alpha_per_target", True)
            and model.get("solver") not in (None, "svd")
        ):
            logger.warning("RidgeAlphaCV requires solver='svd' on GPU; scoring on numpy")
            return
        estimator_kwargs["device"] = "auto"


def _forces_an_extractor(chain: tp.Any) -> bool:
    """Whether any extractor in *chain* is configured with its own ``mode="force"``."""
    import neuralset.extractors as _nse

    return any(
        name in _nse.BaseExtractor._CLASSES
        and (cfg.get("infra") or {}).get("mode") == "force"
        for name, cfg in _iter_named_configs(chain.model_dump())
    )


def forced_fanout_scoring_infra(
    infra: config.ConfigMapping | None, chain: tp.Any = None
) -> config.ConfigMapping | None:
    """The infra to score a forced, fanned-out run with; ``None`` when not needed.

    Each worker rebuilds the chain from its recipe and re-runs ``Prepare``, which
    is meant to be a cache hit.  Under ``mode="force"`` it is not: pickling resets
    each extractor ``MapInfra``'s record of what it just recomputed, so a worker
    clears the whole dataset's extraction the driver produced and computes it
    again.  So a forced run is split: the caller forces extraction once in the
    driver (the chain up to ``Prepare``), then scores a chain built from this
    infra -- every extractor and the study ``cached``, the analysis keeping the
    run's own mode.  ``mode`` is excluded from every cache uid, so both chains
    share one cache.

    "Forced" covers the run's ``mode`` and an extractor forced in its own config
    within *chain* (the split overrides it too, see :func:`_placement._inject_infra`).
    A read-only scoring overlay also requires the split for local forced runs.
    """
    if not infra or infra.get("mode") == "read-only":
        return None
    if infra.get("cluster") is None and infra.get("scoring_mode") != "read-only":
        return None
    run_forced = infra.get("mode") == "force"
    if not run_forced and not (chain is not None and _forces_an_extractor(chain)):
        return None
    return {
        **infra,
        "mode": "cached",
        "scoring_mode": infra.get("scoring_mode", infra.get("mode", "cached")),
    }


def _build_study_config(
    study_name: str,
    study_folder: Path,
    cache_dir: Path | None,
    query: str | None,
    infra: config.ConfigMapping | None,
) -> tuple[config.ConfigMapping, config.ConfigMapping | None]:
    """Build the shared ``study`` sub-config and return it with the effective infra.

    When *cache_dir* is set, only the per-timeline body (``study.timelines``)
    gets a cache-backed backend -- the ``Study`` step itself is left
    without its own ``infra``. Deliberately: ``Study`` is a ``Scatter``, and
    caching *its own* gathered (all-timelines) output as well would let a
    cache hit on that outer entry short-circuit ``Scatter._run_items`` and
    skip dispatching to ``timelines`` entirely. Any timeline that was never
    individually cached (e.g. it was only ever validated at a tier whose
    query excluded it) would then stay permanently missing from the
    per-timeline cache even though ``Study.run()`` keeps "succeeding" --
    which breaks the events browser, since it reads each timeline's parquet
    straight from that per-timeline cache (see ``_timeline_cache.events_url_map``).
    Leaving ``Study.infra`` unset means every ``run()`` always dispatches
    through the branches: a cheap cache-hit check for each already-loaded
    timeline, a real load (+ cache write) only for missing ones -- so the
    per-timeline cache is always self-consistent with no separate aggregate
    layer that can fall out of sync with it.

    That body dispatches over a ``ProcessPool`` (capped by
    :func:`_placement._timeline_workers`): timelines load independently, one recording
    each, so a ``Cached`` body's strictly-sequential loop is what makes a cold
    run take hours on a study with hundreds of them. A cold load of at least
    ``NEURALREPORT_TIMELINES_SLURM_MIN`` missing timelines goes to SLURM instead
    (:func:`_placement._timelines_cluster`). The choice is invisible to
    every cache: ``Backend._exclude_from_cls_uid`` returns ``["."]``, so the
    backend is excluded from all uids and the per-timeline entries, the
    gathered events and every downstream step keep the exact same folders.

    A ``mode`` in *infra* (from ``--mode``: ``cached`` / ``retry`` / ``force``
    / ``read-only``) is applied to the per-timeline cache and propagated to
    the downstream extractor caches. The returned infra is a fresh dict in
    that case (so callers must use the value returned, not the one passed in).
    """
    study_config: config.ConfigMapping = {
        "name": study_name,
        "path": str(study_folder),
    }
    if query is not None:
        study_config["query"] = query
    if cache_dir is not None:
        infra = dict(infra) if infra is not None else {}
        infra.setdefault("folder", str(cache_dir))
        mode = infra.get("mode")
        timelines_infra: config.ConfigMapping = {
            "backend": "ProcessPool",
            "folder": str(cache_dir),
            "max_jobs": _placement._timeline_workers(),
        }
        if mode is not None:
            timelines_infra["mode"] = mode
            infra["mode"] = mode  # propagate to neuro/extractor caches
        study_config["timelines"] = {"infra": timelines_infra}
        if _placement._timelines_cluster(study_config, mode) == "slurm":
            timelines_infra["backend"] = "Slurm"
            timelines_infra.update(_placement._TIMELINES_SLURM_RESOURCES)
            placement = _placement.resolve_slurm_placement(infra, gpu=False)
            for src, dst in (
                ("slurm_partition", "partition"),
                ("slurm_qos", "qos"),
                ("slurm_account", "account"),
            ):
                if placement.get(src):
                    timelines_infra[dst] = placement[src]
        if infra.get("max_jobs") is not None:
            timelines_infra["max_jobs"] = min(
                timelines_infra["max_jobs"], infra["max_jobs"]
            )
    return study_config, infra


def make_study(
    study_name: str,
    study_folder: Path,
    cache_dir: Path | None,
    *,
    query: str | None = None,
    mode: str | None = None,
) -> ns.Study:
    """The ``Study`` a validation builds, reading and writing its timeline cache.

    For callers that need to populate the per-timeline entries ``neural_report``
    reads back: same config, pooled loader, and cache IDs. ``mode`` (``cached`` /
    ``retry`` / ``force`` / ``read-only``) applies to that per-timeline cache.
    """
    import neuralset as ns

    study_config, _ = _build_study_config(
        study_name,
        Path(study_folder),
        cache_dir,
        query,
        {"mode": mode} if mode is not None else None,
    )
    return ns.Study.model_validate(study_config)


def _build_events_transforms(validation: config.StudyValidation) -> list[ns.Step]:
    """Resolve ``validation.events_transforms`` into neuralset ``Step`` instances.

    Each entry is a ``{"name": ..., ...}`` dict naming a
    :class:`~neuralset.EventsTransform` subclass (e.g. ``ChunkEvents``); the
    ``name`` discriminator lets neuralset's :class:`~neuralset.Step` union pick
    the class.  Returned instances are inserted right after the ``Study`` step
    (i.e. before segmentation) so they operate on the raw events dataframe.
    Returns an empty list when no transforms are configured.
    """
    if not validation.events_transforms:
        return []
    import neuralset as ns

    from . import (
        transforms,  # noqa: F401  registers DescriptionToWord in the Step registry
    )

    return [ns.Step.model_validate(dict(cfg)) for cfg in validation.events_transforms]


class _NeuroExtractorWithInfo:
    """Adapter adding :meth:`get_info` to any ``MneRaw``-based extractor.

    Wraps a :class:`~neuralset.extractors.BaseExtractor` and proxies all
    attribute access to the underlying extractor, adding one public method
    that retrieves :class:`mne.Info` from the first cached
    :class:`~neuralset.extractors.neuro.MneTimedArray`.

    .. note::

        TODO(neuralset): remove once ``MneRaw`` exposes a public
        ``get_info() -> mne.Info`` method (requires ``prepare()`` to have
        been called first).
    """

    def __init__(self, extractor: BaseExtractor) -> None:
        self._extractor = extractor

    def __getattr__(self, name: str) -> tp.Any:
        # Transparent proxy: the wrapped extractor's attributes are untyped
        # (neuralset ships no stubs), so this genuinely returns ``Any``.
        return getattr(self._extractor, name)

    def get_info(self, events: pd.DataFrame) -> mne.Info:
        """Return :class:`mne.Info` from the first cached ``MneTimedArray``.

        This is a cache-hit call after :meth:`~neuralset.extractors.BaseExtractor.prepare`
        has been called — no raw files are re-read.

        Parameters
        ----------
        events : pd.DataFrame
            Events DataFrame used to locate the first neuro event.
        """
        neuro_events = self._extractor._event_types_helper.extract(events)
        if not neuro_events:
            raise ValueError("No neuro events found in events DataFrame.")
        mta = next(iter(self._extractor._get_data([neuro_events[0]])))
        return mta.to_info()


def _build_neuro_extractor(
    validation: config.StudyValidation,
    cache_dir: Path | None = None,
    infra: config.ConfigMapping | None = None,
) -> _NeuroExtractorWithInfo:
    """Construct a :class:`_NeuroExtractorWithInfo` from a validation config.

    Mirrors the neuro-dict construction in :func:`_build_sliding_window` so the
    evoked section reuses the same exca cache that ``SlidingWindow`` populates.

    Parameters
    ----------
    validation : StudyValidation
        Parent validation config holding the ``[neuro]`` extractor config.
    cache_dir : Path or None
        Shared root folder for all exca caches.  When provided, the extractor's
        ``infra.folder`` is set to this path, matching the SlidingWindow cache
        location so previously computed timeline arrays are reused automatically.
    infra : dict or None
        Override infrastructure config (cluster, slurm_partition, etc.).
    """
    import neuralset as ns

    neuro_dict = dict(validation.neuro)
    if cache_dir is not None:
        infra = dict(infra) if infra is not None else {}
        infra.setdefault("folder", str(cache_dir))
    if infra is not None:
        _placement._inject_infra(neuro_dict, infra)
    return _NeuroExtractorWithInfo(ns.extractors.BaseExtractor.model_validate(neuro_dict))


def _build_sliding_window(
    study_name: str,
    validation: config.StudyValidation,
    step_cfg: config.DecodingConfig | config.EncodingConfig,
    mode: str,
    study_folder: Path,
    cache_dir: Path | None = None,
    query: str | None = None,
    infra: config.ConfigMapping | None = None,
) -> ns.Chain:
    """Construct a :class:`neuralset.Chain` for epoch-locked decoding or encoding.

    Builds a ``Study → Segmenter → Prepare → ScatterDataset(Analysis(SlidingWindow))``
    chain using :mod:`neuralreport._analysis`.  Produces an
    ``xr.DataArray`` (subject × split × time × …); :func:`plots._to_time_df`
    normalises the ``"time"`` dimension name on the way to the plotting layer.

    Parameters
    ----------
    study_name : str
        Registered study name (e.g. ``"Grootswagers2022Human"``).
    validation : StudyValidation
        Parent validation config holding shared top-level defaults.
    step_cfg : DecodingConfig or EncodingConfig
        Step-specific config.  Each dict field (``extractor``, ``model``,
        ``cv``, ``scoring``) overrides the matching top-level default when
        non-empty; empty dicts fall back to the top-level value.
    mode : str
        ``"decod"`` (decoding, neuro → features) or ``"encod"`` (encoding,
        features → neuro).  Controls which side of the segmenter is the 3-D
        time-resolved array so :meth:`~neuralreport._analysis.estimators._SegmentEstimator._orient`
        picks the correct direction automatically.  When ``mode="encod"``,
        ``scoring["mean"]`` is forced to ``False`` so results are per-channel.
    study_folder : Path
        Root folder containing the study data.
    cache_dir : Path or None
        Shared root folder for all exca caches.
    query : str or None
        Optional pandas query applied to the study before timeline loading.
    infra : dict or None
        Override infrastructure config (cluster, slurm_partition, etc.).
    """
    import neuralset as ns
    from neuralreport._analysis import Analysis, Prepare, ScatterDataset
    from neuralreport._analysis.estimators import SlidingWindow as ChainSlidingWindow

    study_config, infra = _build_study_config(
        study_name, study_folder, cache_dir, query, infra
    )

    # Step-level dicts override top-level defaults when non-empty.
    extractor_dict = dict(step_cfg.extractor or validation.extractor)
    neuro_dict = dict(validation.neuro)
    if infra is not None:
        for d in (neuro_dict, extractor_dict):
            _placement._inject_infra(d, infra)

    model_dict = dict(step_cfg.model or validation.model)
    scoring_dict = dict(step_cfg.scoring or validation.scoring)
    cv_dict = dict(step_cfg.cv or validation.cv)

    # Strip report-only metadata keys before passing to the estimator.
    for k in _SCORING_METADATA_KEYS:
        scoring_dict.pop(k, None)

    # For encoding (mode="encod"), force mean=False so scores are per-channel:
    # (n_subjects, n_train_times, n_channels, n_splits).
    if mode == "encod":
        scoring_dict["mean"] = False

    # Swap x/y so _SegmentEstimator._orient auto-detects the right direction:
    #   decod: x=neuro(3-D time-resolved) → predict y=extractor(2-D static)
    #   encod: x=extractor(2-D static) → predict y=neuro(3-D time-resolved)
    if mode == "decod":
        extractors_xy: config.ConfigMapping = {"x": neuro_dict, "y": extractor_dict}
    else:
        extractors_xy = {"x": extractor_dict, "y": neuro_dict}

    segmenter = ns.Segmenter(
        trigger_query=f'type=="{validation.event_type}"',
        start=validation.start,
        duration=validation.stop - validation.start,
        drop_incomplete=True,
        extractors=extractors_xy,
    )

    # Build the estimator.
    estimator_kwargs: config.ConfigMapping = {
        "model": model_dict,
        "scoring": scoring_dict,
    }
    if step_cfg.train_query is not None:
        estimator_kwargs["train_query"] = step_cfg.train_query
    if step_cfg.test_query:
        estimator_kwargs["test_query"] = list(step_cfg.test_query)

    # Build the splitter kwargs (Analysis defaults to Cv() when omitted).
    splitter_kwargs = dict(cv_dict)
    if splitter_kwargs:
        # Ensure the name discriminator is present so pydantic can coerce the dict.
        splitter_kwargs.setdefault("name", "Cv")

    # Decoding-only temporal decimation: decode on every k-th epoch sample
    # (SlidingWindow ``train_slice``) to cut the per-timepoint fit count.
    # Encoding takes the single-fit "fast encoding" path and SlidingWindow
    # forbids a non-trivial train_slice in encod mode, so this is decod-only.
    decim = int(getattr(step_cfg, "time_decimation", 1) or 1)
    if mode == "decod" and decim > 1:
        estimator_kwargs["train_slice"] = [None, None, decim]

    estimator = ChainSlidingWindow(**estimator_kwargs)
    analysis_infra = _placement._make_analysis_infra(
        infra, wants_gpu=_estimator_wants_gpu(estimator)
    )

    analysis_kwargs: config.ConfigMapping = {
        "estimator": estimator,
    }
    if splitter_kwargs:
        analysis_kwargs["splitter"] = splitter_kwargs
    if analysis_infra:
        analysis_kwargs["infra"] = analysis_infra

    # ScatterDataset.infra only caches the gathered (all-subjects) DataArray so a
    # second call is a cache hit; the fan-out rides on the body (see
    # :func:`_placement._scatter_cache_infra`).
    scatter_kwargs: config.ConfigMapping = {
        "over": "subject",
        "body": Analysis(**analysis_kwargs),
    }
    scatter_infra = _placement._scatter_cache_infra(
        analysis_infra, run_mode=infra.get("mode") if infra is not None else None
    )
    if scatter_infra:
        scatter_kwargs["infra"] = scatter_infra
    # When per-subject results don't depend on cohort membership, drop the study
    # ``query`` from the per-subject cache keys so a subject scored under one tier
    # (e.g. ``tier.light``'s subset) is reused under another (``tier.full``).
    if _is_cohort_independent(validation, step_cfg, mode=mode):
        scatter_kwargs["inherit_upstream_branch_excludes"] = True

    return ns.Chain(
        steps=[
            ns.Study.model_validate(study_config),
            *_build_events_transforms(validation),
            segmenter,
            Prepare(),
            ScatterDataset(**scatter_kwargs),
        ]
    )


def _build_continuous_chain(
    study_name: str,
    validation: config.StudyValidation,
    step_cfg: config.EncodingConfig | config.DecodingConfig,
    mode: str,
    study_folder: Path,
    estimator: ContinuousEstimator,
    cache_dir: Path | None = None,
    query: str | None = None,
    infra: config.ConfigMapping | None = None,
) -> ns.Chain:
    """Assemble a continuous ``Study → Segmenter(duration=None) → … → Analysis`` chain.

    Shared scaffolding for the two continuous estimators (:class:`ChainTrf`,
    :class:`ChainStepwiseMapper`).  Both place stimulus features into a
    continuous feature stream (per ``step_cfg.aggregation``) running at the
    neuro sampling rate. fMRI heard audio validates selected recording/sample
    grids and defaults to recording holdouts; other routes keep filepath groups.

    The estimator is built by the caller (it carries the method-specific window
    / lags) and passed in fully constructed; this helper wires the x/y
    orientation (``mode``), the shared segmenter, CV, and infra.
    """
    import neuralset as ns
    from neuralreport._analysis import Analysis, Prepare, ScatterDataset
    from neuralreport._analysis.estimators import StepwiseMapper as ChainStepwiseMapper

    study_config, infra = _build_study_config(
        study_name, study_folder, cache_dir, query, infra
    )

    neuro_dict = dict(validation.neuro)
    extractor_dict = dict(step_cfg.extractor or validation.extractor)
    # Aggregation precedence, made explicit so nothing is silently clobbered: an
    # ``aggregation`` set on the (feature) extractor config wins, and the
    # step-level ``DecodingConfig/EncodingConfig.aggregation`` is the fallback for
    # configs that do not put it on the extractor.  ``step_cfg.aggregation`` is
    # consumed *only* here, so the two are just different spellings of the same
    # neuralset extractor field; if a config sets both and they disagree that is
    # an authoring error -- raise it rather than resolve it by silent precedence.
    step_set_aggregation = "aggregation" in step_cfg.model_fields_set
    extractor_aggregation = extractor_dict.get("aggregation")
    if (
        step_set_aggregation
        and extractor_aggregation is not None
        and extractor_aggregation != step_cfg.aggregation
    ):
        raise ValueError(
            f"Conflicting aggregation for {mode!r} on {study_name}: the extractor "
            f"config sets {extractor_aggregation!r} but the step config sets "
            f"{step_cfg.aggregation!r}. These configure the same neuralset "
            "extractor field, so set it in exactly one place."
        )
    extractor_dict.setdefault("aggregation", step_cfg.aggregation)
    if "frequency" in neuro_dict:
        extractor_dict.setdefault("frequency", neuro_dict["frequency"])
    if infra is not None:
        for d in (neuro_dict, extractor_dict):
            _placement._inject_infra(d, infra)

    cv_dict = dict(step_cfg.cv or validation.cv)
    cv_dict.setdefault("name", "Cv")
    # Group by recording so autocorrelated segments of one file cannot straddle
    # the split.  ``Cv`` only: every splitter forbids extra fields, and neither
    # alternative wants these keys.  ``PresetSplit`` takes a dataset-designated
    # split that needs no grouping, and ``SingleSplit.group`` is a *stratify*
    # column -- passing ``filepath`` there would spread each recording across
    # both sides, the opposite of the guard.
    if "group" not in cv_dict and cv_dict["name"] == "Cv":
        cv_dict["group"] = (
            "nr_recording"
            if isinstance(estimator, ChainStepwiseMapper)
            and estimator.response_direction is not None
            else "filepath"
        )
        cv_dict["shuffle"] = False

    # Continuous encoding (features → brain): x=features(2-D), y=neuro.
    # Continuous decoding (brain → features): x=neuro, y=features(2-D).
    if mode == "encod":
        extractors_xy: config.ConfigMapping = {"x": extractor_dict, "y": neuro_dict}
    else:
        extractors_xy = {"x": neuro_dict, "y": extractor_dict}
    from neuralreport._analysis.continuous import _FmriAudioSegmenter

    segmenter_cls = (
        _FmriAudioSegmenter
        if isinstance(estimator, ChainStepwiseMapper)
        and estimator.response_direction is not None
        else ns.Segmenter
    )
    segmenter_kwargs: config.ConfigMapping = (
        {"neuro_key": "y" if mode == "encod" else "x"}
        if segmenter_cls is _FmriAudioSegmenter
        else {}
    )
    segmenter = segmenter_cls(
        **segmenter_kwargs,
        trigger_query=f'type=="{validation.event_type}"',
        start=0.0,
        duration=None,  # continuous segments (variable-duration, no fixed epoch)
        drop_incomplete=True,
        extractors=extractors_xy,
    )

    analysis_infra = _placement._make_analysis_infra(
        infra, wants_gpu=_estimator_wants_gpu(estimator)
    )
    analysis_kwargs: config.ConfigMapping = {
        "estimator": estimator,
        "splitter": cv_dict,
    }
    if analysis_infra:
        analysis_kwargs["infra"] = analysis_infra

    scatter_kwargs: config.ConfigMapping = {
        "over": "subject",
        "body": Analysis(**analysis_kwargs),
    }
    scatter_infra = _placement._scatter_cache_infra(
        analysis_infra, run_mode=infra.get("mode") if infra is not None else None
    )
    if scatter_infra:
        scatter_kwargs["infra"] = scatter_infra
    if _is_cohort_independent(validation, step_cfg, mode=mode):
        scatter_kwargs["inherit_upstream_branch_excludes"] = True

    return ns.Chain(
        steps=[
            ns.Study.model_validate(study_config),
            *_build_events_transforms(validation),
            segmenter,
            Prepare(),
            ScatterDataset(**scatter_kwargs),
        ]
    )


def _continuous_scoring(
    step_cfg: config.EncodingConfig | config.DecodingConfig,
    validation: config.StudyValidation,
    *,
    per_channel: bool,
) -> config.ConfigMapping:
    """Resolve the effective scoring dict for a continuous estimator.

    Strips report-only metadata keys and, for encoding (``per_channel=True``),
    forces ``mean=False`` so scores stay per-channel / per-vertex (needed for
    the topomap / surface grand average).
    """
    scoring = dict(step_cfg.scoring or validation.scoring)
    for k in _SCORING_METADATA_KEYS:
        scoring.pop(k, None)
    if per_channel:
        scoring["mean"] = False
    return scoring


def _build_trf_scoring(
    study_name: str,
    validation: config.StudyValidation,
    step_cfg: config.EncodingConfig,
    study_folder: Path,
    cache_dir: Path | None = None,
    query: str | None = None,
    infra: config.ConfigMapping | None = None,
) -> ns.Chain:
    """Construct a :class:`neuralset.Chain` for continuous TRF (encoding) analysis.

    Builds a ``Study → Segmenter(duration=None) → Prepare → ScatterDataset(Analysis(Trf))``
    chain using :mod:`neuralreport._analysis`.  A TRF is inherently an encoding model
    (features → brain), so it always runs in encoding mode.  The lag window
    (``tmin`` / ``tmax``) and feature ``aggregation`` come from the
    :class:`EncodingConfig` (``method="trf"``); neuro / extractor / model / cv /
    scoring fall back to the parent :class:`StudyValidation` defaults. With a
    nonzero sampled delay, a train or test selection cannot span multiple segments.
    """
    from neuralreport._analysis.estimators import Trf as ChainTrf

    estimator_kwargs: config.ConfigMapping = {
        "tmin": step_cfg.tmin,
        "tmax": step_cfg.tmax,
        "scoring": _continuous_scoring(step_cfg, validation, per_channel=True),
        "train_query": step_cfg.train_query,
        "test_query": list(step_cfg.test_query) if step_cfg.test_query else None,
    }
    if step_cfg.model or validation.model:
        estimator_kwargs["model"] = dict(step_cfg.model or validation.model)
    _use_job_gpu(estimator_kwargs, infra, scale_x=False)
    return _build_continuous_chain(
        study_name,
        validation,
        step_cfg,
        "encod",
        study_folder,
        ChainTrf(**estimator_kwargs),
        cache_dir=cache_dir,
        query=query,
        infra=infra,
    )


def _build_stepwise_mapper(
    study_name: str,
    validation: config.StudyValidation,
    step_cfg: config.EncodingConfig | config.DecodingConfig,
    mode: str,
    study_folder: Path,
    cache_dir: Path | None = None,
    query: str | None = None,
    infra: config.ConfigMapping | None = None,
) -> ns.Chain:
    """Construct a :class:`neuralset.Chain` for continuous lag-scanning analysis.

    Builds a ``Study → Segmenter(duration=None) → Prepare → ScatterDataset(Analysis(StepwiseMapper))``
    chain using :mod:`neuralreport._analysis`.  The :class:`StepwiseMapper` fits one
    independent linear map per lag (the marginal counterpart of the joint TRF),
    emitting a ``lag`` axis the report renders as a time-resolved curve.  Works
    in both ``mode="encod"`` (features → brain, per-channel) and ``mode="decod"``
    (brain → features).  The scanned ``lags`` come from the step config (empty
    falls back to the estimator's default window).
    """
    from neuralreport._analysis.estimators import StepwiseMapper as ChainStepwiseMapper

    estimator_kwargs: config.ConfigMapping = {
        "scoring": _continuous_scoring(step_cfg, validation, per_channel=mode == "encod"),
    }
    if step_cfg.model or validation.model:
        estimator_kwargs["model"] = dict(step_cfg.model or validation.model)
    if step_cfg.lags:
        estimator_kwargs["lags"] = list(step_cfg.lags)
    if (
        validation.event_type == "Audio"
        and validation.neuro.get("name") == "FmriExtractor"
    ):
        estimator_kwargs["response_direction"] = 1 if mode == "encod" else -1
        estimator_kwargs["response_offset"] = validation.neuro.get("offset", 0.0)
        if not step_cfg.lags:
            estimator_kwargs["lag_window"] = (validation.start, validation.stop)
    if step_cfg.train_query is not None:
        estimator_kwargs["train_query"] = step_cfg.train_query
    if step_cfg.test_query:
        estimator_kwargs["test_query"] = list(step_cfg.test_query)
    _use_job_gpu(estimator_kwargs, infra, scale_x=True)
    return _build_continuous_chain(
        study_name,
        validation,
        step_cfg,
        mode,
        study_folder,
        ChainStepwiseMapper(**estimator_kwargs),
        cache_dir=cache_dir,
        query=query,
        infra=infra,
    )


def _build_decoding(
    study_name: str,
    validation: config.StudyValidation,
    study_folder: Path,
    cache_dir: Path | None = None,
    query: str | None = None,
    infra: config.ConfigMapping | None = None,
) -> ns.Chain:
    """Dispatch the decoding step to its engine per ``DecodingConfig.method``.

    ``"stepwise_ridge"`` → epoch-locked :func:`_build_sliding_window`;
    ``"stepwise_mapper"`` → continuous :func:`_build_stepwise_mapper`.
    """
    step_cfg = validation.decoding
    assert step_cfg is not None, "decoding config must be set"
    if step_cfg.method == "stepwise_mapper":
        return _build_stepwise_mapper(
            study_name,
            validation,
            step_cfg,
            "decod",
            study_folder,
            cache_dir,
            query,
            infra,
        )
    return _build_sliding_window(
        study_name, validation, step_cfg, "decod", study_folder, cache_dir, query, infra
    )


def _build_encoding(
    study_name: str,
    validation: config.StudyValidation,
    study_folder: Path,
    cache_dir: Path | None = None,
    query: str | None = None,
    infra: config.ConfigMapping | None = None,
) -> ns.Chain:
    """Dispatch the encoding step to its engine per ``EncodingConfig.method``.

    ``"stepwise_ridge"`` → epoch-locked :func:`_build_sliding_window`;
    ``"stepwise_mapper"`` → continuous :func:`_build_stepwise_mapper`;
    ``"trf"`` → continuous :func:`_build_trf_scoring`.
    """
    step_cfg = validation.encoding
    assert step_cfg is not None, "encoding config must be set"
    if step_cfg.exclude:
        # Encoding-only exclusion (e.g. a montage/channel-count outlier
        # cohort): negate and AND-combine so decoding/events keep the
        # unrestricted query while only this chain drops the excluded rows.
        query = config._and_queries(query, f"not ({step_cfg.exclude})")
    if step_cfg.method == "stepwise_mapper":
        return _build_stepwise_mapper(
            study_name,
            validation,
            step_cfg,
            "encod",
            study_folder,
            cache_dir,
            query,
            infra,
        )
    if step_cfg.method == "trf":
        return _build_trf_scoring(
            study_name, validation, step_cfg, study_folder, cache_dir, query, infra
        )
    return _build_sliding_window(
        study_name, validation, step_cfg, "encod", study_folder, cache_dir, query, infra
    )
