# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pydantic config models for study validations."""

from __future__ import annotations

import logging
import tomllib
import typing as tp
from pathlib import Path

import pydantic

if tp.TYPE_CHECKING:
    from neuralset.events import study

logger = logging.getLogger(__name__)

# An arbitrary neuralset / exca config payload.
#
# The step sections (``neuro`` / ``extractor`` / ``model`` / ``cv`` / ``scoring``
# / ``infra`` / ``events_transforms`` entries) are passed verbatim to third-party
# constructors keyed by a ``name`` discriminator; their inner schema is owned and
# validated by those libraries, so the value type stays open (``Any``) here while
# the mapping itself is a single, named, documented shape.
ConfigMapping: tp.TypeAlias = dict[str, tp.Any]


class FmriParcellation(pydantic.BaseModel):
    """Atlas whose parcels are the columns of an unprojected fMRI study's data.

    Lets the report paint per-parcel scores onto an fsaverage surface: parcel
    ``i`` (0-based data column) is the atlas label ``i + 1``.

    Attributes
    ----------
    atlas : {"schaefer_2018"}
        Parcellation family, fetched via nilearn.
    n_rois : int
        Number of parcels (e.g. ``1000``).
    yeo_networks : {7, 17}
        Yeo network variant the parcel order follows.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    atlas: tp.Literal["schaefer_2018"] = "schaefer_2018"
    n_rois: int = pydantic.Field(gt=0, le=1000, multiple_of=100)
    yeo_networks: tp.Literal[7, 17] = 7


class FmriMetaConfig(pydantic.BaseModel):
    """Optional fMRI-specific metadata displayed in the Study Information section.

    When present in a ``StudyValidation``, the report adds an fMRI Metadata
    block showing acquisition parameters.  All fields are optional; omit any
    field that is unknown or not applicable.

    Attributes
    ----------
    tr : float or None
        Repetition time in seconds (e.g. ``2.0``).
    device : str or None
        Scanner field strength label (e.g. ``"3T"``, ``"7T"``, ``"1.5T"``).
    space : str or None
        fMRI output space used as the neuro encoding target.  For surface
        data this is the fsaverage mesh name (e.g. ``"fsaverage3"``,
        ``"fsaverage5"``); for volumetric data use the template name
        (e.g. ``"MNI152NLin2009cAsym"``).  When *space* is an
        ``"fsaverage*"`` string, the report knows to render brain surface
        plots (via nilearn) rather than topomaps.
    n_vertices : int or None
        Total number of vertices or voxels in the neuro encoding dimension
        (both hemispheres combined for surface data, e.g. ``1284`` for
        fsaverage3).  Used for display only; the actual size is inferred
        from the scores array at runtime.
    raw_space : str or None
        Space of the *raw* (source) fMRI data prior to projection into the
        analysis ``space`` above, for the preprocessing summary.  Examples:
        ``"MNI152NLin2009cAsym"`` (volumetric template), ``"fsaverage"``
        (FreeSurfer surface), ``"CIFTI grayordinates"`` (HCP), or
        ``"native"``.  When omitted, the report falls back to the ``[neuro]``
        extractor's ``from_space``.
    fmriprep : bool or str or None
        Whether the data were preprocessed with `fMRIPrep
        <https://fmriprep.org>`_.  Use ``True``/``False`` for a plain
        yes/no, or a version string (e.g. ``"23.1.4"``) to record the
        fMRIPrep release.  When ``None`` the report infers a "yes" from
        *fmriprep_desc* if that is set, otherwise reports it as unspecified.
    fmriprep_desc : str or None
        ``desc-*`` label from the fmriprep derivative filename
        (e.g. ``"preproc"``) for documentation purposes.
    network_atlas : {"yeo17", "cabnp"} or None
        Functional-network parcellation for the *optional* encoding "network
        breakdown" figure (per-network score bars + matching-colour surface
        map).  ``None`` (default) **omits** the network-breakdown section
        entirely — it is opt-in, since the per-network interpretation is still
        exploratory.  Set to ``"cabnp"`` (twelve Cole-Anticevic / CAB-NP,
        Ji et al. 2019 networks) or ``"yeo17"`` (seventeen Yeo-2011 networks)
        to include it, either here in the config or via the ``--network-atlas``
        CLI flag. First use of CAB-NP fetches the atlas inputs and caches labels
        for the report's mesh locally; if the labels cannot be retrieved, the
        renderer falls back to Yeo-17.
    parcellation : FmriParcellation or None
        For unprojected data whose columns are atlas parcels: the atlas, so the
        encoding map is drawn by painting each parcel's score onto a surface.
        ``None`` (default) leaves unprojected data without a surface map.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    tr: float | None = None
    device: str | None = None
    space: str | None = None
    n_vertices: int | None = None
    raw_space: str | None = None
    fmriprep: bool | str | None = None
    fmriprep_desc: str | None = None
    network_atlas: tp.Literal["yeo17", "cabnp"] | None = None
    parcellation: FmriParcellation | None = None


class ConnectivityConfig(pydantic.BaseModel):
    """Config for resting-state or event-free connectivity analysis.

    When attached to a :class:`StudyValidation` via its ``connectivity``
    field, the runner computes a Pearson correlation matrix between
    vertices (fMRI) or sensors (EEG/MEG) over the full recording for
    each subject, and optionally predicts a subject-level target from the
    vectorised connectivity features.

    For fMRI the grand-average matrix is rendered as a standalone plot
    with vertices grouped by functional network.  This supports a visual
    sanity check: a plausible matrix shows a block-diagonal structure —
    higher within-network correlations (bright diagonal blocks) than
    between-network correlations (dimmer off-diagonal entries) — which
    indicates the recovered signal reproduces the canonical resting-state
    network organisation reported in the literature.  For EEG/MEG no
    standalone matrix plot is produced — without an a-priori network
    ordering the matrix is hard to interpret — so EEG/MEG connectivity is
    used only as features for the optional subject-level prediction.

    The per-subject timeseries are loaded through the validation's
    ``[neuro]`` extractor, so the connectivity matrix is built on the same
    preprocessed representation (fsaverage surface vertices / filtered
    sensors) as the decoding/encoding steps — no separate event-type or
    modality setting is needed here.

    Attributes
    ----------
    atlas : {"yeo_2011", "schaefer_2018", "cabnp"}
        Network parcellation used to group fMRI vertices in the standalone
        matrix.  ``"yeo_2011"`` (default, **recommended**) projects the Yeo
        atlas onto the fsaverage surface via
        :func:`nilearn.surface.vol_to_surf`; with ``n_networks=7`` it gives
        the canonical, easy-to-read 7-block view.  ``"schaefer_2018"`` uses
        the Schaefer 100-parcel atlas (finer, more blocks) with Yeo
        7-network assignments per parcel.  ``"cabnp"`` uses the twelve
        Cole-Anticevic (CAB-NP; Ji et al. 2019) networks, generated and cached
        on first use of each mesh. Falls back to hemisphere order if labels
        cannot be obtained.
    n_networks : int
        Number of Yeo networks (``7`` recommended, or ``17`` for a finer
        split).  Ignored when ``atlas="schaefer_2018"``.
    target_field : str or None
        Column name in the events DataFrame that holds a subject-level
        target value (e.g. ``"diagnosis"``, ``"iq_score"``).  When set,
        the upper-triangle of each subject's connectivity matrix is
        vectorised and used as features to predict this target via
        cross-validated scikit-learn models.  Requires at least 3
        subjects with non-null target values.
    target_type : {"categorical", "continuous"} or None
        Selects the prediction model when *target_field* is set.

        * ``"categorical"`` — ``LogisticRegressionCV`` (reports balanced
          accuracy, suitable for diagnosis / sleep stage / etc.).
        * ``"continuous"`` — ``RidgeCV`` (maximises R², suitable for
          questionnaire scores, age, etc.).
    matrix_kind : {"correlation", "covariance"} or None
        Connectivity estimator used to build the per-subject matrices.
        ``None`` (default) auto-selects by modality: ``"covariance"`` for
        EEG/MEG (preserves channel-power information for subject-level
        prediction) and ``"correlation"`` for fMRI (bounded ``[-1, 1]``,
        required by the network-organised grand-average matrix plot).
        Set explicitly to override the modality default.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    atlas: tp.Literal["yeo_2011", "schaefer_2018", "cabnp"] = "yeo_2011"
    n_networks: int = 7
    target_field: str | None = None
    target_type: tp.Literal["categorical", "continuous"] | None = None
    matrix_kind: tp.Literal["correlation", "covariance"] | None = None


class DecodingConfig(pydantic.BaseModel):
    """Config for an optional decoding (neuro → features) analysis step.

    When attached to a :class:`StudyValidation` via its ``decoding`` field, the
    ``method`` discriminator selects the analysis engine:

    * ``"stepwise_ridge"`` (default) — epoch-locked, time-resolved decoding via
      the :class:`neuralreport._analysis.estimators.SlidingWindow` (one fit per epoch
      sample, scored on a ``time`` axis).  Uses the epoch window
      ``[StudyValidation.start, StudyValidation.stop]``.
    * ``"stepwise_mapper"`` — continuous lag-scanning decoding via
      :class:`neuralreport._analysis.estimators.StepwiseMapper` (one independent fit
      per lag on the continuous recording, scored on a ``lag`` axis).  Suited to
      continuous stimulus streams (e.g. naturalistic speech / reading).

    All other fields default to empty/None, meaning the step inherits the
    corresponding top-level value from :class:`StudyValidation`.  Only
    populate a field here when it should differ from the shared default.

    Attributes
    ----------
    method : {"stepwise_ridge", "stepwise_mapper"}
        Analysis engine (see above).  ``"stepwise_ridge"`` is the epoch-locked
        default; ``"stepwise_mapper"`` runs a continuous lag scan.
    lags : list of float
        Signed design shifts in seconds scanned by ``method="stepwise_mapper"``.
        Empty uses the sampled analysis window for fMRI heard audio, otherwise
        the estimator's built-in window. The fMRI score axis reports physical
        response latency including the configured neuro offset.
    aggregation : {"sum", "mean"}
        How stimulus features are placed in the continuous feature stream for
        ``method="stepwise_mapper"`` (ignored otherwise).  ``"sum"`` places one
        feature vector at each trigger onset (standard for discrete paradigms);
        ``"mean"`` averages features that overlap a sample (e.g. simultaneous
        audio streams).  Forwarded verbatim to the neuralset extractor, so the
        value must be one of its ``aggregation`` literals.  This is the
        *fallback*: an ``aggregation`` set directly on the ``extractor`` config
        takes precedence, and if both are set they must agree (a conflict raises
        rather than being silently resolved).
    extractor : dict
        Feature extractor override (e.g. different model for decoding).
    model : dict
        Sklearn pipeline override.
    cv : dict
        Cross-validation override.
    scoring : dict
        Metric override.  Optionally include ``metric_name`` as a key inside
        this dict (e.g. ``[decoding.scoring] metric_name = "R²"``) to set the
        y-axis label for this step; falls back to ``[scoring] metric_name``
        from the top-level defaults, or ``"Score"`` if neither is set.
    train_query : str or None
        Optional pandas query to filter training events.
    test_query : tuple of str
        Optional pandas queries for test sub-scoring.
    reference_metric : float or None
        Optional published benchmark value to overlay as a horizontal line on plots.
    chance_level : float or None
        Optional chance level for classification decoding (e.g. ``0.5`` for a
        balanced binary contrast, ``1 / n_classes`` for ``BalancedAccuracy``).
        When set, the decoding plots draw a dashed chance line at this value
        instead of the default baseline at ``0`` (a 0-baseline squashes a
        classification curve that lives around chance).  Leave ``None`` for
        regression metrics such as Pearson r, where ``0`` is the right
        baseline.  For a ``LabelEncoder`` target scored with
        ``BalancedAccuracy`` the runner sets it from the classes actually
        scored (:func:`neuralreport.verdict.with_decoding_chance`).
    show_peak_table : bool
        Whether to include the "Results Summary" table of per-subject peak score
        and peak time in the summary report.  Off by default.
    time_decimation : int
        Decode on every ``time_decimation``-th epoch sample instead of all of
        them (maps to the ``SlidingWindow`` ``train_slice`` step).  Decoding
        fits one model *per timepoint*, so cost scales linearly with the number
        of samples; ``2`` (decode at ~half the neuro sampling rate) roughly
        halves decoding time while reusing the same preprocessed neuro cache.
        ``1`` (default) decodes every sample.  Only affects decoding — encoding
        uses the single-fit "fast encoding" path and evoked is unaffected.
        Note: decimating an already band-limited signal lowers the effective
        Nyquist, so keep ``frequency / time_decimation`` above twice the neuro
        bandpass upper edge to avoid aliasing the retained band.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    method: tp.Literal["stepwise_ridge", "stepwise_mapper"] = "stepwise_ridge"
    lags: list[float] = []
    aggregation: str = "sum"
    extractor: ConfigMapping = {}
    model: ConfigMapping = {}
    cv: ConfigMapping = {}
    scoring: ConfigMapping = {}
    train_query: str | None = None
    test_query: tuple[str, ...] = ()
    reference_metric: float | None = None
    chance_level: float | None = None
    show_peak_table: bool = False
    time_decimation: int = pydantic.Field(default=1, ge=1)


class EncodingConfig(pydantic.BaseModel):
    """Config for an optional encoding (features → neuro) analysis step.

    When attached to a :class:`StudyValidation` via its ``encoding`` field, the
    ``method`` discriminator selects the analysis engine (all force
    ``mean=False`` so scores are per-channel / per-vertex):

    * ``"stepwise_ridge"`` (default) — epoch-locked, time-resolved encoding via
      the :class:`neuralreport._analysis.estimators.SlidingWindow`.  Uses the epoch
      window ``[StudyValidation.start, StudyValidation.stop]``.
    * ``"stepwise_mapper"`` — continuous lag-scanning encoding via
      :class:`neuralreport._analysis.estimators.StepwiseMapper` (one independent fit
      per lag, scored on a ``lag`` axis).  The marginal (per-lag) counterpart of
      the joint TRF, suited to continuous stimulus streams.
    * ``"trf"`` — continuous joint Temporal Response Function via
      :class:`neuralreport._analysis.estimators.Trf` (a single multi-lag receptive
      field over ``[tmin, tmax]``).

    All other fields default to empty/None, meaning the step inherits the
    corresponding top-level value from :class:`StudyValidation`.

    Attributes
    ----------
    method : {"stepwise_ridge", "stepwise_mapper", "trf"}
        Analysis engine (see above).
    lags : list of float
        Signed design shifts in seconds scanned by ``method="stepwise_mapper"``.
        Empty uses the sampled analysis window for fMRI heard audio, otherwise
        the estimator's built-in window. The fMRI score axis reports physical
        response latency including the configured neuro offset.
    aggregation : {"sum", "mean"}
        How stimulus features are placed in the continuous feature stream for
        the continuous methods (``"stepwise_mapper"`` / ``"trf"``); ignored for
        ``"stepwise_ridge"``.  ``"sum"`` places one feature vector at each
        trigger onset (standard for discrete image/word paradigms); ``"mean"``
        averages features that overlap a sample.  Forwarded verbatim to the
        neuralset extractor, so the value must be one of its ``aggregation``
        literals.  This is the *fallback*: an ``aggregation`` set directly on
        the ``extractor`` config takes precedence, and if both are set they must
        agree (a conflict raises rather than being silently resolved).
    tmin : float
        Earliest lag in seconds for ``method="trf"`` (ignored otherwise).
    tmax : float
        Latest lag in seconds for ``method="trf"`` (ignored otherwise).
    extractor : dict
        Feature extractor override.
    model : dict
        Sklearn pipeline override.
    cv : dict
        Cross-validation override.
    scoring : dict
        Metric override (``mean`` is always forced to ``False``).  Optionally
        include ``metric_name`` as a key inside this dict to set the y-axis
        label for this step; falls back to ``[scoring] metric_name`` from
        the top-level defaults, or ``"Score"`` if neither is set.
    train_query : str or None
        Optional pandas query to filter training events.
    test_query : tuple of str
        Optional pandas queries for test sub-scoring.
    reference_metric : float or None
        Optional published benchmark value to overlay as a horizontal line on plots.
    exclude : str or None
        Pandas query (on the study's events, e.g. ``"subject in ['49', '50']"``)
        selecting timelines/subjects to drop from *this encoding step only*.
        Its negation is AND-combined with the study-level / tier / CLI query
        before the encoding chain is built, so decoding and the events browser
        are unaffected. Use this to work around cohort heterogeneity that
        breaks the per-channel ``gather()`` concat -- e.g. a subset of subjects
        recorded on a different channel count/montage (encoding's ``dim`` axis
        is the channel count, so subjects can't be concatenated across
        different montages; see ``neuralreport._analysis.analysis.ScatterDataset.gather``
        and the scratch proposal for a montage-group-aware ``gather()``).
        ``None`` (default) excludes nothing.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    method: tp.Literal["stepwise_ridge", "stepwise_mapper", "trf"] = "stepwise_ridge"
    lags: list[float] = []
    aggregation: str = "sum"
    tmin: float = -0.2
    tmax: float = 0.5
    extractor: ConfigMapping = {}
    model: ConfigMapping = {}
    cv: ConfigMapping = {}
    scoring: ConfigMapping = {}
    train_query: str | None = None
    test_query: tuple[str, ...] = ()
    reference_metric: float | None = None
    exclude: str | None = None


class EvokedConfig(pydantic.BaseModel):
    """Config enabling the evoked (ERP/ERF) section of the report.

    Named ``Evoked`` rather than ``ERP`` because it applies to both
    EEG (ERP) and MEG (ERF) recordings.  The correct label is determined
    at runtime by :func:`~neuralfetch.utils.validation.evoked._evoked_kind_label`
    based on channel type.

    When ``None`` in :class:`StudyValidation`, the evoked section is skipped
    entirely.  An empty ``[evoked]`` TOML section enables it with defaults.

    Preprocessing (filter, resample frequency, channel picks, etc.) is taken
    entirely from the top-level ``[neuro]`` extractor config so that the ERP/ERF
    figures reflect exactly the same signal that decoding/encoding use.

    Attributes
    ----------
    show_qc : bool
        Whether to include the "Participants x Channels: drops" QC figure.
        The QC data is produced by the evoked pre-walk, so this option only
        has effect when evoked is enabled.  Off by default.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    show_qc: bool = False


class Sensor3dConfig(pydantic.BaseModel):
    """Config enabling the 3D sensor/electrode location visualization.

    When attached to a :class:`StudyValidation` via its ``sensor_3d`` field,
    the report adds an interactive, rotatable 3D scatter of the study's
    channel positions in MNE's head coordinate frame (origin at the midpoint
    of the LPA/RPA fiducials, x toward RPA, y toward nasion, z up).  This is a
    descriptive sanity-check figure for EEG/MEG/iEEG studies — it is skipped
    entirely for fMRI studies, which have no discrete sensors.

    Positions are read straight from the prepared ``[neuro]`` extractor's
    :class:`mne.Info` (the same channel layout the evoked / encoding topomaps
    use), so no separate configuration is required.  MEG sensors are stored in
    the device frame and are transformed with the recording's ``dev_head_t`` so
    the figure really is in the frame described above.  When ``None`` in
    :class:`StudyValidation` the section is omitted; an empty ``[sensor_3d]``
    TOML section enables it with defaults.

    Each participant's figure is downloadable as a static twin: a 2D head
    outline for scalp montages, the manufacturer's device layout for MEG (whose
    sensors sit in a helmet rather than on the scalp), and a 3D scatter for
    depth and grid electrodes, which a flat projection would misplace.

    Attributes
    ----------
    layout_or_montage_name : str or None
        Optional standard montage name (e.g. ``"standard_1005"``,
        ``"GSN-HydroCel-128"``) used to look up positions via
        :func:`mne.channels.make_standard_montage` instead of reading them
        from the data's ``mne.Info``.  ``None`` (default) uses the channel
        locations already present in the prepared ``mne.Info``.
    color_by : {"channel_type", "none"}
        ``"channel_type"`` (default) colours points by MNE channel type
        (mag / grad / eeg / seeg / ...), one legend trace per type.
        ``"none"`` draws all sensors in a single colour.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    layout_or_montage_name: str | None = None
    color_by: tp.Literal["channel_type", "none"] = "channel_type"


class TaskConfig(pydantic.BaseModel):
    """Config for a single named benchmark task within a multi-task study.

    Each field defaults to empty/``None``, meaning the runner inherits the
    corresponding top-level value from the parent :class:`StudyValidation`
    when building the effective per-task config.  Only populate a field here
    when it should differ from the study-level default.

    Tasks are defined in TOML as ``[tasks.<name>]`` sections, for example::

        [tasks.hfo]
        event_type = "Hfo"
        start = -0.25
        stop = 0.25
        query = "task in ('interictal', 'interictalasleep')"

        [tasks.hfo.decoding]

    To run tasks in parallel, invoke ``neuralreport validate`` once per task
    using the ``--task`` flag as separate background processes.

    Attributes
    ----------
    description : str
        Human-readable label for this task (used in the report title).
    event_type : str
        Trigger event type override (e.g. ``"Hfo"``).  Inherits from parent
        if empty.
    start : float or None
        Epoch start override in seconds.  Inherits from parent if ``None``.
    stop : float or None
        Epoch stop override in seconds.  Inherits from parent if ``None``.
    query : str or None
        Pandas query applied to the study before timeline loading, used to
        restrict which timelines (e.g. which BIDS task labels) are processed
        for this task.  ``None`` applies no additional filter.
    events_transforms : list[dict] or None
        Per-task override of the study-level ``events_transforms`` (same shape:
        a list of ``{"name": ..., ...}`` neuralset
        :class:`~neuralset.EventsTransform` configs, applied to the events
        dataframe before segmentation).  ``None`` (default) inherits the
        parent's transforms; a list (including an empty ``[]``) replaces them
        for this task.  Use it to filter a shared trigger ``event_type`` down to
        a per-task subset (e.g. a ``QueryEvents`` keeping only one family of
        ``description`` labels) so sibling tasks over the same ``event_type``
        decode different class sets.
    neuro : dict
        Neuro extractor override.  Inherits from parent if empty.
    extractor : dict
        Feature extractor override.  Inherits from parent if empty.
    model : dict
        Sklearn pipeline override.  Inherits from parent if empty.
    cv : dict
        Cross-validation override.  Inherits from parent if empty.
    scoring : dict
        Metric override.  Inherits from parent if empty.
    decoding : DecodingConfig or None
        Optional decoding step for this task.  ``None`` skips decoding.
    encoding : EncodingConfig or None
        Optional encoding step for this task.  ``None`` skips encoding.
    evoked : EvokedConfig or None
        Optional evoked section for this task.  ``None`` skips evoked.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    description: str = ""
    event_type: str = ""
    start: float | None = None
    stop: float | None = None
    query: str | None = None
    events_transforms: list[ConfigMapping] | None = None
    neuro: ConfigMapping = {}
    extractor: ConfigMapping = {}
    model: ConfigMapping = {}
    cv: ConfigMapping = {}
    scoring: ConfigMapping = {}
    decoding: DecodingConfig | None = None
    encoding: EncodingConfig | None = None
    evoked: EvokedConfig | None = None


class TierOverlay(pydantic.BaseModel):
    """A scope + compute overlay applied to the base config for a named tier.

    The validation TOML is the single source of truth for a study's science
    (``neuro`` / ``extractor`` / ``model`` / ``cv`` / ``scoring`` and the
    analysis steps).  A *tier* (e.g. ``light``, ``full``) is a runtime overlay
    declared as a ``[tier.<name>]`` TOML table that changes **only** scope and
    compute — never the science — so that a ``full`` run validates exactly the
    analysis a cheaper tier signed off on.  This invariant is enforced
    structurally by ``extra="forbid"``: an overlay may set the fields below and
    nothing else.

    Example TOML::

        [tier.light]
        description = "3 participants, local, fast iteration"
        query = "subject_index < 3"

        [tier.full]
        description = "all participants on SLURM"
        time_decimation = 1
        [tier.full.infra]
        cluster         = "slurm"
        timeout_min     = 480

    Attributes
    ----------
    description : str
        Human-readable label for the tier (echoed in logs / reports).
    query : str or None
        Pandas query AND-combined with any study-level / CLI / task query to
        subset timelines (e.g. fewer subjects).  ``None`` adds no filter.
    infra : dict or None
        Compute overrides (cluster, slurm_partition, timeout_min, ...) merged
        over the study-level ``[infra]`` defaults.  CLI flags still win.
    time_decimation : int or None
        Replaces ``[decoding].time_decimation`` for this tier.  It is compute,
        not science: decoding fits the same per-timepoint model either way and
        decimation only picks how many timepoints get one, so a cheap tier can
        decode a coarse grid and ``full`` every sample.  ``None`` keeps the
        study's value.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    description: str = ""
    query: str | None = None
    infra: ConfigMapping | None = None
    time_decimation: int | None = pydantic.Field(default=None, ge=1)


class StudyValidation(pydantic.BaseModel):
    """Declarative config for a study's validation report.

    Describes shared settings (neuro extractor, feature extractor, model,
    CV, scoring) plus a set of optional analysis steps.  Each step is
    independently enabled by including its config section in the TOML file;
    absent sections are skipped.

    The metadata sections of the report (Study Information, Study Overview and
    the interactive Events browser) always render regardless of which steps are
    configured, so a TOML with no step sections produces a valid metadata-only
    report.

    Attributes
    ----------
    description : str
        Human-readable summary of the validation.
    design_description : str
        Optional free-text description of the experimental / study design
        as reported a priori (e.g. from the paper or dataset website):
        block vs event-related, trial counts, stimulus/ISI timing, run
        structure, etc.  Rendered next to the events timeline so the
        observed events can be checked against what is expected.  Empty by
        default (the block is omitted when not provided).
    event_type : str
        Trigger event type for epoching (e.g. ``"Image"``, ``"Word"``).
    montage : str
        Optional sensor montage name for EEG/MEG studies (e.g.
        ``"standard_1005"``, ``"GSN-HydroCel-128"``).  Shown in the report
        Overview next to the modality; the electrode/sensor count itself is
        read from ``study_cls._info.data_shape`` and needs no config.  Empty
        by default (the row is omitted when blank).
    start : float
        Epoch start relative to trigger, in seconds.
    stop : float
        Epoch end relative to trigger, in seconds.
    neuro : dict
        Neuro extractor config shared across all steps.
    extractor : dict
        Feature extractor config used as the default for all steps.
    events_transforms : list[dict] or None
        Optional list of neuralset :class:`~neuralset.EventsTransform` configs
        (each a ``{"name": ..., ...}`` dict) applied to the events dataframe
        after the ``Study`` and before segmentation, in the given order.
        Whole-recording audio needs no ``ChunkEvents`` for a hand-authored
        transformer head (Wav2Vec, w2v-BERT): it reads long events in
        ``context.duration`` windows (30 s by default), which bounds the GPU
        memory of its O(T^2) attention; the auto-router chunks ``Video``.
        ``None`` applies no transforms.
    model : dict
        Sklearn pipeline config used as the default for all steps.
    cv : dict
        Cross-validation config used as the default for all steps.
    scoring : dict
        Metric config used as the default for all steps.  Include a
        ``metric_name`` key here (e.g. ``metric_name = "Pearson r"``) to
        set the y-axis label used on all plots.  Step-level ``scoring``
        overrides can carry their own ``metric_name`` to change the label
        for that step only.
    decoding : DecodingConfig or None
        Optional epoch-locked decoding step (neuro → features,
        ``mode="decod"``).  ``None`` skips decoding entirely.
    encoding : EncodingConfig or None
        Optional encoding step (features → neuro).  ``None`` skips encoding
        entirely.  Produces per-channel / per-vertex scores.  The encoding
        engine (epoch-locked ridge, continuous stepwise mapper, or continuous
        TRF) is selected by ``EncodingConfig.method``.
    evoked : EvokedConfig or None
        Optional ERP/ERF display in the per-participant report section.
        ``None`` skips the evoked section.  Set ``show_qc = true`` inside
        ``[evoked]`` to include the QC drop grid.
    infra : dict or None
        Default infrastructure parameters (cluster, slurm_partition, etc.).
    tier : dict[str, TierOverlay] or None
        Optional named scope + compute overlays, declared as ``[tier.<name>]``
        TOML tables (e.g. ``light``, ``full``).  When a run requests a tier via
        ``resolve_tier`` / the ``--tier`` CLI flag, that overlay's ``query`` is
        AND-combined with the active query and its ``infra`` is merged over the
        study-level defaults.  Overlays never change the science of the run.
    default_tier : str or None
        Tier name applied by :func:`resolve_tier` when the caller (the CLI's
        ``--tier`` flag, or ``validate_study``'s ``tier`` argument) passes
        ``None`` -- i.e. the tier a study runs under *unless the caller asks
        for a different one*.  Must name a key of ``tier`` (validated by
        ``resolve_tier``, not at parse time, since ``tier`` may be unset when
        this is read from a partial/task-level config).  Leave unset (the
        default) to keep the base config as the no-flag default.
    timing_diagnostics : bool
        Observe base-extractor calls as an incomplete diagnostic. Disabled by default;
        preparation and per-subject measurements are the standard timing views.
    tasks : dict[str, TaskConfig] or None
        Optional named benchmark tasks for this study.  Each key is a short
        task identifier (e.g. ``"hfo"``) matching a ``[tasks.<name>]`` TOML
        section.  When set, ``validate_study`` loops over tasks sequentially
        and produces one report per task under
        ``output_dir/<slug>_validation/<task_name>/``.  When ``None``, the
        study is treated as single-task and the top-level config applies
        directly.  To run tasks in parallel, invoke ``neuralreport validate``
        once per task using the ``--task`` flag as separate background
        processes.
    fmri_meta : FmriMetaConfig or None
        Optional fMRI-specific acquisition metadata (TR, device, space, …).
        When set, the report adds an fMRI Metadata section to Study
        Information and routes encoding grand-average plots to brain
        surface visualisations instead of EEG/MEG topomaps.
    connectivity : ConnectivityConfig or None
        Optional resting-state / event-free connectivity analysis.  When
        set, the runner computes per-subject Pearson correlation matrices
        between vertices or sensors over the full recording, renders a
        grand-average connectivity matrix organised by functional network
        for fMRI, and optionally predicts a subject-level target from the
        vectorised connectivity features.
    sensor_3d : Sensor3dConfig or None
        Optional interactive 3D visualization of the study's sensor /
        electrode locations (EEG/MEG/iEEG only; skipped for fMRI).  ``None``
        omits the section; an empty ``[sensor_3d]`` block enables it with
        defaults.
    data_quality : bool
        Reserved config field for signal-quality checks. It does not currently
        read a run to measure flat features, nonfinite samples, or value ranges.
        A report without a configured analysis summarizes available study and
        event metadata and may show sensor geometry; it is not a signal QC pass.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    description: str = ""
    design_description: str = ""
    event_type: str = ""
    montage: str = ""
    start: float = -0.1
    stop: float = 1.0
    neuro: ConfigMapping = {}
    extractor: ConfigMapping = {}
    events_transforms: list[ConfigMapping] | None = None
    model: ConfigMapping = {}
    cv: ConfigMapping = {}
    scoring: ConfigMapping = {}
    decoding: DecodingConfig | None = None
    encoding: EncodingConfig | None = None
    evoked: EvokedConfig | None = None
    infra: ConfigMapping | None = None
    tier: dict[str, TierOverlay] | None = None
    default_tier: str | None = None
    tasks: dict[str, TaskConfig] | None = None
    fmri_meta: FmriMetaConfig | None = None
    connectivity: ConnectivityConfig | None = None
    sensor_3d: Sensor3dConfig | None = None
    data_quality: bool = True
    timing_diagnostics: bool = False


def _is_recording_type(event_type: str) -> bool:
    """Whether *event_type* is a neural recording event type (``Eeg``, ``Fmri``...).

    A recording type is the index matrix row (the device), never a task column.
    """
    from neuralset.events import etypes

    return event_type in etypes.EventTypesHelper(("MneRaw", "Fmri")).names


def _task_label(validation: StudyValidation) -> str:
    """Derive the index matrix task column for a validation config.

    Used by both the manifest writer (:func:`~neuralreport.report.generate_report`)
    and the index page so a study is filed under one consistent column.

    * Description-decoding studies (a ``DescriptionToWord`` events-transform feeds
      the ``SpacyEmbedding`` decode) are filed under ``"Description"`` -- they
      trigger on a *synthetic* ``Word``, so their ``event_type`` is ``"Word"``,
      but the analysis decodes a free-text label rather than a real read/heard
      word and belongs in its own column.
    * Event-locked studies use their ``event_type`` (e.g. ``"Image"``,
      ``"Word"``, ``"Stimulus"``).
    * Event-free connectivity studies use the prediction kind:
      ``"Classification"`` (categorical target, e.g. a diagnosis),
      ``"Regression"`` (continuous target, e.g. a cognitive score), or
      ``"Connectivity"`` (a structural matrix with no prediction target).
      A subject-level label route has no stimulus to lock to, so its
      ``event_type`` is the neural recording type (e.g. ``"Eeg"``).  The
      recording modality is the matrix *row*, never a column, so a recording
      ``event_type`` is ignored here.
    * Everything else is ``"Other"``.
    """
    for cfg in validation.events_transforms or []:
        if isinstance(cfg, dict) and cfg.get("name") == "DescriptionToWord":
            return "Description"
    event_type = (validation.event_type or "").strip()
    if event_type and not _is_recording_type(event_type):
        return event_type
    conn = validation.connectivity
    if conn is not None:
        if conn.target_type == "categorical":
            return "Classification"
        if conn.target_type == "continuous":
            return "Regression"
        return "Connectivity"
    return "Other"


def _merge_task_config(parent: StudyValidation, task: TaskConfig) -> StudyValidation:
    """Merge a :class:`TaskConfig` into its parent :class:`StudyValidation`.

    Produces a flat, single-task :class:`StudyValidation` suitable for
    passing directly to the existing pipeline.  Task-level fields win when
    they are non-empty (non-``None``, non-empty dict/string); otherwise the
    parent value is used.  The ``tasks`` field is always set to ``None`` in
    the result (no nested tasks).  The parent ``infra`` is always preserved
    unchanged — infrastructure is study-level, not task-level.

    ``events_transforms`` is overridable: a task that sets its own list (even an
    empty ``[]``) replaces the parent's, so sibling tasks sharing one trigger
    ``event_type`` can filter it to different ``description`` subsets; a task
    that leaves it ``None`` inherits the study-level transforms.

    Parameters
    ----------
    parent : StudyValidation
        The study-level config holding shared defaults.
    task : TaskConfig
        The per-task overrides.

    Returns
    -------
    StudyValidation
        Merged effective config for this task.
    """
    return StudyValidation(
        description=task.description or parent.description,
        design_description=parent.design_description,
        event_type=task.event_type or parent.event_type,
        start=task.start if task.start is not None else parent.start,
        stop=task.stop if task.stop is not None else parent.stop,
        neuro=task.neuro or parent.neuro,
        extractor=task.extractor or parent.extractor,
        events_transforms=(
            task.events_transforms
            if task.events_transforms is not None
            else parent.events_transforms
        ),
        model=task.model or parent.model,
        cv=task.cv or parent.cv,
        scoring=task.scoring or parent.scoring,
        decoding=task.decoding if task.decoding is not None else parent.decoding,
        encoding=task.encoding if task.encoding is not None else parent.encoding,
        evoked=task.evoked if task.evoked is not None else parent.evoked,
        infra=parent.infra,
        tasks=None,
        fmri_meta=parent.fmri_meta,
        connectivity=parent.connectivity,
        sensor_3d=parent.sensor_3d,
        data_quality=parent.data_quality,
    )


def _with_tier_decimation(
    validation: StudyValidation, overlay: TierOverlay
) -> StudyValidation:
    """Return *validation* with the tier's ``time_decimation`` on its decoding step.

    A copy is returned only when the overlay sets one and the config decodes;
    otherwise *validation* comes back unchanged.
    """
    if overlay.time_decimation is None or validation.decoding is None:
        return validation
    decoding = validation.decoding.model_copy(
        update={"time_decimation": overlay.time_decimation}
    )
    return validation.model_copy(update={"decoding": decoding})


def _and_queries(*queries: str | None) -> str | None:
    """AND-combine distinct non-empty pandas query strings, parenthesising each clause.

    Returns ``None`` when no clause is provided, the single clause unchanged
    when only one distinct clause is provided, and ``"(a) and (b) ..."`` otherwise.
    """
    parts = list(dict.fromkeys(q for q in queries if q))
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    return " and ".join(f"({p})" for p in parts)


def resolve_tier(validation: StudyValidation, tier: str | None) -> TierOverlay:
    """Resolve a requested tier name to its :class:`TierOverlay`.

    Matching is case-insensitive.  Passing ``tier=None`` (no explicit request
    from the caller) falls back to the study's ``default_tier`` when it
    declares one, otherwise returns an empty (no-op) overlay so callers can
    unconditionally apply the result.  A requested tier (explicit or via
    ``default_tier``) that is not declared on the study raises
    ``ValueError`` — we never silently fall back to the (potentially
    full-cohort) base config, which would defeat the purpose of asking for a
    cheaper tier.

    Parameters
    ----------
    validation : StudyValidation
        The study's base validation config.
    tier : str or None
        Requested tier name (e.g. ``"light"``), or ``None`` to use the
        study's ``default_tier`` (if any) / no overlay (otherwise).

    Returns
    -------
    TierOverlay
        The matching overlay, or an empty overlay when neither ``tier`` nor
        ``validation.default_tier`` is set.
    """
    if tier is None:
        tier = validation.default_tier
    if tier is None:
        return TierOverlay()
    tiers = validation.tier or {}
    if tier in tiers:
        return tiers[tier]
    lower_map = {k.lower(): k for k in tiers}
    canonical = lower_map.get(tier.lower())
    if canonical is None:
        available = ", ".join(sorted(tiers)) or "(none defined)"
        raise ValueError(
            f"Tier {tier!r} is not defined for this study. Available tiers: {available}"
        )
    return tiers[canonical]


def _resolve_study_class(name: str) -> type[study.Study]:
    """Look up a registered :class:`~neuralset.events.study.Study` class by name.

    Studies self-register on import via ``__init_subclass__``; ``_resolve_study``
    triggers the lazy import when the class is not yet in ``STUDIES``.

    Matching is **case-insensitive**: an exact registered name is preferred (and
    a lazy, exact-name import is tried first, since it only imports the one
    defining module), then a case-insensitive lookup against the full catalog
    resolves any-casing CLI input (e.g. ``gifford2025algonauts`` ->
    ``Gifford2025Algonauts``).  Downstream resolution keys on the exact
    registered casing, so callers that need the canonical spelling should read it
    off the returned class' ``__name__`` (see :func:`canonical_study_name`).
    """
    from neuralset.events import study

    cls = study.STUDIES.get(name)
    if cls is None:
        # Fast path: try an exact-name lazy import (imports only the module whose
        # source text mentions *name*, so it is far cheaper than a full scan).
        try:
            study._resolve_study(name)
        except ImportError:
            pass  # fall through to the case-insensitive catalog lookup below
        cls = study.STUDIES.get(name)
    if cls is None:
        # Case-insensitive fallback: ``catalog()`` forces discovery of every
        # installed study package, then match on the lower-cased name.
        lower_map = {k.lower(): v for k, v in study.Study.catalog().items()}
        cls = lower_map.get(name.lower())
    if cls is None:
        raise ImportError(f"Study {name!r} not found.")
    return cls


def canonical_study_name(name: str) -> str:
    """Return *name* in its registered (canonical) casing, unchanged if unknown.

    The CLI accepts study names in any casing, but study resolution -- and the
    slugs, log lines, and ``study_name`` written into the routed config -- key on
    the exact registered class name.  Resolve *name* case-insensitively and
    return the registered spelling; leave a genuinely unknown name unchanged so
    the downstream "not found" error still names what the user typed.
    """
    try:
        return _resolve_study_class(name).__name__
    except ImportError:
        return name


def _resolve_validation(
    name: str,
    validations: dict[str, StudyValidation],
) -> tuple[type[study.Study], StudyValidation]:
    """Look up the study class and its validation config by name.

    Matching is case-insensitive so ``thingsopm2025expanded`` resolves to
    ``ThingsOpm2025Expanded`` without requiring the caller to know the exact
    casing.  *validations* must be supplied by the caller (e.g. loaded via
    :func:`load_validation_file` or built by the router) -- there is no
    implicit registry to fall back to.
    """
    if name not in validations:
        # Case-insensitive lookup: prefer exact match, fall back to lower-case.
        lower_map = {k.lower(): k for k in validations}
        canonical = lower_map.get(name.lower())
        if canonical is None:
            available = ", ".join(sorted(validations)) or "(none)"
            raise ValueError(f"No validation config for {name!r}. Available: {available}")
        name = canonical
    validation = validations[name]
    return _resolve_study_class(name), validation


def load_validation_file(path: str | Path) -> tuple[str, StudyValidation]:
    """Load a standalone validation TOML file (the ``--config`` bypass).

    The file must contain a top-level ``study_name`` key (as the committed
    registry TOMLs do); the remainder is validated as a :class:`StudyValidation`.
    Returns the ``(study_name, validation)`` pair so the caller can run the named
    study with a standalone config without going through routing or the registry.
    """
    toml_path = Path(path).expanduser()
    data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    try:
        study_name = data.pop("study_name")
    except KeyError as exc:
        raise ValueError(
            f"Validation file {toml_path} is missing a top-level 'study_name' key."
        ) from exc
    return study_name, StudyValidation.model_validate(data)
