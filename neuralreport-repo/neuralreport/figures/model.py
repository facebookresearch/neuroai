# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""ReportFigures: config-versioned, exca-cached figure rendering.

A pydantic model whose cached ``render`` method turns a section name
(``"encoding"``, ``"drop_grid"``, ``"connectivity"``, ...) into a
``{filename: content}`` mapping.  It embeds the upstream chain objects (the
encoding and decoding :class:`neuralset.Chain` pipelines, the neuro extractor)
as config fields so that any change to their configuration - including a nested
``infra.version`` bump - automatically flows into the figure cache uid (exca
keeps nested infra ``version`` while dropping ``folder`` / ``cluster``).  To
force a re-render of a single section after a plotting-code change, bump its
``_SECTION_SCHEMA`` entry.
"""

from __future__ import annotations

import logging
import math
import typing as tp

import numpy as np
import pydantic
from exca import steps

from .. import _participants
from ..config import StudyValidation
from . import _sections
from ._filedir import _fig_to_svg, _wrap_html5_fragment
from ._panels import (
    _drop_grid_files,
    _encoding_panel_files,
    _evoked_panel_files,
    _fmri_brain_panel_files,
)
from ._steps import _ConnectivityMatrixStep, _EvokedBuildStep, _RenderSectionStep

if tp.TYPE_CHECKING:
    import mne
    import pandas as pd
    import xarray

    from ._steps import _SensorMatrix

logger = logging.getLogger(__name__)


class ReportFigures(pydantic.BaseModel):
    """Render and cache the report's figure files, keyed by analysis config.

    Embeds the upstream exca objects (the decoding / encoding chains, the events
    ``Study`` and the neuro extractor) so their full configuration - including
    nested ``infra.version`` - flows into the figure cache uid (verified: a
    nested ``infra.version`` bump changes the uid, while ``folder`` / ``cluster``
    do not).

    :meth:`participant_evokeds`, :meth:`connectivity_matrices` and :meth:`render`
    each fan out over their input, delegating one cache entry per item to a
    per-item :class:`exca.steps.Step` (``_EvokedBuildStep`` /
    ``_ConnectivityMatrixStep`` / ``_RenderSectionStep``) backed by the matching
    ``*_backend`` :class:`~exca.steps.backends.Backend`.  ``render`` turns a
    section name into a ``{filename: content}`` mapping stored as a directory via
    :class:`FileDir`; the report then links to the individual files with
    cache-relative URLs.  On a cache miss the data is pulled from the embedded
    objects (scores via ``get_scores`` cache hits, events via ``Study.run`` cache
    hits), so the figure step "owns" the figures without the report having to
    recompute or stage them.
    """

    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)

    # Render parameters / config (captured in the uid).
    validation: StudyValidation
    fmri: bool = False
    mesh: str | None = None
    dec_metric: str = "Score"
    enc_metric: str = "Score"

    # Embedded upstream exca objects (couple config + infra.version into the uid).
    study: tp.Any = None  # neuralset Study (events source)
    decoding: tp.Any = None  # neuralset Chain (decoding pipeline)
    encoding: tp.Any = None  # neuralset Chain (encoding pipeline)
    neuro_extractor: tp.Any = None  # neuralset BaseExtractor (raw, unprepared)

    # Per-item cache backends, one per fan-out method.  Default ``None`` (no
    # caching); ``runner.py`` sets them to ``Backend(backend="Cached", ...)``
    # pointed at the colocated report cache.  Each is its own Step's ``infra``, so
    # the three caches are independent -- to refresh a single render section, bump
    # its ``_SECTION_SCHEMA`` entry (above), which re-keys only that section's
    # ``_RenderSectionStep`` and leaves the connectivity / evoked caches untouched.
    figures_backend: steps.backends.Backend | None = None
    matrices_backend: steps.backends.Backend | None = None
    evoked_backend: steps.backends.Backend | None = None

    # Per-process memo so sibling sections reuse the events / evoked pre-walk.
    _memo: dict = pydantic.PrivateAttr(default_factory=dict)

    # -- injected run-time results -----------------------------------------

    def inject_results(
        self,
        *,
        events: pd.DataFrame | None = None,
        decoding_scores: xarray.DataArray | None = None,
        encoding_scores: xarray.DataArray | None = None,
    ) -> None:
        """Seed the per-process memo with results the runner already computed.

        The runner scores the decoding/encoding chains and loads events once (for
        the verdict + events table); seeding them here lets the figure renderers
        reuse those results instead of re-``run()``-ing the (cache-hit) chains and
        re-loading events.  These are injected into ``_memo`` -- a
        ``PrivateAttr``, so they never enter the exca figure-cache uid, which stays
        driven solely by the embedded config objects.  Anything not injected
        (e.g. in a cross-process render) still falls back to the lazy
        ``.run()``/``Study.run`` path, so a full cache hit performs no analysis.
        """
        if events is not None:
            self._memo["events"] = events
        # Scores are always seeded (including ``None`` for a failed/absent chain)
        # so the renderer trusts the runner's outcome instead of re-running.
        self._memo["scores_decoding"] = decoding_scores
        self._memo["scores_encoding"] = encoding_scores

    # -- memoized data derivation ------------------------------------------

    def _events(self) -> pd.DataFrame:
        if "events" not in self._memo:
            # Run a clone so the embedded ``study`` stays pristine: ``run()``
            # attaches a thread-local cache connection that cannot be deep-copied,
            # which would break exca's uid computation on the next render() call.
            self._memo["events"] = self.study.model_copy(deep=True).run()
        return self._memo["events"]

    def _all_scored_participants(self) -> list[str]:
        if "scored" not in self._memo:
            scores_sets = _participants._participant_set(
                self._scores("decoding")
            ) or _participants._participant_set(self._scores("encoding"))
            self._memo["scored"] = sorted(
                scores_sets, key=_participants._participant_sort_key
            )
        return self._memo["scored"]

    def _union_participants(self) -> list[str]:
        """Include unscored recording participants, using the report's ID mapping."""
        if "union" not in self._memo:
            events = (
                self._events()
                if self.study is not None or "events" in self._memo
                else None
            )
            self._memo["union"] = _participants._report_participants(
                self._scores("decoding"), self._scores("encoding"), events
            )
        return self._memo["union"]

    def _scores(self, which: str) -> xarray.DataArray | None:
        key = f"scores_{which}"
        if key not in self._memo:
            obj = getattr(self, which)
            result = None
            if obj is not None:
                try:
                    # Run a clone (cache hit) so the embedded chain stays
                    # pristine for exca's uid deepcopy (see :meth:`_events`).
                    result = obj.model_copy(deep=True).run()
                except Exception:
                    # Mirrors the graceful degradation in runner.py's primary
                    # decoding/encoding pass: a known analysis failure (e.g. an
                    # AlignmentError from per-participant channel-count mismatches)
                    # should drop this section from the figures, not crash the
                    # whole report.
                    logger.warning(
                        "%s chain.run() failed while rendering figures, "
                        "skipping %s section",
                        which,
                        which,
                        exc_info=True,
                    )
            self._memo[key] = result
        return self._memo[key]

    def _prepared(self) -> tuple[tp.Any | None, list[str] | None]:
        """Return the prepared neuro extractor wrapper and ordered channel names."""
        if "prepared" in self._memo:
            return self._memo["prepared"]
        from ..analysis import prepare_neuro_extractor

        result: tuple[tp.Any | None, list[str] | None] = (None, None)
        # Only sensor-space sections need a prepared extractor; guard here so the
        # (potentially expensive) preparation stays lazy.
        if (
            self.neuro_extractor is not None
            and (
                self.validation.evoked is not None
                or self.validation.sensor_3d is not None
            )
            and not self.fmri
        ):
            result = prepare_neuro_extractor(self.neuro_extractor, self._events())
        self._memo["prepared"] = result
        return result

    def _evoked_ctx(self) -> tuple[tp.Any | None, pd.DataFrame]:
        """Lazy ``(prepared_extractor, events)`` for :meth:`participant_evokeds`.

        Only realized on a cache miss (see :class:`_EvokedBuildStep`); both parts
        are memoized (:meth:`_prepared` / :meth:`_events`) so a partial miss still
        prepares once.
        """
        neuro_extractor, _ = self._prepared()
        return neuro_extractor, self._events()

    def participant_evokeds(
        self, participants: tp.Sequence[str]
    ) -> tp.Iterator[tuple[mne.Evoked, str, bool] | None]:
        """Per-participant ``(evoked, label, native)`` (or ``None`` to skip), exca-cached.

        The expensive part of every sensor-space figure section (the ERP/ERF
        evoked build) lives here, in its own per-participant cache keyed by the
        analysis config.  Rendering (:meth:`render`) reads these back, so
        re-drawing figures reuses the cached evokeds instead of rebuilding them.
        A participant with no usable data (or whose build raises) yields ``None``.
        """
        for participant_id in participants:
            step = _EvokedBuildStep(
                subject_id=participant_id,
                validation=self.validation,
                neuro_extractor=self.neuro_extractor,
                schema_version=_sections._EVOKED_BUILD_SCHEMA,
                infra=self.evoked_backend,
            )
            yield step.run(self._evoked_ctx)

    def _prewalk(self) -> tuple[dict, dict, dict, set]:
        """Assemble per-participant evokeds; returns (figs, channels, bads, failed).

        Sources the evokeds from the exca-cached :meth:`participant_evokeds` (a cache
        hit when already built), then derives the per-participant channel / bad-channel
        maps the drop grid needs.  ``failed`` stays empty: a missing evoked is
        treated as "skip" (no panel), matching the prior no-data behaviour.
        """
        if "prewalk" in self._memo:
            return self._memo["prewalk"]

        participants = self._union_participants()
        per_participant_figs: dict = {}
        participant_channels: dict[str, list[str]] = {}
        participant_bads: dict[str, list[str]] = {}
        failed: set[str] = set()
        for participant_id, result in zip(
            participants, self.participant_evokeds(participants)
        ):
            if result is None:
                continue
            evoked = result[0]
            participant_bads[participant_id] = list(evoked.info["bads"])
            participant_channels[participant_id] = list(evoked.info["ch_names"])
            per_participant_figs[participant_id] = result
        out = (per_participant_figs, participant_channels, participant_bads, failed)
        self._memo["prewalk"] = out
        return out

    # -- cached connectivity matrices (shared with the report's inline parts) --

    def _matrix_ctx(self) -> tuple[tp.Any, pd.DataFrame]:
        """Lazy ``(extractor_wrapper, events)`` for :meth:`connectivity_matrices`.

        Only realized on a cache miss (see :class:`_ConnectivityMatrixStep`) and
        memoized so a partial miss builds the wrapper once.  The extractor is
        cloned so the embedded one stays pristine for exca's uid deepcopy (see
        :meth:`_events`).
        """
        if "matrix_ctx" not in self._memo:
            from ..analysis import build_neuro_wrapper

            wrapper = build_neuro_wrapper(self.neuro_extractor)
            self._memo["matrix_ctx"] = (wrapper, self._events())
        return self._memo["matrix_ctx"]

    def _connectivity_entries(
        self, participants: tp.Sequence[str]
    ) -> tp.Iterator[np.ndarray | _SensorMatrix | None]:
        for participant_id in participants:
            step = _ConnectivityMatrixStep(
                subject_id=participant_id,
                validation=self.validation,
                neuro_extractor=self.neuro_extractor,
                fmri=self.fmri,
                schema_version=0 if self.fmri else 2,
                infra=self.matrices_backend,
            )
            yield step.run(self._matrix_ctx)

    def connectivity_matrices(
        self, participants: tp.Sequence[str]
    ) -> tp.Iterator[np.ndarray]:
        """Individual matrices in canonical sensor order, or empty if unavailable."""
        for entry in self._connectivity_entries(participants):
            matrix = entry["matrix"] if isinstance(entry, dict) else entry
            yield np.asarray(matrix) if matrix is not None else np.zeros((0, 0))

    @property
    def connectivity_unavailable_reason(self) -> str | None:
        return self._memo.get("conn_unavailable")

    def load_connectivity_matrices(
        self, participants: tp.Sequence[str]
    ) -> dict[str, np.ndarray]:
        """Load cohort matrices on a common channel axis or withhold the cohort."""
        out: dict[str, np.ndarray] = {}
        reference: list[list[str]] | None = None
        self._memo.pop("conn_unavailable", None)
        for participant_id, entry in zip(
            participants, self._connectivity_entries(participants), strict=True
        ):
            if entry is None:
                continue
            if self.fmri:
                if not isinstance(entry, dict) and getattr(entry, "size", 0) > 0:
                    out[participant_id] = entry
                continue
            matrix = entry["matrix"] if isinstance(entry, dict) else None
            nodes = entry["nodes"] if isinstance(entry, dict) else []
            if matrix is None or not nodes or matrix.shape != (len(nodes), len(nodes)):
                reason = "Channel identities could not be verified for all participant matrices."
            elif reference is not None and nodes != reference:
                reason = "Participants have different channel names or types."
            else:
                reference = nodes
                out[participant_id] = np.asarray(matrix)
                continue
            self._memo["conn_unavailable"] = reason
            self._memo["conn_n_subjects"] = 0
            self._memo.pop("conn_pred", None)
            logger.warning("Withholding cohort connectivity: %s", reason)
            return {}
        self._memo["conn_n_subjects"] = len(out)
        return out

    def _connectivity_result(self) -> dict[str, int | bool]:
        prediction = self._memo.get("conn_pred") or {}
        score = prediction.get("score")
        return {
            "n_subjects": self._memo.get("conn_n_subjects", 0),
            "predicted": score is not None and math.isfinite(score),
        }

    def connectivity_prediction(
        self, conn_matrices: dict[str, np.ndarray]
    ) -> dict[str, tp.Any] | None:
        """Cross-validated participant-target prediction from connectivity (memoized).

        Computed once per render pass via the analysis seam and shared between the
        cached connectivity SVGs (this model's ``_connectivity_section``) and the
        inline report section (``report.connectivity``), so the prediction is not
        run twice.  Returns ``None`` when no target is configured / too few
        participants / on failure.
        """
        if "conn_pred" not in self._memo:
            from ..analysis import predict_connectivity

            conn_cfg = self.validation.connectivity
            self._memo["conn_pred"] = (
                None
                if conn_cfg is None
                else predict_connectivity(conn_cfg, conn_matrices, self._events())
            )
        return self._memo["conn_pred"]

    # -- cached figure rendering -------------------------------------------

    def _render_step(self, section: str) -> _RenderSectionStep:
        """Build the per-section render Step (its uid is the section's cache key)."""
        return _RenderSectionStep(
            section=section,
            schema_version=_sections._SECTION_SCHEMA.get(section, 0),
            validation=self.validation,
            fmri=self.fmri,
            mesh=self.mesh,
            dec_metric=self.dec_metric,
            enc_metric=self.enc_metric,
            study=self.study,
            decoding=self.decoding,
            encoding=self.encoding,
            neuro_extractor=self.neuro_extractor,
            infra=self.figures_backend,
        )

    def _section_has_scores(self, section: str) -> bool:
        """Whether *section* has the score arrays it draws its figures from.

        Guards :meth:`render` against caching a *scoreless* render.  A section
        that draws from scores renders an empty file mapping without them, and
        an empty mapping caches as an empty ``FileDir`` that later runs read back
        as a legitimate "nothing to draw" -- so a single run whose analyses
        failed (or was interrupted before they ran) permanently suppresses that
        section for every subsequent successful run, with no warning.

        Sections not listed in ``_SECTION_SCORE_SOURCES`` do not derive from
        scores and are always considered ready.
        """
        sources = _sections._SECTION_SCORE_SOURCES.get(section)
        if sources is None:
            return True
        return any(self._scores(source) is not None for source in sources)

    def render(self, sections: tp.Sequence[str]) -> tp.Iterator[dict[str, str]]:
        """Per-section rendered figures, exca-cached as a directory per section.

        Each section renders in its own :class:`_RenderSectionStep` (keyed by the
        embedded analysis config and the section's ``_SECTION_SCHEMA`` version),
        yielding the cached :class:`FileDir` directory ``Path`` when a backend is
        configured, or the raw ``{filename: content}`` mapping when uncached.

        Sections missing an event source or required scores, or whose cohort
        node identities cannot be verified, are skipped before cache lookup.
        Skipped sections yield no item, so callers must tolerate an iterator
        shorter than *sections*.
        """
        for section in sections:
            if section == _sections.SECTION_CONNECTIVITY and self.fmri:
                continue
            if (
                section in (_sections.SECTION_EVOKED, _sections.SECTION_DROP_GRID)
                and self.study is None
                and "events" not in self._memo
            ):
                logger.warning(
                    "Figure section %r has no event source; skipping it without caching.",
                    section,
                )
                continue
            if not self._section_has_scores(section):
                logger.warning(
                    "Figure section %r has no scores to render; skipping it "
                    "(not caching, so a later run with scores can render it).",
                    section,
                )
                continue
            yield self._render_step(section).run(self)

    def _render_section(self, section: str) -> dict[str, str]:
        if section == _sections.SECTION_DECODING:
            return self._decoding_files()
        if section == _sections.SECTION_ENCODING:
            return self._comparison_files(section)
        if section == _sections.SECTION_EVOKED:
            return self._evoked_files()
        if section == _sections.SECTION_DROP_GRID:
            return self._drop_grid_section()
        if section == _sections.SECTION_CONNECTIVITY:
            return self._connectivity_section()
        if section == _sections.SECTION_SENSOR_3D:
            return self._sensor_3d_files()
        raise ValueError(f"Unknown figure section: {section!r}")

    def _decoding_files(self) -> dict[str, str]:
        """Render the grand-average decoding time-course figures.

        Produces the interactive Plotly ``decoding.html`` (the headline preview
        embedded by the index page for event-locked electrophysiology studies)
        plus a static ``decoding.svg`` fallback.  Each is best-effort: whichever
        renders successfully is included.  Returns an empty mapping when there is
        no decoding step or no scores.
        """
        from ..plots import _plot_grand_average, _plot_group_grand_average_html

        if self.decoding is None or self.validation.decoding is None:
            return {}
        scores = self._scores("decoding")
        if scores is None:
            return {}
        files: dict[str, str] = {}
        try:
            fragment = _plot_group_grand_average_html(
                scores, self.dec_metric, self.validation.decoding
            )
            files["decoding.html"] = _wrap_html5_fragment(fragment)
        except Exception as exc:  # pragma: no cover
            logger.warning("Interactive decoding grand-average figure: %s", exc)
        try:
            fig = _plot_grand_average(scores, self.dec_metric, self.validation.decoding)
            files["decoding.svg"] = _fig_to_svg(fig)
        except Exception as exc:  # pragma: no cover
            logger.warning("Static decoding grand-average figure: %s", exc)
        return files

    def _evoked_files(self) -> dict[str, str]:
        per_participant_figs, _, _, _ = self._prewalk()
        if not per_participant_figs:
            return {}
        all_participants = self._union_participants()
        participant_short_id = _participants._participant_short_id_map(all_participants)
        return _evoked_panel_files(
            per_participant_figs,
            all_participants=all_participants,
            participant_short_id=participant_short_id,
        )

    def _encoding_source_events(self) -> tuple[pd.DataFrame, set[str]]:
        """Recover the scoring event selection and remember ambiguous trigger onsets."""
        from ..builders import _build_events_transforms

        events = self._events().copy()
        ambiguous: set[str] = set()
        for transform in [*_build_events_transforms(self.validation), None]:
            triggers = events.loc[events["type"] == self.validation.event_type]
            duplicates = triggers.duplicated(subset=["timeline", "start"], keep=False)
            ambiguous.update(triggers.loc[duplicates, "subject"])
            if transform is not None:
                events = transform.run(events)
        return events, ambiguous

    def _sensor_score_names(
        self,
        scores: xarray.DataArray,
        events: pd.DataFrame,
        participants: set[str],
        per_participant_figs: dict,
    ) -> dict[str, list[str]]:
        """Match the score axis and participant geometry to selected recordings."""
        import mne

        from ..evoked import _recording_infos, _same_sensor_geometry

        wrapper, _ = self._prepared()
        if wrapper is None or "dim" not in scores.dims:
            return {}
        coord = scores.coords.get("dim")
        names: list[str] | None = None
        if coord is not None and coord.dtype.kind in "OUS":
            channel_labels = coord.values.tolist()
            if not all(isinstance(name, str) and name for name in channel_labels):
                return {}
            names = channel_labels
        elif coord is not None and not np.array_equal(
            coord.values, np.arange(scores.sizes["dim"])
        ):
            return {}

        per_recording = wrapper.channel_order == "per_recording"
        global_names = None
        if names is None and not per_recording:
            # A separately prepared extractor can differ in discovery order.
            # Only infer anonymous slots when every recording has the same order.
            infos = _recording_infos(wrapper, events)
            if not infos or any(info.ch_names != infos[0].ch_names for info in infos[1:]):
                return {}
            global_names = infos[0].ch_names

        result = {}
        for participant in participants & per_participant_figs.keys():
            info = per_participant_figs[participant][0].info
            recordings = _recording_infos(
                wrapper, events.loc[events["subject"] == participant]
            )
            if not recordings:
                continue
            axis = names or (recordings[0].ch_names if per_recording else global_names)
            if axis is None or len(axis) != scores.sizes["dim"]:
                continue
            for recording in recordings:
                if set(recording.ch_names) != set(info.ch_names):
                    break
                if names is None and per_recording and recording.ch_names != axis:
                    break
                aligned = mne.pick_info(
                    recording, [recording.ch_names.index(name) for name in info.ch_names]
                )
                if not _same_sensor_geometry(info, aligned):
                    break
            else:
                result[participant] = axis
        return result

    def _comparison_files(self, section: str) -> dict[str, str]:
        scores = self._scores(section)
        if scores is None:
            return {}
        metric = self.enc_metric
        title = "Encoding"
        all_participants = self._union_participants()
        participant_short_id = _participants._participant_short_id_map(all_participants)
        try:
            events, ambiguous = self._encoding_source_events()
            if self.fmri:
                return self._fmri_comparison_files(
                    scores, events, ambiguous, all_participants, participant_short_id
                )
            participants = _participants._participant_set(scores)
            per_participant_figs, _, _, _ = self._prewalk()
            score_names = self._sensor_score_names(
                scores, events, participants - ambiguous, per_participant_figs
            )
        except Exception:
            logger.warning(
                "Encoding maps withheld: source identity could not be verified.",
                exc_info=True,
            )
            return {}
        if ambiguous:
            logger.warning(
                "Encoding maps withheld for %d participants with simultaneous triggers.",
                len(ambiguous),
            )
        if not score_names:
            logger.warning(
                "Encoding maps withheld: sensor score axis has no verified channel order."
            )
            return {}
        return _encoding_panel_files(
            scores,
            metric,
            per_participant_figs=per_participant_figs,
            score_names=score_names,
            all_participants=all_participants,
            participant_short_id=participant_short_id,
            section_title=title,
        )

    def _fmri_comparison_files(
        self,
        scores: xarray.DataArray,
        events: pd.DataFrame,
        ambiguous: set[str],
        all_participants: list[str],
        participant_short_id: dict[str, str],
    ) -> dict[str, str]:
        import pandas as pd

        from neuralset.events.etypes import Fmri
        from neuralset.extractors import FmriExtractor

        from ..connectivity_analysis import _schaefer_rois_from_projection
        from ..plots import _FSAVERAGE_HEMI_VERTICES
        from ..router import _fmri_source

        mesh = self.mesh
        if mesh is None or mesh not in _FSAVERAGE_HEMI_VERTICES:
            return {}
        extractor = self.neuro_extractor
        if not isinstance(
            extractor, FmriExtractor
        ) or ambiguous & _participants._participant_set(scores):
            logger.warning(
                "fMRI encoding maps withheld: source or simultaneous triggers cannot be verified."
            )
            return {}
        selected = extractor.model_copy(deep=True)
        source = selected._filter_events(selected._event_types_helper.extract(events))
        if not all(isinstance(event, Fmri) for event in source):
            return {}
        score_subjects = _participants._participant_set(scores)
        recordings = [
            event
            for event in source
            if isinstance(event, Fmri) and event.subject in score_subjects
        ]
        spaces = {event.space for event in recordings}
        projection = self.validation.neuro.get("projection")
        fmri_meta = self.validation.fmri_meta
        parcellation = fmri_meta.parcellation if fmri_meta is not None else None
        # Surface BOLD is ordered left then right only when NeuralSet reads a
        # hemisphere pair. Generic 2-D NIfTI/CIFTI vectors do not establish this.
        paired = all("hemi-L" in str(event.filepath) for event in recordings)
        volume = all(
            str(event.filepath).endswith((".nii", ".nii.gz"))
            and not str(event.filepath).endswith(".dtseries.nii")
            and "hemi-L" not in str(event.filepath)
            for event in recordings
        )
        template_volume = spaces == {"MNI152NLin6Asym"} and volume
        if _schaefer_rois_from_projection(projection) is not None:
            valid = template_volume
        elif projection is not None and projection.get("name") == "SurfaceProjector":
            valid = projection.get("mesh") == mesh and (
                template_volume
                or paired
                and all(
                    space in _FSAVERAGE_HEMI_VERTICES
                    and _FSAVERAGE_HEMI_VERTICES[space] >= _FSAVERAGE_HEMI_VERTICES[mesh]
                    for space in spaces
                )
            )
        elif parcellation is not None and projection is None:
            declarations = pd.DataFrame(
                {"type": "Fmri", "spec": [event.spec for event in recordings]}
            )
            source_atlas = _fmri_source.source_atlas(declarations, "")
            valid = (
                source_atlas is not None
                and _fmri_source.source_parcellation(source_atlas, "")
                == parcellation.model_dump()
            )
        else:
            valid = (
                projection is None
                and paired
                and len(spaces) == 1
                and all(
                    space in _FSAVERAGE_HEMI_VERTICES
                    and _FSAVERAGE_HEMI_VERTICES[space] == _FSAVERAGE_HEMI_VERTICES[mesh]
                    for space in spaces
                )
            )
        if not valid or {event.subject for event in recordings} != score_subjects:
            logger.warning(
                "fMRI encoding maps withheld: selected sources do not establish the rendering template and vertex order."
            )
            return {}
        return _fmri_brain_panel_files(
            scores,
            mesh=mesh,
            all_participants=all_participants,
            participant_short_id=participant_short_id,
            metric=self.enc_metric,
            section_title="Encoding",
            network_atlas=fmri_meta.network_atlas if fmri_meta is not None else None,
            projection=projection,
            parcellation=parcellation,
        )

    def _drop_grid_section(self) -> dict[str, str]:
        events = self._events()
        _, participant_channels, participant_bads, failed = self._prewalk()
        all_scored = self._all_scored_participants()
        try:
            all_participants = set(events.subject.unique().tolist())
        except Exception:  # pragma: no cover
            all_participants = set(participant_channels) | set(all_scored)
        excluded = (
            {str(s) for s in all_participants} - {str(s) for s in all_scored}
        ) | failed
        return _drop_grid_files(
            participant_channels=participant_channels,
            participant_bads=participant_bads,
            excluded_participants=excluded,
            all_participants=all_participants,
        )

    def _connectivity_section(self) -> dict[str, str]:
        from ..analysis import collapse_matrix_by_network, resolve_sort_order
        from ..plots import (
            _plot_actual_vs_predicted,
            _plot_confusion_matrix,
            _plot_connectivity_matrix,
        )

        conn_cfg = self.validation.connectivity
        if conn_cfg is None:
            return {}
        events = self._events()
        participants = self._all_scored_participants() or sorted(
            str(s) for s in events["subject"].unique()
        )
        conn_matrices = self.load_connectivity_matrices(participants)
        if not conn_matrices:
            return {}

        files: dict[str, str] = {}

        # Participant-level prediction is modality-agnostic (covariance features for
        # EEG/MEG, correlation for fMRI), so the static confusion / actual-vs-
        # predicted figures are rendered for every modality and serve as the
        # index preview for connectivity classification / regression studies.
        # Computed once and shared with the inline report section (and reused for
        # the fMRI weight matrix) via :meth:`connectivity_prediction`.
        pred = self.connectivity_prediction(conn_matrices)

        if pred:
            try:
                if pred.get("confusion_matrix") is not None:
                    files["confusion.svg"] = _fig_to_svg(
                        _plot_confusion_matrix(
                            pred["confusion_matrix"],
                            pred["class_names"],
                            pred["balanced_accuracy"],
                            pred["per_class_accuracy"],
                        )
                    )
                if pred.get("actual_vs_predicted") is not None:
                    files["regression.svg"] = _fig_to_svg(
                        _plot_actual_vs_predicted(
                            pred["actual_vs_predicted"],
                            value_name=conn_cfg.target_field or "value",
                        )
                    )
            except Exception as exc:  # pragma: no cover
                logger.warning("Connectivity prediction figure: %s", exc)

        # Standalone grand-average / weight matrices are only interpretable with
        # an a-priori network ordering, so they are fMRI-only (matches report).
        if not self.fmri:
            return files
        n_dim = next(iter(conn_matrices.values())).shape[0]
        projection = (self.validation.neuro or {}).get("projection")
        sort_idx, tick_info, _net_labels = resolve_sort_order(
            conn_cfg, self.mesh, n_dim, projection=projection
        )
        if sort_idx is None or tick_info is None:
            return files

        matrix_kind = conn_cfg.matrix_kind or "correlation"
        is_corr = matrix_kind == "correlation"
        mk_label = "Pearson r" if is_corr else matrix_kind.capitalize()
        mk_vmin, mk_vmax = (-1.0, 1.0) if is_corr else (None, None)

        grand_avg_matrix = np.mean(list(conn_matrices.values()), axis=0)
        n_part = len(conn_matrices)
        try:
            files["grand_average.svg"] = _fig_to_svg(
                _plot_connectivity_matrix(
                    grand_avg_matrix,
                    sort_idx,
                    tick_info,
                    title=f"Grand Average Connectivity (n={n_part})",
                    metric_name=mk_label,
                    vmin=mk_vmin,
                    vmax=mk_vmax,
                )
            )
        except Exception as exc:  # pragma: no cover
            logger.warning("Connectivity grand average figure: %s", exc)

        # Optional prediction-weight matrix (needs a configured target).  A raw
        # ROI×ROI weight map is too dense to read, so collapse it to a compact
        # network×network mean-weight matrix; if there are too few networks to
        # collapse, the map is not interpretable and is skipped entirely.
        if pred is not None and pred.get("feature_importance") is not None:
            try:
                sorted_weights = pred["feature_importance"][np.ix_(sort_idx, sort_idx)]
                collapsed = collapse_matrix_by_network(sorted_weights, tick_info)
                if collapsed is not None:
                    net_weights, net_tick = collapsed
                    files["weights.svg"] = _fig_to_svg(
                        _plot_connectivity_matrix(
                            net_weights,
                            np.arange(net_weights.shape[0]),
                            net_tick,
                            title=f"{conn_cfg.target_field} weights by network",
                            metric_name="Mean weight",
                        )
                    )
            except Exception as exc:  # pragma: no cover
                logger.warning("Connectivity weights figure: %s", exc)
        return files

    def _sensor_3d_files(self) -> dict[str, str]:
        """Render per-participant 3D sensor-location figures.

        Emits one interactive Plotly page (``<short_id>.html``) plus a static
        matplotlib twin (``<short_id>.svg``) per participant.  Positions come
        from *that participant's own* :class:`mne.Info` (via the per-participant
        evoked from :meth:`_prewalk`), so studies with per-participant digitized
        geometry (e.g. iEEG) render each participant's actual electrode
        locations rather than one shared layout; the participant's own
        bad/excluded channels are highlighted. Unknown positions are withheld,
        and an explicitly configured montage supplies template positions only
        for the participant's verified channel names.

        Skipped for fMRI studies (no sensors) and when nothing can be prepared;
        returns an empty mapping in those cases.
        """
        from ..plots.sensor3d import (
            build_sensor3d_figure,
            build_sensor_layout_figure,
            get_channel_positions,
            get_channel_types,
        )

        cfg = self.validation.sensor_3d
        if cfg is None or self.fmri:
            return {}

        import mne

        from ..plots.encoding import _spatial_channel_picks

        per_participant_figs, _, participant_bads, _ = self._prewalk()
        all_participants = self._union_participants()
        participant_short_id = _participants._participant_short_id_map(all_participants)

        files: dict[str, str] = {}
        for participant_id in all_participants:
            fig_entry = per_participant_figs.get(participant_id)
            if fig_entry is None:
                continue
            info = fig_entry[0].info
            try:
                if cfg.layout_or_montage_name is None:
                    picks = _spatial_channel_picks(info)
                    if not picks:
                        continue
                    info = mne.pick_info(info, picks)
                positions = get_channel_positions(info, cfg.layout_or_montage_name)
                positions = {
                    name: positions[name] for name in info.ch_names if name in positions
                }
                if not positions:
                    continue
                ch_types = (
                    get_channel_types(info) if cfg.color_by == "channel_type" else None
                )
                # Geometry is decided from the channels actually drawn, and only
                # from real sensors.  The full type map also covers stim, EOG and
                # misc, and one of those would make an ordinary cap look like a
                # non-scalp montage and drop it back to the 3D fallback.  When
                # the positions come from a standard montage they are keyed by
                # montage name rather than by the recording's channels, so the
                # intersection empties and the scalp layout is chosen -- right,
                # since a standard montage is a scalp cap.
                geometry_types = {
                    name: kind
                    for name, kind in get_channel_types(info, data_only=True).items()
                    if name in positions
                }
                bad_channels = set(participant_bads.get(participant_id, []))
                short_id = participant_short_id[participant_id]
                title = f"Participant {short_id} — Sensor Locations (3D)"
                interactive = build_sensor3d_figure(
                    positions,
                    ch_types=ch_types,
                    title=title,
                    bad_channels=bad_channels,
                )
                files[f"{short_id}.html"] = interactive.to_html(
                    full_html=True, include_plotlyjs="cdn"
                )
                # The static twin is a flat layout, not a frozen 3D view: it is
                # what downloads, prints and the single-file export show, none
                # of which can rotate a scatter.  ``color_by`` must not decide
                # the projection, so the real channel types travel separately
                # from the (possibly suppressed) colouring ones.
                static_fig = build_sensor_layout_figure(
                    positions,
                    ch_types=ch_types,
                    title=f"Participant {short_id} — Sensor Locations (2D)",
                    bad_channels=bad_channels,
                    geometry_types=geometry_types,
                    fallback_title=title,
                    info=info,
                )
                files[f"{short_id}.svg"] = _fig_to_svg(static_fig)
            except Exception as exc:  # pragma: no cover
                logger.warning(
                    "3D sensor location figure for %s: %s", participant_id, exc
                )
                continue
        return files
