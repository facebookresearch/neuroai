# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Neural Report: the callable contract over the validation engine.

This is the named, programmatic entrypoint the automation loop
(``docs/internal/proposals/onboard-validate-automation-loop.md``) invokes,
rather than driving :func:`runner.validate_study` and parsing HTML by hand.

The contract is intentionally small:

**Inputs** -- ``study`` + ``cache_dir`` / ``output_dir`` / ``tier`` (plus the
optional ``study_folder`` / ``query`` / ``infra`` / ``task`` the engine already
takes), and a free-form ``fields`` dict of study metadata (description, paper
link, device, modality, ...) recorded for the PR body.

**Behavior** -- run the study's validation TOML at the requested tier's scope +
``[infra]`` (delegated to :func:`validate_study`), then collect the per-task
``summary.json`` verdicts the engine emits.

**Outputs** -- a :class:`NeuralReportResult` (paths + the rolled-up
``verdict`` the loop branches on) and an aggregate ``neural_report.json``
manifest written next to the per-task reports.

Routing + on-the-fly TOML generation lives in :mod:`router`, organised around
the routing taxonomy (family ``embedding`` / ``categorical`` / ``none`` x
stimulus timing ``discrete`` / ``continuous`` x categorical response
``transient`` / ``induced``) crossed with a device front-end axis (fast-neural
``eeg`` / ``meg`` / ``ieeg`` / ``emg`` vs hemodynamic ``fmri``; ``fnirs`` is not
grounded yet).  Use :func:`router.select` (or the lower-level
:func:`router.classify`) from a built events DataFrame, or
:func:`router.build_validation` / :func:`router.to_validation_toml` from an
explicit ``(device, task)``.  Pass the resulting :class:`StudyValidation` as
``validation=`` to run a study that has no registered TOML yet; omit it to use
the registered TOML, exactly like the engine.
"""

import dataclasses
import json
import logging
import typing as tp
from pathlib import Path

from . import _utils
from .ascii_summary import render_ascii_report
from .config import StudyValidation, _merge_task_config
from .runner import validate_study
from .verdict import aggregate_task_verdicts

logger = logging.getLogger(__name__)

#: Verdicts that clear the gate without human attention.  Everything else
#: (``fail`` / ``alignment_suspect`` / ``latency_suspect`` / ``leakage_suspect``)
#: should park back on the issue / staging PR for a human.
_PASS_VERDICTS = frozenset({"ok"})


@dataclasses.dataclass
class TaskResult:
    """One task's verdict and the artifacts backing it."""

    task: str | None
    verdict: str
    summary_path: Path
    html_path: Path | None
    summary: dict[str, tp.Any]
    tier: str | None = None
    projection: str | None = None


@dataclasses.dataclass
class NeuralReportResult:
    """Structured result of a Neural Report run.

    The automation loop branches on :attr:`verdict` (and the :attr:`passed`
    convenience).  ``tasks`` carries the per-task breakdown for multi-task
    studies; for single-task studies it holds a single entry with
    ``task is None``.
    """

    study: str
    tier: str | None
    report_dir: Path
    verdict: str
    tasks: list[TaskResult]
    manifest_path: Path
    fields: dict[str, tp.Any]
    ascii_summary: str
    ascii_path: Path

    @property
    def passed(self) -> bool:
        """True when the rolled-up verdict clears the gate (``ok``)."""
        return self.verdict in _PASS_VERDICTS


def _collect_results(
    *,
    study: str,
    tier: str | None,
    output_dir: Path,
    slug: str,
    fields: dict[str, tp.Any],
    report_outputs: list[Path],
    validation: StudyValidation,
) -> NeuralReportResult:
    """Roll up only the report paths returned by this validation invocation.

    Neither key matching nor latest-on-disk selection can identify a run:
    configuration changes leave unrelated keys behind, and another invocation
    can render a newer snapshot of the same key before this one is collected.
    Missing or corrupt current records are errors, never stale fallbacks.
    Missing verdicts or configured results conservatively fail the OK gate.
    """
    if not report_outputs:
        raise ValueError(f"No current report outputs for {study}")
    tasks: list[TaskResult] = []
    task_records: list[tuple[dict[str, tp.Any], list[str]]] = []
    for html_path in report_outputs:
        summary_path = _utils.record_path_for(html_path)
        summary = _utils.read_current_report_record(html_path)
        task_name = summary.get("task")
        effective = validation
        if validation.tasks:
            if not isinstance(task_name, str) or task_name not in validation.tasks:
                raise ValueError(
                    f"Unknown task {task_name!r} in current report record {summary_path}"
                )
            effective = _merge_task_config(validation, validation.tasks[task_name])
        elif task_name is not None:
            raise ValueError(
                f"Unexpected task {task_name!r} in current report record {summary_path}"
            )
        directions = [
            direction
            for direction in ("decoding", "encoding")
            if getattr(effective, direction) is not None
        ]
        task_records.append((summary, directions))
        task_verdict = aggregate_task_verdicts([(summary, directions)])
        tasks.append(
            TaskResult(
                task=task_name,
                verdict=task_verdict,
                summary_path=summary_path,
                html_path=html_path,
                summary={**summary, "verdict": task_verdict},
                tier=summary.get("tier"),
                projection=summary.get("projection"),
            )
        )

    overall = aggregate_task_verdicts(task_records)

    manifest = {
        "study": study,
        "tier": tier,
        "verdict": overall,
        "passed": overall in _PASS_VERDICTS,
        "fields": fields,
        "tasks": [
            {
                "task": t.task,
                "tier": t.tier,
                "projection": t.projection,
                "verdict": t.verdict,
                "summary_path": str(t.summary_path),
                "html_path": str(t.html_path) if t.html_path is not None else None,
            }
            for t in tasks
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / f"{slug}_neural_report.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    ascii_summary = render_ascii_report(
        study=study,
        tier=tier,
        verdict=overall,
        task_summaries=[t.summary for t in tasks],
    )
    ascii_path = output_dir / f"{slug}_summary.txt"
    ascii_path.write_text(ascii_summary + "\n", encoding="utf-8")

    return NeuralReportResult(
        study=study,
        tier=tier,
        report_dir=output_dir,
        verdict=overall,
        tasks=tasks,
        manifest_path=manifest_path,
        fields=fields,
        ascii_summary=ascii_summary,
        ascii_path=ascii_path,
    )


def neural_report(
    study: str,
    *,
    output_dir: str | Path,
    validation: StudyValidation,
    cache_dir: str | Path | None = None,
    tier: str | None = None,
    study_folder: str | Path | None = None,
    query: str | None = None,
    infra: dict[str, tp.Any] | None = None,
    task: str | None = None,
    fields: dict[str, tp.Any] | None = None,
) -> NeuralReportResult:
    """Run a study's validation at *tier* and return its rolled-up verdict.

    Parameters
    ----------
    study : str
        Registered study name (case-insensitive), e.g. ``"Grootswagers2022Human"``.
    output_dir : str or Path
        Directory the per-task reports + the ``neural_report.json`` manifest are
        written under (see :func:`validate_study`).
    validation : StudyValidation
        The config to run, e.g. one built by :func:`route_study` (auto-routing)
        or loaded via :func:`~neuralreport.config.load_validation_file`.
    cache_dir : str or Path or None
        Shared exca/neuralset cache root, reused across tiers.
    tier : str or None
        A ``[tier.<name>]`` overlay declared in the study's validation TOML
        (e.g. ``"light"``, ``"full"``); ``None`` runs the base config.
    study_folder, query, infra, task
        Passed straight through to :func:`validate_study`.
    fields : dict or None
        Free-form study metadata (description, paper link, device, modality,
        target) recorded in the manifest for the PR body.  Does not affect the
        science.

    Returns
    -------
    NeuralReportResult
        Paths to the per-task artifacts plus the rolled-up :attr:`~NeuralReportResult.verdict`.
    """
    fields = dict(fields or {})
    logger.info("Neural Report: %s (tier=%s)", study, tier)
    report_outputs: list[Path] = []
    validate_study(
        name=study,
        output_dir=output_dir,
        study_folder=study_folder,
        cache_dir=cache_dir,
        query=query,
        infra=infra,
        task=task,
        tier=tier,
        validation=validation,
        report_outputs=report_outputs,
    )
    result = _collect_results(
        study=study,
        tier=tier if tier is not None else validation.default_tier,
        output_dir=Path(output_dir),
        slug=study.lower(),
        fields=fields,
        report_outputs=report_outputs,
        validation=validation,
    )
    logger.info("Neural Report verdict for %s: %s", study, result.verdict)
    return result
