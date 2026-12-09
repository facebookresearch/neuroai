# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Invocation rollups tested with synthetic reports only, never study compute."""

import importlib
import json
from pathlib import Path

import pytest

from neuralreport._utils import record_path_for
from neuralreport.config import StudyValidation
from neuralreport.neural_report import _collect_results, neural_report

_VALIDATION = StudyValidation.model_validate(
    {"decoding": {}, "tasks": {"image": {}, "word": {}}}
)


def _write_report(
    output_dir: Path,
    *,
    task: str | None = "image",
    tier: str | None = "light",
    projection: str | None = "schaefer1000",
    stamp: str = "20260102T000000Z",
    verdict: str = "ok",
) -> Path:
    tokens = ["study", task, tier, projection, stamp, "validation"]
    path = output_dir / "study" / ("_".join(t for t in tokens if t) + ".html")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("<html/>", encoding="utf-8")
    record_path_for(path).write_text(
        json.dumps(
            {
                "task": task,
                "tier": tier,
                "projection": projection,
                "verdict": verdict,
                "analyses": {"decoding": {"n_subjects_scored": 3}},
                "index": {
                    "study": "Study",
                    "task": "Image",
                    "task_name": task,
                    "tier": tier,
                    "projection": projection,
                    "device": "fMRI",
                    "report": path.relative_to(output_dir).as_posix(),
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def _collect(
    output_dir: Path, paths: list[Path], validation: StudyValidation = _VALIDATION
):
    return _collect_results(
        study="Study",
        tier="light",
        output_dir=output_dir,
        slug="study",
        fields={},
        report_outputs=paths,
        validation=validation,
    )


@pytest.mark.parametrize(
    "stale",
    [
        {"projection": "fsaverage5"},
        {"tier": "full"},
        {"task": "removed_task"},
        {"task": "image", "stamp": "20260103T000000Z"},
    ],
    ids=["projection", "tier", "removed-task", "concurrent-same-key"],
)
def test_collect_results_uses_only_current_outputs(tmp_path: Path, stale: dict) -> None:
    current = _write_report(tmp_path)
    _write_report(tmp_path, verdict="fail", **stale)

    result = _collect(tmp_path, [current])

    assert result.passed and result.verdict == "ok"
    assert [t.html_path for t in result.tasks] == [current]
    (task,) = result.tasks
    assert (task.task, task.tier, task.projection) == ("image", "light", "schaefer1000")
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["tasks"] == [
        {
            "task": "image",
            "tier": "light",
            "projection": "schaefer1000",
            "verdict": "ok",
            "summary_path": str(record_path_for(current)),
            "html_path": str(current),
        }
    ]


def test_collect_results_rolls_up_all_current_tasks(tmp_path: Path) -> None:
    image = _write_report(tmp_path)
    word = _write_report(tmp_path, task="word", verdict="fail")
    result = _collect(tmp_path, [image, word])
    assert result.verdict == "fail" and not result.passed
    assert [t.task for t in result.tasks] == ["image", "word"]


def test_collect_results_preserves_single_report_identity(tmp_path: Path) -> None:
    path = _write_report(tmp_path, task=None, tier=None, projection=None)
    result = _collect(tmp_path, [path], StudyValidation.model_validate({"decoding": {}}))
    assert result.passed
    assert len(result.tasks) == 1
    assert result.tasks[0].task is None
    assert result.tasks[0].projection is None


@pytest.mark.parametrize("record", ["{", "[]"])
def test_collect_results_rejects_invalid_current_record(
    tmp_path: Path, record: str
) -> None:
    _write_report(tmp_path, stamp="20260101T000000Z")
    current = _write_report(tmp_path)
    record_path_for(current).write_text(record, encoding="utf-8")
    with pytest.raises(ValueError, match="current report record"):
        _collect(tmp_path, [current])
    assert not (tmp_path / "study_neural_report.json").exists()


def test_collect_results_rejects_missing_record(tmp_path: Path) -> None:
    _write_report(tmp_path, stamp="20260101T000000Z")
    missing = tmp_path / "study" / "missing_validation.html"
    missing.write_text("<html/>", encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot read current report record"):
        _collect(tmp_path, [missing])


def test_collect_results_rejects_missing_html(tmp_path: Path) -> None:
    path = tmp_path / "study" / "missing_validation.html"
    path.parent.mkdir()
    record_path_for(path).write_text('{"verdict": "ok"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Current report HTML is missing"):
        _collect(tmp_path, [path])


def test_collect_results_rejects_empty_output_capture(tmp_path: Path) -> None:
    _write_report(tmp_path)
    with pytest.raises(ValueError, match="No current report outputs"):
        _collect(tmp_path, [])


@pytest.mark.parametrize("selected", [None, "image"])
def test_neural_report_captures_invocation_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    selected: str | None,
) -> None:
    validation = StudyValidation.model_validate(
        {
            "default_tier": "light",
            "tier": {"light": {}},
            "tasks": {"image": {}, "word": {}},
            "decoding": {},
        }
    )
    _write_report(tmp_path, task="removed_task", verdict="fail")
    _write_report(tmp_path, projection="fsaverage5", verdict="fail")
    captures: list[list[Path]] = []

    def fake_validate(**kwargs) -> Path:
        assert kwargs["validation"] is validation
        assert kwargs["task"] == selected
        outputs = kwargs["report_outputs"]
        assert outputs == []
        captures.append(outputs)
        tasks = [selected] if selected else list(validation.tasks or {})
        for task in tasks:
            outputs.append(_write_report(tmp_path, task=task))
        _write_report(tmp_path, task=tasks[-1], stamp="20260103T000000Z", verdict="fail")
        return outputs[-1]

    monkeypatch.setattr(
        importlib.import_module("neuralreport.neural_report"),
        "validate_study",
        fake_validate,
    )
    for _ in range(2):
        result = neural_report(
            "Study", output_dir=tmp_path, validation=validation, task=selected
        )
        assert result.passed
        assert result.tier == "light"
        assert [t.task for t in result.tasks] == (
            [selected] if selected else ["image", "word"]
        )
    assert captures[0] is not captures[1]


@pytest.mark.parametrize(
    "missing",
    ["verdict", "unknown-verdict", "analysis", "zero-subjects", "bool-subjects"],
)
def test_collector_normalizes_incomplete_current_task(
    tmp_path: Path, missing: str
) -> None:
    image = _write_report(tmp_path)
    word = _write_report(tmp_path, task="word")
    path = record_path_for(word)
    record = json.loads(path.read_text(encoding="utf-8"))
    if missing == "verdict":
        del record["verdict"]
    elif missing == "unknown-verdict":
        record["verdict"] = "unknown"
    elif missing == "analysis":
        record["analyses"] = {}
    else:
        record["analyses"]["decoding"]["n_subjects_scored"] = (
            0 if missing == "zero-subjects" else True
        )
    path.write_text(json.dumps(record), encoding="utf-8")
    original = path.read_bytes()

    result = _collect(tmp_path, [image, word])

    assert result.verdict == "no_signal_check" and not result.passed
    assert [t.verdict for t in result.tasks] == ["ok", "no_signal_check"]
    assert result.tasks[1].summary["verdict"] == "no_signal_check"
    assert "VERDICT: no_signal_check" in result.ascii_summary
    assert "verdict: no_signal_check" in result.ascii_summary
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["tasks"][1]["verdict"] == "no_signal_check"
    assert not manifest["passed"]
    assert path.read_bytes() == original


@pytest.mark.parametrize("complete", [False, True])
def test_collector_uses_effective_task_directions(tmp_path: Path, complete: bool) -> None:
    validation = StudyValidation.model_validate(
        {
            "tasks": {
                "image": {"decoding": {}},
                "word": {"decoding": {}, "encoding": {}},
            },
        }
    )
    image = _write_report(tmp_path)
    word = _write_report(tmp_path, task="word")
    if complete:
        path = record_path_for(word)
        record = json.loads(path.read_text(encoding="utf-8"))
        record["analyses"]["encoding"] = {"n_subjects_scored": 3}
        path.write_text(json.dumps(record), encoding="utf-8")
    result = _collect(tmp_path, [image, word], validation)
    assert result.verdict == ("ok" if complete else "no_signal_check")
    assert result.tasks[0].verdict == "ok"
    assert result.passed is complete


def test_collector_needs_configured_analysis_for_ok(tmp_path: Path) -> None:
    path = _write_report(tmp_path, task=None)
    result = _collect(tmp_path, [path], StudyValidation())
    assert result.verdict == "no_signal_check" and not result.passed


@pytest.mark.parametrize("task", [None, "removed", 7])
def test_collector_rejects_unknown_task_identity(tmp_path: Path, task: object) -> None:
    path = _write_report(tmp_path)
    record_path = record_path_for(path)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["task"] = task
    record_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown task.*current report record"):
        _collect(tmp_path, [path])


def test_collector_rejects_named_task_for_single_config(tmp_path: Path) -> None:
    path = _write_report(tmp_path)
    with pytest.raises(ValueError, match="Unexpected task.*current report record"):
        _collect(tmp_path, [path], StudyValidation.model_validate({"decoding": {}}))
