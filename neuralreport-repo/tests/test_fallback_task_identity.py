# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Actual task identity survives unavailable summaries and shared display labels."""

import json
from unittest.mock import Mock

import pytest
from lxml import html
from test_combine import source
from test_runner import _stub_single_task_deps

from neuralreport import StudyValidation, combine, runner
from neuralreport._utils import record_path_for
from neuralreport.neural_report import _collect_results
from neuralset.events import study


@pytest.mark.parametrize("missing", [False, True])
def test_combine_fallback_prefers_machine_task_name(tmp_path, missing):
    names = ["read_images", "watch_images"]
    paths = [source(tmp_path, name) for name in names]
    originals = {}
    for path, name in zip(paths, names):
        record_path = record_path_for(path)
        record = json.loads(record_path.read_text("utf8"))
        if missing:
            record.pop("task", None)
        else:
            record["task"] = None
        record["index"]["task"] = "Image"
        record["index"]["task_name"] = name
        record_path.write_text(json.dumps(record), encoding="utf-8")
        originals[record_path] = record_path.read_bytes()
    output = tmp_path / "study" / "combined_validation.html"
    combine.combine_reports(paths, output, served_root=tmp_path)
    record = json.loads(record_path_for(output).read_text("utf8"))
    assert [item["task"] for item in record["sources"]] == names
    tree = html.fromstring(output.read_text("utf8"))
    assert tree.xpath("//*[@role='tab']/@data-task") == ["read-images", "watch-images"]
    assert all(path.read_bytes() == data for path, data in originals.items())


@pytest.mark.parametrize("missing_index", [False, True])
def test_summary_failure_keeps_runner_collector_and_combine_task_identity(
    tmp_path, monkeypatch, caplog, missing_index
):
    _stub_single_task_deps(monkeypatch, score_failures=[])
    names = ["read_images", "watch_images"]
    templates = {name: source(tmp_path, name).read_text("utf8") for name in names}
    summary = Mock(side_effect=ValueError("synthetic summary failure"))
    monkeypatch.setattr(runner.verdict, "build_summary", summary)
    validation = StudyValidation.model_validate(
        {
            "event_type": "Image",
            "neuro": {
                "name": "FmriExtractor",
                "projection": {
                    "name": "AtlasProjector",
                    "atlas": "schaefer_2018",
                    "atlas_kwargs": {"n_rois": 1000},
                },
            },
            "decoding": {},
            "encoding": {},
        }
    )

    def render(study_cls, effective, path, **kwargs):
        name = next(name for name in names if name in path.name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(templates[name], encoding="utf-8")
        if not missing_index:
            kwargs["record_out"].update(
                {
                    "index": {
                        "study": "Test2023Meg",
                        "task": "Image",
                        "task_name": "stale",
                        "device": "fMRI",
                        "tier": "light",
                        "tier_query": None,
                        "report": path.relative_to(tmp_path).as_posix(),
                    },
                    "cache_deps": {
                        "cache_root": runner.cache_graph.cache_root_id(
                            tmp_path / ".cache"
                        ),
                        "complete": True,
                        "owned": {},
                        "top_level": [],
                        "branches": [],
                    },
                }
            )
        return path

    monkeypatch.setattr(runner, "generate_report", render)
    paths = []
    for name in names:
        path = (
            tmp_path
            / "test2023meg"
            / f"test2023meg_{name}_20261107T172400Z_validation.html"
        )
        runner._run_single_task(
            name="Test2023Meg",
            study_cls=study.STUDIES["Test2023Meg"],
            validation=validation,
            report_path=path,
            output_dir=tmp_path,
            study_folder=tmp_path,
            cache_path=tmp_path / ".cache",
            query=None,
            infra=None,
            generated_at="2026-11-07T17:24:00Z",
            invocation_id="synthetic-summary-failure-invocation",
            task=name,
            tier="light",
        )
        paths.append(path)
        record = json.loads(record_path_for(path).read_text("utf8"))
        assert record["task"] == record["index"]["task_name"] == name
        assert record["index"]["task"] == "Image"
        assert "verdict" not in record
    assert summary.call_count == 2
    assert any(
        "Failed to build summary.json" in record.message for record in caplog.records
    )
    config = validation.model_copy(
        update={
            "tasks": StudyValidation.model_validate(
                {"tasks": {name: {} for name in names}}
            ).tasks
        }
    )
    result = _collect_results(
        study="Test2023Meg",
        tier="light",
        output_dir=tmp_path,
        slug="test2023meg",
        fields={},
        report_outputs=paths,
        validation=config,
    )
    assert [task.task for task in result.tasks] == names
    assert result.verdict == "no_signal_check" and not result.passed
    output = tmp_path / "test2023meg" / "combined_validation.html"
    combine.combine_reports(paths, output, served_root=tmp_path)
    record = json.loads(record_path_for(output).read_text("utf8"))
    assert [item["task"] for item in record["sources"]] == names
    assert record["verdict"] == "no_signal_check"
