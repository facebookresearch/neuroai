# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Same-second reports must share invocation and complete effective query."""

import json
from unittest.mock import Mock

import pytest
from test_combine import source

from neuralreport import runner
from neuralreport._utils import record_path_for
from neuralreport.combine import combine_reports


@pytest.mark.parametrize(
    "field,value",
    [("effective_query", "subject_index == 9"), ("invocation_id", "another-call")],
)
def test_same_second_does_not_authorize_mismatched_cohort(
    tmp_path, monkeypatch, field, value
):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    sidecar = record_path_for(paths[1])
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    record[field] = value
    sidecar.write_text(json.dumps(record), encoding="utf-8")
    from neuralreport import combine

    publish = Mock(side_effect=AssertionError("Mismatched cohorts must not publish"))
    monkeypatch.setattr(combine, "_write_presentation", publish)
    with pytest.raises(ValueError, match="must share"):
        combine_reports(
            paths, tmp_path / "study" / "combined_validation.html", served_root=tmp_path
        )
    assert not publish.called


@pytest.mark.parametrize("field", ["invocation_id", "effective_query"])
def test_missing_cohort_proof_is_rejected(tmp_path, field):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    sidecar = record_path_for(paths[1])
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    record.pop(field)
    sidecar.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="require invocation_id and effective_query"):
        combine_reports(
            paths, tmp_path / "study" / "combined_validation.html", served_root=tmp_path
        )


def test_runner_passes_shared_invocation_and_full_task_query(tmp_path, monkeypatch):
    from neuralreport.config import StudyValidation
    from neuralset.events import study

    assert study.STUDIES["Test2023Meg"].__name__ == "Test2023Meg"
    cfg = StudyValidation.model_validate(
        {
            "neuro": {"name": "EegExtractor"},
            "tier": {"light": {"query": "subject_index < 3"}},
            "default_tier": "light",
            "tasks": {"first": {}, "second": {"query": "condition == 'test'"}},
        }
    )
    calls = []

    def run(**kw):
        calls.append(kw)
        return kw["report_path"]

    monkeypatch.setattr(runner, "_run_single_task", run)
    runner.validate_study(
        "Test2023Meg",
        validation=cfg,
        output_dir=tmp_path,
        study_folder=tmp_path,
        query="subject != 'excluded'",
        build_index=False,
    )
    assert len(calls) == 2
    assert calls[0]["invocation_id"] == calls[1]["invocation_id"]
    assert len(calls[0]["invocation_id"]) == 32
    assert "subject != 'excluded'" in calls[0]["query"]
    assert "subject_index < 3" in calls[0]["query"]
    assert "condition == 'test'" in calls[1]["query"]
    first = calls[0]["invocation_id"]
    calls.clear()
    runner.validate_study(
        "Test2023Meg",
        validation=cfg,
        output_dir=tmp_path,
        study_folder=tmp_path,
        build_index=False,
    )
    assert calls[0]["invocation_id"] != first
