# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Normal all-event-types runs assemble tabs from task reports, not extra fits."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from neuralreport import StudyValidation, cli, combine, runner
from neuralset.events.study import Study


@pytest.mark.parametrize("all_types", [False, True])
def test_cli_requests_automatic_tabs_only_for_all_event_types(
    monkeypatch, tmp_path, all_types
):
    fake_validation = StudyValidation()
    route = Mock(return_value=fake_validation)
    run = Mock()
    monkeypatch.setattr(cli, "route_study", route)
    monkeypatch.setattr(cli, "validate_study", run)
    args = ["validate", "Test2023Meg", "--output-dir", str(tmp_path), "--no-build-index"]
    if all_types:
        args.append("--all-event-types")
    cli.main(args)
    assert run.call_args.kwargs["tabbed_report"] is all_types


@pytest.mark.parametrize("tabbed,selected", [(True, None), (False, None), (True, "a")])
def test_runner_combines_existing_task_reports_without_extra_analysis(
    monkeypatch, tmp_path, tabbed, selected
):
    validation = StudyValidation.model_validate(
        {"tasks": {"a": {"event_type": "Word"}, "b": {"event_type": "Video"}}}
    )
    rendered = []
    outputs = []

    def task_report(**kwargs):
        rendered.append(kwargs["report_path"])
        return kwargs["report_path"]

    assemble = Mock(side_effect=lambda paths, output, **kw: Path(output))
    monkeypatch.setattr(runner, "_resolve_study_class", lambda name: Study)
    monkeypatch.setattr(runner, "_run_single_task", task_report)
    monkeypatch.setattr(combine, "combine_reports", assemble)
    path = runner.validate_study(
        "Test2023Meg",
        output_dir=tmp_path,
        validation=validation,
        study_folder=tmp_path,
        tabbed_report=tabbed,
        task=selected,
        report_outputs=outputs,
    )
    assert outputs == rendered
    assert len(rendered) == (1 if selected else 2)
    if tabbed and selected is None:
        assemble.assert_called_once()
        assert assemble.call_args.args[0] == rendered
        assert "_all_tasks_" in path.name
        assert path not in outputs
    else:
        assemble.assert_not_called()
        assert path == rendered[-1]


def test_failed_analysis_is_not_disguised_by_automatic_tabs(monkeypatch, tmp_path):
    validation = StudyValidation.model_validate(
        {"tasks": {"a": {"event_type": "Word"}, "b": {"event_type": "Video"}}}
    )
    monkeypatch.setattr(runner, "_resolve_study_class", lambda name: Study)
    monkeypatch.setattr(
        runner, "_run_single_task", Mock(side_effect=RuntimeError("score failed"))
    )
    assemble = Mock()
    monkeypatch.setattr(combine, "combine_reports", assemble)
    with pytest.raises(RuntimeError, match="score failed"):
        runner.validate_study(
            "Test2023Meg",
            output_dir=tmp_path,
            validation=validation,
            study_folder=tmp_path,
            tabbed_report=True,
        )
    assemble.assert_not_called()
