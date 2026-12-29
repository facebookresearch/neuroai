# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import json
import subprocess
import typing as tp
from pathlib import Path

import helpers
import pytest

from neuralreport import (
    StudyValidation,
    _output,
    _utils,
    runner,
    single_file,
    study_explorer,
)
from neuralreport import cli as neuralreport_cli
from neuralreport.cli import _export
from neuralreport.cli.serve import _make_handler
from neuralreport.router.build import _FMRI_PROJECTIONS

if tp.TYPE_CHECKING:
    import pytest_mock


def test_projection_choices_match_router_registry() -> None:
    parser = argparse.ArgumentParser()
    neuralreport_cli._add_validate_arguments(parser)
    selector = next(action for action in parser._actions if action.dest == "projection")
    assert selector.choices is not None
    assert tuple(selector.choices) == _FMRI_PROJECTIONS


def test_cli_infra_override_includes_gpus_and_constraint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, tp.Any] = {}

    def fake_validate(name: str, **kwargs: tp.Any) -> str:
        captured.update(kwargs["infra"] or {})
        return name

    monkeypatch.setattr(neuralreport_cli, "validate_study", fake_validate)
    monkeypatch.setattr(neuralreport_cli, "route_study", lambda name, **kw: object())
    neuralreport_cli.main(
        [
            "validate",
            "Test2023Meg",
            "--cluster",
            "slurm",
            "--slurm-gpus-per-node",
            "1",
            "--slurm-constraint",
            "volta32gb",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert captured["gpus_per_node"] == 1
    assert captured["slurm_constraint"] == "volta32gb"
    assert captured["cluster"] == "slurm"


def test_cli_slurm_placement_flags_and_site_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: list[dict[str, tp.Any]] = []

    def fake_validate(name: str, **kwargs: tp.Any) -> str:
        captured.append(dict(kwargs["infra"] or {}))
        return name

    monkeypatch.setattr(neuralreport_cli, "validate_study", fake_validate)
    monkeypatch.setattr(neuralreport_cli, "route_study", lambda name, **kw: object())
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_PARTITION", "cpu")
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_QOS", "cpu_qos")
    base = [
        "validate",
        "Test2023Meg",
        "--cluster",
        "slurm",
        "--output-dir",
        str(tmp_path),
    ]
    neuralreport_cli.main(base)
    neuralreport_cli.main(base + ["--slurm-qos", "q", "--slurm-account", "a"])
    neuralreport_cli.main(base + ["--slurm-gpu-partition", "gp", "--slurm-gpu-qos", "gq"])
    site_only, explicit, gpu_only = captured
    assert not {"slurm_partition", "slurm_qos", "slurm_account"} & set(site_only), (
        "site variables are a per-job CPU / GPU fallback: in the run-wide infra they "
        "would pin GPU jobs to the CPU partition"
    )
    assert explicit["slurm_qos"] == "q"
    assert explicit["slurm_account"] == "a"
    assert (gpu_only["slurm_gpu_partition"], gpu_only["slurm_gpu_qos"]) == ("gp", "gq")
    assert "slurm_qos" not in gpu_only


def test_cli_batch_continues_on_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[str] = []

    def fake_validate(name: str, **kwargs: object) -> str:
        calls.append(name)
        if name == "B":
            raise RuntimeError("boom")
        return name

    # These are synthetic study names, not entries in the installed catalog.
    monkeypatch.setattr(neuralreport_cli, "_canonicalize_study_names", list)
    monkeypatch.setattr(neuralreport_cli, "route_study", lambda name, **kw: None)
    monkeypatch.setattr(neuralreport_cli, "validate_study", fake_validate)
    with pytest.raises(SystemExit) as exc:
        neuralreport_cli.main(["validate", "A", "B", "C", "--output-dir", str(tmp_path)])
    assert exc.value.code == 1
    assert calls == ["A", "B", "C"], "one failure does not stop the rest"
    out = capsys.readouterr().out
    assert "2/3 succeeded" in out
    assert "B: boom" in out


@pytest.mark.parametrize(
    "args",
    [
        ["A", "B", "--task", "hfo"],  # --task needs a single study
        ["--config", "x.toml", "--jobs", "4"],  # rejected before loading the file
    ],
)
def test_cli_rejects_incompatible_flags(tmp_path: Path, args: list[str]) -> None:
    with pytest.raises(SystemExit):
        neuralreport_cli.main(["validate", *args, "--output-dir", str(tmp_path)])


@pytest.mark.parametrize("extra", [[], ["--jobs", "3"]])
def test_cli_dry_run_prints_plan_and_does_not_execute(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
) -> None:
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        neuralreport_cli, "route_study", lambda name, **kw: calls.append(("route", name))
    )
    monkeypatch.setattr(
        neuralreport_cli, "validate_study", lambda name, **kw: calls.append(("run", name))
    )
    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()
    (configs_dir / "s1.toml").write_text(
        'study_name = "S1"\nevent_type = "Word"\n', encoding="utf-8"
    )
    neuralreport_cli.main(
        ["validate", "S1", "--dry-run", "--output-dir", str(tmp_path), *extra]
    )
    out = capsys.readouterr().out
    msg = "an events-free preview (no media probe), whatever --jobs"
    assert calls == [], msg
    assert "S1" in out
    assert "tier:" in out and "report:" in out, "the plan's tier and paths"
    msg = "a routed config from a prior run is echoed verbatim"
    assert 'event_type = "Word"' in out, msg
    assert "auto-projection" not in out
    assert "<resolved-key>_<stamp>_validation.html" in out


def test_dry_run_lists_effective_task_projection_paths(tmp_path, capsys) -> None:
    config = tmp_path / "tasks.toml"
    config.write_text(
        'study_name = "Test2023Meg"\n'
        "[tasks.video]\n"
        '[tasks.video.neuro]\nname = "FmriExtractor"\n'
        '[tasks.video.neuro.projection]\nname = "SurfaceProjector"\nmesh = "fsaverage5"\n'
        "[tasks.action]\n"
        '[tasks.action.neuro]\nname = "FmriExtractor"\n'
        '[tasks.action.neuro.projection]\nname = "AtlasProjector"\natlas = "schaefer_2018"\n'
        "[tasks.action.neuro.projection.atlas_kwargs]\nn_rois = 1000\n",
        encoding="utf-8",
    )
    neuralreport_cli.main(
        ["--config", str(config), "--dry-run", "--output-dir", str(tmp_path)]
    )
    printed = capsys.readouterr().out
    assert "test2023meg_video_fs5_<stamp>_validation.html" in printed
    assert "test2023meg_action_schaefer1000_<stamp>_validation.html" in printed
    assert "task-projection" not in printed


def test_cli_dry_run_placement_applies_explicit_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_PARTITION", "cpu")
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_QOS", "cpu_qos")
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_GPU_PARTITION", "gpu")
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_GPU_QOS", "gpu_qos")
    base = ["validate", "S1", "--dry-run", "--output-dir", str(tmp_path)]
    neuralreport_cli.main([*base, "--cluster", "slurm"])
    out = capsys.readouterr().out
    assert "cpu jobs:     slurm_partition=cpu slurm_qos=cpu_qos" in out
    assert "gpu jobs:     slurm_partition=gpu slurm_qos=gpu_qos" in out
    neuralreport_cli.main([*base, "--cluster", "slurm", "--slurm-qos", "q"])
    out = capsys.readouterr().out
    msg = "the jobs' placement: explicit values win"
    assert "cpu jobs:     slurm_partition=cpu slurm_qos=q" in out, msg
    assert "gpu jobs:     slurm_partition=gpu slurm_qos=q" in out, msg
    neuralreport_cli.main([*base, "--cluster", "slurm", "--slurm-gpu-qos", "gq"])
    out = capsys.readouterr().out
    msg = "GPU-only overrides leave CPU jobs on their own placement"
    assert "cpu jobs:     slurm_partition=cpu slurm_qos=cpu_qos" in out, msg
    assert "gpu jobs:     slurm_partition=gpu slurm_qos=gq" in out


def test_cli_jobs_runs_parallel_subprocesses(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mocker: "pytest_mock.MockerFixture",
) -> None:
    configs = {
        "Scored": StudyValidation.model_validate({"decoding": {}}),
        "Metadata": StudyValidation(),
    }
    marker = '<div class="toc-group-label">Results</div>'
    for name in ("Metadata", "Missing"):
        slug = name.lower()
        rel = helpers.report_rel(f"{slug}_full", "20260101T000000Z")
        path = tmp_path / rel
        path.parent.mkdir()
        path.write_text(marker, encoding="utf-8")
        helpers.write_record(tmp_path, f"{slug}_full", {"study": name, "report": rel})

    def task_report(*, name, report_path, task=None, tier=None, invocation_id, **kwargs):
        report_path.parent.mkdir(exist_ok=True)
        report_path.write_text(
            marker if name == "Metadata" else "<html/>", encoding="utf-8"
        )
        _utils.write_json_atomic(
            _utils.record_path_for(report_path),
            {
                "study": name,
                "task": task,
                "tier": tier,
                "projection": None,
                "invocation_id": invocation_id,
                "verdict": "fail" if name == "Scored" else "no_signal_check",
                "analyses": {"decoding": {"n_subjects_scored": 3}}
                if name == "Scored"
                else {},
            },
        )
        return report_path

    def child(cmd, *, stdout, stderr):
        study = cmd[4]
        code = 0
        if study == "Crash":
            stdout.write("RuntimeError: crashed\n")
            code = 2
        elif study != "Missing":
            neuralreport_cli.main(cmd[3:])
        return subprocess.CompletedProcess(cmd, code)

    monkeypatch.setattr(neuralreport_cli, "_canonicalize_study_names", list)
    monkeypatch.setattr(neuralreport_cli, "route_study", lambda name, **kw: configs[name])
    monkeypatch.setattr(runner, "_resolve_study_class", lambda name: type(name, (), {}))
    monkeypatch.setattr(runner, "_run_single_task", task_report)
    monkeypatch.setattr(subprocess, "run", child)
    build = mocker.patch("neuralreport.index.build_index")
    flags = [
        "--jobs",
        "2",
        "--output-dir",
        str(tmp_path),
        "--study-folder",
        str(tmp_path),
    ]
    with pytest.raises(SystemExit) as exc:
        neuralreport_cli.main(
            ["validate", "Scored", "Metadata", "Missing", "Crash", *flags]
        )
    assert exc.value.code == 1
    assert "1 ok, 1 empty, 2 failed (of 4)" in capsys.readouterr().out
    build.assert_called_once()

    logs = tmp_path / "logs"
    latest = logs / "validation_summary.json"
    first = json.loads(latest.read_text(encoding="utf-8"))
    first_path = logs / f"validation_summary-{first['invocation_id']}.json"
    assert (
        first["total"],
        first["n_succeeded"],
        first["n_empty"],
        first["n_failed"],
    ) == (4, 1, 1, 2)
    assert (first["succeeded"], first["empty"]) == (["Scored"], ["Metadata"])
    assert first["failed"] == [
        {"study": "Missing", "error": "Missing or unreadable current validation receipt"},
        {"study": "Crash", "error": "RuntimeError: crashed"},
    ]
    scored, metadata = first["receipts"]
    for receipt, has_results in ((scored, True), (metadata, False)):
        (report,) = receipt["reports"]
        record_path = Path(report["record_path"])
        assert record_path == _utils.record_path_for(report["report_path"])
        assert (
            json.loads(record_path.read_text(encoding="utf-8"))["invocation_id"]
            == receipt["invocation_id"]
        )
        assert report["has_results"] is has_results

    neuralreport_cli.main(["validate", "Metadata", *flags])
    second = json.loads(latest.read_text(encoding="utf-8"))
    assert (second["n_succeeded"], second["n_empty"], second["n_failed"]) == (0, 1, 0)
    assert second["invocation_id"] != first["invocation_id"]
    assert json.loads(first_path.read_text(encoding="utf-8")) == first


class _StubManifest:
    files: "list[tp.Any]" = []
    legacy_no_graph: "list[str]" = []
    other_cache_root: "list[str]" = []
    unsafe_paths: "list[str]" = []

    def total_bytes(self) -> int:
        return 0


def test_cli_export_rebuilds_the_index(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[tp.Any, tp.Any, dict[str, Path]]] = []
    collections: list[dict[str, tp.Any]] = []
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    roots = {"0" * 16: relocated, "1" * 16: tmp_path}

    def build(
        output_dir: tp.Any, cache_dir: tp.Any = None, *, resource_roots: dict[str, Path]
    ) -> None:
        calls.append((output_dir, cache_dir, resource_roots))
        if len(calls) > 1:
            raise RuntimeError("boom")

    def collect(*args: tp.Any, **kwargs: tp.Any) -> _StubManifest:
        collections.append(kwargs)
        return _StubManifest()

    monkeypatch.setattr("neuralreport.index.build_index", build)
    monkeypatch.setattr("neuralreport.export.collect_export_files", collect)
    export = [
        "export",
        "--output-dir",
        str(tmp_path),
        "--cache-dir",
        str(tmp_path / "default"),
    ]
    for root_id, directory in roots.items():
        export.extend(["--resource-root", f"{root_id}={directory}"])
    neuralreport_cli.main(export)
    msg = "index.html is rebuilt before collecting files"
    assert calls == [(str(tmp_path), str(tmp_path / "default"), roots)], msg
    neuralreport_cli.main([*export, "--no-build-index"])
    assert len(calls) == 1, "--no-build-index skips it"
    neuralreport_cli.main(export)  # a failed rebuild is logged, the export goes on
    assert len(calls) == 2
    assert [item["resource_roots"] for item in collections] == [roots] * 3
    monkeypatch.setattr(_export, "_write_single_files", lambda *args, **kwargs: [])
    neuralreport_cli.main(
        ["export", "--output-dir", str(tmp_path), "--single-file", "--no-build-index"]
    )
    assert [item["resource_roots"] for item in collections[-2:]] == [{}, {}]


def test_cli_export_builds_explorer_before_index_and_collection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = []
    config = tmp_path / "explorer.toml"
    config.write_text(
        'title = "Test explorer"\npackages = ["test_studies"]\n', encoding="utf8"
    )

    generated_fragment = '<div id="study-explorer">Generated catalog</div>'

    def build(output_dir, *, config=None):
        calls.append(("explorer", output_dir, config))
        return generated_fragment

    def collect(*args, **kwargs):
        calls.append(("collect", kwargs["resource_roots"]))
        return _StubManifest()

    monkeypatch.setattr(study_explorer, "build_explorer", build)
    monkeypatch.setattr(
        "neuralreport.index.build_index",
        lambda *args, **kwargs: calls.append(("index", kwargs)),
    )
    monkeypatch.setattr("neuralreport.export.collect_export_files", collect)
    neuralreport_cli.main(
        [
            "export",
            "--output-dir",
            str(tmp_path),
            "--build-explorer",
            "--explorer-config",
            str(config),
            "--resource-root",
            f"{'0' * 16}={tmp_path}",
            "--json",
        ]
    )
    assert [item[0] for item in calls] == ["explorer", "index", "collect"]
    assert calls[0][1:] == (
        str(tmp_path),
        {"title": "Test explorer", "packages": ["test_studies"]},
    )
    roots = {"0" * 16: tmp_path}
    assert calls[1] == (
        "index",
        {"resource_roots": roots, "trusted_explorer_html": generated_fragment},
    )
    assert calls[2] == ("collect", roots)
    assert json.loads(capsys.readouterr().out)["files"] == []

    calls.clear()
    neuralreport_cli.main(["export", "--output-dir", str(tmp_path), "--json"])
    assert calls == [("index", {"resource_roots": {}}), ("collect", {})]
    assert json.loads(capsys.readouterr().out)["files"] == []


def test_cli_publish_passes_resource_roots_without_changing_default_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mocker: "pytest_mock.MockerFixture"
) -> None:
    monkeypatch.setenv("NEURALREPORT_CACHE_DIR", str(tmp_path / "default"))
    publish = mocker.patch("neuralreport.publish.publish")
    publish.return_value.to_dict.return_value = {}
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    roots = {"0" * 16: relocated, "1" * 16: tmp_path}
    argv = ["publish", "--output-dir", str(tmp_path), "--to", "file:///unused", "--json"]
    for root_id, directory in roots.items():
        argv.extend(["--resource-root", f"{root_id}={directory}"])
    neuralreport_cli.main(argv)
    publish.assert_called_once()
    assert publish.call_args.args == (
        str(tmp_path),
        "file:///unused",
        str(tmp_path / "default"),
    )
    assert publish.call_args.kwargs["resource_roots"] == roots


@pytest.mark.parametrize("command", ["export", "publish"])
def test_cli_invalid_resource_root_stops_before_writes(
    tmp_path: Path, command: str, mocker: "pytest_mock.MockerFixture"
) -> None:
    build = mocker.patch("neuralreport.index.build_index")
    collect = mocker.patch("neuralreport.export.collect_export_files")
    publish = mocker.patch("neuralreport.publish.publish")
    for binding, error in (
        ("not-a-binding", "--resource-root expects ROOT_ID=PATH"),
        (f"{'0' * 16}\n={tmp_path}", "Invalid report-resource root ID"),
    ):
        argv = [command, "--output-dir", str(tmp_path), "--resource-root", binding]
        if command == "publish":
            argv.extend(["--to", "file:///unused"])
        with pytest.raises(SystemExit, match=error):
            neuralreport_cli.main(argv)
        build.assert_not_called()
        collect.assert_not_called()
        publish.assert_not_called()


def test_cli_explorer_errors_stop_export_before_collection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = []
    config = tmp_path / "explorer.toml"
    config.write_text('title = "Example"\n', encoding="utf8")
    monkeypatch.setattr(
        study_explorer, "build_explorer", lambda *args, **kwargs: calls.append("explorer")
    )
    monkeypatch.setattr(
        "neuralreport.index.build_index", lambda *args, **kwargs: calls.append("index")
    )
    monkeypatch.setattr(
        "neuralreport.export.collect_export_files",
        lambda *args, **kwargs: calls.append("collect"),
    )
    base = ["export", "--output-dir", str(tmp_path)]
    for flags, error in (
        (["--explorer-config", str(config)], "--explorer-config requires"),
        (["--build-explorer", "--no-build-index"], "--build-explorer requires"),
        (
            ["--single-file", "--resource-root", f"{'0' * 16}={tmp_path}"],
            "--single-file cannot be combined with --resource-root",
        ),
    ):
        with pytest.raises(SystemExit, match=error):
            neuralreport_cli.main([*base, *flags])
        assert not calls

    config.write_text("title = [", encoding="utf8")
    with pytest.raises(ValueError):
        neuralreport_cli.main(
            [*base, "--build-explorer", "--explorer-config", str(config)]
        )
    assert not calls

    def fail(*args, **kwargs):
        raise RuntimeError("explicit build failed")

    monkeypatch.setattr(study_explorer, "build_explorer", fail)
    with pytest.raises(RuntimeError, match="explicit build failed"):
        neuralreport_cli.main([*base, "--build-explorer"])
    assert not calls
    monkeypatch.setattr(
        study_explorer, "build_explorer", lambda *args, **kwargs: calls.append("explorer")
    )
    monkeypatch.setattr("neuralreport.index.build_index", fail)
    with pytest.raises(RuntimeError, match="explicit build failed"):
        neuralreport_cli.main([*base, "--build-explorer"])
    assert calls == ["explorer"]


@pytest.mark.parametrize(
    "problem, error",
    [
        ("missing-task", "current task outputs"),
        ("missing-record", "Cannot read current report record"),
        ("old-record", "does not match the current invocation"),
        ("missing-summary", "Missing structured validation result"),
        ("missing-score", "Missing scored encoding results"),
        ("missing-prediction", "Missing scored connectivity results"),
    ],
)
def test_study_receipt_requires_all_current_results(
    tmp_path: Path, problem: str, error: str
) -> None:
    validation = StudyValidation.model_validate(
        {"tasks": {"a": {"encoding": {}}, "b": {}}, "default_tier": "light"}
    )
    if problem == "missing-prediction":
        validation = StudyValidation.model_validate(
            {"connectivity": {"target_field": "label", "target_type": "categorical"}}
        )
    path = tmp_path / "current.html"
    path.write_text("<html/>", encoding="utf-8")
    receipt = tmp_path / "invocation.json"
    record_path = _utils.record_path_for(path)
    record = {
        "study": "Study",
        "task": "a" if validation.tasks else None,
        "tier": validation.default_tier,
        "projection": None,
        "invocation_id": "prior" if problem == "old-record" else receipt.stem,
        "verdict": "ok",
        "analyses": {"encoding": {"n_subjects_scored": 0}},
        "connectivity_result": {"n_subjects": 4, "predicted": False},
    }
    if problem == "missing-summary":
        record.pop("analyses")
    if problem != "missing-record":
        _utils.write_json_atomic(record_path, record)
    task = None if problem == "missing-task" else "a"
    with pytest.raises(ValueError, match=error):
        neuralreport_cli._write_study_receipt(
            receipt, "Study", validation, task, None, [path]
        )
    assert not receipt.exists()


def test_cli_defaults_to_routing(
    tmp_path: Path, mocker: "pytest_mock.MockerFixture"
) -> None:
    route = mocker.patch.object(neuralreport_cli, "route_study", return_value="ROUTED")
    run = mocker.patch.object(neuralreport_cli, "validate_study")
    neuralreport_cli.main(
        [
            "Demo2025Eeg",
            "--output-dir",
            str(tmp_path),
            "--no-build-index",
            "--no-log-file",
        ]
    )
    route.assert_called_once()
    assert route.call_args.args[0] == "Demo2025Eeg"
    msg = "the routed config is written beside the report"
    assert route.call_args.kwargs["output_dir"] == str(tmp_path), msg
    run.assert_called_once()
    msg = "a bare study auto-routes, then validates the routed config"
    assert run.call_args.kwargs["validation"] == "ROUTED", msg


def test_cli_config_bypass(tmp_path: Path, mocker: "pytest_mock.MockerFixture") -> None:
    route = mocker.patch.object(neuralreport_cli, "route_study")
    run = mocker.patch.object(neuralreport_cli, "validate_study")
    loader = mocker.patch.object(
        neuralreport_cli, "load_validation_file", return_value=("FromFile", "CFG")
    )
    neuralreport_cli.main(
        [
            "--config",
            "my.toml",
            "--output-dir",
            str(tmp_path),
            "--no-build-index",
            "--no-log-file",
        ]
    )
    loader.assert_called_once_with("my.toml")
    route.assert_not_called()
    run.assert_called_once()
    assert run.call_args.kwargs["name"] == "FromFile"
    assert run.call_args.kwargs["validation"] == "CFG"


@pytest.mark.parametrize(
    "argv, handler",
    [(["serve", "--output-dir", "."], "serve"), (["index"], "index"), ([], "serve")],
)
def test_cli_subcommands_not_swallowed_by_implicit_validate(
    argv: list[str], handler: str, mocker: "pytest_mock.MockerFixture"
) -> None:
    handlers = {
        "serve": mocker.patch.object(neuralreport_cli, "_run_serve"),
        "index": mocker.patch.object(neuralreport_cli, "_run_index"),
    }
    validate = mocker.patch.object(neuralreport_cli, "_run_validate")
    neuralreport_cli.main(argv)
    msg = "validate is prepended only to unknown first tokens; bare runs serve"
    handlers[handler].assert_called_once()
    assert not validate.called, msg


def test_serve_handler_maps_the_virtual_cache_prefix(tmp_path: Path) -> None:
    out, cache = tmp_path / "out", tmp_path / "cache"
    out.mkdir()

    def translate(cache_root: "Path | None", url: str) -> Path:
        cls = _make_handler(out, cache_root).func  # type: ignore[attr-defined]
        handler = cls.__new__(cls)
        handler.directory = str(out)
        return Path(handler.translate_path(url))

    assert translate(cache, "/_cache/fig/a.svg?v=1") == cache.resolve() / "fig" / "a.svg"
    assert translate(cache, "/foo/report.html") == out / "foo" / "report.html"
    msg = "the base handler collapses .. first, so nothing escapes the served tree"
    assert translate(cache, "/_cache/../../etc/passwd") == out / "etc" / "passwd", msg
    assert translate(None, "/_cache/fig/a.svg") == out / "_cache" / "fig" / "a.svg"


@pytest.mark.parametrize("cache_choice", ["explicit", "environment"])
def test_single_file_export_converts_external_cache_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache_choice: str
) -> None:
    output, cache = tmp_path / "reports", tmp_path / "cache"
    source = output / "study" / "study_validation.html"
    (cache / "figures").mkdir(parents=True)
    (cache / "figures" / "score.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><text>valid-score</text></svg>',
        encoding="utf8",
    )
    helpers.record_cache_dependencies(
        output,
        cache,
        ["figures"],
        html='<html><body><img src="../_cache/figures/score.svg"></body></html>',
    )
    selected_caches: list[str] = []
    resource_reads: list[str] = []
    writer = single_file.write_single_file
    reader = _output.read_bytes_at

    def convert(path: Path, *args: tp.Any, **kwargs: tp.Any) -> Path:
        selected_caches.append(kwargs["cache_dir"])
        return writer(path, *args, **kwargs)

    def read_resource(parent_fd: int, name: str) -> bytes:
        resource_reads.append(name)
        return reader(parent_fd, name)

    monkeypatch.setattr(single_file, "write_single_file", convert)
    monkeypatch.setattr(_output, "read_bytes_at", read_resource)
    if cache_choice == "environment":
        monkeypatch.setenv("NEURALREPORT_CACHE_DIR", str(cache))
    row = _export._convert_single_file(
        argparse.Namespace(path=source, rel_path="study/study_validation.html"),
        None,
        output,
        cache_dir=str(cache) if cache_choice == "explicit" else None,
    )
    assert selected_caches == [str(cache.resolve())]
    assert "score.svg" in resource_reads
    assert row["error"] is None
    assert "data:image/svg+xml;base64," in Path(row["path"]).read_text("utf8")
