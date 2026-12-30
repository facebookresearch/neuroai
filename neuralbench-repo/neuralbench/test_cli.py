# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import json
import shutil
import typing as tp
import warnings
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from exca import ConfDict

import neuralset as ns
from neuralset.base import MissingRequirementError

from . import cli, config_manager, experiment_config, registry


@pytest.mark.parametrize(
    "cluster,account,qos",
    [(None, "lab", "gpu_high"), ("auto", "", ""), ("slurm", "a", "q")],
)
@pytest.mark.usefixtures("slurm_available")
def test_cluster_config_wires_all_infra_clusters(
    patch_config: Callable[..., None], cluster: str | None, account: str, qos: str
) -> None:
    patch_config(CLUSTER=cluster, SLURM_ACCOUNT=account, SLURM_QOS=qos)
    raw = registry.load_yaml_config(registry.DEFAULTS_DIR / "config.yaml")
    assert raw["infra"]["slurm_account"] == (account or None)
    assert raw["infra"]["slurm_qos"] == (qos or None)
    config = ConfDict(raw)
    for prepare in (False, True):
        if prepare:
            experiment_config._apply_prepare_overlay(config)
            experiment_config._apply_mode_cluster(config, debug=False, prepare=True)
        flat = config.flat()
        for key in ("infra", "data.neuro.infra", "data.target.infra"):
            assert flat[f"{key}.cluster"] == cluster, f"{key}, prepare={prepare}"


def test_task_configs_keep_the_user_infra(patch_config: Callable[..., None]) -> None:
    cluster = "from-config"  # a value no YAML hard-codes
    patch_config(
        CLUSTER=cluster,
        SLURM_ACCOUNT="acct",
        SLURM_EXTRACTOR_QOS="gpu_q",
        SLURM_CPU_PARTITION="cpu",
        SLURM_CPU_QOS="cpu_q",
    )
    for device, tasks in registry.ALL_DATASETS.items():
        for task_name in tasks:
            config = experiment_config.merge_task_config(device, task_name)
            flat = config.flat()
            for key, value in flat.items():
                if key.endswith("infra.cluster"):
                    assert value == cluster, f"{device}/{task_name}: {key} is {value!r}"
            infra_keys = {
                key[: key.index(".infra.") + len(".infra")]
                for key in flat
                if key.startswith(("data.neuro.", "data.target.")) and ".infra." in key
            }
            for infra_key in infra_keys:
                infra = config[infra_key]
                where = f"{device}/{task_name}: {infra_key}"
                assert infra.get("slurm_account") == "acct", where
                assert infra.get("slurm_qos") in ("gpu_q", "cpu_q"), where
                if infra["slurm_qos"] == "cpu_q":
                    assert not infra.get("gpus_per_node"), f"{where}: GPU on CPU QoS"
                    assert infra.get("slurm_partition") == "cpu", where


@pytest.mark.usefixtures("slurm_available")
def test_debug_prepare_swaps_step_backend_once(patch_config: Callable[..., None]) -> None:
    patch_config(CLUSTER="auto")
    config = ConfDict(registry.load_yaml_config(registry.DEFAULTS_DIR / "config.yaml"))
    config["data.study.source.name"] = "Study"  # the debug overlay looks up its subset
    infra = {"backend": "Slurm", "folder": "/cache", "timeout_min": 60}
    config["data.neuro.infra"] = {ConfDict.ops.REPLACE: True, **infra}
    experiment_config._apply_debug_overlay(config)
    experiment_config._apply_prepare_overlay(config)
    experiment_config._apply_mode_cluster(config, debug=True, prepare=True)
    expected = {**infra, "backend": "Auto"}
    assert dict(config["data.neuro.infra"]) == expected


@pytest.mark.parametrize("host", ["", "https://wandb.example.com"])
def test_run_benchmark_wandb_host(
    monkeypatch: pytest.MonkeyPatch, patch_config: Callable[..., None], host: str
) -> None:
    captured: dict[str, tp.Any] = {}

    class _FakeAggregator:
        experiments: list[tp.Any] = []  # nothing ran, for the closing summary

        def __init__(self, experiments: list[ConfDict], **_: tp.Any) -> None:
            captured["experiments"] = experiments

        def prepare(self) -> None:
            pass

    monkeypatch.setattr("neuralbench.main.BenchmarkAggregator", _FakeAggregator)
    patch_config(WANDB_HOST=host, SLURM_PARTITION="dummy")
    cli.run_benchmark("eeg", "motor_imagery")
    wandb = [cfg.get("wandb_config") for cfg in captured["experiments"]]
    assert wandb
    if host:
        assert all(cfg is not None and cfg["host"] == host for cfg in wandb)
    else:
        assert all(cfg is None for cfg in wandb), "a blank host must disable wandb"


@pytest.mark.parametrize("debug, folds", [(False, [0, 1, 2]), (True, [0])])
def test_run_benchmark_cv_sweeps_each_datasets_folds_on_one_seed(
    monkeypatch: pytest.MonkeyPatch,
    patch_config: Callable[..., None],
    debug: bool,
    folds: list[int],
) -> None:
    captured: dict[str, tp.Any] = {}

    class _FakeAggregator:
        experiments: list[tp.Any] = []

        def __init__(self, experiments: list[ConfDict], **_: tp.Any) -> None:
            captured["experiments"] = experiments

        def prepare(self) -> None:
            pass

    monkeypatch.setattr("neuralbench.main.BenchmarkAggregator", _FakeAggregator)
    # counting the folds loads the study's events, tested on real ones below
    monkeypatch.setattr(experiment_config, "_apply_cv_overlay", lambda config, cv: 3)
    patch_config(WANDB_HOST="", SLURM_PARTITION="dummy")
    cli.run_benchmark("eeg", "motor_imagery", cv="cross_subject", debug=debug)
    exps = captured["experiments"]
    assert [e["data.study.split.fold"] for e in exps] == folds
    assert {e["seed"] for e in exps} == {33}


def test_cv_folds_run_once_per_sweep_level(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(experiment_config, "_apply_cv_overlay", lambda config, cv: 3)
    configs = experiment_config.build_experiment_configs(
        "eeg", "motor_imagery", cv="cross_subject", sweep=["snr"], quiet=True
    )
    levels = [
        (c["data.neuro.batch_transform.target_snr_db"], c["data.study.split.fold"])
        for c in configs
    ]
    assert len(levels) == len(set(levels)) == 4 * 3  # SNR levels x folds
    assert {c["seed"] for c in configs} == {33}


def test_cv_overlay_counts_the_folds_on_the_events(test2024eeg_path: tp.Any) -> None:
    def config() -> ConfDict:
        source = {"name": "Test2024Eeg", "path": str(test2024eeg_path)}
        split = {"name": "SklearnSplit", "valid_split_ratio": 0.1}
        study = {"source": source, "split": split}
        return ConfDict({"data": {"trigger_event_type": "Word", "study": study}})

    cross_subject = config()
    assert experiment_config._apply_cv_overlay(cross_subject, "cross_subject") == 3
    split = cross_subject["data.study.split"]
    assert split["name"] == "CrossValidationSplit" and "test_split_ratio" not in split
    assert (split["split_by"], split["event_types"], split["valid_split_ratio"]) == (
        "subject",
        "Word",
        0.1,
    )
    with pytest.raises(ValueError, match="--cv cross_session gives no fold"):
        experiment_config._apply_cv_overlay(config(), "cross_session")  # one session each


def _cv_config(path: tp.Any, later: dict[str, tp.Any], **split: tp.Any) -> ConfDict:
    study = {
        "source": {"name": "Test2024Eeg", "path": str(path)},
        "split": {"name": "SklearnSplit", "valid_split_ratio": 0.1, **split},
        **later,
    }
    target = {"name": "LabelEncoder", "event_types": "Word", "event_field": "text"}
    data = {"trigger_event_type": "Word", "study": study, "target": target}
    return ConfDict({"task_name": "t", "data": data})


def test_cv_folds_are_drawn_after_the_steps_that_do_not_read_the_split(
    test2024eeg_path: tp.Any,
) -> None:
    events = ns.Study(name="Test2024Eeg", path=test2024eeg_path).run()
    subject = sorted(events.subject.unique())[0]
    drop = {"name": "QueryEvents", "query": f"subject != {subject!r}"}
    keep = {"name": "QueryEvents", "query": "split.notna() or type != 'Word'"}
    config = _cv_config(test2024eeg_path, {"keep": keep})
    config["data.study"] = {"=replace=": True, **config["data.study"]}
    assert experiment_config._apply_cv_overlay(config, "cross_subject") == 3
    config = _cv_config(test2024eeg_path, {"drop": drop, "keep": keep})
    assert experiment_config._apply_cv_overlay(config, "cross_subject") == 2
    assert list(config["data.study"]) == ["source", "drop", "split", "keep"]


def test_cv_refuses_tasks_that_rewrite_their_split(test2024eeg_path: tp.Any) -> None:
    step = {
        "name": "CreateColumn",
        "column": "split",
        "query_row": "type == 'Word'",
        "query_value": "test",
    }
    config = _cv_config(test2024eeg_path, {"rewrite": step})
    with pytest.raises(ValueError, match=r"\['rewrite'\] rewrite the split"):
        experiment_config._apply_cv_overlay(config, "cross_subject")


def test_cv_replaces_the_steps_that_redraw_the_split(test2024eeg_path: tp.Any) -> None:
    redraw = {"name": "ChronologicalSplit", "event_type": "Word"}  # col_name="split"
    other = {**redraw, "col_name": "half"}
    config = _cv_config(test2024eeg_path, {"valid_split": redraw, "half": other})
    assert experiment_config._order_cv_steps(config, "cross_subject") == []
    assert list(config["data.study"]) == ["source", "half", "split"]


def test_cv_refuses_folds_a_later_step_empties(test2024eeg_path: tp.Any) -> None:
    step = {"name": "QueryEvents", "query": "type != 'Word' or split != 'test'"}
    config = _cv_config(test2024eeg_path, {"no_test": step})
    with pytest.raises(ValueError, match=r"no \['test'\] trials in fold 0"):
        experiment_config._apply_cv_overlay(config, "cross_subject")


@pytest.mark.parametrize(
    "split, ratio",
    [({}, 0.1), ({"name": "PredefinedSplit", "valid_split_ratio": 0.5}, 0.2)],
)
def test_cv_keeps_only_ratios_of_the_whole_data(
    split: dict[str, tp.Any], ratio: float
) -> None:
    params = experiment_config._cv_split_params(
        _cv_config("unused", {}, **split), "cross_session"
    )
    assert params["valid_split_ratio"] == ratio


@pytest.mark.parametrize(
    "target, stratify_by",
    [
        ({}, "text"),
        ({"name": "EventField"}, None),  # continuous
        ({"event_types": "Sentence"}, None),  # not a field of the trials
        ({"event_field": ["text", "language"]}, None),
    ],
)
def test_cv_within_session_stratifies_by_class(
    target: dict[str, tp.Any], stratify_by: str | None
) -> None:
    config = _cv_config("unused", {})
    config.update({"data": {"target": target}})
    params = experiment_config._cv_split_params(config, "within_session")
    assert params["stratify_by"] == stratify_by


@pytest.mark.parametrize("cluster", [None, "auto"])
def test_warn_slurm_partition(
    monkeypatch: pytest.MonkeyPatch,
    patch_config: Callable[..., None],
    cluster: str | None,
) -> None:
    patch_config(CLUSTER=cluster, SLURM_PARTITION="")
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/srun")
    if cluster is None:  # local execution, even with srun available
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            experiment_config._warn_slurm_partition()
    else:
        with pytest.warns(UserWarning, match="SLURM is available"):
            experiment_config._warn_slurm_partition()


@pytest.mark.parametrize(
    "capability,arch_list,remedy",
    [
        ((6, 0), ["sm_75", "sm_80", "sm_90"], "--index-url"),
        ((12, 0), ["sm_50", "sm_60", "sm_90"], "--upgrade"),
        ((9, 0), ["sm_75", "sm_80", "sm_90"], None),
        ((8, 6), ["sm_80", "compute_80"], None),
        (None, ["sm_90"], "driver too old"),  # the query itself fails
    ],
)
def test_warn_unsupported_gpu(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int] | None,
    arch_list: list[str],
    remedy: str | None,
) -> None:
    def get_device_capability(index: int | None = None) -> tuple[int, int]:
        if capability is None:
            raise RuntimeError("driver too old")
        return capability

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: arch_list)
    monkeypatch.setattr(torch.cuda, "get_device_capability", get_device_capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index=None: "TestGPU")
    if remedy is None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            experiment_config._warn_unsupported_gpu()
        return
    with pytest.warns(UserWarning) as record:
        experiment_config._warn_unsupported_gpu()
    assert len(record) == 1, "identical GPUs must warn once, not once per device"
    assert remedy in str(record[0].message), f"remedy must suit {capability}"


@pytest.mark.parametrize(
    ("flag", "expected"),
    [
        ("--help", ["available datasets per task:", "eeg"]),
        (
            "--version",
            [f"NeuralBench-EEG v{registry.BENCHMARK_VERSIONS['eeg']}", "EEG-Lite v"],
        ),
    ],
)
def test_run_benchmark_cli_help_and_version(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
    expected: list[str],
) -> None:
    monkeypatch.setattr("sys.argv", ["neuralbench", flag])
    with pytest.raises(SystemExit) as exc:
        cli.run_benchmark_cli()
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert all(text in out for text in expected), out


@pytest.mark.parametrize(
    ("task", "dataset", "suite"),
    [
        ("lite", None, "NeuralBench-EEG-Lite"),
        ("all", "all", "NeuralBench-EEG-Extended"),
        ("n170", None, None),
    ],
)
def test_plot_cached_records_the_suite_version(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    task: str,
    dataset: str | None,
    suite: str | None,
) -> None:
    class _FakeAggregator:
        device_output_dir = tmp_path

        def __init__(self, **_: tp.Any) -> None:
            pass

        def run(self, cached_only: bool) -> list[dict[str, tp.Any]]:
            return [{"task_name": task}]

    monkeypatch.setattr(
        experiment_config, "build_experiment_configs", lambda *args, **kwargs: []
    )
    monkeypatch.setattr("neuralbench.main.BenchmarkAggregator", _FakeAggregator)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # --plot-cached sets it
    cli.run_benchmark("eeg", task, dataset=dataset, plot_cached=True)
    info = json.loads((tmp_path / "version.json").read_text("utf8"))
    assert set(info) == {"suite", "version", "neuralbench", "commit"}
    assert info["suite"] == suite
    selected = registry.selected_suite("eeg", task, dataset) or (None, None)
    assert (info["suite"], info["version"]) == selected


@pytest.mark.parametrize(
    "error",
    [
        experiment_config.UnreleasedDatasetError,
        MissingRequirementError,
        config_manager.ConfigNotFoundError,
    ],
)
def test_run_benchmark_cli_reports_user_errors(
    monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    def build(*args: tp.Any, **kwargs: tp.Any) -> None:
        raise error("its dataset is not released yet")

    monkeypatch.setattr(experiment_config, "build_experiment_configs", build)
    monkeypatch.setattr("sys.argv", ["neuralbench", "eeg", "n170"])
    with pytest.raises(SystemExit) as exc:  # a message and exit status 1, no traceback
        cli.run_benchmark_cli()
    assert exc.value.code == "neuralbench: error: its dataset is not released yet"


def test_task_arg_accepts_dataset_tokens() -> None:
    assert cli._task_arg("image:gifford2022,xu2025alljoined") == (
        "image:gifford2022,xu2025alljoined"
    )
    assert cli._task_arg("all") == "all"
    with pytest.raises(argparse.ArgumentTypeError):
        cli._task_arg("image:gifford2022,")


@pytest.mark.parametrize(
    "tasks,models,expected",
    [
        (["audiovisual"], None, "Did you mean 'audiovisual_stimulus'?"),
        (["imag:gifford2022"], None, "Did you mean 'image'"),
        (["breath_hold"], None, "(a task of fnirs)"),
        (["p3"], ["reev"], "unknown model 'reev'. Did you mean 'reve'?"),
        (["audiovisual_stimulus", "lite"], ["reve", "all"], "None"),
    ],
)
def test_check_names_suggests_the_names_meant(
    tasks: list[str], models: list[str] | None, expected: str
) -> None:
    assert expected in str(cli._check_names("eeg", tasks, models))


def test_package_api_loads_on_first_use() -> None:
    import neuralbench

    assert callable(neuralbench.evaluate_model) and callable(neuralbench.run_benchmark)
    assert neuralbench.__version__
