# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from . import config_manager


def test_load_config_without_a_file_fails_when_not_interactive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config_manager, "_is_interactive", lambda: False)
    with pytest.raises(FileNotFoundError, match="NEURALBENCH_CONFIG"):
        config_manager.load_config(tmp_path / "config.json")


def test_setup_config_keeps_the_defaults_on_enter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    answers = iter(["~/elsewhere", "", "", ""])  # CACHE, SAVE, DATA, W&B
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    config = config_manager.setup_config(tmp_path / "config.json")
    root = tmp_path / "neuralbench"
    assert config["DATA_DIR"] == str(root / "data")
    assert config["CACHE_DIR"] == str(tmp_path / "elsewhere")
    assert config["SAVE_DIR"] == str(root / "results")
    assert 1 <= config["N_CPUS"] <= 10
    assert (root / "data").is_dir()


def test_load_config_creates_the_configured_dirs(tmp_path: Path) -> None:
    names = ("cache", "save", "data")
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({f"{n.upper()}_DIR": str(tmp_path / n) for n in names}),
        encoding="utf8",
    )
    config_manager.load_config(config_path)
    assert all((tmp_path / name).is_dir() for name in names)


def test_make_dirs_returns_only_new_dirs(tmp_path: Path) -> None:
    (tmp_path / "save").mkdir()
    config = {"SAVE_DIR": str(tmp_path / "save"), "DATA_DIR": str(tmp_path / "data")}
    assert config_manager._make_dirs(config) == [tmp_path / "data"]


def test_load_config_warns_rather_than_fails_on_an_uncreatable_dir(
    tmp_path: Path,
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("", encoding="utf8")
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"DATA_DIR": str(blocker / "data")}), encoding="utf8"
    )
    with pytest.warns(UserWarning, match="DATA_DIR"):
        config_manager.load_config(config_path)


@pytest.mark.parametrize("cluster", [None, "slurm"])
def test_cluster_resolves_to_configured_value(
    patch_config: Callable[..., None], cluster: str | None
) -> None:
    patch_config(CLUSTER=cluster)
    assert config_manager.CLUSTER == cluster


@pytest.mark.parametrize(
    "key", ["SLURM_ACCOUNT", "SLURM_QOS", "SLURM_EXTRACTOR_QOS", "SLURM_CPU_QOS"]
)
@pytest.mark.parametrize(
    ("value", "expected"), [("lab", "lab"), ("", None), (None, None)]
)
def test_slurm_account_and_qos_resolve(
    patch_config: Callable[..., None], key: str, value: str | None, expected: str | None
) -> None:
    patch_config(**{key: value})
    msg = "None keeps SLURM's per-user default instead of an empty --qos="
    assert getattr(config_manager, key) == expected, msg


@pytest.mark.parametrize(("cpu_partition", "expected"), [("cpu", "cpu"), ("", "gpu")])
def test_slurm_cpu_partition_falls_back_to_slurm_partition(
    patch_config: Callable[..., None], cpu_partition: str, expected: str
) -> None:
    patch_config(SLURM_PARTITION="gpu", SLURM_CPU_PARTITION=cpu_partition)
    assert config_manager.SLURM_CPU_PARTITION == expected


def test_auto_cluster_runs_in_process_without_slurm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config_manager.shutil, "which", lambda name: None)
    assert [config_manager.resolve_cluster(c) for c in ("auto", "slurm")] == [
        None,
        "slurm",
    ]
