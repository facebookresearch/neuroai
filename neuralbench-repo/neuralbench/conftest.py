# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared pytest fixtures for neuralbench tests."""

import json
import typing as tp
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from . import config_manager, registry
from .data import Data


def _install_config(
    monkeypatch: pytest.MonkeyPatch, config: dict[str, tp.Any] | None
) -> None:
    monkeypatch.setattr(config_manager, "_config", config)
    for key in config_manager._LAZY_CONFIG_KEYS:
        monkeypatch.delattr(config_manager, key, raising=False)
    monkeypatch.setattr(config_manager, "_initialized", False)


@pytest.fixture(scope="session", autouse=True)
def neuralbench_config(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Point ``NEURALBENCH_CONFIG`` at a throwaway config for the whole session."""
    root = tmp_path_factory.mktemp("neuralbench")
    config: dict[str, str] = dict.fromkeys(
        ("USER", "ENTITY_NAME", "PROJECT_NAME"), "neuralbench"
    )
    for name in ("data", "cache", "save"):
        config[f"{name.upper()}_DIR"] = str(root / name)
    path = root / "config.json"
    path.write_text(json.dumps(config), encoding="utf8")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("NEURALBENCH_CONFIG", str(path))
        _install_config(monkeypatch, None)
        yield


@pytest.fixture
def patch_config(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Override resolved neuralbench config values (CLUSTER, WANDB_HOST, ...).

    Returns a callable that installs a synthetic config and forces the lazy
    module-level variables to re-resolve from it, so YAML ``!!python/name``
    references pick up the overrides on the next ``config.yaml`` load.
    """

    def _apply(**overrides: tp.Any) -> None:
        _install_config(monkeypatch, config_manager.load_config() | overrides)

    return _apply


@pytest.fixture
def slurm_available(monkeypatch: pytest.MonkeyPatch) -> None:
    """``srun`` on the PATH, so that ``CLUSTER: "auto"`` stays ``"auto"``."""
    monkeypatch.setattr(config_manager.shutil, "which", lambda name: f"/usr/bin/{name}")


@pytest.fixture
def public_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide plugin task and defaults roots: a plugin may add spaces to a public task,
    and define spaces that a public config lists."""
    monkeypatch.setattr(
        registry, "_all_task_roots", lambda: [registry.BASE_DIR / "tasks"]
    )
    monkeypatch.setattr(registry, "_all_defaults_roots", lambda: [registry.DEFAULTS_DIR])


@pytest.fixture(scope="session")
def test2024eeg_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Session-scoped temp directory for the ``Test2024Eeg`` synthetic study.

    The synthetic ``.fif`` files (~15 MB / timeline) are generated lazily on the
    first ``Study.run()`` call.  Sharing one directory across test modules
    (``test_data.py``, ``test_utils.py``) avoids regenerating them per-module.
    """
    root = tmp_path_factory.mktemp("test2024eeg")
    (root / "Test2024Eeg").mkdir(exist_ok=True)
    return root


@pytest.fixture(scope="session")
def build_data(
    test2024eeg_path: Path,
) -> Callable[..., Data]:
    """Factory fixture that builds a tiny ``Data`` over the ``Test2024Eeg`` study.

    Returns a callable so each test can vary ``seed``, ``sampler``, ``target``
    or any other ``Data`` field without re-threading the study path or the
    rest of the config.  ``event_field="subject"`` keeps all 3 subjects in
    the train split so ``compute_class_weights_from_dataset`` sees no
    class-index gaps -- a quiet workaround for a separate latent bug.
    """

    def _factory(
        *,
        seed: int | None,
        sampler: tp.Any | None = None,
        target: dict[str, tp.Any] | None = None,
        **overrides: tp.Any,
    ) -> Data:
        config: tp.Any = dict(
            study={
                "name": "Test2024Eeg",
                "path": test2024eeg_path,
            },
            neuro={"name": "MneRaw", "event_types": "Eeg"},
            target=target
            or {
                "name": "LabelEncoder",
                "event_field": "subject",
                "event_types": "Word",
            },
            channel_positions={"name": "ChannelPositions"},
            trigger_event_type="Word",
            start=0.0,
            duration=0.5,
            batch_size=4,
            num_workers=0,
            persistent_workers=False,
            pin_memory=False,
            seed=seed,
            sampler=sampler,
        )
        config.update(overrides)
        return Data(**config)

    return _factory
