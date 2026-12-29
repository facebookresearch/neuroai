# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from .main import Data, PretrainingExperiment


def _experiment(tmp_path: Path, **overrides) -> PretrainingExperiment:
    return PretrainingExperiment.model_validate(
        {
            "data": {
                "study": {"name": "QueryEvents"},
                "segmenter": {
                    "trigger_query": "type == 'Meg'",
                    "duration": 1,
                    "stride": 1,
                    "extractors": {},
                },
            },
            "brain_model_config": {},
            "optim": {"name": "Adam", "lr": 0.001},
            "infra": {"folder": tmp_path, "gpus_per_node": 1, "mode": "force"},
            "seed": None,
            "load_checkpoint": False,
            **overrides,
        }
    )


@pytest.mark.parametrize("overrides", [{"save_checkpoints": False}, {"test_only": True}])
def test_best_checkpoint_requires_saved_training(tmp_path: Path, overrides: dict) -> None:
    with pytest.raises(ValueError, match="requires save_checkpoints=True"):
        _experiment(tmp_path, **overrides)


@pytest.mark.parametrize(
    ("overrides", "ckpt_path"),
    [
        ({}, "best"),
        ({"test_checkpoint": "best"}, "best"),
        ({"test_checkpoint": "last", "save_checkpoints": False}, None),
    ],
)
def test_final_evaluation_uses_selected_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict,
    ckpt_path: str | None,
) -> None:
    xp = _experiment(tmp_path, **overrides)
    assert xp.test_checkpoint == ("best" if ckpt_path else "last")
    loaders = {split: object() for split in ("train", "val", "test")}
    trainer = xp._trainer = Mock()
    xp._model = object()
    monkeypatch.setattr(Data, "get_loaders", lambda self, **kwargs: loaders)
    monkeypatch.setattr(PretrainingExperiment, "setup_run", lambda self: None)
    monkeypatch.setattr(
        PretrainingExperiment, "_setup_trainer", lambda self, loader: None
    )

    xp.run()

    trainer.test.assert_called_once_with(
        xp._model, dataloaders=loaders["test"], ckpt_path=ckpt_path
    )


def test_run_finishes_its_logger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # else the next run in this process (e.g. a local grid) logs into this one
    xp = _experiment(tmp_path)
    loaders = {split: object() for split in ("train", "val", "test")}
    logger = Mock()
    xp._trainer, xp._model = Mock(), object()
    object.__setattr__(xp, "wandb_config", SimpleNamespace(build=lambda **kwargs: logger))
    monkeypatch.setattr(Data, "get_loaders", lambda self, **kwargs: loaders)
    monkeypatch.setattr(PretrainingExperiment, "setup_run", lambda self: None)
    monkeypatch.setattr(
        PretrainingExperiment, "_setup_trainer", lambda self, loader: None
    )

    xp.run()

    logger.experiment.finish.assert_called_once_with()
