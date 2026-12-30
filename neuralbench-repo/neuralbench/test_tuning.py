# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import sys
import typing as tp
from pathlib import Path
from unittest.mock import Mock

import lightning.pytorch as pl
import pytest
import torch
import yaml
from exca import ConfDict

from neuralset.base import MissingRequirementError

from .tuning import OptunaTrial, _storage, _study_name, load_search_space, tune

optuna = pytest.importorskip("optuna")
pytest.importorskip("optuna_integration")

SPACE = {"lr": {"low": 1e-4, "high": 1e-1, "log": True}, "batch": [16, 32, 64]}


def _run_batch(configs: list[ConfDict]) -> list[dict[str, tp.Any] | None]:
    # batch 16 crashes, batch 64 gets pruned, otherwise the score peaks at lr=1e-2
    out: dict[int, dict[str, tp.Any] | None] = {16: None, 64: {"optuna_pruned": True}}
    return [out.get(c["batch"], {"val/score": -abs(c["lr"] - 1e-2)}) for c in configs]


@pytest.mark.parametrize("mode", ["max", "min"])
def test_tune_batches_resumes_and_tells_states(tmp_path: Path, mode: str) -> None:
    monitor = {"monitor": "val/score", "mode": mode}
    config = ConfDict({"task_name": "t", "trainer_config": monitor})
    (study,) = tune([config], SPACE, _run_batch, 7, tmp_path, batch_size=3)
    assert len(study.trials) == 7 and study.direction.name == mode.upper() + "IMIZE"
    expected = {16: "FAIL", 32: "COMPLETE", 64: "PRUNED"}
    assert all(t.state.name == expected[t.params["batch"]] for t in study.trials)
    # the journal keeps the study: re-running only runs the missing trials
    sizes: list[int] = []

    def counting(configs: list[ConfDict]) -> list[dict[str, tp.Any] | None]:
        sizes.append(len(configs))
        return _run_batch(configs)

    uid = study.user_attrs["uid"]
    n_failed = sum(t.state.name == "FAIL" for t in study.trials)
    assert n_failed, "the case below needs failed trials"
    n_missing = 9 - (7 - n_failed)  # failed trials do not count
    (study,) = tune([config], SPACE, counting, 9, tmp_path, batch_size=30)
    assert sizes[0] == n_missing and study.user_attrs["uid"] == uid
    # a study recreated from scratch gets a new uid, so its runs are cached apart
    for journal in tmp_path.glob("*.journal"):
        journal.unlink()
    (study,) = tune([config], SPACE, _run_batch, 1, tmp_path)
    assert study.user_attrs["uid"] != uid


_MONITOR = {"monitor": "val/score", "mode": "max"}


def test_tune_starts_at_most_n_trials_and_makes_up_for_failures(tmp_path: Path) -> None:
    config = ConfDict({"task_name": "t", "trainer_config": _MONITOR})
    space = {"lr": SPACE["lr"]}
    (study,) = tune([config], space, lambda cs: [None] * len(cs), 3, tmp_path)
    assert [t.state.name for t in study.trials] == ["FAIL"] * 3
    (study,) = tune(
        [config], space, lambda cs: [{"val/score": 1.0}] * len(cs), 3, tmp_path
    )
    assert [t.state.name for t in study.trials] == ["FAIL"] * 3 + ["COMPLETE"] * 3


def test_study_identity_is_what_trials_compute_and_their_space(tmp_path: Path) -> None:
    config = ConfDict(
        {
            "task_name": "t",
            "trainer_config": _MONITOR,
            "infra": {"mode": "cached"},
            "data": {"batch_size": 8, "neuro": {"infra": {"cluster": None}}},
        }
    )

    def name(space: dict[str, tp.Any] = SPACE, **changes: tp.Any) -> str:
        changed = config.copy()
        changed.update({k.replace("__", "."): v for k, v in changes.items()})
        return _study_name(changed, space)

    same: dict[str, tp.Any] = {
        "infra__mode": "retry",
        "data__neuro__infra__cluster": "slurm",
    }
    assert name(**same, wandb_config={"host": "h"}) == name()
    assert name(data__batch_size=16) != name()
    # new choices: a new study, as Optuna refuses them in the old one
    fewer = {**SPACE, "batch": [32]}
    assert name(fewer) != name()
    for space in (SPACE, fewer):
        (study,) = tune([config], space, _run_batch, 2, tmp_path)
        assert len(study.trials) == 2 and all(len(t.params) == 2 for t in study.trials)


def test_optuna_runs_do_not_validate_before_training() -> None:
    """The pruner would take the untrained score for the first epoch's."""
    from .main import Experiment

    ref = OptunaTrial(storage="s", study_name="n", study_uid="u", trial_id=0)
    for trial, n_validations in ((None, 1), (ref, 0)):
        experiment = Experiment.model_construct(  # type: ignore[call-arg]
            validate_before_training=True, optuna_trial=trial
        )
        object.__setattr__(experiment, "_brain_module", Mock())
        trainer = Mock()
        Experiment.fit(experiment, trainer, Mock(), Mock())
        assert trainer.validate.call_count == n_validations
        assert trainer.fit.call_count == 1


def test_optuna_needs_its_extra(
    monkeypatch: pytest.MonkeyPatch, patch_config: tp.Callable[..., None]
) -> None:
    from .cli import run_benchmark

    patch_config(WANDB_HOST="", SLURM_PARTITION="dummy")
    monkeypatch.setitem(sys.modules, "optuna_integration", None)
    with pytest.raises(MissingRequirementError, match=r"neuralbench\[optuna\]"):
        run_benchmark("eeg", "motor_imagery", optuna_trials=1)


def test_a_search_without_any_completed_trial_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patch_config: tp.Callable[..., None]
) -> None:
    from .cli import run_benchmark

    patch_config(WANDB_HOST="", SLURM_PARTITION="dummy", SAVE_DIR=str(tmp_path))

    class _Failing:
        def run(self) -> None:
            raise ValueError("no data")

    class _FakeAggregator:
        def __init__(self, experiments: list[tp.Any], **_: tp.Any) -> None:
            self.experiments = [_Failing() for _ in experiments]

        def prepare(self) -> None:  # with --debug, runs them all in this process
            self.experiments[0].run()

    monkeypatch.setattr("neuralbench.main.BenchmarkAggregator", _FakeAggregator)
    with pytest.raises(RuntimeError, match=r"No Optuna trial completed .*motor_imagery"):
        run_benchmark("eeg", "motor_imagery", optuna_trials=2, debug=True)


def test_tune_sets_the_onecycle_max_lr_to_the_sampled_lr(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    seen: list[ConfDict] = []

    def run_batch(configs: list[ConfDict]) -> list[dict[str, tp.Any] | None]:
        seen.extend(configs)
        return [{"val/score": 1.0} for _ in configs]

    optim = {
        "optimizer": {"lr": 1e-4},
        "scheduler": {"name": "OneCycleLR", "kwargs": {"max_lr": 1e-4}},
    }
    monitor = {"monitor": "val/score", "mode": "max"}
    config = ConfDict(
        {"task_name": "t", "trainer_config": monitor, "lightning_optimizer_config": optim}
    )
    key = "lightning_optimizer_config.optimizer.lr"
    space = {key: {"low": 1e-5, "high": 1e-2, "log": True}}
    with caplog.at_level("INFO", logger="neuralbench.tuning"):
        (study,) = tune([config], space, run_batch, 2, tmp_path)
    max_lr = "lightning_optimizer_config.scheduler.kwargs.max_lr"
    assert all(c[max_lr] == c[key] != 1e-4 for c in seen)
    # the logged YAML, given to --overrides, reruns the best trial
    logged = yaml.safe_load(caplog.messages[-1].partition("\n")[2])
    best = study.best_params[key]
    assert logged == {key: best, max_lr: best}


class _Module(pl.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def training_step(self, batch: tp.Any, _: int) -> torch.Tensor:
        return (self.w - 1).pow(2).sum()

    def validation_step(self, batch: tp.Any, _: int) -> None:
        self.log("val/score", 0.0)  # always below the completed trial

    def configure_optimizers(self) -> tp.Any:
        return torch.optim.SGD(self.parameters(), lr=0.1)


def test_pruning_callback_stops_a_bad_run_from_the_journal(tmp_path: Path) -> None:
    path = tmp_path / "s.journal"
    study = optuna.create_study(
        study_name="s", storage=_storage(path), direction="maximize"
    )
    for _ in range(5):  # the pruner waits for 5 completed trials
        good = study.ask()
        for epoch in range(5):
            good.report(1.0, epoch)
        study.tell(good, 1.0)
    # the training job only gets this reference and rebuilds the trial from the journal
    trial_id = study.ask()._trial_id
    ref = OptunaTrial(storage=str(path), study_name="s", study_uid="u", trial_id=trial_id)
    trainer = pl.Trainer(
        max_epochs=5,
        callbacks=[ref.pruning_callback("val/score")],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
    )
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.zeros(2, 1))
    )
    with pytest.raises(optuna.TrialPruned) as error:
        trainer.fit(_Module(), loader, loader)
    assert OptunaTrial.pruned(error.value)


def test_run_benchmark_optuna_gives_each_trial_its_own_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patch_config: tp.Callable[..., None]
) -> None:
    from .cli import run_benchmark

    patch_config(WANDB_HOST="", SLURM_PARTITION="dummy", SAVE_DIR=str(tmp_path))
    seen: list[ConfDict] = []

    class _Result:
        def run(self) -> dict[str, float]:
            return {"val/bal_acc": 0.5}

    class _FakeAggregator:
        def __init__(self, experiments: list[tp.Any], **_: tp.Any) -> None:
            seen.extend(ConfDict(c) for c in experiments)
            self.experiments = [_Result() for _ in experiments]

        def prepare(self) -> None:
            pass

    monkeypatch.setattr("neuralbench.main.BenchmarkAggregator", _FakeAggregator)
    assert run_benchmark("eeg", "motor_imagery", optuna_trials=3, optuna_batch=2) == []
    assert len(seen) == 3 and {c["seed"] for c in seen} == {33}
    assert len({c["optuna_trial.trial_id"] for c in seen}) == 3  # cached apart
    assert "data.batch_size" in load_search_space("eeg", "motor_imagery")
