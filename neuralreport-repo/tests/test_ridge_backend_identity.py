# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import shutil
from pathlib import Path

import exca
import numpy as np
import pytest
import xarray as xr
from exca.steps import identity

from neuralreport import _analysis, builders
from neuralreport.config import StudyValidation


@pytest.mark.parametrize(
    "estimator_cls",
    [
        _analysis.Mapper,
        _analysis.StepwiseMapper,
        _analysis.SlidingWindow,
        _analysis.TimeGen,
        _analysis.Trf,
    ],
)
def test_default_solver_identity_differs_from_sklearn(estimator_cls):
    options = {"tmin": -0.2, "tmax": 0.5} if estimator_cls is _analysis.Trf else {}
    default = estimator_cls(**options)
    explicit = estimator_cls(
        model={"estimator": {"name": "RidgeCV", "backend": "blockwise"}}, **options
    )
    sklearn = estimator_cls(
        model={"estimator": {"name": "RidgeCV", "backend": "sklearn"}}, **options
    )
    sklearn_smaller = estimator_cls(
        model={"estimator": {"name": "RidgeCV", "backend": "sklearn", "block_size": 32}},
        **options,
    )
    smaller = estimator_cls(
        model={
            "estimator": {"name": "RidgeCV", "backend": "blockwise", "block_size": 32}
        },
        **options,
    )

    def uid(estimator):
        return exca.ConfDict.from_model(
            _analysis.Analysis(estimator=estimator), uid=True, exclude_defaults=True
        ).to_uid()

    assert uid(default) == uid(explicit)
    assert uid(default) != uid(sklearn)
    assert uid(default) != uid(smaller)
    assert uid(sklearn) == uid(sklearn_smaller)
    for estimator, block_size in ((default, 4096), (explicit, 4096), (smaller, 32)):
        conf = exca.ConfDict.from_model(
            _analysis.Analysis(estimator=estimator), uid=True, exclude_defaults=True
        )
        assert conf["estimator.model.estimator.backend"] == "blockwise"
        assert conf["estimator.model.estimator.block_size"] == block_size
    for estimator in (sklearn, sklearn_smaller):
        conf = exca.ConfDict.from_model(
            _analysis.Analysis(estimator=estimator), uid=True, exclude_defaults=True
        )
        model = conf["estimator.model.estimator"]
        assert "backend" not in model
        assert "block_size" not in model


def test_backend_change_keeps_preprocessing_identity(tmp_path: Path):
    configs = []
    for backend in ("blockwise", "sklearn"):
        validation = StudyValidation(
            event_type="Word",
            start=0,
            stop=1,
            neuro={"name": "MegExtractor", "frequency": 100},
            extractor={"name": "WordFrequency", "aggregation": "trigger"},
            model={"estimator": {"name": "RidgeCV", "backend": backend}},
            decoding={},
        )
        chain = builders._build_sliding_window(
            "Test2023Meg",
            validation,
            validation.decoding,
            "decod",
            tmp_path / "studies",
            tmp_path / "cache",
            "subject_index < 3",
            None,
        )
        configs.append(
            (identity.step_uid(chain.steps[:-1]), identity.step_uid(chain.steps))
        )
    assert configs[0][0] == configs[1][0], (
        "Switching the solver must not invalidate preprocessing"
    )
    assert configs[0][1] != configs[1][1], (
        "Default blockwise scoring must not reuse old sklearn results"
    )


def test_explicit_sklearn_identity_uses_api_model_field():
    config = {
        "estimator": {
            "name": "RidgeCV",
            "backend": "sklearn",
            "alphas": [0.1, 1.0, 10.0],
            "alpha_per_target": False,
            "cv_alpha": True,
            "y_scaler": "StandardScaler",
        },
        "x_scaler": "RobustScaler",
    }
    estimator = _analysis.Mapper(model=config, scoring={"name": "corr", "mean": True})
    expected = {
        "name": "Mapper",
        "score_validity": 1,
        "model": {
            "estimator": {
                "name": "RidgeCV",
                "alphas": [0.1, 1.0, 10.0],
                "alpha_per_target": False,
                "cv_alpha": True,
                "y_scaler": "StandardScaler",
            },
            "x_scaler": "RobustScaler",
        },
        "scoring": {"name": "Correlation"},
    }
    assert (
        exca.ConfDict.from_model(estimator, uid=True, exclude_defaults=True) == expected
    )


def test_classifier_cache_identity_uses_api_model_field():
    estimator = _analysis.SlidingWindow(
        model={"estimator": {"name": "RidgeClassifierCV"}},
        scoring={"name": "BalancedAccuracy"},
    )
    expected = {
        "name": "Analysis",
        "estimator": {
            "name": "SlidingWindow",
            "epoch_sample_grid": 1,
            "score_validity": 1,
            "train_class_support": 1,
            "model": {"estimator": {"name": "RidgeClassifierCV"}},
            "scoring": {"name": "BalancedAccuracy"},
        },
    }
    assert (
        exca.ConfDict.from_model(
            _analysis.Analysis(estimator=estimator), uid=True, exclude_defaults=True
        )
        == expected
    )


@pytest.mark.parametrize(
    "config, old_model_uid, x_scaler",
    [
        ({"name": "RidgeCV", "backend": "sklearn"}, {"name": "RidgeCV"}, "RobustScaler"),
        (
            {"name": "RidgeCV", "backend": "blockwise"},
            {"name": "RidgeCV", "backend": "blockwise", "block_size": 4096},
            "RobustScaler",
        ),
        (
            {
                "name": "RidgeCV",
                "backend": "sklearn",
                "alphas": [0.2, 2.0],
                "y_scaler": "StandardScaler",
            },
            {"name": "RidgeCV", "alphas": [0.2, 2.0], "y_scaler": "StandardScaler"},
            "RobustScaler",
        ),
        (
            {
                "name": "RidgeCV",
                "backend": "blockwise",
                "block_size": 64,
                "alpha_per_target": False,
            },
            {
                "name": "RidgeCV",
                "backend": "blockwise",
                "block_size": 64,
                "alpha_per_target": False,
            },
            "RobustScaler",
        ),
        (
            {"name": "RidgeClassifierCV", "class_weight": "balanced"},
            {"name": "RidgeClassifierCV", "class_weight": "balanced"},
            "RobustScaler",
        ),
        (
            {"name": "DummyClassifier", "strategy": "most_frequent"},
            {"name": "DummyClassifier", "strategy": "most_frequent"},
            "RobustScaler",
        ),
        ({"name": "RidgeCV", "backend": "sklearn"}, None, "StandardScaler"),
    ],
)
def test_migrated_model_reads_copied_score_cache_without_fit(
    tmp_path, monkeypatch, config, old_model_uid, x_scaler
):
    old_uid = [{"name": "Analysis", "estimator": {"name": "Mapper"}}]
    if old_model_uid is not None:
        old_uid[0]["estimator"]["model"] = {
            "sklearn_model": old_model_uid,
            "x_scaler": x_scaler,
        }
    old_config = [
        {
            "name": "Analysis",
            "estimator": {
                "name": "Mapper",
                "model": {"sklearn_model": config, "x_scaler": x_scaler},
            },
        }
    ]
    score = xr.DataArray(
        np.array([0.125, 0.25]),
        dims=["dim"],
        name="score",
        attrs={"original_compute": "kept"},
    )
    consumer = _analysis.Analysis(
        estimator=_analysis.Mapper(model={"estimator": config, "x_scaler": x_scaler}),
        infra={"backend": "Cached", "folder": tmp_path / "cache", "mode": "read-only"},
    )
    handle = consumer.lookup()
    folder = handle.paths.step_folder
    old_folder = tmp_path / "cache" / exca.ConfDict(old_uid[0]).to_uid()
    assert folder != old_folder
    expected_estimator = {
        "name": "Mapper",
        "score_validity": 1,
        "model": {"estimator": old_model_uid or {"name": config["name"]}},
    }
    if x_scaler != "StandardScaler":
        expected_estimator["model"]["x_scaler"] = x_scaler
    if config["name"] == "RidgeClassifierCV":
        expected_estimator["train_class_support"] = 1
    assert exca.utils.ConfigExporter(uid=True, exclude_defaults=True).recursive_apply(
        (consumer,)
    ) == [{"name": "Analysis", "estimator": expected_estimator}]
    old_folder.mkdir(parents=True)
    exca.utils.ConfigDump(
        None, uid=old_uid, full_uid=old_config, config=old_config
    ).check_and_write(old_folder)
    old_cache = exca.cachedict.CacheDict(
        folder=old_folder / "cache", cache_type="Hdf5DataArray"
    )
    with old_cache.write():
        old_cache[handle.uid] = score
    before = {
        name: (old_folder / name).read_bytes()
        for name in ("uid.yaml", "full-uid.yaml", "config.yaml")
    }

    def no_fit(*args, **kwargs):
        pytest.fail("Migration must read the existing score, not fit")

    monkeypatch.setattr(_analysis.Analysis, "_run", no_fit)
    with pytest.raises(RuntimeError, match="[Nn]o cache"):
        consumer.run()
    folder.mkdir(parents=True, exist_ok=True)
    exca.utils.ConfigDump((consumer,)).check_and_write(folder)
    shutil.copytree(old_folder / "cache", folder / "cache", dirs_exist_ok=True)
    for name in before:
        assert "sklearn_model" not in (folder / name).read_text(encoding="utf8")
    assert "estimator" in consumer.model_dump()["estimator"]["model"]
    actual = consumer.run()
    xr.testing.assert_identical(actual, score)
    assert before == {name: (old_folder / name).read_bytes() for name in before}
    if config["name"] == "RidgeCV":
        other = _analysis.Analysis(
            estimator=_analysis.Mapper(
                model={
                    "estimator": {
                        **config,
                        "backend": "blockwise"
                        if config["backend"] == "sklearn"
                        else "sklearn",
                    },
                    "x_scaler": x_scaler,
                }
            ),
            infra={
                "backend": "Cached",
                "folder": tmp_path / "cache",
                "mode": "read-only",
            },
        )
        with pytest.raises(RuntimeError, match="[Nn]o cache"):
            other.run()


def test_old_model_field_is_rejected_and_new_schema_is_readable():
    from neuralreport._analysis import models
    from neuralreport.report.config_toml import _config_to_toml

    with pytest.raises(ValueError, match="estimator|Extra inputs"):
        models.LinearPipelineConfig.model_validate({"sklearn_model": {"name": "RidgeCV"}})
    pipeline = models.LinearPipelineConfig.model_validate(
        {"estimator": {"name": "RidgeCV"}}
    )
    assert "sklearn_model" not in type(pipeline).model_fields
    assert pipeline.estimator.name == "RidgeCV"
    validation = StudyValidation(
        event_type="Word",
        neuro={"name": "MegExtractor"},
        extractor={"name": "WordFrequency"},
        model={"estimator": {"name": "RidgeCV"}},
        encoding={
            "model": {"estimator": {"name": "RidgeCV", "y_scaler": "StandardScaler"}}
        },
    )
    toml = _config_to_toml(validation)
    assert "[model.estimator]" in toml
    assert "[encoding.model.estimator]" in toml
    assert "sklearn_model" not in toml
