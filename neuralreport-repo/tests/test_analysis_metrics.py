# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Prediction-first metric adapters and evaluation-cache regressions."""

import warnings

import exca
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score

from neuralreport._analysis import Analysis
from neuralreport._analysis.estimators import Mapper, SlidingWindow, StepwiseMapper
from neuralreport._analysis.metrics import (
    Accuracy,
    BalancedAccuracy,
    Correlation,
    Metric,
    SpearmanR,
)


def test_undefined_held_out_scores_are_not_zero_or_perfect() -> None:
    values = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
    for scorer in (Correlation, SpearmanR):
        np.testing.assert_allclose(scorer(mean=False)(values, values), [1.0, np.nan])
        assert np.isnan(scorer()(values[:1], values[:1]))
    for scorer in (Accuracy(), BalancedAccuracy()):
        labels = np.zeros(3, dtype=int)
        assert np.isnan(scorer(labels, labels))


def test_balanced_accuracy_majority_prediction_is_chance() -> None:
    truth = np.repeat(np.arange(6), [60, 20, 10, 5, 3, 2])
    predicted = np.zeros(len(truth), dtype=int)
    # Ordinary accuracy and reversed balanced accuracy are both 60%; true
    # balanced accuracy is 1/6, independently of these unequal class priors.
    assert np.mean(predicted == truth) == pytest.approx(0.6)
    assert BalancedAccuracy()(predicted, truth) == pytest.approx(1 / 6)


def test_balanced_accuracy_matches_sklearn_for_random_confusion_matrices() -> None:
    rng = np.random.default_rng(0)
    for _ in range(100):
        truth = np.repeat(np.arange(6), rng.integers(1, 50, size=6))
        predicted = rng.choice(6, size=len(truth), p=[0.6, 0.2, 0.1, 0.05, 0.03, 0.02])
        assert BalancedAccuracy()(predicted, truth) == pytest.approx(
            balanced_accuracy_score(truth, predicted)
        )


def test_balanced_accuracy_is_ground_truth_recall_not_prediction_precision() -> None:
    truth = np.array([0, 0, 0, 0, 1, 1])
    predicted = np.array([0, 0, 0, 1, 1, 1])
    expected = (3 / 4 + 2 / 2) / 2
    assert expected != balanced_accuracy_score(predicted, truth)
    assert BalancedAccuracy()(predicted, truth) == pytest.approx(expected)


@pytest.mark.parametrize("name", ["BalancedAccuracy", "bac"])
def test_balanced_accuracy_config_aliases_preserve_prediction_first(name: str) -> None:
    metric = Metric.model_validate({"name": name})
    truth = np.repeat(np.arange(3), [8, 3, 1])
    assert metric(np.zeros(len(truth), dtype=int), truth) == pytest.approx(1 / 3)
    assert metric(truth, truth) == pytest.approx(1)


def test_balanced_accuracy_subclass_fields_remain_in_cache_identity() -> None:
    class CustomBalancedAccuracy(BalancedAccuracy):
        adjusted: bool = False

    plain = exca.ConfDict.from_model(
        CustomBalancedAccuracy(), uid=True, exclude_defaults=True
    )
    adjusted = exca.ConfDict.from_model(
        CustomBalancedAccuracy(adjusted=True), uid=True, exclude_defaults=True
    )
    assert adjusted["adjusted"] is True
    assert plain.to_uid() != adjusted.to_uid()


def test_balanced_accuracy_uses_standard_cache_identity() -> None:
    metric = BalancedAccuracy()
    uid_dict = exca.ConfDict.from_model(metric, uid=True, exclude_defaults=True)
    assert uid_dict == {"name": "BalancedAccuracy"}
    assert BalancedAccuracy.model_validate(metric.model_dump()) == metric
    analysis = Analysis(
        estimator=SlidingWindow(
            scoring={"name": "BalancedAccuracy"},
            model={"estimator": {"name": "RidgeClassifierCV"}},
        )
    )
    conf = exca.ConfDict.from_model(analysis, uid=True, exclude_defaults=True)
    assert conf["estimator.scoring"] == uid_dict


class _FixedPredictionModel:
    def predict(self, x):
        return np.zeros(len(x), dtype=int)


@pytest.mark.parametrize("method", ["epoch", "continuous", "lagged"])
def test_estimator_score_uses_true_balanced_accuracy(method: str) -> None:
    truth = np.repeat(np.arange(6), [60, 20, 10, 5, 3, 2])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        if method == "epoch":
            estimator = SlidingWindow(scoring={"name": "BalancedAccuracy"})
            estimator._loaded = {
                "time_resolved": np.zeros((len(truth), 1, 1)),
                "static": truth[:, None],
                "target_tr": False,
                "times": np.array([0.0]),
            }
            estimator._fitted = [(0, [0], _FixedPredictionModel())]
            scores = estimator.score(
                np.arange(len(truth)), pd.DataFrame(index=range(len(truth)))
            )
        else:
            cls = Mapper if method == "continuous" else StepwiseMapper
            estimator = cls(scoring={"name": "BalancedAccuracy"})
            estimator._loaded = {
                "segs": {"x": [np.zeros((len(truth), 1))], "y": [truth[:, None]]},
                "frequency": 1.0,
            }
            estimator._fitted = (
                _FixedPredictionModel()
                if method == "continuous"
                else [(0.0, 0, _FixedPredictionModel())]
            )
            scores = estimator.score(np.array([0]), pd.DataFrame(index=[0]))
        np.testing.assert_allclose(scores.values, 1 / 6)
