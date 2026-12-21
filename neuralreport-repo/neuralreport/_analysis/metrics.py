# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import numpy as np
import pydantic
import scipy
import sklearn
import torch

from neuralset.base import NamedModel

T = tp.TypeVar("T", np.ndarray, torch.Tensor)

# deprecated: legacy short names -> class-name discriminator, for old configs.
_ALIASES = {
    "corr": "Correlation",
    "spearmanr": "SpearmanR",
    "acc": "Accuracy",
    "bac": "BalancedAccuracy",
}


def metric_identity(name: str) -> str:
    """Return a comparison key for a scorer name stored in a report record."""
    key = name.strip().lower()
    # Verdict records also recognize this spelling; it is not a config alias.
    if key == "pearsonr":
        return "correlation"
    return _ALIASES.get(key, key).lower()


class Metric(NamedModel):
    """Scoring metric, dispatched by class name; subclass to add your own.

    Selectable in configs by class name, e.g.
    ``SlidingWindow(scoring={"name": "MyMetric"})``.

    Estimators call metrics with predictions first and ground truth second:
    ``metric(y_pred, y_true)``. Adapters to sklearn must reverse that order.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    def __call__(self, x: T, y: T) -> tp.Any:
        raise NotImplementedError

    def supports_validity_checks(self) -> bool:
        """Whether this scorer applies the built-in held-out validity contract."""
        return isinstance(self, (Correlation, SpearmanR, Accuracy, BalancedAccuracy))

    @pydantic.model_validator(mode="wrap")
    @classmethod
    def _remap_aliases(
        cls, value: tp.Any, handler: pydantic.ValidatorFunctionWrapHandler
    ) -> "Metric":
        # Map legacy short names before the discriminator dispatches. Must wrap:
        # this nests outside the inherited dispatch validator; a before-validator
        # runs after it, too late (dispatch already rejected the short name).
        if isinstance(value, str) and value in _ALIASES:
            value = _ALIASES[value]
        elif isinstance(value, dict) and value.get("name") in _ALIASES:
            value = {**value, "name": _ALIASES[value["name"]]}
        return handler(value)


def _mean_defined(x: np.ndarray | torch.Tensor) -> tp.Any:
    if isinstance(x, torch.Tensor):
        return torch.nanmean(x)
    valid = x[np.isfinite(x)]
    return valid.mean() if valid.size else np.float64(np.nan)


def _classification_supported(pred: np.ndarray, truth: np.ndarray) -> bool:
    for labels in (np.asarray(pred), np.asarray(truth)):
        if labels.dtype.kind in "fiuc" and not np.isfinite(labels).all():
            return False
    return np.unique(truth).size >= 2


class Correlation(Metric):
    mean: bool = True

    def __call__(self, X: T, Y: T) -> T:
        """Compute correlation coefficient"""
        # NOTE: Dimensions of tensors are: [BATCH, EMB_DIM]
        # center distributions (for each item, i.e. across sample of dist)
        if (
            not isinstance(X, (torch.Tensor, np.ndarray))
            or not isinstance(Y, (torch.Tensor, np.ndarray))
            or type(X) is not type(Y)
        ):
            msg = (
                f"X ({type(X)}) and Y ({type(Y)}) must be bot np.ndarray or torch.Tensor."
            )
            raise ValueError(msg)

        if X.shape != Y.shape or X.ndim not in (1, 2):
            raise ValueError(
                f"Correlation needs matching sample arrays, got {X.shape} and {Y.shape}."
            )
        result: np.ndarray | torch.Tensor
        if len(X) < 2:
            result = X.sum(0) * np.nan
        else:
            X = X - X.mean(0)
            Y = Y - Y.mean(0)
            prod = (X**2).sum(0) ** 0.5 * (Y**2).sum(0) ** 0.5
            if isinstance(prod, torch.Tensor):
                valid = torch.isfinite(prod) & (prod > 0)
                out = torch.where(valid, (X * Y).sum(0) / prod, torch.nan)
                result = torch.where(torch.isfinite(out), out, torch.nan)
            else:
                valid = np.isfinite(prod) & (prod > 0)
                result = np.divide(
                    (X * Y).sum(0), prod, out=np.full_like(prod, np.nan), where=valid
                )
                result = np.where(np.isfinite(result), result, np.nan)
        return tp.cast(T, _mean_defined(result) if self.mean else result)


class SpearmanR(Metric):
    mean: bool = True

    def __call__(self, x, y):
        x = np.asarray(x)
        y = np.asarray(y)
        if x.ndim == 1:
            x = x[:, None]
        if y.ndim == 1:
            y = y[:, None]
        if x.shape != y.shape or x.ndim != 2:
            raise ValueError(
                f"SpearmanR needs matching sample arrays, got {x.shape} and {y.shape}."
            )
        scores = np.full(x.shape[1], np.nan)
        if len(x) >= 2:
            for i, (pred, truth) in enumerate(zip(x.T, y.T, strict=True)):
                if (
                    np.isfinite(pred).all()
                    and np.isfinite(truth).all()
                    and np.any(pred != pred[0])
                    and np.any(truth != truth[0])
                ):
                    scores[i] = scipy.stats.spearmanr(pred, truth).statistic
        return _mean_defined(scores) if self.mean else scores


class Accuracy(Metric):
    """Compute accuracy classification score.

    This metric uses sklearn.metrics.accuracy_score.
    """

    def __call__(self, y_pred, y_true):
        if not _classification_supported(y_pred, y_true):
            return float("nan")
        return sklearn.metrics.accuracy_score(y_true, y_pred)


class BalancedAccuracy(Metric):
    """Mean recall over ground-truth classes, called as ``metric(y_pred, y_true)``.

    sklearn takes ground truth first. Reversing its arguments instead averages
    precision over predicted classes and can reward majority-only predictions.
    """

    def __call__(self, y_pred, y_true):
        if not _classification_supported(y_pred, y_true):
            return float("nan")
        return sklearn.metrics.balanced_accuracy_score(y_true, y_pred)
