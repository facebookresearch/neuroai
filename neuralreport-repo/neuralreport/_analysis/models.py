# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""sklearn model configs and Array-API helpers shared by the estimators."""

import contextlib
import logging
import os
import typing as tp

import exca.utils
import numpy as np
import pandas as pd
import sklearn
import torch
from pydantic import BaseModel, ConfigDict, Field, PositiveInt
from sklearn import dummy, linear_model, preprocessing
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.utils._array_api import _convert_to_numpy, get_namespace_and_device
from sklearn.utils.validation import check_is_fitted

logger = logging.getLogger(__name__)
_handler = logging.StreamHandler()
_formatter = logging.Formatter("[%(asctime)s %(levelname)s] %(message)s", "%H:%M:%S")
_handler.setFormatter(_formatter)
logger.addHandler(_handler)
logger.setLevel(logging.INFO)


class SklearnModelConfig(BaseModel):
    """Base configuration for scikit-learn models.

    name: str
        Name of the model.
    """

    name: str
    model_config = ConfigDict(extra="forbid")
    _model_class: tp.Any = None  # to be defined in subclasses

    def build(self):
        return self._model_class(**self.model_dump(exclude={"name"}))


class RidgeCVConfig(SklearnModelConfig):
    """
    Ridge regression with built-in cross-validation

    alphas: tp.List[float]
        List of alpha values to try during cross-validation.
    alpha_per_target: bool
        If True, a separate alpha is estimated for each target.
    cv_alpha: bool or None
        If True, use a 2-fold 50/50 split (not LOO) for alpha selection.
        Required when combining non-LOO CV with alpha_per_target.
        Defaults to False to preserve backward compatibility.
    solver: str or None
        Solver used for RidgeCV in RidgeAlphaCV. If None, defaults to sklearn's "svd" solver.
        "svd" efficiently handles per-target alpha arrays and supports sklearn's Array API dispatch.
        Only used when cv_alpha is True.
    backend: {"sklearn", "blockwise"}
        Host-staged float64 covariance/LOO backend (default blockwise).
        Blockwise inherits the parent device and never falls back; cv_alpha=True and
        an explicit solver are unsupported.
    block_size: int
        Maximum delayed rows staged per CUDA block (blockwise only).
    fit_intercept: bool
        Fit an intercept (default True).
    y_scaler: tp.Optional[tp.Literal["StandardScaler", "RobustScaler"]]
        Optional scaler for the target variable. Can be "StandardScaler" or "RobustScaler".
    """

    name: tp.Literal["RidgeCV"] = "RidgeCV"
    alphas: list[float] = np.logspace(1, 4, 8).tolist()
    alpha_per_target: bool = True
    fit_intercept: bool = True
    backend: tp.Literal["sklearn", "blockwise"] = "blockwise"
    block_size: PositiveInt = 4096
    cv_alpha: bool | None = None
    solver: (
        tp.Literal["svd", "cholesky", "lsqr", "sparse_cg", "sag", "saga", "lbfgs"] | None
    ) = None
    y_scaler: tp.Literal["StandardScaler", "RobustScaler"] | None = None
    _model_class = linear_model.RidgeCV

    def _exca_uid_dict_override(self) -> dict[str, tp.Any]:
        data = exca.utils.ConfigExporter(
            uid=True, exclude_defaults=True, ignore_first_override=True
        ).apply(self)
        data["name"] = self.name
        if self.backend == "blockwise":
            data.update(backend=self.backend, block_size=self.block_size)
        else:
            data.pop("backend", None)
            data.pop("block_size", None)
        return data

    def build(self, device: tp.Literal["cpu", "cuda"] | None = None):
        if self.backend == "blockwise":
            if self.cv_alpha or self.solver is not None:
                raise ValueError(
                    "blockwise alpha selection uses exact training LOO; "
                    "cv_alpha=True is unsupported two-fold selection, and solver must be None"
                )
            return BlockwiseRidgeCV(
                alphas=self.alphas,
                fit_intercept=self.fit_intercept,
                alpha_per_target=self.alpha_per_target,
                block_size=self.block_size,
                device="cpu" if device is None else device,
                y_scaler=self.y_scaler,
            )
        if self.cv_alpha and self.alpha_per_target:
            if not self.fit_intercept:
                raise ValueError("RidgeAlphaCV only supports fit_intercept=True")
            # sklearn RidgeCV does not support cv + alpha_per_target,
            # fall back to RidgeAlphaCV which handles it manually
            regressor = RidgeAlphaCV(alphas=self.alphas, solver=self.solver)
        else:
            regressor_config = self.model_dump(
                exclude={
                    "name",
                    "y_scaler",
                    "cv_alpha",
                    "solver",
                    "backend",
                    "block_size",
                }
            )
            regressor = self._model_class(**regressor_config)

        if self.y_scaler is not None:
            y_transformer = getattr(preprocessing, self.y_scaler)()
            return TransformedTargetRegressor(
                regressor=regressor,
                transformer=y_transformer,
                # check_inverse's np.allclose breaks on CUDA y; standard scalers invert exactly so no need to check here
                check_inverse=False,
            )
        return regressor


class RidgeClassifierCVConfig(SklearnModelConfig):
    """Ridge classifier with built-in cross-validation

    alphas: tp.List[float]
        List of alpha values to try during cross-validation.
    class_weight: {"balanced"} or None
        Passed straight to :class:`sklearn.linear_model.RidgeClassifierCV`.
        ``None`` (default) gives every sample equal weight, so on an
        imbalanced design (e.g. a P300 oddball with ~5x more NonTarget than
        Target) the ridge fit is pulled toward the majority class and the
        classifier tends to predict it everywhere — yielding balanced
        accuracy stuck at chance.  Set ``"balanced"`` to weight each class by
        the inverse of its frequency so minority-class examples count fairly.

    """

    name: tp.Literal["RidgeClassifierCV"] = "RidgeClassifierCV"
    alphas: list[float] = np.logspace(1, 4, 8).tolist()
    class_weight: tp.Literal["balanced"] | None = None
    _model_class = linear_model.RidgeClassifierCV


class DummyClassifierConfig(SklearnModelConfig):
    """Dummy classifier for baseline comparisons

    strategy: tp.Literal["most_frequent", "stratified", "prior", "uniform"]
        Strategy to use for generating predictions. Options include "most_frequent", "stratified", "prior", and "uniform".
    """

    name: tp.Literal["DummyClassifier"] = "DummyClassifier"
    strategy: tp.Literal["most_frequent", "stratified", "prior", "uniform"] = "prior"
    _model_class = dummy.DummyClassifier


class RidgeAlphaCV(BaseEstimator):
    """Ridge with 2-fold CV for alpha selection and per-target alpha.

    Selects the best alpha independently for each target using a 2-fold
    50/50 split (not LOO), then refits on all data with grouped alphas.

    Uses svd solver by default (handle per-target alpha arrays efficiently + sklearn Array_API compatible)

    Parameters
    ----------
    alphas: list of float
        list of alphas to check
    solver: str or None
        Solver for ``sklearn.linear_model.Ridge``.  ``None`` ends up returning ``"svd"`` (default)
        SVD handle per-target alpha arrays efficiently via broadcasting, and supports sklearn Array API dispatch
    """

    def __init__(
        self,
        alphas: np.ndarray | list[float],
        solver: (
            tp.Literal["svd", "cholesky", "lsqr", "sparse_cg", "sag", "saga", "lbfgs"]
            | None
        ) = "svd",
    ) -> None:
        super().__init__()
        self.alphas = np.asarray(alphas, dtype=float)
        self.solver = solver if solver is not None else "svd"
        self.alpha_: np.ndarray
        self._ridge: linear_model.Ridge | None = None

    def fit(
        self, x: np.ndarray | torch.Tensor, y: np.ndarray | torch.Tensor
    ) -> "RidgeAlphaCV":
        if y.ndim == 1:
            y = y[:, None]
        n_targets = y.shape[1]
        mid = len(x) // 2
        folds = [
            (x[:mid], y[:mid], x[mid:], y[mid:]),
            (x[mid:], y[mid:], x[:mid], y[:mid]),
        ]
        xp, _, device = get_namespace_and_device(x)
        errors = xp.zeros((len(self.alphas), n_targets), device=device, dtype=y.dtype)
        for x_train, y_train, x_val, y_val in folds:
            for i, alpha in enumerate(self.alphas):
                ridge = linear_model.Ridge(alpha=float(alpha), solver=self.solver)
                ridge.fit(x_train, y_train)
                # sklearn returns 1D preds when y has a single target; reshape to
                # (n_samples, n_targets) so subtraction aligns correctly.
                out = ridge.predict(x_val).reshape(y_val.shape)
                errors[i] += ((out - y_val) ** 2).mean(axis=0)
        idx_best_alpha = xp.argmin(errors, axis=0)
        # to numpy (off GPU) to "fancy" index the numpy self.alphas.
        self.alpha_ = self.alphas[_convert_to_numpy(idx_best_alpha, xp=xp)]

        if not isinstance(x, np.ndarray) and self.solver != "svd":
            # https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/linear_model/_ridge.py#L646
            raise ValueError(
                "sklearn Array API dispatch only supports solver == 'svd'"
                " for non-numpy inputs"
            )

        if self.solver == "cholesky":
            # Grouped final fit: one Ridge per unique alpha.
            # cholesky loops per-target when alphas differ, so grouping
            # avoids that overhead for high-dim Y.
            # https://github.com/scikit-learn/scikit-learn/blob/da08f3d/sklearn/linear_model/_ridge.py#L201
            n_features = x.shape[1]
            self._ridge = linear_model.Ridge(alpha=self.alpha_, solver=self.solver)
            self._ridge.coef_ = xp.empty(
                (n_targets, n_features), dtype=x.dtype, device=device
            )
            self._ridge.intercept_ = xp.empty(n_targets, dtype=x.dtype, device=device)
            self._ridge.n_features_in_ = n_features
            for alpha in np.unique(self.alpha_):
                idx = np.where(self.alpha_ == alpha)[0]
                ridge = linear_model.Ridge(alpha=float(alpha), solver=self.solver)
                ridge.fit(x, y[:, idx])
                self._ridge.coef_[idx, :] = ridge.coef_
                self._ridge.intercept_[idx] = ridge.intercept_

        else:
            # Regular fit
            # SVD solver (default) handles per-target alpha arrays efficiently
            # via broadcasting — no need to group by unique alpha.

            # The iterative solvers (lsqr, sparse_cg, sag, saga, lbfgs) are
            # fundamentally single-target solvers so wouldn't benefit from
            # grouping by unique alpha.
            self._ridge = linear_model.Ridge(alpha=self.alpha_, solver=self.solver)
            self._ridge.fit(x, y)

        return self

    def predict(self, x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        if self._ridge is None:
            name = self.__class__.__name__
            raise RuntimeError(f"{name}.fit must be called before calling predict")
        out = self._ridge.predict(x)
        if out.ndim == 1:
            out = out[:, None]
        return out


class BlockwiseRidgeCV(sklearn.base.RegressorMixin, sklearn.base.BaseEstimator):
    """Host-staged ridge with exact training LOO alpha selection.

    Dense float32/float64 NumPy/Torch inputs use the shared delayed-block kernel.
    All fitting calculations are float64; fitted coefficients/intercepts are
    portable host arrays in X's dtype. ``cv_mse_`` stores (alpha, target) means;
    ``best_score_`` is selected negative LOO MSE. Ties keep the first alpha.

    CUDA memory: O(p² + p×targets + alphas×targets + block_size×(p+targets)),
    plus eigensolver workspace. CUDA never falls back; CPU is an explicit backend.
    Weights, sparse/nonfinite inputs, custom scoring/CV and per-sample CV storage
    are unsupported. No positive eigenvalues are truncated; nonfinite statistics,
    scores or fitted parameters, and unresolved regularization, raise before fitted
    state is published. Parity with sklearn SVD is numerical, not bitwise.
    """

    def __init__(
        self,
        alphas: tp.Sequence[float] = (0.1, 1.0, 10.0),
        *,
        fit_intercept: bool = True,
        alpha_per_target: bool = False,
        block_size: int = 4096,
        device: str = "cuda",
        y_scaler: str | None = None,
    ):
        self.alphas = alphas
        self.fit_intercept = fit_intercept
        self.alpha_per_target = alpha_per_target
        self.block_size = block_size
        self.device = device
        self.y_scaler = y_scaler

    def _validate_options(self) -> np.ndarray:
        if (
            isinstance(self.block_size, bool)
            or not isinstance(self.block_size, int)
            or self.block_size < 1
        ):
            raise ValueError("block_size must be a positive integer")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("BlockwiseRidgeCV requires an available CUDA device")
        if self.y_scaler not in (None, "StandardScaler", "RobustScaler"):
            raise ValueError("unsupported y_scaler")
        alphas = np.asarray(self.alphas, dtype=np.float64)
        if (
            alphas.ndim != 1
            or not len(alphas)
            or not np.isfinite(alphas).all()
            or (alphas <= 0).any()
        ):
            raise ValueError(
                "alphas must be a nonempty sequence of finite positive values"
            )
        return alphas

    @staticmethod
    def _input_dtype(X: np.ndarray | torch.Tensor) -> torch.dtype:
        if not isinstance(X, (np.ndarray, torch.Tensor)) or X.ndim != 2:
            raise ValueError("X must be a dense 2-D numpy array or torch tensor")
        if not X.shape[0] or not X.shape[1]:
            raise ValueError("X must have nonempty sample and feature dimensions")
        if isinstance(X, torch.Tensor):
            if X.layout != torch.strided or X.dtype not in (torch.float32, torch.float64):
                raise ValueError("X must be dense float32 or float64")
            return X.dtype
        if X.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("X must be dense float32 or float64")
        return {np.dtype("float32"): torch.float32, np.dtype("float64"): torch.float64}[
            X.dtype
        ]

    def fit(
        self,
        X: np.ndarray | torch.Tensor,
        y: np.ndarray | torch.Tensor,
        sample_weight=None,
    ):
        if sample_weight is not None:
            raise ValueError("BlockwiseRidgeCV does not support sample_weight")
        return self.fit_delayed(X, y, delays=None)

    @torch.no_grad()
    def fit_delayed(
        self,
        X: np.ndarray | torch.Tensor,
        y: np.ndarray | torch.Tensor,
        delays: tp.Sequence[int] | None,
    ):
        alphas = self._validate_options()
        dtype = self._input_dtype(X)
        n = int(X.shape[0])
        if n < 2:
            raise ValueError("LOO requires at least two samples")
        delays = None if delays is None else tuple(delays)
        p = int(X.shape[1]) * (1 if delays is None else len(delays))
        blocks = _DelayedRegressor._block_factory(
            X, self.block_size, delays, host_stage=True
        )
        if delays is not None and any(abs(d) > n for d in delays):
            raise ValueError("training delays must satisfy abs(delay) <= n_samples")
        if (
            not isinstance(y, (np.ndarray, torch.Tensor))
            or y.ndim not in (1, 2)
            or len(y) != n
        ):
            raise ValueError("y must be a dense 1-D/2-D array with len(y) == len(X)")
        if isinstance(y, torch.Tensor) and y.layout != torch.strided:
            raise ValueError("y must be dense")
        y_ndim = y.ndim
        y_array = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else y
        if y_array.dtype.kind not in "biuf":
            raise ValueError("y must contain real numeric values")
        if not np.isfinite(y_array).all() or (y.ndim == 2 and not y.shape[1]):
            raise ValueError("y must have nonempty targets and finite values")
        y_array = y_array.reshape(n, -1)
        target_scaler = None
        if self.y_scaler is not None:
            target_scaler = getattr(preprocessing, self.y_scaler)()
            y_array = target_scaler.fit_transform(y_array)
            if not np.isfinite(y_array).all() or any(
                not np.isfinite(value).all()
                for value in vars(target_scaler).values()
                if isinstance(value, np.ndarray)
            ):
                raise RuntimeError("target scaling is not finite; rescale targets")
        y_host = torch.as_tensor(np.ascontiguousarray(y_array)).to(dtype=torch.float64)
        t = y_host.shape[1]
        dev = torch.device(self.device)
        x_mean = torch.zeros(p, dtype=torch.float64, device=dev)
        if self.fit_intercept:
            for _, _, block in blocks():
                x_mean += torch.as_tensor(block).to(dev, torch.float64).sum(dim=0)
            x_mean /= n
        y_mean = (
            y_host.mean(dim=0).to(dev)
            if self.fit_intercept
            else torch.zeros(t, dtype=torch.float64, device=dev)
        )
        cov = torch.zeros((p, p), dtype=torch.float64, device=dev)
        cross = torch.zeros((p, t), dtype=torch.float64, device=dev)
        for start, stop, block in blocks():
            block = torch.as_tensor(block)
            if not torch.isfinite(block).all():
                raise ValueError("X must contain only finite values")
            xb = block.to(dev, torch.float64) - x_mean
            yb = y_host[start:stop].to(dev) - y_mean
            cov.addmm_(xb.T, xb)
            cross.addmm_(xb.T, yb)
        del xb, yb, block
        if not torch.isfinite(cov).all():
            raise RuntimeError("covariance is not finite; rescale the design")
        if not torch.isfinite(cross).all():
            raise RuntimeError(
                "feature-target cross-products are not finite; rescale inputs/targets"
            )
        eig, vectors = torch.linalg.eigh(cov)
        del cov
        if not torch.isfinite(eig).all():
            raise RuntimeError(
                "covariance spectrum is not finite; rescale the design or use the explicit sklearn backend"
            )
        tolerance = torch.finfo(torch.float64).eps * p * eig.abs().max()
        if (eig < -tolerance).any():
            raise RuntimeError(
                "covariance has eigenvalues beyond negative round-off tolerance"
            )
        eig.clamp_min_(0)
        largest_inverse = (eig.min() + float(alphas.min())).reciprocal()
        if float(alphas.min()) <= tolerance or not torch.isfinite(largest_inverse):
            raise RuntimeError(
                "alpha is below covariance round-off resolution or overflows the ridge inverse;"
                " use the explicit sklearn backend"
            )
        projected_cross = vectors.T @ cross
        del cross
        if not torch.isfinite(projected_cross).all():
            raise RuntimeError(
                "projected feature-target cross-products are not finite; rescale inputs/targets"
            )
        errors = torch.zeros((len(alphas), t), dtype=torch.float64, device=dev)
        nonpositive_loo = torch.zeros((), dtype=torch.bool, device=dev)
        for start, stop, block in blocks():
            xb = torch.as_tensor(block).to(dev, torch.float64) - x_mean
            projected = xb @ vectors
            del xb
            squared = projected.square()
            yb = y_host[start:stop].to(dev) - y_mean
            for i, alpha in enumerate(alphas):
                inverse = (eig + float(alpha)).reciprocal()
                residual = yb - projected @ (projected_cross * inverse[:, None])
                denominator = 1 - squared @ inverse
                if self.fit_intercept:
                    denominator -= 1 / n
                nonpositive_loo |= (denominator <= 0).any()
                errors[i] += (residual / denominator[:, None]).square().sum(dim=0)
        del projected, squared, yb, residual, block
        if nonpositive_loo:
            raise RuntimeError("nonpositive LOO denominator; increase regularization")
        if not torch.isfinite(errors).all():
            raise RuntimeError("LOO errors are not finite; rescale inputs/targets")
        scores = -errors / n
        per_target = self.alpha_per_target and t > 1
        objective = scores if per_target else scores.mean(dim=1, keepdim=True)
        indices = objective.argmax(dim=0)
        alpha = (
            alphas[indices.cpu().numpy()]
            if per_target
            else float(alphas[int(indices[0])])
        )
        best = scores.gather(0, indices.expand(t)[None])[0]
        best_score = (
            best.cpu().numpy()
            if self.alpha_per_target and y_ndim == 2
            else float(best.mean())
        )
        selected = torch.as_tensor(alpha, dtype=torch.float64, device=dev)
        coef = (vectors @ (projected_cross / (eig[:, None] + selected))).T
        intercept = (
            y_mean - coef @ x_mean
            if self.fit_intercept
            else torch.zeros(t, dtype=torch.float64, device=dev)
        )
        coef, intercept = coef.cpu().to(dtype), intercept.cpu().to(dtype)
        if not (torch.isfinite(coef).all() & torch.isfinite(intercept).all()):
            raise RuntimeError(
                f"fitted parameters are not finite in {dtype}; rescale inputs/targets"
            )
        if not np.isfinite(best_score).all():
            raise RuntimeError("LOO score is not finite; rescale inputs/targets")
        self._y_ndim, self.target_scaler_ = y_ndim, target_scaler
        self.cv_mse_ = (errors / n).cpu().numpy()
        self.alpha_ = alpha
        self.best_score_: np.ndarray | float = best_score
        self.n_features_in_ = p
        self._input_features, self._delays = int(X.shape[1]), delays
        self.coef_, self.intercept_ = coef.numpy(), intercept.numpy()
        if t == 1:
            self.coef_ = self.coef_.ravel()
            if y_ndim == 1:
                self.intercept_ = self.intercept_[0]
        if not self.fit_intercept:
            self.intercept_ = 0.0
        return self

    @torch.no_grad()
    def predict_delayed(
        self, X: np.ndarray | torch.Tensor, delays: tp.Sequence[int] | None
    ):
        check_is_fitted(self, "coef_")
        self._validate_options()
        x_dtype = self._input_dtype(X)
        delays = None if delays is None else tuple(delays)
        p = int(X.shape[1]) * (1 if delays is None else len(delays))
        if (
            X.shape[1] != self._input_features
            or p != self.n_features_in_
            or delays != self._delays
        ):
            raise ValueError("prediction features/delays must match the fitted design")
        coef_dtype = torch.as_tensor(self.coef_).dtype
        dtype = torch.promote_types(x_dtype, coef_dtype)
        if isinstance(X, torch.Tensor) and X.dtype != coef_dtype:
            raise ValueError("torch prediction dtype must match the fitted coefficients")
        coef = torch.as_tensor(self.coef_, device=self.device, dtype=dtype).reshape(-1, p)
        intercept = torch.as_tensor(self.intercept_, device=self.device, dtype=dtype)
        pred = torch.empty((len(X), coef.shape[0]), dtype=dtype)
        blocks = _DelayedRegressor._block_factory(
            X, self.block_size, delays, host_stage=True
        )
        for start, stop, block in blocks():
            block = torch.as_tensor(block)
            if not torch.isfinite(block).all():
                raise ValueError("X must contain only finite values")
            pred[start:stop] = (block.to(self.device, dtype) @ coef.T + intercept).cpu()
        if self.target_scaler_ is not None:
            pred = torch.as_tensor(self.target_scaler_.inverse_transform(pred.numpy()))
        if self._y_ndim == 1 or (pred.shape[1] == 1 and self.target_scaler_ is None):
            pred = pred.ravel()
        return pred.to(X.device) if isinstance(X, torch.Tensor) else pred.numpy()

    def predict(self, X: np.ndarray | torch.Tensor):
        return self.predict_delayed(X, delays=None)


# Union type for all sklearn model configs
SklearnModelConfigUnion = tp.Annotated[
    RidgeClassifierCVConfig | RidgeCVConfig | DummyClassifierConfig,
    Field(discriminator="name"),
]


class LinearPipelineConfig(BaseModel):
    """
    Linear pipeline configuration that includes a scaler and a sklearn model.

    estimator: SklearnModelConfigUnion
        An instance of a sklearn model configuration (e.g., RidgeCVConfig, RidgeClassifierCVConfig, DummyClassifierConfig).
    x_scaler: tp.Literal["StandardScaler", "RobustScaler"]
        Scaler to apply to the input extractors. Can be "StandardScaler" or "RobustScaler".
    """

    estimator: SklearnModelConfigUnion
    x_scaler: tp.Literal["StandardScaler", "RobustScaler"] = "StandardScaler"
    model_config = ConfigDict(extra="forbid")

    def build(self, device: tp.Literal["cpu", "cuda"] | None = None):
        # get model
        model = (
            self.estimator.build(device=device)
            if isinstance(self.estimator, RidgeCVConfig)
            else self.estimator.build()
        )

        # get x scaler
        x_scaler = getattr(preprocessing, self.x_scaler)()

        # Create pipeline
        pipeline = make_pipeline(x_scaler, model)
        return pipeline


# helper function
def _get_index_from_query(events: pd.DataFrame, query: str) -> list[int]:
    relevant_events = events.copy().reset_index(drop=True)
    sel = relevant_events.query(query).index
    return sel.tolist()


def _array_api_setup_context(X: tp.Any) -> tp.ContextManager:
    """Context to manage Array API setup.
    If ``X`` is not a tensor, this is a no-op.
    Otherwise, check that array API is correctly setup and return a
    context to setup sklearn with array_api dispatch

    """
    if not isinstance(X, torch.Tensor):
        return contextlib.nullcontext()
    if os.environ.get("SCIPY_ARRAY_API") != "1":
        raise RuntimeError(
            "SCIPY_ARRAY_API=1 must be set before importing scipy/sklearn "
            "to enable Array API dispatch on torch tensors."
            "Example: `os.environ['SCIPY_ARRAY_API'] = '1'` at the beginning "
            "of the script, before importing sklearn or scipy"
        )
    return sklearn.config_context(array_api_dispatch=True)


class _DelayedRegressor:
    """``mne.decoding.ReceptiveField`` fit/predict on numpy or torch (Array API) data:
    ``estimator`` regresses on time-delayed copies of X."""

    def __init__(self, estimator: tp.Any, tmin: float, tmax: float, frequency: float):
        if tmin > tmax:
            raise ValueError(f"tmin ({tmin}) must be at most tmax ({tmax})")
        self.estimator = estimator
        self.delays = range(round(tmin * frequency), round(tmax * frequency) + 1)

    @staticmethod
    def _block_factory(
        X: tp.Any,
        block_size: int,
        delays: tp.Sequence[int] | None = None,
        *,
        host_stage: bool = False,
    ) -> tp.Callable[[], tp.Iterator[tuple[int, int, tp.Any]]]:
        """Replayable row blocks that own their storage; X must not change during use.

        The sole eager/blockwise lag kernel: means are computed once per call, in X's
        native dtype/device. ``host_stage`` moves unlagged Torch data and means to the
        CPU; ``delays=None`` yields raw rows.
        """
        if (
            isinstance(block_size, bool)
            or not isinstance(block_size, int)
            or block_size < 1
        ):
            raise ValueError("block_size must be a positive integer")
        if X.ndim != 2 or not X.shape[0] or not X.shape[1]:
            raise ValueError("X must have nonempty 2-D sample/feature dimensions")
        n_times, n_feats = int(X.shape[0]), int(X.shape[1])
        delays = None if delays is None else tuple(delays)
        if delays is not None and (
            not delays or any(not isinstance(d, (int, np.integer)) for d in delays)
        ):
            raise ValueError("delays must be a nonempty sequence of integers")
        # native ops: no sklearn dispatch prerequisite
        xp: tp.Any = torch if isinstance(X, torch.Tensor) else np
        mean, offsets = None, []
        if delays is not None:
            mean = xp.mean(X, axis=0)
            offsets = [
                mean - xp.mean(X[max(0, -d) : n_times - max(0, d)], axis=0)
                if abs(d) < n_times
                else mean * 0
                for d in delays
            ]
        source = X
        if host_stage and isinstance(X, torch.Tensor):
            source = X.detach().cpu()
            if mean is not None:
                mean = mean.detach().cpu()
                offsets = [offset.detach().cpu() for offset in offsets]

        device = source.device if isinstance(source, torch.Tensor) else None

        def replay() -> tp.Iterator[tuple[int, int, tp.Any]]:
            for start in range(0, n_times, block_size):
                stop = min(start + block_size, n_times)
                if delays is None:
                    block = source[start:stop]
                    block = (
                        block.clone() if isinstance(block, torch.Tensor) else block.copy()
                    )
                else:
                    block = xp.empty(
                        (stop - start, n_feats, len(delays)),
                        dtype=source.dtype,
                        device=device,
                    )
                    for i, d in enumerate(delays):
                        block[:, :, i] = mean
                        lo, hi = max(start, max(0, d)), min(stop, n_times - max(0, -d))
                        if lo < hi:
                            block[lo - start : hi - start, :, i] = (
                                source[lo - d : hi - d] + offsets[i]
                            )
                    block = xp.reshape(block, (stop - start, -1))
                yield start, stop, block

        return replay

    def _delay(self, X: tp.Any) -> tp.Any:
        # eager path: original device, shared kernel
        factory = self._block_factory(X, int(X.shape[0]), self.delays)
        return next(factory())[2]

    def fit(self, X: tp.Any, Y: tp.Any) -> tp.Self:
        if isinstance(self.estimator, BlockwiseRidgeCV):
            self.estimator.fit_delayed(X, Y, self.delays)
        else:
            with _array_api_setup_context(X):
                self.estimator.fit(self._delay(X), Y)
        return self

    def predict(self, X: tp.Any) -> tp.Any:
        if isinstance(self.estimator, BlockwiseRidgeCV):
            pred = self.estimator.predict_delayed(X, self.delays)
        else:
            with _array_api_setup_context(X):
                pred = self.estimator.predict(self._delay(X))
        return pred.reshape(X.shape[0], -1)


def _resolve_device(
    device: tp.Literal["auto", "cpu", "cuda"] | None,
) -> tp.Literal["cpu", "cuda"] | None:
    """Resolve ``"auto"`` to ``"cuda"`` when a GPU is visible, else ``None``.

    The CPU fallback is ``None`` (the numpy/scipy path, which every metric
    supports), not ``"cpu"`` (torch on CPU via the Array API, which
    ``Accuracy``/``SpearmanR``/``BalancedAccuracy`` do not).  Other values pass
    through unchanged.
    """
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    logger.warning(
        "device='auto' but no CUDA GPU is visible on this host; running on the "
        "CPU (numpy) path instead. Check the job's GPU placement if one was requested."
    )
    return None


def _check_device_available(device: tp.Literal["auto", "cpu", "cuda"] | None) -> None:
    if device is None or device in {"cpu", "auto"}:
        return
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "device='cuda' was requested but torch.cuda.is_available() "
                "is False. Either run on a host with a working CUDA + GPU "
                "setup, or set device='cpu' / device=None."
            )
        return
    raise ValueError(  # pragma: no cover - guarded by Literal at type level
        f"Unsupported device {device!r}; expected 'cpu', 'cuda', or None."
    )
