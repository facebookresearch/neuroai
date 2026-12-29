# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Fit-once baselines: the distribution-based :class:`DummyPredictor` and classical
sklearn/pyriemann pipelines.

They are fit once at model-build time on the training (and validation) set and
wrapped as eval-only modules, so they run through the standard Lightning
evaluation loop; configs set ``eval_only: true``.
"""

import dataclasses
import functools
import logging
import math
import typing as tp

import numpy as np
import pydantic
import torch
from pyriemann.estimation import CoSpectra, Covariances, Shrinkage, XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from torch import nn

from neuraltrain.models.base import BaseBrainModelConfig, BrainModelBuildContext
from neuraltrain.models.common import INVALID_POS_VALUE
from neuraltrain.models.utils import inject_from_context

from .utils import log_mean_count

LOGGER = logging.getLogger(__name__)

ChannelReduction: tp.TypeAlias = tp.Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
"""``(neuro, channel_positions) -> features`` collapse applied while streaming."""


@dataclasses.dataclass(frozen=True)
class FitOnceBuildContext(BrainModelBuildContext):
    """:class:`BrainModelBuildContext` of the fit-once baselines, which the factory
    builds for :class:`BaseFitOnceModelConfig` models only.

    Attributes
    ----------
    ctc_blank_idx : int or None
        Blank-token index of a CTC loss (``None`` for other tasks), for
        :class:`DummyPredictor`'s most-frequent-character baseline.
    log_rate_targets : bool
        Whether the loss reads the predictions as log rates of count targets
        (``PoissonNLLLoss(log_input=True)``), for :class:`DummyPredictor`'s mean.
    load_targets : callable or None
        Loads the (train, optionally train+val) targets on demand.
    load_neuro_targets : callable or None
        Same for the ``(neuro, target)`` tensors.
    load_reduced_neuro_targets : callable or None
        Same, applying a ``(neuro, channel_positions)`` reduction per batch while
        streaming, so only the reduced features are held (the full ``(N, C, T)``
        pool is ~220 GiB on the iEEG contact union).
    """

    ctc_blank_idx: int | None = None
    log_rate_targets: bool = False
    load_targets: tp.Callable[[], torch.Tensor] | None = None
    load_neuro_targets: tp.Callable[[], tuple[torch.Tensor, torch.Tensor]] | None = None
    load_reduced_neuro_targets: (
        tp.Callable[
            [ChannelReduction],
            tuple[torch.Tensor, torch.Tensor],
        ]
        | None
    ) = None


class BaseFitOnceModelConfig(BaseBrainModelConfig):
    """Base of the fit-once baselines, built from a :class:`FitOnceBuildContext`."""

    def build_from_context(  # type: ignore[override]
        self, ctx: FitOnceBuildContext
    ) -> nn.Module:
        return self.build(**inject_from_context(self.build, ctx))


# Soft threshold for logging a memory warning; no hard cap.
_MEMORY_WARN_BYTES = 5 * 1024**3  # 5 GiB


class SklearnBaseline(BaseFitOnceModelConfig):
    """Abstract base for classical sklearn/pyriemann baselines.

    Subclasses implement :meth:`_normalise_targets` and :meth:`_head`, and may
    replace the covariance pipeline of :meth:`_build_pipeline`; this class owns
    the fit-time plumbing (flat-trial dropping, subsampling, PD-fallback metric
    retry).

    Parameters
    ----------
    max_fit_samples
        Cap on the number of training trials passed to ``pipe.fit``.  Larger
        datasets are uniformly (or stratified) subsampled; set ``<= 0`` to
        disable the cap.  The iterative Riemannian mean is fragile at very large
        N (it failed at N=223k on the multilabel artifact task), and the linear
        head saturates well below the default.
    random_state
        Seed used for stratified / uniform subsampling.
    min_trial_variance
        Trials whose variance (over channels and time) is ``<=`` this threshold
        are dropped before fitting, because OAS-shrunk covariances of a flat
        trial are still all-zero (not PD) and would break ``logm`` downstream.
        Set to ``<= 0`` to disable flat-trial dropping.
    cov_estimator
        Covariance shrinkage estimator passed to
        :class:`pyriemann.estimation.Covariances` / :class:`XdawnCovariances`
        (``"oas"``, ``"lwf"``, ``"scm"``, ...).
    ts_metric
        Riemannian metric for :class:`pyriemann.tangentspace.TangentSpace`
        (``"riemann"``, ``"logeuclid"``, ``"euclid"``, ...).  ``"riemann"``
        matches the moabb ``TSLR.yml`` pipeline.
    cov_shrinkage
        Additive covariance regularization for numerical stability (fraction
        of the mean diagonal element, applied via
        :class:`pyriemann.estimation.Shrinkage`).
    """

    max_fit_samples: int = 20_000
    random_state: int = 0
    min_trial_variance: float = 1e-8
    cov_estimator: str = "oas"
    ts_metric: str = "riemann"
    cov_shrinkage: float = 0.1

    # Each kind-specific base sets this to ``"classifier"`` / ``"regressor"``.
    _kind: tp.ClassVar[tp.Literal["classifier", "regressor"]]

    def build(
        self,
        load_neuro_targets: (
            tp.Callable[[], tuple[torch.Tensor, torch.Tensor]] | None
        ) = None,
        frequency: float | None = None,
    ) -> "SklearnBaselineModel":
        """Fit the pipeline on the context's ``load_neuro_targets`` and wrap it."""
        assert load_neuro_targets is not None, (
            "SklearnBaseline requires `load_neuro_targets` in the build context."
        )
        X_train, y_train = load_neuro_targets()
        return self._build_from_arrays(X_train, y_train, frequency=frequency)

    def _build_from_arrays(
        self,
        X_train: np.ndarray | torch.Tensor,
        y_train: np.ndarray | torch.Tensor,
        frequency: float | None = None,
    ) -> "SklearnBaselineModel":
        # widened to f64 only once subsampling has capped N, bounding the copy
        X = np.asarray(X_train)
        y = (
            y_train.detach().cpu().numpy()
            if isinstance(y_train, torch.Tensor)
            else np.asarray(y_train)
        )
        if X.nbytes > _MEMORY_WARN_BYTES:
            LOGGER.warning(
                "SklearnBaseline: X_train is %.1f GiB (> 5 GiB). "
                "Classical pipeline may need substantial RAM; proceeding anyway.",
                X.nbytes / 1024**3,
            )

        X, y = self._drop_flat_trials(X, y)
        X, y = self._maybe_subsample(X, y)
        X = X.astype(np.float64, copy=False)

        y_norm, target_info = self._normalise_targets(y)
        LOGGER.info(
            "SklearnBaseline: fitting %s on X=%s y=%s (%s)...",
            type(self).__name__,
            X.shape,
            y_norm.shape,
            self._describe_target(target_info),
        )
        pipe = self._fit_with_fallback(
            X,
            y_norm,
            lambda ts_metric: self._build_pipeline(
                y=y_norm,
                target_info=target_info,
                ts_metric=ts_metric,
                frequency=frequency,
            ),
        )
        output_dim = self._compute_output_dim(y_norm, target_info)
        LOGGER.info(
            "SklearnBaseline: fit complete (kind=%s, output_dim=%d).",
            self._kind,
            output_dim,
        )
        return self._wrap_pipeline(pipe, output_dim)

    def _wrap_pipeline(self, pipe: Pipeline, output_dim: int) -> "SklearnBaselineModel":
        """The eval-only module serving *pipe*; :class:`_ReducedBaseline` replays
        its reduction there."""
        return SklearnBaselineModel(pipe, kind=self._kind, output_dim=output_dim)

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------
    def _normalise_targets(
        self, y_train: np.ndarray | torch.Tensor
    ) -> tuple[np.ndarray, dict[str, tp.Any]]:
        """Convert raw targets to sklearn-friendly form.

        Returns ``(y, info)`` where ``info`` is forwarded to
        :meth:`_build_pipeline` and :meth:`_compute_output_dim`.
        """
        raise NotImplementedError

    def _head(self, target_info: dict[str, tp.Any]) -> tp.Any:
        """The (unfitted) final estimator of the pipeline."""
        raise NotImplementedError

    def _build_pipeline(
        self,
        *,
        y: np.ndarray,
        target_info: dict[str, tp.Any],
        ts_metric: str,
        frequency: float | None = None,
    ) -> Pipeline:
        """Build (but do not fit) the pipeline: by default ``Covariances ->
        Shrinkage -> TangentSpace -> StandardScaler -> head``.

        ``ts_metric`` comes from :meth:`_fit_with_fallback`, ``frequency`` is the
        dataset sampling rate (``None`` when unresolved).  The scaler keeps the
        head's regularizer from being dominated by the most heavily-scaled
        (typically diagonal) tangent-space features, without which a fixed
        regularizer collapses predictions toward the training mean.
        """
        return make_pipeline(
            Covariances(estimator=self.cov_estimator),
            Shrinkage(shrinkage=self.cov_shrinkage),
            TangentSpace(metric=ts_metric),
            StandardScaler(),
            self._head(target_info),
        )

    def _compute_output_dim(self, y: np.ndarray, target_info: dict[str, tp.Any]) -> int:
        """Output dimensionality of the wrapped :class:`SklearnBaselineModel`."""
        raise NotImplementedError

    def _describe_target(self, target_info: dict[str, tp.Any]) -> str:
        """One-line human-readable description of the target for logging."""
        return self._kind

    # ------------------------------------------------------------------
    # Shared fit-time helpers
    # ------------------------------------------------------------------
    def _drop_flat_trials(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Drop trials whose per-channel variance is near zero.

        OAS-shrunk covariances of a flat (all-zero) trial are still all-zero
        and therefore not positive definite, which causes ``logm`` inside
        ``pyriemann.TangentSpace`` to fail.  Removing such trials up front
        avoids the need for opaque downstream regularization tweaks.
        """
        thresh = float(self.min_trial_variance)
        if thresh <= 0:
            return X, y
        per_trial_var = X.reshape(X.shape[0], -1).var(axis=-1)
        keep = per_trial_var > thresh
        dropped = int((~keep).sum())
        if dropped == 0:
            return X, y
        LOGGER.info(
            "SklearnBaseline: dropping %d/%d trials with variance <= %.1e "
            "before classical fit.",
            dropped,
            X.shape[0],
            thresh,
        )
        return X[keep], y[keep]

    def _maybe_subsample(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Uniformly subsample ``(X, y)`` to ``self.max_fit_samples`` trials.

        Keeps the full dataset when N <= cap.  Uses stratified sampling for 1D
        integer (multiclass) targets to preserve class balance; falls back to
        uniform sampling for 2D (one-hot or multilabel) and regression targets.
        """
        n = X.shape[0]
        cap = int(self.max_fit_samples)
        if cap <= 0 or n <= cap:
            return X, y

        rng = np.random.default_rng(self.random_state)

        if y.ndim == 1 and np.issubdtype(y.dtype, np.integer):
            classes, inverse = np.unique(y, return_inverse=True)
            n_per_class = np.maximum(1, (cap * np.bincount(inverse) // n))
            total = int(n_per_class.sum())
            if total < cap:
                extra = cap - total
                bumped = rng.choice(len(classes), size=extra, replace=True)
                for idx in bumped:
                    n_per_class[idx] += 1
            indices = np.concatenate(
                [
                    rng.choice(
                        np.flatnonzero(inverse == cls_idx), size=n_k, replace=False
                    )
                    for cls_idx, n_k in enumerate(n_per_class)
                ]
            )
        else:
            indices = rng.choice(n, size=cap, replace=False)

        indices = np.sort(indices)
        LOGGER.info(
            "SklearnBaseline: subsampling %d -> %d trials for classical fit "
            "(random_state=%d).",
            n,
            indices.size,
            self.random_state,
        )
        return X[indices], y[indices]

    def _fit_with_fallback(
        self,
        X: np.ndarray,
        y: np.ndarray,
        build_fn: tp.Callable[[str], Pipeline],
    ) -> Pipeline:
        """Fit the pipeline, retrying with more robust TangentSpace metrics.

        The iterative Frechet mean of ``"riemann"`` occasionally fails with
        "Matrices must be positive definite" on large, noisy EEG datasets (the
        multilabel artifact task), and so can ``"logeuclid"`` (``expm`` rejects
        negative eigenvalues); ``"euclid"`` (the arithmetic mean) cannot.
        """
        pd_error = "positive definite"
        candidates = list(dict.fromkeys([self.ts_metric, "logeuclid", "euclid"]))
        last_err: ValueError | None = None
        for idx, metric in enumerate(candidates):
            try:
                pipe = build_fn(metric)
                pipe.fit(X, y)
                if idx > 0:
                    LOGGER.warning(
                        "SklearnBaseline: %s succeeded with ts_metric=%r "
                        "after %d fallback(s).",
                        type(self).__name__,
                        metric,
                        idx,
                    )
                return pipe
            except ValueError as err:
                if pd_error not in str(err):
                    raise
                LOGGER.warning(
                    "SklearnBaseline: %s fit failed with ts_metric=%r (%s); %s",
                    type(self).__name__,
                    metric,
                    err,
                    "retrying with a more robust metric..."
                    if idx < len(candidates) - 1
                    else "no more fallbacks available.",
                )
                last_err = err
        assert last_err is not None
        raise last_err


class SklearnClassifier(SklearnBaseline):
    """Abstract classifier base.

    Owns the target-normalization logic (single-label vs multilabel, one-hot
    collapse) and the :class:`~sklearn.linear_model.LogisticRegressionCV` head.

    Parameters
    ----------
    lr_Cs
        Grid of inverse regularization strengths for
        :class:`~sklearn.linear_model.LogisticRegressionCV`.  A length-one
        grid degenerates to a fixed-``C`` fit.
    lr_cv
        Number of stratified CV folds used to select ``C`` from ``lr_Cs``.
    """

    lr_Cs: tuple[float, ...] = tuple(10.0**k for k in range(-3, 4))
    lr_cv: int = 5

    _kind: tp.ClassVar[tp.Literal["classifier", "regressor"]] = "classifier"
    # Whether this leaf supports ``(N, L)`` multilabel targets.  Set False on
    # leaves whose spatial-filter stage requires binary / single-label
    # multiclass targets (e.g. Xdawn).
    _supports_multilabel: tp.ClassVar[bool] = True

    def _normalise_targets(
        self, y_train: np.ndarray | torch.Tensor
    ) -> tuple[np.ndarray, dict[str, tp.Any]]:
        y, n_classes, is_multilabel = _normalise_classification_targets(y_train)
        if is_multilabel and not self._supports_multilabel:
            raise ValueError(
                f"SklearnBaseline: multilabel targets are not supported for "
                f"{type(self).__name__}.  Use CovTsLR for multilabel tasks instead."
            )
        return y, {"n_classes": n_classes, "is_multilabel": is_multilabel}

    def _compute_output_dim(self, y: np.ndarray, target_info: dict[str, tp.Any]) -> int:
        return int(target_info["n_classes"])

    def _describe_target(self, target_info: dict[str, tp.Any]) -> str:
        n_classes = target_info["n_classes"]
        suffix = ", multilabel" if target_info["is_multilabel"] else ""
        return f"n_classes={n_classes}{suffix}"

    def _head(self, target_info: dict[str, tp.Any]) -> tp.Any:
        return self._build_lr_head(is_multilabel=target_info["is_multilabel"])

    def _build_lr_head(
        self, is_multilabel: bool
    ) -> LogisticRegressionCV | OneVsRestClassifier:
        """``LogisticRegressionCV`` (wrapped in OvR for multilabel targets)."""
        lr = LogisticRegressionCV(
            Cs=list(self.lr_Cs),
            cv=self.lr_cv,
            max_iter=1000,
            class_weight="balanced",
            scoring="accuracy",
        )
        if is_multilabel:
            return OneVsRestClassifier(lr)
        return lr


class XdawnTsLR(SklearnClassifier):
    """XdawnCovariances + Shrinkage + TangentSpace + LogisticRegression.

    Classical ERP / P300 classification convention (moabb).

    Parameters
    ----------
    xdawn_nfilter
        Number of Xdawn spatial filters per class.
    xdawn_target_class
        Class index for which to compute Xdawn filters.  ``-1`` means
        auto-detect (use the minority class, which is the standard choice for
        ERP-style binary classification where one class evokes the ERP).
    """

    xdawn_nfilter: int = 4
    xdawn_target_class: int = -1
    # Xdawn benefits from Ledoit-Wolf shrinkage because it fits class-conditional
    # means; override the ``oas`` base default.
    cov_estimator: str = "lwf"
    _supports_multilabel: tp.ClassVar[bool] = False

    def _build_pipeline(
        self,
        *,
        y: np.ndarray,
        target_info: dict[str, tp.Any],
        ts_metric: str,
        frequency: float | None = None,
    ) -> Pipeline:
        n_classes = int(target_info["n_classes"])
        if self.xdawn_target_class == -1:
            counts = np.bincount(y, minlength=n_classes)
            target_class = int(np.argmin(counts))
            LOGGER.info(
                "SklearnBaseline: auto-detected Xdawn target class = %d "
                "(class counts: %s)",
                target_class,
                counts.tolist(),
            )
        else:
            target_class = self.xdawn_target_class
        return make_pipeline(
            XdawnCovariances(
                nfilter=self.xdawn_nfilter,
                classes=[target_class],
                estimator=self.cov_estimator,
            ),
            Shrinkage(shrinkage=self.cov_shrinkage),
            TangentSpace(metric=ts_metric),
            StandardScaler(),
            self._head(target_info),
        )


class CovTsLR(SklearnClassifier):
    """Covariances + Shrinkage + TangentSpace + LogisticRegression.

    Classical oscillatory / motor-imagery classification convention
    (moabb ``TSLR.yml``), keeping the full tangent-space feature vector, which
    dominates CSP+LR on the same covariances.  Supports multilabel targets via
    :class:`OneVsRestClassifier`.
    """


class _UpperTriLog1p(TransformerMixin, BaseEstimator):
    """Flatten ``(N, C, C, F)`` spectral matrices to ``(N, F * C*(C+1)/2)``.

    The diagonal entries of each frequency bin are per-channel PSD estimates
    (always non-negative), with a high dynamic range between SSVEP peaks and
    broadband noise: ``log1p`` compresses that range so the downstream linear
    classifier's regularizer does not get dominated by a single peak.  The
    off-diagonal entries are signed real cross-spectra (CoSpectra is the
    real part of the cross-spectrum) and are kept raw to preserve sign
    information; negative values would make ``log1p`` undefined anyway.
    """

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "_UpperTriLog1p":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if X.ndim != 4 or X.shape[1] != X.shape[2]:
            raise ValueError(
                f"_UpperTriLog1p expects (N, C, C, F) input, got shape {X.shape}"
            )
        n, c, _, f = X.shape
        iu, ju = np.triu_indices(c)
        feats = X[:, iu, ju, :]  # (N, K, F) with K = C*(C+1)/2
        is_diag = iu == ju
        # Diagonal entries are power (>= 0 for a valid co-spectrum) but numerical
        # noise can produce small negative values -- clamp before ``log1p``.
        feats = feats.astype(np.float64, copy=True)
        feats[:, is_diag, :] = np.log1p(np.clip(feats[:, is_diag, :], 0.0, None))
        return feats.reshape(n, -1)


class _CappedCoSpectra(CoSpectra):
    """:class:`CoSpectra` whose Welch window is capped to the trial length."""

    def transform(self, X: np.ndarray) -> np.ndarray:
        # a power of two: pyriemann rounds the window up to one
        window = min(self.window, 2 ** int(np.log2(X.shape[-1])))
        return CoSpectra(**self.get_params() | {"window": window}).transform(X)


class CoSpectraLogLR(SklearnClassifier):
    """CoSpectra + upper-tri log1p + StandardScaler + LogisticRegressionCV.

    Spectral classification baseline for steady-state paradigms (SSVEP,
    cVEP, FBCCA-style tasks) where class identity is encoded in a narrow
    band of sustained oscillations rather than an event-locked ERP.
    Computes per-trial co-spectral matrices via Welch-style overlapping
    windows (:class:`pyriemann.estimation.CoSpectra`), flattens the upper
    triangle of each frequency bin with ``log1p`` on the diagonal (power)
    and raw values on the off-diagonal (cross-spectra), then feeds the
    concatenated features to a CV-selected logistic regression.

    It does not tangent-space the spectral matrices: on MAMEM3 and Nakanishi2015
    this matched the tangent-space variant, without the filter-bank /
    stimulus-frequency plumbing of MOABB's ``SSVEP_TS+LR``.

    Parameters
    ----------
    frequency
        Sampling frequency of the inputs in Hz.  **Must** match the rate at
        which the :class:`~neuralset.extractors.neuro.EegExtractor` resamples
        the raw data (default ``120.0`` in the neuralbench defaults).  Only
        used to map FFT bins to physical frequencies when ``fmin``/``fmax``
        are set.
    window
        Welch-style FFT window length in samples; rounded up to the next
        power of two by pyriemann.  The resulting frequency resolution is
        ``frequency / next_pow2(window)`` Hz.  Trials shorter than it take the
        largest power of two they fit (64 samples for 1 s at 120 Hz).
    overlap
        Fractional overlap between consecutive Welch windows (0--1).
    fmin, fmax
        Optional band limits in Hz; frequencies outside ``[fmin, fmax]`` are
        dropped before flattening, reducing feature dimensionality.  Set
        both to ``None`` to keep every FFT bin up to Nyquist.
    """

    frequency: float = 120.0
    window: int = 128
    overlap: float = 0.75
    fmin: float | None = 2.0
    fmax: float | None = 40.0

    def _build_pipeline(
        self,
        *,
        y: np.ndarray,
        target_info: dict[str, tp.Any],
        ts_metric: str,
        frequency: float | None = None,
    ) -> Pipeline:
        del ts_metric  # no TangentSpace step
        fs = self.frequency if frequency is None else frequency  # the data's first
        return make_pipeline(
            _CappedCoSpectra(
                window=self.window,
                overlap=self.overlap,
                fmin=self.fmin,
                fmax=self.fmax,
                fs=fs,
            ),
            _UpperTriLog1p(),
            StandardScaler(),
            self._head(target_info),
        )


class _MeanSlope(TransformerMixin, BaseEstimator):
    """``(N, C, T)`` -> ``(N, 2C)``: per-channel window mean, then linear-fit slope."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "_MeanSlope":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if X.ndim != 3:
            raise ValueError(f"_MeanSlope expects (N, C, T) input, got shape {X.shape}")
        t = np.arange(X.shape[-1], dtype=np.float64)
        t -= t.mean()
        slope = X @ t / (t @ t)  # per sample, the scaler absorbs the rate
        return np.concatenate([X.mean(axis=-1), slope], axis=-1)


class MeanSlopeLR(SklearnClassifier):
    """Per-channel window mean and slope + StandardScaler + LogisticRegressionCV.

    Classical fNIRS feature baseline: the mean and slope of each HbO / HbR
    channel over the window summarize a block-design hemodynamic response.
    """

    def _build_pipeline(
        self,
        *,
        y: np.ndarray,
        target_info: dict[str, tp.Any],
        ts_metric: str,
        frequency: float | None = None,
    ) -> Pipeline:
        return make_pipeline(
            _MeanSlope(),
            StandardScaler(),
            self._head(target_info),
        )


# ----------------------------------------------------------------------
# Classical fNIRS hemodynamic baselines
# ----------------------------------------------------------------------
_FeatureMode = tp.Literal["mean_slope", "full_11", "hrf_glm"]


def _hrf_design_pinv(n_times: int, fs: float) -> np.ndarray:
    """Pseudo-inverse ``(2, T)`` of a canonical double-gamma HRF and its derivative."""
    t = np.arange(n_times, dtype=np.float64) / fs
    g1 = np.power(t, 5.0) * np.exp(-t) / math.factorial(5)
    g2 = np.power(t, 15.0) * np.exp(-t) / math.factorial(15)
    hrf = g1 - g2 / 6.0
    peak = float(np.max(np.abs(hrf)))
    hrf = hrf / (peak if peak > 1e-12 else 1.0)
    dhrf = np.gradient(hrf) if n_times > 1 else np.zeros_like(hrf)
    peak = float(np.max(np.abs(dhrf)))
    dhrf = dhrf / (peak if peak > 1e-12 else 1.0)
    tau = np.linspace(-1.0, 1.0, n_times, dtype=np.float64)
    design = np.stack([hrf, dhrf, np.ones_like(tau), tau], axis=-1)  # (T, 4)
    return np.linalg.pinv(design)[:2]


def _window_features(seg: np.ndarray, mode: _FeatureMode, frequency: float) -> np.ndarray:
    """Features of one ``(N, C, T)`` window; non-finite samples are ignored."""
    finite = np.isfinite(seg)
    counts = np.maximum(finite.sum(axis=-1, keepdims=True), 1)
    n_valid = counts[..., 0]  # (N, C)
    safe = np.where(finite, seg, 0.0)
    mean = safe.sum(axis=-1, keepdims=True) / counts  # (N, C, 1)
    centered = np.where(finite, seg - mean, 0.0)
    # OLS slope over the valid samples, on time rescaled to [-1, 1]
    tau = np.linspace(-1.0, 1.0, seg.shape[-1], dtype=np.float64)
    t_mean = np.where(finite, tau, 0.0).sum(axis=-1, keepdims=True) / counts
    t_zero = np.where(finite, tau - t_mean, 0.0)
    denom = (t_zero * t_zero).sum(axis=-1)
    ok = denom > 1e-12
    slope = np.where(ok, (t_zero * centered).sum(axis=-1) / np.where(ok, denom, 1.0), 0.0)
    if mode == "mean_slope":
        feats = [mean[..., 0], slope]
    elif mode == "hrf_glm":
        betas = np.einsum("nct,kt->nck", safe, _hrf_design_pinv(seg.shape[-1], frequency))
        feats = [betas[..., 0], betas[..., 1], mean[..., 0], slope]
    else:
        std = np.sqrt((centered * centered).sum(axis=-1) / n_valid)
        z = np.where(finite, centered / np.where(std > 1e-8, std, 1.0)[..., None], 0.0)
        rms = np.sqrt((safe * safe).sum(axis=-1) / n_valid)
        skew = np.where(std > 1e-8, (z**3).sum(axis=-1) / n_valid, 0.0)
        kurt = np.where(std > 1e-8, (z**4).sum(axis=-1) / n_valid - 3.0, 0.0)
        filled = np.where(finite, seg, mean)  # order statistics: NaN -> channel mean
        q25, median, q75 = np.percentile(filled, [25.0, 50.0, 75.0], axis=-1)
        feats = [mean[..., 0], std, filled.min(-1), filled.max(-1), median, q75 - q25]
        feats += [rms, slope, skew, kurt, finite.mean(axis=-1)]
    out = np.stack(feats, axis=-1).reshape(len(seg), -1)  # (N, C * n_features)
    return (
        out if mode != "full_11" else np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    )


def _hemodynamic_features(
    X: np.ndarray, mode: _FeatureMode, n_windows: int = 1, frequency: float = 10.0
) -> np.ndarray:
    """Per-channel fNIRS features of ``(N, C, T)`` trials on ``n_windows`` sub-windows.

    ``"mean_slope"``: mean and OLS slope (Naseer & Hong, 2015). ``"full_11"``:
    mean, std, min, max, median, iqr, rms, slope, skew, kurtosis, finite fraction
    (GeoNIRS). ``"hrf_glm"``: betas of a canonical double-gamma HRF and its
    derivative with constant and linear drift (Glover, 1999), mean and slope.
    """
    X = np.asarray(X, dtype=np.float64)
    segs = np.array_split(X, max(1, min(int(n_windows), X.shape[-1])), axis=-1)
    return np.concatenate([_window_features(s, mode, frequency) for s in segs], axis=-1)


class _HemodynamicClassifier(SklearnClassifier):
    """``_hemodynamic_features -> StandardScaler -> head`` (fNIRS baselines).

    Parameters
    ----------
    n_windows
        Number of equal temporal sub-windows the features are computed on.
    """

    n_windows: int = 1

    _features: tp.ClassVar[_FeatureMode] = "full_11"

    def _estimator(self, y: np.ndarray) -> tp.Any:
        raise NotImplementedError

    def _build_pipeline(
        self,
        *,
        y: np.ndarray,
        target_info: dict[str, tp.Any],
        ts_metric: str,
        frequency: float | None = None,
    ) -> Pipeline:
        head = self._estimator(y)
        fs = 10.0 if frequency is None else frequency  # HRF time axis fallback
        kw_args = dict(mode=self._features, n_windows=self.n_windows, frequency=fs)
        return make_pipeline(
            FunctionTransformer(_hemodynamic_features, kw_args=kw_args),
            StandardScaler(),
            OneVsRestClassifier(head) if target_info["is_multilabel"] else head,
        )


class MeanSlopeLDA(_HemodynamicClassifier):
    """Mean + slope features, shrinkage LDA (Naseer & Hong, 2015; Shin et al., 2017)."""

    lda_shrinkage: str | float | None = "auto"

    _features: tp.ClassVar[_FeatureMode] = "mean_slope"

    def _estimator(self, y: np.ndarray) -> tp.Any:
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=self.lda_shrinkage)


class StatisticalRBFSVM(_HemodynamicClassifier):
    """11 statistics, class-balanced RBF SVC (GeoNIRS; MtReNIRS ``Stat-SVM``)."""

    svm_C: float = 1.0
    svm_gamma: str | float = "scale"

    def _estimator(self, y: np.ndarray) -> tp.Any:
        return SVC(
            C=self.svm_C,
            gamma=self.svm_gamma,
            probability=True,
            class_weight="balanced",
            random_state=self.random_state,
        )


class HRFGLMLR(_HemodynamicClassifier):
    """Canonical HRF GLM betas, LogisticRegressionCV (Glover, 1999; Pinti et al., 2020)."""

    _features: tp.ClassVar[_FeatureMode] = "hrf_glm"

    def _estimator(self, y: np.ndarray) -> tp.Any:
        return self._build_lr_head(is_multilabel=False)


class HemodynamicKNN(_HemodynamicClassifier):
    """11 statistics, k-nearest neighbours."""

    n_neighbors: int = 5
    weights: str = "distance"

    def _estimator(self, y: np.ndarray) -> tp.Any:
        k = max(1, min(self.n_neighbors, len(y)))
        return KNeighborsClassifier(n_neighbors=k, weights=self.weights)


class HemodynamicRF(_HemodynamicClassifier):
    """11 statistics, class-balanced random forest."""

    n_estimators: int = 200

    def _estimator(self, y: np.ndarray) -> tp.Any:
        return RandomForestClassifier(
            self.n_estimators, class_weight="balanced", random_state=self.random_state
        )


class HemodynamicGBDT(_HemodynamicClassifier):
    """11 statistics, class-balanced histogram gradient boosting."""

    max_iter: int = 100

    def _estimator(self, y: np.ndarray) -> tp.Any:
        return HistGradientBoostingClassifier(
            max_iter=self.max_iter,
            class_weight="balanced",
            random_state=self.random_state,
        )


class HemodynamicNB(_HemodynamicClassifier):
    """Mean + slope features, Gaussian naive Bayes."""

    _features: tp.ClassVar[_FeatureMode] = "mean_slope"

    def _estimator(self, y: np.ndarray) -> tp.Any:
        return GaussianNB()


class SklearnRegressor(SklearnBaseline):
    """Abstract regressor base.

    Parameters
    ----------
    ridge_alphas
        Grid of regularization strengths for
        :class:`~sklearn.linear_model.RidgeCV`.  ``RidgeCV`` selects the best
        alpha via closed-form leave-one-out CV (effectively free on top of a
        single ``Ridge.fit``).  A length-one grid degenerates to a fixed-alpha
        fit.
    """

    ridge_alphas: tuple[float, ...] = tuple(10.0**k for k in range(-3, 4))
    _kind: tp.ClassVar[tp.Literal["classifier", "regressor"]] = "regressor"

    def _normalise_targets(
        self, y_train: np.ndarray | torch.Tensor
    ) -> tuple[np.ndarray, dict[str, tp.Any]]:
        y = _normalise_regression_targets(y_train)
        return y, {}

    def _compute_output_dim(self, y: np.ndarray, target_info: dict[str, tp.Any]) -> int:
        return 1 if y.ndim == 1 else int(y.shape[1])

    def _describe_target(self, target_info: dict[str, tp.Any]) -> str:
        return "regression"

    def _head(self, target_info: dict[str, tp.Any]) -> tp.Any:
        return RidgeCV(alphas=list(self.ridge_alphas))


class CovTsRidge(SklearnRegressor):
    """Covariances + Shrinkage + TangentSpace + StandardScaler + RidgeCV.

    Continuous-target regression baseline (e.g. age prediction), univariate or
    multi-output.
    """


class SklearnBaselineModel(nn.Module):
    """Wrap a fitted sklearn pipeline as an eval-only ``nn.Module``.

    The fitted pipeline is stored as a plain attribute (not a submodule) so
    torch does not try to move it to GPU or register parameters.  A dummy
    zero-requires-grad parameter keeps Lightning's optimizer-construction
    happy when paired with ``lr: 0.0`` + ``eval_only: true``.

    For classifiers, :meth:`forward` returns ``predict_proba`` (shape
    ``(B, n_classes)``).  For regressors, it returns ``predict`` reshaped
    to ``(B, output_dim)``.
    """

    def __init__(
        self,
        pipe: Pipeline,
        kind: tp.Literal["classifier", "regressor"],
        output_dim: int,
    ):
        super().__init__()
        self._pipe = pipe
        self._kind = kind
        self.output_dim = output_dim
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(
        self,
        x: torch.Tensor,
        **_: tp.Any,
    ) -> torch.Tensor:
        """Run the fitted sklearn pipeline on ``(B, C, T)`` input.

        Returns
        -------
        torch.Tensor
            Shape ``(B, output_dim)``, dtype float32, device matching ``x``.
        """
        x_np = x.detach().cpu().numpy().astype(np.float64, copy=False)

        # Saturated trials have rank-deficient covariances whose tangent-space
        # features are NaN; zeros (the standardized mean) give them the head's
        # training-mean prediction instead of crashing it.
        x_feat = x_np
        for _, step in self._pipe.steps[:-1]:
            x_feat = step.transform(x_feat)
        if not np.isfinite(x_feat).all():
            n_bad = int((~np.isfinite(x_feat)).any(axis=-1).sum())
            LOGGER.warning(
                "SklearnBaseline: %d/%d test trials produced non-finite "
                "features after the transform chain (likely saturated / "
                "rank-deficient covariances); imputing with zeros so the "
                "final estimator falls back to the training-mean prediction.",
                n_bad,
                x_feat.shape[0],
            )
            x_feat = np.nan_to_num(x_feat, nan=0.0, posinf=0.0, neginf=0.0)
        final = self._pipe.steps[-1][1]
        if self._kind == "classifier":
            # predict_proba has a column per class seen in training only: a class
            # missing from the (subsampled) training set gets zero probability
            out = np.zeros((len(x_feat), self.output_dim))
            out[:, final.classes_.astype(int)] = final.predict_proba(x_feat)
        else:
            out = final.predict(x_feat)
            if out.ndim == 1:
                out = out[:, None]
        return torch.from_numpy(out).to(device=x.device, dtype=torch.float32)


# ----------------------------------------------------------------------
# Channel-reduced baselines
# ----------------------------------------------------------------------
# stft's reflect pad indexes its leading axis with a CUDA grid dimension
_MAX_STFT_ROWS = 65535


def _recorded_channels(
    x: torch.Tensor, channel_positions: torch.Tensor, caller: str
) -> torch.Tensor:
    """``(B, C)`` mask of the channels each trial actually recorded.

    A channel counts as recorded when its ``channel_positions`` row is not
    ``INVALID_POS_VALUE`` in every dimension -- the sentinel
    ``ChannelPositions`` writes into the union slots ``_get_channels`` did not
    fill.
    """
    if x.ndim != 3:
        raise ValueError(f"{caller} expects (B, C, T) input, got shape {x.shape}")
    if channel_positions.shape[:2] != x.shape[:2]:
        raise ValueError(
            f"{caller} expects channel_positions of shape (B, C, D) matching "
            f"the (B, C) of x{tuple(x.shape)}; got {tuple(channel_positions.shape)}"
        )
    return ~(channel_positions == INVALID_POS_VALUE).all(dim=-1)


def _localised_trials(channel_positions: torch.Tensor) -> torch.Tensor:
    """``(B,)`` whether a trial recorded a contact with a known position.

    ``ChannelPositions(zero_unknown=True)`` puts a recorded contact without a
    position at the origin, which :func:`brain_volumes` reads as octant 7.
    """
    unknown = (channel_positions == 0).all(dim=-1)
    unrecorded = (channel_positions == INVALID_POS_VALUE).all(dim=-1)
    return (~unknown & ~unrecorded).any(dim=-1)


def brain_volumes(
    x: torch.Tensor, channel_positions: torch.Tensor, caller: str, n_volumes: int
) -> torch.Tensor:
    """``(B, C)`` brain volume of each channel, ``-1`` where unrecorded.

    The volumes split the brain about the coordinate origin, the anterior
    commissure of the MNI and ACPC montages ``ChannelPositions`` scales without
    offset: bit 0 is right (x >= 0), bit 1 anterior (y >= 0), bit 2 superior
    (z >= 0), the first ``log2(n_volumes)`` of them in use -- 1 whole brain,
    2 hemispheres, 4 quadrants, 8 octants.
    """
    if n_volumes not in (1, 2, 4, 8):
        raise ValueError(
            f"{caller} splits the brain into 1, 2, 4 or 8 volumes, got {n_volumes}"
        )
    recorded = _recorded_channels(x, channel_positions, caller)
    if channel_positions.shape[-1] != 3:
        raise ValueError(
            f"{caller} splits the brain into octants of 3D positions, got "
            f"{channel_positions.shape[-1]}D channel_positions; set "
            f"channel_positions.n_spatial_dims: 3"
        )
    n_bits = n_volumes.bit_length() - 1
    bits = (channel_positions[..., :n_bits] >= 0).long()
    weights = 2 ** torch.arange(n_bits, device=bits.device)
    return (bits * weights).sum(dim=-1).masked_fill(~recorded, -1)


def _mean_per_volume(
    values: torch.Tensor, volumes: torch.Tensor, n_volumes: int
) -> torch.Tensor:
    """Average ``(B, C, ...)`` into ``(B, n_volumes, ...)``; an empty volume reads 0.

    ``C`` is the study-wide contact union, so dividing by it would scale every
    trial by its own subject's montage size.
    """
    # masking the values too, not just the divisor: ``OnTheFlyPreprocessor``
    # retires a bad channel by invalidating its position, leaving its data
    weights = nn.functional.one_hot(volumes + 1, n_volumes + 1)[..., 1:]
    weights = weights.to(values.dtype)
    trailing = (1,) * (values.ndim - 2)
    counts = weights.sum(dim=1).clamp(min=1).view(*weights.shape[::2], *trailing)
    return torch.einsum("bc...,bcv->bv...", values, weights) / counts


def channel_mean(
    x: torch.Tensor, channel_positions: torch.Tensor, *, n_volumes: int
) -> torch.Tensor:
    """Mean waveform ``(B, n_volumes, T)`` of the channels each trial recorded per
    brain volume.

    See :func:`brain_volumes` for the volumes.
    """
    volumes = brain_volumes(x, channel_positions, "channel_mean", n_volumes)
    return _mean_per_volume(x, volumes, n_volumes)


def spectrogram_channel_mean(
    x: torch.Tensor,
    channel_positions: torch.Tensor,
    *,
    n_volumes: int,
    n_fft: int,
    hop_length: int | None = None,
) -> torch.Tensor:
    """Mean power spectrogram ``(B, n_volumes, F, T')`` of the channels each trial
    recorded per brain volume.

    Every channel is transformed on the same frequency grid, so that grid
    survives the average -- where :func:`channel_mean` cancels oscillations
    that reach two contacts in opposite phase, this keeps their band power.
    See :func:`brain_volumes` for the volumes.

    Power is averaged linearly and compressed with ``log1p`` only afterwards,
    so the 1/f dynamic range cannot let a single low-frequency bin dominate the
    head's regularizer.
    """
    volumes = brain_volumes(x, channel_positions, "spectrogram_channel_mean", n_volumes)
    whole_trial = x.shape[-1] < n_fft  # e.g. 1 s at 120 Hz under n_fft=128
    if whole_trial:
        n_fft = hop_length = x.shape[-1]
    rows = x.reshape(-1, x.shape[-1]).float()
    trials = torch.arange(x.shape[0], device=x.device).repeat_interleave(x.shape[1])
    # one bin per (trial, volume)
    bins = trials * n_volumes + volumes.reshape(-1)
    keep = volumes.reshape(-1) >= 0
    rows, bins = rows[keep], bins[keep]
    if not rows.shape[0]:
        raise ValueError(
            f"spectrogram_channel_mean has nothing to transform: all "
            f"{x.shape[1]} channels of all {x.shape[0]} trials read as unrecorded, "
            f"their channel_positions row being {INVALID_POS_VALUE} throughout"
        )
    window = torch.hann_window(n_fft, device=x.device)
    spectra = torch.cat(
        [
            torch.stft(
                chunk,
                n_fft=n_fft,
                hop_length=hop_length,
                window=window,
                center=not whole_trial,
                return_complex=True,
            )
            for chunk in rows.split(_MAX_STFT_ROWS)
        ]
    )
    power = spectra.real**2 + spectra.imag**2
    n_bins = x.shape[0] * n_volumes
    totals = power.new_zeros(n_bins, *power.shape[-2:])
    totals.index_add_(0, bins, power)
    counts = torch.bincount(bins, minlength=n_bins).clamp(min=1)
    means = torch.log1p(totals / counts.view(-1, 1, 1))
    return means.view(x.shape[0], n_volumes, *power.shape[-2:])


class _FlattenTrials(TransformerMixin, BaseEstimator):
    """Flatten ``(N, ...)`` trials into the ``(N, prod(...))`` a linear head takes."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "_FlattenTrials":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return X.reshape(X.shape[0], -1)


class ReducedBaselineModel(SklearnBaselineModel):
    """:class:`SklearnBaselineModel` that replays its leaf's channel reduction.

    ``channel_positions`` is named rather than swept into ``**kwargs`` because
    that is what both the dummy-batch builder and
    :meth:`neuralbench.pl_module.BrainModule._model_inputs` inspect to decide
    whether to hand a model the positions at all.
    """

    def __init__(
        self,
        pipe: Pipeline,
        kind: tp.Literal["classifier", "regressor"],
        output_dim: int,
        reduce_fn: ChannelReduction,
    ):
        super().__init__(pipe, kind=kind, output_dim=output_dim)
        self._reduce_fn = reduce_fn

    def forward(  # type: ignore[override]
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor,
        **kwargs: tp.Any,
    ) -> torch.Tensor:
        return super().forward(self._reduce_fn(x, channel_positions), **kwargs)


class _ReducedBaseline(SklearnBaseline):
    """Fit-time plumbing shared by the leaves that collapse the channel axis.

    Unlike the covariance leaves, these never see the raw ``(N, C, T)`` pool:
    the channel axis is collapsed per batch as the data streams in, because on
    the iEEG contact union the full pool is ~220 GiB and the tangent-space
    alternative reaches ~374k features.

    Parameters
    ----------
    n_brain_volumes
        Volumes the contacts are averaged into; see :func:`brain_volumes`. A fit
        pool that mixes trials with and without contact positions is averaged
        whole-brain instead (one volume).
    """

    n_brain_volumes: tp.Literal[1, 2, 4, 8]
    _fit_volumes: int | None = pydantic.PrivateAttr(default=None)

    def _build_pipeline(
        self,
        *,
        y: np.ndarray,
        target_info: dict[str, tp.Any],
        ts_metric: str,
        frequency: float | None = None,
    ) -> Pipeline:
        return make_pipeline(_FlattenTrials(), StandardScaler(), self._head(target_info))

    def _reduction(self, n_volumes: int) -> ChannelReduction:
        """The collapse this leaf both fits on and replays at predict time."""
        raise NotImplementedError

    def build(  # type: ignore[override]
        self,
        load_reduced_neuro_targets: (
            tp.Callable[[ChannelReduction], tuple[torch.Tensor, torch.Tensor]] | None
        ) = None,
        frequency: float | None = None,
    ) -> SklearnBaselineModel:
        assert load_reduced_neuro_targets is not None, (
            f"{type(self).__name__} requires `load_reduced_neuro_targets` in the "
            "build context."
        )
        volumes, whole_brain = self._reduction(self.n_brain_volumes), self._reduction(1)
        localised: list[torch.Tensor] = []
        pooled: list[torch.Tensor] = []

        def reduce(x: torch.Tensor, channel_positions: torch.Tensor) -> torch.Tensor:
            localised.append(_localised_trials(channel_positions))
            if self.n_brain_volumes > 1:
                pooled.append(whole_brain(x, channel_positions).detach().cpu())
            return volumes(x, channel_positions)

        X_train, y_train = load_reduced_neuro_targets(reduce)
        n_unlocalised = int((~torch.cat(localised)).sum())
        self._fit_volumes = self.n_brain_volumes
        # unlocalized trials: every contact in octant 7, unlike the localized ones
        if self.n_brain_volumes > 1 and 0 < n_unlocalised < len(X_train):
            LOGGER.warning(
                "%s: %d/%d fit trials have no contact with a position; averaging "
                "the contacts whole-brain instead of in %d volumes.",
                type(self).__name__,
                n_unlocalised,
                len(X_train),
                self.n_brain_volumes,
            )
            X_train, self._fit_volumes = torch.cat(pooled), 1
        return self._build_from_arrays(X_train, y_train, frequency=frequency)

    def _wrap_pipeline(self, pipe: Pipeline, output_dim: int) -> SklearnBaselineModel:
        n_volumes = self._fit_volumes or self.n_brain_volumes
        return ReducedBaselineModel(
            pipe,
            kind=self._kind,
            output_dim=output_dim,
            reduce_fn=self._reduction(n_volumes),
        )


class _ChannelMeanBaseline(_ReducedBaseline):
    """Collapses the channel axis to the mean waveform per brain volume."""

    def _reduction(self, n_volumes: int) -> ChannelReduction:
        return functools.partial(channel_mean, n_volumes=n_volumes)


class _SpectrogramMeanBaseline(_ReducedBaseline):
    """Collapses the channel axis to the mean spectrogram per brain volume.

    Parameters
    ----------
    n_fft
        STFT window length in samples, yielding ``n_fft // 2 + 1`` frequency bins
        spanning 0 Hz to Nyquist; a trial shorter than this is one whole-trial frame.
    hop_length
        Stride between consecutive windows in samples; ``None`` keeps torch's
        ``n_fft // 4``.
    """

    n_fft: int
    hop_length: int | None = None

    def _reduction(self, n_volumes: int) -> ChannelReduction:
        return functools.partial(
            spectrogram_channel_mean,
            n_volumes=n_volumes,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )


class ChannelMeanRidge(_ChannelMeanBaseline, SklearnRegressor):
    """Per-volume channel mean + flatten + StandardScaler + RidgeCV.

    The handcrafted regression / retrieval baseline for devices whose channel
    axis is too wide for a covariance pipeline: features scale as ``V * T``
    rather than ``C(C+1)/2``, keeping only the spatial structure of the
    :func:`brain_volumes`.
    """


class ChannelMeanLR(_ChannelMeanBaseline, SklearnClassifier):
    """Per-volume channel mean + flatten + StandardScaler + LogisticRegressionCV.

    Classification counterpart of :class:`ChannelMeanRidge`.
    """


class SpectrogramMeanRidge(_SpectrogramMeanBaseline, SklearnRegressor):
    """Per-volume mean spectrogram + flatten + StandardScaler + RidgeCV.

    Spectral counterpart of :class:`ChannelMeanRidge`, for the same wide channel
    axes: it keeps the band power that averaging waveforms cancels, trading the
    ``V * T`` features of the waveform mean for ``V * (n_fft // 2 + 1) * T'``.
    """


class SpectrogramMeanLR(_SpectrogramMeanBaseline, SklearnClassifier):
    """Per-volume mean spectrogram + flatten + StandardScaler + LogisticRegressionCV.

    Classification counterpart of :class:`SpectrogramMeanRidge`.
    """


def _normalise_classification_targets(
    y_train: np.ndarray | torch.Tensor,
) -> tuple[np.ndarray, int, bool]:
    """Convert raw targets to class indices (single-label) or an ``(N, L)``
    binary label matrix (multilabel).

    Multilabel is detected as a 2D target whose per-row sum is not always 1
    (either zero labels or multiple labels per sample).  One-hot (exactly one
    ``1`` per row) is treated as single-label multiclass and collapsed to 1D
    integer indices, mirroring
    :func:`neuralbench.utils.compute_class_weights_from_dataset`.

    Returns
    -------
    tuple
        ``(y, n_classes, is_multilabel)`` where ``y`` is ``(N,)`` int64 for
        single-label or ``(N, L)`` int64 for multilabel, ``n_classes`` is the
        output dimension, and ``is_multilabel`` is ``True`` when the target
        matrix has more than one (or zero) active labels per row.
    """
    if isinstance(y_train, torch.Tensor):
        y_train = y_train.cpu().numpy()
    if y_train.ndim == 2:
        n_classes = int(y_train.shape[1])
        row_sums = y_train.sum(axis=1)
        if np.any(row_sums != 1):
            # strictly {0, 1}: OneVsRestClassifier reads counts > 1 as multioutput
            y_bin = (np.asarray(y_train) > 0).astype(np.int64)
            return y_bin, n_classes, True
        return y_train.argmax(axis=1).astype(np.int64), n_classes, False
    if y_train.ndim == 1:
        y_int = y_train.astype(np.int64)
        return y_int, int(y_int.max()) + 1, False
    raise ValueError(
        f"SklearnBaseline classifier expects 1D or 2D targets, got shape {y_train.shape}"
    )


def _normalise_regression_targets(
    y_train: np.ndarray | torch.Tensor,
) -> np.ndarray:
    """Cast regression targets to float64.

    Accepts ``(N,)`` scalar targets and ``(N, D)`` multi-output targets;
    sklearn's :class:`~sklearn.linear_model.Ridge` handles both natively
    (``(N, 1)`` is treated identically to ``(N,)``).
    """
    if isinstance(y_train, torch.Tensor):
        y_train = y_train.cpu().numpy()
    y = np.asarray(y_train, dtype=np.float64)
    if y.ndim > 2:
        raise ValueError(
            f"SklearnBaseline regressor expects 1D or 2D targets, got shape {y.shape}"
        )
    return y


class DummyPredictor(BaseFitOnceModelConfig):
    """
    Dummy predictor that makes predictions using simple rules based on the
    target distribution, analogous to ``sklearn.dummy.DummyClassifier``.

    Parameters
    ----------
    mode: tp.Literal["most_frequent", "stratified_multilabel", "mean", "auto"]
        Strategy used to derive predictions from the training targets.

        - ``"most_frequent"``: predict the most frequent class (single-label
          classification, constant output).
        - ``"stratified_multilabel"``: sample each class label independently
          from a Bernoulli distribution with probability equal to the class
          prevalence in the training set (multilabel classification,
          stochastic output).  Produces macro-F1 scores that reflect the
          class prior rather than collapsing to 0 on rare-class tasks.
        - ``"mean"``: predict the mean of the targets (regression), or its log
          when the loss reads log rates (Poisson counts).
        - ``"auto"``: automatically pick a mode based on the dtype and shape
          of the targets.  Multilabel integer targets resolve to
          ``"stratified_multilabel"``.
    random_state: int | None
        Seed used to initialize the ``torch.Generator`` that drives the
        Bernoulli sampling in ``stratified_multilabel`` mode.  ``None``
        (default) falls back to the global RNG state (controlled e.g. by
        Lightning's ``seed_everything``).  Ignored by the other modes.
    """

    mode: tp.Literal["most_frequent", "stratified_multilabel", "mean", "auto"] = "auto"
    random_state: int | None = None

    def build(
        self,
        load_targets: tp.Callable[[], torch.Tensor] | None = None,
        ctc_blank_idx: int | None = None,
        n_outputs: int | None = None,
        log_rate_targets: bool = False,
    ) -> "DummyPredictorModel | DummyCtcSequenceModel":
        """Fit the dummy predictor on the (train, optionally train+val) targets.

        The training targets are loaded lazily via ``load_targets`` (injected
        from the context by the factory).  CTC objectives are signaled by
        ``ctc_blank_idx`` (a scalar the factory derives from the loss) and
        dispatched to the sequence baseline.
        """
        assert load_targets is not None, (
            "DummyPredictor requires `load_targets` in the build context."
        )
        y_train = load_targets()
        return self._build_from_targets(
            y_train, ctc_blank_idx, n_outputs, log_rate_targets
        )

    def _build_from_targets(
        self,
        y_train: torch.Tensor,
        blank_idx: int | None = None,
        n_classes: int | None = None,
        log_rate_targets: bool = False,
    ) -> "DummyPredictorModel | DummyCtcSequenceModel":
        # CTC: blank-padded (n_samples, max_length) label sequences, whatever mode
        if blank_idx is not None:
            return self._build_ctc_sequence(y_train, blank_idx, n_classes)

        if self.mode == "auto":
            if y_train.dtype in (torch.int, torch.int64, torch.long):
                mode = "most_frequent"
                if y_train.ndim == 2:
                    n_classes_per_example = (y_train > 0).sum(dim=1)
                    if (n_classes_per_example == 0).any() or (
                        n_classes_per_example > 1
                    ).any():
                        mode = "stratified_multilabel"
            elif torch.is_floating_point(y_train):
                mode = "mean"
            else:
                raise ValueError(f"Unsupported dtype: {y_train.dtype}")
        else:
            mode = self.mode

        if mode == "most_frequent":
            if y_train.ndim == 1:
                most_frequent_ind, _ = torch.mode(y_train)
                n_classes = int(y_train.max().item()) + 1
            elif y_train.ndim == 2:
                most_frequent_ind = y_train.sum(dim=0).argmax()
                n_classes = y_train.shape[1]
            else:
                raise NotImplementedError()
            out = torch.nn.functional.one_hot(most_frequent_ind, num_classes=n_classes)
            return DummyPredictorModel(out=out.float())
        if mode == "stratified_multilabel":
            if y_train.ndim != 2:
                raise ValueError(
                    f"stratified_multilabel requires 2D targets, got ndim={y_train.ndim}."
                )
            probs = (y_train > 0).float().mean(dim=0)
            return DummyPredictorModel(probs=probs, random_state=self.random_state)
        if mode == "mean":
            out = y_train.mean(dim=0)
            if log_rate_targets:
                out = log_mean_count(out, len(y_train))
            return DummyPredictorModel(out=out.float())
        raise ValueError(f"Unsupported mode: {mode}")

    @staticmethod
    def _build_ctc_sequence(
        y_train: torch.Tensor, blank_idx: int, n_classes: int | None
    ) -> "DummyCtcSequenceModel":
        """Most-frequent-character CTC baseline (analog of ``most_frequent``).

        Given blank-padded label sequences ``y_train`` of shape
        ``(n_samples, max_length)``, predict the most frequent non-blank
        character repeated ``L_median`` times, where ``L_median`` is the
        median number of real (non-blank) tokens per sequence.  The median
        minimizes the L1 length penalty under edit-distance error rates.
        """
        y = y_train.long()
        if y.ndim != 2:
            raise ValueError(
                f"CTC dummy expects 2D (n_samples, max_length) targets; "
                f"got ndim={y.ndim}."
            )
        if n_classes is None:
            n_classes = int(y.max().item()) + 1
        non_blank_mask = y != blank_idx
        median_length = int(non_blank_mask.sum(dim=1).float().median().item())
        non_blank = y[non_blank_mask]
        if non_blank.numel() == 0 or median_length == 0:
            # No real keystrokes -> predict the empty string.
            modal_char = blank_idx
            median_length = 0
        else:
            modal_char = int(torch.mode(non_blank).values.item())
        return DummyCtcSequenceModel(
            modal_char=modal_char,
            length=median_length,
            blank_idx=blank_idx,
            n_classes=n_classes,
        )


class DummyPredictorModel(nn.Module):
    """Evaluation-only module that implements the dummy prediction strategies.

    Constructed by :meth:`DummyPredictor.build`; not intended to be built
    directly by users.  Depending on the mode chosen at build time, either
    returns a constant tensor tiled across the batch dimension (``out``) or
    samples fresh Bernoulli draws per call using a cached ``torch.Generator``
    (``probs`` + ``random_state``).
    """

    out: torch.Tensor
    probs: torch.Tensor

    def __init__(
        self,
        out: torch.Tensor | None = None,
        probs: torch.Tensor | None = None,
        random_state: int | None = None,
    ) -> None:
        super().__init__()
        if (out is None) == (probs is None):
            raise ValueError(
                "Exactly one of `out` or `probs` must be provided to DummyPredictorModel."
            )
        self._stratified = probs is not None
        if out is not None:
            self.register_buffer("out", out)
        if probs is not None:
            self.register_buffer("probs", probs)
        self._random_state = random_state
        # Generator objects are device-specific and cannot be registered as
        # buffers; cache them lazily per device on first forward call.
        self._generators: dict[torch.device, torch.Generator] = {}

    def _get_generator(self, device: torch.device) -> torch.Generator | None:
        if self._random_state is None:
            return None
        gen = self._generators.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(self._random_state)
            self._generators[device] = gen
        return gen

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if not self._stratified:
            return self.out.repeat(X.shape[0], 1)
        probs = self.probs.expand(X.shape[0], -1)
        generator = self._get_generator(probs.device)
        return torch.bernoulli(probs, generator=generator)


class DummyCtcSequenceModel(nn.Module):
    """Constant CTC emitter for the most-frequent-character baseline.

    Emits input-independent per-frame scores of shape
    ``(batch, n_frames, n_classes)`` whose greedy CTC decode (collapse
    consecutive repeats + drop the blank, as
    :class:`neuraltrain.metrics.CharacterErrorRates` does) is exactly
    ``modal_char`` repeated ``length`` times.  The modal character is
    interleaved with the blank class (``[c, blank, c, blank, ..., c]``) so
    the repeats survive consecutive-collapse and the decoded length stays
    ``length`` even when ``modal_char`` would otherwise merge.

    The non-target classes are filled with a large negative score so the
    emissions double as valid (near one-hot) log-probabilities for
    :class:`torch.nn.CTCLoss`; ``argmax`` is unaffected by the magnitude.
    """

    emissions: torch.Tensor

    def __init__(
        self, modal_char: int, length: int, blank_idx: int, n_classes: int
    ) -> None:
        super().__init__()
        n_frames = max(2 * length - 1, 1)
        emissions = torch.full((n_frames, n_classes), -30.0)
        for t in range(n_frames):
            cls = modal_char if t % 2 == 0 else blank_idx
            emissions[t, cls] = 0.0
        self.register_buffer("emissions", emissions)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.emissions.to(X.device).unsqueeze(0).expand(X.shape[0], -1, -1)
