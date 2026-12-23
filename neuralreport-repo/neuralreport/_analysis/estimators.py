# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Subject-agnostic, sklearn-like estimators.

An ``Estimator`` holds a sklearn ``model`` + ``scoring`` metric and exposes
``load(dset)`` / ``fit(train_idx, events)`` / ``score(test_idx, events)``. It
operates on segment indices of whatever dataset it is given, so the same estimator
works within- or across-subject;
:class:`~neuralreport._analysis.analysis.Analysis` owns the CV loop. Every
estimator predicts ``y`` from ``x`` (the dataset declares
``extractors={"x": ..., "y": ...}``).
"""

import contextlib
import logging
import typing as tp

import exca.utils
import numpy as np
import pandas as pd
import torch
import xarray as xr
from einops import rearrange
from pydantic import PrivateAttr
from sklearn.utils._array_api import _convert_to_numpy, get_namespace

import neuralset as ns
from neuralset.base import Frequency, NamedModel
from neuralset.dataloader import SegmentDataset
from neuralset.extractors import audio, neuro

from . import continuous, models
from ._progress import progress
from .metrics import Correlation, Metric

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _array_namespace(arr: np.ndarray | torch.Tensor) -> tp.Iterator[tp.Any]:
    """Yield the Array-API namespace ``xp`` for ``arr`` with sklearn dispatch on.

    For numpy this is the numpy namespace (dispatch is a no-op); for a torch
    tensor it is the torch namespace with ``array_api_dispatch=True`` active, so
    ``xp.concat``/``xp.roll``/... and any sklearn/metric call inside the block run
    on the tensor's device. Use ``xp`` for backend-agnostic array ops and
    :func:`_convert_to_numpy` to bring results back to host numpy.
    """
    with models._array_api_setup_context(arr):
        yield get_namespace(arr)[0]


def _query_positions(
    events: pd.DataFrame, idx: np.ndarray, query: str | None
) -> np.ndarray:
    """Positions WITHIN ``idx`` whose events match ``query`` (all if ``None``)."""
    if query is None:
        return np.arange(len(idx), dtype=int)
    sel = models._get_index_from_query(events.iloc[idx].reset_index(drop=True), query)
    return np.asarray(sel, dtype=int)


class Estimator(NamedModel):
    """Base estimator (discriminated by ``name``, open for extension).

    Subclass and set a ``name: Literal[...]`` to register a new analysis kind
    (e.g. a custom torch model). ``Analysis`` accepts any registered
    ``Estimator``.
    """

    model: models.LinearPipelineConfig = models.LinearPipelineConfig(
        estimator=models.RidgeCVConfig()
    )
    # NB: per-dim by default (keeps the ``dim`` axis); set mean=True to average
    # the metric over dims (drops the dim axis). FLAG: easy to miss.
    # ``Metric`` is an open, name-discriminated base (subclass to add your own);
    # a custom ``scoring`` works without being registered in ``.metrics``.
    scoring: Metric = Correlation(mean=False)
    # None selects every segment in the fold; a query string sub-selects.
    train_query: str | None = None
    test_query: str | list[str] | None = None
    num_workers: int = 0
    # Compute backend: None/"cpu"/"cuda"/"auto". Only changes numpy vs torch-cpu
    # vs torch-cuda; results are numerically equivalent up to floating-point
    # noise. "auto" resolves where the fit runs (in load(), on the worker): "cuda"
    # when a GPU is visible, else None -- same convention as the extractors.
    # NB: only Array-API metrics (the default ``Correlation``) support a
    # non-None device; ``Accuracy``/``SpearmanR``/``BalancedAccuracy`` are
    # numpy/scipy only and require ``device=None``.
    device: tp.Literal["auto", "cpu", "cuda"] | None = None

    # keep load() parallelism and compute backend out of the cache uid (perf only)
    _exclude_from_cls_uid: tp.ClassVar = ("num_workers", "device")

    _loaded: tp.Any = PrivateAttr(default=None)
    _fitted: tp.Any = PrivateAttr(default=None)
    # ``device`` with "auto" resolved, set in load() where the fit runs.
    _device: tp.Literal["cpu", "cuda"] | None = PrivateAttr(default=None)

    def _exca_uid_dict_override(self) -> dict[str, tp.Any]:
        exporter = exca.utils.ConfigExporter(
            uid=True, exclude_defaults=True, ignore_first_override=True
        )
        data = exporter.apply(self)
        if isinstance(self.model.estimator, models.RidgeCVConfig):
            model = exca.utils.ConfigExporter(
                uid=True, exclude_defaults=True, ignore_first_discriminator=False
            ).apply(self.model)
            data["model"] = model
        if isinstance(self.model.estimator, models.RidgeClassifierCVConfig):
            data["train_class_support"] = 1
        if self.scoring.supports_validity_checks():
            data["score_validity"] = 1
        return data

    def _model_device(self) -> tp.Literal["cpu", "cuda"] | None:
        return (
            self._device
            if self._loaded is not None
            else models._resolve_device(self.device)
        )

    def _test_queries(self) -> list[str | None]:
        """``test_query`` as a list; ``[None]`` (score the whole fold) by default."""
        q = self.test_query
        if q is None:
            return [None]
        if isinstance(q, str):
            return [q]
        return list(q)

    def _train_selection(self, events: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
        selected = idx[_query_positions(events, idx, self.train_query)]
        if not len(selected):
            raise ValueError(
                "Training fold selected no segments; check train_query and the split."
            )
        return selected

    def _check_training_classes(self, y: np.ndarray | torch.Tensor) -> None:
        if not isinstance(self.model.estimator, models.RidgeClassifierCVConfig):
            return
        labels = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else y
        if labels.dtype.kind in "fc" and not np.isfinite(labels).all():
            raise ValueError("RidgeClassifierCV training labels must be finite.")
        classes = (
            np.unique(labels, axis=0)
            if labels.ndim == 2 and labels.shape[1] > 1
            else np.unique(labels)
        )
        if len(classes) < 2:
            raise ValueError(
                "RidgeClassifierCV requires at least two classes in the selected training samples."
            )

    # --- contract (subclasses implement) ---
    def load(self, dset: ns.dataloader.SegmentDataset) -> None:
        raise NotImplementedError

    def fit(self, train_idx: np.ndarray, events: pd.DataFrame) -> None:
        raise NotImplementedError

    def score(self, test_idx: np.ndarray, events: pd.DataFrame) -> xr.DataArray:
        raise NotImplementedError


# ===========================================================================
# Continuous lineage (Mapper, Trf): variable-duration segments concatenated
# along time via an unpadded SegmentDataset.
# ===========================================================================
class _ContinuousEstimator(Estimator):
    """Shared continuous loader + fit/score (load once per subject)."""

    def load(self, dset: ns.dataloader.SegmentDataset) -> None:
        models._check_device_available(self.device)  # lazy: see Estimator.device
        self._device = models._resolve_device(self.device)
        fx = dset.extractors["x"].frequency
        fy = dset.extractors["y"].frequency
        fmri_audio = any(
            isinstance(dset.extractors[neuro_key], ns.extractors.FmriExtractor)
            and isinstance(dset.extractors[feature_key], audio.BaseAudio)
            for neuro_key, feature_key in (("x", "y"), ("y", "x"))
        )
        if fmri_audio and "sample_times" in dset.extractors:
            continuous._verify_fmri_audio_support(dset)
            fx = fy if fx == "native" else fx
            fy = fx if fy == "native" else fy
        if (
            isinstance(fx, str)
            or isinstance(fy, str)
            or not np.isfinite([fx, fy]).all()
            or min(fx, fy) <= 0
        ):
            raise ValueError(
                "Continuous analysis requires finite positive numeric sample frequencies."
            )
        if not np.isclose(fx, fy, rtol=1e-10, atol=0):
            raise ValueError(f"x frequency ({fx}) must equal y frequency ({fy})")
        extractors = {
            name: ext.model_copy(update={"batch_transform": None})
            for name, ext in dset.extractors.items()
        }
        ds = SegmentDataset(segments=dset.segments, extractors=extractors)
        loader = ds.build_dataloader(
            num_workers=self.num_workers, batch_size=1, shuffle=False
        )
        segs: dict[str, list[np.ndarray | torch.Tensor]] = {"x": [], "y": []}
        for batch in loader:
            nx, ny = (batch.data[key].shape[-1] for key in ("x", "y"))
            if nx != ny or nx == 0:
                raise ValueError(
                    f"Continuous sample counts must match and be nonempty, got x={nx}, y={ny}."
                )
            if fmri_audio and "sample_times" in batch.data:
                times = batch.data["sample_times"][0].numpy()
                expected = (np.arange(nx) + 0.5) / float(fx)
                roundoff = np.spacing(expected.astype(times.dtype)).astype(np.float64)
                if (
                    times.shape != (nx, 2)
                    or not np.all(times[:, 1] == 1)
                    or not np.all(
                        np.abs(times[:, 0] - expected) <= 1e-4 / float(fx) + roundoff
                    )
                ):
                    raise ValueError(
                        "Continuous fMRI audio needs matching sample origins and valid unpadded samples; off-grid segments or extrapolation are unsupported."
                    )
            for key in ("x", "y"):
                arr = batch.data[key]  # (1, dim, T_i) torch tensor
                arr = arr.to(self._device) if self._device is not None else arr.numpy()
                segs[key].append(arr[0].T)  # (T_i, dim)
        self._loaded = {"segs": segs, "frequency": float(fx)}

    def _check_fold_segments(self, n_segments: int) -> None:
        """Check that the selected segments can be concatenated for this estimator."""

    def fit(self, train_idx: np.ndarray, events: pd.DataFrame) -> None:
        segs = self._loaded["segs"]
        sel = self._train_selection(events, train_idx)
        self._check_fold_segments(len(sel))
        with _array_namespace(segs["x"][0]) as xp:
            x_train = xp.concat([segs["x"][i] for i in sel], axis=0)
            y_train = xp.concat([segs["y"][i] for i in sel], axis=0)
        self._check_training_classes(y_train)
        self._fitted = self._fit_model(x_train, y_train, self._loaded["frequency"])

    def score(self, test_idx: np.ndarray, events: pd.DataFrame) -> xr.DataArray:
        segs = self._loaded["segs"]
        das = []
        for query in self._test_queries():
            test_sel = test_idx[_query_positions(events, test_idx, query)]
            self._check_fold_segments(len(test_sel))
            with _array_namespace(segs["x"][0]) as xp:
                if len(test_sel):
                    x_test = xp.concat([segs["x"][i] for i in test_sel], axis=0)
                    y_test = xp.concat([segs["y"][i] for i in test_sel], axis=0)
                    pred = self._fitted.predict(x_test)
                    pred = pred[:, None] if pred.ndim == 1 else pred
                else:
                    pred = y_test = segs["y"][0][:0]
                scores = _convert_to_numpy(self.scoring(pred, y_test), xp)
            scores = np.atleast_1d(np.asarray(scores, dtype=float))
            da = xr.DataArray(
                scores,
                dims=["dim"],
                coords={"dim": np.arange(scores.shape[0])},
                name="score",
            ).expand_dims(test_query=[query])
            das.append(da)
        return xr.concat(das, "test_query")

    def _fit_model(self, x: np.ndarray, y: np.ndarray, frequency: float) -> tp.Any:
        raise NotImplementedError


class Mapper(_ContinuousEstimator):
    """Instantaneous X -> Y linear map (no temporal receptive field)."""

    def _fit_model(self, x: np.ndarray, y: np.ndarray, frequency: float) -> tp.Any:
        model = self.model.build(device=self._model_device())
        with models._array_api_setup_context(x):
            model.fit(x, y)
        return model


class Trf(_ContinuousEstimator):
    """Temporal response function with MNE-compatible mean-filled lag edges.

    Fits the configured regressor on a joint time-delayed design, using numpy
    or torch Array API operations (including CUDA). If any sampled delay is
    nonzero, the training selection and each test query must select at most
    one contiguous segment; delay zero allows multiple segments.
    """

    tmin: float
    tmax: float

    def _exca_uid_dict_override(self) -> dict[str, tp.Any]:
        data = super()._exca_uid_dict_override()
        data["segment_boundaries"] = 1
        return data

    def _check_fold_segments(self, n_segments: int) -> None:
        if n_segments > 1:
            frequency = self._loaded["frequency"]
            # Match the endpoint rounding in _DelayedRegressor.
            if round(self.tmin * frequency) or round(self.tmax * frequency):
                raise ValueError(
                    "TRF with nonzero delays supports only one segment per selected "
                    "training fold or test query. Use stepwise_mapper for lagged "
                    "analysis across multiple segments."
                )

    def _fit_model(self, x: np.ndarray, y: np.ndarray, frequency: float) -> tp.Any:
        config = self.model.estimator
        if (
            isinstance(x, torch.Tensor)
            and isinstance(config, models.RidgeCVConfig)
            and config.backend == "sklearn"
            and config.y_scaler == "RobustScaler"
        ):
            raise NotImplementedError(
                "TRF with RobustScaler requires device=None (numpy); "
                "sklearn RobustScaler does not support Array API dispatch."
            )
        estimator = (
            config.build(device=self._model_device())
            if isinstance(config, models.RidgeCVConfig)
            else config.build()
        )
        return models._DelayedRegressor(estimator, self.tmin, self.tmax, frequency).fit(
            x, y
        )


class StepwiseMapper(_ContinuousEstimator):
    """Lag-scanning instantaneous mapper: one independent X -> Y fit per lag.

    For each lag in ``lags`` (seconds) the design matrix ``x`` is shifted by
    ``round(lag * frequency)`` samples relative to ``y`` and a fresh
    :class:`Mapper`-style linear model is fit and scored, yielding a
    score-vs-lag curve analogous to a :class:`Trf`'s temporal profile. The two
    differ in *how* the temporal response is estimated:

    * :class:`Trf` fits a single **joint** multi-lag receptive field (a
      deconvolution that competes lags against each other), and
    * ``StepwiseMapper`` fits each lag **marginally** (an independent single-lag
      regression per lag, like a regularised cross-correlation profile).

    The marginal scan is embarrassingly parallel across lags and has no inter-lag
    design coupling. Both estimators support numpy and torch Array API backends.

    Explicit ``lags`` are signed design shifts in seconds: positive shifts use
    ``x[t - shift]`` to predict ``y[t]``. For fMRI heard audio,
    ``response_direction`` is +1 for encoding and -1 for decoding; the scored
    ``lag`` is physical response latency and ``design_shift`` retains the
    signed, sampled alignment. ``lag_window`` scans the integer sample grid.
    Other routes report the signed sampled shift in seconds, with duplicate
    shifts removed. Pairing always stays inside each segment, dropping edges
    without a corresponding sample rather than wrapping them.

    The scored :class:`~xarray.DataArray` carries a ``lag`` coordinate (in
    seconds) in addition to the usual ``dim`` / ``test_query`` axes, so the lag
    profile can be rendered like a time-resolved curve.
    """

    # ~50 ms resolution over a -100..+400 ms window: a small, generic default
    # for discrete-stimulus continuous paradigms (image / word / speech). Pass
    # explicit ``lags`` to match a study's expected response window.
    lags: list[float] = [
        -0.1,
        -0.05,
        0.0,
        0.05,
        0.1,
        0.15,
        0.2,
        0.25,
        0.3,
        0.35,
        0.4,
    ]

    response_direction: tp.Literal[-1, 1] | None = None
    lag_window: tuple[float, float] | None = None
    response_offset: float = 0.0
    _training_indices: np.ndarray | None = PrivateAttr(default=None)

    def _exca_uid_dict_override(self) -> dict[str, tp.Any]:
        data = super()._exca_uid_dict_override()
        if self.response_direction is not None:
            data["source_validation"] = 1
        else:
            data["segment_boundaries"] = 1
        return data

    @staticmethod
    def _segment_pairs(
        segs: dict, indices: np.ndarray, shift: int
    ) -> tuple[tp.Any, tp.Any]:
        xs, ys = [], []
        for i in indices:
            x, y = segs["x"][i], segs["y"][i]
            if len(x) != len(y) or len(x) - abs(shift) < 2:
                raise ValueError(
                    f"Continuous segments need matching counts and at least two paired samples at shift {shift}."
                )
            if shift > 0:
                x, y = x[:-shift], y[shift:]
            elif shift < 0:
                x, y = x[-shift:], y[:shift]
            xs.append(x)
            ys.append(y)
        if not xs:
            raise ValueError("Continuous query selected no segments.")
        with _array_namespace(xs[0]) as xp:
            return xp.concat(xs, axis=0), xp.concat(ys, axis=0)

    def _sample_lags(self, frequency: float) -> list[tuple[float, int]]:
        if self.response_direction is not None and self.lag_window is not None:
            lo, hi = (t - self.response_offset for t in self.lag_window)
            if not np.isfinite([lo, hi]).all() or lo > hi:
                raise ValueError("Continuous lag window must be finite and increasing.")
            shifts = [
                self.response_direction * i
                for i in range(
                    int(np.ceil(lo * frequency)), int(np.floor(hi * frequency)) + 1
                )
            ]
        else:
            if not np.isfinite(self.lags).all():
                raise ValueError("Continuous lags must be finite.")
            shifts = list(dict.fromkeys(int(round(lag * frequency)) for lag in self.lags))
        if not shifts:
            raise ValueError("Continuous lag window contains no sampled shifts.")
        if self.response_direction is None:
            return [(shift / frequency, shift) for shift in shifts]
        return sorted(
            (self.response_direction * shift / frequency + self.response_offset, shift)
            for shift in shifts
        )

    def _check_holdout(self, test_idx: np.ndarray, events: pd.DataFrame) -> None:
        if self.response_direction is None:
            return
        if self._training_indices is None or "nr_recording" not in events:
            raise ValueError(
                "Continuous fMRI audio requires verified recording holdouts."
            )
        for key in ("nr_recording", "filepath"):
            train = set(events.iloc[self._training_indices][key])
            test = set(events.iloc[test_idx][key])
            if key == "filepath":
                train = {continuous._source_id(str(path)) for path in train}
                test = {continuous._source_id(str(path)) for path in test}
            if train & test:
                raise ValueError(
                    f"Continuous fMRI audio train/test share {key}; use independent recording and audio holdouts."
                )

    def fit(self, train_idx: np.ndarray, events: pd.DataFrame) -> None:
        segs = self._loaded["segs"]
        frequency = self._loaded["frequency"]
        sel = self._train_selection(events, train_idx)
        self._training_indices = sel.copy()
        fitted: list[tuple[float, int, tp.Any]] = []
        with _array_namespace(segs["x"][0]):
            for lag, shift in self._sample_lags(frequency):
                x_shift, y = self._segment_pairs(segs, sel, shift)
                self._check_training_classes(y)
                model = self.model.build(device=self._model_device())
                model.fit(x_shift, y)
                fitted.append((lag, shift, model))
        self._fitted = fitted

    def score(self, test_idx: np.ndarray, events: pd.DataFrame) -> xr.DataArray:
        segs = self._loaded["segs"]
        per_query = []
        for query in self._test_queries():
            test_sel = test_idx[_query_positions(events, test_idx, query)]
            self._check_holdout(test_sel, events)
            per_lag = []
            with _array_namespace(segs["x"][0]) as xp:
                for lag, shift, model in self._fitted:
                    if len(test_sel):
                        x_shift, y = self._segment_pairs(segs, test_sel, shift)
                        pred = model.predict(x_shift)
                        pred = pred[:, None] if pred.ndim == 1 else pred
                    else:
                        pred = y = segs["y"][0][:0]
                    scores = _convert_to_numpy(self.scoring(pred, y), xp)
                    scores = np.atleast_1d(np.asarray(scores, dtype=float))
                    per_lag.append(
                        xr.DataArray(
                            scores,
                            dims=["dim"],
                            coords={"dim": np.arange(scores.shape[0])},
                            name="score",
                        ).expand_dims(lag=[lag])
                    )
            curve = xr.concat(per_lag, "lag").expand_dims(test_query=[query])
            if self.response_direction is not None:
                curve = curve.assign_coords(
                    design_shift=(
                        "lag",
                        [
                            shift / self._loaded["frequency"]
                            for _, shift, _ in self._fitted
                        ],
                    )
                )
                curve.attrs["lag_semantics"] = "response_latency_seconds"
            per_query.append(curve)
        return xr.concat(per_query, "test_query")

    def _fit_model(self, x: np.ndarray, y: np.ndarray, frequency: float) -> tp.Any:
        # Unused: StepwiseMapper overrides fit/score directly (one fit per lag).
        raise NotImplementedError(
            "StepwiseMapper fits one model per lag in fit(); _fit_model is unused."
        )


# ===========================================================================
# Epoch lineage (TimeGen, SlidingWindow): trigger-locked equal-duration epochs.
# One of x/y is the 3-D time-resolved array, the other 2-D static.
# ===========================================================================
# Absolute clock tolerance: float64 timestamp subtraction, not a fraction of a sample
_EPOCH_TIME_ATOL = 1e-9


class _SegmentEstimator(Estimator):
    """Shared loader for trigger-locked, equal-duration epochs.

    Loads one 3-D time-resolved side and one 2-D static side into ``_loaded``;
    subclasses (e.g. :class:`TimeGen`) own the ``fit`` / ``score`` analysis. This
    keeps ``_SegmentEstimator`` open to non-grid epoch analyses (e.g. a single estimator over
    the whole epoch, like common spatial patterns).
    """

    @staticmethod
    def _orient(
        x: np.ndarray | torch.Tensor, y: np.ndarray | torch.Tensor
    ) -> tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor, bool]:
        """Return (time_resolved_3d, static_2d, target_is_time_resolved).

        ``target_is_time_resolved`` True means we predict the time-resolved side
        (y is 3-D); False means we predict the static side (y is 2-D).
        """
        if x.ndim == 3 and y.ndim == 2:
            return x, y, False  # predict y(static) from x(time-resolved)
        if x.ndim == 2 and y.ndim == 3:
            return y, x, True  # predict y(time-resolved) from x(static)
        raise NotImplementedError(
            f"epoch estimator needs one 3-D and one 2-D extractor, got "
            f"x.ndim={x.ndim}, y.ndim={y.ndim}"
        )

    def _exca_uid_dict_override(self) -> dict[str, tp.Any]:
        data = super()._exca_uid_dict_override()
        data["epoch_sample_grid"] = 1
        return data

    @staticmethod
    def _sample_grid(
        extractor: ns.extractors.BaseExtractor,
        segments: ns.segments.SegmentList,
        n_times: int,
    ) -> np.ndarray:
        rate = extractor.frequency
        if rate == "native":
            if not isinstance(extractor, (neuro.MneRaw, neuro.FmriExtractor)):
                raise ValueError(
                    f"Cannot verify the native epoch rate for {extractor.name}; set a numeric frequency."
                )
            rates: set[float] = set()
            seen: set[int] = set()
            for seg in segments:
                events = extractor._get_relevant_events(
                    seg.ns_events, seg.trigger, start=seg.start, duration=seg.duration
                )
                if not events:
                    raise ValueError(
                        "Cannot verify the native epoch rate without a recording."
                    )
                for event in events:
                    if id(event) in seen:
                        continue
                    seen.add(id(event))
                    if isinstance(extractor, neuro.FmriExtractor) and isinstance(
                        event, ns.events.etypes.Fmri
                    ):
                        rates.add(float(event.frequency))
                    elif isinstance(extractor, neuro.MneRaw) and isinstance(
                        event, ns.events.etypes.MneRaw
                    ):
                        # Processed MNE rate rather than event metadata
                        rates.add(float(next(extractor._get_data([event])).frequency))
                    else:
                        raise ValueError(
                            f"Cannot verify the native epoch rate for {extractor.name}."
                        )
            if len(rates) != 1:
                raise ValueError(
                    f"Epochs require one sample rate, got {sorted(rates)}; set a numeric frequency."
                )
            rate = rates.pop()
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError(
                f"Epochs require a finite positive sample rate, got {rate!r}."
            )
        triggers, indices = segments.unique_triggers()
        trigger_starts = np.array([trigger.start for trigger in triggers])
        starts = segments.starts - trigger_starts[indices]
        if not np.isfinite(starts).all() or not np.allclose(
            starts, starts[0], rtol=0, atol=_EPOCH_TIME_ATOL
        ):
            raise ValueError("Epochs require a common start relative to their trigger.")
        frequency = Frequency(rate)
        durations = segments.durations
        if not np.isfinite(durations).all() or (durations <= 0).any():
            raise ValueError("Epochs require finite positive durations.")
        counts = np.maximum(1, frequency.to_ind(durations))
        if n_times < 1 or np.any(counts != n_times):
            raise ValueError(
                f"Cannot label {n_times} epoch samples at {rate:g} Hz: unpadded sample counts {np.unique(counts).tolist()}."
            )
        # Output grid of the segment tensor, not the clock of the raw recording
        return starts[0] + frequency.to_sec(np.arange(n_times))

    def load(self, dset: ns.dataloader.SegmentDataset) -> None:
        models._check_device_available(self.device)  # lazy: see Estimator.device
        self._device = models._resolve_device(self.device)
        batch = dset.load_all(num_workers=self.num_workers)
        x: np.ndarray | torch.Tensor
        y: np.ndarray | torch.Tensor
        if self._device is not None:
            x = batch.data["x"].to(self._device)
            y = batch.data["y"].to(self._device)
        else:
            x = batch.data["x"].numpy()
            y = batch.data["y"].numpy()
        time_resolved, static, target_tr = self._orient(x, y)
        if static.ndim != 2:
            raise NotImplementedError(
                f"{type(self).__name__} only supports a 2-D static side, got "
                f"{static.shape}"
            )
        sample_extractor = dset.extractors["y" if target_tr else "x"]
        times = self._sample_grid(
            sample_extractor, batch.segments, time_resolved.shape[-1]
        )
        self._loaded = {
            "time_resolved": time_resolved,
            "static": static,
            "target_tr": target_tr,
            "times": times,
        }


class TimeGen(_SegmentEstimator):
    """Temporal generalisation: train at each train_time, test at every
    test_time -> 2-D (train_time, test_time) grid.

    Owns the time-grid CV over the epochs loaded by :class:`_SegmentEstimator`: ``fit``
    trains one model per ``train_time`` and ``score`` evaluates each at the
    configured ``test_time``s.
    """

    test_shifts: list[int] = [0]
    train_shift: int = 0
    train_slice: list[int | None] = [None]
    test_slice: list[int | None] = [None]

    def load(self, dset: ns.dataloader.SegmentDataset) -> None:
        super().load(dset)
        # shift the static side by train_shift (label-shift control; matches legacy)
        static = self._loaded["static"]
        with _array_namespace(static) as xp:
            self._loaded["static"] = xp.roll(static, self.train_shift, axis=0)

    def fit(self, train_idx: np.ndarray, events: pd.DataFrame) -> None:
        st = self._loaded
        train_sel = self._train_selection(events, train_idx)
        n_times = st["time_resolved"].shape[-1]
        grid = self._train_test_times(n_times, st["target_tr"])
        fitted = []
        for train_time, test_times in progress(
            grid, total=len(grid), desc=f"{type(self).__name__} fit"
        ):
            model = self._fit_one(
                st["time_resolved"], st["static"], train_sel, train_time, st["target_tr"]
            )
            fitted.append((train_time, test_times, model))
        self._fitted = fitted

    def score(self, test_idx: np.ndarray, events: pd.DataFrame) -> xr.DataArray:
        st = self._loaded
        time_resolved, static, target_tr, times = (
            st["time_resolved"],
            st["static"],
            st["target_tr"],
            st["times"],
        )
        # (train_time_label, test_time_label, test_shift, test_query) -> (dim,)
        cells: dict[tuple, np.ndarray] = {}
        with _array_namespace(time_resolved) as xp:
            for train_time, test_times, model in self._fitted:
                preds = self._predict_one(
                    model,
                    time_resolved,
                    static,
                    test_idx,
                    train_time,
                    test_times,
                    target_tr,
                )
                if target_tr:  # predict time-resolved side
                    y_true_full = time_resolved[:, :, test_times]
                else:  # predict static side, broadcast over test_times
                    y_true_full = xp.broadcast_to(
                        static[:, :, None], (*static.shape, len(test_times))
                    )
                for test_shift in self.test_shifts:
                    y_shift = xp.roll(y_true_full, test_shift, axis=0)[test_idx]
                    for query in self._test_queries():
                        qsel = _query_positions(events, test_idx, query)
                        for j, tt in enumerate(test_times):
                            # arrays or tensors alike (xp): no single T for mypy
                            scoring = tp.cast(tp.Any, self.scoring)
                            raw = scoring(preds[qsel, :, j], y_shift[qsel, :, j])
                            s = np.atleast_1d(
                                np.asarray(_convert_to_numpy(raw, xp), dtype=float)
                            )
                            tr_label = (
                                times[train_time]
                                if isinstance(train_time, int)
                                else times[tt]
                            )
                            cells[(tr_label, times[tt], test_shift, query)] = s
        return self._cells_to_dataarray(cells)

    def _cells_to_dataarray(self, cells: dict[tuple, np.ndarray]) -> xr.DataArray:
        # Cell keys carry the exact sample labels; sort for chronological axes
        train_labels = sorted({k[0] for k in cells})
        test_labels = sorted({k[1] for k in cells})
        shifts = list(self.test_shifts)
        queries = self._test_queries()
        n_dim = next(iter(cells.values())).shape[0]
        i_train = {v: i for i, v in enumerate(train_labels)}
        i_test = {v: i for i, v in enumerate(test_labels)}
        i_shift = {v: i for i, v in enumerate(shifts)}
        i_query = {v: i for i, v in enumerate(queries)}
        out = np.full(
            (len(train_labels), len(test_labels), len(shifts), len(queries), n_dim),
            np.nan,
        )
        for (train_t, test_t, shift, query), vec in cells.items():
            out[i_train[train_t], i_test[test_t], i_shift[shift], i_query[query], :] = vec
        da = xr.DataArray(
            out,
            dims=["train_time", "test_time", "test_shift", "test_query", "dim"],
            coords={
                "train_time": train_labels,
                "test_time": test_labels,
                "test_shift": shifts,
                "test_query": queries,
                "dim": np.arange(n_dim),
            },
            name="score",
        )
        return da.expand_dims(train_shift=[self.train_shift])

    def _train_test_times(self, n_times: int, target_tr: bool) -> list:
        train_times = list(range(n_times)[slice(*self.train_slice)])
        test_times = list(range(n_times)[slice(*self.test_slice)])
        return [[t, test_times] for t in train_times]

    def _fit_one(self, time_resolved, static, train, train_time, target_tr) -> tp.Any:
        assert isinstance(train_time, int)
        model = self.model.build(device=self._model_device())
        with models._array_api_setup_context(time_resolved):
            if target_tr:
                x, y = static[train], time_resolved[train, :, train_time]
            else:
                x, y = time_resolved[train, :, train_time], static[train]
            self._check_training_classes(y)
            model.fit(X=x, y=y)
        return model

    def _predict_one(
        self, model, time_resolved, static, test, train_time, test_times, target_tr
    ) -> np.ndarray | torch.Tensor:
        with _array_namespace(time_resolved) as xp:
            if target_tr:  # encod: predict static -> time_resolved, broadcast
                preds = model.predict(static[test])
                return xp.broadcast_to(preds[:, :, None], (*preds.shape, len(test_times)))
            # decod: predict time_resolved at all test_times -> static
            order = "trials chans times -> (trials times) chans"
            reverse = "(trials times) feats -> trials feats times"
            preds_ = model.predict(
                X=rearrange(time_resolved[test][:, :, test_times], order)
            )
            if preds_.ndim == 1:
                preds_ = xp.reshape(preds_, (-1, 1))
            return rearrange(preds_, reverse, trials=len(test))


class SlidingWindow(TimeGen):
    """Diagonal special case of TimeGen (train_time == test_time), with the
    encode fast-encoding trick (fit all time samples simultaneously).

    Because training and testing always happen at the same time point, the
    score is returned on a single already-diagonalized ``time`` axis (rather
    than a ``train_time`` x ``test_time`` grid that would need a diagonal taken
    downstream)."""

    test_slice: tp.ClassVar[list] = [None]  # type: ignore[misc]

    def _cells_to_dataarray(self, cells: dict[tuple, np.ndarray]) -> xr.DataArray:
        # diagonal only: train_time == test_time
        times = sorted({key[0] for key in cells})
        shifts = list(self.test_shifts)
        queries = self._test_queries()
        n_dim = next(iter(cells.values())).shape[0]
        i_time = {v: i for i, v in enumerate(times)}
        i_shift = {v: i for i, v in enumerate(shifts)}
        i_query = {v: i for i, v in enumerate(queries)}
        out = np.full((len(times), len(shifts), len(queries), n_dim), np.nan)
        for (train_t, test_t, shift, query), vec in cells.items():
            if train_t != test_t:
                raise ValueError(
                    f"SlidingWindow got an off-diagonal score cell: {train_t} != {test_t}"
                )
            out[i_time[train_t], i_shift[shift], i_query[query], :] = vec
        return xr.DataArray(
            out,
            dims=["time", "test_shift", "test_query", "dim"],
            coords={
                "time": times,
                "test_shift": shifts,
                "test_query": queries,
                "dim": np.arange(n_dim),
            },
            name="score",
        ).expand_dims(train_shift=[self.train_shift], axis=1)

    def _train_test_times(self, n_times: int, target_tr: bool) -> list:
        train_times = list(range(n_times)[slice(*self.train_slice)])
        if not target_tr:  # decod: diagonal
            return [[t, [t]] for t in train_times]
        # encod
        if (
            self.model.estimator.name == "RidgeCV"
            and self.model.estimator.alpha_per_target
        ):
            logger.info("Fast encoding: fit all time samples simultaneously.")
            return [[train_times, train_times]]
        logger.info("Slow encoding: fit each time sample separately.")
        return [[t, [t]] for t in train_times]

    def _fit_one(self, time_resolved, static, train, train_time, target_tr) -> tp.Any:
        if isinstance(train_time, int):
            return super()._fit_one(time_resolved, static, train, train_time, target_tr)
        # Fast encoding fits the channel-by-time targets together.
        model = self.model.build(device=self._model_device())
        with models._array_api_setup_context(time_resolved):
            model.fit(
                X=static[train],
                y=rearrange(
                    time_resolved[train][:, :, train_time],
                    "trials chans times -> trials (chans times)",
                ),
            )
        return model

    def _predict_one(
        self, model, time_resolved, static, test, train_time, test_times, target_tr
    ) -> np.ndarray | torch.Tensor:
        with _array_namespace(time_resolved) as xp:
            if not target_tr:  # decod
                assert isinstance(train_time, int)
                preds = model.predict(time_resolved[test, :, train_time])
                if preds.ndim == 1:
                    preds = xp.reshape(preds, (-1, 1))
                return preds[:, :, None]
            # Both the per-time and multi-time encoding fits use static inputs.
            _, n_chans, _ = time_resolved.shape
            return model.predict(static[test]).reshape(
                len(test), n_chans, len(test_times)
            )
