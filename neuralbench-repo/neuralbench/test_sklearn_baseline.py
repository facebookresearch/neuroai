# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import typing as tp

import numpy as np
import pydantic
import pytest
import torch
from pytest_mock import MockerFixture
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from neuraltrain.models.base import BaseModelConfig
from neuraltrain.models.common import INVALID_POS_VALUE

from . import baselines

# small: fast, and well below pyriemann's PD-stability limits
_N = 80
_C = 8
_T = 128
_SEED = 0


def _fit_kwargs(X: np.ndarray, y: np.ndarray) -> dict[str, tp.Any]:
    """``build(**_fit_kwargs(X, y))`` kwargs materializing ``(X, y)``; no frequency:
    CoSpectra keeps its configured rate, that of the synthetic data."""
    return {
        "load_neuro_targets": lambda: (
            torch.from_numpy(np.asarray(X)),
            torch.from_numpy(np.asarray(y)),
        ),
    }


def _ctx(X: np.ndarray, y: np.ndarray) -> baselines.FitOnceBuildContext:
    return baselines.FitOnceBuildContext(
        n_spatial_locations=int(X.shape[1]),
        n_temporal_samples=int(X.shape[2]),
        n_outputs=None,
        **_fit_kwargs(X, y),
    )


_FNIRS_LEAVES: list[type[baselines.SklearnClassifier]] = [
    baselines.MeanSlopeLDA,
    baselines.StatisticalRBFSVM,
    baselines.HRFGLMLR,
    baselines.HemodynamicKNN,
    baselines.HemodynamicRF,
    baselines.HemodynamicGBDT,
    baselines.HemodynamicNB,
]


def _make_class_signal(
    n: int = _N, n_classes: int = 2, seed: int = _SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Class-conditional channel-mean offset for covariance-based classifiers."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, _C, _T)).astype(np.float32)
    y = rng.integers(0, n_classes, size=n).astype(np.int64)
    for k in range(n_classes):
        X[y == k, 0, :] += 0.5 * k
    return X, y


def _make_reg_signal(
    n: int = _N, d: int = 1, seed: int = _SEED
) -> tuple[np.ndarray, np.ndarray]:
    """White-noise regression signal (used for shape/dtype checks only)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, _C, _T)).astype(np.float32)
    shape: tuple[int, ...] = (n,) if d == 1 else (n, d)
    y = rng.standard_normal(shape).astype(np.float32)
    return X, y


def _make_ssvep_signal(
    n: int = _N,
    n_classes: int = 3,
    seed: int = _SEED,
    frequency: float = 120.0,
    duration: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-class narrow-band sinusoid (``8 + 3*k`` Hz); the default 4 s at 120 Hz holds at
    least one full Welch window of 128 samples for CoSpectra."""
    rng = np.random.default_rng(seed)
    n_times = int(frequency * duration)
    t = np.arange(n_times) / frequency
    X = rng.standard_normal((n, _C, n_times)).astype(np.float32)
    y = rng.integers(0, n_classes, size=n).astype(np.int64)
    for k in range(n_classes):
        freq_hz = 8.0 + 3.0 * k
        X[y == k, 0, :] += 2.0 * np.sin(2 * np.pi * freq_hz * t).astype(np.float32)
    return X, y


def _make_reg_signal_with_variance_modulation(
    n: int = _N, seed: int = _SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Regression signal where channel-0 variance monotonically tracks ``y``."""
    rng = np.random.default_rng(seed)
    y = rng.standard_normal((n,)).astype(np.float32)
    y_norm = (y - y.min()) / (y.max() - y.min() + 1e-9)
    amp = (0.5 + 2.0 * y_norm).astype(np.float32)
    X = rng.standard_normal((n, _C, _T)).astype(np.float32)
    X[:, 0, :] *= amp[:, None]
    return X, y


def _synth_for(
    cls: type[baselines.SklearnBaseline], *, out_dim: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return a synthetic ``(X, y)`` matched to *cls*'s feature extractor."""
    if cls is baselines.CoSpectraLogLR:
        return _make_ssvep_signal(n_classes=out_dim)
    if cls._kind == "regressor":
        return _make_reg_signal(d=out_dim)
    return _make_class_signal(n_classes=out_dim)


def _unwrap_head(pipe: Pipeline) -> object:
    """Return the final estimator, unwrapping a :class:`OneVsRestClassifier`."""
    head = pipe.steps[-1][1]
    return head.estimator if isinstance(head, OneVsRestClassifier) else head


@pytest.mark.parametrize(
    "cls,kind,out_dim",
    [
        (baselines.XdawnTsLR, "classifier", 2),
        (baselines.CovTsLR, "classifier", 3),
        (baselines.CoSpectraLogLR, "classifier", 3),
        (baselines.MeanSlopeLR, "classifier", 2),
        (baselines.CovTsRidge, "regressor", 1),
        (baselines.CovTsRidge, "regressor", 3),
    ],
)
def test_leaf_fit_forward(
    cls: type[baselines.SklearnBaseline], kind: str, out_dim: int
) -> None:
    X, y = _synth_for(cls, out_dim=out_dim)
    config = BaseModelConfig(name=cls.__name__)  # type: ignore[call-arg]
    assert isinstance(config, cls), "not reachable through the discriminator"
    model = config.build(**_fit_kwargs(X, y))

    assert isinstance(model, baselines.SklearnBaselineModel)
    assert model.output_dim == out_dim
    pipe = model._pipe
    assert isinstance(pipe.steps[-2][1], StandardScaler), (
        f"no scaler before the head in {pipe.steps}: Ridge on tangent features collapses"
    )
    expected_head = RidgeCV if kind == "regressor" else LogisticRegressionCV
    assert isinstance(_unwrap_head(pipe), expected_head), pipe.steps

    out = model(torch.from_numpy(X[:5]))
    assert out.shape == (5, out_dim)
    assert out.dtype == torch.float32
    if kind == "classifier":
        assert torch.allclose(out.sum(dim=-1), torch.ones(5), atol=1e-5)


def test_build_from_context_injects_fit_data() -> None:
    X, y = _synth_for(baselines.CovTsRidge, out_dim=1)
    # neuraltrain's merge-gate test skips models overriding build_from_context
    model = baselines.CovTsRidge().build_from_context(_ctx(X, y))

    assert isinstance(model, baselines.SklearnBaselineModel)
    out = model(torch.from_numpy(X[:5]))
    assert out.shape == (5, 1)


@pytest.mark.parametrize(
    "cls,expected_head",
    [
        (baselines.MeanSlopeLDA, LinearDiscriminantAnalysis),
        (baselines.StatisticalRBFSVM, SVC),
        (baselines.HRFGLMLR, LogisticRegressionCV),
        (baselines.HemodynamicKNN, KNeighborsClassifier),
        (baselines.HemodynamicRF, RandomForestClassifier),
        (baselines.HemodynamicGBDT, HistGradientBoostingClassifier),
        (baselines.HemodynamicNB, GaussianNB),
    ],
)
def test_fnirs_hemodynamic_pipeline_head(
    cls: type[baselines.SklearnBaseline], expected_head: type
) -> None:
    X, y = _synth_for(cls, out_dim=3)
    config = BaseModelConfig(name=cls.__name__)  # type: ignore[call-arg]
    assert isinstance(config, cls), "not reachable through the discriminator"
    model = config.build(**_fit_kwargs(X, y))
    pipe = model._pipe
    assert isinstance(pipe.steps[-2][1], StandardScaler)
    assert isinstance(_unwrap_head(pipe), expected_head)
    out = model(torch.from_numpy(X[:5]))
    assert out.shape == (5, 3)
    assert out.dtype == torch.float32
    assert torch.allclose(out.sum(dim=-1), torch.ones(5), atol=1e-5)


def test_covtsridge_recovers_variance_signal() -> None:
    X, y = _make_reg_signal_with_variance_modulation(n=120, seed=_SEED)
    model = baselines.CovTsRidge().build(**_fit_kwargs(X, y))
    preds = model(torch.from_numpy(X)).squeeze(-1).numpy()

    assert float(preds.std()) > 1e-3, (
        f"CovTsRidge predictions collapsed to a constant (std={preds.std():.2e})."
    )
    r = float(np.corrcoef(preds, y)[0, 1])
    assert r > 0.3, f"CovTsRidge Pearson r={r:.3f} is too low; expected > 0.3."


# 1 s at 120 Hz (EEG p3): shorter than the 128-sample Welch window
@pytest.mark.parametrize("duration,min_acc", [(4.0, 0.7), (1.0, 0.6)])
def test_cospectra_log_lr_recovers_ssvep_peak(duration: float, min_acc: float) -> None:
    X_fit, y_fit = _make_ssvep_signal(n=120, n_classes=3, seed=_SEED, duration=duration)
    X_test, y_test = _make_ssvep_signal(
        n=60, n_classes=3, seed=_SEED + 1, duration=duration
    )

    model = baselines.CoSpectraLogLR().build(**_fit_kwargs(X_fit, y_fit))
    probs = model(torch.from_numpy(X_test)).numpy()
    preds = probs.argmax(axis=-1)
    acc = float((preds == y_test).mean())
    assert acc > min_acc, (
        f"CoSpectraLogLR accuracy on {duration:g} s of synthetic SSVEP is {acc:.2f}; "
        f"expected > {min_acc} (chance = 1/3)."
    )


def test_upper_tri_log1p_small_example() -> None:
    # 1 trial, 2x2 co-spectra x 2 bins: powers [3, 7] and [0, e - 1], cross 2 and -0.5
    X = np.array(
        [[[[3.0, 0.0], [2.0, -0.5]], [[2.0, -0.5], [7.0, np.e - 1.0]]]],
        dtype=np.float64,
    )  # shape (1, 2, 2, 2)

    feats = baselines._UpperTriLog1p().transform(X)

    # (0,0), (0,1), (1,1), each over the 2 bins; log1p on the diagonal only
    expected = np.array([[np.log1p(3.0), np.log1p(0.0), 2.0, -0.5, np.log1p(7.0), 1.0]])
    np.testing.assert_allclose(feats, expected, rtol=1e-7, atol=1e-12)


def test_mean_slope_recovers_linear_trend() -> None:
    t = np.arange(10.0)
    X = np.stack([2.0 + 0.5 * t, -1.0 - 3.0 * t])[None]  # (1, 2, 10)
    feats = baselines._MeanSlope().transform(X)
    np.testing.assert_allclose(feats, [[2.0 + 0.5 * 4.5, -1.0 - 3.0 * 4.5, 0.5, -3.0]])


def test_normalise_targets_variants() -> None:
    cfg = baselines.CovTsLR()
    n_classes = 3

    y_1d = np.array([0, 1, 2, 1, 0], dtype=np.int64)
    y_norm, info = cfg._normalise_targets(y_1d)
    assert y_norm.ndim == 1 and y_norm.dtype == np.int64
    assert info == {"n_classes": n_classes, "is_multilabel": False}

    y_onehot = np.eye(n_classes, dtype=np.int64)[y_1d]
    y_norm, info = cfg._normalise_targets(y_onehot)
    assert y_norm.ndim == 1
    assert info == {"n_classes": n_classes, "is_multilabel": False}

    y_multilabel = np.zeros((4, n_classes), dtype=np.int64)
    y_multilabel[0] = [1, 1, 0]  # >1 active label forces multilabel
    _, info = cfg._normalise_targets(y_multilabel)
    assert info == {"n_classes": n_classes, "is_multilabel": True}


@pytest.mark.parametrize(
    "cls,expect",
    [(baselines.CovTsLR, "ovr"), (baselines.XdawnTsLR, "raise")],
)
def test_multilabel_handling(cls: type[baselines.SklearnClassifier], expect: str) -> None:
    rng = np.random.default_rng(_SEED)
    n_classes = 3
    X, _ = _make_class_signal(n_classes=n_classes)
    y = (rng.random((_N, n_classes)) > 0.5).astype(np.int64)
    y[0] = [1, 1, 0]
    y[1] = [0, 0, 0]

    if expect == "raise":
        with pytest.raises(ValueError, match="multilabel targets are not supported"):
            cls().build(**_fit_kwargs(X, y))
        return

    model = cls().build(**_fit_kwargs(X, y))
    assert isinstance(model, baselines.SklearnBaselineModel)
    pipe = model._pipe
    assert isinstance(pipe, Pipeline)
    assert isinstance(pipe.steps[-1][1], OneVsRestClassifier)
    assert model(torch.from_numpy(X[:4])).shape == (4, n_classes)


def test_drop_flat_trials(caplog: pytest.LogCaptureFixture) -> None:
    X, y = _make_class_signal(n_classes=2)
    X[:5] = 0.0

    caplog.set_level(logging.INFO, logger="neuralbench.baselines")
    X_kept, y_kept = baselines.CovTsLR()._drop_flat_trials(X, y)

    assert X_kept.shape[0] == _N - 5
    assert y_kept.shape[0] == _N - 5
    assert "dropping 5/" in caplog.text


@pytest.mark.parametrize(
    "mode,cap,expected",
    [("stratified", 60, 60), ("uniform", 40, 40), ("disabled", 500, 200)],
)
def test_maybe_subsample(mode: str, cap: int, expected: int) -> None:
    if mode == "uniform":
        X, y = _make_reg_signal(n=200)
        cfg: baselines.SklearnBaseline = baselines.CovTsRidge(
            max_fit_samples=cap, random_state=7
        )
    else:
        X, y = _make_class_signal(n=200, n_classes=3)
        cfg = baselines.CovTsLR(max_fit_samples=cap, random_state=123)

    X_sub, y_sub = cfg._maybe_subsample(X, y)
    assert X_sub.shape[0] == expected
    assert y_sub.shape[0] == expected

    if mode == "stratified":
        orig = np.bincount(y, minlength=3)
        new = np.bincount(y_sub, minlength=3)
        # a few trials of slack: rounds up to hit the cap
        assert np.all(np.abs(new - (cap * orig // 200)) <= 3)


def test_pd_fallback_retries_with_logeuclid(
    caplog: pytest.LogCaptureFixture, mocker: MockerFixture
) -> None:
    X, y = _make_class_signal(n_classes=2)
    real_fit = Pipeline.fit
    n_calls = {"n": 0}

    def flaky_fit(self: Pipeline, X_: np.ndarray, y_: np.ndarray) -> Pipeline:
        n_calls["n"] += 1
        if n_calls["n"] == 1:
            raise ValueError("Matrices must be positive definite")
        return real_fit(self, X_, y_)

    mocker.patch.object(Pipeline, "fit", flaky_fit)

    caplog.set_level(logging.WARNING, logger="neuralbench.baselines")
    model = baselines.CovTsLR().build(**_fit_kwargs(X, y))
    assert isinstance(model, baselines.SklearnBaselineModel)
    assert n_calls["n"] == 2
    assert "logeuclid" in caplog.text
    mocker.patch.object(Pipeline, "fit", side_effect=ValueError("unrelated failure"))
    with pytest.raises(ValueError, match="unrelated failure"):  # no retry
        baselines.CovTsLR().build(**_fit_kwargs(X, y))


def test_xdawn_target_class_auto_uses_minority(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rng = np.random.default_rng(_SEED)
    # class 1 is the minority (~17%)
    X = rng.standard_normal((120, _C, _T)).astype(np.float32)
    y = np.zeros(120, dtype=np.int64)
    y[:20] = 1
    X[y == 1, 0, :] += 0.8
    rng.shuffle(y)

    caplog.set_level(logging.INFO, logger="neuralbench.baselines")
    baselines.XdawnTsLR(xdawn_target_class=-1).build(**_fit_kwargs(X, y))
    assert "auto-detected Xdawn target class = 1" in caplog.text


def test_leaf_rejects_unknown_fields() -> None:
    with pytest.raises(pydantic.ValidationError):
        baselines.CovTsLR(xdawn_nfilter=4)  # type: ignore[call-arg]  # a sibling leaf's field


@pytest.mark.parametrize("cls", _FNIRS_LEAVES)
def test_fnirs_classical_baselines_recover_hemodynamic_ramp(
    cls: type[baselines._HemodynamicClassifier],
) -> None:
    """Classical fNIRS baselines recover class-specific hemodynamic slopes/HRFs."""
    n_fit, n_test, n_classes = 90, 45, 3
    t = np.linspace(-1.0, 1.0, _T, dtype=np.float32)

    def _make_fnirs(n: int, seed_offset: int) -> tuple[np.ndarray, np.ndarray]:
        r = np.random.default_rng(_SEED + seed_offset)
        X = (0.3 * r.standard_normal((n, _C, _T))).astype(np.float32)
        y = np.arange(n, dtype=np.int64) % n_classes
        r.shuffle(y)
        for k in range(n_classes):
            # Distinct channel-pair mean + linear hemodynamic ramp per class
            X[y == k, k, :] += 1.2 + 1.5 * t
            X[y == k, (k + 3) % _C, :] -= 0.8 * t
        return X, y

    X_fit, y_fit = _make_fnirs(n_fit, 10)
    X_test, y_test = _make_fnirs(n_test, 20)

    model = cls(n_windows=2).build(**_fit_kwargs(X_fit, y_fit))
    probs = model(torch.from_numpy(X_test)).numpy()
    assert probs.shape == (n_test, n_classes)
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-5)
    acc = float((probs.argmax(axis=-1) == y_test).mean())
    assert acc > 0.85, f"{cls.__name__} accuracy {acc:.2f} <= 0.85 on synthetic fNIRS"


def test_hemodynamic_features_shapes_and_finite_handling() -> None:
    """``_hemodynamic_features`` emits expected dimensions and handles NaN samples."""
    rng = np.random.default_rng(_SEED)
    X = rng.standard_normal((10, 6, 60)).astype(np.float64)
    X[0, 2, :15] = np.nan

    f_ms = baselines._hemodynamic_features(X, mode="mean_slope", n_windows=2)
    assert f_ms.shape == (10, 6 * 2 * 2)
    assert np.isfinite(f_ms).all()

    f_11 = baselines._hemodynamic_features(X, mode="full_11")
    assert f_11.shape == (10, 6 * 11)
    assert np.isfinite(f_11).all()
    # Channel 2 of sample 0 has 45/60 = 0.75 valid fraction (11th feature of channel 2)
    assert np.isclose(f_11[0, 2 * 11 + 10], 0.75)

    f_glm = baselines._hemodynamic_features(X, mode="hrf_glm", frequency=10.0)
    assert f_glm.shape == (10, 6 * 4)
    assert np.isfinite(f_glm).all()


_N_VOLUMES: tp.Final = 8
_N_FFT = 64


def _positions(recorded: list[list[bool]], n_dims: int = 3) -> torch.Tensor:
    """``(B, C, n_dims)`` positions, invalid wherever *recorded* is ``False``."""
    flags = torch.tensor(recorded, dtype=torch.bool).unsqueeze(-1)
    return torch.where(flags, torch.zeros(()), torch.tensor(INVALID_POS_VALUE)).expand(
        -1, -1, n_dims
    )


def _all_recorded(x: np.ndarray | torch.Tensor) -> torch.Tensor:
    return _positions([[True] * x.shape[1]] * x.shape[0])


def _reduced_fit_kwargs(
    X: np.ndarray,
    y: np.ndarray,
    positions: torch.Tensor | None = None,
    batch_size: int = 16,
) -> dict[str, tp.Any]:
    """``build(**_reduced_fit_kwargs(X, y))`` kwargs for the channel-mean leaves, reduced
    in batches like the factory closure (catches a non concatenation-invariant one)."""

    def load(
        reduce_fn: tp.Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        X_t, y_t = torch.from_numpy(np.asarray(X)), torch.from_numpy(np.asarray(y))
        batches = X_t.split(batch_size)
        pos = _all_recorded(X_t) if positions is None else positions
        pos_batches = pos.split(batch_size)
        chunks = [reduce_fn(b, p) for b, p in zip(batches, pos_batches, strict=True)]
        return torch.cat(chunks, dim=0), y_t

    return {"load_reduced_neuro_targets": load}


def test_channel_mean_ignores_data_on_channels_retired_by_position() -> None:
    x = torch.stack([torch.full((3,), 2.0), torch.full((3,), 1e6)]).unsqueeze(0)

    out = baselines.channel_mean(x, _positions([[True, False]]), n_volumes=_N_VOLUMES)

    assert torch.allclose(out[:, 7], torch.full((1, 3), 2.0))


@pytest.mark.parametrize(
    "n_volumes,expected",
    [(1, [0, 0, 0, -1]), (2, [0, 1, 1, -1]), (4, [0, 1, 3, -1]), (8, [4, 5, 3, -1])],
)
def test_brain_volumes_split_on_x_then_y_then_z(
    n_volumes: int, expected: list[int]
) -> None:
    pos = torch.tensor(
        [[[-0.3, -0.2, 0.1], [0.3, -0.2, 0.1], [0.3, 0.2, -0.1], [INVALID_POS_VALUE] * 3]]
    )
    assert baselines.brain_volumes(
        torch.zeros(1, 4, 2), pos, "test", n_volumes
    ).tolist() == [expected]


@pytest.mark.parametrize(
    "config,out_dim",
    [
        (baselines.ChannelMeanLR(n_brain_volumes=_N_VOLUMES), 3),
        (baselines.ChannelMeanRidge(n_brain_volumes=_N_VOLUMES), 1),
        (baselines.SpectrogramMeanLR(n_brain_volumes=_N_VOLUMES, n_fft=_N_FFT), 3),
        (baselines.SpectrogramMeanRidge(n_brain_volumes=_N_VOLUMES, n_fft=_N_FFT), 3),
    ],
)
def test_reduced_leaf_fit_forward(
    config: baselines.SklearnBaseline, out_dim: int
) -> None:
    X, y = _synth_for(type(config), out_dim=out_dim)
    model = config.build(**_reduced_fit_kwargs(X, y))

    assert isinstance(model, baselines.ReducedBaselineModel)
    assert model.output_dim == out_dim

    out = model(torch.from_numpy(X[:5]), _all_recorded(X[:5]))
    assert out.shape == (5, out_dim)
    assert out.dtype == torch.float32
    if config._kind == "classifier":
        assert torch.allclose(out.sum(dim=-1), torch.ones(5), atol=1e-5)


def test_reduced_leaf_pools_whole_brain_when_the_fit_trials_mix_positions() -> None:
    X, y = _make_bandpower_signal(n=64)
    x = torch.from_numpy(X)
    # half the contacts in octant 0, half in octant 7
    localised = torch.tensor([[-0.3, -0.2, -0.1], [0.3, 0.2, 0.1]]).repeat(_C // 2, 1)
    localised = localised.expand(len(X), -1, -1).clone()
    unlocalised = torch.zeros_like(localised)  # ChannelPositions(zero_unknown=True)
    mixed = localised.clone()
    mixed[::2] = 0.0
    octants = baselines.SpectrogramMeanRidge(n_brain_volumes=_N_VOLUMES, n_fft=_N_FFT)
    whole_brain = baselines.SpectrogramMeanRidge(n_brain_volumes=1, n_fft=_N_FFT)

    for positions in (localised, unlocalised):
        kept = octants.build(**_reduced_fit_kwargs(X, y, positions=positions))
        assert isinstance(kept, baselines.ReducedBaselineModel)
        assert kept._reduce_fn(x, positions).shape[1] == _N_VOLUMES
    pooled = octants.build(**_reduced_fit_kwargs(X, y, positions=mixed))
    reference = whole_brain.build(**_reduced_fit_kwargs(X, y, positions=mixed))
    assert torch.allclose(pooled(x, mixed), reference(x, mixed))


def _oscillation(cycles_per_window: int, n_fft: int = _N_FFT) -> torch.Tensor:
    """``(T,)`` sinusoid landing exactly on frequency bin *cycles_per_window*."""
    t = torch.arange(_T, dtype=torch.float32)
    return torch.sin(2 * torch.pi * cycles_per_window * t / n_fft)


def _make_bandpower_signal(
    n: int = 120, seed: int = _SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Oscillation whose amplitude tracks ``y``, in antiphase across contacts: the mean
    waveform cancels it, the mean power spectrogram keeps it."""
    rng = np.random.default_rng(seed)
    y = rng.standard_normal(n).astype(np.float32)
    y_norm = (y - y.min()) / (y.max() - y.min() + 1e-9)
    amp = (0.5 + 2.0 * y_norm).astype(np.float32)
    signs = np.where(np.arange(_C) % 2 == 0, 1.0, -1.0).astype(np.float32)
    osc = _oscillation(16).numpy()
    X = 0.1 * rng.standard_normal((n, _C, _T)).astype(np.float32)
    X += amp[:, None, None] * signs[None, :, None] * osc[None, None, :]
    return X, y


@pytest.mark.parametrize("n_fft", [_N_FFT, 2 * _T])  # 2 * _T: one whole-trial frame
def test_spectrogram_channel_mean_puts_power_in_the_oscillating_bin(n_fft: int) -> None:
    cycles, window = 8, min(n_fft, _T)
    x = _oscillation(cycles, n_fft=window).expand(1, 2, _T).contiguous()

    out = baselines.spectrogram_channel_mean(
        x, _all_recorded(x), n_volumes=_N_VOLUMES, n_fft=n_fft
    )

    assert out.shape[:3] == (1, _N_VOLUMES, window // 2 + 1), out.shape
    assert int(out[0, 7].mean(dim=-1).argmax()) == cycles


def test_spectrogram_channel_mean_ignores_unrecorded_channels() -> None:
    x = torch.stack([_oscillation(8), 1e3 * _oscillation(20)]).unsqueeze(0)

    out = baselines.spectrogram_channel_mean(
        x, _positions([[True, False]]), n_volumes=_N_VOLUMES, n_fft=_N_FFT
    )
    alone = baselines.spectrogram_channel_mean(
        _oscillation(8).expand(1, 1, _T).contiguous(),
        _positions([[True]]),
        n_volumes=_N_VOLUMES,
        n_fft=_N_FFT,
    )

    assert torch.allclose(out[:, 7], alone[:, 7], atol=1e-4)


def test_spectrogram_mean_ridge_recovers_power_the_waveform_mean_cancels() -> None:
    X, y = _make_bandpower_signal(n=300)
    # held out: in sample, both leaves fit the noise
    (X_fit, X_test), (y_fit, y_test) = (X[:200], X[200:]), (y[:200], y[200:])
    fit = _reduced_fit_kwargs(X_fit, y_fit)

    def held_out_r(cfg: baselines.SklearnBaseline) -> float:
        preds = cfg.build(**fit)(torch.from_numpy(X_test), _all_recorded(X_test))
        preds = preds.squeeze(-1).numpy()
        return abs(float(np.corrcoef(preds, y_test)[0, 1]))

    r_spectral = held_out_r(
        baselines.SpectrogramMeanRidge(n_brain_volumes=_N_VOLUMES, n_fft=_N_FFT)
    )
    r_waveform = held_out_r(baselines.ChannelMeanRidge(n_brain_volumes=_N_VOLUMES))
    assert r_spectral > 0.5, f"SpectrogramMeanRidge Pearson r={r_spectral:.3f} too low."
    assert r_waveform < 0.3, (
        f"ChannelMeanRidge Pearson r={r_waveform:.3f}: the antiphase oscillation "
        "should cancel in the waveform mean, so this test is not discriminating."
    )
