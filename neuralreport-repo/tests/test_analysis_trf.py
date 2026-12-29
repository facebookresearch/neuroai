# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""TRF regressions on synthetic arrays; no study data or GPU allocation."""

import os
import subprocess
import sys
import warnings

import exca
import numpy as np
import pandas as pd
import pytest
import torch
from mne.decoding import ReceptiveField
from sklearn import preprocessing
from sklearn.linear_model import RidgeCV

from neuralreport import builders
from neuralreport._analysis import Analysis
from neuralreport._analysis.estimators import Trf
from neuralreport._analysis.models import (
    RidgeCVConfig,
    _array_api_setup_context,
    _DelayedRegressor,
)
from neuralreport.config import EncodingConfig, StudyValidation


def test_trf_applies_config_queries_before_checking_segment_boundaries(tmp_path):
    validation = StudyValidation(
        event_type="Audio",
        neuro={"name": "MegExtractor", "frequency": 10},
        extractor={"name": "WordLength", "frequency": 10, "aggregation": "sum"},
        scoring={"name": "corr"},
        encoding=EncodingConfig(
            method="trf",
            tmin=-0.1,
            tmax=0.1,
            train_query="keep",
            test_query=("keep", "not keep", "index < 0"),
        ),
    )
    chain = builders._build_encoding("Test2023Meg", validation, study_folder=tmp_path)
    trf = chain.steps[-1].body.estimator
    rng = np.random.default_rng(42)
    xs = [rng.normal(size=(16, 2)) + i for i in range(4)]
    ys = [x[:, :1] + rng.normal(size=(16, 1)) for x in xs]
    trf._loaded = {"frequency": 10.0, "segs": {"x": xs, "y": ys}}
    train, test = np.array([0, 1]), np.array([2, 3])
    events = pd.DataFrame({"keep": [True, False, True, False]}, index=[9, 3, 8, 1])
    trf.fit(train, events)
    scores = trf.score(test, events)
    assert scores.test_query.values.tolist() == ["keep", "not keep", "index < 0"]
    assert scores.sel(test_query="index < 0").isnull().all()
    reference = trf._fit_model(xs[0], ys[0], 10.0)
    for query, i in (("keep", 2), ("not keep", 3)):
        np.testing.assert_allclose(
            scores.sel(test_query=query), trf.scoring(reference.predict(xs[i]), ys[i])
        )

    with pytest.raises(
        ValueError, match="TRF with nonzero delays supports only one segment"
    ):
        trf.model_copy(update={"train_query": None}).fit(train, events)
    with pytest.raises(
        ValueError, match="TRF with nonzero delays supports only one segment"
    ):
        trf.model_copy(update={"test_query": ["keep", "index >= 0"]}).score(test, events)
    # Multiple segments are safe when the sampled delay is zero, even if the bounds are not.
    zero_delay = trf.model_copy(
        update=dict(tmin=-0.01, tmax=0.01, train_query=None, test_query=None)
    )
    zero_delay.fit(train, events)
    assert np.isfinite(zero_delay.score(test, events)).all()


@pytest.mark.parametrize("backend", ["sklearn", "blockwise"])
@pytest.mark.parametrize(
    "tmin,tmax,n_test,n_targets,y_scaler",
    [
        (-0.2, 0.5, 4, 2, "StandardScaler"),
        (-0.2, 0.5, 37, 1, None),
        (0.1, 0.3, 4, 1, "RobustScaler"),
        (0.1, 0.3, 37, 2, "StandardScaler"),
        (-0.3, -0.1, 4, 2, None),
        (-0.3, -0.1, 37, 1, "RobustScaler"),
        (0, 0, 4, 1, None),
        (0, 0, 37, 2, "RobustScaler"),
    ],
)
def test_trf_held_out_predictions_match_mne(
    tmin, tmax, n_test, n_targets, y_scaler, backend
):
    rng = np.random.default_rng(24)
    x = rng.normal(size=(80, 3)) + 2
    y = rng.normal(size=(80, n_targets)) * 3 + 4
    held_out = rng.normal(size=(n_test, 3)) - 5
    original = held_out.copy()
    config = RidgeCVConfig(y_scaler=y_scaler, backend=backend)
    reference_y = y
    scaler = None
    if y_scaler is not None:
        scaler = getattr(preprocessing, y_scaler)()
        reference_y = scaler.fit_transform(y)
    reference_config = config.model_copy(update={"y_scaler": None, "backend": "sklearn"})
    reference = ReceptiveField(
        tmin, tmax, sfreq=10, estimator=reference_config.build()
    ).fit(x, reference_y)
    # MNE computes the mean of empty lag slices for short prediction windows,
    # but leaves the corresponding column at the fill mean.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = reference.predict(held_out).reshape(n_test, n_targets)
    if scaler is not None:
        expected = scaler.inverse_transform(expected)
    backends = (
        (np.asarray,)
        if y_scaler == "RobustScaler" and backend == "sklearn"
        else (np.asarray, torch.from_numpy)
    )
    for to_backend in backends:
        trf = Trf(tmin=tmin, tmax=tmax, model={"estimator": config})
        model = trf._fit_model(to_backend(x), to_backend(y), frequency=10)
        actual = model.predict(to_backend(held_out))
        assert actual.shape == (n_test, n_targets)
        np.testing.assert_allclose(np.asarray(actual), expected, atol=1e-8)
    np.testing.assert_array_equal(held_out, original)


@pytest.mark.parametrize("delay", [-6, -5, -4, 0, 4, 5, 6])
@pytest.mark.parametrize("to_backend", [np.asarray, torch.from_numpy])
def test_delayed_design_short_window(delay, to_backend):
    x = np.arange(10, dtype=float).reshape(5, 2)
    original = x.copy()
    model = _DelayedRegressor(RidgeCV(), delay, delay, frequency=1)
    expected = np.broadcast_to(x.mean(axis=0), x.shape).copy()
    if abs(delay) < len(x):
        src = x[max(0, -delay) : len(x) - max(0, delay)]
        expected[max(0, delay) : len(x) - max(0, -delay)] = (
            src + x.mean(axis=0) - src.mean(axis=0)
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        backend_x = to_backend(x)
        with _array_api_setup_context(backend_x):
            actual = model._delay(backend_x)
    np.testing.assert_allclose(np.asarray(actual), expected)
    np.testing.assert_array_equal(x, original)


def test_delayed_regressor_rejects_reversed_window():
    with pytest.raises(ValueError, match="tmin.*at most tmax"):
        _DelayedRegressor(RidgeCV(), 0.3, -0.2, frequency=10)


@pytest.mark.parametrize(
    "backend,cv_alpha", [("sklearn", False), ("sklearn", True), ("blockwise", False)]
)
@pytest.mark.parametrize("y_scaler", [None, "StandardScaler", "RobustScaler"])
def test_trf_target_scaling_and_alpha_selection_backend_parity(
    backend, cv_alpha, y_scaler
):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 2))
    y = rng.normal(size=(80, 2)) * np.array([1, 10]) + 3
    held_out = rng.normal(size=(40, 2))
    config = RidgeCVConfig(cv_alpha=cv_alpha, y_scaler=y_scaler, backend=backend)
    if y_scaler == "RobustScaler" and backend == "sklearn":
        trf = Trf(tmin=-0.2, tmax=0.3, model={"estimator": config})
        with pytest.raises(
            NotImplementedError, match="RobustScaler requires device=None"
        ):
            trf._fit_model(torch.from_numpy(x), torch.from_numpy(y), frequency=10)
        return
    predictions = []
    for to_backend in (np.asarray, torch.from_numpy):
        model = Trf(tmin=-0.2, tmax=0.3, model={"estimator": config})._fit_model(
            to_backend(x), to_backend(y), frequency=10
        )
        predictions.append(np.asarray(model.predict(to_backend(held_out))))
    np.testing.assert_allclose(*predictions, atol=1e-8)


@pytest.mark.parametrize("device", [None, "auto", "cpu", "cuda"])
def test_trf_device_preserves_recorded_cache_identity(device):
    trf = Trf(
        tmin=-0.2,
        tmax=0.5,
        device=device,
        model={"estimator": {"name": "RidgeCV", "backend": "sklearn"}},
    )
    analysis = Analysis(estimator=trf, splitter={"name": "Cv", "n_splits": 3})
    uid = exca.ConfDict.from_model(analysis, uid=True, exclude_defaults=True).to_uid()
    assert uid == (
        "name=Analysis,splitter={name=Cv,n_splits=3},"
        "estimator={name=Trf,tmax=0.50,tmin=-0.20,score_validity=1,segment_boundaries=1,model...24-71405340"
    )


@pytest.mark.parametrize("array_api", [None, "0"])
def test_trf_array_api_bootstrap_in_fresh_process(array_api, tmp_path):
    script = """
import os
import sys
assert 'scipy' not in sys.modules
from neuralreport import builders
from neuralreport.config import EncodingConfig, StudyValidation
from neuralset.events.testing import test2023meg
from pathlib import Path
import numpy as np
import torch
from scipy.stats import pearsonr
if sys.argv[1] == '0':
    torch.cuda.is_available = lambda: True
x = np.random.default_rng(4).normal(size=(80, 3))
y = x[:, :1] + 1
validation = StudyValidation(
    event_type='Audio',
    neuro={'name': 'MegExtractor', 'frequency': 10},
    extractor={'name': 'WordLength', 'aggregation': 'sum', 'frequency': 10},
    scoring={'name': 'corr'},
    encoding=EncodingConfig(method='trf', tmin=-0.2, tmax=0.3),
    model={'estimator': {'name': 'RidgeCV', 'backend': 'sklearn'}},
)
chain = builders._build_encoding(
    'Test2023Meg', validation, study_folder=Path(sys.argv[2]),
    infra={'gpus_per_node': 1},
)
trf = chain.steps[-1].body.estimator
if sys.argv[1] == '0':
    assert trf.device is None
    assert os.environ['SCIPY_ARRAY_API'] == '0'
    assert np.isfinite(trf._fit_model(x, y, 10).predict(x)).all()
    try:
        trf._fit_model(torch.from_numpy(x), torch.from_numpy(y), 10)
    except RuntimeError as error:
        assert 'SCIPY_ARRAY_API=1 must be set before importing' in str(error)
    else:
        raise AssertionError('explicit opt-out accepted torch dispatch')
else:
    assert trf.device == 'auto'
    assert os.environ['SCIPY_ARRAY_API'] == '1'
    tx = torch.from_numpy(x)
    assert isinstance(pearsonr(tx[:, 0], tx[:, 1]).statistic, torch.Tensor)
    pred = trf._fit_model(tx, torch.from_numpy(y), 10).predict(tx)
    assert isinstance(pred, torch.Tensor) and torch.isfinite(pred).all()
"""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    if array_api is None:
        env.pop("SCIPY_ARRAY_API", None)
    else:
        env["SCIPY_ARRAY_API"] = array_api
    result = subprocess.run(
        [sys.executable, "-c", script, str(array_api), str(tmp_path / "synthetic-study")],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("to_backend", [np.asarray, torch.from_numpy])
@pytest.mark.parametrize("fit_intercept", [False, True])
def test_blockwise_trf_joint_fit_uses_only_delayed_blocks(
    to_backend, fit_intercept, monkeypatch
):
    rng = np.random.default_rng(66)
    x = rng.normal(size=(45, 3)) + 2
    y = rng.normal(size=(45, 2)) + 5
    held_out = rng.normal(size=(7, 3))
    config = RidgeCVConfig(alphas=[1.0, 10.0], fit_intercept=fit_intercept, block_size=6)
    eager = _DelayedRegressor(
        config.model_copy(update={"backend": "sklearn"}).build(), -0.2, 0.3, frequency=10
    ).fit(x, y)
    expected = eager.predict(held_out)

    def forbidden(*args, **kwargs):
        pytest.fail("Blockwise TRF cannot materialize the full delayed design")

    monkeypatch.setattr(_DelayedRegressor, "_delay", forbidden)
    model = Trf(tmin=-0.2, tmax=0.3, model={"estimator": config})._fit_model(
        to_backend(x), to_backend(y), frequency=10
    )
    actual = model.predict(to_backend(held_out))
    np.testing.assert_allclose(np.asarray(actual), expected, atol=1e-9)
    assert model.estimator._delays == (-2, -1, 0, 1, 2, 3)
    assert model.estimator.block_size == 6
    with pytest.raises(ValueError, match="features/delays"):
        model.estimator.predict(to_backend(held_out))
