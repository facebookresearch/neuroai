# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from neuralbench.utils import SequenceLabelEncoder
from neuralset import utils as ns_utils
from neuralset.events import etypes
from neuralset.extractors.meta import CroppedExtractor

from .utils import (
    detect_batch_dim,
    run_probe_hook,
    seed_worker,
)

_KS_PAD = 27  # blank index for the toy 27-class vocab below


@pytest.fixture
def _fresh_warn_registry():
    ns_utils.ISSUED_WARNINGS.clear()  # warn_once dedupes per process
    yield
    ns_utils.ISSUED_WARNINGS.clear()


def _ks_events(labels: list[int], starts: list[float] | None = None):
    starts = starts or [0.1 * i for i in range(len(labels))]
    return [
        etypes.Keystroke(
            start=s,
            duration=0.05,
            text=f"k{lbl}",
            timeline="t",
            extra={"label": lbl},
        )
        for s, lbl in zip(starts, labels, strict=False)
    ]


@pytest.mark.parametrize(
    ("labels", "starts", "win_start", "win_dur", "expected"),
    [
        ([7, 8, 26], None, 0.0, 1.0, [7, 8, 26]),
        # [10.9, 14.9) keeps 11 and 14.5
        (list(range(5)), [10.0, 10.5, 11.0, 14.5, 14.95], 10.9, 4.0, [2, 3]),
        ([7, 4], None, 10.0, 1.0, []),  # empty segment: all blanks
    ],
)
def test_sequence_label_encoder_padded_layout(
    labels, starts, win_start, win_dur, expected
):
    ext = SequenceLabelEncoder(
        event_types="Keystroke",
        event_field="label",
        allow_missing=True,
        max_length=8,
        pad_value=_KS_PAD,
    )
    events = _ks_events(labels, starts)
    out = ext(events, start=win_start, duration=win_dur)

    n = len(expected)
    assert out.shape == (8,)
    assert out[:n].tolist() == expected
    assert (out[n:] == _KS_PAD).all()


def test_cropped_sequence_label_encoder_composition():
    inner = SequenceLabelEncoder(
        event_types="Keystroke",
        event_field="label",
        allow_missing=True,
        max_length=8,
        pad_value=_KS_PAD,
    )
    # crop [10.9, 14.9) keeps 11 and 14.5
    cropped = CroppedExtractor(extractor=inner, offset=0.9, duration=4.0)
    events = _ks_events(list(range(5)), [10.0, 10.5, 11.0, 14.5, 14.95])
    out = cropped(events, start=10.0, duration=5.0)

    assert out.shape == (8,)
    assert out[:2].tolist() == [2, 3]
    assert (out[2:] == _KS_PAD).all()
    assert not hasattr(cropped, "n_classes")
    width = cropped.extractor.n_classes
    assert width == _KS_PAD + 1, "model_factory unwraps .extractor to size the CTC head"


def test_sequence_label_encoder_truncation_warns_once(_fresh_warn_registry):
    ext = SequenceLabelEncoder(
        event_types="Keystroke",
        event_field="label",
        allow_missing=True,
        max_length=2,
        pad_value=_KS_PAD,
    )
    events = _ks_events([7, 4, 11, 11, 14])
    with pytest.warns(UserWarning, match="truncating") as records:
        ext(events, start=0.0, duration=1.0)
        ext(events, start=0.0, duration=1.0)
    assert sum("truncating" in str(r.message) for r in records) == 1


def test_seed_worker_seeds_numpy_and_random(mocker) -> None:
    def draws(seed: int) -> tuple[list[float], list[float]]:
        mocker.patch.object(
            torch.utils.data, "get_worker_info", return_value=SimpleNamespace(seed=seed)
        )
        np.random.seed(0)
        random.seed(0)
        seed_worker(worker_id=0)
        return np.random.rand(3).tolist(), [random.random() for _ in range(3)]

    assert draws(42) == draws(42)
    assert draws(42)[0] != draws(999)[0]
    mocker.patch.object(torch.utils.data, "get_worker_info", return_value=None)
    with pytest.raises(AssertionError):  # outside a DataLoader worker
        seed_worker(worker_id=0)


class _SeqFirstEnc(nn.Module):
    """Emits sequence-first (T, B, D), like a ``batch_first=False`` transformer."""

    def __init__(self, n_in: int, emb: int):
        super().__init__()
        self.lin = nn.Linear(n_in, emb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x).transpose(0, 1)  # (B, T, F) -> (T, B, D)


class _SeqFirstProbeNet(nn.Module):
    """Probed submodule ``enc`` emits sequence-first (T, B, D)."""

    def __init__(self, n_in: int, emb: int):
        super().__init__()
        self.enc = _SeqFirstEnc(n_in, emb)
        self.head = nn.Linear(emb, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.enc(x).mean(0))


class _Const(nn.Module):
    """Emits a fixed-size tensor, independent of the input batch size."""

    def forward(self, _x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(3, 6)


class _BatchInvariantNet(nn.Module):
    """Probed submodule ``const`` emits a fixed-size tensor, ignoring batch size."""

    def __init__(self, n_in: int):
        super().__init__()
        self.const = _Const()
        self.lin = nn.Linear(n_in, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.const(x)  # fire the hook with a batch-independent output
        return self.lin(x)


@pytest.mark.parametrize(
    "model, probe_layer, batch, expected_shape, expected_dim",
    [
        # batch-first (B, D) capture from a Sequential -> batch axis 0
        (
            nn.Sequential(nn.Linear(10, 16), nn.Linear(16, 4)),
            "0",
            {"input": torch.randn(4, 10)},
            (4, 16),
            0,
        ),
        # sequence-first (T, B, D) capture -> batch axis 1 (auto-detected)
        (
            _SeqFirstProbeNet(10, 6),
            "enc",
            {"x": torch.randn(4, 5, 10)},
            (5, 4, 6),
            1,
        ),
    ],
)
def test_run_probe_hook_and_detect_batch_dim(
    model, probe_layer, batch, expected_shape, expected_dim
):
    submodule = model.get_submodule(probe_layer)
    assert run_probe_hook(model, submodule, batch, probe_layer).shape == expected_shape
    assert detect_batch_dim(model, submodule, batch, probe_layer) == expected_dim


def test_run_probe_hook_capture_input():
    model = nn.Sequential(nn.Linear(10, 16), nn.Linear(16, 4))
    batch = {"input": torch.randn(4, 10)}
    captured = run_probe_hook(model, model[1], batch, "1", capture_input=True)
    torch.testing.assert_close(captured, model[0](batch["input"]))
    assert detect_batch_dim(model, model[1], batch, "1", capture_input=True) == 0


def test_run_probe_hook_rejects_unreachable_and_non_tensor():
    # A submodule never reached during forward -> RuntimeError.
    model = nn.Sequential(nn.Linear(10, 8), nn.Linear(8, 4))
    detached = nn.Linear(4, 4)  # not part of model's forward graph
    with pytest.raises(RuntimeError, match="did not fire"):
        run_probe_hook(model, detached, {"input": torch.randn(2, 10)}, "detached")
    # A tuple-returning submodule (nn.RNN -> (output, h_n)) -> TypeError.
    rnn = nn.RNN(input_size=10, hidden_size=8, batch_first=True)
    with pytest.raises(TypeError, match="tensor-returning"):
        run_probe_hook(rnn, rnn, {"input": torch.randn(2, 5, 10)}, "")


def test_detect_batch_dim_raises_when_no_axis_scales():
    # A capture independent of batch size yields zero candidate axes.
    model = _BatchInvariantNet(10)
    with pytest.raises(ValueError, match="batch axis is ambiguous"):
        detect_batch_dim(model, model.const, {"x": torch.randn(4, 10)}, "const")
