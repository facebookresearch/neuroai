# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import typing as tp

import pytest
import safetensors.torch
import torch
from huggingface_hub import try_to_load_from_cache

from .barista import NtBaRISTA
from .brainbert import NtBrainBERT
from .mvpformer import NtMVPFormer

# test_<name> modules provide _build(n_outputs), _N_CHANS, _N_TIMES, _ENCODER_SHAPE
_MODELS = [
    "barista",
    "brainbert",
    "brant",
    "diver1",
    "duin",
    "epint",
    "mvpformer",
    "popt",
]


def _module(name: str) -> tp.Any:
    return importlib.import_module(f"{__package__}.test_{name}")


def _cached(name: str, filename: str, revision: str | None = None) -> str | None:
    path = try_to_load_from_cache(name, filename, revision=revision)
    return path if isinstance(path, str) else None


def requires_cached(
    name: str, filename: str = "model.safetensors", revision: str | None = None
) -> pytest.MarkDecorator:
    return pytest.mark.skipif(
        _cached(name, filename, revision) is None,
        reason=f"{name}/{filename} not cached locally",
    )


def assert_loads_checkpoint(
    module: torch.nn.Module, name: str, head: tuple[str, ...] = ()
) -> None:
    path = _cached(name, "model.safetensors")
    assert path is not None
    checkpoint = safetensors.torch.load_file(path)
    state = module.state_dict()
    body = lambda keys: {k for k in keys if not k.startswith(head)}
    assert body(state) == body(checkpoint), sorted(body(state) ^ body(checkpoint))[:5]
    differing = sorted(k for k in body(state) if not torch.equal(state[k], checkpoint[k]))
    assert not differing, (
        f"{differing[:5]} differ from the checkpoint: from_pretrained silently "
        "dropped weights under strict=False"
    )


def check_build_forward(m: tp.Any, n_outputs: int | None) -> None:
    """The ``_build`` of test module *m* runs, with a head and without."""
    model = m._build(n_outputs).eval()
    with torch.no_grad():
        out = model(torch.randn(2, m._N_CHANS, m._N_TIMES))
    expected = (n_outputs,) if n_outputs is not None else m._ENCODER_SHAPE
    assert out.shape == (2, *expected)


def check_zero_padding_masked(m: tp.Any) -> None:
    """The model of test module *m* reads any channel count, zero padding masked."""
    model = m._build(None).eval()
    x = torch.randn(2, m._N_CHANS + 2, m._N_TIMES)
    x[0, -1] = 0.0  # sample 0 has one channel fewer, padded by per_recording
    with torch.no_grad():
        out = model(x)
        torch.testing.assert_close(out[:1, :-1], model(x[:1, :-1]))
    assert not out[0, -1].any()


@pytest.mark.parametrize("n_outputs", [3, None])
@pytest.mark.parametrize("name", _MODELS)
def test_build_forward(name: str, n_outputs: int | None) -> None:
    check_build_forward(_module(name), n_outputs)


@pytest.mark.parametrize("name", ["brainbert", "brant", "diver1", "epint"])
def test_reads_any_channel_count_with_zero_padding_masked(name: str) -> None:
    check_zero_padding_masked(_module(name))


@pytest.mark.parametrize("name", ["mvpformer"])
def test_extra_forward_kwargs_are_ignored(name: str) -> None:
    m = _module(name)
    model = m._build(None).eval()
    x = torch.randn(1, m._N_CHANS, m._N_TIMES)
    with torch.no_grad():
        out = model(x, channel_positions=torch.randn(1, m._N_CHANS, 3))
    assert out.shape == (1, *m._ENCODER_SHAPE)


@pytest.mark.parametrize(
    "config, n_chans, n_times, sfreq",
    [
        (
            NtBaRISTA(from_pretrained_name="org/barista", encoder_frequency=None),
            4,
            192,
            256.0,
        ),
        (NtBrainBERT(from_pretrained_name="org/brainbert"), 3, 2048, 2048.0),
        (NtMVPFormer(from_pretrained_name="org/mvpformer"), 4, 1024, 256.0),
    ],
    ids=["barista", "brainbert", "mvpformer"],
)
def test_sampling_rate_is_required_and_forwarded(
    mocker, config: tp.Any, n_chans: int, n_times: int, sfreq: float
) -> None:
    from_pretrained = mocker.patch.object(
        config._MODEL_CLASS, "from_pretrained", return_value=mocker.MagicMock()
    )
    shapes = dict(n_spatial_locations=n_chans, n_temporal_samples=n_times, n_outputs=3)
    with pytest.raises(AssertionError, match="sampling rate"):
        config.build(**shapes)
    config.build(**shapes, frequency=sfreq)
    kwargs = from_pretrained.call_args[1]
    assert kwargs["n_chans"] == n_chans and kwargs["n_times"] == n_times
    assert kwargs["sfreq"] == sfreq
