# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import copy
import functools
import typing as tp

import pytest
import torch
from braindecode.models import BENDR, CBraMod, Labram
from exca import ConfDict
from torch import nn
from torch.nn import functional as F

from neuraltrain.models.common import (
    ChannelMerger,
    FourierEmb,
    SubjectLayersModel,
    SubjectSessionLayers,
    SubjectSessionLayersModel,
)
from neuraltrain.models.preprocessor import OnTheFlyPreprocessor

from . import modules
from .registry import load_model_config


def test_downstream_wrapper():
    B, F, Fp = 8, 10, 3
    dummy_batch = {"input": torch.randn(B, F)}
    wrapped = modules.DownstreamWrapper().build(nn.Linear(F, 4), dummy_batch, Fp)
    assert isinstance(wrapped, modules.DownstreamWrapperModel)
    assert wrapped(**dummy_batch).shape == (B, Fp)


def test_downstream_wrapper_probe_layer():
    B, F, Fp = 8, 10, 3
    model = nn.Sequential(nn.Linear(F, 16), nn.Linear(16, 4))
    dummy_batch = {"input": torch.Tensor(B, F)}
    wrapped = modules.DownstreamWrapper(probe_layer="0").build(model, dummy_batch, Fp)
    assert wrapped.probe.in_features == 16, (
        "sized from the final layer, not the probed one"
    )
    assert wrapped(**dummy_batch).shape == (B, Fp)


class _ResidualNet(nn.Module):
    """Residual sums in the parent's forward, as in REVE: no submodule outputs
    the stream between blocks."""

    def __init__(self, emb: int):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.ModuleList([nn.Linear(emb, emb), nn.Linear(emb, emb)]) for _ in range(2)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.layers:
            attn, ff = block.children()
            x = attn(x) + x
            x = ff(x) + x
        return x


def test_downstream_wrapper_probe_layer_input():
    B, T, D, Fp = 4, 5, 6, 3
    model = _ResidualNet(D)
    x = torch.randn(B, T, D)
    wrapped = modules.DownstreamWrapper(
        probe_layer="layers.1.0", probe_layer_input=True, aggregation="mean"
    ).build(model, {"x": x}, Fp)
    assert wrapped(x=x).shape == (B, Fp)
    attn, ff = model.layers[0].children()
    wrapped.probe = nn.Identity()  # what the probe reads
    with torch.no_grad():
        h = attn(x) + x
        stream = ff(h) + h  # the residual stream after the first block
        embedding = wrapped(x=x)
    torch.testing.assert_close(embedding, stream.mean(1))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"probe_layer_input": True}, "requires probe_layer"),
        ({"probe_layer": "0", "model_output_key": "logits"}, "model_output_key"),
        (
            {"aggregation": "mean", "probe_config": "attention"},
            "requires aggregation=None",
        ),
    ],
)
def test_downstream_wrapper_rejects_inconsistent_configs(kwargs, match):
    with pytest.raises(ValueError, match=match):
        modules.DownstreamWrapper(**kwargs)


def test_downstream_wrapper_probe_layer_invalid():
    model = nn.Sequential(nn.Linear(10, 8), nn.Linear(8, 4))
    with pytest.raises(AttributeError, match="not in Sequential"):
        modules.DownstreamWrapper(probe_layer="no_such_layer").build(
            model, {"input": torch.Tensor(2, 10)}, 3
        )


def test_downstream_wrapper_probe_layer_rejects_tuple_capture():
    # nn.RNN returns (output, h_n); probing a non-tensor capture must raise.
    model = nn.RNN(input_size=10, hidden_size=8, batch_first=True)
    with pytest.raises(TypeError, match="tensor-returning"):
        modules.DownstreamWrapper(probe_layer="").build(
            model, {"input": torch.Tensor(2, 5, 10)}, 3
        )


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


@pytest.mark.parametrize(
    "aggregation, B",
    [
        ("mean", 8),
        ("flatten", 8),
        ("first", 8),
        ("mean", 5),  # batch == sequence length
    ],
)
def test_downstream_wrapper_probe_layer_seq_first(aggregation, B):
    T, F, D, Fp = 5, 10, 6, 3
    wrapped = modules.DownstreamWrapper(probe_layer="enc", aggregation=aggregation).build(
        _SeqFirstProbeNet(F, D), {"x": torch.Tensor(B, T, F)}, Fp
    )
    assert (
        wrapped.probe.in_features
        == {"mean": D, "flatten": T * D, "first": D}[aggregation]
    )
    assert wrapped(x=torch.Tensor(B, T, F)).shape == (B, Fp)


class _TokenModel2D(nn.Module):
    """Returns 2-D per-sample token embeddings ``(B, n_patches, emb)``."""

    def __init__(self, n_in: int, n_patches: int, emb: int):
        super().__init__()
        self.n_patches, self.emb = n_patches, emb
        self.lin = nn.Linear(n_in, n_patches * emb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x).reshape(x.shape[0], self.n_patches, self.emb)


class _TokenModel3D(nn.Module):
    """Returns 3-D per-sample token embeddings ``(B, n_chans, n_patches, emb)``."""

    def __init__(self, n_in: int, n_chans: int, n_patches: int, emb: int):
        super().__init__()
        self.shape = (n_chans, n_patches, emb)
        self.lin = nn.Linear(n_in, n_chans * n_patches * emb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x).reshape(x.shape[0], *self.shape)


class _PooledModel(nn.Module):
    """Returns a pooled per-sample embedding ``(B, emb)``, like BIOT."""

    def __init__(self, n_in: int, emb: int):
        super().__init__()
        self.lin = nn.Linear(n_in, emb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


# aggregation -> expected probe in_features, as a function of (n_tokens, emb)
_AGG_EXPECTED_IN = {
    "mean": lambda n_tokens, emb: emb,
    "first": lambda n_tokens, emb: emb,
    "flatten": lambda n_tokens, emb: n_tokens * emb,
    2: lambda n_tokens, emb: 2 * emb,
    4: lambda n_tokens, emb: 4 * emb,
}


_B, _F, _C, _P, _E = 8, 10, 3, 4, 5
_TOKEN_MODELS = {
    "2d": (lambda: _TokenModel2D(_F, _P, _E), _P),
    "3d": (lambda: _TokenModel3D(_F, _C, _P, _E), _C * _P),
}


@pytest.mark.parametrize(
    "output, aggregation",
    [("2d", agg) for agg in _AGG_EXPECTED_IN]
    + [("3d", "mean"), ("3d", "flatten")]
    + [("pooled", agg) for agg in ("mean", "flatten", None)],
)
def test_aggregation(output, aggregation):
    dummy = {"x": torch.randn(_B, _F)}
    if output == "pooled":
        model, expected = _PooledModel(_F, _E), _E  # passthrough
    else:
        make, n_tokens = _TOKEN_MODELS[output]
        model = make()
        expected = _AGG_EXPECTED_IN[aggregation](n_tokens, _E)
    wrapped = modules.DownstreamWrapper(aggregation=aggregation).build(model, dummy, 3)
    assert wrapped.probe.in_features == expected
    assert wrapped(**dummy).shape == (_B, 3)


@pytest.mark.parametrize("aggregation", ["first", 2])
@pytest.mark.parametrize(
    "output, match", [("3d", "needs a 2-D"), ("pooled", "already pooled")]
)
def test_aggregation_rejects_token_reduction(aggregation, output, match):
    model = _PooledModel(_F, _E) if output == "pooled" else _TOKEN_MODELS[output][0]()
    with pytest.raises(ValueError, match=match):
        modules.DownstreamWrapper(aggregation=aggregation).build(
            model, {"x": torch.randn(_B, _F)}, 3
        )


class _Tokens(nn.Module):
    """Returns *x* reshaped to the per-sample token shape ``(d1, ..., dk, emb)``."""

    def __init__(self, *shape: int) -> None:
        super().__init__()
        self.shape = shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], *self.shape)


@pytest.mark.parametrize(
    "aggregation, probe", [("mean", "linear"), ("flatten", "linear"), (None, "attention")]
)
def test_ctc_reads_out_each_group_of_tokens(aggregation, probe):
    # 10 bins of 20 ms of 2 tokens, 0.2 s: 12.5 Hz steps of 4 bins, the last zero-padded
    x = torch.randn(3, 10, 2, 8)
    config = modules.DownstreamWrapper(
        aggregation=aggregation, probe_config=probe, time_dim=1
    )
    dummy = {"x": x.flatten(1)}
    wrapped = config.build(
        _Tokens(10, 2, 8), dummy, 5, output_per_time_step=True, ctc_duration=0.2
    ).eval()
    with torch.no_grad():
        out = wrapped(**dummy)
        padded = F.pad(x, (0, 0, 0, 0, 0, 2))
        for step in range(3):
            tokens = padded[:, 4 * step : 4 * step + 4].flatten(1, 2)
            expected = wrapped.probe(wrapped.aggregation(tokens)).log_softmax(-1)
            torch.testing.assert_close(out[:, step], expected)
    assert out.shape == (3, 3, 5)


# 10 time steps of 2 tokens: 2 steps per target bin, or 3 target bins per step
@pytest.mark.parametrize("target_bins, n_group, n_bins", [(5, 2, 1), (30, 1, 3)])
def test_time_bins_are_read_out_from_their_own_tokens(target_bins, n_group, n_bins):
    x = torch.randn(3, 10, 2, 8)
    dummy = {"x": x.flatten(1)}
    config = modules.DownstreamWrapper(aggregation="mean", time_dim=1)
    wrapped = config.build(
        _Tokens(10, 2, 8),
        dummy,
        4 * target_bins,
        output_per_time_step=True,
        target_bins=target_bins,
    ).eval()
    out = wrapped(**dummy)
    out.view(-1)  # contiguous, as torchmetrics' MeanAbsoluteError needs
    assert out.shape == (3, 4 * target_bins)
    reads = out.split(4 * n_bins, 1)
    assert len(reads) == 10 // n_group
    for step, read in enumerate(reads):
        tokens = x[:, n_group * step : n_group * (step + 1)].flatten(1, 2)
        expected = wrapped.probe(tokens.mean(1))[:, : read.shape[1]]
        torch.testing.assert_close(read, expected)


class _PaddedSteps(nn.Module):
    """``(B, C, T)`` to a token per channel and *step_samples* samples, the window
    zero-padded to whole steps (as NuCLR): ``(B, steps, C, emb)``."""

    def __init__(self, step_samples: int) -> None:
        super().__init__()
        self.step_samples = step_samples
        self.read_in = nn.Linear(step_samples, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (0, -x.shape[-1] % self.step_samples))
        return self.read_in(x.unflatten(-1, (-1, self.step_samples))).transpose(1, 2)


# steps of 50 samples, the last zero-padded: at the target's 1 bin a sample (DMFC_RSG's
# 1.5 s at 50 Hz: 50 + 25), at 2 samples a bin (25 + 13), tiling the window, or a single
# step (NLB's 0.7 s)
@pytest.mark.parametrize(
    "n_samples, target_bins, n_bins",
    [(75, 75, [50, 25]), (76, 38, [25, 13]), (100, 100, [50, 50]), (35, 35, [35])],
)
def test_time_bins_are_read_out_from_the_step_covering_their_time(
    n_samples, target_bins, n_bins
):
    x = torch.randn(3, 4, n_samples)
    model = _PaddedSteps(50)
    config = modules.DownstreamWrapper(aggregation="mean", time_dim=1)
    wrapped = config.build(
        model,
        {"x": x},
        2 * target_bins,
        output_per_time_step=True,
        target_bins=target_bins,
    ).eval()
    with torch.no_grad():
        out, tokens = wrapped(x=x), model(x)
        reads = out.split([2 * n for n in n_bins], 1)
        for step, read in enumerate(reads):
            torch.testing.assert_close(
                read, wrapped.probe(tokens[:, step].mean(1))[:, : read.shape[1]]
            )


def test_padded_steps_of_part_of_a_bin_are_refused():
    # steps of 20 samples, bins of 25: a step would read out a bin it covers in part
    config = modules.DownstreamWrapper(aggregation="mean", time_dim=1)
    with pytest.raises(ValueError, match="of 0.4 of the window each .* do not fit"):
        config.build(
            _PaddedSteps(20),
            {"x": torch.randn(3, 4, 50)},
            4,
            output_per_time_step=True,
            target_bins=2,
        )


def test_the_whole_window_is_read_unless_the_task_needs_an_output_per_time_step():
    dummy = {"x": torch.randn(3, 10 * 2 * 8)}
    config = modules.DownstreamWrapper(aggregation="flatten", time_dim=1)
    wrapped = config.build(_Tokens(10, 2, 8), dummy, 20, target_bins=5)
    assert wrapped.time_steps is None
    assert (wrapped.probe.in_features, wrapped.probe.out_features) == (160, 20)


# no known time axis; no bins, or some that do not fit the 10 time steps
@pytest.mark.parametrize(
    "time_dim, target_bins, match",
    [
        (None, 5, "name the time axis"),
        (1, None, "do not fit"),
        (1, 4, "do not fit"),
        (1, 25, "do not fit"),  # 3 bins per step: 9 steps would do
        (1, 28, "do not fit"),  # 2.8 bins per step: steps that tile cut bins
    ],
)
def test_output_per_time_step_needs_matching_steps(time_dim, target_bins, match):
    dummy = {"x": torch.randn(3, 10 * 2 * 8)}
    config = modules.DownstreamWrapper(aggregation="flatten", time_dim=time_dim)
    with pytest.raises(ValueError, match=match):
        config.build(
            _Tokens(10, 2, 8),
            dummy,
            20,
            output_per_time_step=True,
            target_bins=target_bins,
        )


def test_ctc_splits_the_embeddings_of_slow_tokens_into_steps():
    # 3 channels of 2 tokens per second, of 16 features: 16 steps per second, of 2
    x = torch.randn(4, 3, 2, 16)
    config = modules.DownstreamWrapper(aggregation="flatten", time_dim=2)
    dummy = {"x": x.flatten(1)}
    wrapped = config.build(
        _Tokens(3, 2, 16), dummy, 5, output_per_time_step=True, ctc_duration=1.0
    )
    assert wrapped.probe.in_features == 3 * 2
    assert wrapped(**dummy).shape == (4, 16, 5)
    steps = wrapped.time_steps(x)
    assert torch.equal(steps[:, 0], x[:, :, 0, :2])
    assert torch.equal(steps[:, 9], x[:, :, 1, 2:4])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"time_dim": 3}, "is no token axis"),
        ({"time_dim": 2, "ctc_frequency": 40.0}, "cannot be split"),
    ],
)
def test_ctc_rejects_outputs_without_enough_steps(kwargs, match):
    dummy = {"x": torch.randn(4, 3 * 2 * 16)}
    with pytest.raises(ValueError, match=match):
        modules.DownstreamWrapper(aggregation="mean", **kwargs).build(
            _Tokens(3, 2, 16), dummy, 5, output_per_time_step=True, ctc_duration=1.0
        )


@pytest.mark.parametrize("ndim", [2, 3])
def test_attention_probe_is_trainable_on_frozen_backbone(ndim):
    B, F, C, P, E, Fp = 8, 10, 3, 4, 5, 3
    model = _TokenModel2D(F, P, E) if ndim == 2 else _TokenModel3D(F, C, P, E)
    dummy = {"x": torch.randn(B, F)}
    wrapped = modules.DownstreamWrapper(
        aggregation=None, probe_config="attention", layers_to_unfreeze=[""]
    ).build(model, dummy, Fp)
    probe_params = list(wrapped.probe.parameters())
    assert not any(p.requires_grad for p in wrapped.wrapped_model.parameters())
    assert probe_params and all(p.requires_grad for p in probe_params)
    assert wrapped(**dummy).shape == (B, Fp)


@pytest.mark.parametrize(
    "pool",
    [modules.Mean(dim=(1, 2)), modules.AttentivePool(emb_dim=8, num_heads=2)],
    ids=["mean", "attentive"],
)
def test_pooling_skips_all_zero_tokens(pool):
    tokens = torch.randn(2, 3, 4, 8)  # (B, n_chans, n_patches, emb)
    padded = torch.cat([tokens, torch.zeros(2, 2, 4, 8)], dim=1)  # 2 padded channels
    with torch.no_grad():
        torch.testing.assert_close(pool(padded), pool(tokens))
        assert pool(torch.zeros(1, 2, 4, 8)).isfinite().all()


class LinearOutDict(nn.Module):
    """Linear layer returning ``{"key1": Wx, "key2": 2 * Wx}`` to test key routing."""

    def __init__(self, n_inputs: int, n_outputs: int):
        super().__init__()
        self.linear = nn.Linear(n_inputs, n_outputs)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.linear(x)
        return {"key1": out, "key2": out * 2}


def test_downstream_wrapper_routes_selected_dict_key():
    B, F, n_outputs = 8, 10, 4
    inner = LinearOutDict(F, n_outputs)
    dummy_batch = {"x": torch.randn(B, F)}

    out_key1 = modules.DownstreamWrapper(
        model_output_key="key1", aggregation="flatten", probe_config=None
    ).build(inner, dummy_batch, n_outputs)(**dummy_batch)
    out_key2 = modules.DownstreamWrapper(
        model_output_key="key2", aggregation="flatten", probe_config=None
    ).build(inner, dummy_batch, n_outputs)(**dummy_batch)

    assert out_key1.shape == (B, n_outputs)
    assert torch.allclose(out_key2, 2 * out_key1), "routed by shape, not by key"


@pytest.mark.parametrize("adapter, after", [(False, False), (True, False), (True, True)])
def test_downstream_wrapper_preprocessor(adapter: bool, after: bool):
    B, C_in, T, C_target = 4, 8, 100, 3
    dummy_batch = {"input": 1000.0 * torch.randn(B, C_in, T)}
    wrapped = modules.DownstreamWrapper(
        on_the_fly_preprocessor=OnTheFlyPreprocessor(
            scaler="StandardScaler", scale_dim=-1
        ),
        channel_adapter_config=(
            modules.ChannelProjection(n_target_channels=C_target) if adapter else None
        ),
        preprocess_after_adapter=after,
        aggregation=None,
        probe_config=None,
    ).build(nn.Identity(), dummy_batch, T)
    std = wrapped(**dummy_batch).std(dim=-1)
    assert torch.allclose(std, torch.ones_like(std)) == (after or not adapter)


def test_downstream_wrapper_with_channel_merger():
    B, C_in, T, C_virtual = 4, 32, 200, 8
    channel_positions = torch.rand(B, C_in, 3)
    subject_ids = torch.zeros(B, dtype=torch.long)
    raw_input = torch.randn(B, C_in, T)
    dummy_batch = {
        "input": raw_input.clone(),
        "channel_positions": channel_positions,
        "subject_ids": subject_ids,
    }

    wrapped = modules.DownstreamWrapper(
        channel_adapter_config=ChannelMerger(
            n_virtual_channels=C_virtual,
            fourier_emb_config=FourierEmb(n_dims=3),
        ),
        aggregation="flatten",
        probe_config=None,
    ).build(nn.Identity(), dummy_batch, C_virtual * T)
    assert wrapped.channel_adapter is not None
    assert wrapped._adapter_needs_positions

    out = wrapped(
        input=raw_input.clone(),
        channel_positions=channel_positions,
        subject_ids=subject_ids,
    )
    assert out.shape == (B, C_virtual * T)
    out_other = wrapped(
        input=raw_input.clone(),
        channel_positions=torch.rand(B, C_in, 3),
        subject_ids=subject_ids,
    )
    assert not torch.allclose(out, out_other), "the merger ignores channel positions"


def test_downstream_wrapper_corrects_each_session() -> None:
    B, C, T = 4, 6, 10
    x, sessions = torch.randn(B, C, T), torch.tensor([0, 1, 0, 1])
    batch = {"input": x, "subject_ids": torch.zeros(B, dtype=torch.long)}
    batch["session_ids"] = sessions
    adapter = SubjectSessionLayers(n_subjects=1, n_sessions=2, n_output_channels=5)
    wrapped = modules.DownstreamWrapper(
        channel_adapter_config=adapter, aggregation=None, probe_config=None
    ).build(nn.Identity(), batch, T)
    layer = wrapped.channel_adapter
    assert isinstance(layer, SubjectSessionLayersModel) and wrapped._adapter_needs_subject
    with torch.no_grad():
        layer.session_weights[1] += 1.0
    out, alone = (
        wrapped(**batch),
        SubjectLayersModel.forward(layer, x, batch["subject_ids"]),
    )
    torch.testing.assert_close(out[sessions == 0], alone[sessions == 0])
    assert not torch.allclose(out[sessions == 1], alone[sessions == 1])


@pytest.mark.parametrize(
    "adapter",
    [
        ChannelMerger(n_virtual_channels=8),
        modules.ChannelProjection(n_target_channels=8),
        SubjectSessionLayers(n_subjects=8, n_output_channels=5),
    ],
)
def test_downstream_wrapper_uid_holds_the_channel_adapter(adapter) -> None:
    # exca refuses a union of several configs without a discriminator
    wrapper = modules.DownstreamWrapper(channel_adapter_config=adapter)
    uid = ConfDict.from_model(wrapper, uid=True, exclude_defaults=True)
    assert 8 in uid["channel_adapter_config"].values()
    rebuilt = modules.DownstreamWrapper(**uid)
    assert rebuilt.channel_adapter_config == adapter


def _identity_expected(
    target: list[str],
    inputs: list[str],
    rename: dict[str, str] | None = None,
) -> torch.Tensor:
    """One-hot weight pattern the identity init should produce."""
    canon_inputs = [(rename or {}).get(n, n).upper() for n in inputs]
    target_upper = [t.upper() for t in target]
    weight = torch.zeros(len(target), len(inputs), 1)
    used_inputs: set[int] = set()
    for i, tu in enumerate(target_upper):
        for j, cn in enumerate(canon_inputs):
            if cn == tu and j not in used_inputs:
                weight[i, j, 0] = 1.0
                used_inputs.add(j)
                break
    return weight


@pytest.mark.parametrize(
    "target,inputs,rename,max_norm",
    [
        pytest.param(
            ["Fp1", "Fp2", "Cz", "O1"],
            ["Fp1", "Fp2", "Cz", "O1"],
            None,
            None,
            id="exact_match",
        ),
        pytest.param(
            ["Fp1", "Fp2", "Cz", "O1", "O2"],
            ["Cz", "Fp1", "EXTRA", "O1"],
            None,
            None,
            id="reorder_and_pad",
        ),
        pytest.param(
            ["T7", "P7", "FP2"],
            ["T3", "T5", "e9"],
            {"T3": "T7", "T5": "P7", "e9": "Fp2"},
            None,
            id="rename_and_case_insensitive",
        ),
        pytest.param(["A", "B", "C"], ["A", "B", "C"], None, 1.0, id="with_max_norm"),
    ],
)
def test_channel_projection_identity_patterns(target, inputs, rename, max_norm):
    proj = modules.ChannelProjection(
        n_target_channels=len(target),
        init="identity",
        target_channel_names=target,
        rename_mapping=rename,
        max_norm=max_norm,
    )
    conv = proj.build(n_in_channels=len(inputs), input_channel_names=inputs)

    expected = _identity_expected(target, inputs, rename)
    assert torch.allclose(conv.weight, expected)
    assert conv.bias is not None
    assert torch.allclose(conv.bias, torch.zeros_like(conv.bias))

    # A covered target row exposes its matched input; a missing target emits zeros.
    x = torch.randn(2, len(inputs), 10)
    out = conv(x)
    for i in range(len(target)):
        src = expected[i, :, 0].nonzero(as_tuple=False).squeeze(-1).tolist()
        if src:
            assert torch.allclose(out[:, i, :], x[:, src[0], :])
        else:
            assert torch.allclose(out[:, i, :], torch.zeros_like(out[:, i, :]))


def _bipolar_expected(
    target: list[str],
    inputs: list[str],
    rename: dict[str, str] | None = None,
) -> torch.Tensor:
    """+1/-1 pattern the bipolar init should *add* to the Kaiming baseline."""
    canon_inputs = [(rename or {}).get(n, n).upper() for n in inputs]
    canon_to_idx: dict[str, int] = {}
    for j, cn in enumerate(canon_inputs):
        canon_to_idx.setdefault(cn, j)
    pattern = torch.zeros(len(target), len(inputs), 1)
    for i, tname in enumerate(target):
        if "-" in tname:
            pos, neg = tname.split("-", 1)
        else:
            pos, neg = tname, None
        pos_idx = canon_to_idx.get(pos.upper())
        neg_idx = canon_to_idx.get(neg.upper()) if neg else None
        if neg is None:
            if pos_idx is not None:
                pattern[i, pos_idx, 0] = 1.0
        elif pos_idx is not None and neg_idx is not None:
            pattern[i, pos_idx, 0] = 1.0
            pattern[i, neg_idx, 0] = -1.0
        # Partial / fully-missing rows stay at 0 (additive means row = Kaiming).
    return pattern


@pytest.mark.parametrize(
    "target,inputs,rename",
    [
        pytest.param(
            ["FP1-F7", "F7-T7", "C3-A2"],
            ["Fp1", "F7", "T7", "C3"],
            None,
            id="full_and_partial_mix",
        ),
        pytest.param(
            ["FP1-F7", "T7-P7"],
            ["Fp1", "T3", "T5"],
            {"T3": "T7", "T5": "P7"},
            id="rename",
        ),
        pytest.param(
            ["FP1-F7", "F7-T7"], ["UNK_0", "UNK_1", "UNK_2"], None, id="no_match"
        ),
        pytest.param(
            ["Fp1", "FP1-F7"], ["Fp1", "F7"], None, id="unipolar_and_bipolar_mix"
        ),
    ],
)
def test_channel_projection_bipolar_patterns(target, inputs, rename):
    # same-shape adapter, init='random', same seed: W_bipolar - W_kaiming == pattern
    kwargs: dict = dict(
        n_target_channels=len(target),
        target_channel_names=target,
        rename_mapping=rename,
        max_norm=None,
    )
    torch.manual_seed(0)
    bipolar = modules.ChannelProjection(init="bipolar", **kwargs).build(
        n_in_channels=len(inputs), input_channel_names=inputs
    )
    torch.manual_seed(0)
    kaiming = modules.ChannelProjection(init="random", **kwargs).build(
        n_in_channels=len(inputs)
    )

    expected = _bipolar_expected(target, inputs, rename)
    assert torch.allclose(bipolar.weight - kaiming.weight, expected, atol=1e-6)
    assert bipolar.bias is not None
    assert torch.allclose(bipolar.bias, torch.zeros_like(bipolar.bias))

    pattern_row_abs = expected.abs().sum(dim=(1, 2))
    msg = "rows at the Kaiming baseline stay non-zero, else BIOT's |STFT(0)| freezes them"
    for i in range(len(target)):
        if pattern_row_abs[i] == 0:
            assert bipolar.weight[i].abs().sum() > 0, msg


@pytest.mark.parametrize(
    "init,target_names",
    [("identity", ["A", "B"]), ("bipolar", ["A-B", "C-D"])],
)
def test_channel_projection_name_errors(init, target_names):
    kwargs = dict(init=init, max_norm=None, target_channel_names=target_names)
    with pytest.raises(ValueError, match="target_channel_names"):
        modules.ChannelProjection(n_target_channels=3, **kwargs)
    proj = modules.ChannelProjection(n_target_channels=len(target_names), **kwargs)
    with pytest.raises(ValueError, match="input_channel_names"):
        proj.build(n_in_channels=2)


def test_channel_projection_identity_end_to_end():
    target = ["Fp1", "Fp2", "Cz", "O1"]
    B, T = 3, 20
    raw_input = torch.randn(B, len(target), T)
    dummy_batch = {"input": raw_input.clone()}

    wrapped = modules.DownstreamWrapper(
        channel_adapter_config=modules.ChannelProjection(
            n_target_channels=len(target),
            init="identity",
            target_channel_names=target,
            max_norm=None,
        ),
        aggregation="flatten",
        probe_config=None,
    ).build(nn.Identity(), dummy_batch, len(target) * T, input_channel_names=target)
    out = wrapped(input=raw_input.clone())
    assert torch.allclose(out, raw_input.flatten(1)), (
        "identity init is not a pass-through"
    )


class _TinyAttn(nn.Module):
    """Q/K/V/O ``nn.Linear`` leaves: PEFT matches ``target_modules`` on leaf names."""

    def __init__(self, d: int = 16):
        super().__init__()
        self.to_q = nn.Linear(d, d)
        self.to_k = nn.Linear(d, d)
        self.to_v = nn.Linear(d, d)
        self.to_out = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_out(self.to_q(x) + self.to_k(x) + self.to_v(x))


_QKVO = ["to_q", "to_k", "to_v", "to_out"]


def _lora_wrapper(
    *, targets, r=4, target_modules=None, aggregation="mean"
) -> modules.DownstreamWrapper:
    """A frozen-backbone LoRA wrapper; only the target lists vary between tests."""
    return modules.DownstreamWrapper(
        layers_to_unfreeze=[""],
        aggregation=aggregation,
        probe_config="linear",
        lora_config=modules.LoraConfig(
            r=r, lora_alpha=2 * r, lora_dropout=0.0, target_modules=target_modules
        ),
        lora_target_modules=targets,
    )


def _lora_leaf_names(wrapped) -> set[str]:
    """Leaf-module names that received a LoRA adapter."""
    parents = {
        name.split(".lora_")[0]
        for name, _ in wrapped.wrapped_model.named_parameters()
        if "lora_A" in name or "lora_B" in name
    }
    return {p.rsplit(".", 1)[-1] for p in parents}


def _lora_params(wrapped) -> dict[str, torch.nn.Parameter]:
    return {
        n: p
        for n, p in wrapped.wrapped_model.named_parameters()
        if "lora_A" in n or "lora_B" in n
    }


def test_downstream_wrapper_lora_wraps_freezes_and_trains():
    B, d, n_out = 2, 16, 3
    dummy_batch = {"x": torch.randn(B, 5, d)}
    wrapped = _lora_wrapper(targets=_QKVO).build(_TinyAttn(d=d), dummy_batch, n_out)

    assert _lora_leaf_names(wrapped) == set(_QKVO)
    # inside wrapped_model only the adapters train; the probe sits outside
    inner_trainable = {
        n for n, p in wrapped.wrapped_model.named_parameters() if p.requires_grad
    }
    assert inner_trainable and all(
        ("lora_A" in n or "lora_B" in n) for n in inner_trainable
    )
    assert any(p.requires_grad for p in wrapped.probe.parameters())

    # 4 Linears of 16->16: per module 16r (A) + 16r (B); total 128r, so r reaches peft
    assert sum(p.numel() for p in _lora_params(wrapped).values()) == 128 * 4
    doubled = _lora_wrapper(targets=_QKVO, r=8).build(_TinyAttn(d=d), dummy_batch, n_out)
    assert sum(p.numel() for p in _lora_params(doubled).values()) == 128 * 8

    out = wrapped(**dummy_batch)
    assert out.shape == (B, n_out)

    # lora_B is zero-init, so a non-zero grad proves it is wired into autograd
    out.pow(2).mean().backward()
    grads = {n: p.grad for n, p in _lora_params(wrapped).items()}
    assert grads and all(g is not None for g in grads.values())
    assert all(g.abs().sum() > 0 for n, g in grads.items() if "lora_B" in n)


class _QkvProjAttn(nn.Module):
    """Attention with ``qkv`` + ``proj`` linear leaves (the LoRA targets)."""

    def __init__(self, d: int):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1]
        return self.proj(self.qkv(x)[..., :d])


class _AttnWithDecoyProj(nn.Module):
    """``attn.qkv``/``attn.proj`` beside decoy ``proj`` leaves, as in EEGPT."""

    def __init__(self, d: int = 16):
        super().__init__()
        self.attn = _QkvProjAttn(d)
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(1, 1, 1)
        self.tokenizer = nn.Module()
        self.tokenizer.proj = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attn(x)


def test_downstream_wrapper_lora_target_module_resolution():
    dummy_batch = {"x": torch.randn(2, 5, 16)}

    with pytest.raises(ValueError, match="LoRA requires target_modules"):
        _lora_wrapper(targets=None).build(_TinyAttn(), dummy_batch, 3)

    override = _lora_wrapper(targets=_QKVO, target_modules=["to_q"])
    names = _lora_leaf_names(override.build(_TinyAttn(), dummy_batch, 3))
    assert names == {"to_q"}, (
        "the explicit lora_config subset must win over the YAML list"
    )
    dotted = _lora_wrapper(targets=["qkv", "attn.proj"])
    wrapped = dotted.build(_AttnWithDecoyProj(), dummy_batch, 3)
    lora = {n.split(".lora_")[0] for n, _ in _lora_params(wrapped).items()}
    assert {".".join(name.split(".")[-2:]) for name in lora} == {"attn.qkv", "attn.proj"}


def test_cbramod_yaml_probes_the_encoder_not_proj_out():
    config = load_model_config("cbramod")
    wrapper_config = config["downstream_model_wrapper"]
    torch.manual_seed(0)
    backbone = CBraMod(n_chans=4, n_times=400, n_outputs=2, return_encoder_output=True)
    batch = {"x": torch.randn(2, 4, 400)}
    wrapped = modules.DownstreamWrapper(
        probe_layer=wrapper_config["probe_layer"],
        aggregation=wrapper_config["aggregation"],
    ).build(backbone, batch, 2)
    reference = copy.deepcopy(backbone)
    reference.proj_out = nn.Identity()
    wrapped.eval()
    reference.eval()
    wrapped.probe = nn.Identity()  # what the probe reads
    with torch.no_grad():
        embedding = wrapped(**batch)
        features = reference(**batch)  # (batch, channels, patches, emb)
    msg = "the encoder output, as CBraMod fine-tunes (proj_out=Identity)"
    torch.testing.assert_close(embedding, features.mean(dim=(1, 2)), msg=msg)


@pytest.mark.parametrize(
    "model_name, model, n_chans, n_times",
    [
        (
            "bendr",
            functools.partial(
                BENDR,
                encoder_h=32,
                contextualizer_hidden=64,
                transformer_layers=1,
                transformer_heads=2,
            ),
            4,
            1024,
        ),
        ("cbramod", functools.partial(CBraMod, return_encoder_output=True), 4, 400),
        ("labram", Labram, 128, 200),
    ],
)
def test_downstream_wrapper_lora_yaml_targets_reach_eval_output(
    model_name, model, n_chans, n_times
):
    config = load_model_config(model_name)
    targets = config["downstream_model_wrapper"]["lora_target_modules"]
    torch.manual_seed(0)
    batch = {"x": torch.randn(2, n_chans, n_times)}
    backbone = model(n_chans=n_chans, n_times=n_times, n_outputs=2)
    wrapper = _lora_wrapper(targets=targets, aggregation="flatten")
    wrapped = wrapper.build(backbone, batch, 3)

    wrapped(**batch).sum().backward()
    lora_b = {n: p for n, p in _lora_params(wrapped).items() if ".lora_B" in n}
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in lora_b.values())
    base = [p for n, p in wrapped.wrapped_model.named_parameters() if "lora_" not in n]
    assert all(p.grad is None for p in base)
    layers = [m for n, m in wrapped.named_modules() if n.endswith(".base_layer")]
    assert layers and not any(nn.utils.parametrize.is_parametrized(m) for m in layers)

    wrapped.eval()
    with torch.no_grad():
        ref = wrapped(**batch)
        for target in targets:
            target_b = [p for n, p in lora_b.items() if f"{target}.lora_B" in n]
            assert target_b, target
            for p in target_b:
                p.add_(torch.randn_like(p))
            out = wrapped(**batch)
            assert not torch.allclose(out, ref), f"LoRA on {target} is inert"
            ref = out
    assert torch.backends.mha.get_fastpath_enabled(), "fast path must stay on globally"


def test_downstream_wrapper_labram_qkv_lora_applied_once():
    # at the attention output: layer scale shrinks the gap at the model output
    torch.manual_seed(0)
    batch = {"x": torch.randn(2, 128, 200)}
    backbone = Labram(n_chans=128, n_times=200, n_outputs=2)
    wrapped = _lora_wrapper(targets=["qkv"], aggregation="flatten").build(
        backbone, batch, 3
    )
    attn = next(m for m in wrapped.wrapped_model.modules() if hasattr(m, "q_bias"))
    outs: list[torch.Tensor] = []
    attn.register_forward_hook(lambda m, args, out: outs.append(out))
    wrapped.eval()
    with torch.no_grad():
        for n, p in _lora_params(wrapped).items():
            if ".lora_B" in n:
                p.copy_(torch.randn_like(p))
        wrapped(**batch)
        wrapped.wrapped_model.merge_adapter()
        wrapped(**batch)
    unmerged, merged = outs
    torch.testing.assert_close(unmerged, merged, msg="LoRA delta not applied once")


class _MhaAttn(nn.Module):
    """Whole ``nn.MultiheadAttention`` as the LoRA target, called as a module."""

    def __init__(self, d: int):
        super().__init__()
        self.mha = nn.MultiheadAttention(d, num_heads=2, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mha(x, x, x, need_weights=False)[0]


class _BypassMhaAttn(_MhaAttn):
    """Reads the MHA's weights without calling it, as CodeBrain on CPU."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1]
        value = F.linear(x, self.mha.in_proj_weight, self.mha.in_proj_bias)
        return self.mha.out_proj(value[..., 2 * d :])


class _ScanningMhaAttn(_MhaAttn):
    """Scans its parameters mid-forward, as braindecode's pretrained CBraMod."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lazy = nn.parameter.UninitializedParameter
        if any(isinstance(p, lazy) for p in self.parameters()):
            raise ValueError("lazy parameters")
        return super().forward(x)


@pytest.mark.parametrize("attn_cls", [_MhaAttn, _BypassMhaAttn, _ScanningMhaAttn])
def test_mha_lora_delta_applied_once(attn_cls):
    from peft.tuners.lora.layer import MultiheadAttention as LoraMultiheadAttention

    torch.manual_seed(0)
    batch = {"x": torch.randn(2, 5, 16)}
    reference = attn_cls(16)
    wrapped = _lora_wrapper(targets=["mha"], aggregation="flatten").build(
        copy.deepcopy(reference), batch, 3
    )
    lora: tp.Any = next(
        m for m in wrapped.modules() if isinstance(m, LoraMultiheadAttention)
    )
    out_proj: tp.Any = lora.base_layer.out_proj
    with torch.no_grad():
        for layer in (lora, out_proj):
            nn.init.normal_(layer.lora_B["default"].weight)
        reference.mha.in_proj_weight.add_(lora.get_delta_weight("default"))
        reference.mha.out_proj.weight.add_(out_proj.get_delta_weight("default"))
    root: tp.Any = wrapped.wrapped_model
    outs: list[torch.Tensor] = []
    root.base_model.model.register_forward_hook(lambda m, a, out: outs.append(out))
    for training in (False, True):
        wrapped.train(training)
        reference.train(training)
        with torch.no_grad():
            wrapped(**batch)
            out, expected = outs.pop(), reference(**batch)
            torch.testing.assert_close(
                out, expected, msg="the MHA must see W + delta once"
            )
    wrapped(**batch).pow(2).mean().backward()
    lora_params = _lora_params(wrapped)
    assert lora_params
    grads = [p.grad for p in lora_params.values()]
    assert all(g is not None and g.abs().sum() > 0 for g in grads), (
        "an adapter does not train"
    )
