# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from math import sqrt
from pathlib import Path

import pytest
import torch
from torch import nn
from torchvision.ops import MLP

from neuralset.extractors import ChannelPositions, ChannelType, MegChannelFeatures

from . import common


@pytest.fixture
def fake_meg() -> torch.Tensor:
    batch_size = 4
    n_channels = 8
    n_times = 120
    meg = torch.randn(batch_size, n_channels, n_times)
    return meg


def test_invalid_pos_value_matches_neuralset() -> None:
    assert common.INVALID_POS_VALUE == ChannelPositions.INVALID_VALUE


@pytest.mark.parametrize("init_id", [False, True])
@pytest.mark.parametrize("out_channels", [8, 9])
@pytest.mark.parametrize("mode", ["gather", "for_loop"])
def test_subject_layers(
    fake_meg: torch.Tensor,
    init_id: bool,
    out_channels: int,
    mode: tp.Literal["gather", "for_loop"],
) -> None:
    batch_size, in_channels, n_times = fake_meg.shape
    n_subjects = 4
    subjects = torch.arange(0, batch_size) % n_subjects

    if init_id and in_channels != out_channels:
        with pytest.raises(ValueError):
            layer = common.SubjectLayersModel(
                in_channels,
                out_channels,
                init_id=init_id,
                mode=mode,
                n_subjects=n_subjects,
            )
    else:
        layer = common.SubjectLayersModel(
            in_channels, out_channels, init_id=init_id, mode=mode, n_subjects=n_subjects
        )
        out = layer(fake_meg, subjects)
        assert out.shape == (batch_size, out_channels, n_times)
        out = layer(fake_meg.mean(dim=2), subjects)
        assert out.shape == (batch_size, out_channels)


@pytest.mark.parametrize("mode", ["gather", "for_loop"])
def test_subject_layers_narrow_input_matches_zero_padded(
    fake_meg: torch.Tensor, mode: tp.Literal["gather", "for_loop"]
) -> None:
    batch_size, in_channels, _ = fake_meg.shape
    layer = common.SubjectLayersModel(in_channels, 3, n_subjects=batch_size, mode=mode)
    subjects = torch.arange(batch_size)
    narrow = fake_meg[:, :5]
    padded = nn.functional.pad(narrow, (0, 0, 0, in_channels - 5))
    torch.testing.assert_close(layer(narrow, subjects), layer(padded, subjects))
    with pytest.raises(ValueError, match="at most 8"):
        layer(torch.randn(batch_size, in_channels + 1, 10), subjects)


def test_subject_layers_invalid_subject(fake_meg: torch.Tensor) -> None:
    batch_size, in_channels, _ = fake_meg.shape
    n_subjects = 1
    layer = common.SubjectLayersModel(
        in_channels, 2, n_subjects=n_subjects, init_id=False
    )

    subjects = torch.ones(batch_size)
    with pytest.raises(ValueError):
        layer(fake_meg, subjects)


@pytest.mark.parametrize("bias", [False, True])
def test_subject_layers_average_and_bias(fake_meg: torch.Tensor, bias: bool) -> None:
    batch_size, in_channels, n_times = fake_meg.shape
    n_subjects = 4
    layer = common.SubjectLayersModel(
        in_channels,
        2,
        n_subjects=n_subjects,
        init_id=False,
        subject_dropout=0.5,
        average_subjects=True,
        bias=bias,
    )

    subjects = torch.zeros(batch_size, dtype=torch.long)
    layer.eval()
    out = layer(fake_meg, subjects)
    assert out.shape == (batch_size, 2, n_times)


@pytest.mark.parametrize("mode", ["gather", "for_loop"])
def test_subject_layers_dropout(
    fake_meg: torch.Tensor, mode: tp.Literal["gather", "for_loop"]
) -> None:
    batch_size, in_channels, n_times = fake_meg.shape
    n_subjects = 4
    layer = common.SubjectLayersModel(
        in_channels,
        2,
        n_subjects=n_subjects,
        init_id=False,
        subject_dropout=0.5,
        mode=mode,
    )

    subjects = torch.arange(batch_size) % n_subjects
    layer.train()
    out = layer(fake_meg, subjects)
    assert out.shape == (batch_size, 2, n_times)
    assert layer.weights.shape[0] == n_subjects + 1


@pytest.mark.parametrize(
    "config_cls", [common.SubjectLayers, common.LowRankSubjectLayers]
)
def test_subject_layers_take_their_output_channels_once(config_cls) -> None:
    x, subjects = torch.randn(2, 6, 10), torch.tensor([0, 1])
    assert config_cls(n_output_channels=5).build(6)(x, subjects).shape == (2, 5, 10)
    assert config_cls().build(6, 5)(x, subjects).shape == (2, 5, 10)
    for config, args in ((config_cls(), (6,)), (config_cls(n_output_channels=5), (6, 4))):
        with pytest.raises(ValueError, match="either as n_output_channels or to build"):
            config.build(*args)


@pytest.mark.parametrize("shared_rank", [None, 3])
@pytest.mark.parametrize("mode", ["gather", "for_loop"])
@pytest.mark.parametrize("average_subjects", [False, True])
def test_low_rank_subject_layers_match_dense(
    fake_meg: torch.Tensor,
    shared_rank: int | None,
    mode: tp.Literal["gather", "for_loop"],
    average_subjects: bool,
) -> None:
    batch_size, in_channels, _ = fake_meg.shape
    kwargs: dict[str, tp.Any] = dict(
        n_subjects=4, subject_dropout=0.5, average_subjects=average_subjects, mode=mode
    )
    config = common.LowRankSubjectLayers(
        shared_rank=shared_rank, subject_rank=2, **kwargs
    )
    layer = config.build(in_channels, 5).eval()
    assert isinstance(layer, common.LowRankSubjectLayersModel)
    dense = common.SubjectLayersModel(in_channels, 5, **kwargs).eval()
    assert layer.subject_layers.bias is not None and dense.bias is not None
    nn.init.normal_(layer.subject_layers.weights)
    nn.init.normal_(layer.subject_layers.bias)
    shared = (
        layer.shared_in
        if layer.shared_out is None
        else layer.shared_in @ layer.shared_out
    )
    dense.weights.data = (
        shared + layer.subject_in @ layer.subject_layers.weights
    ).detach()
    dense.bias.data = layer.subject_layers.bias.data
    subjects = torch.arange(batch_size) % 4
    for x in [fake_meg, fake_meg[:, :5], fake_meg.mean(dim=2)]:
        torch.testing.assert_close(layer(x, subjects), dense(x, subjects))
    with pytest.raises(ValueError, match="init_id"):
        common.LowRankSubjectLayers(init_id=True)


def test_subject_session_layers_start_as_subject_layers(fake_meg: torch.Tensor) -> None:
    in_channels = fake_meg.shape[1]
    torch.manual_seed(0)
    plain = common.SubjectLayers(n_subjects=3).build(in_channels, 5)
    after_plain = torch.rand(1)
    torch.manual_seed(0)
    layer = common.SubjectSessionLayers(n_subjects=3, n_sessions=4).build(in_channels, 5)
    assert isinstance(layer, common.SubjectSessionLayersModel)
    assert torch.equal(torch.rand(1), after_plain)  # its corrections draw nothing
    subjects, sessions = torch.arange(4) % 3, torch.arange(4)
    for x in [fake_meg, fake_meg[:, :5], fake_meg.mean(dim=2)]:
        torch.testing.assert_close(layer(x, subjects, sessions), plain(x, subjects))


def test_subject_session_layers_correct_the_sessions_trained_on(
    fake_meg: torch.Tensor,
) -> None:
    # sessions 0 and 1 in training, 2 never: it reads its subject's layer alone
    layer = common.SubjectSessionLayers(n_subjects=2, n_sessions=3).build(8, 5)
    assert isinstance(layer, common.SubjectSessionLayersModel)
    assert layer.session_bias is not None
    subjects, seen = torch.arange(4) % 2, torch.tensor([0, 1, 1, 0])
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.1, weight_decay=0.1)
    for _ in range(2):
        optimizer.zero_grad()
        layer(fake_meg, subjects, seen).square().sum().backward()
        for grad in (layer.session_weights.grad, layer.session_bias.grad):
            assert grad is not None
            assert grad.flatten(1).any(1).tolist() == [True, True, False]
        optimizer.step()
    unseen = torch.full_like(subjects, 2)
    for x in [fake_meg, fake_meg[:, :5]]:
        alone = common.SubjectLayersModel.forward(layer, x, subjects)
        assert torch.equal(layer(x, subjects, unseen), alone)
        assert not torch.allclose(layer(x, subjects, seen), alone)
    with pytest.raises(ValueError, match="3 session corrections, got session ids 3 to 3"):
        layer(fake_meg, subjects, unseen + 1)


def test_fourier_emb() -> None:
    D = 288
    emb = common.FourierEmb(
        n_freqs=None,
        total_dim=D,
        margin=0.1,
    ).build()
    assert isinstance(emb, common.FourierEmbModel)

    B, C = 8, 16
    positions = torch.zeros((B, C, 2))
    out = emb(positions)
    assert out.shape == (B, C, D)

    # Avoid previous bug where positions were modified in-place in FourierEmb
    assert positions.shape == (B, C, 2)
    assert (positions == 0.0).all()


@pytest.mark.parametrize("n_dims", [1, 2, 3, 4])
def test_fourier_emb_n_dims(n_dims: int) -> None:
    n_freqs = 12
    emb = common.FourierEmb(
        n_freqs=n_freqs,
        total_dim=None,
        n_dims=n_dims,
        margin=0.2,
    ).build()
    assert isinstance(emb, common.FourierEmbModel)

    B, C = 8, 16
    positions = torch.rand((B, C, n_dims))
    out = emb(positions)
    assert out.shape == (B, C, (n_freqs**n_dims) * 2)


@pytest.mark.parametrize(
    "dropout,usage_penalty,per_subject,n_pos_dims",
    [[0.0, 0.0, False, 2], [0.5, 0.5, True, 3]],
)
def test_channel_merger_shape(fake_meg, dropout, usage_penalty, per_subject, n_pos_dims):
    n_virtual_channels = 8
    pos_dim = (12**n_pos_dims) * 2

    batch_size, n_in_channels, n_times = fake_meg.shape
    positions = torch.rand(batch_size, n_in_channels, n_pos_dims)
    subject_ids = torch.arange(batch_size)

    merger = common.ChannelMerger(
        n_virtual_channels=n_virtual_channels,
        fourier_emb_config=common.FourierEmb(
            n_freqs=None,
            total_dim=pos_dim,
            n_dims=n_pos_dims,
        ),
        dropout=dropout,
        usage_penalty=usage_penalty,
        subject_layer=common.SubjectLayers(n_subjects=10, bias=False)
        if per_subject
        else None,
    ).build()
    assert isinstance(merger, common.ChannelMergerModel)

    out = merger(fake_meg, subject_ids, positions)
    assert out.shape == (batch_size, n_virtual_channels, n_times)


@pytest.mark.parametrize("n_pos_dims", [1, 2, 3])
def test_channel_merger_bipolar(fake_meg, n_pos_dims):
    n_virtual_channels = 10
    pos_dim = (12**n_pos_dims) * 2

    batch_size, n_in_channels, n_times = fake_meg.shape
    positions = torch.rand(batch_size, n_in_channels, n_pos_dims * 2)
    subject_ids = torch.arange(batch_size)

    merger = common.ChannelMerger(
        n_virtual_channels=n_virtual_channels,
        fourier_emb_config=common.FourierEmb(
            n_freqs=None,
            total_dim=pos_dim,
            n_dims=n_pos_dims,
        ),
        dropout=0.0,
        usage_penalty=0.0,
        embed_ref=True,
    ).build()
    assert isinstance(merger, common.ChannelMergerModel)

    out = merger(fake_meg, subject_ids, positions)
    assert out.shape == (batch_size, n_virtual_channels, n_times)


@pytest.mark.parametrize("n_pos_dims", [2, 3])
@pytest.mark.parametrize("embed_ref", [True, False])
@pytest.mark.parametrize("dropout_around_channel", [True, False])
def test_channel_merger_dropout(
    fake_meg,
    n_pos_dims: int,
    embed_ref: bool,
    dropout_around_channel: bool,
) -> None:
    n_virtual_channels = 10
    pos_dim = (12**n_pos_dims) * 2

    batch_size, n_in_channels, _ = fake_meg.shape
    positions = torch.rand(
        batch_size, n_in_channels, n_pos_dims * 2 if embed_ref else n_pos_dims
    )
    subject_ids = torch.arange(batch_size)

    merger = common.ChannelMerger(
        n_virtual_channels=n_virtual_channels,
        fourier_emb_config=common.FourierEmb(
            n_freqs=None,
            total_dim=pos_dim,
            n_dims=n_pos_dims,
        ),
        dropout=sqrt(n_pos_dims),  # To make sure we drop everything in [0, 1] ^ D
        dropout_around_channel=dropout_around_channel,
        embed_ref=embed_ref,
    ).build()

    weights = merger._get_weights(subject_ids, positions, positions.device)
    assert weights.shape == (batch_size, n_virtual_channels, n_in_channels)
    assert (weights == 0.0).all()


@pytest.mark.parametrize("unmerge", [False, True])
def test_channel_merger_select_first_if_positions_equal(unmerge: bool) -> None:
    n_virtual_channels, n_channels = 4, 6
    positions = torch.rand(3, n_channels, 2)
    positions[1] = 0.0
    positions[2] = 0.5
    positions[2, [0, 2]] = common.INVALID_POS_VALUE
    merger = common.ChannelMerger(
        n_virtual_channels=n_virtual_channels,
        unmerge=unmerge,
        select_first_if_positions_equal=True,
    ).build()
    weights = merger._get_weights(torch.arange(3), positions, positions.device)
    if unmerge:
        weights = weights.transpose(1, 2)
    select_first = torch.eye(n_virtual_channels, n_channels)
    assert not torch.equal(weights[0], select_first)
    assert torch.equal(weights[1], select_first)
    expected = torch.zeros(n_virtual_channels, n_channels)
    expected[[0, 1, 2, 3], [1, 3, 4, 5]] = 1.0  # channels 0 and 2 are invalid
    assert torch.equal(weights[2], expected)

    if not unmerge:  # dropout is not implemented for unmerge
        merger.dropout, merger.dropout_around_channel = 0.1, True
        weights = merger._get_weights(torch.arange(1), positions[1:2], positions.device)
        assert (weights == 0.0).all(), "dropout around the channel bans all channels"


def test_channel_unmerger_shape(fake_meg):
    chout = 12
    pos_dim = 288

    batch_size, n_virtual_channels, n_times = fake_meg.shape
    positions = torch.randn(batch_size, chout, 2)
    subject_ids = torch.arange(batch_size)

    merger = common.ChannelMerger(
        n_virtual_channels=n_virtual_channels,
        fourier_emb_config=common.FourierEmb(
            n_freqs=None,
            total_dim=pos_dim,
        ),
        unmerge=True,
    ).build()
    assert isinstance(merger, common.ChannelMergerModel)

    out = merger(fake_meg, subject_ids, positions)
    assert out.shape == (batch_size, chout, n_times)


@pytest.mark.parametrize("unmerge", [False, True])
def test_channel_merger_subject_layer(fake_meg: torch.Tensor, unmerge: bool) -> None:
    batch_size, n_virtual_channels, _ = fake_meg.shape
    positions = torch.rand(batch_size, n_virtual_channels, 2)
    positions[:, -2:] = common.INVALID_POS_VALUE
    subject_ids = torch.zeros(batch_size, dtype=torch.long)
    merger = common.ChannelMerger(
        n_virtual_channels=n_virtual_channels,
        unmerge=unmerge,
        subject_layer=common.SubjectLayers(n_subjects=3, bias=False, subject_dropout=1.0),
    ).build()
    layer = merger.subject_layer
    assert isinstance(layer, common.SubjectLayersModel)
    training = merger(fake_meg, subject_ids, positions)
    merger.eval()
    shared = merger(fake_meg, subject_ids + 3, positions)
    torch.testing.assert_close(training, shared)
    assert not torch.allclose(merger(fake_meg, subject_ids, positions), shared)
    layer.average_subjects = True
    torch.testing.assert_close(merger(fake_meg, subject_ids, positions), shared)
    if unmerge:
        assert not training[:, -2:].any(), "padded channels must output 0"
    training.sum().backward()
    assert layer.weights.grad is not None and layer.weights.grad.isfinite().all()


def test_channel_unmerger_invalid_channels_have_finite_grads(fake_meg) -> None:
    batch_size, n_virtual_channels, _ = fake_meg.shape
    positions = torch.rand(batch_size, 12, 2)
    positions[:, -3:] = common.INVALID_POS_VALUE
    merger = common.ChannelMerger(
        n_virtual_channels=n_virtual_channels, unmerge=True
    ).build()
    out = merger(fake_meg, torch.arange(batch_size), positions)
    out.sum().backward()
    assert not out[:, -3:].any(), "padded channels must output 0"
    assert merger.heads is not None
    assert merger.heads.grad is not None and merger.heads.grad.isfinite().all()


@pytest.mark.parametrize("affine", [True, False])
def test_norm_denorm_scaler(affine: bool) -> None:
    n_feats = 10
    x1 = torch.rand(100, n_feats)
    x2 = torch.rand(20, n_feats)
    scaler = common.NormDenormScaler(x1, affine=affine)

    out = scaler(x2)

    if affine:
        assert torch.allclose(out.mean(dim=0), x1.mean(dim=0))
        assert torch.allclose(out.std(dim=0, correction=0), x1.std(dim=0, correction=0))
        assert torch.allclose(out.mean(dim=0), scaler.scaler.bias)
        assert torch.allclose(out.std(dim=0, correction=0), scaler.scaler.weight)
    else:
        torch.allclose(out.mean(dim=0), torch.zeros(n_feats))
        torch.allclose(out.mean(dim=0), torch.ones(n_feats))


@pytest.mark.skip(reason="TODO")
def test_bahdanau_attention():
    raise NotImplementedError


def test_unit_norm() -> None:
    x = torch.rand(10, 16)
    norm = common.UnitNorm()
    y = norm(x)
    assert torch.allclose(y.norm(dim=-1), torch.tensor(1.0))


@pytest.mark.parametrize("n_layers", [1, 3, 0])
@pytest.mark.parametrize("hidden_size", [2, 4])
@pytest.mark.parametrize("norm_kind", [None, "layer", "batch", "instance", "unit"])
@pytest.mark.parametrize("nonlin_kind", [None, "gelu", "relu", "elu", "prelu"])
@pytest.mark.parametrize("dropout", [0.0, 0.5])
def test_mlp(n_layers, hidden_size, norm_kind, nonlin_kind, dropout) -> None:
    batch_size = 32
    input_size = 8
    output_size = 16
    x = torch.rand(batch_size, input_size)

    mlp = common.Mlp(
        hidden_sizes=[hidden_size] * n_layers,
        norm_layer=norm_kind,
        activation_layer=nonlin_kind,
        dropout=dropout,
    ).build(
        input_size,
        output_size,
    )

    if n_layers == 0:
        assert isinstance(mlp, nn.Linear)
    else:
        assert isinstance(mlp, MLP)
    out = mlp(x)
    assert out.shape == (batch_size, output_size)


@pytest.mark.parametrize("output_size", [None, 2])
def test_mlp_input_output_sizes(output_size) -> None:
    batch_size = 32
    input_size = 8
    hidden_size = 16
    x = torch.rand(batch_size, input_size)

    mlp = common.Mlp(
        input_size=input_size,
        hidden_sizes=[hidden_size] * 3,
    ).build(
        output_size=output_size,
    )

    out = mlp(x)
    assert out.shape == (batch_size, hidden_size if output_size is None else output_size)


@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("keepdim", [True, False])
def test_mean(dim: int, keepdim: bool) -> None:
    x = torch.rand((10, 9, 8))
    mean_layer = common.Mean(dim=dim, keepdim=keepdim)
    out = mean_layer(x)
    assert torch.allclose(out, x.mean(dim=dim, keepdim=keepdim))


@pytest.mark.parametrize("use_default_config", [True, False])
def test_temporal_downsampling(use_default_config: bool) -> None:
    batch_size, n_times, dim = 8, 64, 32
    x = torch.rand((batch_size, 1, n_times, dim))

    config_kwargs = {}
    if not use_default_config:
        config_kwargs = dict(
            kernel_size=16,
            stride=16,
            layer_norm=False,
            layer_norm_affine=False,
            gelu=False,
        )

    model = common.TemporalDownsampling(**config_kwargs).build(dim=dim)  # type: ignore
    out = model(x)
    out_n_times = 1 if use_default_config else n_times // 16
    assert out.shape == (batch_size, 1, out_n_times, dim)


# -- temporal adjustment helpers ---------------------------------------------------


@pytest.mark.parametrize(
    "n_times, patch_size, expected",
    [
        (200, 200, (0, 0)),  # exact match
        (400, 200, (0, 0)),  # exact multiple
        (50, 200, (150, 0)),  # shorter than one patch -> pad
        (210, 200, (0, 10)),  # not divisible -> truncate remainder
        (1, 200, (199, 0)),  # minimal input -> pad
    ],
)
def test_compute_temporal_adjustment(
    n_times: int, patch_size: int, expected: tuple[int, int]
) -> None:
    assert common.compute_temporal_adjustment(n_times, patch_size) == expected


def test_apply_temporal_adjustment_pad() -> None:
    x = torch.ones(2, 3, 10)
    out = common.apply_temporal_adjustment(x, pad_right=5)
    assert out.shape == (2, 3, 15)
    assert (out[:, :, :10] == 1).all()
    assert (out[:, :, 10:] == 0).all()


def test_apply_temporal_adjustment_truncate() -> None:
    x = torch.ones(2, 3, 10)
    out = common.apply_temporal_adjustment(x, truncate_right=3)
    assert out.shape == (2, 3, 7)


def test_apply_temporal_adjustment_noop() -> None:
    x = torch.ones(2, 3, 10)
    out = common.apply_temporal_adjustment(x)
    assert out is x


def test_channel_merger_embed_ref_auto_pad(fake_meg: torch.Tensor) -> None:
    n_virtual_channels = 8
    n_pos_dims = 2
    pos_dim = (12**n_pos_dims) * 2

    batch_size, n_in_channels, n_times = fake_meg.shape
    # Provide positions with only n_dims columns (not 2*n_dims)
    positions = torch.rand(batch_size, n_in_channels, n_pos_dims)
    subject_ids = torch.arange(batch_size)

    merger = common.ChannelMerger(
        n_virtual_channels=n_virtual_channels,
        fourier_emb_config=common.FourierEmb(
            n_freqs=None,
            total_dim=pos_dim,
            n_dims=n_pos_dims,
        ),
        dropout=0.0,
        usage_penalty=0.0,
        embed_ref=True,
    ).build()
    assert isinstance(merger, common.ChannelMergerModel)
    assert merger.embed_ref is True

    out = merger(fake_meg, subject_ids, positions)
    assert out.shape == (batch_size, n_virtual_channels, n_times)


def test_meg_sensor_layout_matches_neuralset() -> None:
    assert common.MEG_COIL_CLASSES == MegChannelFeatures.COIL_CLASSES
    assert common.MEG_POSITION_FEATURES == MegChannelFeatures.N_FEATURES
    assert common.CHANNEL_TYPES == ChannelType.CH_TYPES
    assert common.INVALID_CHANNEL_TYPE == ChannelType.INVALID_VALUE


def test_require_names_the_extra() -> None:
    common.require("torch")
    with pytest.raises(ImportError, match=r"pip install 'neuraltrain\[brainjepa\]'"):
        common.require("not_a_package_xyz", extra="brainjepa")


def test_weights_cache_keeps_an_earlier_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert common.weights_cache("swift") == tmp_path / ".cache" / "neuraltrain" / "swift"
    (tmp_path / ".cache" / "brainai" / "swift").mkdir(parents=True)
    assert common.weights_cache("swift") == tmp_path / ".cache" / "brainai" / "swift"


@pytest.mark.parametrize("unmerge", [False, True])
def test_channel_merger_extra_features_split_colocated_channels(unmerge: bool) -> None:
    positions = torch.rand(2, 1, 3).expand(2, 3, 3)  # one location, as a Neuromag triplet
    features = torch.eye(3).expand(2, 3, 3)
    padded = torch.full((2, 1, 6), common.INVALID_POS_VALUE)
    positions = torch.cat([torch.cat([positions, features], dim=2), padded], dim=1)
    merger = common.ChannelMerger(
        n_virtual_channels=4,
        fourier_emb_config=common.FourierEmb(n_freqs=None, total_dim=128, n_dims=3),
        n_extra_features=3,
        unmerge=unmerge,
    ).build()
    x = torch.randn(2, 4, 5)
    out = merger(x, torch.zeros(2, dtype=torch.long), positions)
    assert out.shape == (2, 4, 5) and out.isfinite().all()
    if unmerge:
        assert not torch.allclose(out[:, 0], out[:, 1])
        assert not out[:, -1].any(), "padded channels must output 0"
    with pytest.raises(ValueError, match="3 extra features"):
        merger(x, torch.zeros(2, dtype=torch.long), positions[..., :5])
