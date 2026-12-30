# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import typing as tp
from collections.abc import Callable

import pytest
import torch
from torch import nn

import neuralset as ns
from neuraltrain.models.base import BaseBrainModelConfig
from neuraltrain.models.common import SubjectSessionLayers, SubjectSessionLayersModel
from neuraltrain.utils import StandardScaler

from . import baselines
from . import model_factory as _model_factory
from .data import Data
from .model_factory import build_brain_model
from .modules import ChannelProjection, DownstreamWrapper
from .pl_module import BrainModule
from .transforms import ChannelSubsetDataset


class _Passthrough(BaseBrainModelConfig):
    """Encoder-only config returning the input unchanged (for wrapper tests)."""

    def build(self, n_spatial_locations: int, n_outputs: int | None = None) -> nn.Module:
        return nn.Identity()


_RECORDED_N_OUTPUTS: list[int | None] = []


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((2, 7, 11), (7, 11)),
        ((2, 3, 4, 5, 11), (3 * 4 * 5, 11)),
    ],
)
def test_infer_neuro_shape(
    shape: tuple[int, ...],
    expected: tuple[int, int],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO", logger=_model_factory.LOGGER.name)
    assert _model_factory._infer_neuro_shape(torch.empty(shape)) == expected
    if len(shape) > 3:
        assert "input tensor remains unflattened" in caplog.text


class _RecordHeadWidth(BaseBrainModelConfig):
    """Config recording the head width the factory derives from the target."""

    def build(self, n_spatial_locations: int, n_outputs: int | None = None) -> nn.Module:
        _RECORDED_N_OUTPUTS.append(n_outputs)
        return nn.Identity()


class _NameReader(nn.Module):
    """Model reading channel identity by name, as LaBraM does."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[str] | None = None

    def forward(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor | None = None,
        ch_names: list[str] | None = None,
    ) -> torch.Tensor:
        self.seen = ch_names
        return x


class _NameReaderConfig(BaseBrainModelConfig):
    """Config building a model whose ``forward`` names ``ch_names``."""

    def build(self, n_spatial_locations: int, n_outputs: int | None = None) -> nn.Module:
        return _NameReader()


class _TypeReader(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, channel_types: torch.Tensor) -> torch.Tensor:
        self.seen = channel_types
        return x


class _TypeReaderConfig(BaseBrainModelConfig):
    def build(self, n_spatial_locations: int, n_outputs: int | None = None) -> nn.Module:
        return _TypeReader()


def test_build_brain_model_feeds_channel_features_to_a_model_that_reads_them(
    build_data: Callable[..., Data],
) -> None:
    loader = build_data(seed=0, channel_types={"name": "ChannelType"}).prepare()["train"]
    build = functools.partial(
        build_brain_model,
        brain_model_config=_TypeReaderConfig(),
        pretrained_weights_fname=None,
    )

    model, _, _, _ = build(downstream_model_wrapper=None, train_loader=loader)

    seen = tp.cast(_TypeReader, model).seen
    assert seen is not None, "the init pass ran without channel_types"
    torch.testing.assert_close(seen, next(iter(loader)).data["channel_types"][:1])

    for adapter in (
        ChannelProjection(n_target_channels=2),
        SubjectSessionLayers(n_output_channels=2),
    ):
        wrapper = DownstreamWrapper(channel_adapter_config=adapter)
        with pytest.raises(ValueError, match="adapter mixes the channels"):
            build(downstream_model_wrapper=wrapper, train_loader=loader)
    no_types = build_data(seed=0).prepare()["train"]
    with pytest.raises(ValueError, match="set data.channel_types"):
        build(downstream_model_wrapper=None, train_loader=no_types)


def test_build_brain_model_channel_names(build_data: Callable[..., Data]) -> None:
    loader = build_data(seed=0).prepare()["train"]
    neuro_extractor = loader.dataset.extractors["neuro"]  # type: ignore[attr-defined]
    ch_names = list(neuro_extractor._channels.keys())
    model, _, _, returned = build_brain_model(
        brain_model_config=_NameReaderConfig(),
        downstream_model_wrapper=None,
        pretrained_weights_fname=None,
        train_loader=loader,
    )
    assert returned == ch_names, "returned for the training loop to pass on"
    msg = "the init pass must carry the names to a model that reads them"
    assert tp.cast(_NameReader, model).seen == ch_names, msg

    wrapper = DownstreamWrapper(
        channel_adapter_config=ChannelProjection(
            n_target_channels=len(ch_names),
            init="identity",
            target_channel_names=ch_names,
            max_norm=None,
        ),
        aggregation="flatten",
    )

    model, _, _, _ = build_brain_model(
        brain_model_config=_Passthrough(),
        downstream_model_wrapper=wrapper,
        pretrained_weights_fname=None,
        train_loader=loader,
    )

    expected = torch.eye(len(ch_names)).unsqueeze(-1)
    adapter = tp.cast(nn.Conv1d, model.channel_adapter)
    assert torch.allclose(adapter.weight, expected), (
        "the dataset channel names (the adapter's input) did not reach the adapter: "
        "its identity init is not the identity"
    )


def test_build_brain_model_projects_each_window_with_its_subject_and_session_s_weights(
    build_data: Callable[..., Data], monkeypatch: pytest.MonkeyPatch
) -> None:
    neuro = {"name": "MneRaw", "event_types": "Eeg", "channel_order": "per_recording"}
    session_key = {
        "name": "LabelEncoder",
        "event_types": "Eeg",
        "event_field": "timeline",
    }
    data = build_data(seed=0, neuro=neuro, group_ids={"session_id": session_key})
    loader = data.prepare()["train"]
    batch = next(iter(loader))
    x, subjects = batch.data["neuro"], batch.data["subject_id"]
    sessions = batch.data["session_id"]
    assert len(subjects.unique()) > 1, "fixture no longer mixes subjects"
    # a recording with 2 channels more than this batch's
    n_channels = x.shape[1] + 2
    extractor = loader.dataset.extractors["neuro"]  # type: ignore[attr-defined]
    monkeypatch.setattr(type(extractor), "_max_channel_slots", lambda _: n_channels)

    adapter = SubjectSessionLayers(n_subjects=3, n_sessions=4, n_output_channels=5)
    _RECORDED_N_SPATIAL.clear()
    model, _, _, returned = build_brain_model(
        brain_model_config=_WidthRecorderConfig(),
        downstream_model_wrapper=DownstreamWrapper(channel_adapter_config=adapter),
        pretrained_weights_fname=None,
        train_loader=loader,
    )

    layer = model.channel_adapter
    assert isinstance(layer, SubjectSessionLayersModel)
    assert layer.weights.shape == (3, n_channels, 5)
    assert layer.session_weights.shape == (4, n_channels, 5)
    assert _RECORDED_N_SPATIAL == [5] and returned is None
    torch.manual_seed(0)
    with torch.no_grad():  # the corrections start at zero: some to see
        layer.session_weights.normal_()
        assert layer.session_bias is not None
        layer.session_bias.normal_()
    adapted = []
    layer.register_forward_hook(lambda *args: adapted.append(args[-1]))
    BrainModule(
        model=model,
        loss=nn.MSELoss(),
        metrics={},
        lightning_optimizer_config=tp.cast(tp.Any, None),
    ).model_forward(batch)
    subjects, sessions = subjects.flatten(), sessions.flatten()
    assert layer.bias is not None
    expected = torch.zeros_like(adapted[0])
    # as the layer: its subject's projection, then its session's correction
    for weights, bias in [
        (layer.weights[subjects], layer.bias[subjects]),
        (layer.session_weights[sessions], layer.session_bias[sessions]),
    ]:
        projected = torch.einsum("bct,bcd->bdt", x, weights[:, : x.shape[1]])
        expected = expected + projected + bias[..., None]
    torch.testing.assert_close(adapted[0], expected)


_RECORDED_N_SPATIAL: list[int] = []


class _WidthRecorderConfig(BaseBrainModelConfig):
    """Name reader recording the channel-axis width it is built for."""

    def build(self, n_spatial_locations: int, n_outputs: int | None = None) -> nn.Module:
        _RECORDED_N_SPATIAL.append(n_spatial_locations)
        return _NameReader()


def test_build_brain_model_names_the_channels_a_channel_subset_keeps(
    build_data: Callable[..., Data],
) -> None:
    subset = {"name": "ChannelSubset", "n": 4}
    positions = {"name": "ChannelPositions", "batch_transform": subset}
    loader = build_data(seed=0, channel_positions=positions).prepare()["train"]
    _RECORDED_N_SPATIAL.clear()
    model, _, _, returned = build_brain_model(
        brain_model_config=_WidthRecorderConfig(),
        downstream_model_wrapper=None,
        pretrained_weights_fname=None,
        train_loader=loader,
    )
    kept = tp.cast(ChannelSubsetDataset, loader.dataset).ch_names
    assert kept is not None and len(kept) == 4
    assert returned == kept and tp.cast(_NameReader, model).seen == kept
    assert _RECORDED_N_SPATIAL == [4]


def test_build_brain_model_sizes_head_from_dense_target_channel_axis(
    build_data: Callable[..., Data],
) -> None:
    data = build_data(seed=0, target={"name": "MneRaw", "event_types": "Eeg"})
    loader = data.prepare()["train"]
    batch = next(iter(loader))
    target = batch.data["target"]
    assert target.ndim == 3, "fixture no longer yields a dense target"

    # volumetric neuro, with as many locations and samples
    neuro = batch.data["neuro"]
    batch.data["neuro"] = neuro.reshape(
        neuro.shape[0],
        1,
        1,
        neuro.shape[1],
        neuro.shape[2],
    )

    class _SingleBatchLoader:
        def __init__(self) -> None:
            self.dataset = loader.dataset

        def __iter__(self):
            return iter([batch])

    _RECORDED_N_OUTPUTS.clear()
    model, _, _, _ = build_brain_model(
        brain_model_config=_RecordHeadWidth(),
        downstream_model_wrapper=None,
        pretrained_weights_fname=None,
        train_loader=tp.cast(tp.Any, _SingleBatchLoader()),
    )

    n_channels, n_times = target.shape[1], target.shape[2]
    assert _RECORDED_N_OUTPUTS == [n_channels], (
        f"head sized {_RECORDED_N_OUTPUTS} rather than {[n_channels]} channels "
        f"(the window is {n_times} samples long): a dense target is channel-major"
    )
    assert model(batch.data["neuro"]).shape == batch.data["neuro"].shape


_RECORDED_TARGET_BINS: list[int | None] = []


class _RecordTargetBins(BaseBrainModelConfig):
    """Config recording the target bins the factory derives from the target."""

    def build(
        self, n_spatial_locations: int, target_bins: int | None = None
    ) -> nn.Module:
        _RECORDED_TARGET_BINS.append(target_bins)
        return nn.Identity()


_BINNED_TARGET = {
    "name": "TimeAggregatedExtractor",
    "n_groups_concat": 5,
    "extractor": {"name": "MneRaw", "event_types": "Eeg"},
}


@pytest.mark.parametrize(
    ("target", "output_per_time_step", "expected"),
    [
        (None, True, None),  # the fixture's label, one per window
        (_BINNED_TARGET, True, 5),
        (_BINNED_TARGET, False, None),  # read out from the whole window
    ],
)
def test_build_brain_model_gives_the_target_bins(
    build_data: Callable[..., Data],
    target: dict[str, tp.Any] | None,
    output_per_time_step: bool,
    expected: int | None,
) -> None:
    loader = build_data(seed=0, target=target).prepare()["train"]
    _RECORDED_TARGET_BINS.clear()
    build_brain_model(
        brain_model_config=_RecordTargetBins(),
        downstream_model_wrapper=None,
        pretrained_weights_fname=None,
        train_loader=loader,
        output_per_time_step=output_per_time_step,
    )
    assert _RECORDED_TARGET_BINS == [expected]


def test_build_brain_model_streams_channel_reduced_fit_data(
    build_data: Callable[..., Data],
) -> None:
    loaders = build_data(
        seed=0,
        target={
            "name": "LabelEncoder",
            "event_field": "subject",
            "event_types": "Word",
            "return_one_hot": True,
        },
        channel_positions={"name": "ChannelPositions", "n_spatial_dims": 3},
    ).prepare()

    train, val = loaders["train"].dataset, loaders["val"].dataset
    assert isinstance(train, ns.SegmentDataset) and isinstance(val, ns.SegmentDataset)
    targets = torch.cat([batch.data["target"] for batch in loaders["train"]])
    shifted = StandardScaler(dim=1).fit(targets + 10.0)
    model, _, _, _ = build_brain_model(
        brain_model_config=baselines.ChannelMeanRidge(n_brain_volumes=8),
        downstream_model_wrapper=None,
        pretrained_weights_fname=None,
        # a train sampler, as ClassificationSampler, draws a subset the fit must ignore
        train_loader=train.build_dataloader(sampler=[0]),
        val_loader=loaders["val"],
        target_scaler=shifted,
    )

    assert isinstance(model, baselines.ReducedBaselineModel)
    assert model._pipe["standardscaler"].n_samples_seen_ == len(train) + len(val)

    batch = next(iter(loaders["train"])).data
    out = model(batch["neuro"], batch["channel_positions"])
    assert out.shape == (batch["neuro"].shape[0], model.output_dim)
    assert out.mean() < 0, f"fitted on raw targets (mean {out.mean():.2f})"


@pytest.mark.parametrize("fail_forward", [False, True])
def test_model_summary_with_padding_mask_restores_encoder_settings(
    fail_forward: bool,
) -> None:
    class Masked(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layer = nn.TransformerEncoderLayer(16, 2, 32, batch_first=True)
            self.encoders = nn.ModuleList(
                nn.TransformerEncoder(layer, 1, enable_nested_tensor=enabled)
                for enabled in (True, False)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            mask = torch.zeros(x.shape[:2], dtype=torch.bool)
            mask[:, -3:] = True
            for encoder in self.encoders:
                x = encoder(x, src_key_padding_mask=mask)
            if fail_forward:
                raise ValueError("deliberate forward failure")
            return x

    fastpath = torch.backends.mha.get_fastpath_enabled()
    model = Masked().eval()
    dummy_batch = {"x": torch.randn(2, 10, 16)}
    if fail_forward:
        with pytest.raises(RuntimeError, match="Failed to run torchinfo") as exc:
            _model_factory._model_summary(model, dummy_batch)
        assert isinstance(exc.value.__cause__, ValueError)
    else:
        model_summary = _model_factory._model_summary(model, dummy_batch)
        assert model_summary.total_params > 0
    assert [encoder.use_nested_tensor for encoder in model.encoders] == [True, False]
    assert torch.backends.mha.get_fastpath_enabled() == fastpath


@pytest.mark.parametrize("fastpath", [True, False])
def test_model_summary_preserves_mha_fastpath(
    fastpath: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.backends.mha, "_is_fastpath_enabled", fastpath)

    class SelfAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = nn.MultiheadAttention(16, 2, batch_first=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            assert torch.backends.mha.get_fastpath_enabled() == fastpath
            return self.attn(x, x, x, need_weights=False)[0]

    model_summary = _model_factory._model_summary(
        SelfAttention().eval(), {"x": torch.randn(2, 10, 16)}
    )
    assert model_summary.total_params > 0
    assert torch.backends.mha.get_fastpath_enabled() == fastpath
