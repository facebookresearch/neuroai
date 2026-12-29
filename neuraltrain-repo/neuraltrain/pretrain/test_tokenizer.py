# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import pytest
import torch
from torch import nn

from neuralset.extractors import ChannelPositions, FmriExtractor, Pulse, SampleTimes
from neuraltrain.models.common import (
    ChannelMerger,
    FourierEmb,
    Mlp,
    PatchLayers,
    SubjectLayers,
)
from neuraltrain.models.simpleconv import SimpleConv
from neuraltrain.models.simplerconv import SimplerConv
from neuraltrain.models.transformer import TitanTransformer

from . import pos_embedding, targets
from .losses import CodeCrossEntropyLoss
from .masking import RandomMask
from .model import PretrainedModel, TimeOffset
from .named import NamedTensor
from .patching import NonOverlapping, NonOverlappingSpatial
from .projections import ConvStackPatchCnn
from .quantization import ResidualQuantizer
from .tokenizer import BadTokenRule, Tokenizer
from .utils import FeatureSpec


def _patch(**fields: tp.Any) -> dict[str, targets.Target]:
    loss = {"name": "MSELoss"}
    return {"patch": targets.Reconstruction.model_validate({"loss": loss, **fields})}


def _tokenizer(input_proj, patch_size: int = 1) -> Tokenizer:
    return Tokenizer(
        extractor=Pulse(),
        patchifiers={
            "time": NonOverlapping(dim=-1, patch_size=patch_size, pos_embed=None),
        },
        input_proj=input_proj,
        targets=_patch(),
    )


@pytest.mark.parametrize(
    "input_proj",
    [
        Mlp(),
        SubjectLayers(n_subjects=4),
    ],
)
def test_tokenizer_embed_projection_configs(input_proj) -> None:
    batch_size, n_channels, n_times = 3, 5, 7
    encoder_dim, decoder_dim = 8, 6
    subject_ids = torch.tensor([0, 1, 2])
    signal = torch.randn(batch_size, n_channels, n_times)

    module = _tokenizer(input_proj).build(
        FeatureSpec(kind="continuous", in_dim=n_channels, shape=(n_channels, n_times)),
        modality="neuro",
        encoder_dim=encoder_dim,
        decoder_dim=decoder_dim,
    )

    patches = module.patchify({"neuro": signal, "subject_id": subject_ids})
    tokens = module.embed(patches, subject_ids=subject_ids)

    assert tokens.dims == ("batch", "hidden", "time")
    assert tokens.tensor.shape == (batch_size, encoder_dim, n_times)


@pytest.mark.parametrize(
    "input_proj,skips_masked",
    [
        (Mlp(), True),
        (
            ConvStackPatchCnn(
                channels=[4], kernel_sizes=[3], strides=[1], paddings=[1], groups=2
            ),
            True,
        ),
        (Mlp(hidden_sizes=[4], norm_layer="batch"), False),
    ],
)
def test_embed_projects_only_unmasked_patches(input_proj, skips_masked) -> None:
    module = Tokenizer(extractor=Pulse(), patchifiers={}, input_proj=input_proj).build(
        FeatureSpec(kind="continuous", in_dim=5, shape=(5,)),
        modality="stim",
        encoder_dim=8,
    )
    patches = module.patchify({"stim": torch.randn(6, 5)})
    mask = torch.tensor([True, True, False, True, True, True])
    n_projected: list[int] = []
    module.input_proj.module.register_forward_hook(
        lambda _module, inputs, _output: n_projected.append(inputs[0].shape[0])
    )

    tokens = module.embed(patches).tensor
    masked = module.embed(patches, mask=NamedTensor(mask, ("batch",))).tensor
    module.embed(patches, mask=NamedTensor(torch.ones_like(mask), ("batch",)))

    assert n_projected == ([6, 1, 0] if skips_masked else [6, 6, 6])
    expected = tokens * ~mask[:, None] if skips_masked else tokens
    torch.testing.assert_close(masked, expected)


@pytest.mark.parametrize("head", [Mlp(), Mlp(hidden_sizes=[4], norm_layer="batch")])
def test_unembed_masked_tokens_match_dense(head) -> None:
    module = Tokenizer(extractor=Pulse(), targets=_patch(head=head)).build(
        FeatureSpec(kind="continuous", in_dim=5, shape=(5,)),
        modality="neuro",
        encoder_dim=8,
        decoder_dim=6,
    )
    hidden = torch.randn(6, 6)
    mask = torch.zeros(6, dtype=torch.bool)
    mask[2] = True
    torch.testing.assert_close(
        module.unembed(hidden, mask=mask)["patch"], module.unembed(hidden)["patch"][mask]
    )


def test_scalar_continuous_tokenizer() -> None:
    module = Tokenizer(extractor=Pulse(), targets=_patch()).build(
        FeatureSpec(kind="continuous", in_dim=1, static=True, shape=()),
        modality="scalar",
        encoder_dim=8,
    )
    signal = torch.randn(3)
    patches = module.patchify({"scalar": signal})
    tokens = module.embed(patches).tensor
    assert tokens.shape == (3, 8)
    assert module.unembed(tokens)["patch"].shape == (3, 1)
    outputs = module.target_outputs(patches, module.token_validity(patches))
    torch.testing.assert_close(outputs["patch"]["target"], signal[:, None])


def test_feature_encoder_runs_before_patching_and_on_detached_target() -> None:
    batch_size, n_channels, n_times = 3, 5, 8
    module = Tokenizer(
        extractor=Pulse(),
        feature_encoder=ChannelMerger(
            n_virtual_channels=4,
            subject_layer=SubjectLayers(n_subjects=4, bias=False),
        ),
        patchifiers={
            "space": NonOverlapping(dim=1, patch_size=1),
            "time": NonOverlapping(dim=-1, patch_size=2),
        },
        targets=_patch(),
    ).build(
        FeatureSpec(kind="continuous", in_dim=n_channels, shape=(n_channels, n_times)),
        modality="neuro",
        encoder_dim=6,
    )
    signal = torch.randn(batch_size, n_channels, n_times)
    subject_ids = torch.tensor([0, 1, 2])
    positions = torch.randn(batch_size, n_channels, 2)
    encoder_calls: list[None] = []
    assert module.feature_encoder is not None
    module.feature_encoder.register_forward_hook(lambda *args: encoder_calls.append(None))

    patches = module.patchify(
        {
            "neuro": signal,
            "subject_id": subject_ids,
            "channel_positions": positions,
        }
    )
    tokens = module.embed(
        patches,
        subject_ids=subject_ids,
    )
    target = module.target_outputs(patches, module.token_validity(patches))["patch"][
        "target"
    ]

    assert tokens.dims == ("batch", "hidden", "space", "time")
    assert tokens.tensor.shape == (batch_size, 6, 4, 4)
    assert target.shape == (batch_size, 4, 4, 2)  # (batch, space, time, hidden)
    assert not target.requires_grad
    assert len(encoder_calls) == 1


def test_patch_stats_stay_out_of_the_codebook() -> None:
    codes = targets.Codes(
        normalization=True,
        quantizer=ResidualQuantizer(),
        loss=CodeCrossEntropyLoss(),
    )
    config = Tokenizer(
        extractor=Pulse(),
        patchifiers={"time": NonOverlapping(dim=-1, patch_size=4)},
        targets={"patch": codes, "stats": targets.PatchStats(stats=("log_std",))},
    )
    spec = FeatureSpec(kind="continuous", in_dim=1, shape=(1, 8))
    module = config.build(spec, modality="neuro", encoder_dim=8)
    signal = torch.randn(1, 1, 8, generator=torch.Generator().manual_seed(0))
    patched = module.patchify({"neuro": signal})
    outputs = module.target_outputs(patched, module.token_validity(patched))
    patches = signal.reshape(2, 4)

    codes_module = module.targets["patch"]
    assert isinstance(codes_module, targets.CodesModule)
    assert codes_module.n_outputs == codes_module.quantizer.output_dim
    assert module.targets["stats"].n_outputs == 1
    target, stats = outputs["patch"]["target"], outputs["stats"]["target"]
    assert target.shape == (1, 2, 4) and stats.shape == (1, 2, 1)
    torch.testing.assert_close(
        stats[0, :, 0], 0.5 * (patches.var(dim=-1, unbiased=False) + 1e-6).log()
    )

    with pytest.raises(ValueError, match="distinct"):
        targets.PatchStats(stats=("mean", "mean"))


def test_classes_predict_categorical_patches() -> None:
    spec = FeatureSpec(kind="categorical", in_dim=3, shape=(3,))
    accuracy = {"name": "Accuracy", "log_name": "acc", "kwargs": {"task": "multiclass"}}
    classes = targets.Classes.model_validate(
        {"loss": {"name": "CrossEntropyLoss"}, "metrics": [accuracy]}
    )
    module = classes.build(spec, patch_dim=3)
    target = module.target(torch.eye(3)[[2, 0]][None])  # (batch, time, classes)
    assert target.tolist() == [[2, 0]]
    out = tp.cast(
        targets.TargetOutput,
        {
            "pred": torch.randn(2, 3),
            "target": target,
            "mask": torch.ones(1, 2, dtype=torch.bool),
            "weight": None,
            "target_mask": None,
            "dim_indices": {},
        },
    )
    term = module.loss(out, {"patch": out})
    assert term is not None and term.coverage == 1.0 and term.target.tolist() == [2, 0]
    (metric,) = classes.metric_configs(spec)
    assert metric.kwargs == {"task": "multiclass", "num_classes": 3}  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="predicts categorical modalities"):
        classes.build(FeatureSpec(kind="continuous", in_dim=3, shape=(3,)), patch_dim=3)
    with pytest.raises(ValueError, match="predicts continuous modalities"):
        _patch()["patch"].build(spec, patch_dim=3)


def test_band_scale_weighs_bands() -> None:
    time = torch.arange(500) / 100.0
    slow, fast = (
        torch.sin(2 * torch.pi * 0.4 * time),
        torch.sin(2 * torch.pi * 10.0 * time),
    )
    x = torch.stack([slow + fast, torch.zeros(500)])[None]  # second channel: padding
    gains = torch.tensor([0.5, 2.0])
    y = targets.band_scale(x, torch.tensor([1.0]), gains, frequency=100.0)
    torch.testing.assert_close(y[0, 0], 0.5 * slow + 2.0 * fast, atol=1e-4, rtol=0)
    assert not y[0, 1].any()


def test_ignore_zeros() -> None:
    config = Tokenizer(
        extractor=Pulse(),
        patchifiers={"time": NonOverlapping(dim=-1, patch_size=4)},
        targets=_patch(normalization=True, ignore_zeros=True),
    )
    spec = FeatureSpec(kind="continuous", in_dim=1, shape=(1, 8))
    module = config.build(spec, modality="neuro", encoder_dim=8)
    signal = torch.randn(1, 1, 8, generator=torch.Generator().manual_seed(0))
    signal[..., 2:4] = 0  # the first patch's padding
    patches = module.patchify({"neuro": signal})
    valid = module.token_validity(patches)
    patch = module.target_outputs(patches, valid)["patch"]
    # padding out of the target and of its normalization (2 real members: +-1)
    target_mask, target = patch["target_mask"], patch["target"]
    assert target_mask.tolist() == [[[True, True, False, False], [True] * 4]]
    torch.testing.assert_close(target[0, 0].abs(), torch.tensor([1.0, 1.0, 0.0, 0.0]))
    stats = config.model_copy(
        update={
            "targets": {**config.targets, "stats": targets.PatchStats(ignore_zeros=True)}
        }
    ).build(spec, modality="neuro", encoder_dim=8)
    parts = stats.target_outputs(patches, valid)["stats"]
    stat_targets = parts["target"]
    torch.testing.assert_close(stat_targets[0, 0, 0], signal[0, 0, :2].mean())
    # predicting the batch mean: 1, as for the normalized members
    out = tp.cast(
        targets.TargetOutput,
        {
            **parts,
            "pred": stat_targets[0].mean(dim=0).expand(2, 2),
            "mask": torch.ones(1, 2, dtype=torch.bool),
            "dim_indices": {},
        },
    )
    term = stats.targets["stats"].loss(out, {"stats": out})
    assert term is not None
    torch.testing.assert_close(term.loss, torch.tensor(1.0), rtol=1e-2, atol=0)
    with pytest.raises(ValueError, match="ignore_zeros"):
        targets.Codes(
            quantizer=ResidualQuantizer(), loss=CodeCrossEntropyLoss(), ignore_zeros=True
        )


def test_noise_weights_downweight_artifact_and_flat_patches() -> None:
    module = Tokenizer(
        extractor=Pulse(),
        patchifiers={
            "time": NonOverlapping(dim=-1, patch_size=4),
        },
        targets={
            "patch": targets.Codes(
                quantizer=ResidualQuantizer(),
                noise_tolerance=2.0,
                loss=CodeCrossEntropyLoss(),
            )
        },
    ).build(
        FeatureSpec(kind="continuous", in_dim=1, shape=(1, 16)),
        modality="neuro",
        encoder_dim=8,
    )
    scales = torch.tensor([1.0, 1.0, 10.0, 0.0])  # clean, clean, artifact, flat
    signal = (scales[:, None] * torch.tensor([1.0, -1.0, 1.0, -1.0])).reshape(1, 1, 16)
    patches = module.patchify({"neuro": signal})

    weights = module.target_outputs(patches, module.token_validity(patches))["patch"][
        "weight"
    ]

    assert weights is not None
    torch.testing.assert_close(weights, torch.tensor([[1.0, 1.0, 0.04, 0.0]]))


def test_bad_tokens_leave_the_pretraining_objective_only() -> None:
    tokenizer = Tokenizer(
        extractor=Pulse(),
        patchifiers={"time": NonOverlapping(dim=-1, patch_size=4)},
        bad_tokens=BadTokenRule(min_std=1e-3, max_zero_frac=0.5, clip=19.98),
    )
    model = PretrainedModel(
        encoder_dim=8,
        encoder=TitanTransformer(depth=1, heads=2, pos_embed="none"),
        tokenizers={"neuro": tokenizer},
    ).build(
        feature_specs={"neuro": FeatureSpec(kind="continuous", in_dim=1, shape=(1, 16))}
    )
    clean, flat = [1.0, -1.0, 1.0, -1.0], [3.0] * 4
    zeros, clipped = [0.0, 0.0, 0.0, 1.0], [1.0, -1.0, 20.0, -1.0]
    batch = {"neuro": torch.tensor(clean + flat + zeros + clipped).reshape(1, 1, 16)}

    objective = model._patchify_batch(batch, subsample=True).valid["neuro"]
    encoded = model._patchify_batch(batch).valid["neuro"]

    assert objective.tensor.tolist() == [[True, False, False, False]]
    assert encoded.tensor.all()


def test_brain_model_feature_encoder_builds_from_context() -> None:
    module = Tokenizer(
        extractor=Pulse(),
        feature_encoder=SimplerConv(
            n_hidden_channels=8,
            kernel_sizes=(3, 2),
            strides=(2, 2),
        ),
        patchifiers={"time": NonOverlapping(dim=-1, num_patches="all")},
    ).build(
        FeatureSpec(
            kind="continuous",
            in_dim=5 * 32,
            shape=(5, 32),
            frequency=100.0,
        ),
        modality="neuro",
        encoder_dim=6,
    )

    patches = module.patchify({"neuro": torch.randn(2, 5, 32)})
    tokens = module.embed(patches)

    assert patches.tensor.shape == (2, 8, 7)
    assert tokens.tensor.shape == (2, 6, 7)


def test_tokenizer_rejects_unsupported_input_projection() -> None:
    with pytest.raises(ValueError, match="only support"):
        _tokenizer(SimpleConv(hidden=8, depth=1, kernel_size=3)).build(
            FeatureSpec(kind="continuous", in_dim=5, shape=(5, 7)),
            modality="neuro",
            encoder_dim=8,
        )


def test_channelwise_input_projection_requires_3d_tokens() -> None:
    module = Tokenizer(
        extractor=Pulse(),
        input_proj=SubjectLayers(n_subjects=4),
    ).build(
        FeatureSpec(kind="continuous", in_dim=5, shape=(5,), static=True),
        modality="neuro",
        encoder_dim=8,
    )

    with pytest.raises(ValueError, match="3D tensor"):
        patches = module.patchify({"neuro": torch.randn(3, 5)})
        module.embed(patches, subject_ids=torch.tensor([0, 1, 2]))


def test_subject_layers_projection_requires_subject_ids() -> None:
    module = _tokenizer(SubjectLayers(n_subjects=4)).build(
        FeatureSpec(kind="continuous", in_dim=5, shape=(5, 7)),
        modality="neuro",
        encoder_dim=8,
    )

    with pytest.raises(ValueError, match="subject_ids"):
        patches = module.patchify({"neuro": torch.randn(3, 5, 7)})
        module.embed(patches)


def test_subject_layers_projection_accepts_column_subject_ids() -> None:
    module = _tokenizer(SubjectLayers(n_subjects=4)).build(
        FeatureSpec(kind="continuous", in_dim=5, shape=(5, 7)),
        modality="neuro",
        encoder_dim=8,
    )

    patches = module.patchify({"neuro": torch.randn(3, 5, 7)})
    tokens = module.embed(
        patches,
        subject_ids=torch.tensor([[0], [1], [2]]),
    )

    assert tokens.tensor.shape == (3, 8, 7)


def test_tokenizer_unembed_subject_layers_projection() -> None:
    batch_size, n_times = 3, 7
    encoder_dim, decoder_dim, patch_dim = 8, 6, 5
    subject_ids = torch.tensor([0, 1, 2])
    hidden = torch.randn(batch_size, n_times, decoder_dim)

    module = Tokenizer(
        extractor=Pulse(),
        targets=_patch(head=SubjectLayers(n_subjects=4)),
    ).build(
        FeatureSpec(kind="continuous", in_dim=patch_dim, shape=(patch_dim,)),
        modality="neuro",
        encoder_dim=encoder_dim,
        decoder_dim=decoder_dim,
    )

    out = module.unembed(hidden, subject_ids=subject_ids)["patch"]

    assert out.shape == (batch_size, n_times, patch_dim)


@pytest.mark.parametrize("unmerge", [False, True])
@pytest.mark.parametrize("patch_size", [1, 4])
def test_channel_merger_adapter_configuration(unmerge: bool, patch_size: int) -> None:
    merger = ChannelMerger(n_virtual_channels=3, unmerge=unmerge)
    tokenizer = _tokenizer(Mlp() if unmerge else merger, patch_size=patch_size)
    if unmerge:
        tokenizer.targets = _patch(head=merger)
    assert not merger.adapter
    feature_spec = FeatureSpec(kind="continuous", in_dim=5, shape=(5, 7 * patch_size))
    required_dim = 6 if unmerge else 8
    matching_channels, remainder = divmod(required_dim, patch_size)
    advice = (
        "No virtual-channel count matches"
        if remainder
        else f"Set n_virtual_channels={matching_channels}"
    )

    with pytest.raises(ValueError, match=advice) as error:
        tokenizer.build(feature_spec, modality="neuro", encoder_dim=8, decoder_dim=6)
    assert "adapter=True" in str(error.value)

    if remainder:
        return
    merger.n_virtual_channels = matching_channels
    for adapter in (False, True):
        merger.adapter = adapter
        module = tokenizer.build(
            feature_spec, modality="neuro", encoder_dim=8, decoder_dim=6
        )
        projection = module.heads["patch"] if unmerge else module.input_proj
        assert isinstance(projection.virtual_proj, torch.nn.Identity)
        assert not list(projection.virtual_proj.parameters())


@pytest.mark.parametrize("per_subject,samples", [(False, 1), (True, 1), (True, 4)])
def test_tokenizer_embed_channel_merger_projection(
    per_subject: bool, samples: int
) -> None:
    batch_size, n_channels, n_times = 2, 5, 7
    tokenizer = _tokenizer(
        ChannelMerger(
            subject_layer=SubjectLayers(n_subjects=4, bias=False)
            if per_subject
            else None,
            n_virtual_channels=3,
            fourier_emb_config=FourierEmb(n_freqs=2, n_dims=3),
            adapter=True,
        ),
        patch_size=samples,
    )
    module = tokenizer.build(
        FeatureSpec(
            kind="continuous",
            in_dim=n_channels,
            shape=(n_channels, n_times * samples),
        ),
        modality="neuro",
        encoder_dim=8,
    )
    signal = torch.randn(batch_size, n_channels, n_times * samples)
    patches = module.patchify({"neuro": signal})
    positions = torch.rand(batch_size, n_channels, 3)
    positions[1, -2:] = ChannelPositions.INVALID_VALUE
    subject_ids = torch.tensor([[0], [1]]) if per_subject else None
    merged: list[torch.Tensor] = []
    module.input_proj.module.register_forward_hook(
        lambda _module, inputs, _output: merged.append(inputs[0])
    )
    tokens = module.embed(patches, subject_ids=subject_ids, channel_positions=positions)

    assert tokens.tensor.shape == (batch_size, 8, n_times)
    assert torch.isfinite(tokens.tensor).all()
    torch.testing.assert_close(merged[0], signal, msg="merged over source samples")
    with pytest.raises(ValueError, match="channel_positions"):
        module.embed(patches, subject_ids=subject_ids)


@pytest.mark.parametrize("samples", [1, 4])
def test_tokenizer_unembed_channel_unmerger_projection(samples: int) -> None:
    batch_size, n_times, n_channels, decoder_dim = 2, 7, 5, 6
    module = Tokenizer(
        extractor=Pulse(),
        patchifiers={"time": NonOverlapping(dim=-1, patch_size=samples)},
        targets=_patch(
            head=ChannelMerger(
                unmerge=True,
                subject_layer=SubjectLayers(n_subjects=4, bias=False),
                n_virtual_channels=3,
                fourier_emb_config=FourierEmb(n_freqs=2, n_dims=3),
                adapter=True,
            )
        ),
    ).build(
        FeatureSpec(
            kind="continuous",
            in_dim=n_channels,
            shape=(n_channels, n_times * samples),
        ),
        modality="neuro",
        encoder_dim=8,
        decoder_dim=decoder_dim,
    )
    positions = torch.rand(batch_size, n_channels, 3)
    positions[1, -2:] = ChannelPositions.INVALID_VALUE
    hidden = torch.randn(batch_size, n_times, decoder_dim)
    proj = module.heads["patch"].virtual_proj
    assert isinstance(proj, torch.nn.Linear)
    with torch.no_grad():  # virtual vector of sample p: (p + 1) times that of sample 0
        weight = proj.weight.unflatten(0, (3, samples))
        weight.copy_(weight[:, :1] * torch.arange(1, samples + 1)[:, None])
        proj.bias.zero_()

    out = module.unembed(
        hidden, subject_ids=torch.tensor([0, 1]), channel_positions=positions
    )["patch"]

    assert out.shape == (batch_size, n_times, n_channels * samples)
    out = out.unflatten(-1, (n_channels, samples))  # channel-major, as the patches
    torch.testing.assert_close(out, out[..., :1] * torch.arange(1, samples + 1))
    assert out[1, :, -2:].eq(0).all(), "padded channels must not be predicted"
    with pytest.raises(ValueError, match="channel_positions"):
        module.unembed(hidden, subject_ids=torch.tensor([0, 1]))


def test_pretrained_model_passes_positions_to_channel_projections() -> None:
    batch_size, n_channels, n_times = 2, 5, 7
    merger = ChannelMerger(
        subject_layer=SubjectLayers(n_subjects=4, bias=False),
        n_virtual_channels=8,
        fourier_emb_config=FourierEmb(n_freqs=2, n_dims=3),
    )
    tokenizer = _tokenizer(merger)
    tokenizer.targets = _patch(head=merger.model_copy(update={"unmerge": True}))
    model = PretrainedModel(
        encoder_dim=8,
        encoder=TitanTransformer(depth=1, heads=2, pos_embed="none"),
        tokenizers={"neuro": tokenizer},
    ).build(
        feature_specs={
            "neuro": FeatureSpec(
                kind="continuous", in_dim=n_channels, shape=(n_channels, n_times)
            )
        }
    )
    positions = torch.rand(batch_size, n_channels, 3)
    positions[1, -2:] = ChannelPositions.INVALID_VALUE
    batch = {
        "neuro": torch.randn(batch_size, n_channels, n_times),
        "subject_id": torch.tensor([[0], [1]]),
        "channel_positions": positions,
    }

    outputs = model(batch, masking={"joint": RandomMask()})
    out = outputs["neuro"]["joint"]["patch"]
    pred, mask = out["pred"], out["mask"]
    assert pred.shape == (int(mask.sum()), n_channels)
    assert torch.isfinite(pred).all()
    assert pred[mask.nonzero()[:, 0] == 1, -2:].eq(0).all()
    prepared = model._patchify_batch(batch).select(["neuro"])
    assert prepared.channel_positions is positions


def test_time_in_seconds_aligns_different_token_rates() -> None:
    hidden = 8
    one_hz, three_hz = (
        pos_embedding.TimeInSeconds().build(hidden, token_frequency=f, source_frequency=f)
        for f in (1, 3)
    )
    slow = NamedTensor(torch.zeros(1, 3, hidden), ("batch", "time", "hidden"))
    fast = NamedTensor(torch.zeros(1, 6, hidden), ("batch", "time", "hidden"))

    slow_embedded = one_hz.add(slow, "time").tensor
    fast_embedded = three_hz.add(fast, "time").tensor

    msg = "bins [1, 2) s at 1 Hz and [4/3, 5/3) s at 3 Hz share their center"
    torch.testing.assert_close(slow_embedded[:, 1], fast_embedded[:, 4], msg=msg)


def test_time_in_seconds_max_frequency_is_in_hertz() -> None:
    hidden = 8
    embedder = pos_embedding.TimeInSeconds(max_frequency=5.0, base=40.0).build(
        hidden, token_frequency=20, source_frequency=20
    )
    tokens = NamedTensor(torch.zeros(1, 5, hidden), ("batch", "time", "hidden"))
    pe = embedder.add(tokens, "time").tensor[0]
    fastest = [0, hidden // 2]  # sin, cos of the fastest frequency

    torch.testing.assert_close(pe[4, fastest], pe[0, fastest])
    assert (pe[2, fastest] - pe[0, fastest]).abs().max() > 1.0
    with pytest.raises(ValueError, match="base must be at least 1"):
        pos_embedding.TimeInSeconds(max_frequency=5.0, base=0.5)


def test_time_in_seconds_reads_per_sample_times() -> None:
    hidden = 8
    embedder = pos_embedding.TimeInSeconds().build(
        hidden, token_frequency=1, source_frequency=1
    )
    tokens = NamedTensor(
        torch.zeros(2, 3, 5, hidden), ("batch", "space", "time", "hidden")
    )
    # a window at a 1 s TR, and one at a 3 s TR padded to the same length
    times = torch.tensor([[0.5, 1.5, 2.5, 3.5, 4.5], [1.5, 4.5, 0, 0, 0]])
    positions = torch.stack([times, torch.ones_like(times)], dim=-1)
    at_rate = embedder.add(tokens, "time").tensor
    pooled = embedder.add(
        tokens.like(tokens.tensor, dim_positions={"time": positions}), "time"
    ).tensor

    # at a 1 s TR, the sample times are the bin centers, as without positions
    torch.testing.assert_close(pooled[0], at_rate[0])
    # the second sample at a 3 s TR sits with the fifth at a 1 s TR
    torch.testing.assert_close(pooled[1, :, 1], at_rate[0, :, 4])


def test_time_in_seconds_center_is_the_mean_sample_time() -> None:
    hidden, rate, patch = 8, 200.0, 100  # 0.5 s patches of 200 Hz samples
    center = pos_embedding.TimeInSeconds(token_time="center").build(
        hidden, token_frequency=rate / patch, source_frequency=rate
    )
    tokens = NamedTensor(torch.zeros(1, 6, hidden), ("batch", "time", "hidden"))
    embedded = center.add(tokens, "time").tensor[0]
    # token k at (k + 0.5) * 0.5 s, its samples' mean time
    expected = center.embedding((torch.arange(6) + 0.5) * 0.5)
    torch.testing.assert_close(embedded, expected)
    # the per-sample path (e.g. SampleTimes) averages the same times
    means = ((torch.arange(6 * patch) + 0.5) / rate).reshape(6, patch).mean(-1)
    positions = torch.stack([means, torch.ones_like(means)], dim=-1)[None]
    pooled = center.add(
        tokens.like(tokens.tensor, dim_positions={"time": positions}), "time"
    )
    torch.testing.assert_close(pooled.tensor[0], embedded)
    # one sample per token: start and center agree
    start = pos_embedding.TimeInSeconds().build(
        hidden, token_frequency=rate, source_frequency=rate
    )
    single = pos_embedding.TimeInSeconds(token_time="center").build(
        hidden, token_frequency=rate, source_frequency=rate
    )
    torch.testing.assert_close(
        single.add(tokens, "time").tensor, start.add(tokens, "time").tensor
    )
    with pytest.raises(ValueError, match="source frequencies"):
        pos_embedding.TimeInSeconds(token_time="center").build(hidden, token_frequency=2)


def test_channel_position_embeddings_are_permutation_consistent() -> None:
    embedder = pos_embedding.ChannelPositionEmbeddings().build(hidden=10)
    invalid = ChannelPositions.INVALID_VALUE
    positions = torch.tensor(
        [
            [
                [0.01, 0.02, 0.08],
                [0.03, -0.01, 0.09],
                [-0.04, 0.0, 0.07],
                [invalid] * 3,
            ],
            [[0.02, 0.01, 0.07], [-0.02, 0.03, 0.08], [0.04, 0.0, 0.09], [invalid] * 3],
        ]
    )
    tokens = NamedTensor(
        torch.zeros(2, 10, 4, 3),
        ("batch", "hidden", "space", "time"),
        {"space": positions},
    )
    out = embedder.add(tokens, "space")

    assert out.dims == tokens.dims
    assert not torch.equal(out.tensor[:, :, 0], out.tensor[:, :, 1])
    assert not out.tensor[:, :, -1].any()

    permutation = torch.tensor([2, 0, 1, 3])
    permuted = embedder.add(
        tokens.like(
            tokens.tensor[:, :, permutation],
            dim_positions={"space": positions[:, permutation]},
        ),
        "space",
    )
    torch.testing.assert_close(permuted.tensor, out.tensor[:, :, permutation])


def test_channel_position_embeddings_validate_runtime_positions() -> None:
    embedder = pos_embedding.ChannelPositionEmbeddings().build(hidden=8)
    tokens = NamedTensor(
        torch.zeros(2, 4, 3, 8),
        ("batch", "space", "time", "hidden"),
    )

    with pytest.raises(ValueError, match="requires positions"):
        embedder.add(tokens, "space")
    with pytest.raises(ValueError, match="does not match"):
        embedder.add(
            tokens.like(
                tokens.tensor,
                dim_positions={"space": torch.zeros(2, 5, 3)},
            ),
            "space",
        )


def test_disjoint_spatial_tokenizer_uses_group_centroids() -> None:
    module = Tokenizer(
        extractor=Pulse(),
        patchifiers={
            "space": NonOverlappingSpatial(
                dim=1,
                patch_size=3,
                position_extractor=Pulse(),
                pos_embed=pos_embedding.ChannelPositionEmbeddings(),
            ),
            "time": NonOverlapping(dim=-1, patch_size=2, pos_embed=None),
        },
    ).build(
        FeatureSpec(kind="continuous", in_dim=8, shape=(8, 6)),
        modality="neuro",
        encoder_dim=8,
    )
    signal = torch.randn(2, 8, 6)
    positions = torch.randn(2, 8, 3) * 0.05

    patches = module.patchify(
        {"neuro": signal, "neuro_space_positions": positions},
    )
    tokens = module.embed(patches)
    embedded = module.add_encoder_embeddings(
        tokens,
    )

    assert patches.tensor.shape == (2, 6, 2, 3)
    assert tokens.tensor.shape == (2, 8, 2, 3)
    assert embedded.tensor.shape == tokens.tensor.shape
    assert patches.dim_positions["space"].shape == (2, 2, 3)
    assert not torch.equal(embedded.tensor, tokens.tensor)


def test_disjoint_spatial_patch_size_one_keeps_final_patch_layout() -> None:
    module = Tokenizer(
        extractor=Pulse(),
        patchifiers={
            "space": NonOverlappingSpatial(
                dim=1, patch_size=1, position_extractor=Pulse(), pos_embed=None
            ),
            "time": NonOverlapping(dim=-1, patch_size=2, pos_embed=None),
        },
    ).build(
        FeatureSpec(kind="continuous", in_dim=6, shape=(6, 8)),
        modality="neuro",
        encoder_dim=8,
    )
    signal = torch.randn(1, 6, 8)
    positions = torch.randn(1, 6, 3)

    patches = module.patchify(
        {"neuro": signal, "neuro_space_positions": positions},
    )

    assert patches.tensor.shape == (1, 2, 6, 4)
    assert patches.dim_positions["space"].shape == positions.shape


def test_time_in_seconds_infers_token_frequency_from_feature_spec() -> None:
    module = Tokenizer(
        extractor=Pulse(),
        patchifiers={
            "time": NonOverlapping(
                dim=-1, patch_size=2, pos_embed=pos_embedding.TimeInSeconds()
            ),
        },
    ).build(
        FeatureSpec(kind="continuous", in_dim=1, shape=(1, 8), frequency=4),
        modality="neuro",
        encoder_dim=8,
    )

    assert module.encoder_pos_embeds["time"].frequency == 2


def test_modality_embedding_can_be_disabled() -> None:
    hidden = 4
    tokens = NamedTensor(torch.zeros(2, hidden, 3), ("batch", "hidden", "time"))
    feature_spec = FeatureSpec(kind="continuous", in_dim=1, shape=(1, 3))
    config = Tokenizer(
        extractor=Pulse(),
        patchifiers={
            "time": NonOverlapping(dim=-1, num_patches="all", pos_embed=None),
        },
    )

    enabled = config.build(
        feature_spec,
        modality="neuro",
        encoder_dim=hidden,
        modality_embedding=True,
    )
    enabled.encoder_modality_embed.data.fill_(1)
    torch.testing.assert_close(
        enabled.add_encoder_embeddings(tokens).tensor, torch.ones_like(tokens.tensor)
    )

    disabled = config.build(
        feature_spec,
        modality="neuro",
        encoder_dim=hidden,
        modality_embedding=False,
    )
    assert not hasattr(disabled, "encoder_modality_embed")
    torch.testing.assert_close(
        disabled.add_encoder_embeddings(tokens).tensor, tokens.tensor
    )


def test_pretrained_model_disables_modality_embeddings_on_tokenizers() -> None:
    tokenizer = Tokenizer(
        extractor=Pulse(),
        patchifiers={
            "time": NonOverlapping(dim=-1, num_patches="all", pos_embed=None),
        },
    )
    module = PretrainedModel(
        tokenizers={"neuro": tokenizer},
        modality_embedding=False,
    ).build({"neuro": FeatureSpec(kind="continuous", in_dim=1, shape=(1, 3))})

    assert not hasattr(module.tokenizers["neuro"], "encoder_modality_embed")


def test_all_zero_samples_are_invalid_and_never_reconstructed() -> None:
    tokenizer = _tokenizer(Mlp())
    module = tokenizer.build(
        FeatureSpec(kind="continuous", in_dim=2, shape=(2, 4)),
        modality="stim",
        encoder_dim=8,
    )
    stim = torch.randn(3, 2, 4)
    stim[1] = 0  # missing default
    stim[2, :, 1] = 0  # absence of event at one position
    valid = module.token_validity(module.patchify({"stim": stim}))
    expected = torch.ones(3, 4, dtype=torch.bool)
    expected[1] = False
    assert torch.equal(valid.tensor, expected)

    model = PretrainedModel(
        tokenizers={"neuro": tokenizer, "stim": tokenizer},
        encoder=TitanTransformer(depth=1, heads=2, pos_embed="none"),
        encoder_dim=8,
    ).build(
        {
            "neuro": FeatureSpec(kind="continuous", in_dim=2, shape=(2, 4)),
            "stim": FeatureSpec(kind="continuous", in_dim=2, shape=(2, 4)),
        }
    )
    model.eval()
    outputs = model(
        {"neuro": torch.randn(3, 2, 4), "stim": stim},
        masking={"all": RandomMask(mask_ratio=1.0)},
    )
    mask = outputs["stim"]["all"]["patch"]["mask"]
    assert not mask[1].any()
    assert mask[0].all()


def test_forward_embeds_only_visible_tokens() -> None:
    tokenizer = _tokenizer(Mlp())
    spec = FeatureSpec(kind="continuous", in_dim=2, shape=(2, 4))
    model = PretrainedModel(
        tokenizers={"neuro": tokenizer, "stim": tokenizer},
        encoder=TitanTransformer(depth=1, heads=2, pos_embed="none"),
        encoder_dim=8,
    ).build({"neuro": spec, "stim": spec})
    model.eval()
    n_projected: list[int] = []
    model.tokenizers["stim"].input_proj.module.register_forward_hook(
        lambda _module, inputs, _output: n_projected.append(inputs[0].shape[0])
    )
    stim = torch.randn(4, 2, 4)
    stim[1:3] = 0
    for x, n_valid in ((stim, 8), (stim * 0, 0)):
        outputs = model(
            {"neuro": torch.randn(4, 2, 4), "stim": x}, masking={"m": RandomMask()}
        )
        mask = outputs["stim"]["m"]["patch"]["mask"]
        assert n_projected.pop() == n_valid - int(mask.sum())


def test_tied_modalities_share_patches_and_masks() -> None:
    def tokenizer(patch_size: int) -> Tokenizer:
        space = NonOverlapping(
            dim=1, num_patches="all", num_sampled_patches=3, pos_embed=None
        )
        time = NonOverlapping(dim=-1, patch_size=patch_size)
        return Tokenizer(
            extractor=Pulse(),
            patchifiers={"space": space, "time": time},
            targets=_patch(),
        )

    # two preprocessings of 6 channels, at 2 time patches each
    specs = {
        "fast": FeatureSpec(kind="continuous", in_dim=6, shape=(6, 8)),
        "slow": FeatureSpec(kind="continuous", in_dim=6, shape=(6, 4)),
    }
    batch = {"fast": torch.randn(5, 6, 8), "slow": torch.randn(5, 6, 4)}
    batch["slow"][0] = 0  # missing in sample 0: no target there
    tokenizers = {"fast": tokenizer(4), "slow": tokenizer(2)}
    for ties in ([], [{"slow", "fast"}]):
        model = PretrainedModel(
            tokenizers=tokenizers,
            encoder=TitanTransformer(depth=1, heads=2, pos_embed="none"),
            encoder_dim=8,
            tied_modalities=ties,
        ).build(specs)
        torch.manual_seed(0)
        outputs = model(batch, masking={"m": RandomMask(exact_ratio=True)})
        fast, slow = outputs["fast"]["m"]["patch"], outputs["slow"]["m"]["patch"]
        rows = [out["dim_indices"]["space"] for out in (fast, slow)]
        assert torch.equal(*rows) == bool(ties)
        assert torch.equal(fast["mask"][1:], slow["mask"][1:]) == bool(ties)
        assert not slow["mask"][0].any() and fast["mask"][0].any()  # fast leads
    for ties in ([{"fast"}], [{"fast", "slow"}, {"slow", "fast"}]):
        with pytest.raises(ValueError, match="disjoint groups"):
            PretrainedModel(tokenizers=tokenizers, tied_modalities=ties)
    with pytest.raises(ValueError, match="need tokenizers"):
        PretrainedModel(tokenizers=tokenizers, tied_modalities=[{"fast", "other"}])


def test_padded_samples_of_shorter_windows_are_invalid() -> None:
    # a window at a 1 s TR, and one at a 2 s TR padded to the same length
    times = torch.tensor([[0.0, 1, 2, 3, 4, 5], [0.0, 2, 4, 0, 0, 0]])
    flags = torch.tensor([[1.0] * 6, [1.0, 1, 1, 0, 0, 0]])
    batch = {
        "neuro": torch.randn(2, 3, 6),
        "neuro_time_positions": torch.stack([times, flags], -1),
    }
    # 2-sample patches: the partial one is real, at the time of its real sample
    pairs_valid = torch.tensor([[True, True, True], [True, True, False]])
    pairs_times = torch.tensor([[0.5, 2.5, 4.5], [1.0, 4.0, 0.0]])
    patching: dict[str, tp.Any]
    for patching, valid, patch_times in (
        ({"num_patches": "all"}, flags.bool(), times),
        ({"patch_size": 2}, pairs_valid, pairs_times),
    ):
        tokenizer = Tokenizer(
            extractor=Pulse(),
            patchifiers={
                "time": NonOverlapping(
                    dim=-1,
                    **patching,
                    position_extractor=SampleTimes(neuro=FmriExtractor()),
                    pos_embed=None,
                ),
            },
        )
        spec = FeatureSpec(kind="continuous", in_dim=3, shape=(3, 6))
        module = tokenizer.build(spec, modality="neuro", encoder_dim=8)
        patches = module.patchify(batch)
        assert torch.equal(module.token_validity(patches).tensor, valid)
        assert torch.equal(patches.dim_positions["time"][..., 0], patch_times)


def test_modality_dropout_omits_dropped_modalities_from_outputs() -> None:
    tokenizer = Tokenizer(
        extractor=Pulse(),
        patchifiers={
            "time": NonOverlapping(dim=-1, num_patches="all", pos_embed=None),
        },
    )
    module = PretrainedModel(
        tokenizers={"audio": tokenizer, "video": tokenizer},
        modality_dropout=1.0,
    ).build(
        {
            "audio": FeatureSpec(kind="continuous", in_dim=1, shape=(1, 3)),
            "video": FeatureSpec(kind="continuous", in_dim=1, shape=(1, 3)),
        }
    )
    data = {"audio": torch.randn(2, 1, 3), "video": torch.randn(2, 1, 3)}
    train_masking = {"train": module.config.train_masking}

    module.train()
    outputs = module(data, masking=train_masking)

    assert len(outputs) == 1
    assert set(outputs).issubset({"audio", "video"})

    module.eval()
    assert set(module(data, masking=train_masking)) == {"audio", "video"}


def test_encode_registers_returns_post_encoder_register_tokens() -> None:
    tokenizer = Tokenizer(
        extractor=Pulse(),
        patchifiers={
            "time": NonOverlapping(dim=-1, num_patches="all", pos_embed=None),
        },
    )
    module = PretrainedModel(
        tokenizers={"neuro": tokenizer},
        encoder=TitanTransformer(depth=1, heads=2, pos_embed="none"),
        encoder_dim=8,
        n_register_tokens=2,
    ).build({"neuro": FeatureSpec(kind="continuous", in_dim=1, shape=(1, 3))})
    module.eval()
    encoder_outputs: list[torch.Tensor] = []
    handle = module.encoder.register_forward_hook(
        lambda _module, _inputs, output: encoder_outputs.append(output)
    )

    registers = module.encode_registers({"neuro": torch.randn(3, 1, 3)})
    handle.remove()

    assert registers.shape == (3, 2, 8)
    torch.testing.assert_close(registers, encoder_outputs[0][:, -2:])


@pytest.mark.parametrize(
    "rank,shared_stage,n_params",
    [
        (None, "first", 2 * 3 * 8 * 2 + 2 * 3 * 2),  # subjects x patches x in x out, bias
        (3, "first", 8 * 3 + 2 * 3 * 3 * 2 + 2 * 3 * 2),  # shared down, per patch
        (3, "second", 2 * 3 * 8 * 3 + 2 * 3 * 3 + 3 * 2),  # per patch, shared up
    ],
)
def test_patch_layers_project_each_patch_with_its_own_weights(
    rank, shared_stage, n_params
) -> None:
    module = Tokenizer(
        extractor=Pulse(),
        patchifiers={
            "space": NonOverlapping(dim=1, patch_size=2),
            "time": NonOverlapping(dim=-1, patch_size=1),
        },
        targets=_patch(
            head=PatchLayers(
                dim="space", n_subjects=2, rank=rank, shared_stage=shared_stage
            )
        ),
    ).build(
        FeatureSpec(kind="continuous", in_dim=6, shape=(6, 4)),
        modality="neuro",
        encoder_dim=8,
    )
    hidden = torch.randn(1, 3, 4, 8)  # (batch, space, time, hidden)
    hidden[:, 1] = hidden[:, 0]  # the same token in the first two patches
    out = module.unembed(hidden, subject_ids=torch.tensor([1]))["patch"]
    assert out.shape == (1, 3, 4, 2)  # (batch, space, time, patch_size)
    assert not torch.allclose(out[:, 0], out[:, 1])  # one projection per patch
    head = module.heads["patch"].module
    assert sum(p.numel() for p in head.parameters()) == n_params
    with pytest.raises(ValueError, match="rank"):
        PatchLayers(shared_stage="second")


@pytest.mark.parametrize(
    "proj",
    [
        PatchLayers(dim="space"),
        PatchLayers(dim="space", rank=3, shared_stage="second"),
        PatchLayers(dim="space", n_subjects=2),
    ],
)
def test_patch_layers_project_sampled_patches_with_their_own_weights(proj) -> None:
    space: dict[str, tp.Any] = {"dim": 1, "num_patches": "all", "pos_embed": None}
    module = Tokenizer(
        extractor=Pulse(),
        patchifiers={
            "space": NonOverlapping(**space, num_sampled_patches=2),
            "time": NonOverlapping(dim=-1, patch_size=1),
        },
        input_proj=proj,
        targets=_patch(head=proj),
    ).build(
        FeatureSpec(kind="continuous", in_dim=24, shape=(6, 4)),
        modality="neuro",
        encoder_dim=8,
    )
    data, subject_ids = {"neuro": torch.randn(3, 6, 4)}, torch.tensor([0, 1, 1])
    patches = module.train().patchify(data, subsample=True)
    rows = patches.dim_indices["space"]
    assert rows.shape == (3, 2)
    batch = torch.arange(3)[:, None]
    skip = torch.rand(3, 2, 4) < 0.5  # (batch, sampled space, time)
    skip_nt = NamedTensor(skip, ("batch", "space", "time"))
    tokens = module.embed(patches, subject_ids, mask=skip_nt).tensor
    dense = module.embed(module.patchify(data), subject_ids).tensor[batch, :, rows]
    torch.testing.assert_close(tokens, dense.transpose(1, 2) * ~skip[:, None])
    hidden = torch.randn(3, 6, 4, 8)  # (batch, space, time, hidden): every patch
    kwargs: dict[str, tp.Any] = {"subject_ids": subject_ids}
    out = module.unembed(
        hidden[batch, rows], mask=skip, dim_indices=patches.dim_indices, **kwargs
    )["patch"]
    expected = module.unembed(hidden, **kwargs)["patch"][batch, rows][skip]
    torch.testing.assert_close(out, expected)
    params = list(module.heads["patch"].parameters())
    for grad, grad_expected in zip(
        torch.autograd.grad(out.sum(), params),
        torch.autograd.grad(expected.sum(), params),
    ):
        torch.testing.assert_close(grad, grad_expected)


@pytest.mark.parametrize("num_sampled_patches", [None, 2])
def test_time_offset_shifts_each_training_window_once(
    num_sampled_patches: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(42)
    hidden, n = 8, 3
    neuro = Tokenizer(
        extractor=Pulse(),
        patchifiers={
            "time": NonOverlapping(
                dim=-1,
                patch_size=2,
                num_sampled_patches=num_sampled_patches,
                pos_embed=pos_embedding.TimeInSeconds(
                    token_time="center", start_seconds=2.0
                ),
            )
        },
        input_proj=Mlp(),
    )
    stim = Tokenizer(
        extractor=Pulse(),
        patchifiers={
            "time": NonOverlapping(
                dim=-1,
                num_patches="all",
                position_extractor=SampleTimes(neuro=FmriExtractor()),
                pos_embed=pos_embedding.TimeInSeconds(),
            )
        },
        input_proj=Mlp(),
    )
    spec = FeatureSpec(kind="continuous", in_dim=2, shape=(2, 8), frequency=4.0)
    model = PretrainedModel(
        tokenizers={"neuro": neuro, "stim": stim},
        encoder=TitanTransformer(depth=1, heads=2, pos_embed="none"),
        decoder=TitanTransformer(depth=1, heads=2, pos_embed="none"),
        encoder_dim=hidden,
        decoder_dim=12,
        time_offset=TimeOffset(max_seconds=10.0),
    ).build({"neuro": spec, "stim": spec})
    stim_times = (torch.arange(8) / 4.0).expand(n, -1)
    batch = {
        "neuro": torch.randn(n, 2, 8),
        "stim": torch.randn(n, 2, 8),
        "stim_time_positions": torch.stack([stim_times, torch.ones_like(stim_times)], -1),
    }
    embedder = model.tokenizers["neuro"].encoder_pos_embeds["time"]
    assert isinstance(embedder, pos_embedding._TimeInSecondsEmbeddingModule)
    grid = embedder.coordinates(4, torch.device("cpu")) - embedder.start_seconds
    model.train()
    prepared = model._patchify_batch(batch, subsample=True)
    rows = prepared.patches["neuro"].dim_indices.get("time")
    if num_sampled_patches is not None:
        assert rows is not None
        assert (rows != torch.arange(num_sampled_patches)).any()
        grid = grid[rows]
    shifted = model._offset_times(prepared)
    times = shifted.patches["neuro"].dim_positions["time"]
    shift = times[..., 0] - grid
    torch.testing.assert_close(shift, shift[:, :1].expand_as(shift))
    assert ((shift >= 0) & (shift < 10)).all() and shift[:, 0].std() > 0
    stim_shift = shifted.patches["stim"].dim_positions["time"][..., 0] - stim_times
    torch.testing.assert_close(stim_shift, shift[:, :1].expand_as(stim_shift))
    length = times.shape[1]
    tokens = NamedTensor(
        torch.zeros(n, length, hidden), ("batch", "time", "hidden"), {"time": times}
    )
    expected = embedder.embedding((grid + shift[:, :1] + 2.0).reshape(-1))
    torch.testing.assert_close(
        embedder.add(tokens, "time").tensor, expected.reshape(n, length, hidden)
    )

    seen: dict[nn.Module, torch.Tensor] = {}
    original = type(embedder).add

    def capture(
        module: pos_embedding._TimeInSecondsEmbeddingModule,
        tokens: NamedTensor,
        dim_name: str,
    ) -> NamedTensor:
        seen[module] = tokens.dim_positions[dim_name]
        return original(module, tokens, dim_name)

    monkeypatch.setattr(type(embedder), "add", capture)
    model(batch, masking={"m": RandomMask()})
    for tokenizer in model.tokenizers.values():
        torch.testing.assert_close(
            seen[tokenizer.encoder_pos_embeds["time"]],
            seen[tokenizer.decoder_pos_embeds["time"]],
        )
    model.eval()
    prepared = model._patchify_batch(batch)
    assert model._offset_times(prepared) is prepared
