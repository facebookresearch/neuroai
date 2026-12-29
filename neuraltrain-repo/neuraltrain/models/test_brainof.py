# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from . import brainof, test_models
from .brainof import BrainOF, NtBrainOF, _convert_state_dict

PRETRAINED_NAME = "han-ning/Brain-OF-Base"
PRETRAINED_FILENAME = "brainof_base_50M_A22M.pth"


@pytest.fixture(scope="module")
def base() -> BrainOF:
    torch.manual_seed(0)
    return BrainOF("base").eval()


@pytest.mark.parametrize("n_chans,n_times", [(5, 130), (19, 7), (1, 64)])
def test_forward_shape(base: BrainOF, n_chans: int, n_times: int) -> None:
    with torch.no_grad():
        out = base(torch.randn(2, n_chans, n_times))
    assert out.shape == (2, brainof.N_LATENTS, 256)
    assert torch.isfinite(out).all()


def test_tokenize_centres_the_window_in_whole_patches(base: BrainOF) -> None:
    x = torch.randn(1, 3, 70)
    tokens, mask, pos = base.tokenize(x)
    # 70 samples: 2 patches, 58 zeros split 29 left / 29 right, channel-major
    assert tokens.shape == (1, 6, brainof.PATCH_SIZE)
    zscored = (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True, correction=0)
    torch.testing.assert_close(tokens.reshape(1, 3, -1)[..., 29:99], zscored)
    assert not tokens.reshape(1, 3, -1)[..., :29].any()
    assert mask.all() and pos.tolist() == [[0, 1, 2, 3, 4, 5]]


def test_zero_channels_are_masked_as_if_dropped(base: BrainOF) -> None:
    x = torch.randn(2, 6, 150)
    padded = torch.cat([x[:, :2], torch.zeros(2, 2, 150), x[:, 2:]], dim=1)
    _, mask, pos = base.tokenize(padded)
    assert not mask[:, 6:12].any(), "3 patches per channel"
    assert pos[0, 12].item() == 6, "next valid channel takes the free positions"
    with torch.no_grad():
        torch.testing.assert_close(base(padded), base(x), atol=1e-5, rtol=1e-4)


def test_zero_channels_masked_in_place(base: BrainOF) -> None:
    x = torch.randn(2, 6, 150)
    padded = torch.cat([x[:, :2], torch.zeros(2, 2, 150), x[:, 2:]], dim=1)
    in_place = BrainOF("base", zero_channels="mask").eval()
    in_place.load_state_dict(base.state_dict())
    _, mask, pos = in_place.tokenize(padded)
    assert not mask[:, 6:12].any()  # 3 patches per channel
    assert pos[0, 12].item() == 12  # the next region keeps its own row's positions
    torch.testing.assert_close(pos, torch.arange(24).expand(2, -1))
    with torch.no_grad():  # without zero channels, both layouts agree
        torch.testing.assert_close(in_place(x), base(x))


def test_normalization_and_reference_invariances(base: BrainOF) -> None:
    x = torch.randn(1, 4, 100)
    with torch.no_grad():
        out = base(x)
        scaled = (x + 5) * torch.tensor([1e-2, 3.0, 50.0, 1.0])[:, None]
        torch.testing.assert_close(
            base(scaled), out, atol=1e-4, rtol=1e-3, msg="gains/offsets must not matter"
        )
        car = BrainOF("base", common_average_reference=True).eval()
        car.load_state_dict(base.state_dict())
        common = torch.randn(1, 1, 100)
        torch.testing.assert_close(
            car(x + common), car(x), atol=1e-4, rtol=1e-3, msg="must ignore common signal"
        )
        raw = BrainOF("base", normalize=False).eval()
        raw.load_state_dict(base.state_dict())
        assert not torch.allclose(raw(2 * x), raw(x))


def test_upstream_checkpoint_layout() -> None:
    model = BrainOF("base")
    state = model.state_dict()
    # names and shapes of the upstream MTFM encoder (models/transformer.py)
    expected = {
        "patch_embed.conv1.weight": (4, 1, 1, 3),
        "patch_embed.norm1.weight": (64,),
        "arness.latents": (128, 256),
        "arness.ARNESSLayers.0.attn.to_kv.weight": (512, 256),
        "arness.ARNESSLayers.3.attn.rope.freqs": (16,),
        "arness.ARNESSLayers.3.ffn.router.probs_correction_bias": (8,),
        "DintTransformerEncoder.0.attn.lambda_qk": (128,),
        "DintTransformerEncoder.11.ffn.experts.7.w1g.weight": (704, 256),
        "DintTransformerEncoder.11.ffn.shared_experts.w1g.weight": (1408, 256),
        "DintTransformerEncoder.11.ls2.gamma": (1, 1, 256),
        "norm.weight": (256,),
    }
    assert {k: tuple(state[k].shape) for k in expected} == expected
    assert len(state) == 499, "the 515 upstream encoder keys but the 16 router counts"
    encoder_params = sum(p.numel() for p in model.parameters())
    assert round(encoder_params / 1e6, 1) == 47.5, "'Total parameters' of the README"

    upstream = {f"encoder.{k}": v.clone() for k, v in state.items()}
    upstream["encoder.DintTransformerEncoder.0.ffn.router.counts"] = torch.zeros(8)
    upstream["decoder.latents"] = torch.zeros(2048, 256)
    upstream["decoder_proj.weight"] = torch.zeros(64, 256)
    converted = _convert_state_dict({"model": upstream, "epoch": 149})
    BrainOF("base").load_state_dict(converted)  # strict: no missing or extra key
    with pytest.raises(KeyError, match="Unexpected"):
        _convert_state_dict({"model": {"head.weight": torch.zeros(2, 256)}})


def test_build_errors_and_warnings(caplog: pytest.LogCaptureFixture) -> None:
    with pytest.raises(ValueError, match="encoder-only"):
        NtBrainOF().build(n_spatial_locations=4, n_temporal_samples=200, n_outputs=2)
    NtBrainOF().build(n_spatial_locations=306, n_temporal_samples=400)
    assert "2142 tokens" in caplog.text, "306 sensors x 7 patches"


@test_models.requires_cached(PRETRAINED_NAME, PRETRAINED_FILENAME)
def test_pretrained_matches_upstream() -> None:
    model = NtBrainOF(from_pretrained_name=PRETRAINED_NAME).build(
        n_spatial_locations=19, n_temporal_samples=200
    )
    reference = BrainOF("base")
    weights = dict(model.named_parameters())
    # strict load, and no tensor left at initialization
    for name, param in reference.named_parameters():
        if name != "norm.weight":  # never trained: ones, as initialized
            assert not torch.equal(param, weights[name]), name
    torch.manual_seed(0)
    with torch.no_grad():
        out = model.eval()(torch.randn(1, 19, 200))
    assert out.shape == (1, brainof.N_LATENTS, 256)
    # upstream DintTransformer embedding (latent mean) on its DataTransform's input
    expected = [0.188973, 0.323482, -0.147541, -0.12595, 0.013517, -0.216021]
    torch.testing.assert_close(
        out.mean(1)[0, :6], torch.tensor(expected), atol=1e-5, rtol=1e-4
    )
