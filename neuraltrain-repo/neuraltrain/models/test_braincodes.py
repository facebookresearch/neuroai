# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import pytest
import torch

from . import braincodes
from .braincodes import (
    BioCodecTokenizer,
    BrainCodesBackbone,
    BrainCodesEncoder,
    NtBrainCodes,
    position_code,
)
from .common import INVALID_POS_VALUE, weights_cache


def _positions(n_chans: int, batch: int = 2, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    pos = torch.randn(n_chans, 3, generator=gen) * 0.06  # head-sized, in meters
    return pos.expand(batch, n_chans, 3).clone()


@pytest.fixture(scope="module")
def encoder() -> BrainCodesEncoder:
    torch.manual_seed(0)
    model = NtBrainCodes(pretrained=False, code_cache_gb=0).build(
        n_spatial_locations=8, n_temporal_samples=500
    )
    assert isinstance(model, BrainCodesEncoder)
    return model.eval()


@pytest.mark.parametrize(
    "n_chans,n_times,n_tokens", [(8, 250, 1), (5, 1250, 5), (3, 100, 1)]
)
def test_forward_shape(
    encoder: BrainCodesEncoder, n_chans: int, n_times: int, n_tokens: int
) -> None:
    with torch.no_grad():
        out = encoder(
            torch.randn(2, n_chans, n_times), channel_positions=_positions(n_chans)
        )
    # 5 bottleneck steps of 128 per token, then the 64-value position / time code
    assert out.shape == (2, n_chans, n_tokens, 5 * 128 + 64)
    assert torch.isfinite(out).all()


def test_codes(encoder: BrainCodesEncoder) -> None:
    with torch.no_grad():
        codes = encoder.tokenizer(torch.randn(2, 3, 250))
    # 12-sample hop (strides 2, 2, 3): 21 steps for 1 s at 250 Hz; 6 codebooks of 256
    assert codes.shape == (2, 3, 21, 6)
    assert codes.min() >= 0 and codes.max() < 256


def test_unplaced_channels_are_dropped(encoder: BrainCodesEncoder) -> None:
    x, pos = torch.randn(2, 6, 250), _positions(6)
    padded_pos = torch.cat([pos, torch.full((2, 2, 3), INVALID_POS_VALUE)], dim=1)
    padded_x = torch.cat([x, torch.randn(2, 2, 250)], dim=1)
    with torch.no_grad():
        torch.testing.assert_close(
            encoder(padded_x, channel_positions=padded_pos),
            encoder(x, channel_positions=pos),
        )


def test_montages_run_separately(encoder: BrainCodesEncoder) -> None:
    x = torch.randn(2, 4, 250)
    pos = torch.cat([_positions(4, 1, seed=0), _positions(4, 1, seed=1)])
    with torch.no_grad():
        both = encoder(x, channel_positions=pos)
        first = encoder(x[:1], channel_positions=pos[:1])
        second = encoder(x[1:], channel_positions=pos[1:])
    torch.testing.assert_close(both, torch.cat([first, second]))


def test_montages_of_different_sizes(encoder: BrainCodesEncoder) -> None:
    big, small = _positions(6, 1, seed=0), _positions(4, 1, seed=1)
    pos = torch.full((2, 6, 3), INVALID_POS_VALUE)
    pos[0], pos[1, :4] = big[0], small[0]
    x = torch.randn(2, 6, 250)
    with torch.no_grad():
        out = encoder(x, channel_positions=pos)
        torch.testing.assert_close(out[:1], encoder(x[:1], channel_positions=big))
        torch.testing.assert_close(
            out[1:, :4], encoder(x[1:, :4], channel_positions=small)
        )
    assert (out[1, 4:] == 0).all(), "padding slots are all-zero tokens"


def test_position_code() -> None:
    coords = torch.rand(5, 3) - 0.5
    code = position_code(coords, n_tokens=3)
    assert code.shape == (5, 3, 6 * 8 + 16)
    torch.testing.assert_close(code, position_code(coords, n_tokens=3))  # fixed
    space, time = code[..., :48], code[..., 48:]
    assert torch.equal(space[:, 0], space[:, 2]), "one position code per channel"
    assert not torch.equal(space[0, 0], space[1, 0]), "channels differ"
    assert torch.equal(time[0], time[4]), "one time code per token"
    assert not torch.equal(time[0, 0], time[0, 1]), "tokens differ"
    no_code = NtBrainCodes(pretrained=False, position_code=False, code_cache_gb=0).build(
        n_spatial_locations=4, n_temporal_samples=250
    )
    with torch.no_grad():
        out = no_code.eval()(torch.randn(1, 4, 250), channel_positions=_positions(4, 1))
    assert out.shape[-1] == 5 * 128


def test_frozen_codec_and_backbone_mode(encoder: BrainCodesEncoder) -> None:
    assert not any(p.requires_grad for p in encoder.tokenizer.parameters())
    x, pos = torch.randn(1, 3, 250), _positions(3, 1)
    try:
        encoder.train()
        for p in encoder.backbone.parameters():
            p.requires_grad_(False)
        encoder(x, channel_positions=pos)
        assert not encoder.backbone.training, "a frozen backbone runs without dropout"
        for p in encoder.backbone.parameters():
            p.requires_grad_(True)
        encoder(x, channel_positions=pos)
        assert encoder.backbone.training
        assert not encoder.tokenizer.training, "the codec stays in eval mode"
    finally:
        encoder.eval()


def test_code_cache_matches_recompute(encoder: BrainCodesEncoder) -> None:
    cached = BrainCodesEncoder(
        encoder.tokenizer, encoder.backbone, code_cache_gb=1
    ).eval()
    x, pos = torch.randn(3, 4, 250), _positions(4, 3)
    with torch.no_grad():
        first = cached(x, channel_positions=pos)
        assert len(cached._codes) == 3
        torch.testing.assert_close(
            cached(x, channel_positions=pos), first
        )  # from the cache
        torch.testing.assert_close(encoder(x, channel_positions=pos), first)


def test_upstream_checkpoint_layout(tmp_path: Path) -> None:
    tokenizer, backbone = BioCodecTokenizer(), BrainCodesBackbone()
    codec = {f"_orig_mod.{k}": v.clone() for k, v in tokenizer.state_dict().items()}
    codec["_orig_mod.decoder.model.0.conv.conv.bias"] = torch.zeros(256)
    for name, shape in [
        ("inited", (1,)),
        ("cluster_size", (256,)),
        ("embed_avg", (256, 16)),
    ]:
        codec[f"_orig_mod.quantizer.vq.layers.0._codebook.{name}"] = torch.zeros(shape)
    torch.save({"model_state_dict": codec}, tmp_path / "biocodec_ckpt.pt")
    # the released BrainCodes file: the encoder plus its pretraining-only entries
    model = {k: v.clone() for k, v in backbone.state_dict().items()}
    model["mask_emb"] = torch.zeros(128)
    model["heads.freq.weight"] = torch.zeros(4, 128)
    model["recon_head.weight"] = torch.zeros(256, 128)
    torch.save({"model": model, "arch": {}, "step": 0}, tmp_path / "braincodes.pt")
    BioCodecTokenizer().load_released(tmp_path / "biocodec_ckpt.pt")  # strict loads
    BrainCodesBackbone().load_released(tmp_path / "braincodes.pt")
    assert sum(p.numel() for p in backbone.parameters()) == 1_877_312, (
        "the model card's count"
    )


_CACHED = all(
    (weights_cache("braincodes") / url.rsplit("/", 1)[-1]).exists()
    for url in (braincodes._BRAINCODES_URL, braincodes._BIOCODEC_URL)
)


@pytest.mark.skipif(not _CACHED, reason="BrainCodes checkpoints not cached locally")
def test_pretrained_matches_upstream() -> None:
    model = NtBrainCodes(code_cache_gb=0).build(
        n_spatial_locations=4, n_temporal_samples=500
    )
    assert isinstance(model, BrainCodesEncoder)
    torch.manual_seed(0)
    x = torch.randn(1, 4, 500)
    pos = torch.tensor(
        [[[-0.05, 0.0, 0.05], [0.05, 0.0, 0.05], [0.0, 0.06, 0.04], [0.0, -0.06, 0.04]]]
    )
    with torch.no_grad():
        out = model.eval()(x, channel_positions=pos)
        codes = model.tokenizer(x)
    assert out.shape == (1, 4, 2, 704)
    # upstream BioCodecTokenizer.tokenize and BrainCodes bottleneck on the same input
    assert codes[0, 0, :2].tolist() == [
        [238, 152, 14, 17, 116, 229],
        [203, 245, 46, 79, 247, 138],
    ]
    expected = [1.579934, 1.015651, 2.810172, -4.694838, -1.729736, 0.4217]
    torch.testing.assert_close(
        out[0, :, :, :640].mean(dim=(0, 1))[:6],
        torch.tensor(expected),
        atol=1e-4,
        rtol=1e-4,
    )
