# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import subprocess
import sys

import pytest
import torch

from .transformer import TitanTransformer

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, heads", [(64, 2), (66, 2), (512, 1)])  # flash, SDPA x2
def test_tokens_attend_both_ways_over_the_valid_tokens_of_their_row(
    device: str, dim: int, heads: int
) -> None:
    torch.manual_seed(0)
    config = TitanTransformer(depth=2, heads=heads, pos_embed="none")
    model = config.build(dim).to(device).eval()
    x = torch.randn(4, 6, dim, device=device)
    mask = torch.tensor(
        [[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 1, 1]],
        dtype=torch.bool,
        device=device,
    )
    atol, rtol = (1e-5, 1e-4) if device == "cpu" else (3e-2, 0.0)
    out = model(x, mask=mask)
    for row in (0, 1, 3):
        alone = model(x[row : row + 1, mask[row]])[0]
        torch.testing.assert_close(out[row, mask[row]], alone, atol=atol, rtol=rtol)
    assert not out[~mask].any(), "padded tokens must output zeros"
    later = x.clone()
    later[0, -1] = torch.randn(dim)
    msg = "the first token must attend to later ones"
    assert not torch.allclose(model(later, mask=mask)[0, 0], out[0, 0]), msg


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, heads", [(64, 2), (68, 2)])  # flash, SDPA
def test_causal_tokens_ignore_later_ones(device: str, dim: int, heads: int) -> None:
    torch.manual_seed(0)
    model = TitanTransformer(depth=2, heads=heads, causal=True).build(dim)
    model = model.to(device).eval()
    x = torch.randn(1, 6, dim, device=device)
    later = x.clone()
    later[0, -1] = torch.randn(dim)
    out, out_later = model(x), model(later)
    torch.testing.assert_close(out[0, :-1], out_later[0, :-1])
    assert not torch.allclose(out[0, -1], out_later[0, -1])


@pytest.mark.parametrize("pos_embed", ["none", "sinusoidal", "rotary"])
def test_positions_are_embedded_unless_pos_embed_is_none(pos_embed):
    torch.manual_seed(0)
    model = TitanTransformer(depth=1, heads=2, pos_embed=pos_embed).build(64).eval()
    x, perm = torch.randn(1, 6, 64), torch.randperm(6)
    equivariant = torch.allclose(model(x[:, perm]), model(x)[:, perm], atol=1e-5)
    assert equivariant == (pos_embed == "none")


def test_heads_must_split_dim_into_even_sizes_with_rotary() -> None:
    with pytest.raises(ValueError, match="even size"):
        TitanTransformer(heads=2).build(66)
    TitanTransformer(heads=2, pos_embed="none").build(66)


def test_neuraltrain_imports_without_torchtitan() -> None:
    code = "import sys; sys.modules['torchtitan'] = None; import neuraltrain"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    msg = "torchtitan imports triton (no macOS wheels): only build() may import it"
    assert not result.returncode, f"{msg}\n{result.stderr[-2000:]}"


@pytest.mark.parametrize("flash", [True, False])
def test_varlen_only_with_flash_attention(
    monkeypatch: pytest.MonkeyPatch, flash: bool
) -> None:
    """On an Ampere GPU, varlen_attn only if the torch build has FlashAttention
    (the Windows wheels have none: varlen_attn raises), SDPA otherwise."""
    _titan = pytest.importorskip("neuraltrain.models._titan")  # needs torchtitan
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 6))
    monkeypatch.setattr(
        torch.backends.cuda, "is_flash_attention_available", lambda: flash
    )
    assert _titan._flash_varlen(torch.device("cuda")) is flash
    assert not _titan._flash_varlen(torch.device("cpu"))
