# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import pytest
import torch

from neuralbench import registry
from neuraltrain.models.base import (
    BaseBrainModelConfig,
    BaseModelConfig,
    BrainModelBuildContext,
)

TASK_MODELS = [
    "fnirsnet",
    "fnirs_transformer",
    "fnirs_pret",
    "fnirs4d",
    "fnirs_cnn1d",
    "chromoformer",
]
PAIRS_BY_NAME = ["fnirs_transformer", "fnirs_pret", "fnirs4d"]
#: frequency, window, channel_positions width (None: none), random-init update
FMS: dict[str, tuple[float, int, int | None, dict[str, tp.Any]]] = {
    "mtrenirs": (10.0, 100, 3, {"checkpoint": None}),
    "geonirs": (5.0, 50, 6, {"pretrained": False}),
    "jung_mae": (5.0, 50, 3, {"pretrained": False}),
}
CH_NAMES = [f"S{i}_D{i} {chromo}" for chromo in ("hbo", "hbr") for i in range(6)]
_N_PAIRS = len(CH_NAMES) // 2
LAYOUTS = {
    "interleaved": torch.arange(len(CH_NAMES)).view(2, -1).T.flatten(),
    # HbR before HbO in each pair, as some SNIRF files list them
    "interleaved_hbr_first": torch.arange(len(CH_NAMES)).view(2, -1).flip(0).T.flatten(),
    # HbR block in another pair order: only the names tell which HbR goes with which HbO
    "stacked_hbr_shuffled": torch.cat(
        [torch.arange(_N_PAIRS), _N_PAIRS + torch.arange(_N_PAIRS).flip(0)]
    ),
}


def _build(
    model: str,
    ch_names: list[str] = CH_NAMES,
    n_times: int | None = None,
    frequency: float | None = None,
    n_outputs: int | None = None,
    random_init: bool = True,
    **update: tp.Any,
) -> torch.nn.Module:
    """*model* from its yaml (``update`` applied); a foundation model at its own
    frequency and window and, with *random_init*, without its checkpoint."""
    brain = dict(registry.load_model_config(model)["brain_model_config"])
    brain.pop("=replace=", None)
    config = BaseModelConfig.model_validate(brain)
    assert isinstance(config, BaseBrainModelConfig)
    fm_frequency, fm_n_times, _, random = FMS.get(model, (5.0, 80, None, {}))
    if random_init:
        update = random | update
    ctx = BrainModelBuildContext(
        n_spatial_locations=len(ch_names),
        n_temporal_samples=n_times or fm_n_times,
        n_outputs=n_outputs,
        frequency=frequency or fm_frequency,
        ch_names=ch_names,
    )
    return config.model_copy(update=update).build_from_context(ctx).eval()


def _fm_inputs(
    model: str, n: int, dtype: torch.dtype = torch.float32
) -> dict[str, torch.Tensor]:
    _, n_times, n_pos, _ = FMS[model]
    inputs = {"x": torch.randn(n, len(CH_NAMES), n_times, dtype=dtype)}
    if n_pos is not None:
        positions = torch.rand(n, len(CH_NAMES), n_pos, dtype=dtype) * 0.1
        positions[min(1, n - 1), [0, _N_PAIRS]] = -0.1  # one pair without a position
        inputs["channel_positions"] = positions
    return inputs


@pytest.mark.parametrize("model", TASK_MODELS)
@pytest.mark.parametrize("n_times", [50, 80])  # the 10 s and 16 s windows at 5 Hz
def test_fnirs_model_builds_from_its_yaml(model: str, n_times: int) -> None:
    net = _build(model, n_times=n_times, n_outputs=2)
    out = net(torch.randn(3, len(CH_NAMES), n_times))
    assert out.shape == (3, 2)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("model", PAIRS_BY_NAME)
def test_fnirs_model_pairs_chromophores_by_name(model: str, layout: str) -> None:
    perm = LAYOUTS[layout]
    x = torch.randn(3, len(CH_NAMES), 80)
    stacked = _build(model, n_outputs=2)
    permuted = _build(model, [CH_NAMES[i] for i in perm], n_outputs=2)
    permuted.load_state_dict(stacked.state_dict())
    torch.testing.assert_close(stacked(x), permuted(x[:, perm]))


def test_fnirs_model_rejects_unpaired_names() -> None:
    with pytest.raises(ValueError, match="matching '<pair> hbo'"):
        _build("fnirs_transformer", CH_NAMES[:-1] + ["S9_D9 hbr"])


def test_mtrenirs_encoder_tokens() -> None:
    model = _build("mtrenirs", n_times=200)
    positions = torch.rand(2, len(CH_NAMES), 3) * 0.1
    positions[1, 0] = -0.1  # INVALID_VALUE: a channel without a position
    out = model(torch.randn(2, len(CH_NAMES), 200), channel_positions=positions)
    assert out.shape == (2, 2 * len(CH_NAMES), 128)  # 2 windows of 10 s x channels
    assert torch.isfinite(out).all()
    assert out[1, 0].abs().sum() == 0  # its tokens are masked out


def test_mtrenirs_positions_snap_to_the_10_05_montage() -> None:
    from neuraltrain.models.fnirs import _positions_1005, align_to_1005

    reference = _positions_1005().double()
    # the montage, shrunk, shifted and padded, snaps back onto itself
    moved = reference * 0.8 + torch.tensor([0.01, -0.02, 0.03], dtype=torch.float64)
    padded = torch.cat([moved, torch.full((5, 3), -0.1, dtype=torch.float64)])
    valid = torch.arange(len(padded)) < len(reference)
    out = align_to_1005(padded[None], valid[None], reference)[0]
    torch.testing.assert_close(out[: len(reference)], reference)


@pytest.mark.parametrize(
    ("model", "update", "dim"),
    [
        ("geonirs", {}, 64),
        ("geonirs", {"variant": "large"}, 128),
        ("jung_mae", {}, 192 + 64),
        ("jung_mae", {"pair_code_dim": 0}, 192),
    ],
)
def test_geonirs_family_tokens(model: str, update: dict, dim: int) -> None:
    net = _build(model, **update)
    inputs = _fm_inputs(model, 2)
    with torch.no_grad():
        out = net(**inputs)
    # GeoNIRS: chromophore x latent source x patch; Jung-MAE: pair x patch
    n_tokens = 2 * 16 * 5 if model == "geonirs" else _N_PAIRS * 5
    assert out.shape == (2, n_tokens, dim)
    assert out.isfinite().all()
    # HbO/HbR are paired by name: the channel order does not matter
    perm = LAYOUTS["interleaved_hbr_first"]
    shuffled = _build(model, [CH_NAMES[i] for i in perm], **update)
    # the weights, not the layout-derived chromophore index
    weights = {k: v for k, v in net.state_dict().items() if k != "chromophore_idx"}
    shuffled.load_state_dict(weights, strict=False)
    permuted = {k: v[:, perm] for k, v in inputs.items()}
    with torch.no_grad():
        torch.testing.assert_close(shuffled(**permuted), out)


def test_geonirs_center_positions() -> None:
    inputs = _fm_inputs("geonirs", 1)
    pos = inputs["channel_positions"]
    moved = torch.where(pos == -0.1, pos, pos + 0.05)  # the whole montage moved
    for center in (True, False):
        net = _build("geonirs", center_positions=center)
        with torch.no_grad():
            same = torch.allclose(net(**inputs), net(inputs["x"], moved), atol=1e-4)
        assert same == center  # False: the positions come centered already


def test_jung_mae_tokens_carry_their_pair_code() -> None:
    from braindecode.functional import sinusoidal_positional_encoding

    net = _build("jung_mae")
    x = _fm_inputs("jung_mae", 1)["x"]  # no positions: every pair present
    with torch.no_grad():
        code = net(x).unflatten(1, (_N_PAIRS, -1))[0, ..., 192:]
    expected = sinusoidal_positional_encoding(_N_PAIRS, 64)[:, None].expand_as(code)
    torch.testing.assert_close(code, expected)


def test_jung_mae_leaves_out_pairs_without_a_position() -> None:
    net = _build("jung_mae")
    inputs = _fm_inputs("jung_mae", 2)  # sample 1: pair 0 without a position
    with torch.no_grad():
        tokens = net(**inputs).unflatten(1, (_N_PAIRS, -1))
        inputs["x"][1, [0, _N_PAIRS]] = 0.0  # the zeros of a slot its recording lacks
        zeroed = net(**inputs).unflatten(1, (_N_PAIRS, -1))
    assert not tokens[1, 0].any() and tokens[0, 0].any()
    torch.testing.assert_close(zeroed, tokens, rtol=0, atol=0, msg="slot content read")
    with torch.no_grad():  # a dataset without positions: every channel is read
        unmasked = net(inputs["x"]).unflatten(1, (_N_PAIRS, -1))
        # sample 0: a recording without any position
        inputs["channel_positions"][0] = -0.1
        mixed = net(**inputs).unflatten(1, (_N_PAIRS, -1))
    torch.testing.assert_close(unmasked[0], tokens[0], rtol=0, atol=0)
    torch.testing.assert_close(mixed, tokens, rtol=0, atol=0)  # sample 1 still masked


@pytest.mark.parametrize("model", ["geonirs", "jung_mae"])
def test_geonirs_family_chunked_batch_matches_one_call(
    model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from neuraltrain.models import fnirs

    # float64: float32 kernels round differently at some batch sizes (1e-5)
    net = _build(model).double()
    inputs = _fm_inputs(model, 5, torch.float64)
    calls: list[int] = []
    encode: tp.Callable[..., torch.Tensor] = net._encode  # type: ignore[assignment]

    def counted(*args: torch.Tensor) -> torch.Tensor:
        calls.append(len(args[0]))
        return encode(*args)

    with torch.no_grad():
        whole = net(**inputs)
        # 6 pairs: at most 2 samples per call, so 3 calls of 2, 2 and 1
        monkeypatch.setattr(fnirs, "_MAX_ATTENTION_BATCH", 12)
        monkeypatch.setattr(net, "_encode", counted)
        chunked = net(**inputs)
    assert calls == [2, 2, 1]
    # CPU reductions depend on the batch size (~1e-15); a chunking bug is O(1)
    torch.testing.assert_close(chunked, whole, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("model", FMS)
def test_fm_lora_targets_are_linears_the_encoder_runs(model: str) -> None:
    peft = pytest.importorskip("peft")
    from neuralbench.modules import LoraConfig

    net = _build(model)
    linears = {n for n, m in net.named_modules() if isinstance(m, torch.nn.Linear)}
    targets = registry.load_model_config(model)["downstream_model_wrapper"][
        "lora_target_modules"
    ]
    wrapped = peft.get_peft_model(net, LoraConfig().build(target_modules=targets))
    names = {
        name.removeprefix("base_model.model.")
        for name, module in wrapped.named_modules()
        if isinstance(module, peft.tuners.lora.LoraLayer)
    }
    for target in targets:
        assert any(n == target or n.endswith("." + target) for n in names), target
    if model == "mtrenirs":  # the blocks' attention and feed-forward, not the embedding
        assert names == {n for n in linears if ".encoder.blocks." in n}


@pytest.mark.parametrize(
    ("model", "update"),
    [
        ("mtrenirs", {}),
        ("geonirs", {}),
        ("geonirs", {"variant": "large"}),
        ("jung_mae", {}),
    ],
)
def test_fm_checkpoints(model: str, update: dict) -> None:
    if update.get("variant") == "large":  # 98 MB: only when already in the cache
        from huggingface_hub import try_to_load_from_cache

        from neuraltrain.models.fnirs import _GEONIRS_CHECKPOINTS

        repo, revision = _GEONIRS_CHECKPOINTS["large"]
        if not isinstance(
            try_to_load_from_cache(repo, "model.safetensors", revision=revision), str
        ):
            pytest.skip("GeoNIRS-Large not in the Hugging Face cache")
    try:
        net = _build(model, random_init=False, **update)
    except OSError as exc:  # offline
        pytest.skip(f"{model} checkpoint not downloadable: {exc}")
    frequency = FMS[model][0]
    with pytest.raises(ValueError, match=f"pretrained at {frequency} Hz"):
        _build(model, frequency=2 * frequency, random_init=False, **update)
    with torch.no_grad():
        assert net(**_fm_inputs(model, 2)).isfinite().all()
