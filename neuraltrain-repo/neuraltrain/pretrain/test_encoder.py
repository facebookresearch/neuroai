# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import copy
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from neuralset.extractors import Pulse
from neuraltrain.models.transformer import TitanTransformer

from . import encoder
from .model import PretrainedModel
from .patching import NonOverlapping
from .tokenizer import Tokenizer
from .utils import FeatureSpec


def _config(name: str, space: dict) -> dict:
    tokenizers = {"fnirs": {"patchifiers": {"space": space}}}
    return {"brain_model_config": {"name": name, "tokenizers": tokenizers}}


def test_older_runs_load_their_model_name() -> None:
    config = _config("JointModel", {"name": "NonOverlapping", "dim": 1})
    assert (
        encoder.upgrade_config(config)["brain_model_config"]["name"] == "PretrainedModel"
    )
    assert config["brain_model_config"]["name"] == "JointModel", "the input is kept"


def test_older_checkpoints_load_their_fnirs_pairs() -> None:
    space = {
        "name": "SourceDetectorPairs",
        "dim": 1,
        "num_sampled_patches": None,
        "pairs_per_patch": 2,
        "num_pairs": 128,
        "eval_num_pairs": 100,
    }
    brain = encoder.upgrade_config(_config("PretrainedModel", space))[
        "brain_model_config"
    ]
    assert brain["tokenizers"]["fnirs"]["patchifiers"]["space"] == {
        "name": "SourceDetectorPairs",
        "dim": 1,
        "num_sampled_patches": 64,
        "pairs_per_patch": 2,
    }


def test_older_checkpoints_load_their_tied_modalities() -> None:
    config = _config("PretrainedModel", {"name": "NonOverlapping", "dim": 1})
    for ties, groups in [
        ({}, []),
        ({"ieeg_highgamma": "ieeg"}, [["ieeg", "ieeg_highgamma"]]),
    ]:
        config["brain_model_config"]["tied_modalities"] = ties
        assert (
            encoder.upgrade_config(config)["brain_model_config"]["tied_modalities"]
            == groups
        )


def test_a_release_drops_its_former_fields(tmp_path: Path) -> None:
    pos_embed = {"name": "MegSensorEmbeddings", "encoding": "xyz"}
    space = {"name": "NonOverlapping", "dim": 1, "pos_embed": pos_embed}
    expected = _config("PretrainedModel", space)
    released = copy.deepcopy(expected)
    tokenizer = released["brain_model_config"]["tokenizers"]["fnirs"]
    tokenizer.update(loss={"name": "MSELoss"}, quantizer=None, target_normalization=True)
    tokenizer["patchifiers"]["space"]["pos_embed"]["n_name_buckets"] = 4096
    (tmp_path / "config.json").write_text(json.dumps(released), "utf8")
    assert encoder.read_release_config(tmp_path) == expected


def test_a_release_rebuilds_the_model_of_its_checkpoint(tmp_path: Path) -> None:
    tokenizer = Tokenizer(
        extractor=Pulse(),
        patchifiers={"time": NonOverlapping(dim=-1, num_patches="all", pos_embed=None)},
    )
    config = PretrainedModel(
        tokenizers={"eeg": tokenizer, "stim": tokenizer},
        encoder=TitanTransformer(depth=1, heads=2, pos_embed="none"),
        encoder_dim=8,
    )
    spec = FeatureSpec(kind="continuous", in_dim=1, shape=(1, 4))
    model = config.build({"eeg": spec, "stim": spec})
    brain = config.model_dump(mode="json")
    specs = {name: spec.model_dump(mode="json") for name in ("eeg", "stim")}
    run, release = tmp_path / "run", tmp_path / "release"
    run.mkdir()
    release.mkdir()
    state = model.state_dict()
    checkpoint = {
        "model_build_args": {"feature_specs": specs},
        "state_dict": {f"model.{key}": value for key, value in state.items()},
    }
    torch.save(checkpoint, run / "best.ckpt")
    release_config = {"brain_model_config": brain, "feature_specs": specs}
    (release / "config.json").write_text(json.dumps(release_config), "utf8")
    save_file(state, release / "model.safetensors")
    assert encoder.is_release(release) and not encoder.is_release(run / "best.ckpt")
    from_run = encoder.load_pretrained_model(
        run / "best.ckpt", {"brain_model_config": brain}, device="eeg"
    )
    from_release = encoder.load_pretrained_model(release, device="eeg")
    assert list(from_release.tokenizers) == ["eeg"]
    for key, value in from_run.state_dict().items():
        torch.testing.assert_close(from_release.state_dict()[key], value)
    every = encoder.load_pretrained_model(release, modalities=["eeg", "stim"])
    assert every.state_dict().keys() == state.keys()

    encoder_side = {k: v for k, v in state.items() if not encoder.reconstruction_only(k)}
    assert len(encoder_side) < len(state), "the reconstruction modules are left out"
    save_file(encoder_side, release / "model.safetensors")
    released = encoder.load_pretrained_model(release, device="eeg").state_dict()
    for key, value in from_run.state_dict().items():
        if not encoder.reconstruction_only(key):
            torch.testing.assert_close(released[key], value)
    save_file(dict(list(encoder_side.items())[1:]), release / "model.safetensors")
    with pytest.raises(RuntimeError, match="does not match its model"):
        encoder.load_pretrained_model(release, device="eeg")
