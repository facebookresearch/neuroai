# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import typing as tp
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from exca import ConfDict
from safetensors.torch import save_file

from neuralset.extractors import Pulse
from neuraltrain.pretrain import encoder
from neuraltrain.pretrain.model import PretrainedModel
from neuraltrain.pretrain.patching import NonOverlapping, Patchifier
from neuraltrain.pretrain.tokenizer import Tokenizer

from .transformer import TitanTransformer
from .universal_brain import UniversalBrain, named_checkpoint

_SPEC: dict[str, tp.Any] = {"kind": "continuous", "in_dim": 4, "shape": (4, 6)}


def _brain_config() -> dict[str, tp.Any]:
    patchifiers: dict[str, Patchifier] = {
        "space": NonOverlapping(dim=1, patch_size=2, pos_embed=None),
        "time": NonOverlapping(dim=-1, patch_size=2, pos_embed=None),
    }
    config = PretrainedModel(
        tokenizers={"neuro": Tokenizer(extractor=Pulse(), patchifiers=patchifiers)},
        encoder=TitanTransformer(depth=1, heads=2, pos_embed="none"),
        encoder_dim=8,
    )
    return config.model_dump(mode="json")


def _checkpoint(folder: Path) -> Path:
    brain = _brain_config()
    model = PretrainedModel(**brain).build({"neuro": encoder.FeatureSpec(**_SPEC)})
    (folder / "config.yaml").write_text(
        yaml.dump({"brain_model_config": brain}), encoding="utf8"
    )
    state = {f"model.{key}": value for key, value in model.state_dict().items()}
    checkpoint = folder / "best_frozen.ckpt"
    build_args = {"feature_specs": {"neuro": _SPEC}}
    torch.save({"model_build_args": build_args, "state_dict": state}, checkpoint)
    return checkpoint


def _release(checkpoint: Path, folder: Path) -> Path:
    folder.mkdir()
    config = {"brain_model_config": _brain_config(), "feature_specs": {"neuro": _SPEC}}
    (folder / "config.json").write_text(json.dumps(config), "utf8")
    state = torch.load(checkpoint, weights_only=False)["state_dict"]
    save_file(
        {k.removeprefix("model."): v for k, v in state.items()},
        folder / "model.safetensors",
    )
    return folder


def test_builds_the_checkpoint_encoder(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path)
    torch.manual_seed(0)
    model = UniversalBrain(checkpoint=str(checkpoint)).build_from_context(None)  # type: ignore[arg-type]
    drawn = torch.rand(1)
    torch.manual_seed(0)
    assert torch.equal(drawn, torch.rand(1)), "the probe's init as for a pickled encoder"
    assert isinstance(model, encoder.PretrainedEncoder)
    reference = encoder.load_encoder(checkpoint, tmp_path / "config.yaml").state_dict()
    assert model.state_dict().keys() == reference.keys()
    for key, value in reference.items():
        torch.testing.assert_close(model.state_dict()[key], value)

    checkpointed = UniversalBrain(
        checkpoint=str(checkpoint), activation_checkpointing=True
    )
    assert "CheckpointWrapper" in str(checkpointed.build_from_context(None))  # type: ignore[arg-type]
    assert "CheckpointWrapper" not in str(model)

    scratch = UniversalBrain(checkpoint=str(checkpoint), load_weights=False)
    random = scratch.build_from_context(None).state_dict()  # type: ignore[arg-type]
    assert any(
        not torch.equal(random[key], value)
        for key, value in model.state_dict().items()
        if value.is_floating_point()
    )


def test_builds_the_release_encoder(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path)
    release = _release(checkpoint, tmp_path / "release")
    loaded = UniversalBrain(checkpoint=str(release)).build_from_context(None)  # type: ignore[arg-type]
    reference = UniversalBrain(checkpoint=str(checkpoint)).build_from_context(None)  # type: ignore[arg-type]
    assert loaded.state_dict().keys() == reference.state_dict().keys()
    for key, value in reference.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value)
    assert named_checkpoint(str(release)) == ("release", str(release))
    hub = "hf://facebook/universal-brain-large@v1"
    assert named_checkpoint(hub) == ("universal-brain-large-v1", hub)


def test_the_encoder_takes_its_gradient_batches_in_sub_batches(tmp_path: Path) -> None:
    checkpoint = str(_checkpoint(tmp_path))
    model = UniversalBrain(checkpoint=checkpoint).build_from_context(None)  # type: ignore[arg-type]
    assert model.max_batch_patches == encoder.GRAD_BATCH_PATCHES, "smaller than a ViT-B"
    config = SimpleNamespace(encoder=SimpleNamespace(depth=24), encoder_dim=1024)
    large = SimpleNamespace(config=config)  # 2.7 ViT-Bs
    assert encoder.grad_batch_patches(large) == encoder.GRAD_BATCH_PATCHES // 3  # type: ignore[arg-type]
    chosen = UniversalBrain(checkpoint=checkpoint, max_batch_patches=24)
    assert chosen.build_from_context(None).max_batch_patches == 24  # type: ignore[arg-type]
    uid = ConfDict.from_model(UniversalBrain(checkpoint=checkpoint), uid=True).to_uid()
    assert ConfDict.from_model(chosen, uid=True).to_uid() == uid, "same math: same cells"


def _run(folder: Path, name: str, extractor: dict, device: str = "fnirs") -> Path:
    folder.mkdir(parents=True)
    wandb = {"entity": "lab", "project": "pretraining", "group": "final", "name": name}
    brain = {"tokenizers": {device: {"extractor": extractor}}}
    config = {"wandb_config": wandb, "brain_model_config": brain}
    (folder / "config.yaml").write_text(yaml.dump(config), encoding="utf8")
    (folder / "best.ckpt").write_bytes(name.encode())
    return folder


def _cell(checkpoint: str, device: str = "fnirs", **data: tp.Any) -> ConfDict:
    return ConfDict(
        {
            "task_name": "task",
            "brain_model_name": "UniversalBrainFnirs",
            "brain_model_config": {
                "name": "UniversalBrain",
                "checkpoint": "default.ckpt",
                "device": device,
            },
            "data": data,
            "pretrained_weights_fname": checkpoint,
        }
    )


def test_checkpoint_flag_names_frozen_checkpoints(tmp_path: Path) -> None:
    pretrained = {"frequency": 5.0, "distance_threshold": 0.015}
    run = _run(tmp_path / "final_a" / "seed=33", "a", pretrained)
    neuro = {"frequency": 5.0, "distance_threshold": 0.012}
    (cell,) = UniversalBrain.adapt_neuralbench_config(_cell(str(run), neuro=neuro))
    assert cell["brain_model_name"] == "UniversalBrainFnirs-final-a"
    frozen = run / "best_frozen.ckpt"
    assert cell["brain_model_config.checkpoint"] == str(frozen)
    assert frozen.read_bytes() == (run / "best.ckpt").read_bytes()
    assert "pretrained_weights_fname" not in cell, "loaded twice"
    assert cell["data.neuro.distance_threshold"] == 0.015, "pretraining's band"

    epoch = run / "epochs" / "epoch=007.ckpt"
    epoch.parent.mkdir()
    epoch.write_bytes(b"epoch")
    (cell,) = UniversalBrain.adapt_neuralbench_config(_cell(str(epoch), neuro=neuro))
    assert cell["brain_model_name"] == "UniversalBrainFnirs-final-a-epoch=007"
    assert cell["brain_model_config.checkpoint"] == str(epoch), "never rewritten"

    default = _cell(str(frozen), neuro=neuro)
    default["brain_model_config.checkpoint"] = default.pop("pretrained_weights_fname")
    (cell,) = UniversalBrain.adapt_neuralbench_config(default)
    assert cell["brain_model_name"] == "UniversalBrainFnirs"
    scratch = _cell("none", neuro=neuro)
    scratch["brain_model_config.checkpoint"] = str(run / "best.ckpt")
    (cell,) = UniversalBrain.adapt_neuralbench_config(scratch)
    assert cell["brain_model_name"] == "UniversalBrainFnirs-scratch"
    assert cell["brain_model_config.load_weights"] is False
    with pytest.raises(ValueError, match="pretrained at 5.0 Hz"):
        UniversalBrain.adapt_neuralbench_config(
            _cell(str(run), neuro={"frequency": 10.0})
        )


def test_fmri_cells_read_the_pretraining_projection(tmp_path: Path) -> None:
    projection = {"name": "CiftiProjector", "selected_rois": ["cortex", "subcortical"]}
    extractor = {"frequency": 1.0, "projection": projection}
    run = _run(tmp_path / "run", "fmri", extractor, device="fmri")
    space = {"=replace=": True, "name": "CiftiProjector", "selected_rois": ["cortex"]}
    cell = _cell(str(run), device="fmri", neuro={"projection": space})
    (cell,) = UniversalBrain.adapt_neuralbench_config(cell)
    assert cell["data.neuro.projection"] == projection
