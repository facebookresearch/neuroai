# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The MEG model YAMLs, on the neuraltrain classes they build."""

from unittest import mock

import mne
import numpy as np
import pytest
import torch
import yaml
from exca import ConfDict

import neuralset as ns
from neuralbench import registry
from neuralbench.data import Data
from neuralbench.experiment_config import prepare_task_configs
from neuralbench.modules import DownstreamWrapper, LoraConfig
from neuralbench.registry import (
    DEFAULTS_DIR,
    _resolve_model_config_path,
    load_default_config,
    load_yaml_config,
)
from neuraltrain.models.test_meggpt import _build as _build_meggpt
from neuraltrain.models.test_megxl import _channel_positions, _info, _tiny


def test_meggpt_lora_targets_are_linears_of_the_encoder() -> None:
    # peft: a target matches modules whose name ends with it; all must be supported layers
    config = registry._resolve_model_config_path("meggpt")  # NeuralBench's model YAML
    targets = yaml.safe_load(config.read_text("utf8"))["downstream_model_wrapper"]
    modules = dict(_build_meggpt().named_modules())
    for target in targets["lora_target_modules"]:
        matched = [m for n, m in modules.items() if n.endswith(f".{target}")]
        assert matched and all(isinstance(m, torch.nn.Linear) for m in matched), target


@pytest.mark.parametrize("model", ["megxl", "megxl_v2"])
def test_megxl_bench_config_feeds_the_model(model: str) -> None:
    configs = prepare_task_configs(
        ConfDict(load_default_config("meg")),
        ConfDict(load_yaml_config(DEFAULTS_DIR / "grid.yaml")),
        "meg",
        "audiovisual_stimulus",  # its study ships with neuralset
        use_task_grid=False,
        debug=False,
        force=False,
        prepare=False,
        download=False,
        models=[model],
        datasets=None,
    )
    data = Data(**configs[0]["data"])
    assert data.channel_positions is not None
    assert isinstance(data.neuro, ns.extractors.MegExtractor)
    extractor = data.channel_positions.build(data.neuro)  # as in Data.prepare
    assert isinstance(extractor, ns.extractors.MegChannelFeatures)
    assert extractor.coord_frame == "device" and extractor.normalize is None
    assert extractor.coil_class_source == "coil_type"

    info = _info("4d", 4)
    raw = mne.io.RawArray(np.zeros((4, 10)), info, verbose=False)
    ta = ns.extractors.neuro.MneTimedArray.from_native(raw)
    positions = extractor._per_recording(mock.Mock(), ta)[None]
    assert (positions[..., 6] == 1).all(), "4D Magnes magnetometers"
    assert _tiny()(torch.randn(1, 4, 25), positions).shape == (1, 4, 3, 32)


def test_megxl_yaml_lora_targets_wrap_the_blocks_only() -> None:
    config = load_yaml_config(_resolve_model_config_path("megxl"))  # NeuralBench's
    assert config is not None
    backbone = _tiny()
    wrapper = DownstreamWrapper(
        layers_to_unfreeze=[""],
        aggregation="mean",
        probe_config="linear",
        lora_config=LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0),
        lora_target_modules=config["downstream_model_wrapper"]["lora_target_modules"],
    )
    batch = {
        "meg": torch.randn(2, 6, 150),  # the first forward parameter names the input
        "channel_positions": _channel_positions(_info("megin"), 2),
    }
    wrapped = wrapper.build(backbone, batch, 3)
    adapted = {
        name.split(".lora_")[0]
        for name, _ in wrapped.wrapped_model.named_parameters()
        if ".lora_" in name
    }
    assert adapted == {
        f"base_model.model.model.blocks.{i}.{attn}.{proj}"
        for i in range(2)
        for attn in ("time_attn", "spatial_attn")
        for proj in ("qkv", "proj")
    }
    assert wrapped(**batch).shape == (2, 3)
