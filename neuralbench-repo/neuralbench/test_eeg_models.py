# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The EEG model YAMLs, on the neuraltrain classes they build."""

import collections
import json
import re

import torch

from neuralbench import registry
from neuralbench.modules import DownstreamWrapperModel
from neuraltrain.models.braincodes import NtBrainCodes
from neuraltrain.models.brainof import NtBrainOF
from neuraltrain.models.brainomni import NtBrainOmni
from neuraltrain.models.neurorvq import NtNeuroRVQ, _resolve_channels
from neuraltrain.models.signaljepa import _positions_by_name
from neuraltrain.models.test_brainomni import (
    _CH_NAMES,
    _N_TIMES,
    _channel_positions,
    _info,
)
from neuraltrain.models.test_brainomni import _TINY_KWARGS as _BRAINOMNI_KWARGS
from neuraltrain.models.test_neurorvq import _TINY_KWARGS as _NEURORVQ_KWARGS

from .test_modules import _lora_params, _lora_wrapper

_SIGNALJEPA_MAPPING = (
    registry._resolve_model_config_path("signaljepa").parent
    / "channel_mappings"
    / "signaljepa.json"
)


def _lora_adapted(
    name: str, backbone: torch.nn.Module, batch: dict[str, torch.Tensor]
) -> tuple[DownstreamWrapperModel, set[str]]:
    """LoRA-wrapped *backbone* on the targets of model YAML *name*; its adapted names."""
    wrapper_config = registry.load_model_config(name)["downstream_model_wrapper"]
    targets = wrapper_config["lora_target_modules"]
    wrapped = _lora_wrapper(targets=targets).build(backbone, batch, 3)
    names = {n.split(".lora_")[0] for n in _lora_params(wrapped)}
    return wrapped, {n.removeprefix("base_model.model.") for n in names}


def test_braincodes_yaml_lora_targets_wrap_attention_only() -> None:
    backbone = NtBrainCodes(pretrained=False, code_cache_gb=0).build(
        n_spatial_locations=4, n_temporal_samples=250
    )
    positions = (torch.rand(4, 3) - 0.5) * 0.1
    batch = {"x": torch.randn(2, 4, 250), "channel_positions": positions.expand(2, 4, 3)}
    wrapped, adapted = _lora_adapted("braincodes", backbone, batch)
    # time and channel attention of the 3 blocks; nothing in the frozen BioCodec codec
    blocks = "backbone.backbone.blocks"
    expected = {
        f"{blocks}.{b}.time_tr.{i}.attn.{m}"
        for b in range(3)
        for i in range(2)
        for m in ("qkv", "out")
    } | {f"{blocks}.{b}.chan_tr.0.attn.{m}" for b in range(3) for m in ("qkv", "out")}
    assert adapted == expected
    assert wrapped(**batch).shape == (2, 3)


def test_brainof_yaml_lora_targets_wrap_attention_only() -> None:
    backbone = NtBrainOF().build(n_spatial_locations=3, n_temporal_samples=128)
    batch = {"x": torch.randn(2, 3, 128)}
    wrapped, adapted = _lora_adapted("brainof", backbone, batch)
    expected = {
        f"arness.ARNESSLayers.{i}.attn.{m}"
        for i in range(4)
        for m in ("to_q", "to_kv", "proj")
    } | {
        f"DintTransformerEncoder.{i}.attn.{m}" for i in range(12) for m in ("qkv", "proj")
    }
    assert adapted == expected
    assert wrapped(**batch).shape == (2, 3)


def test_brainomni_yaml_lora_targets_wrap_backbone_attention_only():
    backbone = NtBrainOmni(
        kwargs=dict(_BRAINOMNI_KWARGS, chs_info=_info("eeg")["chs"])
    ).build(n_spatial_locations=len(_CH_NAMES), n_temporal_samples=_N_TIMES)
    batch = {
        "x": torch.randn(2, len(_CH_NAMES), _N_TIMES),
        "channel_positions": _channel_positions(_info("eeg"), 2),
    }
    wrapped, adapted = _lora_adapted("brainomni", backbone, batch)
    wrapped.train()
    # one block left: the last pretrained block is dropped
    assert adapted == {
        f"model.blocks.0.{attn}.{proj}"
        for attn in ("time_attn", "spatial_attn")
        for proj in ("qkv", "proj")
    }
    assert not backbone.model.tokenizer.training, "codebooks would be EMA-updated"
    assert wrapped(**batch).shape == (2, 3)


def test_neurorvq_yaml_lora_targets_wrap_attention_only():
    ch_names = ["Cz", "Pz"]
    n_times = 2 * 40
    backbone = NtNeuroRVQ(kwargs=_NEURORVQ_KWARGS).build(
        n_spatial_locations=len(ch_names),
        n_temporal_samples=n_times,
        chs_info=[{"ch_name": n} for n in ch_names],
    )
    batch = {"x": torch.randn(2, len(ch_names), n_times)}
    wrapped, adapted = _lora_adapted("neurorvq", backbone, batch)
    # the patch tokenizer's Identity ``proj`` must not be targeted
    assert adapted and all(n.endswith(("attn.qkv", "attn.proj")) for n in adapted)
    assert wrapped(**batch).shape == (2, 3)


def test_neurorvq_yaml_channel_mapping_resolves_onto_neurorvq_slots():
    model = registry.load_model_config("neurorvq")["brain_model_config"]
    mapping = model["channel_mapping"]
    assert mapping["EEG 026"] == "TTP7h", "expected a LaBraM-only target"
    ch_names = ["E36", "EEG 026", "E62"]
    assert _resolve_channels(ch_names, mapping) == ([0, 2], ["c3", "pz"])


def test_signaljepa_channel_mapping_targets_are_locatable_and_unaliased() -> None:
    mapping = json.loads(_SIGNALJEPA_MAPPING.read_text("utf8"))
    positions = _positions_by_name()
    unresolved = {k: v for k, v in mapping.items() if v.upper() not in positions}
    assert not unresolved, f"targets absent from standard_1005: {unresolved}"

    # per scheme (key minus its number): cross-scheme clashes are fine, datasets never mix
    by_scheme = collections.defaultdict(list)
    for src, tgt in mapping.items():
        by_scheme[re.sub(r"\d+", "", src)].append(tgt.upper())
    for scheme, targets in by_scheme.items():
        aliased = {t for t in targets if targets.count(t) > 1}
        assert not aliased, (
            f"scheme {scheme!r}: distinct electrodes share one standard_1005 "
            f"position, hence one spatial embedding: {aliased}. Targets must be "
            f"matched against the full montage, not a model channel vocabulary."
        )
