# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared task tiers do not reserve idle GPUs for CPU feature extraction."""

import copy

import pandas as pd
import pytest

from neuralreport._placement import _inject_infra
from neuralreport.config import StudyValidation, _merge_task_config
from neuralreport.router.build import (
    _release_gpu_on_cpu_extractors,
    select_all_data_config,
)


def _events():
    rows = [
        {
            "subject": "s0",
            "timeline": "t0",
            "type": "Eeg",
            "start": 0.0,
            "duration": 120.0,
        }
    ]
    for i in range(12):
        shared = {
            "subject": "s0",
            "timeline": "t0",
            "start": float(i * 4),
            "duration": 2.0,
        }
        rows.extend(
            [
                {**shared, "type": "Video", "filepath": "unused.mp4"},
                {**shared, "type": "Word", "word": "word" + str(i)},
                {
                    **shared,
                    "type": "Action",
                    "description": ("left hand", "right hand", "rest")[i % 3],
                },
            ]
        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("tier", ["light", "full"])
def test_cpu_features_retain_cpu_placement_under_shared_gpu_tier(monkeypatch, tier):
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_PARTITION", "cpu")
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_QOS", "cpu_qos")
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_GPU_PARTITION", "gpu")
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_GPU_QOS", "gpu_qos")
    config = select_all_data_config(_events(), "SyntheticStudy")
    original = copy.deepcopy(config)
    assert config["tier"][tier]["infra"]["gpus_per_node"] == 1
    validation = StudyValidation.model_validate(
        {k: v for k, v in config.items() if k != "study_name"}
    )
    assert validation.tasks is not None
    infra = {**config["tier"][tier]["infra"], "cluster": "slurm"}
    for name in ("action", "word", "video"):
        effective = _merge_task_config(validation, validation.tasks[name])
        neuro = copy.deepcopy(effective.neuro)
        _inject_infra(neuro, infra)
        assert neuro["infra"]["gpus_per_node"] == 0
        assert neuro["infra"]["slurm_partition"] == "cpu"
        feature = copy.deepcopy(effective.extractor)
        _inject_infra(feature, infra)
        if name == "video":
            assert "infra" not in feature  # ToStatic is infra-less.
            gpu = feature["extractor"]["infra"]
            assert gpu["gpus_per_node"] == 1
            assert gpu["slurm_partition"] == "gpu"
        else:
            assert feature["infra"]["gpus_per_node"] == 0
            assert feature["infra"]["slurm_partition"] == "cpu"
            assert feature["infra"]["slurm_qos"] == "cpu_qos"
        if name == "word":
            assert effective.encoding is not None
            encoding = copy.deepcopy(effective.encoding.extractor)
            _inject_infra(encoding, infra)
            assert encoding["name"] == "SpacyEmbedding"
            assert encoding["infra"]["gpus_per_node"] == 0
            assert encoding["infra"]["slurm_partition"] == "cpu"
    assert config == original


def test_cpu_override_descends_wrappers_and_preserves_explicit_resources():
    config = {
        "extractor": {"name": "ToStatic", "extractor": {"name": "SpacyEmbedding"}},
        "encoding": {
            "extractor": {
                "name": "SpacyEmbedding",
                "infra": {"gpus_per_node": 2, "slurm_partition": "explicit"},
            }
        },
        "decoding": {"extractor": {"name": "LabelEncoder"}},
        "model": {"estimator": {"name": "RidgeCV"}},
    }
    _release_gpu_on_cpu_extractors(config)
    assert "infra" not in config["extractor"]
    assert config["extractor"]["extractor"]["infra"]["gpus_per_node"] == 0
    assert config["encoding"]["extractor"]["infra"] == {
        "gpus_per_node": 2,
        "slurm_partition": "explicit",
    }
    assert "infra" not in config["decoding"]["extractor"]
    assert "infra" not in config["model"]["estimator"]


@pytest.mark.parametrize("name", ["HuggingFaceImage", "HuggingFaceVideo", "MelSpectrum"])
def test_gpu_class_defaults_are_not_opted_out(name):
    config = {"extractor": {"name": name}}
    _release_gpu_on_cpu_extractors(config)
    assert "infra" not in config["extractor"]
