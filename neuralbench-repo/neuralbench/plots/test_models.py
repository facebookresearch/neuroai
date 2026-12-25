# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import importlib.metadata
import typing as tp
from pathlib import Path

import pytest

from neuralbench import registry
from neuralbench.plots import _constants, _models


def test_plugin_model_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for plugin in ("nb_plugin_with_models", "nb_plugin_without_models"):
        (tmp_path / plugin).mkdir()
        (tmp_path / plugin / "__init__.py").write_text("", encoding="utf8")
    (tmp_path / "nb_plugin_with_models" / "model_entries.py").write_text(
        "MODEL_ENTRIES = [dict(name='Fake', family='foundation', device='meg')]\n"
        "HANDCRAFTED_BASELINES = {'meg': {'image': 'fake_ridge'}}\n",
        encoding="utf8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    eps = [
        importlib.metadata.EntryPoint(name=p, value=p, group="neuralbench.tasks")
        for p in ("nb_plugin_with_models", "nb_plugin_without_models")
    ]
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: eps)

    entries = _models._plugin_model_entries()

    assert [(e.name, e.family, e.device) for e in entries] == [
        ("Fake", "foundation", "meg")
    ]
    assert _models.plugin_handcrafted_baselines() == {"meg": {"image": "fake_ridge"}}


def test_insert_by_year() -> None:
    def fm(
        name: str, year: int, device: tp.Literal["eeg", "meg"] = "eeg"
    ) -> _models.ModelEntry:
        return _models.ModelEntry(name, "foundation", device, year=year)

    models = [fm(f"m{y}", y) for y in (2021, 2024, 2025)]
    for entry in (fm("a", 2024), fm("b", 2020), fm("c", 2024, "meg")):
        _models._insert_by_year(models, entry)
    assert [m.name for m in models] == ["b", "m2021", "m2024", "a", "m2025", "c"]


@pytest.mark.parametrize("entry", _models._BY_YEAR_MODELS, ids=lambda e: e.cli_name)
def test_model_entry_matches_its_config(entry: _models.ModelEntry) -> None:
    assert entry.cli_name is not None
    path = registry._resolve_model_config_path(entry.cli_name)
    config = registry.load_yaml_config(path, safe=True)
    # brain_model_name keeps a checkpoint variant's results apart (cf. luna.yaml)
    name = config.get("brain_model_name", config["brain_model_config"]["name"])
    assert name == entry.config_name
    assert entry in _models.MODELS
    if entry.family == "foundation":
        assert entry.cli_name in registry.DEVICE_FM_MODELS[entry.device]
    else:
        assert entry.cli_name in registry.DEVICE_CLASSIC_MODELS[entry.device]
    if entry.family == "foundation" or entry.device == "fmri":
        assert entry.name in _constants.MODEL_PARAMS
    if entry.device == "fmri":  # a space no file defines would silently skip the model
        spaces = set(config.get("compatible_spaces", []))
        assert spaces <= set(registry._device_space_paths("fmri"))


def test_axon_runs_by_name_only() -> None:
    assert "axon" in registry.ALL_MODELS
    assert not any("axon" in m for m in registry.DEVICE_FM_MODELS.values())
    config = registry.load_model_config("axon")
    entry = _models.lookup_by_name("AXON")
    assert entry is not None and entry.config_name == config["brain_model_config"]["name"]


@pytest.mark.parametrize("entry", _models._UNIVERSAL_BRAIN_MODELS, ids=lambda e: e.name)
def test_universal_brain_entry_names_its_yaml_results(entry: _models.ModelEntry) -> None:
    path = registry._resolve_model_config_path(f"universal_brain_{entry.device}")
    config = registry.load_yaml_config(path, safe=True)
    assert config["brain_model_name"] == entry.config_name
    assert entry in _models.MODELS
    assert _constants.MODEL_DISPLAY_NAMES[config["brain_model_name"]] == entry.name


@pytest.mark.parametrize(
    ("model", "seen"),
    [
        ("BIOT", {"Lopez2017Tuab", "Harati2015Tuev"}),
        ("LUNA", {"Hamid2020Tuar", "Harati2015Tuev"}),
    ],
)
def test_tuh_pretraining_dataset_exposure(model: str, seen: set[str]) -> None:
    tuh = {"Lopez2017Tuab", "Hamid2020Tuar", "Harati2015Tuev"}
    assert _constants.PRETRAINING_OVERLAP[model] & tuh == seen
