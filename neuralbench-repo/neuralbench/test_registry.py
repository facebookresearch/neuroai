# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import functools
import json
import typing as tp
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

import neuralset as ns
from neuralbench import registry
from neuralbench.data import Data
from neuralbench.experiment_config import merge_task_config
from neuralbench.extractors import PopulationSpikes
from neuralbench.plots._constants import task_to_category
from neuralbench.plots.tables import _collapse_feature_based_baselines
from neuralset.extractors.hf import HuggingFaceMixin
from neuralset.extractors.neuro import FnirsExtractor


@pytest.fixture(autouse=True)
def _no_hf_snapshot_download() -> tp.Iterator[None]:
    # configs' HF extractors (e.g. dinov2-giant targets): skip snapshots (GBs per CI run)
    with HuggingFaceMixin.no_snapshot_download():
        yield


def test_include_resolves_within_a_package(tmp_path: Path) -> None:
    rel_path = "models/channel_mappings/standard_1020.json"
    config_path = tmp_path / "model.yaml"
    config_path.write_text(f"mapping: !include neuralbench:{rel_path}\n", encoding="utf8")
    config = registry.load_yaml_config(config_path)
    assert config["mapping"] == json.loads(
        (Path(registry.__file__).parent / rel_path).read_text("utf8")
    )


def test_space_is_rejected_on_a_task_without_spaces() -> None:
    with pytest.raises(ValueError, match=r"Unknown space\(s\) \['mni'\]"):
        registry._resolve_spaces("eeg", "motor_imagery", "mni")


def test_every_listed_dataset_name_resolves(monkeypatch: pytest.MonkeyPatch) -> None:
    # each name re-reads the task's YAMLs otherwise
    monkeypatch.setattr(
        registry, "_task_datasets", functools.cache(registry._task_datasets)
    )
    assert len(registry.ALL_TASKS) > 30
    assert (
        sum(len(names) for t in registry.ALL_DATASETS.values() for names in t.values())
        > 50
    )
    for device, tasks in registry.ALL_DATASETS.items():
        for task, names in tasks.items():
            stems = [registry._resolve_dataset_stem(device, task, name) for name in names]
            assert stems[0] is None, f"{device}/{task}: default must use config.yaml"
            assert None not in stems[1:], f"{device}/{task}: {names} -> {stems}"
            lower = [
                registry._resolve_dataset_stem(device, task, n.lower()) for n in names
            ]
            assert lower == stems, f"{device}/{task}: lowercase names resolve differently"


@pytest.mark.parametrize(
    "device, task, pipeline",
    [
        ("meg", "image", ["cov_ts_ridge"]),
        ("meg", "typing", ["cov_ts_ridge"]),  # multi-output retrieval
        ("meg", "_emotion", ["cov_ts_lr"]),  # unvalidated
        (
            "fnirs",
            "motor_execution",
            [
                "mean_slope_lr",
                "mean_slope_lda",
                "statistical_rbf_svm",
                "hrf_glm_lr",
                "hemodynamic_knn",
                "hemodynamic_rf",
                "hemodynamic_gbdt",
                "hemodynamic_nb",
            ],
        ),  # not EEG's pipeline
        ("fmri", "image", []),
        ("emg", "typing", []),  # not MEG typing's pipeline
        ("meg", "__nonexistent_task__", []),
    ],
)
def test_task_aware_baseline(device: str, task: str, pipeline: list[str]) -> None:
    assert registry._task_aware_baseline(device, task) == ["chance", "dummy", *pipeline]


_FNIRS_EXTRA_NETS = {
    "fnirsstatnet": "FNIRSStatNet",
    "fnirslstm": "FNIRSLSTM",
    "fnirsmlp": "FNIRSMLP",
    "fnirsgcn": "FNIRSGCN",
}
_FNIRS_BASELINES = {
    "mean_slope_lda": "MeanSlopeLDA",
    "statistical_rbf_svm": "StatisticalRBFSVM",
    "hrf_glm_lr": "HRFGLMLR",
    "hemodynamic_knn": "HemodynamicKNN",
    "hemodynamic_rf": "HemodynamicRF",
    "hemodynamic_gbdt": "HemodynamicGBDT",
    "hemodynamic_nb": "HemodynamicNB",
}


def test_fnirs_device_lists() -> None:
    for model in _FNIRS_EXTRA_NETS:
        assert model in registry.DEVICE_CLASSIC_MODELS["fnirs"]
    for baseline in _FNIRS_BASELINES:
        assert baseline in registry._task_aware_baseline("fnirs", "motor_execution")


@pytest.mark.parametrize(
    "model,cls_name", {**_FNIRS_EXTRA_NETS, **_FNIRS_BASELINES}.items()
)
def test_fnirs_model_config_names_its_class(model: str, cls_name: str) -> None:
    config = registry.load_yaml_config(registry._resolve_model_config_path(model))
    assert config is not None
    assert config["brain_model_config"]["name"] == cls_name


def test_fnirs_defaults_build_the_fnirs_extractor() -> None:
    neuro = dict(registry.load_default_config("fnirs")["data"]["neuro"])
    assert neuro.pop("name") == "FnirsExtractor"
    FnirsExtractor(**neuro)


@pytest.mark.parametrize("cls_name", _FNIRS_EXTRA_NETS.values())
def test_fnirs_braindecode_model_forward(cls_name: str) -> None:
    bdm = pytest.importorskip("braindecode.models")
    if not hasattr(bdm, cls_name):
        pytest.skip(f"installed braindecode has no {cls_name}")
    torch.manual_seed(0)
    model = getattr(bdm, cls_name)(n_outputs=2, n_times=150, sfreq=5.0, n_chans=40)
    with torch.no_grad():
        out = model.eval()(torch.randn(2, 40, 150))
    assert out.shape == (2, 2)
    assert torch.isfinite(out).all()


def test_fnirs_handcrafted_bar_ignores_task_shared_with_eeg() -> None:
    df = pd.DataFrame(
        {
            "brain_model_name": ["cov_ts_lr", "mean_slope_lr", "cov_ts_lr"],
            "task_name": "motor_execution",
            "device": ["fnirs", "fnirs", "eeg"],
        }
    )
    assert _collapse_feature_based_baselines(df).index.tolist() == [1, 2]


def test_dataset_all_skips_unvalidated_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        registry, "get_available_datasets", lambda device, task: ["_b", "a"]
    )
    assert registry._resolve_datasets("meg", "t", "all") == [None, "a"]
    assert registry._resolve_datasets("meg", "t", "_b") == ["_b"]


def test_study_name_skips_unvalidated_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    # "_b" sorts first; the study name must still pick the validated "b"
    pairs = (("Core", None), ("Other", "_b"), ("Other", "b"))
    monkeypatch.setattr(registry, "_task_datasets", lambda device, task: pairs)
    assert registry._resolve_dataset_stem("meg", "t", "Other") == "b"
    assert registry._resolve_dataset_stem("meg", "t", "_b") == "_b"
    assert registry._resolve_dataset_stem("meg", "t", "core") is None


def test_emg_aliases_run_emg_models_only() -> None:
    emg = ["chance", "dummy", "emg2qwerty", "vemg2pose"]
    assert registry._expand_models("all", "emg", "pose") == emg, "no EEG fallback"
    assert registry._expand_models("all_fm", "emg", "typing") == []


def test_expand_meg_image_includes_handcrafted_pipeline() -> None:
    baselines = {"chance", "dummy", "cov_ts_ridge"}
    meg_image: dict[str, tp.Any] = {"device": "meg", "task_name": "image"}
    assert set(registry._expand_models("all_baseline", **meg_image)) == baselines
    assert baselines <= set(registry._expand_models("all", **meg_image))


def _spikes_session(path, n_units: int, first_electrode: int) -> None:
    rng = np.random.default_rng(n_units)
    times = [np.sort(rng.uniform(0, 4.0, size=40)) for _ in range(n_units)]
    with h5py.File(path, "w") as nwb:
        nwb["units/id"] = np.arange(n_units)
        nwb["units/spike_times"] = np.concatenate(times)
        nwb["units/spike_times_index"] = np.cumsum([len(t) for t in times])
        nwb["units/electrodes"] = np.arange(n_units)
        ids = first_electrode + np.arange(n_units)
        nwb["general/extracellular_ephys/electrodes/id"] = ids


@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_population_spikes_pools_only_its_own_recording_s_units(
    tmp_path, reduction: tp.Literal["mean", "sum"]
) -> None:
    events = []
    for session, (n_units, first) in enumerate([(5, 0), (2, 100)]):
        path = tmp_path / f"ses{session}.nwb"
        _spikes_session(path, n_units, first)
        events.append(
            dict(
                type="Spikes",
                start=0.0,
                duration=4.0,
                frequency=50.0,
                timeline=f"ses{session}",
                filepath=str(path),
                subject="sub-01",
            )
        )
    per_unit = ns.extractors.SpikesExtractor()
    pooled = PopulationSpikes(reduction=reduction)
    per_unit.prepare(pd.DataFrame(events))
    pooled.prepare(pd.DataFrame(events))
    assert len(per_unit._channels) == 7
    for event, units in zip(events, [slice(0, 5), slice(5, 7)]):
        rows = per_unit(event, start=0.0, duration=2.0)[units]
        expect = rows.mean(0) if reduction == "mean" else rows.sum(0)
        out = pooled(event, start=0.0, duration=2.0)
        assert out.shape == (1, 100)
        assert torch.allclose(out[0], expect)


@pytest.mark.parametrize(
    ("device", "extractor", "model", "has_channel_positions", "neuro_params"),
    [
        ("__nonexistent_modality__", None, None, False, {}),
        ("eeg", "EegExtractor", "EEGNet", True, {"baseline": None}),
        (
            "meg",
            "MegExtractor",
            "EEGNet",
            True,
            {"baseline": None, "allow_maxshield": True},
        ),
        ("fmri", "FmriExtractor", "FmriMlp", False, {}),
    ],
)
def test_load_default_config_overlays(
    device: str,
    extractor: str | None,
    model: str | None,
    has_channel_positions: bool,
    neuro_params: dict[str, object],
) -> None:
    cfg = registry.load_default_config(device)
    data = cfg["data"]
    # Shared neuro cache infra + training config always come from the base.
    assert "infra" in data["neuro"]
    assert "trainer_config" in cfg and "lightning_optimizer_config" in cfg

    if extractor is None:  # base only
        assert "name" not in data["neuro"]
        assert "channel_positions" not in data
        assert "brain_model_config" not in cfg
        return

    assert data["neuro"]["name"] == extractor
    assert cfg["brain_model_config"]["name"] == model
    assert ("channel_positions" in data) == has_channel_positions
    for key, value in neuro_params.items():
        assert data["neuro"][key] == value


def test_collapse_relabels_meg_sklearn_row_as_handcrafted() -> None:
    df = pd.DataFrame(
        [
            {"brain_model_name": "cov_ts_ridge", "task_name": "image"},
            {"brain_model_name": "chance", "task_name": "image"},
            {"brain_model_name": "EEGNet", "task_name": "image"},
        ]
    )
    out = _collapse_feature_based_baselines(df)["brain_model_name"].tolist()
    assert out == ["feature_based", "chance", "EEGNet"]
    unvalidated = pd.DataFrame(
        {"brain_model_name": ["cov_ts_lr", "cov_ts_ridge"], "task_name": "_emotion"}
    )
    out = _collapse_feature_based_baselines(unvalidated)["brain_model_name"].tolist()
    assert out == ["feature_based"], "only the task's own pipeline"
    msg = "else the plot-time display map would look the alias up as a pipeline"
    assert "feature_based" not in registry.SKLEARN_BASELINE_MODELS, msg


def test_plugin_defaults_roots_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "plugin").mkdir()
    (tmp_path / "plugin" / "config.yaml").write_text(
        "data:\n  neuro:\n    name: FnirsExtractor\n", encoding="utf8"
    )
    (tmp_path / "debug_study.yaml").write_text(
        "Plugin2026Study: subject_index < 3\n", encoding="utf8"
    )
    (tmp_path / "suites").mkdir()
    for name in ("eeg_lite", "eeg_tiny"):
        (tmp_path / "suites" / f"{name}.yaml").write_text("evals: []\n", encoding="utf8")
    monkeypatch.setattr(
        registry, "_all_defaults_roots", lambda: [registry.DEFAULTS_DIR, tmp_path]
    )
    overlaid = registry.load_default_config("plugin")
    base = registry.load_default_config("unknown")
    assert overlaid["data"]["neuro"]["name"] == "FnirsExtractor"
    # the overlay is partial: base keys it does not mention survive
    assert overlaid["data"]["neuro"]["infra"] == base["data"]["neuro"]["infra"]
    queries = registry._build_debug_study_queries()
    assert queries["Plugin2026Study"] == "subject_index < 3"
    assert "Lopez2017Tuab" in queries
    suites = registry._build_suites()
    assert suites["eeg"]["lite"].parent == registry.DEFAULTS_DIR / "suites"
    assert suites["eeg"]["tiny"].parent == tmp_path / "suites"


@pytest.mark.parametrize(
    "device", sorted(p.parent.name for p in registry.DEFAULTS_DIR.glob("*/config.yaml"))
)
def test_device_defaults_set_a_default_model(device: str) -> None:
    assert "brain_model_config" in registry.load_default_config(device), (
        f"defaults/{device}/config.yaml needs a brain_model_config: exca keeps "
        "'=replace=' literally when models/*.yaml replace a missing key"
    )


def test_fnirs_defaults_build_a_haemoglobin_extractor() -> None:
    neuro = dict(registry.load_default_config("fnirs")["data"]["neuro"])
    assert neuro.pop("name") == "FnirsExtractor"
    assert ns.extractors.FnirsExtractor(**neuro).compute_heamo_response


def test_fmri_image_data_builds_without_channel_positions() -> None:
    data = Data(**merge_task_config("fmri", "image")["data"])
    assert data.neuro.name == "FmriExtractor"
    assert data.channel_positions is None


def test_shipped_datasets_leave_out_plugin_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for device, stem in [("meg", "plugin"), ("meg", "suite"), ("eeg", "plugin")]:
        path = tmp_path / "tasks" / device / "image" / "datasets" / f"{stem}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        study = f"{stem.title()}2026Study"
        path.write_text(f"data:\n  study:\n    source:\n      name: {study}\n", "utf8")
    suite = tmp_path / "meg_tiny.yaml"
    suite.write_text("evals:\n- task: image\n  dataset: Suite2026Study\n", "utf8")
    roots = [registry.BASE_DIR / "tasks", tmp_path / "tasks"]
    monkeypatch.setattr(registry, "_all_task_roots", lambda: roots)
    monkeypatch.setattr(registry, "SUITES", {"meg": {"tiny": suite}})
    meg = [stem for _, stem in registry._shipped_datasets("meg", "image")]
    assert meg[0] is None and {"hebart2023thingsmeg", "suite"} <= set(meg)
    assert "plugin" not in meg
    assert "plugin" in [stem for _, stem in registry._task_datasets("meg", "image")]
    # on EEG too, whose Extended suite ships: a plugin keeps its variants
    eeg = [stem for _, stem in registry._shipped_datasets("eeg", "image")]
    assert "plugin" not in eeg
    assert "plugin" in [stem for _, stem in registry._task_datasets("eeg", "image")]


def test_shipped_datasets_keep_own_variants_in_a_strict_editable_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a strict editable install: real directories whose files link back to the source
    task = registry.BASE_DIR / "tasks" / "meg" / "image"
    link = tmp_path / "neuralbench"
    for src in [task / "config.yaml", *sorted((task / "datasets").glob("*.yaml"))]:
        dst = link / src.relative_to(registry.BASE_DIR)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src)
    monkeypatch.setattr(registry, "BASE_DIR", link)
    monkeypatch.setattr(registry, "_all_task_roots", lambda: [link / "tasks"])
    monkeypatch.setattr(registry, "SUITES", {})
    shipped = [stem for _, stem in registry._shipped_datasets("meg", "image")]
    assert "hebart2023thingsmeg" in shipped
    assert shipped == [stem for _, stem in registry._task_datasets("meg", "image")]


@pytest.mark.parametrize(
    ("device", "name"),
    [(device, name) for device, suites in registry.SUITES.items() for name in suites],
)
def test_every_suite_resolves_to_registered_datasets(device: str, name: str) -> None:
    suite = registry.load_suite(device, name)
    assert suite["device"] == device
    selection = registry._resolve_selection(device, name, None)
    evals = suite["evals"]
    assert sum(map(len, selection.values())) == len(evals)
    category = task_to_category()
    assert [e["category"] for e in evals] == [category[e["task"]] for e in evals]


@pytest.mark.parametrize(
    "device", [device for device, suites in registry.SUITES.items() if "lite" in suites]
)
def test_lite_suites_weigh_their_categories_equally(device: str) -> None:
    evals = registry.load_suite(device, "lite")["evals"]
    assert len(set(Counter(e["category"] for e in evals).values())) == 1


@pytest.mark.parametrize(
    ("device", "task", "core", "variant"),
    [
        ("meg", "age", "McNabb2025Wand", "_pooled"),
        ("meg", "sex", "Schoffelen2019TwoRest", "_pooled"),
        # its variants don't ship in neuralbench
        ("ieeg", "age", "Duan2026OmniIeeg", None),
    ],
)
def test_core_dataset_is_the_papers(
    device: str, task: str, core: str, variant: str | None
) -> None:
    assert registry._task_datasets(device, task)[0][0] == core
    if variant is not None:
        assert variant in registry.get_available_datasets(device, task)


@pytest.mark.parametrize(
    "device", [device for device, suites in registry.SUITES.items() if "lite" in suites]
)
def test_lite_suites_take_core_datasets(device: str) -> None:
    selection = registry._resolve_selection(device, "lite", None)
    assert all(stems == [None] for stems in selection.values()), selection


def test_suite_runs_alone_and_without_dataset() -> None:
    with pytest.raises(ValueError, match="on its own"):
        registry._validate_inputs("eeg", ["lite", "p3"], None, None)
    with pytest.raises(ValueError, match="drop --dataset"):
        registry._resolve_selection("eeg", "lite", "all")
    extended = registry._resolve_selection("eeg", "extended", None)
    assert extended == registry._resolve_selection("eeg", "all", "all")
    with pytest.raises(ValueError, match="drop --dataset"):
        registry._resolve_selection("eeg", "extended", "all")
    with pytest.raises(ValueError, match="Unknown suite"):
        registry.load_suite("eeg", "core")
    with pytest.raises(ValueError, match="no 'lite' suite: .*neuralbench fnirs all"):
        registry._validate_inputs("fnirs", ["lite"], None, None)


def test_task_tokens_pick_their_own_datasets() -> None:
    selection = registry._resolve_selection(
        "eeg", ["image:gifford2022,Xu2025Alljoined", "p3", "n2pc:all"], None
    )
    assert selection == {
        "image": ["gifford2022", "Xu2025Alljoined"],
        "n2pc": registry._resolve_datasets("eeg", "n2pc", "all"),
        "p3": [None],
    }
    # tasks without a token follow the dataset argument
    selection = registry._resolve_selection("eeg", ["image:gifford2022", "p3"], "all")
    assert selection["p3"] == registry._resolve_datasets("eeg", "p3", "all")
    assert selection["image"] == ["gifford2022"]


def test_task_tokens_are_validated_on_their_task() -> None:
    registry._validate_inputs("eeg", ["image:gifford2022", "p3"], None, None)
    with pytest.raises(ValueError, match="Unknown task"):
        registry._validate_inputs("eeg", ["imag:gifford2022"], None, None)
    with pytest.raises(ValueError, match="fixes its own datasets"):
        registry._validate_inputs("eeg", ["lite:gifford2022"], None, None)
    with pytest.raises(ValueError, match="separately"):
        registry._validate_inputs(
            "eeg", ["image:gifford2022"], None, None, allow_all=False
        )


def test_task_folds_run_with_the_full_benchmark() -> None:
    folds = registry.TASK_FOLDS["fmri"]
    assert set(folds) <= set(registry.UNVALIDATED_TASKS["fmri"])
    validated = {fold for fold, task in folds.items() if task in registry.TASKS["fmri"]}
    assert validated and validated <= set(registry._resolve_tasks("fmri", "all"))
