# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The fMRI model YAMLs, on the neuraltrain classes they build."""

import pytest

import neuralset as ns
from neuralbench import registry
from neuralbench.data import Data
from neuralbench.experiment_config import build_experiment_configs, merge_task_config
from neuralset.extractors.hf import HuggingFaceMixin


def test_brainof_word_offers_brainnetome_regions() -> None:
    # word assembles as speech (same Lebel runs), but building its configs loads
    # the Qwen3 tokenizer from the HuggingFace Hub: check the space offer only
    config = merge_task_config("fmri", "word", None)
    assert "mni2brainnetome246" in config["available_spaces"]


@pytest.mark.parametrize(
    "task",
    ["image", "visual_category", "video", "speech", "asd_diagnosis", "adhd_diagnosis"],
)
@HuggingFaceMixin.no_snapshot_download()
def test_brainof_bench_fmri_reads_brainnetome_regions(task: str) -> None:
    study = registry._task_datasets("fmri", task)[0][0]
    if study not in ns.Study.catalog():  # a study not in neuralfetch yet
        pytest.skip(f"{study} is not installed")
    configs = build_experiment_configs("fmri", task, model="brainof_fmri", quiet=True)
    assert configs and {c["space_name"] for c in configs} == {"mni2brainnetome246"}
    data = Data(**configs[0]["data"])
    assert isinstance(data.neuro, ns.extractors.FmriExtractor)
    projection = data.neuro.projection
    assert isinstance(projection, ns.extractors.AtlasProjector)
    assert projection.atlas == "brainnetome246" and projection.atlas_kwargs is None
    # the labels onto each scan's grid, as the authors average on the scan's grid,
    # with a row per region even if one is out of view
    assert projection.resampling_target == "data" and projection.keep_all_labels
    assert data.neuro.cleaning is not None and data.neuro.cleaning.standardize
    model = configs[0]["brain_model_config"]
    assert model["normalize"] is False and model["zero_channels"] == "mask"


@pytest.mark.parametrize(
    "model",
    ["brainmass", "brainof_fmri", "fmri_bnt", "fmri_brainnetcnn", "fmri_connectome"],
)
@HuggingFaceMixin.no_snapshot_download()
def test_parcel_models_clean_without_detrend(model: str) -> None:
    # their authors z-score each region without detrending
    study = registry._task_datasets("fmri", "sex")[0][0]
    if study not in ns.Study.catalog():
        pytest.skip(f"{study} is not installed")
    configs = build_experiment_configs("fmri", "sex", model=model, quiet=True)
    neuro = Data(**configs[0]["data"]).neuro
    assert isinstance(neuro, ns.extractors.FmriExtractor)
    assert neuro.cleaning is not None and neuro.cleaning.standardize
    assert not neuro.cleaning.detrend


@HuggingFaceMixin.no_snapshot_download()
def test_brainmass_cleans_as_its_paper() -> None:
    study = registry._task_datasets("fmri", "sex")[0][0]
    if study not in ns.Study.catalog():
        pytest.skip(f"{study} is not installed")
    configs = build_experiment_configs("fmri", "sex", model="brainmass", quiet=True)
    neuro = Data(**configs[0]["data"]).neuro
    assert isinstance(neuro, ns.extractors.FmriExtractor)
    cleaning = neuro.cleaning
    # C-PAC's 24 motion regressors and 0.01-0.08 Hz band-pass, no detrending (paper p. 5)
    assert (
        cleaning is not None
        and cleaning.confounds == "friston24"
        and not cleaning.detrend
    )
    assert (cleaning.high_pass, cleaning.low_pass, cleaning.filter) == (
        0.01,
        0.08,
        "butterworth",
    )


def test_cortexmae_models_low_pass_without_detrend() -> None:
    study = registry._task_datasets("fmri", "sex")[0][0]
    if study not in ns.Study.catalog():
        pytest.skip(f"{study} is not installed")

    def low_pass_and_detrend(model: str) -> tuple[bool, bool]:
        config = build_experiment_configs("fmri", "sex", model=model, quiet=True)[0]
        neuro = config["data"]["neuro"]
        pipeline = neuro.get("pipeline", {})
        cleaning = pipeline.get("clean", neuro).get("cleaning") or {}
        antialias = pipeline.get("resample", neuro).get("antialias", False)
        return antialias, cleaning.get("detrend", True)

    models = ("cortexmae_volume", "cortexmae_parcel", "cortexmae_readyneuro", "swift")
    expected = [(True, False)] * 3 + [(False, True)]
    assert [low_pass_and_detrend(m) for m in models] == expected
