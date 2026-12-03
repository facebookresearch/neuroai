# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import pytest
from helpers import DISCOVERED

from neuralreport import StudyValidation, TierOverlay, _snapshots, config, runner
from neuralreport.report import _fmri_projection_slug
from neuralreport.router import to_validation_toml
from neuralset.events import study


@pytest.mark.parametrize("name", list(DISCOVERED))
def test_study_validation_config(name: str) -> None:
    v = DISCOVERED[name]
    assert isinstance(v, StudyValidation)
    if v.tasks is not None:  # per-task configs are validated when merged
        assert v.tasks, f"{name}: tasks must not be empty when set"
        return
    if v.connectivity is not None:  # event-free: no epoching or model fields
        return
    if v.decoding is None and v.encoding is None:  # a metadata-only overview
        return
    assert v.event_type, f"{name}: event_type must not be empty"
    assert v.neuro, f"{name}: neuro config must not be empty"
    assert v.extractor, f"{name}: extractor config must not be empty"
    assert v.model, f"{name}: model config must not be empty"
    assert v.scoring, f"{name}: scoring config must not be empty"
    assert v.stop > v.start, f"{name}: stop must be > start"


def test_resolve_validation_missing() -> None:
    with pytest.raises((ValueError, ImportError)):
        config._resolve_validation("NonExistent9999", DISCOVERED)


def _install_fake_study_registry(monkeypatch: pytest.MonkeyPatch) -> type:
    """Register one fake Study in a monkeypatched in-memory catalog, sparing the
    real (mne/numba-backed) study packages."""

    class MyDemo2025Study:  # noqa: D401 - stand-in for a registered Study class
        __name__ = "MyDemo2025Study"

    registry = {"MyDemo2025Study": MyDemo2025Study}
    monkeypatch.setattr(study, "STUDIES", registry, raising=False)
    monkeypatch.setattr(study.Study, "catalog", classmethod(lambda cls: dict(registry)))

    def _fake_resolve(name: str = "") -> None:
        # raises as the real exact-name scan, so the case-insensitive fallback runs
        if name and name not in registry:
            raise ImportError(name)

    monkeypatch.setattr(study, "_resolve_study", _fake_resolve)
    return MyDemo2025Study


def test_study_resolution_is_case_insensitive(monkeypatch: pytest.MonkeyPatch) -> None:
    cls = _install_fake_study_registry(monkeypatch)
    for name in ("MyDemo2025Study", "mydemo2025study", "MYDEMO2025STUDY"):
        assert config._resolve_study_class(name) is cls, name
        msg = "the CLI accepts any casing: slugs and study_name use the class name"
        assert config.canonical_study_name(name) == "MyDemo2025Study", msg
    with pytest.raises(ImportError):
        config._resolve_study_class("NotAStudy9999")
    msg = "an unknown name is kept, so the not-found error names what was typed"
    assert config.canonical_study_name("StillUnknown9999") == "StillUnknown9999", msg


def test_decoding_config_chance_level_default_and_set() -> None:
    assert config.DecodingConfig().chance_level is None
    assert config.DecodingConfig(chance_level=0.5).chance_level == 0.5


def test_and_queries() -> None:
    assert config._and_queries(None, None) is None
    assert config._and_queries("a < 1", None) == "a < 1"
    assert config._and_queries(None, "b > 2") == "b > 2"
    assert config._and_queries("a < 1", "b > 2") == "(a < 1) and (b > 2)"


def test_study_validation_parses_tier_overlays() -> None:
    v = StudyValidation.model_validate(
        {
            "event_type": "Word",
            "tier": {
                "light": {"description": "3 subj", "query": "subject_index < 3"},
                "full": {"infra": {"cluster": "slurm", "timeout_min": 480}},
            },
        }
    )
    assert v.tier is not None
    assert isinstance(v.tier["light"], TierOverlay)
    assert v.tier["light"].query == "subject_index < 3"
    assert v.tier["full"].infra == {"cluster": "slurm", "timeout_min": 480}
    with pytest.raises(Exception):  # an overlay may not change the science
        TierOverlay.model_validate({"model": {"name": "RidgeCV"}})
    msg = "an overlay may set the decoding time_decimation (compute)"
    assert TierOverlay.model_validate({"time_decimation": 1}).time_decimation == 1, msg
    assert TierOverlay().time_decimation is None
    with pytest.raises(Exception):  # at least 1
        TierOverlay.model_validate({"time_decimation": 0})


def test_with_tier_decimation() -> None:
    v = StudyValidation.model_validate(
        {"event_type": "Word", "decoding": {"time_decimation": 10}}
    )
    full = config._with_tier_decimation(v, TierOverlay(time_decimation=1))
    msg = "the overlay's time_decimation replaces the decoding step's"
    assert full.decoding is not None and full.decoding.time_decimation == 1, msg
    msg = "on a copy"
    assert v.decoding is not None and v.decoding.time_decimation == 10, msg
    msg = "no tier value, or no decoding step: unchanged"
    assert config._with_tier_decimation(v, TierOverlay()) is v, msg
    no_decoding = StudyValidation(event_type="Word")
    assert config._with_tier_decimation(no_decoding, TierOverlay(time_decimation=1)) is (
        no_decoding
    ), msg


def test_resolve_tier() -> None:
    v = StudyValidation.model_validate(
        {"event_type": "Word", "tier": {"light": {"query": "subject_index < 3"}}}
    )
    msg = "no default_tier: None is a no-op overlay"
    assert config.resolve_tier(v, None).query is None, msg
    assert config.resolve_tier(v, "light").query == "subject_index < 3"
    assert config.resolve_tier(v, "LIGHT").query == "subject_index < 3", (
        "case-insensitive"
    )
    with pytest.raises(ValueError, match="not defined"):
        config.resolve_tier(v, "full")
    with pytest.raises(ValueError, match="none defined"):  # a study with no tiers
        config.resolve_tier(StudyValidation(event_type="Word"), "light")
    v = StudyValidation.model_validate(
        {
            "event_type": "Word",
            "default_tier": "light",
            "tier": {
                "light": {"query": "subject_index < 3"},
                "full": {"query": None},
            },
        }
    )
    msg = "no --tier falls back to default_tier"
    assert config.resolve_tier(v, None).query == "subject_index < 3", msg
    msg = "an explicit tier overrides the default"
    assert config.resolve_tier(v, "full").query is None, msg


def test_snapshot_key_and_report_filename() -> None:
    assert runner._snapshot_key("study") == "study"
    assert runner._snapshot_key("study", "image") == "study_image"
    msg = "the tier follows the optional task, lowercased: per-tier reports coexist"
    assert runner._snapshot_key("study", None, "light") == "study_light", msg
    assert runner._snapshot_key("study", "image", "Full") == "study_image_full", msg
    name = _snapshots.report_filename("study_image_full", "20261027T130600Z")
    assert name == "study_image_full_20261027T130600Z_validation.html"
    assert _snapshots.parse_report_stem(Path(name).stem) == (
        "study_image_full",
        "20261027T130600Z",
    ), "the filename round-trips to its key and stamp"
    assert (
        _snapshots.report_filename(
            runner._snapshot_key("study", None, "light", "schaefer1000"),
            "20261027T130600Z",
        )
        == "study_light_schaefer1000_20261027T130600Z_validation.html"
    ), "the fMRI projection follows the tier: same-tier Schaefer and fs5 passes coexist"
    assert (
        _snapshots.report_filename(
            runner._snapshot_key("study", None, "light", "fs5"), "20261027T130600Z"
        )
        == "study_light_fs5_20261027T130600Z_validation.html"
    )


def test_fmri_projection_slug_distinguishes_projection_axes() -> None:
    def _v(neuro: dict) -> StudyValidation:
        return StudyValidation.model_validate({"neuro": neuro})

    schaefer = _v(
        {
            "name": "FmriExtractor",
            "projection": {
                "name": "AtlasProjector",
                "atlas": "schaefer_2018",
                "atlas_kwargs": {"n_rois": 1000},
            },
        }
    )
    assert _fmri_projection_slug(schaefer) == "schaefer1000"

    surface = _v(
        {
            "name": "FmriExtractor",
            "projection": {"name": "SurfaceProjector", "mesh": "fsaverage5"},
        }
    )
    assert _fmri_projection_slug(surface) == "fs5"

    msg = "unprojected fMRI (parcels, masked voxels already reduced): no token"
    assert _fmri_projection_slug(_v({"name": "FmriExtractor"})) is None, msg
    msg = "non-fMRI filenames stay unchanged"
    assert _fmri_projection_slug(_v({"name": "EegExtractor"})) is None, msg


def test_load_validation_file_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "my_config.toml"
    path.write_text(to_validation_toml("Demo2025Eeg", "eeg", "image"), "utf-8")
    name, validation = config.load_validation_file(path)
    assert name == "Demo2025Eeg"
    assert isinstance(validation, StudyValidation)
    assert validation.extractor["name"] == "HuggingFaceImage"

    bad = tmp_path / "no_name.toml"
    bad.write_text('description = "no study_name here"\n', "utf-8")
    with pytest.raises(ValueError, match="study_name"):
        config.load_validation_file(bad)
