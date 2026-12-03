# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Projection-branch merge regression tests: CLI, tasks, metadata, snapshots."""

from pathlib import Path

import pandas as pd
import pytest

from neuralreport import StudyValidation, cli, runner
from neuralreport._snapshots import parse_report_stem, report_filename
from neuralreport.config import _merge_task_config, resolve_tier
from neuralreport.report import _fmri_projection_slug
from neuralreport.router import RouteError, select_all_data_config, select_data_config


def events(space="MNI152NLin2009cAsym", metadata=False, diagnosis=False):
    rows = [
        dict(
            type="Fmri",
            start=0.0,
            duration=100.0,
            timeline=0,
            space=space,
            subject="sub-01",
        )
    ]
    if diagnosis:
        rows[0]["diagnosis"] = "control"
        rows.append(
            dict(
                type="Fmri",
                start=0.0,
                duration=100.0,
                timeline=1,
                space=space,
                subject="sub-02",
                diagnosis="case",
            )
        )
    elif not metadata:
        rows.extend(
            dict(type="Video", start=float(i), duration=1.0, timeline=0, subject="sub-01")
            for i in range(1, 8)
        )
        rows.extend(
            dict(
                type="Action",
                start=float(i + 1),
                duration=0.1,
                timeline=0,
                code=c,
                subject="sub-01",
            )
            for i, c in enumerate([0, 0, 1, 1, 0, 1])
        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    "selector,n_rois", [(None, 1000), ("schaefer1000", 1000), ("schaefer100", 100)]
)
def test_atlas_default_and_selector_all_tasks(selector, n_rois):
    d = select_all_data_config(events(), "Demo2025Fmri", fmri_projection=selector)
    v = StudyValidation.model_validate({k: x for k, x in d.items() if k != "study_name"})
    assert set(v.tasks) == {"video", "action"}
    for task in v.tasks.values():
        effective = _merge_task_config(v, task)
        assert effective.neuro["projection"]["atlas_kwargs"]["n_rois"] == n_rois
        assert _fmri_projection_slug(effective) == f"schaefer{n_rois}"
        assert "projection" not in resolve_tier(v, "light").model_dump()
        assert "projection" not in resolve_tier(v, "full").model_dump()
    assert v.tasks["action"].scoring["name"] == "BalancedAccuracy"
    assert v.tasks["video"].extractor["extractor"]["context"] == {
        "duration": 0.5,
        "overlap": 0.0,
    }


@pytest.mark.parametrize(
    "selector",
    ["fs5", "fsaverage3", "fsaverage4", "fsaverage5", "fsaverage6", "fsaverage7"],
)
def test_surface_selector(selector):
    d = select_all_data_config(events(), "Demo2025Fmri", fmri_projection=selector)
    mesh = "fsaverage5" if selector == "fs5" else selector
    expected = dict(name="SurfaceProjector", mesh=mesh)
    if mesh == "fsaverage5":
        expected["spatial_downsampling"] = "mean"
    assert all(t["neuro"]["projection"] == expected for t in d["tasks"].values())


@pytest.mark.parametrize("selector", ["fs5", "schaefer1000", "schaefer100"])
def test_metadata_keeps_explicit_projection(selector):
    d = select_data_config(
        events(metadata=True), "Demo2025Fmri", fmri_projection=selector
    )
    assert d["data_quality"]
    p = d["neuro"]["projection"]
    assert p["name"] == ("SurfaceProjector" if selector == "fs5" else "AtlasProjector")
    assert d["fmri_meta"]


@pytest.mark.parametrize("selector", ["fs5", "fsaverage6"])
def test_connectivity_rejects_surface_selection(selector):
    with pytest.raises(RouteError, match="connectivity requires"):
        select_data_config(
            events(diagnosis=True), "Demo2025Fmri", fmri_projection=selector
        )


def test_connectivity_rejects_mesh_override():
    with pytest.raises(RouteError, match="connectivity requires"):
        select_data_config(events(diagnosis=True), "Demo2025Fmri", mesh="fsaverage6")


def test_connectivity_honors_schaefer100():
    d = select_data_config(
        events(diagnosis=True), "Demo2025Fmri", fmri_projection="schaefer100"
    )
    assert d["neuro"]["projection"]["atlas_kwargs"]["n_rois"] == 100


def test_connectivity_rejects_surface_only():
    with pytest.raises(RouteError, match="volumetric"):
        select_data_config(events(space="fsaverage5", diagnosis=True), "Demo2025Fmri")


@pytest.mark.parametrize(
    "source,target", [("fsaverage3", "fs5"), ("fsaverage5", "fsaverage7")]
)
def test_surface_upsampling_rejected(source, target):
    with pytest.raises(RouteError, match="upsample"):
        select_data_config(events(space=source), "Demo2025Fmri", fmri_projection=target)


@pytest.mark.parametrize("selector", ["schaefer1000", "schaefer100", "fsaverage5"])
def test_cli_forwards_projection(monkeypatch, tmp_path, selector):
    captured = {}

    def route(name, **kw):
        captured.update(kw)
        return object()

    monkeypatch.setattr(cli, "route_study", route)
    monkeypatch.setattr(cli, "validate_study", lambda *a, **kw: None)
    cli.main(
        [
            "validate",
            "Demo2025Fmri",
            "--projection",
            selector,
            "--all-event-types",
            "--no-build-index",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert captured["fmri_projection"] == selector
    assert captured["route_all"]


def test_cli_projection_batch_forwarding(capsys, tmp_path):
    cli.main(
        [
            "validate",
            "Demo2025Fmri",
            "Other2025Fmri",
            "--projection",
            "schaefer1000",
            "--all-event-types",
            "--dry-run",
            "-j",
            "2",
            "--output-dir",
            str(tmp_path),
        ]
    )
    out = capsys.readouterr().out
    assert "--projection schaefer1000" in out and "--all-event-types" in out


@pytest.mark.parametrize(
    "extra",
    [
        ["--projection", "schaefer1000", "--mesh", "fsaverage5"],
        ["--projection", "garbage"],
    ],
)
def test_cli_bad_projection_fails_early(extra, tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["validate", "Demo2025Fmri", "--output-dir", str(tmp_path), *extra])


def test_cli_config_projection_rejected(tmp_path):
    with pytest.raises(SystemExit, match="auto-routing"):
        cli.main(
            [
                "validate",
                "--config",
                str(tmp_path / "does-not-exist.toml"),
                "--projection",
                "schaefer1000",
            ]
        )


def test_snapshot_projection_roundtrip():
    key = runner._snapshot_key("demo2025fmri", "video", "light", "schaefer1000")
    name = report_filename(key, "20261106T150000Z")
    assert parse_report_stem(Path(name).stem) == (key, "20261106T150000Z")
    assert "_light_schaefer1000_" in name
    assert key != runner._snapshot_key("demo2025fmri", "video", "light", "fs5")


@pytest.mark.parametrize("codes", [[0] * 6, [0, 1, 0, 1, 0, 1]])
def test_single_action_route_survives_degenerate_stimulus(codes):
    rows = [dict(type="Eeg", timeline=0, start=0.0)]
    rows.extend(
        dict(type="Stimulus", timeline=0, start=float(i), code=c)
        for i, c in enumerate(codes)
    )
    rows.extend(
        dict(type="Action", timeline=0, start=float(i), code=c)
        for i, c in enumerate([0, 0, 1, 1, 0, 1])
    )
    config = select_all_data_config(pd.DataFrame(rows), "Demo2025Eeg")
    assert "tasks" not in config
    assert config["event_type"] == "Action"
    assert config["scoring"]["name"] == "BalancedAccuracy"
    assert config["decoding"]["chance_level"] == 0.5


@pytest.mark.parametrize("task", [None, "action"])
def test_validate_collects_exact_current_task_reports(monkeypatch, tmp_path, task):
    config = select_all_data_config(events(), "Test2023Meg")
    validation = StudyValidation.model_validate(
        {k: value for k, value in config.items() if k != "study_name"}
    )
    captured = []

    def run(**kwargs):
        captured.append(kwargs["report_path"])
        return kwargs["report_path"]

    monkeypatch.setattr(runner, "_run_single_task", run)
    outputs = []
    result = runner.validate_study(
        "Test2023Meg",
        tmp_path,
        validation,
        study_folder=tmp_path,
        task=task,
        report_outputs=outputs,
    )
    assert outputs == captured
    assert len(outputs) == (2 if task is None else 1)
    assert all("_light_schaefer1000_" in path.name for path in outputs)
    assert result == outputs[-1]


def test_schaefer_network_variant_has_distinct_identity():
    projection = {
        "name": "AtlasProjector",
        "atlas": "schaefer_2018",
        "atlas_kwargs": {"n_rois": 1000, "yeo_networks": 17},
    }
    validation = StudyValidation(
        neuro={"name": "FmriExtractor", "projection": projection}
    )
    assert _fmri_projection_slug(validation) == "schaefer1000-yeo17"


@pytest.mark.parametrize(
    "source,selector",
    [
        ("T1w", None),
        ("custom", None),
        ("scanner", None),
        ("CIFTI", None),
        ("T1w", "schaefer1000"),
        ("T1w", "schaefer100"),
        ("T1w", "fs5"),
    ],
)
def test_standard_projections_require_registered_volume(source, selector):
    with pytest.raises(RouteError, match="MNI-registered"):
        select_all_data_config(
            events(space=source), "Demo2025Fmri", fmri_projection=selector
        )


@pytest.mark.parametrize("source", ["T1w", "custom"])
def test_mesh_override_requires_registered_volume(source):
    with pytest.raises(RouteError, match="MNI-registered"):
        select_data_config(events(space=source), "Demo2025Fmri", mesh="fsaverage5")


@pytest.mark.parametrize("source", ["T1w", "custom", "scanner"])
def test_metadata_only_native_data_does_not_need_projection(source):
    config = select_data_config(events(space=source, metadata=True), "Demo2025Fmri")
    assert config["data_quality"]
    assert "projection" not in config["neuro"]
    assert config["neuro"]["query"] == f"space == '{source}'"


def test_explicit_metadata_projection_requires_registered_volume():
    with pytest.raises(RouteError, match="MNI-registered"):
        select_data_config(
            events(space="custom", metadata=True),
            "Demo2025Fmri",
            fmri_projection="schaefer1000",
        )


def test_reduced_data_rejects_explicit_mesh():
    with pytest.raises(RouteError, match="reduced fMRI"):
        select_data_config(
            events(space="custom"), "Gifford2025Algonauts", mesh="fsaverage5"
        )
