# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Render-only tabs must never run study loaders, estimators, or figure builders."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from helpers import edit_record
from lxml import html

from neuralreport import StudyValidation, _utils, cli, runner, single_file
from neuralreport.cache_graph import cache_root_id
from neuralreport.combine import combine_reports
from neuralreport.export import collect_export_files
from neuralreport.index import discover_reports
from neuralreport.neural_report import _collect_results
from neuralreport.single_file import build_single_file_html

_VALIDATION = StudyValidation.model_validate(
    {"decoding": {}, "encoding": {}, "tasks": {"video": {}, "action": {}}}
)


def source(
    root: Path,
    task: str,
    *,
    failed: bool = False,
    stamp: str = "2026-11-06T17:43:08+00:00",
    projection: str = "schaefer_2018",
    verdict: str | None = "ok",
) -> Path:
    folder = root / "study"
    folder.mkdir(exist_ok=True)
    cache = root / ".cache"
    cache.mkdir(exist_ok=True)
    (cache / "decoding.html").write_text(
        "<html><body><svg></svg></body></html>", encoding="utf8"
    )
    path = folder / f"study_{task}_validation.html"
    config = f'''study_name = "Test2023Meg"
description = "{task} specific description"
[neuro]
name = "FmriExtractor"
[neuro.projection]
name = "AtlasProjector"
atlas = "{projection}"
[neuro.projection.atlas_kwargs]
n_rois = 1000
[decoding]
[encoding]
'''
    events = 'eventsBrowser({"manifest": {}, "scoredType": "Video"})'
    page = f"""<html><head><title>Study</title></head><body><main>
<section class="report-section" id="overview"><h2>Overview</h2><p>{task} target</p></section>
<section class="report-section" id="events"><h2>Events</h2><div class="events-browser" x-data='{events}'></div></section>
<section class="report-section" id="decoding"><h2>Decoding</h2><p>{task} metric</p><div id="duplicate-figure">old inline plot</div></section>
<section class="report-section" id="encoding"><h2>Encoding</h2><img id="switch-image" src="../.cache/network.svg" /></section>
<section class="report-section" id="validation-configuration"><h2>Configuration</h2><button data-copy-target="merged-config-toml">Copy</button><code id="merged-config-toml">{config}</code></section>
</main></body></html>"""
    path.write_text(page, encoding="utf8")
    (cache / "network.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><text>plot</text></svg>', encoding="utf8"
    )
    record = {
        "task": task,
        "generated_at": stamp,
        "invocation_id": "synthetic-invocation",
        "effective_query": "subject_index < 3",
        "analyses": {}
        if failed
        else {
            "decoding": {"metric": "bac", "n_subjects_scored": 3, "grand_peak_r": 0.4},
            "encoding": {"metric": "corr", "n_subjects_scored": 3, "grand_peak_r": 0.7},
        },
        "index": {
            "study": "Test2023Meg",
            "device": "fMRI",
            "task": task.title(),
            "task_name": task,
            "verdict": verdict,
            "projection": "schaefer1000",
            "report": str(path.relative_to(root)),
            "tier": "light",
            "tier_query": "subject_index < 3",
            "figures": {"decoding": "../.cache/decoding.html"},
        },
        "cache_deps": {
            "cache_root": "identity-not-a-path",
            "top_level": [".cache"],
            "branches": [],
            "owned": {"old": ["entry"]},
        },
    }
    if verdict is not None:
        record["verdict"] = verdict
    path.with_suffix(".summary.json").write_text(json.dumps(record), encoding="utf8")
    return path


def external_sources(root: Path) -> tuple[list[Path], Path]:
    """Two sources whose figures live in an external cache, returned with it."""
    paths = [source(root, "video"), source(root, "action")]
    external = root.parent / f"{root.name}-external"
    external.mkdir()
    (root / ".cache").rename(external / "figures")
    for path in paths:
        path.write_text(
            path.read_text("utf8").replace("../.cache/", "../_cache/figures/"),
            encoding="utf8",
        )
        with edit_record(path) as record:
            record["index"]["figures"]["decoding"] = "../_cache/figures/decoding.html"
            record["cache_deps"]["cache_root"] = cache_root_id(external)
            record["cache_deps"]["top_level"] = ["figures"]
    return paths, external


def test_combine_reuses_reports_without_computation(tmp_path, monkeypatch):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    video = paths[0]
    video.write_text(
        video.read_text(encoding="utf8").replace(
            '<img id="switch-image" src="../.cache/network.svg" />',
            '<img id="switch-image" src="../.cache/network.svg" '
            'data-task-src="../.cache/other.svg" style="width:100%; height:auto" '
            'alt="Résumé &amp; details" data-analysis="network">'
            '<img id="placeholder" data-task-src="../.cache/other.svg">',
        ),
        encoding="utf8",
    )
    original = {p: p.read_bytes() for p in paths}
    forbids = []
    for name in (
        "route_study",
        "route_study_config",
        "validate_study",
        "_run_scoring_chains",
        "_make_report_figures",
    ):
        mock = Mock(side_effect=AssertionError("presentation must never compute"))
        monkeypatch.setattr(runner, name, mock)
        forbids.append(mock)
    out = tmp_path / "study" / "combined_validation.html"
    shared = tmp_path / "_static"
    shared.mkdir()
    sentinel = shared / "report.js"
    sentinel.write_text("existing scientific UI", encoding="utf8")
    combine_reports(paths, out, served_root=tmp_path)
    tree = html.fromstring(out.read_text(encoding="utf8"))
    ids = tree.xpath("//*[@id]/@id")
    assert len(ids) == len(set(ids))
    assert len(tree.xpath('//*[@role="tab"]')) == 2
    assert len(tree.xpath('//*[contains(@class,"events-browser")]')) == 1
    assert len(tree.xpath("//*[@data-task-panel]")) == 2
    assert "Balanced accuracy" in tree.text_content()
    assert "action specific description" in tree.text_content()
    assert tree.xpath('//*[@id="video--merged-config-toml"]')
    assert tree.xpath('//*[@data-copy-target="action--merged-config-toml"]')
    assert (
        'scoredType": null'
        in tree.xpath('//*[contains(@class,"events-browser")]/@x-data')[0]
    )
    assert not tree.xpath("//iframe")
    snapshots = tree.xpath(
        '//img[contains(@class,"cached-decoding-frame")]/@data-task-src'
    )
    assert len(snapshots) == 2
    assert all(s.startswith("data:image/") for s in snapshots)
    image = tree.get_element_by_id("video--switch-image")
    assert image.get("data-task-src") == "../.cache/network.svg"
    assert image.get("src") is None
    placeholder = tree.get_element_by_id("video--placeholder")
    assert placeholder.get("src") is None and placeholder.get("data-task-src") is None
    exported = html.fromstring(build_single_file_html(out, served_root=tmp_path))
    image = exported.get_element_by_id("video--switch-image")
    assert image.get("src").startswith("data:image/svg+xml;base64,")
    assert image.get("data-task-src") is None
    assert image.get("alt") == "Résumé & details"
    assert image.get("style") == "width:100%; height:auto"
    assert image.get("data-analysis") == "network"
    assert sentinel.read_text(encoding="utf8") == "existing scientific UI"
    assert all(p.read_bytes() == original[p] for p in paths)
    assert all(not m.called for m in forbids)
    record = json.loads(out.with_suffix(".summary.json").read_text(encoding="utf8"))
    assert record["render_only"] and record["cache_deps"]["owned"] == {}
    assert record["cache_deps"]["top_level"] == [".cache"]
    assert all(not m.called for m in forbids)


@pytest.mark.parametrize("configured", [False, True, "environment"])
def test_combine_external_cache_requires_trusted_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured: bool | str
) -> None:
    paths, external = external_sources(tmp_path)
    original = {path: path.read_bytes() for path in paths}
    out = tmp_path / "study" / "combined_validation.html"
    if not configured:
        with pytest.raises(FileNotFoundError, match="cached decoding"):
            combine_reports(paths, out, served_root=tmp_path)
        assert not out.exists()
        return
    if configured == "environment":
        monkeypatch.setenv("NEURALREPORT_CACHE_DIR", str(external))
        combine_reports(paths, out, served_root=tmp_path)
    else:
        combine_reports(paths, out, served_root=tmp_path, cache_dir=external)
    tree = html.fromstring(out.read_text("utf8"))
    snapshots = tree.xpath(
        '//img[contains(@class,"cached-decoding-frame")]/@data-task-src'
    )
    assert len(snapshots) == 2
    assert all(value.startswith("data:image/") for value in snapshots)
    assert not tree.xpath("//iframe")
    assert all(path.read_bytes() == original[path] for path in paths)


@pytest.mark.parametrize("invalid_source", [0, 1, "all"])
@pytest.mark.parametrize(
    "identity,configuration",
    [
        ("wrong", "argument"),
        ("wrong", "environment"),
        ("missing", "environment"),
        (None, "argument"),
        ("", "environment"),
        (42, "argument"),
    ],
)
def test_combine_rejects_wrong_external_cache_before_resource_reads(
    tmp_path, monkeypatch, configuration, invalid_source, identity
):
    paths, external = external_sources(tmp_path)
    for index, path in enumerate(paths):
        if invalid_source not in (index, "all"):
            continue
        with edit_record(path) as record:
            if identity == "missing":
                del record["cache_deps"]["cache_root"]
            else:
                record["cache_deps"]["cache_root"] = (
                    cache_root_id(tmp_path / "actual-source-cache")
                    if identity == "wrong"
                    else identity
                )
    original = {path: path.read_bytes() for path in paths}
    read_resource = Mock(
        side_effect=AssertionError("wrong-cache resource must not be read")
    )
    monkeypatch.setattr(single_file, "_read_resource", read_resource)
    options = {"cache_dir": external} if configuration == "argument" else {}
    if configuration == "environment":
        monkeypatch.setenv("NEURALREPORT_CACHE_DIR", str(external))
    out = tmp_path / "study" / "combined_validation.html"
    error = RuntimeError if invalid_source == "all" else ValueError
    message = (
        "source cache identity" if invalid_source == "all" else "share study.*cache root"
    )
    with pytest.raises(error, match=message):
        combine_reports(paths, out, served_root=tmp_path, **options)
    read_resource.assert_not_called()
    assert not out.exists()
    assert not _utils.record_path_for(out).exists()
    assert all(path.read_bytes() == original[path] for path in paths)


def test_missing_cached_decoding_refuses_compute(tmp_path):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    (tmp_path / ".cache" / "decoding.html").unlink()
    with pytest.raises(FileNotFoundError, match="cached decoding"):
        combine_reports(
            paths, tmp_path / "study" / "combined_validation.html", served_root=tmp_path
        )


@pytest.mark.parametrize(
    "different", [{"stamp": "2026-11-07T00:00:00Z"}, {"projection": "other_atlas"}]
)
def test_different_scientific_snapshot_rejected(tmp_path, different):
    paths = [source(tmp_path, "video"), source(tmp_path, "action", **different)]
    with pytest.raises(ValueError, match="share study"):
        combine_reports(
            paths, tmp_path / "study" / "combined_validation.html", served_root=tmp_path
        )


def test_failed_task_stays_visible_and_explicit(tmp_path):
    paths = [source(tmp_path, "video"), source(tmp_path, "action", failed=True)]
    out = combine_reports(
        paths, tmp_path / "study" / "combined_validation.html", served_root=tmp_path
    )
    tree = html.fromstring(out.read_text(encoding="utf8"))
    assert len(tree.xpath('//*[@role="tab"]')) == 2
    assert "Results unavailable" in tree.text_content()
    assert "Unavailable" in tree.xpath('//*[@id="tab-action"]')[0].text_content()


def test_duplicate_tasks_and_source_overwrite_rejected(tmp_path):
    paths = [source(tmp_path, "video"), source(tmp_path, "video")]
    with pytest.raises(ValueError, match="unique"):
        combine_reports(
            paths, tmp_path / "study" / "combined_validation.html", served_root=tmp_path
        )
    with pytest.raises(ValueError, match="overwrite"):
        combine_reports(paths, paths[0], served_root=tmp_path)


def test_cli_combine_not_implicit_validate(tmp_path, monkeypatch, capsys):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    monkeypatch.setattr(
        cli, "route_study", Mock(side_effect=AssertionError("no routing"))
    )
    cli.main(
        [
            "combine",
            *map(str, paths),
            "--output",
            str(tmp_path / "study" / "combined_validation.html"),
            "--served-root",
            str(tmp_path),
        ]
    )
    assert "no extraction or model fitting" in capsys.readouterr().out


def test_shared_projection_metadata_is_not_hidden_in_first_task(tmp_path):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    table = "<table><tr><th>Projection</th><td>Schaefer-2018 (1000 cortical parcels)</td></tr><tr><th>fMRI TR</th><td>1.49 s</td></tr><tr><th>Analysis sampling rate</th><td>Task-local 0.5 Hz</td></tr></table>"
    paths[0].write_text(
        paths[0]
        .read_text(encoding="utf8")
        .replace("<p>video target</p>", "<p>video target</p>" + table),
        encoding="utf8",
    )
    out = combine_reports(
        paths, tmp_path / "study" / "combined_validation.html", served_root=tmp_path
    )
    shared = html.fromstring(out.read_text(encoding="utf8")).xpath('//*[@id="overview"]')[
        0
    ]
    assert "Schaefer-2018 (1000 cortical parcels)" in shared.text_content()
    assert "fMRI TR" in shared.text_content()
    assert "Task-local 0.5 Hz" not in shared.text_content()


def test_resource_escape_rejected(tmp_path):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    paths[0].write_text(
        paths[0]
        .read_text(encoding="utf8")
        .replace("../.cache/network.svg", "../../outside.svg"),
        encoding="utf8",
    )
    with pytest.raises(ValueError, match="outside"):
        combine_reports(
            paths, tmp_path / "study" / "combined_validation.html", served_root=tmp_path
        )


def test_expanding_html_root_hint_rejected(tmp_path):
    folder = tmp_path / "served" / "study"
    folder.mkdir(parents=True)
    path = folder / "malformed.html"
    path.write_text(
        '<html><body><button id="export-single-file" data-served-root="../../"/></body></html>',
        encoding="utf8",
    )
    with pytest.raises(ValueError, match="expands outside"):
        build_single_file_html(path)


def test_single_file_retains_native_tabs(tmp_path):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    out = combine_reports(
        paths, tmp_path / "study" / "combined_validation.html", served_root=tmp_path
    )
    assert html.fromstring(out.read_text(encoding="utf8")).xpath(
        '//*[@id="back-to-index"]/@href'
    ) == ["../index.html"]
    single = html.fromstring(build_single_file_html(out, served_root=tmp_path))
    assert not single.xpath('//*[@id="back-to-index"]')
    assert len(single.xpath('//*[@role="tab"]')) == 2
    assert not single.xpath("//script[@src]|//iframe")
    assert single.xpath('//script[contains(text(),"initTaskTabs")]')


def test_export_manifest_includes_isolated_assets(tmp_path):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    out = combine_reports(
        paths,
        tmp_path / "study" / "study_all tasks#3_20261106T180000Z_validation.html",
        served_root=tmp_path,
    )
    assert (
        "%20tasks%233_20261106T180000Z_validation.assets/_static/report.js"
        in out.read_text(encoding="utf-8")
    )
    manifest = collect_export_files(tmp_path, include_index=False)
    asset_path = out.parent / (out.stem + ".assets") / "_static" / "task_tabs.js"
    assert any(f.path == asset_path for f in manifest.files)


def test_server_export_keeps_all_task_sections(tmp_path):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    out = combine_reports(
        paths, tmp_path / "study" / "combined_validation.html", served_root=tmp_path
    )
    exported = html.fromstring(
        build_single_file_html(out, served_root=tmp_path, layout="flat")
    )
    assert len(exported.xpath('//*[contains(@class,"task-export-section")]')) == 2
    assert not exported.xpath(
        '//*[@role="tab"]|//*[@data-task-src]|//*[@data-task-panel]'
    )
    assert not exported.xpath("//*[@hidden]")
    assert "video specific description" in exported.text_content()
    assert "action specific description" in exported.text_content()


@pytest.mark.parametrize(
    "target",
    [
        "combined.html",
        "root_validation.html",
        "nested/deeper/deep_validation.html",
        ".hidden/combined_validation.html",
        "_static/combined_validation.html",
    ],
)
def test_combined_output_requires_discoverable_layout(tmp_path, target):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    output = (
        tmp_path / target if target != "combined.html" else tmp_path / "study" / target
    )
    with pytest.raises(ValueError, match="Combined output must be"):
        combine_reports(paths, output, served_root=tmp_path)
    assert not output.exists()


def test_native_combined_output_is_discovered_and_exported(tmp_path):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    output = tmp_path / "study" / "combined_validation.html"
    result = combine_reports(paths, output, served_root=tmp_path)
    assert result == output
    assert result in {f.path for f in collect_export_files(tmp_path).files}
    assert any(
        e.report == "study/combined_validation.html" for e in discover_reports(tmp_path)
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "verdicts,expected",
    [
        (("ok", "ok"), "ok"),
        (("ok", "fail"), "fail"),
        (("ok", "alignment_suspect"), "alignment_suspect"),
        (("ok", None), "no_signal_check"),
        (("ok", "no_signal_check"), "no_signal_check"),
        (("ok", "unknown"), "no_signal_check"),
        ((None, "fail"), "fail"),
        ((None, None), "no_signal_check"),
    ],
)
def test_combined_verdict_is_order_independent(tmp_path, reverse, verdicts, expected):
    paths = [
        source(tmp_path, "video", verdict=verdicts[0]),
        source(tmp_path, "action", verdict=verdicts[1]),
    ]
    originals = {
        p: p.read_bytes()
        for report in paths
        for p in (report, _utils.record_path_for(report))
    }
    if reverse:
        paths.reverse()
    out = combine_reports(
        paths,
        tmp_path / "study" / "study_all_tasks_20261106T180000Z_validation.html",
        served_root=tmp_path,
    )
    record = json.loads(_utils.record_path_for(out).read_text(encoding="utf8"))
    assert record["verdict"] == record["index"]["verdict"] == expected
    api = _collect_results(
        study="Test2023Meg",
        tier="light",
        output_dir=tmp_path,
        slug="study",
        fields={},
        report_outputs=paths,
        validation=_VALIDATION,
    )
    assert api.verdict == expected
    assert api.passed is (expected == "ok")
    assert _utils.record_index(record)["verdict"] == expected
    assert record["index"]["task"] == "All tasks"
    assert record["index"]["task_name"] is None
    (entry,) = [e for e in discover_reports(tmp_path) if e.task == "All tasks"]
    assert entry.verdict == expected
    assert entry.task_name is None
    assert entry.projection == "schaefer1000"
    tree = html.fromstring(out.read_text(encoding="utf8"))
    assert tree.xpath(
        f"//a[@href='#validation-verdict'][contains(@class, 'verdict-{expected}')]"
    )
    assert tree.xpath(
        f"//*[@id='validation-verdict']//*[contains(@class, 'verdict-{expected}')]"
    )
    assert len(tree.xpath('//*[@role="tab"]')) == 2
    assert record["render_only"] and record["cache_deps"]["owned"] == {}
    assert all(p.read_bytes() == original for p, original in originals.items())


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("availability", ["unavailable", "partial", "zero-subjects"])
def test_combined_ok_requires_all_configured_results(tmp_path, reverse, availability):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    record_path = _utils.record_path_for(paths[1])
    with edit_record(paths[1]) as source_record:
        if availability == "unavailable":
            source_record["analyses"] = {}
        elif availability == "partial":
            del source_record["analyses"]["encoding"]
        else:
            source_record["analyses"]["decoding"]["n_subjects_scored"] = 0
    original = record_path.read_bytes()
    if reverse:
        paths.reverse()
    out = combine_reports(
        paths, tmp_path / "study" / "combined_validation.html", served_root=tmp_path
    )
    record = json.loads(_utils.record_path_for(out).read_text(encoding="utf8"))
    assert record["verdict"] == record["index"]["verdict"] == "no_signal_check"
    api = _collect_results(
        study="Test2023Meg",
        tier="light",
        output_dir=tmp_path,
        slug="study",
        fields={},
        report_outputs=paths,
        validation=_VALIDATION,
    )
    assert api.verdict == record["verdict"] and not api.passed
    assert next(t for t in api.tasks if t.task == "action").verdict == "no_signal_check"
    tree = html.fromstring(out.read_text(encoding="utf8"))
    assert "Results unavailable" in tree.text_content()
    assert tree.xpath(
        "//a[@href='#validation-verdict'][contains(@class, 'verdict-no_signal_check')]"
    )
    assert record_path.read_bytes() == original


def test_failed_verdict_is_not_hidden_by_an_unavailable_task(tmp_path):
    paths = [
        source(tmp_path, "video", verdict="fail"),
        source(tmp_path, "action", failed=True, verdict=None),
    ]
    out = combine_reports(
        paths, tmp_path / "study" / "combined_validation.html", served_root=tmp_path
    )
    record = json.loads(_utils.record_path_for(out).read_text(encoding="utf8"))
    assert record["verdict"] == record["index"]["verdict"] == "fail"
