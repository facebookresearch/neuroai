# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import json
import os
import re
import typing as tp
from pathlib import Path

import pytest
from helpers import STAMP, edit_record, report_rel, write_record
from lxml import html

from neuralreport import ConnectivityConfig, StudyValidation, cache_graph, index
from neuralreport._assets import read_static
from neuralreport._utils import record_path_for
from neuralreport.config import _task_label
from neuralreport.report import _index_record


def test_task_label() -> None:
    def label(
        target_type: tp.Literal["categorical", "continuous"] | None = None,
        **kwargs: tp.Any,
    ) -> str:
        if target_type is not None:
            kwargs["connectivity"] = ConnectivityConfig(
                target_field="x", target_type=target_type
            )
        return _task_label(StudyValidation(**kwargs))

    assert label(event_type="Image") == "Image"
    assert label(event_type="Word") == "Word"
    assert label("categorical") == "Classification"
    assert label("continuous") == "Regression"
    msg = "structural-only connectivity"
    assert _task_label(StudyValidation(connectivity=ConnectivityConfig())) == (
        "Connectivity"
    ), msg
    assert label() == "Other"
    assert label("categorical", event_type="Stimulus") == "Stimulus", "event type wins"
    msg = "a recording event type is not a task: the connectivity target names it"
    assert label("categorical", event_type="Eeg") == "Classification", msg
    assert label("continuous", event_type="Fmri") == "Regression", msg
    assert label(event_type="Ieeg") == "Other", "the modality is the row, never a column"


def test_normalize_task_drops_recording_types() -> None:
    msg = "a legacy record filed under its modality falls back to Other"
    assert index._normalize_task("Eeg") == "Other", msg
    assert index._normalize_task("Sentence") == "Word"
    assert index._normalize_task("Classification") == "Classification"


def test_ordered_scaffolds() -> None:
    msg = "the full canonical scaffold renders, even empty; unknowns appended sorted"
    devices = ["MEG", "EEG", "iEEG", "fNIRS", "EMG", "fMRI", "?"]
    assert index._ordered_devices({"fMRI", "EEG", "?"}) == devices, msg
    tasks = index._ordered_tasks({"Classification", "Image", "Hfo"})
    assert tasks == [
        "Image",
        "Word",
        "Audio",
        "Video",
        "Stimulus",
        "Action",
        "Hfo",  # study-specific event types, then the trailing columns
        "Classification",
        "Regression",
        "Connectivity",
        "Other",
    ], msg


def _write_manifest(
    output_dir: Path, key: str, manifest: dict, *, live: bool = True, stamp: str = STAMP
) -> None:
    """Write one snapshot of *key*: its report HTML plus the record beside it, at
    the stamped path the runner writes unless *manifest* names a nested
    ``report``.  With ``live=False`` only the record is written, as if its report
    had been deleted."""
    report = manifest.get("report")
    if not isinstance(report, str) or "/" not in report:
        manifest["report"] = report_rel(key, stamp)
    if live:
        _write_report(output_dir, manifest["report"])
    write_record(output_dir, key, manifest)


def _index_fields(
    study_cls: type,
    validation: StudyValidation,
    report_path: Path,
    cache_path: Path,
    figures: object,
    **kwargs: object,
) -> dict:
    """The ``index`` block of the record fields built for a report."""
    record = _index_record(
        study_cls,  # type: ignore[arg-type]
        validation,
        report_path,
        cache_path,
        figures,
        **kwargs,  # type: ignore[arg-type]
    )
    assert set(record) == {"index", "cache_deps"}
    msg = "built in memory for the runner's record: nothing lands in the cache"
    assert not (cache_path / "index").exists(), msg
    return record["index"]


def _embedded_json(text: str, name: str) -> tp.Any:
    """Parse a ``window.<name> = <json>;`` global embedded in index.html: the page
    renders client-side (Alpine) from these payloads."""
    match = re.search(
        r"window\." + re.escape(name) + r" = (.*?);</script>", text, re.DOTALL
    )
    assert match, f"{name} global not found in index.html"
    return json.loads(match.group(1))


def _write_report(output_dir: Path, name: str) -> None:
    path = output_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("<html><body>report</body></html>", encoding="utf-8")


def _setup_dataset(output_dir: Path) -> None:
    """Three manifests and their reports, the cache colocated."""
    _write_manifest(  # EEG event-locked (decoding)
        output_dir,
        "grootswagers2022human",
        {
            "study": "Grootswagers2022Human",
            "task": "Image",
            "device": "EEG",
            "figures": {"decoding": "../.cache/x/decoding.html"},
            "primary": "../.cache/x/decoding.html",
            "primary_kind": "html",
            "verdict": "ok",
        },
    )

    _write_manifest(  # EEG connectivity classification
        output_dir,
        "albrecht2019increased",
        {
            "study": "Albrecht2019Increased",
            "task": "Classification",
            "device": "EEG",
            "figures": {"connectivity": "../.cache/y/confusion.svg"},
            "primary": "../.cache/y/confusion.svg",
            "primary_kind": "image",
            "verdict": "fail",
        },
    )

    _write_manifest(  # fMRI event-locked (encoding html primary)
        output_dir,
        "allen2022massive",
        {
            "study": "Allen2022Massive",
            "task": "Image",
            "device": "fMRI",
            "figures": {"encoding": "../.cache/z/grand_average.html"},
            "primary": "../.cache/z/grand_average.html",
            "primary_kind": "html",
            "verdict": "alignment_suspect",
        },
    )


def test_discover_reports_reads_manifests(tmp_path: Path) -> None:
    _setup_dataset(tmp_path)
    entries = index.discover_reports(tmp_path)
    by_study = {e.study: e for e in entries}
    assert set(by_study) == {
        "Grootswagers2022Human",
        "Albrecht2019Increased",
        "Allen2022Massive",
    }
    assert by_study["Albrecht2019Increased"].task == "Classification"
    assert by_study["Albrecht2019Increased"].device == "EEG"
    assert by_study["Albrecht2019Increased"].verdict == "fail"
    assert by_study["Allen2022Massive"].primary_kind == "html"
    assert by_study["Allen2022Massive"].verdict == "alignment_suspect"
    msg = "kept report-relative, rebased onto the index when rendered"
    assert by_study["Grootswagers2022Human"].primary == "../.cache/x/decoding.html", msg
    msg = "an entry carries its snapshot's date: none here"
    assert by_study["Grootswagers2022Human"].generated == "", msg
    assert by_study["Grootswagers2022Human"].primary_kind == "html"
    assert by_study["Grootswagers2022Human"].verdict == "ok"
    cells = index.build_cells(entries)
    assert {e.study for e in cells[("EEG", "Image")]} == {"Grootswagers2022Human"}
    assert {e.study for e in cells[("EEG", "Classification")]} == {
        "Albrecht2019Increased"
    }
    assert {e.study for e in cells[("fMRI", "Image")]} == {"Allen2022Massive"}


def test_discover_reports_folds_text_task_onto_word(tmp_path: Path) -> None:
    study = {"study": "Bel2026PetitRead", "task": "Text", "device": "MEG"}
    _write_manifest(tmp_path, "bel2026petitread", study)
    (entry,) = index.discover_reports(tmp_path)
    assert entry.task == "Word", "Text is scored like Word: it shares its column"


def test_discover_skips_unlistable_reports(tmp_path: Path) -> None:
    study = {"study": "Ghost", "task": "Image", "device": "EEG"}
    _write_manifest(tmp_path, "ghost", study, live=False)  # its report is gone
    _write_report(tmp_path, report_rel("legacy2020study"))  # a stale, recordless run
    study = {"study": "Nodevice2021Study", "task": "Image", "device": ""}
    _write_manifest(tmp_path, "nodevice2021study", study)  # no resolved device
    assert index.discover_reports(tmp_path) == []


def test_build_index_writes_html(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEURALREPORT_TRUST_EXPLORER_FRAGMENT", raising=False)
    output_dir = tmp_path
    _setup_dataset(output_dir)
    out_file = index.build_index(output_dir)
    assert out_file == output_dir / "index.html"
    text = out_file.read_text(encoding="utf-8")
    msg = "the page title, not a leaked per-cell tooltip"
    assert "<title>NeuralReport Index</title>" in text, msg
    msg = "the Alpine component and a static x-for skeleton"
    assert 'x-data="indexApp(' in text, msg
    assert '<table class="matrix">' in text, msg
    tree = html.fromstring(text)
    assert tree.xpath(
        '//*[@class="matrix-scroll" and @tabindex="0"]/table[@class="matrix"]'
    )
    assert tree.xpath('//dialog[@aria-labelledby="modal-title"]//button[@autofocus]')
    assert '<template x-for="device in devices"' in text, msg
    msg = "a hidden widest tally sizes the cell: the tier switch never resizes it"
    assert '<span class="tally tally-live">' in text, msg
    assert '<span class="tally tally-ghost"' in text, msg
    assert 'class="verdict-legend"' in text
    assert 'class="cell-btn v-' not in text, "verdicts show as pips, not a background"
    msg = "an ES module from _static/, before the deferred Alpine bundle it registers in"
    assert '<script type="module" src="_static/index.js"></script>' in text, msg
    assert text.index('src="_static/index.js"') < text.index("<script defer"), msg
    assert text.index("[x-cloak] { display: none !important; }") < text.index(
        '<div class="index-wrap"'
    )
    for name in ("index.js", "index_app.js", "dom_utils.js", "ui.js"):
        assert (output_dir / "_static" / name).is_file()

    cells = _embedded_json(text, "__INDEX_CELLS__")
    meta = _embedded_json(text, "__INDEX_META__")
    _embedded_json(text, "__VERDICT_SEVERITY__")
    assert "Classification" in meta["tasks"], "columns come from the meta scaffold"
    msg = "the client's index.manifest.json poll is tunable from Python"
    assert meta["poll_interval_ms"] == 5000, msg
    assert meta["tiers"] == [], "untiered: the client keeps the tier switch hidden"
    tier_reports = [r for c in cells for s in c["studies"] for r in s["reports"]]
    reports = {r["report"] for r in tier_reports}
    assert report_rel("albrecht2019increased") in reports
    assert report_rel("allen2022massive") in reports
    primaries = {r["primary"] for r in tier_reports}
    assert ".cache/x/decoding.html" in primaries
    verdicts = {r["verdict"] for r in tier_reports}
    assert {"ok", "fail", "alignment_suspect"} <= verdicts

    manifest = json.loads(
        (output_dir / "index.manifest.json").read_text(encoding="utf-8")
    )
    msg = "the same payload in the sidecar the page polls for live refresh"
    assert manifest["cells"] == cells, msg
    assert manifest["meta"] == meta, msg
    assert 'class="page-view-switch"' not in text
    explorer = output_dir / index.EXPLORER_FRAGMENT
    explorer.write_text('<div id="study-explorer">Study fragment</div>', encoding="utf-8")
    index.write_index_html(
        index.build_cells(index.discover_reports(output_dir)), [], out_file
    )
    assert 'id="study-explorer"' not in out_file.read_text(encoding="utf-8")
    monkeypatch.setenv("NEURALREPORT_TRUST_EXPLORER_FRAGMENT", "1")
    index.write_index_html(
        index.build_cells(index.discover_reports(output_dir)), [], out_file
    )
    page = out_file.read_text(encoding="utf-8")
    assert 'class="page-view-switch"' in page
    assert '<div id="study-explorer">Study fragment</div>' in page
    assert page.count('<dialog class="modal"') == 1
    tree = html.fromstring(page)
    (controls,) = tree.xpath('//*[@class="index-header-controls"]')
    groups = [
        child
        for child in controls
        if child.get("class") in ("tier-switch", "page-view-switch")
    ]
    assert [group.get("class") for group in groups] == ["tier-switch", "page-view-switch"]
    (theme_button,) = controls.xpath('./button[@id="theme-toggle"]')
    assert theme_button.get("x-show") is None
    (report_filter,) = controls.xpath('.//select[@id="study-report-filter"]')
    wrapper = report_filter.getparent()
    assert wrapper.get("class") == "study-report-filter-wrap"
    assert wrapper.get("x-show") == "pageView === 'studies' && studyFilter === null"
    assert report_filter.get("aria-label") == "Report availability"
    assert report_filter.get("x-model") == "studyReportFilter"
    assert wrapper.xpath('./svg[@aria-hidden="true"]/path')
    assert not (output_dir / "_static/alpine-3.14.1.min.js").exists()


def test_study_preview_reuses_the_index_dialog() -> None:
    actions = index.study_preview_actions()
    text = index._render_index_html(
        {"cells": [], "meta": {}, "severity": {}}, explorer_html=actions
    )
    tree = html.fromstring(text)
    assert len(tree.xpath("//dialog")) == 1
    (header_preview,) = tree.xpath(
        '//*[@class="index-header-controls"]/button[@aria-label="Preview neuralreports"]'
    )
    assert header_preview.text_content() == "Preview"
    assert len(tree.xpath('//*[@class="study-preview-row"]//button')) == 1
    (preview_button,) = tree.xpath('//*[@class="study-preview-row"]//button')
    assert all(
        button.get(":disabled") == "!hasStudyReports"
        for button in (header_preview, preview_button)
    )
    tablists = tree.xpath('//*[@role="tablist"]')
    assert all(tablist.get("@keydown") == "tabKeydown($event)" for tablist in tablists)
    assert all(
        button.get(":tabindex") is not None
        for tablist in tablists
        for button in tablist.xpath('./button[@role="tab"]')
    )
    study_panel = tree.xpath('//*[@id="modal-panel-studies"]')[0]
    assert study_panel.get(":aria-labelledby") == (
        "studyMode ? 'modal-title' : 'modal-tab-studies'"
    )
    assert preview_button.getparent().getparent().get(":class") == (
        "{'is-unavailable': !hasStudyReports}"
    )
    assert tree.xpath('//dialog[@aria-labelledby="modal-title"]//button[@autofocus]')
    (tooltip,) = tree.xpath('//*[@role="tooltip"]')
    assert tooltip.getparent().tag == "dialog"
    assert tooltip.get("x-show") is None and tooltip.get("style") is None
    assert tooltip.get(":aria-hidden") == "!chartTooltip.study"
    assert [child.get("x-text") for child in tooltip] == [
        "chartTooltip.study",
        "chartTooltip.score",
        "chartTooltip.time",
    ]
    assert (
        '@neuralreport-study-selected.window="selectStudy($event.detail?.study)"' in text
    )
    assert ':srcdoc="previewDocument(s.preview)"' in text
    frames = tree.xpath("//dialog//iframe")
    assert len(frames) == 3
    assert all(frame.get("sandbox") == "allow-scripts" for frame in frames)
    assert all(frame.get("referrerpolicy") == "no-referrer" for frame in frames)
    assert all(frame.get("@load") is None for frame in frames)
    (shell,) = tree.xpath('/html/body/div[@class="index-wrap"]')
    assert shell.get("x-data").endswith(", false, true, true)")
    (retry,) = tree.xpath(
        '//dialog//button[@class="index-action" and @x-show="s.preview?.error"]'
    )
    assert retry.get("@click") == "syncStudyPreviews()"
    assert ':src="s.preview.image"' in text
    assert "!studyMode && s.active.primary" in text
    assert (
        'x-effect="observeCard($el, s.key, modalOpen && previewLoaded && !previewLoading)"'
        in text
    )
    assert "'preview-slot': s.active.primary" in text
    assert ".preview-slot { min-height:22rem; }" in read_static("index.css")
    assert "Tiered reports" in actions and "View report list" in actions
    assert "studyPreviewApp" not in text
    (empty_preview,) = tree.xpath('//p[contains(@x-text, "No neuralreports available")]')
    assert empty_preview.getparent().get("x-if") == (
        "!modalStudies.length && (!studyMode || "
        "(previewLoaded && !previewLoading && !previewError))"
    )


def test_index_inline_json_preserves_text_without_inserting_markup() -> None:
    label = "Study <A> & O'Reilly"
    cells = [{"studies": [{"study": label}]}]
    text = index._render_index_html(
        {"cells": cells, "meta": {"title": label}, "severity": {}}
    )
    assert html.fromstring(text).xpath("//title/text()") == [label]
    assert label not in text
    assert r"Study \u003cA\u003e \u0026 O\u0027Reilly" in text
    assert _embedded_json(text, "__INDEX_CELLS__") == cells


def test_pearson_aliases_share_an_overview_metric() -> None:
    def label(metric: str) -> str:
        curve = index._decoding_curve(
            {
                "analyses": {
                    "decoding": {
                        "metric": metric,
                        "curve": {"times": [0.0], "values": [0.2]},
                    }
                }
            }
        )
        assert curve is not None
        return curve["metric"]

    assert {
        label(name) for name in ("corr", "Correlation", "correlation", "pearsonr")
    } == {"Pearson r"}
    assert label("acc") == label("Accuracy") == "Accuracy"
    assert label("Acc") != label("BalancedAccuracy")
    assert label("SpearmanR") == "Spearman ρ"


def test_cell_overview_curves_and_averaged_spatial_map(tmp_path: Path) -> None:
    grid = {"kind": "topomap", "metric": "Pearson r", "grid": [[0.1, 0.2]] * 2}
    for slug, study, tiers in [
        ("studya", "StudyA", ["light", "full"]),
        ("studyb", "StudyB", ["light"]),
    ]:
        for tier in tiers:
            sidecar = tmp_path / ".cache" / f"{slug}-{tier}" / "spatial.json"
            sidecar.parent.mkdir(parents=True)
            sidecar.write_text(json.dumps(grid), encoding="utf-8")
            curve: dict[str, list[float | None]] = {
                "times": [0.0, 0.1, 0.2, float("inf")],
                "values": [0.01, float("nan"), float("-inf"), 0.05],
            }
            _write_manifest(
                tmp_path,
                f"{slug}_{tier}",
                {
                    "study": study,
                    "task": "Image",
                    "device": "EEG",
                    "tier": tier,
                    "report": f"{slug}/{slug}_{tier}_{STAMP}_validation.html",
                    "spatial": f"../.cache/{slug}-{tier}/spatial.json",
                    "analyses": {
                        "encoding": {
                            "metric": ("corr" if tier == "light" else "correlation")
                            if slug == "studya"
                            else "pearsonr"
                        },
                        "decoding": (
                            {
                                "metric": "corr" if tier == "light" else "correlation",
                                "chance": 0.0,
                                "curve": curve,
                            }
                            if slug == "studya"
                            else {
                                "metric": "balancedaccuracy",
                                "chance": 0.375,
                                "class_counts": [3],
                                "curve": {**curve, "chance": 1 / 3},
                            }
                        ),
                    },
                },
            )
    text = index.build_index(tmp_path).read_text(encoding="utf-8")
    (cell,) = _embedded_json(text, "__INDEX_CELLS__")
    report = cell["studies"][0]["reports"][0]
    manifest = (tmp_path / "index.manifest.json").read_text(encoding="utf-8")
    assert "NaN" not in manifest and "Infinity" not in manifest
    assert json.loads(manifest)["cells"] == [cell]
    curve = {"times": [0.0, 0.1, 0.2, None], "values": [0.01, None, None, 0.05]}
    msg = "each tier report carries its own curve with non-finite samples as gaps"
    assert report["decoding"] == {
        **curve,
        "chance": 0.0,
        "class_counts": None,
        "metric": "Pearson r",
    }, msg
    classifying = cell["studies"][1]["reports"][0]["decoding"]
    assert classifying == {
        **curve,
        "chance": 1 / 3,
        "class_counts": [3],
        "metric": "Balanced accuracy",
    }, msg
    legacy = {"metric": "bac", "chance": 0.5, "curve": curve}
    legacy_curve = index._decoding_curve({"analyses": {"decoding": legacy}})
    assert legacy_curve is not None and legacy_curve["chance"] is None
    msg = "one averaged map per header tier option, counting each study once"
    assert {k: v["n_studies"] for k, v in cell["spatial"].items()} == {
        "": 2,
        "full": 1,
        "light": 2,
    }, msg
    assert all((tmp_path / v["url"]).is_file() for v in cell["spatial"].values())
    tree = html.fromstring(text)
    tabs = tree.xpath('//*[@role="tablist"]/button[@role="tab"]')
    assert [t.get("id") for t in tabs] == ["modal-tab-overview", "modal-tab-studies"]
    assert tree.xpath('//*[@role="group" and @aria-label="Decoding metric"]')

    current = [tmp_path / v["url"] for v in cell["spatial"].values()]
    directory = current[0].parent
    stale = directory / ("a" * 16 + ".svg")
    recent = directory / ("b" * 16 + ".html")
    unrelated = directory / "custom.svg"
    for path in (stale, recent, unrelated):
        path.write_text("fixture", encoding="utf-8")
    link = directory / ("c" * 16 + ".svg")
    link.symlink_to(unrelated)
    old = stale.stat().st_mtime - 2 * 24 * 60 * 60
    for path in [stale, unrelated, *current]:
        os.utime(path, (old, old))
    with (
        (tmp_path / "index.html").open(encoding="utf-8") as previous_html,
        (tmp_path / "index.manifest.json").open(encoding="utf-8") as previous_manifest,
    ):
        index.build_index(tmp_path)
        assert (
            os.fstat(previous_html.fileno()).st_ino
            != (tmp_path / "index.html").stat().st_ino
        )
        assert (
            os.fstat(previous_manifest.fileno()).st_ino
            != (tmp_path / "index.manifest.json").stat().st_ino
        )
        assert previous_html.read() == text
        assert previous_manifest.read() == manifest
    assert stale.is_file(), "routine rebuilds leave other generations alone"
    index.build_index(tmp_path, prune_overview=True)
    assert not stale.exists()
    assert all(path.is_file() for path in [*current, recent, unrelated])
    assert link.is_symlink()


def test_index_overview_uses_declared_resource_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    output = tmp_path / "reports"
    default = output / ".cache"
    relocated, additional = tmp_path / "relocated", output / "analysis-cache"
    namespace = "config=a & b"
    roots = {"0" * 16: relocated, cache_graph.cache_root_id(additional): additional}
    grid = {"kind": "topomap", "metric": "Pearson r", "grid": [[0.9] * 2] * 2}
    for root, value in [
        (default, 0.9),
        (relocated, 0.2),
        (additional, 0.4),
        (output / "_cache", 0.6),
    ]:
        path = root / namespace / "spatial.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({**grid, "grid": [[value] * 2] * 2}), encoding="utf-8")
    for root_id, slug, prefix in zip(roots, ["a", "b"], [".cache", "_cache"]):
        _write_manifest(
            output,
            slug,
            {
                "study": slug,
                "device": "EEG",
                "task": "Image",
                "spatial": f"../{prefix}/config=a%20%26%20b/spatial.json",
                "analyses": {"encoding": {"metric": "corr"}},
                "cache_deps": {"cache_root": root_id, "top_level": [namespace]},
            },
        )
    _write_manifest(
        output,
        "analysis-cache",
        {
            "study": "Cache stray",
            "device": "EEG",
            "report": "analysis-cache/stray_validation.html",
        },
    )
    _write_report(additional, "nested/orphan_validation.html")
    visited: list[Path] = []
    walk = os.walk

    def track_walk(*args, **kwargs):
        for row in walk(*args, **kwargs):
            visited.append(Path(row[0]))
            yield row

    scores: list[float] = []

    def draw(values, metric):
        scores.append(float(values[0, 0]))
        return "<svg/>"

    monkeypatch.setattr(index.os, "walk", track_walk)
    monkeypatch.setattr(index._overview, "_topomap_svg", draw)
    entries = index.discover_reports(output, resource_roots=roots)
    assert [(e.resource_root_id, e.resource_namespaces) for e in entries] == [
        (root_id, frozenset({namespace})) for root_id in roots
    ]
    staging = tmp_path / "staging"
    staging.mkdir()
    _, manifest, count = index.render_index(
        output, resource_roots=roots, overview_dir=staging
    )
    assert count == 2
    assert json.loads(manifest)["cells"][0]["spatial"][""]["n_studies"] == 2
    index.build_index(output, resource_roots=roots)
    assert scores == pytest.approx([0.3, 0.3])
    assert additional not in visited and not any(
        "orphan" in r.message for r in caplog.records
    )
    assert all(str(root) not in manifest for root in roots.values())
    _, unresolved, _ = index.render_index(output)
    assert json.loads(unresolved)["cells"][0]["spatial"] == {}
    assert scores == pytest.approx([0.3, 0.3]), (
        "unresolved IDs never read default-cache strays"
    )
    for slug in ("a", "b"):
        with edit_record(output / report_rel(slug)) as record:
            record.pop("cache_deps")
    _, legacy, _ = index.render_index(output)
    assert json.loads(legacy)["cells"][0]["spatial"][""]["n_studies"] == 2
    assert scores == pytest.approx([0.3, 0.3, 0.75]), (
        "rootless records retain local URL behavior"
    )


def test_index_mapped_spatial_sources_enforce_namespace_and_containment(
    tmp_path: Path,
) -> None:
    output, cache = tmp_path / "reports", tmp_path / "cache"
    sidecar = cache / "allowed" / "spatial.json"
    sidecar.parent.mkdir(parents=True)
    sidecar.write_text(
        json.dumps({"kind": "topomap", "metric": "Pearson r", "grid": [[0.2] * 2] * 2}),
        encoding="utf-8",
    )
    (sidecar.parent / "linked.json").symlink_to(sidecar)
    _write_manifest(
        output,
        "study",
        {
            "study": "Study",
            "device": "EEG",
            "task": "Image",
            "analyses": {"encoding": {"metric": "corr"}},
            "cache_deps": {"cache_root": "0" * 16, "top_level": ["allowed"]},
        },
    )
    for namespaces, url in [
        ([], "../_cache/allowed/spatial.json"),
        (["allowed"], "../_cache/allowed/linked.json"),
        (["allowed"], "../_cache/../../cache/allowed/spatial.json"),
        (["allowed"], "../_cache/allowed%2fspatial.json"),
    ]:
        with edit_record(output / report_rel("study")) as record:
            record["cache_deps"]["top_level"] = namespaces
            record["index"]["spatial"] = url
        _, manifest, _ = index.render_index(output, resource_roots={"0" * 16: cache})
        assert json.loads(manifest)["cells"][0]["spatial"] == {}, url


def test_index_manifest_staging_failure_preserves_both_files(tmp_path, monkeypatch):
    previous = index.build_index(tmp_path)
    manifest = tmp_path / "index.manifest.json"
    original_files = {path: path.read_bytes() for path in (previous, manifest)}
    _setup_dataset(tmp_path)
    stage = index.stage_text_at

    def stage_with_failed_manifest(directory_fd, name, text):
        if name == manifest.name:
            raise OSError("Manifest staging unavailable")
        return stage(directory_fd, name, text)

    monkeypatch.setattr(index, "stage_text_at", stage_with_failed_manifest)
    with pytest.raises(OSError, match="Manifest staging unavailable"):
        index.build_index(tmp_path)
    assert {path: path.read_bytes() for path in original_files} == original_files
    assert not list(tmp_path.glob(".index*.tmp"))


def test_cell_tally_for_multiple_studies(tmp_path: Path) -> None:
    for slug, study, verdict in [
        ("studya", "StudyA", "ok"),
        ("studyb", "StudyB", "leakage_suspect"),
        ("studyc", "StudyC", "ok"),
    ]:
        _write_manifest(
            tmp_path,
            slug,
            {"study": study, "task": "Image", "device": "EEG", "verdict": verdict},
        )
    text = index.build_index(tmp_path).read_text(encoding="utf-8")
    cells = _embedded_json(text, "__INDEX_CELLS__")
    meta = _embedded_json(text, "__INDEX_META__")
    severity = _embedded_json(text, "__VERDICT_SEVERITY__")
    (cell,) = [c for c in cells if (c["device"], c["task"]) == ("EEG", "Image")]
    assert len(cell["studies"]) == 3, "three studies share one cell"
    assert sorted(s["reports"][0]["verdict"] for s in cell["studies"]) == [
        "leakage_suspect",
        "ok",
        "ok",
    ], "each keeps its own verdict"
    msg = "the client orders them worst-first from the severity data"
    assert severity["leakage_suspect"] > severity["ok"], msg
    assert 'class="verdict-legend"' in text
    assert 'id="cell-tally-legend"' in text
    labels = {item["verdict"]: item["label"] for item in meta["legend"]}
    assert labels["leakage_suspect"] == "Leakage suspect"


def test_build_index_empty_dir(tmp_path: Path) -> None:
    text = index.build_index(tmp_path).read_text(encoding="utf-8")
    assert '<table class="matrix">' in text
    meta = _embedded_json(text, "__INDEX_META__")
    msg = "with no reports, the full scaffold still ships in the meta payload"
    assert "MEG" in meta["devices"] and "Image" in meta["tasks"], msg
    msg = "but no clickable cell is drawn"
    assert _embedded_json(text, "__INDEX_CELLS__") == [], msg
    assert "window.__INDEX_CELLS__ = []" in text


class _FakeFigures:
    """Minimal stand-in for ReportFigures: maps a section name to a cache dir."""

    def __init__(self, mapping: dict, empty_dir: Path) -> None:
        self._mapping = mapping
        self._empty = empty_dir

    def render(self, sections):
        for section in sections:
            yield self._mapping.get(section, self._empty)


def _eeg_connectivity_dataset(tmp_path: Path) -> tuple[Path, Path, type, object]:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache_path = output_dir / ".cache"
    cache_path.mkdir()
    conn_dir = cache_path / "conn"
    conn_dir.mkdir()
    (conn_dir / "confusion.svg").write_text("<svg/>", encoding="utf-8")
    drop_dir = cache_path / "drop"
    drop_dir.mkdir()
    (drop_dir / "drop_grid.svg").write_text("<svg/>", encoding="utf-8")
    empty_dir = cache_path / "empty"
    empty_dir.mkdir()

    figures = _FakeFigures({"connectivity": conn_dir, "drop_grid": drop_dir}, empty_dir)
    study_cls = type(
        "Albrecht2019Increased",
        (),
        {"neuro_types": classmethod(lambda cls: {"Eeg"})},
    )
    return output_dir, cache_path, study_cls, figures


def test_manifest_fields(tmp_path: Path) -> None:
    output_dir, cache_path, study_cls, figures = _eeg_connectivity_dataset(tmp_path)
    val = StudyValidation(
        connectivity=ConnectivityConfig(
            target_field="diagnosis", target_type="categorical"
        )
    )
    slug = "albrecht2019increased"
    report_path = output_dir / f"{slug}_validation.html"
    report_path.write_text("<html></html>", encoding="utf-8")
    manifest = _index_fields(study_cls, val, report_path, cache_path, figures)
    assert manifest["task"] == "Classification"
    assert manifest["device"] == "EEG"
    assert manifest["primary"].endswith("confusion.svg")
    assert manifest["primary_kind"] == "image"
    msg = "the QC drop grid in the cache is never recorded nor a preview"
    assert "drop_grid" not in manifest["figures"], msg
    assert "drop_grid.svg" not in (manifest["primary"] or ""), msg
    msg = "untiered: all three tier fields null"
    assert manifest["tier"] is None and manifest["tier_description"] is None, msg
    assert manifest["tier_query"] is None, msg

    light_path = output_dir / f"{slug}_light_validation.html"
    light_path.write_text("<html></html>", encoding="utf-8")
    manifest = _index_fields(
        study_cls,
        val,
        light_path,
        cache_path,
        figures,
        tier="light",
        tier_description="Fast subset",
        tier_query="subject < 5",
    )
    assert manifest["tier"] == "light"
    assert manifest["tier_description"] == "Fast subset"
    assert manifest["tier_query"] == "subject < 5"

    nested_path = output_dir / slug / f"{slug}_validation.html"
    nested_path.parent.mkdir()
    nested_path.write_text("<html></html>", encoding="utf-8")
    manifest = _index_fields(
        study_cls, val, nested_path, cache_path, figures, served_root=output_dir
    )
    msg = "a nested report is output-dir-relative"
    assert manifest["report"] == f"{slug}/{slug}_validation.html", msg
    msg = "figure URLs are report-relative"
    assert manifest["primary"].startswith("../.cache/"), msg
    assert manifest["primary"].endswith("confusion.svg")


def test_manifest_written_when_report_figures_is_none(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache_path = tmp_path / "cache"
    cache_path.mkdir()
    study_cls = type(
        "Mou2024ChineseEeg",
        (),
        {"neuro_types": classmethod(lambda cls: {"Eeg"})},
    )
    val = StudyValidation()
    report_path = output_dir / "mou2024chineseeeg_light_validation.html"
    report_path.write_text("<html></html>", encoding="utf-8")

    manifest = _index_fields(study_cls, val, report_path, cache_path, None)
    msg = "no figures (events failed to load): still indexed, not an orphan report"
    assert manifest["device"] == "EEG", msg
    assert manifest["figures"] == {}
    assert manifest["primary"] is None


def test_tiers_of_one_study(tmp_path: Path) -> None:
    tiers = {"light": "latency_suspect", "controls": "ok", "full": "ok"}
    _write_tiered_study(tmp_path, tiers)
    entries = index.discover_reports(tmp_path)
    assert {(e.tier, e.tier_description) for e in entries} == {
        (tier, f"{tier} tier") for tier in tiers
    }
    members = index.build_cells(entries)[("EEG", "Image")]
    assert {e.tier for e in members} == set(tiers), "tiers coexist in one cell"
    text = index.build_index(tmp_path).read_text(encoding="utf-8")
    assert '<div class="tier-switch"' in text
    assert 'class="tier-switch tier-switch-card"' in text, "the in-card toggle"
    meta = _embedded_json(text, "__INDEX_META__")
    msg = "controls is a light variant: no third category in the header switch"
    assert meta["tiers"] == ["full", "light"], msg
    msg = "the ranking and family map ship: the client hard-codes neither"
    assert meta["tier_order"] == ["full", "light", "controls"], msg
    assert meta["tier_families"] == {"controls": "light"}, msg
    (cell,) = _embedded_json(text, "__INDEX_CELLS__")
    (payload,) = cell["studies"]
    msg = "one payload per study: counted and tallied once"
    assert payload["study"] == "Study", msg
    msg = "best-first, each report keeping its own tier for the card toggle"
    assert [r["tier"] for r in payload["reports"]] == ["full", "light", "controls"], msg
    assert payload["default_tier"] == "full", "the best tier is the default"
    msg = "each tier keeps its own report, preview and verdict"
    assert [r["report"] for r in payload["reports"]] == [
        report_rel("study_full"),
        report_rel("study_light"),
        report_rel("study_controls"),
    ], msg
    assert [r["verdict"] for r in payload["reports"]] == [
        "ok",
        "latency_suspect",
        "ok",
    ], msg
    assert payload["reports"][1]["primary"] == ".cache/study/light/decoding.html", msg
    assert payload["reports"][1]["tier_description"] == "light tier"


def test_tier_sort_key_and_family() -> None:
    tiers = ["light", None, "custom", "controls", "full"]
    msg = "by rank, then unknown tiers, then untiered"
    assert sorted(tiers, key=index._tier_sort_key) == [
        "full",
        "light",
        "controls",
        "custom",
        None,
    ], msg
    # the runner records the caller's spelling: --tier LIGHT reaches a manifest
    msg = "a tier's casing ranks it as that tier, not as an unknown one"
    assert index._tier_sort_key("LIGHT") == index._tier_sort_key("light"), msg
    assert sorted(["controls", "LIGHT"], key=index._tier_sort_key) == [
        "LIGHT",
        "controls",
    ], msg
    assert index._tier_family("LIGHT") == "light"
    assert index._tier_family("  Controls  ") == "light"


def test_index_client() -> None:
    js = read_static("index_app.js")
    # a report rewrites _static without index.html: a page can be a release behind
    msg = "a pre-tier page's flat study reads as its own single report"
    assert "_reportsOf(study)" in js, msg
    msg = "keeping the fields where the old template binds them (item.report)"
    assert "...resolved," in js and "...active," in js, msg
    msg = "card selection is keyed by variant, not by study name"
    assert "const key = study.key;" in js, msg
    assert "this.cardReport[key]" in js, msg
    assert "this.cardReport[study.study]" not in js, msg
    assert "key: JSON.stringify([c.task, s.key])" in js, msg


def test_tier_casing_does_not_split_the_header_switch(tmp_path: Path) -> None:
    _write_tiered_study(tmp_path, {"LIGHT": "ok", "controls": "fail"})
    text = index.build_index(tmp_path).read_text(encoding="utf-8")
    meta = _embedded_json(text, "__INDEX_META__")
    assert meta["tiers"] == ["light"], "one Light button, no LIGHT category beside it"
    (payload,) = _embedded_json(text, "__INDEX_CELLS__")[0]["studies"]
    assert [r["tier"] for r in payload["reports"]] == ["LIGHT", "controls"]
    msg = "Any resolves to the light run, not the controls variant"
    assert payload["default_tier"] == "LIGHT", msg


def _write_tiered_study(
    output_dir: Path,
    tiers: dict[str, str],
    *,
    slug: str = "study",
    study: str = "Study",
) -> None:
    """Write one report + manifest per ``{tier: verdict}`` for a single study."""
    for tier, verdict in tiers.items():
        _write_manifest(
            output_dir,
            f"{slug}_{tier}",
            {
                "study": study,
                "task": "Image",
                "device": "EEG",
                "primary": f"../.cache/{slug}/{tier}/decoding.html",
                "primary_kind": "html",
                "tier": tier,
                "tier_description": f"{tier} tier",
                "verdict": verdict,
            },
        )


def test_untiered_tier_sorts_last_and_sets_default(tmp_path: Path) -> None:
    _write_tiered_study(tmp_path, {"light": "ok"})
    study = {"study": "Study", "task": "Image", "device": "EEG", "verdict": "fail"}
    _write_manifest(tmp_path, "study", study)
    cells = _embedded_json(
        index.build_index(tmp_path).read_text(encoding="utf-8"), "__INDEX_CELLS__"
    )
    (payload,) = cells[0]["studies"]
    msg = "an untiered run of the study joins its group, ranked last"
    assert [r["tier"] for r in payload["reports"]] == ["light", None], msg
    assert payload["default_tier"] == "light"


def test_distinct_studies_are_not_grouped(tmp_path: Path) -> None:
    _write_tiered_study(tmp_path, {"light": "ok", "full": "ok"}, slug="a", study="StudyA")
    _write_tiered_study(tmp_path, {"light": "fail"}, slug="b")
    cells = _embedded_json(
        index.build_index(tmp_path).read_text(encoding="utf-8"), "__INDEX_CELLS__"
    )
    (cell,) = cells
    by_study = {s["study"]: s for s in cell["studies"]}
    assert set(by_study) == {"StudyA", "Study"}
    assert len(by_study["StudyA"]["reports"]) == 2
    assert len(by_study["Study"]["reports"]) == 1


def test_discover_reports_skips_records_pointing_outside(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (tmp_path / "outside_validation.html").write_text("<html/>", encoding="utf8")
    record = output_dir / "evil" / "evil_validation.summary.json"  # scanned
    record.parent.mkdir()
    record.write_text(
        json.dumps(
            {
                "index": {
                    "study": "Evil",
                    "device": "EEG",
                    "report": "../outside_validation.html",
                }
            }
        ),
        encoding="utf-8",
    )
    assert index.discover_reports(output_dir) == []


def test_rebase_report_url_nested_and_flat() -> None:
    rebase = index._rebase_report_url
    msg = "a nested report's ../.cache is .cache from the output dir"
    assert rebase("slug/slug_validation.html", "../.cache/x/y.svg") == (
        ".cache/x/y.svg"
    ), msg
    msg = "a flat report's URL is already output-dir-relative"
    assert rebase("slug_validation.html", ".cache/x/y.svg") == ".cache/x/y.svg", msg
    assert rebase("slug/r.html", None) is None
    assert rebase("slug/r.html", "https://e/x.svg") == "https://e/x.svg", "external"


def test_index_resolves_nested_report_preview(tmp_path: Path) -> None:
    report = "lab # α/study_validation.html"
    _write_manifest(
        tmp_path,
        "study",
        {
            "study": "Study",
            "task": "Image",
            "device": "EEG",
            "report": report,
            "primary": "../_cache/config=a%20%26%20b/decoding.html",
            "primary_kind": "image",  # kind is inferred from the published resource
        },
    )
    page = index.build_index(tmp_path).read_text("utf-8")
    cells = _embedded_json(page, "__INDEX_CELLS__")
    assert (
        json.loads((tmp_path / "index.manifest.json").read_text("utf-8"))["cells"]
        == cells
    )
    (row,) = cells[0]["studies"][0]["reports"]
    assert row["report"] == "lab%20%23%20%CE%B1/study_validation.html"
    assert row["primary"] == "_cache/config=a%20%26%20b/decoding.html"
    assert row["primary_kind"] == "html"

    _write_manifest(
        tmp_path,
        "study",
        {
            "study": "Study",
            "task": "Image",
            "device": "EEG",
            "report": report,
            "primary": "../_cache/config/data.json",
            "primary_kind": "html",
        },
    )
    page = index.build_index(tmp_path).read_text("utf-8")
    (fallback,) = _embedded_json(page, "__INDEX_CELLS__")[0]["studies"][0]["reports"]
    assert fallback["report"] == row["report"]
    assert fallback["primary"] is None and fallback["primary_kind"] is None


def test_index_lists_only_the_latest_snapshot_of_each_key(tmp_path: Path) -> None:
    old, new = "20260101T000000Z", "20260203T040500Z"
    for stamp, verdict in ((old, "fail"), (new, "ok")):
        _write_manifest(
            tmp_path,
            "study",
            {
                "study": "Study",
                "task": "Image",
                "device": "EEG",
                "verdict": verdict,
                "generated_at": f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}T"
                f"{stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}+00:00",
            },
            stamp=stamp,
        )
    bad_record = record_path_for(tmp_path / report_rel("study", "20260301T000000Z"))
    bad_record.write_text(
        json.dumps(
            {
                "index": {
                    "study": "Study",
                    "task": "Image",
                    "device": "EEG",
                    "report": "study/bad\x00_validation.html",
                }
            }
        ),
        encoding="utf-8",
    )
    (entry,) = index.discover_reports(tmp_path)
    assert entry.report == report_rel("study", new), (
        "a malformed newer record cannot shadow a valid one"
    )
    assert entry.verdict == "ok"
    msg = "the snapshot's own time, not the index build's"
    assert entry.generated == "2026-02-03 04:05 UTC", msg
    text = index.build_index(tmp_path).read_text("utf-8")
    assert report_rel("study", old) not in text
    msg = "the superseded report stays on disk, unlisted, not taken as recordless"
    assert (tmp_path / report_rel("study", old)).is_file(), msg
    assert "no record" not in text, msg
    (tmp_path / report_rel("study", new)).unlink()
    (entry,) = index.discover_reports(tmp_path)
    msg = "deleting the newest HTML by hand promotes the one before"
    assert entry.report == report_rel("study", old), msg
    assert entry.verdict == "fail", msg


def test_index_distinguishes_task_and_projection_variants(tmp_path: Path) -> None:
    variants = [
        ("image", "fsaverage5", "light", "fail"),
        ("image", "schaefer1000", "light", "ok"),
        ("image", "schaefer1000", "full", "ok"),
        ("other_image", "schaefer1000", "light", "latency_suspect"),
    ]
    for task_name, projection, tier, verdict in variants:
        key = f"study_{task_name}_{tier}_{projection}"
        report = report_rel(key)
        _write_report(tmp_path, report)
        record_path_for(tmp_path / report).write_text(
            json.dumps(
                {
                    "verdict": verdict,
                    "projection": projection,
                    "task": task_name,
                    "index": {
                        "study": "Study",
                        "device": "fMRI",
                        "task": "Image",
                        "task_name": task_name,
                        "projection": projection,
                        "tier": tier,
                        "report": report,
                    },
                }
            ),
            encoding="utf-8",
        )

    entries = index.discover_reports(tmp_path)
    assert {(e.task_name, e.projection, e.tier) for e in entries} == {
        (task, projection, tier) for task, projection, tier, _verdict in variants
    }
    text = index.build_index(tmp_path).read_text(encoding="utf-8")
    (cell,) = _embedded_json(text, "__INDEX_CELLS__")
    assert (cell["device"], cell["task"]) == ("fMRI", "Image")
    groups = {(s["task_name"], s["projection"]): s for s in cell["studies"]}
    assert set(groups) == {
        ("image", "fsaverage5"),
        ("image", "schaefer1000"),
        ("other_image", "schaefer1000"),
    }
    assert len({s["key"] for s in groups.values()}) == 3
    assert [r["tier"] for r in groups[("image", "schaefer1000")]["reports"]] == [
        "full",
        "light",
    ]
    assert groups[("image", "schaefer1000")]["default_tier"] == "full"
    assert groups[("image", "fsaverage5")]["reports"][0]["verdict"] == "fail"
    assert (
        groups[("other_image", "schaefer1000")]["reports"][0]["verdict"]
        == "latency_suspect"
    )
    for (task, projection), group in groups.items():
        assert all(
            r["task_name"] == task and r["projection"] == projection
            for r in group["reports"]
        )
    meta = _embedded_json(text, "__INDEX_META__")
    assert meta["tiers"] == ["full", "light"]
    assert "'Task: ' + item.task_name" in text
    assert "'Projection: ' + item.projection" in text
    assert "'Task: ' + s.task_name" in text
    assert "'Projection: ' + s.projection" in text
    assert '<template x-for="s in modalStudies" :key="s.key">' in text
    assert "setCardReport(s.key, r.report)" in text


def test_index_variant_keys_do_not_collide() -> None:
    variants = [
        ("Study:a", "b", "MEG", "Word", "a.html"),
        ("Study", "a:b", "MEG", "Word", "b.html"),
        ("Study", None, "MEG", "Word", "c.html"),
        ("Study", None, "EEG", "Word", "d.html"),
        ("Study", None, "MEG", "Image", "e.html"),
    ]
    entries = [
        index.Entry(study=study, task=task, device=device, task_name=name, report=report)
        for study, name, device, task, report in variants
    ]
    groups = index._group_by_study(entries)
    assert len({s["key"] for s in groups}) == 5
    assert all(len(s["reports"]) == 1 for s in groups)
