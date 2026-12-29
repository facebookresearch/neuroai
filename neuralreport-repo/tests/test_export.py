# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import json
from pathlib import Path

import pytest
from helpers import write_record

import neuralreport.index
from neuralreport import export
from neuralreport.cache_graph import cache_root_id

_FIG = "fmri=False,type=_RenderSectionStep,study=Foo-abcd"
_SVG = f".cache/{_FIG}/data/section/decoding.svg"
_HTML = f".cache/{_FIG}/data/section/decoding.html"
_TL = "name=Foo-1234"
_PARQUETS = [f".cache/{_TL}/data/ses-01.parquet", f".cache/{_TL}/data/ses-02.parquet"]


def _mkfile(path: Path, size: int = 16) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix in (".html", ".svg"):
        tag = "html" if path.suffix == ".html" else "svg"
        shell = f"<{tag}>{{}}</{tag}>"
        path.write_text(
            shell.format("x" * (size - len(shell.format("")))), encoding="utf-8"
        )
    else:
        path.write_bytes(b"x" * size)


def _links(path: Path, urls: list[str], size: int | None = None) -> None:
    content = (
        "<html><body>"
        + "".join(f'<a href="{url}">asset</a>' for url in urls)
        + "</body></html>"
    )
    if size is not None:
        content = content.replace("</body>", " " * (size - len(content)) + "</body>")
    path.write_text(content, encoding="utf-8")


def _std_layout(tmp_path: Path) -> tuple[Path, Path]:
    """Study ``Foo``: a nested report, a figure-section dir (.svg + .html), a
    timelines dir (.parquet) and a build-only data dir (.pkl), all three listed
    in its record's ``cache_deps``; returns ``(output_dir, cache_dir)``."""
    output_dir = tmp_path / "out"
    cache_dir = output_dir / ".cache"
    _mkfile(output_dir / "foo" / "foo_validation.html", size=1000)
    _mkfile(output_dir / _SVG, size=200)
    _mkfile(output_dir / _HTML, size=300)
    for parquet in _PARQUETS:
        _mkfile(output_dir / parquet, size=400)
    data = "mylab.chains.Decoding._score,0"  # never linked to by the report
    _mkfile(cache_dir / data / "data" / "scores.pkl", size=9999)
    _links(
        output_dir / "foo/foo_validation.html",
        ["../" + path for path in [_SVG, _HTML, *_PARQUETS]],
        size=1000,
    )
    write_record(
        output_dir,
        "foo",
        {
            "study": "Foo",
            "task": "Image",
            "device": "MEG",
            "report": "foo/foo_validation.html",
            "figures": {},
            "cache_deps": {"top_level": [_FIG, _TL, data], "branches": []},
        },
    )
    return output_dir, cache_dir


def _record(
    output_dir: Path,
    key: str,
    tops: list[str] | None,
    *,
    links: list[str] | None = None,
    cache_root: Path | None = None,
    **index: str,
) -> None:
    """A record of *key* with its report, depending on the *tops* cache dirs."""
    report = f"{key.split('_')[0]}/{key}_validation.html"
    _mkfile(output_dir / report, size=100)
    _links(output_dir / report, links or [])
    deps: dict = (
        {} if tops is None else {"cache_deps": {"top_level": tops, "branches": []}}
    )
    if cache_root is not None:
        deps.setdefault("cache_deps", {})["cache_root"] = cache_root_id(cache_root)
    write_record(output_dir, key, {"report": report, "figures": {}, **index, **deps})


@pytest.mark.parametrize("suffix", [".svg", ".html", ".parquet"])
def test_export_skips_looping_cache_assets_without_hiding_valid_files(
    tmp_path: Path, suffix: str
) -> None:
    output, cache = _std_layout(tmp_path)
    folder = cache / _FIG / "data" / "section"
    loop = folder / f"loop{suffix}"
    loop.symlink_to(loop.name)
    report = output / "foo/foo_validation.html"
    report.write_text(
        report.read_text(encoding="utf-8").replace(
            "</body>",
            f'<a href="../.cache/{_FIG}/data/section/{loop.name}">loop</a></body>',
        ),
        encoding="utf-8",
    )
    manifest = export.collect_export_files(output, cache)
    assert str(loop) in manifest.unsafe_paths
    paths = {entry.path for entry in manifest.files}
    assert loop not in paths
    assert output / "foo/foo_validation.html" in paths
    assert folder / "decoding.svg" in paths
    assert loop.is_symlink()


@pytest.mark.parametrize("error", [OSError, RuntimeError])
def test_export_flags_cache_asset_resolution_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    output, cache = _std_layout(tmp_path)
    folder = cache / _FIG / "data" / "section"
    failed = folder / "decoding.svg"
    resolve = Path.resolve

    def failed_resolve(path: Path, strict: bool = False) -> Path:
        if path == failed:
            raise error("Cannot resolve cached asset")
        return resolve(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", failed_resolve)
    manifest = export.collect_export_files(output, cache)
    assert str(failed) in manifest.unsafe_paths
    paths = {entry.path for entry in manifest.files}
    assert failed not in paths
    assert folder / "decoding.html" in paths
    assert output / "foo/foo_validation.html" in paths


def test_collect_export_files(tmp_path: Path) -> None:
    output_dir, cache_dir = _std_layout(tmp_path)
    manifest = export.collect_export_files(output_dir, cache_dir)
    by_rel = {f.rel_path: f for f in manifest.files}
    assert by_rel["foo/foo_validation.html"].kind == "report"
    assert by_rel[_SVG].kind == by_rel[_HTML].kind == "figure"
    assert all(by_rel[p].kind == "events" for p in _PARQUETS)
    msg = "the build-only data cache is excluded"
    assert not any(f.rel_path.endswith(".pkl") for f in manifest.files), msg
    assert by_rel["foo/foo_validation.html"].size_bytes == 1000
    assert by_rel[_SVG].size_bytes == 200
    assert by_rel[_PARQUETS[0]].size_bytes == 400
    msg = "report 1000 + svg 200 + html 300 + 2 parquets x 400"
    assert manifest.total_bytes() == 2300, msg
    figure = by_rel[_SVG]
    assert figure.study == "Foo"
    assert figure.task == "Image"
    assert figure.device == "MEG"
    assert figure.section == _FIG
    assert figure.path.is_absolute() and figure.path.is_file()
    assert not figure.rel_path.startswith("/"), "relative to the output dir"
    data = export.manifest_to_dict(manifest)
    assert data["summary"]["n_report"] == 1
    assert data["summary"]["n_figure"] == 2
    assert data["summary"]["n_events"] == 2
    assert data["summary"]["n_asset"] == 0
    assert data["summary"]["total_bytes"] == 2300
    for entry in data["files"]:
        assert "path" in entry and "rel_path" in entry, "source and destination"
    text = export.render_export_report(manifest)
    assert "Foo" in text
    assert "TOTAL to export" in text


def test_collect_places_a_sibling_cache_under_the_prefix(tmp_path: Path) -> None:
    output_dir, colocated = _std_layout(tmp_path)
    shared = tmp_path / "shared_cache"
    colocated.rename(shared)
    report = output_dir / "foo/foo_validation.html"
    report.write_text(
        report.read_text(encoding="utf-8").replace(".cache/", "_cache/"), encoding="utf-8"
    )

    manifest = export.collect_export_files(output_dir, shared)

    by_rel = {f.rel_path: f for f in manifest.files}
    parquet = "_cache/name=Foo-1234/data/ses-01.parquet"
    assert by_rel[parquet].kind == "events"
    assert (
        by_rel[parquet].path
        == shared.resolve() / "name=Foo-1234" / "data" / "ses-01.parquet"
    )
    assert not any(rel.startswith("..") for rel in by_rel)
    assert not manifest.unsafe_paths


def test_explicit_resource_roots_resolve_multiple_caches_and_relocation(
    tmp_path: Path,
) -> None:
    output, cache = _std_layout(tmp_path)
    (record,) = output.glob("foo/*.summary.json")
    data = json.loads(record.read_text("utf-8"))
    original_id = cache_root_id(cache)
    data["cache_deps"]["cache_root"] = original_id
    record.write_text(json.dumps(data), encoding="utf-8")
    original_record = record.read_bytes()
    report = output / "foo/foo_validation.html"
    original_report = report.read_bytes()
    relocated = tmp_path / "relocated"
    cache.rename(relocated)
    other = tmp_path / "other"
    other_figure = other / "name=Bar/plot.svg"
    _mkfile(other_figure)
    _record(
        output,
        "bar",
        ["name=Bar"],
        cache_root=other,
        links=["../_cache/name=Bar/plot.svg"],
        study="Bar",
        device="MEG",
    )
    default = tmp_path / "default"
    _mkfile(default / "name=Bar/plot.svg")
    with pytest.raises(ValueError, match="Required serving dependency.*missing"):
        export.collect_export_files(output, default)
    manifest = export.collect_export_files(
        output,
        default,
        resource_roots={original_id: relocated, cache_root_id(other): other},
    )
    by_relative = {file.rel_path: file.path for file in manifest.files}
    assert by_relative[_SVG] == relocated / Path(_SVG).relative_to(".cache")
    assert by_relative["_cache/name=Bar/plot.svg"] == other_figure
    assert not manifest.other_cache_root and not manifest.unsafe_paths
    assert not any(file.rel_path.endswith(".pkl") for file in manifest.files)
    assert (
        report.read_bytes() == original_report and record.read_bytes() == original_record
    )


def test_resource_root_collisions_require_matching_bytes(tmp_path: Path) -> None:
    output = tmp_path / "out"
    first, second = tmp_path / "first", tmp_path / "second"
    for key, root in (("foo", first), ("bar", second)):
        _mkfile(root / "shared/plot.html")
        _links(root / "shared/plot.html", ["plot.svg"])
        _mkfile(root / "shared/plot.svg")
        _record(
            output,
            key,
            ["shared"],
            cache_root=root,
            links=["../_cache/shared/plot.html"],
            study=key,
        )
    roots = {cache_root_id(second): second}
    manifest = export.collect_export_files(output, first, resource_roots=roots)
    resources = [file for file in manifest.files if file.kind == "figure"]
    assert {file.rel_path for file in resources} == {
        "_cache/shared/plot.html",
        "_cache/shared/plot.svg",
    }
    assert len(resources) == 2
    second_svg = second / "shared/plot.svg"
    second_svg.write_text("<svg>different</svg>", encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting report resources.*plot.svg"):
        export.collect_export_files(output, first, resource_roots=roots)
    second_svg.write_bytes((first / "shared/plot.svg").read_bytes())
    _record(
        output,
        "bar",
        ["unrelated"],
        cache_root=second,
        links=["../_cache/shared/plot.html"],
        study="bar",
    )
    rejected = export.collect_export_files(output, first, resource_roots=roots)
    assert str(second / "shared/plot.html") in rejected.unsafe_paths
    _record(
        output,
        "bar",
        ["shared"],
        cache_root=second,
        links=["../_cache/shared/plot.html"],
        study="bar",
    )
    outside = tmp_path / "outside.svg"
    _mkfile(outside)
    second_svg.unlink()
    second_svg.symlink_to(outside)
    rejected = export.collect_export_files(output, first, resource_roots=roots)
    assert str(second_svg) in rejected.unsafe_paths
    assert outside not in {file.path for file in rejected.files}


def test_overlapping_resource_roots_keep_all_served_paths(tmp_path: Path) -> None:
    output, root = tmp_path / "out", tmp_path / "cache"
    figure = root / "nested/shared/plot.html"
    _mkfile(figure)
    _links(figure, ["plot.svg"])
    _mkfile(figure.with_suffix(".svg"))
    _record(
        output,
        "foo",
        ["nested"],
        cache_root=root,
        links=["../_cache/nested/shared/plot.html"],
        study="Foo",
    )
    _record(
        output,
        "bar",
        ["shared"],
        cache_root=root / "nested",
        links=["../_cache/shared/plot.html"],
        study="Bar",
    )
    manifest = export.collect_export_files(
        output, root, resource_roots={cache_root_id(root / "nested"): root / "nested"}
    )
    by_relative = {file.rel_path: file.path for file in manifest.files}
    for suffix in ("html", "svg"):
        assert (
            by_relative[f"_cache/nested/shared/plot.{suffix}"]
            == by_relative[f"_cache/shared/plot.{suffix}"]
            == figure.with_suffix(f".{suffix}")
        )


def test_collect_export_files_toggles(tmp_path: Path) -> None:
    output_dir, cache_dir = _std_layout(tmp_path)
    (output_dir / "index.html").write_text(
        '<html><script type="module">import "./explorer/start.mjs";</script>'
        '<link rel="stylesheet" href="explorer/style.css"></html>',
        encoding="utf-8",
    )
    _mkfile(output_dir / neuralreport.index.EXPLORER_FRAGMENT)
    _mkfile(output_dir / "explorer/start.mjs")
    (output_dir / "explorer/style.css").write_text(
        'body { background: url("hero%20image.png"); }', encoding="utf-8"
    )
    _mkfile(output_dir / "explorer/hero image.png")
    report = output_dir / "foo/foo_validation.html"
    report.write_text(
        report.read_text(encoding="utf-8").replace(
            "</body>",
            '<a href="../index.html">Index</a></body>',
        ),
        encoding="utf-8",
    )
    # the report and index shells load their JS as ES modules from _static/
    _mkfile(output_dir / "_static" / "report.js", size=10)
    _mkfile(output_dir / "_static" / "dom_utils.js", size=20)
    _mkfile(output_dir / "_static" / "notes.txt", size=5)
    files = export.collect_export_files(output_dir, cache_dir).files
    assert any(f.rel_path == "index.html" for f in files)
    assets = {f.rel_path for f in files if f.kind == "asset"}
    assert not any(f.rel_path == neuralreport.index.EXPLORER_FRAGMENT for f in files)
    explorer_assets = {
        "explorer/start.mjs",
        "explorer/style.css",
        "explorer/hero image.png",
    }
    assert assets == {"_static/report.js", "_static/dom_utils.js", *explorer_assets}
    assert not any(f.rel_path == "index.manifest.json" for f in files)
    sidecar = output_dir / "index.manifest.json"
    sidecar.write_text("{}", "utf8")
    files = export.collect_export_files(output_dir, cache_dir).files
    assert sum(file.rel_path == "index.manifest.json" for file in files) == 1
    by_rel = {file.rel_path: file for file in files}
    assert (
        by_rel["index.manifest.json"].kind,
        by_rel["index.manifest.json"].size_bytes,
    ) == ("asset", 2)
    files = export.collect_export_files(output_dir, cache_dir, include_index=False).files
    assert not {"index.html", "index.manifest.json", *explorer_assets} & {
        f.rel_path for f in files
    }
    files = export.collect_export_files(
        output_dir, cache_dir, include_reports=False, include_index=False
    ).files
    assert not any(f.kind == "report" for f in files)
    assert any(f.kind == "figure" for f in files)
    assert any(f.kind == "events" for f in files)
    msg = "with no report or index HTML exported, _static/ is not needed"
    assert not any(f.kind == "asset" for f in files), msg
    (output_dir / "index.html").unlink()
    with pytest.raises(ValueError, match="Required serving dependency '../index.html'"):
        export.collect_export_files(output_dir, cache_dir)
    files = export.collect_export_files(
        output_dir, cache_dir, include_reports=False
    ).files
    assert not {"index.html", "index.manifest.json"} & {f.rel_path for f in files}


def test_collect_export_files_across_records(tmp_path: Path) -> None:
    output_dir, cache_dir = _std_layout(tmp_path)
    write_record(  # its report HTML does not exist
        output_dir,
        "ghost",
        {
            "study": "Ghost",
            "report": "ghost/ghost_validation.html",
            "cache_deps": {"top_level": [_TL], "branches": []},
        },
    )
    _record(
        output_dir,
        "foo_word",
        [_TL],
        links=["../" + path for path in _PARQUETS],
        study="Foo",
        task="Word",
    )  # same timelines
    bar_fig = "type=_RenderSectionStep,study=Bar-9999"
    _mkfile(cache_dir / bar_fig / "data" / "section" / "encoding.svg", size=200)
    _record(
        output_dir,
        "bar",
        [bar_fig],
        links=[f"../.cache/{bar_fig}/data/section/encoding.svg"],
        study="Bar",
    )
    _mkfile(output_dir / "index.html", size=100)
    _links(
        output_dir / "index.html", ["foo/foo_validation.html", "bar/bar_validation.html"]
    )
    manifest = export.collect_export_files(output_dir, cache_dir)
    assert not any(f.study == "Ghost" for f in manifest.files), "a stale record"
    parquet = [f.rel_path for f in manifest.files if f.kind == "events"]
    msg = "files shared by two reports are counted once"
    assert sorted(parquet) == _PARQUETS, msg
    assert any("Bar" in (f.section or "") for f in manifest.files)
    manifest = export.collect_export_files(output_dir, cache_dir, studies=["foo"])
    studies = {f.study for f in manifest.files if f.study is not None}
    assert studies == {"Foo"}, "a case-insensitive study filter"
    assert not any("Bar" in (f.section or "") for f in manifest.files)


def test_export_covers_only_the_latest_snapshot(tmp_path: Path) -> None:
    output_dir, cache_dir = _std_layout(tmp_path)
    newer = "foo/foo_20260102T000000Z_validation.html"
    _record(
        output_dir,
        "foo_20260102T000000Z",
        [_TL],
        links=["../" + path for path in _PARQUETS],
        study="Foo",
        task="Image",
        device="MEG",
    )
    rels = {f.rel_path for f in export.collect_export_files(output_dir, cache_dir).files}
    assert newer in rels
    msg = "index.html links neither the superseded snapshot nor what only it needed"
    assert "foo/foo_validation.html" not in rels, msg
    assert _SVG not in rels, msg
    manifest = export.collect_export_files(output_dir, cache_dir, all_snapshots=True)
    rels = {f.rel_path for f in manifest.files}
    assert {newer, "foo/foo_validation.html"} <= rels
    assert _SVG in rels, "the older snapshot's cache comes back with it"


def test_no_graph_exports_the_report_alone(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    output_dir = tmp_path / "out"
    _record(output_dir, "old", None, study="Old")  # no cache_deps block at all
    _record(output_dir, "empty", [], study="Empty")
    with caplog.at_level("WARNING", logger="neuralreport.export"):
        manifest = export.collect_export_files(output_dir, output_dir / ".cache")
    msg = "an absent or empty graph cannot tell the served files"
    assert caplog.text.count("No analysis-cache namespace list in") == 2, msg
    assert sorted(f.rel_path for f in manifest.files) == [
        "empty/empty_validation.html",
        "old/old_validation.html",
    ], "the report HTML alone"


def test_records_of_another_cache_root_are_flagged(tmp_path: Path) -> None:
    output_dir, cache_dir = _std_layout(tmp_path)
    (record,) = output_dir.glob("*/*_validation.summary.json")
    data = json.loads(record.read_text("utf-8"))
    data["cache_deps"]["cache_root"] = cache_root_id(tmp_path / "other_cache")
    record.write_text(json.dumps(data), encoding="utf-8")
    manifest = export.collect_export_files(output_dir, cache_dir)
    msg = "not resolved against this cache: no silent omission, no same-named strays"
    assert {f.kind for f in manifest.files} <= {"report", "asset"}, msg
    assert manifest.other_cache_root == ["Foo"]
    assert "unresolved report-resource roots" in export.render_export_report(manifest)
    assert export.manifest_to_dict(manifest)["other_cache_root"] == ["Foo"]
    data["cache_deps"]["cache_root"] = cache_root_id(cache_dir)
    record.write_text(json.dumps(data), encoding="utf-8")
    manifest = export.collect_export_files(output_dir, cache_dir)
    assert manifest.other_cache_root == []
    msg = "scoped to this cache, the record exports its figures"
    assert any(f.kind == "figure" for f in manifest.files), msg


def test_crafted_record_paths_never_escape(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    output_dir, cache_dir = _std_layout(tmp_path)
    secret = tmp_path / "secret.html"
    secret.write_text("<html>secret</html>", encoding="utf8")
    (cache_dir / _FIG / "data" / "section" / "leak.svg").symlink_to(secret)
    _links(
        output_dir / "foo/foo_validation.html",
        ["../" + path for path in [_SVG, _HTML, *_PARQUETS]]
        + [f"../.cache/{_FIG}/data/section/leak.svg"],
    )
    evil = output_dir / "evil" / "evil_validation.summary.json"  # scanned
    evil.parent.mkdir()
    evil.write_text(
        json.dumps(
            {
                "index": {"study": "Evil", "report": "../secret.html"},
                "cache_deps": {"top_level": [_FIG]},
            }
        ),
        encoding="utf-8",
    )
    (record,) = output_dir.glob("foo/*_validation.summary.json")
    data = json.loads(record.read_text("utf-8"))
    data["cache_deps"]["top_level"] += ["../..", str(tmp_path), "a/../.."]
    record.write_text(json.dumps(data), encoding="utf-8")
    with caplog.at_level("WARNING", logger="neuralreport._snapshots"):
        manifest = export.collect_export_files(output_dir, cache_dir)
    exported = {f.path for f in manifest.files}
    assert secret.resolve() not in exported
    assert all(
        p.is_relative_to(output_dir.resolve()) or p.is_relative_to(cache_dir.resolve())
        for p in exported
    )
    msg = "a record whose report escapes is dropped whole, its dependencies unwalked"
    assert "'../secret.html'" in caplog.text and "escapes" in caplog.text, msg
    msg = "unsafe dependency paths of a valid record are skipped and flagged"
    assert {"../..", str(tmp_path), "a/../.."} <= set(manifest.unsafe_paths), msg
    assert any(p.endswith("leak.svg") for p in manifest.unsafe_paths), "a symlink out"
    assert export.manifest_to_dict(manifest)["summary"]["n_unsafe_paths"] >= 4


def test_exact_links_never_walk_unreferenced_cache_subtrees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output, cache = _std_layout(tmp_path)
    unlinked = cache / "mylab.chains.Decoding._score,0" / "unlinked.svg"
    _mkfile(unlinked)
    before = (output / "foo/foo_validation.html").read_bytes()

    def forbidden(*args, **kwargs):
        pytest.fail("Export must not recursively walk cache namespaces")

    monkeypatch.setattr(export.os, "walk", forbidden)
    monkeypatch.setattr(Path, "rglob", forbidden)
    manifest = export.collect_export_files(output, cache)
    assert unlinked not in {file.path for file in manifest.files}
    assert (output / "foo/foo_validation.html").read_bytes() == before
    (output / _SVG).unlink()
    with pytest.raises(ValueError, match="Required serving dependency"):
        export.collect_export_files(output, cache)


def test_export_resolves_only_each_records_verified_cache_root(tmp_path: Path) -> None:
    output, cache = _std_layout(tmp_path)
    (record,) = output.glob("foo/*.summary.json")
    data = json.loads(record.read_text(encoding="utf-8"))
    data["cache_deps"]["cache_root"] = cache_root_id(cache)
    record.write_text(json.dumps(data), encoding="utf-8")
    shared = tmp_path / "shared"
    shared_svg = shared / "name=Bar" / "plot.svg"
    stray = shared / _FIG / "data/section/decoding.svg"
    _mkfile(shared_svg)
    _mkfile(stray)
    _record(
        output, "bar", ["name=Bar"], links=["../_cache/name=Bar/plot.svg"], study="Bar"
    )
    (bar_record,) = output.glob("bar/*.summary.json")
    bar = json.loads(bar_record.read_text(encoding="utf-8"))
    bar["cache_deps"]["cache_root"] = cache_root_id(shared)
    bar_record.write_text(json.dumps(bar), encoding="utf-8")
    manifest = export.collect_export_files(output, shared)
    by_rel = {file.rel_path: file.path for file in manifest.files}
    assert by_rel[_SVG] == output / _SVG
    assert by_rel["_cache/name=Bar/plot.svg"] == shared_svg
    assert stray not in by_rel.values() and not manifest.other_cache_root
    historical_stray = cache / "name=Bar/plot.svg"
    _mkfile(historical_stray)
    _links(output / "bar/bar_validation.html", ["../.cache/name=Bar/plot.svg"])
    mismatch = export.collect_export_files(output, shared)
    assert historical_stray not in {file.path for file in mismatch.files}
    assert str(historical_stray) in mismatch.unsafe_paths


def test_explicit_contained_cache_events_do_not_require_recorded_tops(
    tmp_path: Path,
) -> None:
    output, cache = _std_layout(tmp_path)
    (record,) = output.glob("foo/*.summary.json")
    data = json.loads(record.read_text(encoding="utf-8"))
    data["cache_deps"]["cache_root"] = cache_root_id(cache)
    data["cache_deps"]["top_level"].remove(_TL)
    record.write_text(json.dumps(data), encoding="utf-8")
    files = {file.path for file in export.collect_export_files(output, cache).files}
    assert {output / path for path in _PARQUETS} <= files
    shared = tmp_path / "shared"
    cache.rename(shared)
    report = output / "foo/foo_validation.html"
    report.write_text(
        report.read_text(encoding="utf-8").replace(".cache/", "_cache/"), encoding="utf-8"
    )
    data["cache_deps"]["cache_root"] = cache_root_id(shared)
    record.write_text(json.dumps(data), encoding="utf-8")
    external = export.collect_export_files(output, shared)
    paths = {file.path for file in external.files}
    assert not {shared / Path(path).relative_to(".cache") for path in _PARQUETS} & paths
    assert all(
        str(shared / Path(path).relative_to(".cache")) in external.unsafe_paths
        for path in _PARQUETS
    )


def test_report_assets_follow_local_module_and_css_references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output, cache = _std_layout(tmp_path)
    parsed: dict[Path, int] = {}
    iter_urls = export._export_dependencies.iter_urls

    def count_urls(path: Path, root: Path):
        parsed[path] = parsed.get(path, 0) + 1
        yield from iter_urls(path, root)

    monkeypatch.setattr(export._export_dependencies, "iter_urls", count_urls)
    static = output / "_static"
    static.mkdir()
    (static / "report.js").write_text(
        'import { value } from "./part.mjs";', encoding="utf-8"
    )
    (static / "part.mjs").write_text("export const value = 1;", encoding="utf-8")
    (static / "style.css").write_text(
        'body { background: url("image.png"); }', encoding="utf-8"
    )
    _mkfile(static / "image.png")
    report = output / "foo/foo_validation.html"
    report.write_text(
        report.read_text(encoding="utf-8").replace(
            "</body>",
            '<script type="module" src="../_static/report.js"></script>'
            '<link rel="stylesheet" href="../_static/style.css"></body>',
        ),
        encoding="utf-8",
    )
    _record(output, "bar", ["name=Bar"], links=["../_static/report.js"], study="Bar")
    manifest = export.collect_export_files(output, cache)
    assert {
        "_static/report.js",
        "_static/part.mjs",
        "_static/style.css",
        "_static/image.png",
    } <= {file.rel_path for file in manifest.files}
    assert parsed[static / "report.js"] == parsed[static / "part.mjs"] == 1
    export.collect_export_files(output, cache)
    assert parsed[static / "report.js"] == parsed[static / "part.mjs"] == 2


@pytest.mark.parametrize("css_url", ['"hero image.png"', "'hero image.png'", "image.png"])
def test_stylesheet_urls_preserve_quoted_spaces(tmp_path: Path, css_url: str) -> None:
    output, cache = _std_layout(tmp_path)
    stylesheet = output / "style.css"
    stylesheet.write_text(
        f"body {{ background-image: url({css_url}); }}", encoding="utf-8"
    )
    image = output / css_url.strip("\"'")
    _mkfile(image)
    report = output / "foo/foo_validation.html"
    report.write_text(
        '<html><link rel="stylesheet" href="../style.css"></html>', encoding="utf-8"
    )
    assert image in {
        file.path for file in export.collect_export_files(output, cache).files
    }


def test_inline_module_imports_ignore_classic_serialized_data(tmp_path: Path) -> None:
    output, cache = _std_layout(tmp_path)
    module = output / "foo/inline.mjs"
    module.write_text("export const value = 1;", encoding="utf-8")
    metadata = json.dumps(
        {"title": "import('foo')", "label": "import('./unrequested.mjs')"}
    )
    report = output / "foo/foo_validation.html"
    report.write_text(
        f"<html><script>window.__INDEX_META__ = {metadata};</script>"
        '<script type="module">import("./inline.mjs");</script></html>',
        encoding="utf-8",
    )
    files = {file.path for file in export.collect_export_files(output, cache).files}
    assert module in files
    assert not any(file.name == "unrequested.mjs" for file in files)


def test_dynamic_panels_require_only_registered_display_and_toolbar_targets(
    tmp_path: Path,
) -> None:
    output, cache = _std_layout(tmp_path)
    folder = cache / _FIG / "data/section"
    _mkfile(folder / "01.html")
    _mkfile(folder / "Pôle #3.html")
    base = f"../.cache/{_FIG}/data/section"
    config = {"base": base, "swapTarget": "frame", "swapExt": ".html"}
    report = output / "foo/foo_validation.html"

    def page(settings: dict) -> None:
        report.write_text(
            f"<html><head><meta charset='utf-8'></head><body><select x-data=' figureSwitch({json.dumps(settings)})  '><option value='01'>01</option><option value='Pôle #3'>Pôle #3</option></select><iframe id='frame' src='{base}/01.html'></iframe><button id='download'></button><div x-data=' eventsBrowser({json.dumps({'manifest': {'01': [{'url': '../' + _PARQUETS[0]}]}})})  '></div></body></html>",
            encoding="utf-8",
        )

    page(config)
    files = {file.path for file in export.collect_export_files(output, cache).files}
    assert {folder / "01.html", folder / "Pôle #3.html", output / _PARQUETS[0]} <= files
    assert folder / "01.svg" not in files
    page({**config, "dlBtn": "download"})
    with pytest.raises(ValueError, match="01.svg"):
        export.collect_export_files(output, cache)
    _mkfile(folder / "01.svg")
    _mkfile(folder / "Pôle #3.svg")
    assert {folder / "01.svg", folder / "Pôle #3.svg"} <= {
        file.path for file in export.collect_export_files(output, cache).files
    }


@pytest.mark.parametrize("figures", [[], "invalid", ["plot.svg"]])
def test_invalid_figures_metadata_reports_its_source(tmp_path: Path, figures) -> None:
    output, cache = _std_layout(tmp_path)
    (record,) = output.glob("foo/*.summary.json")
    data = json.loads(record.read_text(encoding="utf-8"))
    data["index"]["figures"] = figures
    record.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid figures mapping") as error:
        export.collect_export_files(output, cache)
    assert str(record) in str(error.value)


@pytest.mark.parametrize(
    "config, message",
    [
        ('eventsBrowser({"manifest":{"01":[{}]}})', "Invalid timeline entry"),
        ('eventsBrowser({"manifest":{"01":[{"url":7}]}})', "Invalid timeline entry"),
        ('eventsBrowser({"manifest":{"01":{}}})', "Invalid timeline list"),
        ("eventsBrowser({}) trailing", "Invalid eventsBrowser dependency config"),
        ("figureSwitch({}) trailing()", "Invalid figureSwitch dependency config"),
    ],
)
def test_invalid_widget_dependencies_report_the_source(
    tmp_path: Path, config: str, message: str
) -> None:
    output, cache = _std_layout(tmp_path)
    report = output / "foo/foo_validation.html"
    report.write_text(f"<html><div x-data='{config}'></div></html>", encoding="utf-8")
    with pytest.raises(ValueError, match=message) as error:
        export.collect_export_files(output, cache)
    assert str(report) in str(error.value)


@pytest.mark.parametrize("prefix", ["%2F", "%5C", None])
def test_encoded_separators_never_become_export_keys(
    tmp_path: Path, prefix: str | None
) -> None:
    output, cache = _std_layout(tmp_path)
    url = (
        prefix + str(output / _SVG).lstrip("/")
        if prefix is not None
        else _SVG.replace("/", "%2F", 1)
    )
    report = output / "foo/foo_validation.html"
    report.write_text(
        report.read_text(encoding="utf-8").replace(
            "</body>", f'<img src="{url}"></body>'
        ),
        encoding="utf-8",
    )
    manifest = export.collect_export_files(output, cache)
    assert url in manifest.unsafe_paths
    assert all(
        not Path(file.rel_path).is_absolute() and ".." not in Path(file.rel_path).parts
        for file in manifest.files
    )


def test_index_overview_figures_export_only_from_their_folder(tmp_path: Path) -> None:
    output, cache = _std_layout(tmp_path)
    html_url = "_overview/new.html"
    html_cells = [{"spatial": {"": {"url": html_url}}}]
    (output / "index.html").write_text(
        f"<html>\n  <script>window.__INDEX_CELLS__ = {json.dumps(html_cells)};</script>\n</html>",
        encoding="utf-8",
    )
    _mkfile(output / html_url)
    figure = output / "_overview" / "a.svg"
    _mkfile(figure)
    (output / "_overview" / "alias.svg").symlink_to(output / "index.html")
    urls = ["_overview/a.svg", "_overview/alias.svg", "_overview\\b.svg", "../x.svg"]
    cells = [{"spatial": {"": {"url": url}}} for url in urls]
    sidecar = output / "index.manifest.json"
    sidecar.write_text(json.dumps({"cells": cells}), encoding="utf-8")
    manifest = export.collect_export_files(output, cache)
    exported = {file.rel_path: file.path for file in manifest.files}
    assert exported["_overview/a.svg"] == figure
    assert exported[html_url] == output / html_url, "the HTML and sidecar can differ"
    msg = "links out of _overview/ (symlink, backslash, ..) are refused, not followed"
    assert set(urls[1:]) <= set(manifest.unsafe_paths), msg
    figure.unlink()
    with pytest.raises(ValueError, match="Required overview figure _overview/a.svg"):
        export.collect_export_files(output, cache)


def test_index_export_rejects_mixed_publications(tmp_path: Path) -> None:
    output, cache = _std_layout(tmp_path)
    neuralreport.index.build_index(output, cache)
    sidecar = output / "index.manifest.json"
    previous = sidecar.read_bytes()
    neuralreport.index.build_index(output, cache)
    assert export.collect_export_files(output, cache).files

    sidecar.write_bytes(previous)
    with pytest.raises(ValueError, match="different builds"):
        export.collect_export_files(output, cache)


def test_study_preview_uses_the_standard_dependency_closure(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("NEURALREPORT_TRUST_EXPLORER_FRAGMENT", "1")
    output, cache = _std_layout(tmp_path)
    neuralreport.index.write_static_bundle(output)
    fragment = (
        '<div id="study-explorer">'
        + neuralreport.index.study_preview_actions()
        + "</div>"
    )
    (output / neuralreport.index.EXPLORER_FRAGMENT).write_text(fragment, encoding="utf-8")
    neuralreport.index.write_index_html({}, [], output / "index.html")
    assert fragment in (output / "index.html").read_text(encoding="utf-8")
    neuralreport.index.write_index_manifest({}, [], output / "index.manifest.json")
    manifest = export.collect_export_files(output, cache, studies=["Foo"])
    paths = [file.rel_path for file in manifest.files]
    assert neuralreport.index.EXPLORER_FRAGMENT not in paths
    assert {
        "index.manifest.json",
        "_static/index_app.js",
        "_static/export_alpine.js",
    } <= set(paths)
    assert "_static/alpine-3.14.1.min.js" not in paths
    assert paths.count("index.manifest.json") == 1
    assert {file.study for file in manifest.files if file.kind == "report"} == {
        "Foo",
        None,
    }
    (output / "index.manifest.json").unlink()
    remaining_paths = {
        file.rel_path for file in export.collect_export_files(output, cache).files
    }
    assert "index.manifest.json" not in remaining_paths
    assert neuralreport.index.EXPLORER_FRAGMENT not in remaining_paths
    assert {"index.html", "_static/index_app.js"} <= remaining_paths


def test_index_polling_sidecar_is_optional_and_index_scoped(tmp_path: Path) -> None:
    output, cache = _std_layout(tmp_path)
    sidecar = output / "index.manifest.json"
    sidecar.write_text("{}", encoding="utf-8")
    assert sidecar not in {
        file.path for file in export.collect_export_files(output, cache).files
    }
    _mkfile(output / "index.html")
    assert sidecar in {
        file.path for file in export.collect_export_files(output, cache).files
    }
    assert sidecar not in {
        file.path
        for file in export.collect_export_files(output, cache, include_index=False).files
    }
    sidecar.unlink()
    assert not any(
        file.rel_path == "index.manifest.json"
        for file in export.collect_export_files(output, cache).files
    )
