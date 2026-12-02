# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Synthetic provenance-source retention tests; no study or real cache access."""

import json
import os
import typing as tp
from pathlib import Path

import pytest
from helpers import report_rel, write_snapshot

from neuralreport import treeshake
from neuralreport._assets import static_bundle_contents
from neuralreport._snapshots import split_snapshots
from neuralreport._utils import ReportRecordError, dir_size, record_path_for
from neuralreport.cache_graph import cache_root_id
from neuralreport.export import (
    collect_export_files,
    manifest_to_dict,
    render_export_report,
)


def _file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("synthetic", encoding="utf-8")


def _bundle(path: Path) -> None:
    for name in static_bundle_contents():
        _file(path / name)


def _update(path: Path, **fields: tp.Any) -> None:
    record = json.loads(path.read_text(encoding="utf-8"))
    record.update(fields)
    path.write_text(json.dumps(record), encoding="utf-8")


def _layout(tmp_path: Path) -> tuple[Path, Path, dict[str, Path]]:
    output = tmp_path / "out"
    cache = output / ".cache"
    paths: dict[str, Path] = {}
    root = cache_root_id(cache)
    for label, stamp in (
        ("unrelated", "20260101T000000Z"),
        ("source", "20260102T000000Z"),
        ("newer", "20260104T000000Z"),
    ):
        paths[label] = output / report_rel("foo_word_light", stamp)
        write_snapshot(
            output,
            "foo_word_light",
            {
                "study": "Foo",
                "task": "Word",
                "tier": "light",
                "cache_deps": {
                    "cache_root": root,
                    "complete": True,
                    "top_level": [f"name=Foo-{label}"],
                    "branches": [f"name=Foo-{label}/branch"],
                },
            },
            stamp=stamp,
            html=(
                f'<img src="../.cache/name=Foo-{label}/plot.svg">'
                f'<a href="../.cache/name=Foo-{label}/events.parquet">Events</a>'
            ),
        )
        _file(cache / f"name=Foo-{label}" / "plot.svg")
        _file(cache / f"name=Foo-{label}" / "events.parquet")
    stamp = "20260103T000000Z"
    paths["combined"] = output / report_rel("foo_all_tasks_light", stamp)
    paths["assets"] = (
        paths["combined"].parent / (paths["combined"].stem + ".assets") / "_static"
    )
    write_snapshot(
        output,
        "foo_all_tasks_light",
        {
            "study": "Foo",
            "task": "All tasks",
            "tier": "light",
            "layout": "tabs",
            "render_only": True,
            "sources": [{"task": "Word", "report": paths["source"].name}],
            "presentation_assets": paths["assets"].relative_to(output).as_posix(),
            "cache_deps": {
                "cache_root": root,
                "complete": True,
                "top_level": ["name=Foo-source"],
                "branches": ["name=Foo-source/branch"],
                "owned": {},
            },
        },
        stamp=stamp,
        html=f"<a href='{paths['source'].name}'>Original task report</a>",
    )
    _bundle(paths["assets"])
    _file(output / "_static" / "report.js")
    _file(output / "index.html")
    return output, cache, paths


def test_live_combined_keeps_exact_superseded_source(tmp_path: Path) -> None:
    output, cache, paths = _layout(tmp_path)
    before = (output / "index.html").read_bytes()
    manifest = collect_export_files(output, cache)
    exported = {f.path for f in manifest.files}
    assert {paths["combined"], paths["newer"], paths["source"]} <= exported
    assert {record_path_for(paths[k]) for k in ("combined", "source")} <= exported
    assert paths["assets"] / "report.js" in exported
    assert output / "_static" / "report.js" in exported
    assert cache / "name=Foo-source" / "plot.svg" in exported
    assert cache / "name=Foo-source" / "events.parquet" in exported
    assert paths["unrelated"] not in exported
    assert record_path_for(paths["unrelated"]) not in exported
    assert not any(p.is_relative_to(cache / "name=Foo-unrelated") for p in exported)
    assert manifest_to_dict(manifest)["summary"]["n_record"] == 2
    assert "[record]" in render_export_report(manifest)
    latest, superseded = split_snapshots(output, exclude=cache)
    assert {s.report_path for s in latest} == {paths["newer"], paths["combined"]}
    assert paths["source"] in {s.report_path for s in superseded}
    assert (output / "index.html").read_bytes() == before


def test_symlinked_output_root_preserves_source_export_paths(tmp_path: Path) -> None:
    output, cache, paths = _layout(tmp_path)
    alias = tmp_path / "output-alias"
    alias.symlink_to(output, target_is_directory=True)
    manifest = collect_export_files(alias, alias / cache.name)
    by_path = {f.path: f.rel_path for f in manifest.files}
    assert all(
        not Path(f.rel_path).is_absolute() and ".." not in Path(f.rel_path).parts
        for f in manifest.files
    )
    for label in ("combined", "source"):
        report = paths[label]
        record = record_path_for(report)
        assert by_path[report] == report.relative_to(output).as_posix()
        assert by_path[record] == record.relative_to(output).as_posix()
    source_link = Path(by_path[paths["combined"]]).parent / paths["source"].name
    assert source_link.as_posix() == by_path[paths["source"]]
    assert paths["source"].name in paths["combined"].read_text(encoding="utf-8")


def test_referenced_sources_are_not_quarantine_candidates(tmp_path: Path) -> None:
    output, cache, paths = _layout(tmp_path)
    candidates = treeshake.collect_superseded_snapshots(output, cache)
    assert [s.record_path for s in candidates] == [record_path_for(paths["unrelated"])]
    report = treeshake.TreeShakeReport(superseded_snapshots=candidates, output_dir=output)
    assert {m.src for m in treeshake.plan_quarantine(report, cache)} == {
        paths["unrelated"],
        record_path_for(paths["unrelated"]),
    }
    ref = treeshake.collect_referenced(output, cache)
    assert "name=Foo-source/branch" in ref.branch_paths
    assert "name=Foo-unrelated/branch" not in ref.branch_paths


def test_quarantine_recheck_sees_new_presentation_reference(tmp_path: Path) -> None:
    output, cache, paths = _layout(tmp_path)
    _update(record_path_for(paths["combined"]), sources=[])
    candidates = treeshake.collect_superseded_snapshots(output, cache)
    assert record_path_for(paths["source"]) in {s.record_path for s in candidates}
    _update(
        record_path_for(paths["combined"]),
        sources=[{"report": paths["source"].name}],
    )
    check = treeshake._superseded_checker(output, cache)
    assert not check(paths["source"])
    assert not check(record_path_for(paths["source"]))
    assert check(paths["unrelated"])


def test_nested_and_repeated_sources_terminate_cycles(tmp_path: Path) -> None:
    output, cache, paths = _layout(tmp_path)
    _update(
        record_path_for(paths["combined"]),
        sources=[{"report": paths["source"].name}] * 2,
    )
    assets = output / "foo" / "source.assets" / "_static"
    _bundle(assets)
    _file(assets / "source.js")
    _update(
        record_path_for(paths["source"]),
        sources=[
            {"report": paths["unrelated"].name},
            {"report": paths["combined"].name},
        ],
        presentation_assets=assets.relative_to(output).as_posix(),
    )
    manifest = collect_export_files(output, cache)
    exported = [f.path for f in manifest.files]
    assert len(exported) == len(set(exported))
    assert paths["unrelated"] in exported
    assert record_path_for(paths["unrelated"]) in exported
    assert assets / "source.js" in exported
    assert cache / "name=Foo-unrelated" / "plot.svg" in exported
    assert treeshake.collect_superseded_snapshots(output, cache) == []
    assert (
        "name=Foo-unrelated/branch"
        in treeshake.collect_referenced(output, cache).branch_paths
    )


def test_sibling_source_is_relative_to_presentation_not_output(tmp_path: Path) -> None:
    output, cache, paths = _layout(tmp_path)
    bar_record = write_snapshot(output, "bar", {"study": "Bar"})
    bar_report = bar_record.with_name(
        bar_record.name.removesuffix(".summary.json") + ".html"
    )
    reference = os.path.relpath(bar_report, paths["combined"].parent)
    assert reference.startswith("../bar/")
    _update(record_path_for(paths["combined"]), sources=[{"report": reference}])
    exported = {
        f.path for f in collect_export_files(output, cache, studies=["Foo"]).files
    }
    assert {bar_report, bar_record} <= exported
    assert paths["source"] not in exported


def test_cache_root_gating_applies_to_each_source(tmp_path: Path) -> None:
    output, cache, paths = _layout(tmp_path)
    other = cache_root_id(tmp_path / "other-cache")
    # The source remains a report dependency, but its cache paths are not
    # interpreted in this cache even if identically named directories exist.
    _update(
        record_path_for(paths["source"]),
        cache_deps={
            "cache_root": other,
            "complete": True,
            "top_level": ["name=Foo-unrelated"],
            "branches": ["name=Foo-unrelated/branch"],
        },
    )
    manifest = collect_export_files(output, cache)
    assert paths["source"] in {f.path for f in manifest.files}
    assert manifest.other_cache_root == ["Foo"]
    assert not any(
        f.path.is_relative_to(cache / "name=Foo-unrelated") for f in manifest.files
    )
    assert (
        "name=Foo-unrelated/branch"
        not in treeshake.collect_referenced(output, cache).branch_paths
    )
    assert record_path_for(paths["source"]) not in {
        s.record_path for s in treeshake.collect_superseded_snapshots(output, cache)
    }


def test_source_dependencies_are_followed_without_report_files(tmp_path: Path) -> None:
    output, cache, paths = _layout(tmp_path)
    manifest = collect_export_files(
        output, cache, include_reports=False, include_index=False
    )
    assert {f.kind for f in manifest.files} == {"figure", "events"}
    assert cache / "name=Foo-source" / "plot.svg" in {f.path for f in manifest.files}


def test_sources_are_followed_before_presentation_cache_root_gate(tmp_path: Path) -> None:
    output, cache, paths = _layout(tmp_path)
    _update(
        record_path_for(paths["combined"]),
        cache_deps={"cache_root": cache_root_id(tmp_path / "other-cache")},
    )
    exported = {f.path for f in collect_export_files(output, cache).files}
    assert paths["source"] in exported
    assert cache / "name=Foo-source" / "plot.svg" in exported
    assert (
        "name=Foo-source/branch"
        in treeshake.collect_referenced(output, cache).branch_paths
    )


def test_unreachable_superseded_sources_do_not_block_default_selection(
    tmp_path: Path,
) -> None:
    output, cache, paths = _layout(tmp_path)
    _update(record_path_for(paths["unrelated"]), sources=[{"report": "missing.html"}])
    assert paths["unrelated"] not in {
        f.path for f in collect_export_files(output, cache).files
    }
    assert [
        s.record_path for s in treeshake.collect_superseded_snapshots(output, cache)
    ] == [record_path_for(paths["unrelated"])]
    with pytest.raises(ValueError, match="Required source report/record"):
        collect_export_files(output, cache, all_snapshots=True)


def test_export_assets_and_index_never_escape_output(tmp_path: Path) -> None:
    output, cache, paths = _layout(tmp_path)
    outside = tmp_path / "outside"
    _file(outside / "module.js")
    _file(outside / "index.html")
    (output / "_static" / "outside.js").symlink_to(outside / "module.js")
    (paths["assets"] / "outside.js").symlink_to(outside / "module.js")
    (output / "index.html").unlink()
    (output / "index.html").symlink_to(outside / "index.html")
    manifest = collect_export_files(output, cache)
    assert not any(f.path.is_relative_to(outside) for f in manifest.files)
    assert {"index.html"} <= set(manifest.unsafe_paths)
    assert sum(p.endswith("outside.js") for p in manifest.unsafe_paths) == 2


def _new_combined(output: Path, paths: dict[str, Path]) -> Path:
    record = json.loads(record_path_for(paths["combined"]).read_text(encoding="utf-8"))
    index = record.pop("index")
    stamp = "20260105T000000Z"
    report = output / report_rel("foo_all_tasks_light", stamp)
    assets = report.parent / (report.stem + ".assets") / "_static"
    record.pop("single_file_report", None)
    record["presentation_assets"] = assets.relative_to(output).as_posix()
    write_snapshot(output, "foo_all_tasks_light", {**record, **index}, stamp=stamp)
    _bundle(assets)
    return report


@pytest.mark.parametrize("assets", [None, 3, [], {}, "", "../outside", "\x00"])
def test_invalid_recorded_assets_block_export(tmp_path: Path, assets: tp.Any) -> None:
    output, cache, paths = _layout(tmp_path)
    _update(record_path_for(paths["combined"]), presentation_assets=assets)
    with pytest.raises(ValueError, match="Invalid required presentation assets"):
        collect_export_files(output, cache)


@pytest.mark.parametrize("kind", ["missing", "not-directory", "no-field", "absolute"])
def test_missing_or_invalid_asset_directory_blocks_export(
    tmp_path: Path, kind: str
) -> None:
    output, cache, paths = _layout(tmp_path)
    if kind in ("missing", "not-directory"):
        paths["assets"].rename(paths["assets"].with_name("saved"))
        if kind == "not-directory":
            _file(paths["assets"])
    elif kind == "absolute":
        _update(
            record_path_for(paths["combined"]), presentation_assets=str(paths["assets"])
        )
    else:
        path = record_path_for(paths["combined"])
        record = json.loads(path.read_text(encoding="utf-8"))
        del record["presentation_assets"]
        path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)required presentation assets"):
        collect_export_files(output, cache)


@pytest.mark.parametrize("name", list(static_bundle_contents()))
@pytest.mark.parametrize("kind", ["missing", "directory"])
def test_each_required_bundle_module_must_be_a_file(
    tmp_path: Path, name: str, kind: str
) -> None:
    output, cache, paths = _layout(tmp_path)
    module = paths["assets"] / name
    module.rename(module.with_name(module.name + ".saved"))
    if kind == "directory":
        module.mkdir()
    with pytest.raises(ValueError, match="Required presentation asset") as error:
        collect_export_files(output, cache)
    assert name in str(error.value)


@pytest.mark.parametrize("kind", ["directory", "module", "inside-alias"])
def test_asset_links_are_blocked_without_outside_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    output, cache, paths = _layout(tmp_path)
    outside = tmp_path / "outside"
    _bundle(outside)
    if kind == "directory":
        paths["assets"].rename(paths["assets"].with_name("saved"))
        paths["assets"].symlink_to(outside, target_is_directory=True)
    else:
        module = paths["assets"] / "report.js"
        module.unlink()
        target = outside / "report.js" if kind == "module" else paths["assets"] / "ui.js"
        module.symlink_to(target)
    read_text = Path.read_text

    def guarded_read(path: Path, *args: tp.Any, **kwargs: tp.Any) -> str:
        assert not path.resolve().is_relative_to(outside)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read)
    with pytest.raises(ValueError, match="(?i)required presentation asset"):
        collect_export_files(output, cache)


def test_superseded_presentation_assets_are_sized_and_planned(tmp_path: Path) -> None:
    output, cache, paths = _layout(tmp_path)
    newest = _new_combined(output, paths)
    assets = paths["assets"].parent
    _file(assets / "notes.txt")
    candidates = treeshake.collect_superseded_snapshots(output, cache)
    candidate = next(
        s for s in candidates if s.record_path == record_path_for(paths["combined"])
    )
    assert candidate.files == [
        paths["combined"],
        record_path_for(paths["combined"]),
        assets,
    ]
    assert candidate.size_bytes == sum(dir_size(path) for path in candidate.files)
    assert not any(newest in s.files or paths["source"] in s.files for s in candidates)
    moves = treeshake.plan_quarantine(
        treeshake.TreeShakeReport(superseded_snapshots=candidates, output_dir=output),
        cache,
    )
    move = next(m for m in moves if m.src == assets)
    assert move.kind == "superseded_snapshot"
    assert move.dest == cache / "_quarantined" / "_reports" / assets.relative_to(output)
    assert move.size_bytes == dir_size(assets)


@pytest.mark.parametrize("owner", ["latest", "source", "superseded"])
def test_asset_tree_referenced_by_another_snapshot_is_protected(
    tmp_path: Path, owner: str
) -> None:
    output, cache, paths = _layout(tmp_path)
    newest = _new_combined(output, paths)
    owner_report = (
        newest
        if owner == "latest"
        else paths["source" if owner == "source" else "unrelated"]
    )
    _update(
        record_path_for(owner_report),
        presentation_assets=paths["assets"].relative_to(output).as_posix(),
    )
    candidates = treeshake.collect_superseded_snapshots(output, cache)
    assert all(paths["assets"].parent not in s.files for s in candidates)


def test_source_reachable_presentation_asset_tree_stays_live(tmp_path: Path) -> None:
    output, cache, paths = _layout(tmp_path)
    newest = _new_combined(output, paths)
    _update(record_path_for(newest), sources=[{"report": paths["combined"].name}])
    candidates = treeshake.collect_superseded_snapshots(output, cache)
    assert all(record_path_for(paths["combined"]) != s.record_path for s in candidates)
    assert all(paths["assets"].parent not in s.files for s in candidates)


def test_shared_static_directory_is_never_a_snapshot_candidate(tmp_path: Path) -> None:
    output, cache, paths = _layout(tmp_path)
    _new_combined(output, paths)
    _update(record_path_for(paths["combined"]), presentation_assets="_static")
    candidates = treeshake.collect_superseded_snapshots(output, cache)
    assert all(output / "_static" not in s.files for s in candidates)
    assert all(paths["assets"].parent not in s.files for s in candidates)


def test_asset_quarantine_recheck_sees_new_shared_reference(tmp_path: Path) -> None:
    output, cache, paths = _layout(tmp_path)
    newest = _new_combined(output, paths)
    assets = paths["assets"].parent
    assert any(
        assets in s.files for s in treeshake.collect_superseded_snapshots(output, cache)
    )
    _update(
        record_path_for(newest),
        presentation_assets=paths["assets"].relative_to(output).as_posix(),
    )
    check = treeshake._superseded_checker(output, cache)
    assert not check(assets)
    assert check(paths["combined"])


def test_asset_escape_is_never_sized_for_quarantine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    output, cache, paths = _layout(tmp_path)
    _new_combined(output, paths)
    assets = paths["assets"].parent
    outside = tmp_path / "outside"
    _bundle(outside / "_static")
    assets.rename(assets.with_name(assets.name + ".saved"))
    assets.symlink_to(outside, target_is_directory=True)
    size = treeshake.dir_size

    def guarded_size(path: Path) -> int:
        assert path.resolve().is_relative_to(output)
        return size(path)

    monkeypatch.setattr(treeshake, "dir_size", guarded_size)
    candidates = treeshake.collect_superseded_snapshots(output, cache)
    assert all(assets not in s.files for s in candidates)
    assert "Skipping presentation asset cleanup" in caplog.text


def _single_file(output: Path, report: Path) -> Path:
    path = report.with_name(report.stem + ".single.html")
    _file(path)
    _update(
        record_path_for(report), single_file_report=path.relative_to(output).as_posix()
    )
    return path


def test_recorded_single_file_is_exported_without_index_promotion(tmp_path: Path) -> None:
    output, cache, paths = _layout(tmp_path)
    single_file = _single_file(output, paths["combined"])
    alias = tmp_path / "alias"
    alias.symlink_to(output, target_is_directory=True)
    manifest = collect_export_files(alias, alias / ".cache")
    entry = next(f for f in manifest.files if f.path == single_file)
    assert entry.kind == "single_file"
    assert entry.rel_path == single_file.relative_to(output).as_posix()
    assert entry.size_bytes == single_file.stat().st_size
    assert manifest_to_dict(manifest)["summary"]["n_single_file"] == 1
    assert "[single_file]" in render_export_report(manifest)
    latest, _old = split_snapshots(output, exclude=cache)
    assert single_file not in {s.report_path for s in latest}


def test_unrecorded_single_file_is_not_inferred_for_export_or_cleanup(
    tmp_path: Path,
) -> None:
    output, cache, paths = _layout(tmp_path)
    unused = paths["combined"].with_name(paths["combined"].stem + ".single.html")
    _file(unused)
    assert unused not in {f.path for f in collect_export_files(output, cache).files}
    _new_combined(output, paths)
    assert all(
        unused not in s.files
        for s in treeshake.collect_superseded_snapshots(output, cache)
    )
    assert unused.is_file()


def test_superseded_single_file_is_exsingle_file_and_quarantined_with_snapshot(
    tmp_path: Path,
) -> None:
    output, cache, paths = _layout(tmp_path)
    single_file = _single_file(output, paths["combined"])
    _new_combined(output, paths)
    assert single_file not in {f.path for f in collect_export_files(output, cache).files}
    assert single_file in {
        f.path for f in collect_export_files(output, cache, all_snapshots=True).files
    }
    candidates = treeshake.collect_superseded_snapshots(output, cache)
    candidate = next(
        s for s in candidates if s.record_path == record_path_for(paths["combined"])
    )
    assert single_file in candidate.files
    assert candidate.size_bytes == sum(dir_size(path) for path in candidate.files)
    moves = treeshake.plan_quarantine(
        treeshake.TreeShakeReport(superseded_snapshots=candidates, output_dir=output),
        cache,
    )
    move = next(m for m in moves if m.src == single_file)
    assert move.dest == cache / "_quarantined" / "_reports" / single_file.relative_to(
        output
    )
    assert move.kind == "superseded_snapshot"
    assert treeshake._superseded_checker(output, cache)(single_file)


@pytest.mark.parametrize("owner", ["latest", "source"])
def test_live_or_source_reachable_single_file_stays_protected(
    tmp_path: Path, owner: str
) -> None:
    output, cache, paths = _layout(tmp_path)
    if owner == "source":
        single_file = _single_file(output, paths["combined"])
        newest = _new_combined(output, paths)
        _update(record_path_for(newest), sources=[{"report": paths["combined"].name}])
    else:
        newest = _new_combined(output, paths)
        single_file = _single_file(output, newest)
    assert single_file in {f.path for f in collect_export_files(output, cache).files}
    assert all(
        single_file not in s.files
        for s in treeshake.collect_superseded_snapshots(output, cache)
    )
    assert not treeshake._superseded_checker(output, cache)(single_file)


@pytest.mark.parametrize(
    "value", [None, 3, [], {}, "", "../outside.html", "\x00", "foo/wrong.single.html"]
)
def test_invalid_single_file_reference_blocks_export(
    tmp_path: Path, value: tp.Any
) -> None:
    output, cache, paths = _layout(tmp_path)
    _update(record_path_for(paths["combined"]), single_file_report=value)
    with pytest.raises(ValueError, match="Invalid required single file report"):
        collect_export_files(output, cache)


@pytest.mark.parametrize("kind", ["missing", "directory", "absolute"])
def test_required_single_file_must_be_an_existing_relative_file(
    tmp_path: Path, kind: str
) -> None:
    output, cache, paths = _layout(tmp_path)
    single_file = _single_file(output, paths["combined"])
    if kind == "absolute":
        _update(record_path_for(paths["combined"]), single_file_report=str(single_file))
    else:
        single_file.unlink()
        if kind == "directory":
            single_file.mkdir()
    with pytest.raises(ValueError, match="(?i)required single file report"):
        collect_export_files(output, cache)


def test_missing_source_single_file_is_not_silently_dropped(tmp_path: Path) -> None:
    output, cache, paths = _layout(tmp_path)
    single_file = _single_file(output, paths["source"])
    single_file.unlink()
    with pytest.raises(ValueError, match="Required single file report"):
        collect_export_files(output, cache)


def test_new_shared_single_file_reference_blocks_quarantine_recheck(
    tmp_path: Path,
) -> None:
    output, cache, paths = _layout(tmp_path)
    single_file = _single_file(output, paths["combined"])
    newest = _new_combined(output, paths)
    assert any(
        single_file in s.files
        for s in treeshake.collect_superseded_snapshots(output, cache)
    )
    _update(
        record_path_for(newest),
        single_file_report=single_file.relative_to(output).as_posix(),
    )
    # This violates the native sibling contract: fail export and conservatively
    # retain companions rather than reclaim a file another record names.
    with pytest.raises(ValueError, match="exact native sibling"):
        collect_export_files(output, cache)
    assert all(
        single_file not in s.files
        for s in treeshake.collect_superseded_snapshots(output, cache)
    )
    assert not treeshake._superseded_checker(output, cache)(single_file)


@pytest.mark.parametrize("target_kind", ["outside", "inside-alias"])
def test_single_file_aliases_never_read_or_quarantine_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target_kind: str
) -> None:
    output, cache, paths = _layout(tmp_path)
    single_file = _single_file(output, paths["combined"])
    _new_combined(output, paths)
    outside = tmp_path / "outside.html"
    _file(outside)
    target = outside if target_kind == "outside" else paths["newer"]
    single_file.unlink()
    single_file.symlink_to(target)
    read = Path.read_text
    size = treeshake.dir_size

    def guarded_read(path: Path, *args: tp.Any, **kwargs: tp.Any) -> str:
        assert path.resolve() != outside
        return read(path, *args, **kwargs)

    def guarded_size(path: Path) -> int:
        assert path.resolve() != outside
        return size(path)

    monkeypatch.setattr(Path, "read_text", guarded_read)
    monkeypatch.setattr(treeshake, "dir_size", guarded_size)
    with pytest.raises(ValueError, match="Invalid required single file report"):
        collect_export_files(output, cache, all_snapshots=True)
    assert all(
        single_file not in s.files
        for s in treeshake.collect_superseded_snapshots(output, cache)
    )
    assert not treeshake._superseded_checker(output, cache)(single_file)


@pytest.mark.parametrize("missing", ["html", "record", "corrupt", "index"])
def test_missing_or_invalid_required_source_blocks_export_and_quarantine(
    tmp_path: Path, missing: str
) -> None:
    output, cache, paths = _layout(tmp_path)
    record = record_path_for(paths["source"])
    if missing == "html":
        paths["source"].unlink()
    elif missing == "record":
        record.unlink()
    elif missing == "corrupt":
        record.write_text("{", encoding="utf-8")
    else:
        _update(record, index={})
    for collect in (
        collect_export_files,
        treeshake.collect_referenced,
        treeshake.collect_superseded_snapshots,
    ):
        if missing == "corrupt" and collect is not collect_export_files:
            with pytest.raises(
                ReportRecordError, match="Cannot read report record"
            ) as error:
                collect(output, cache)
            assert str(record) in str(error.value)
        else:
            with pytest.raises(
                ValueError, match="Required source report/record.*missing or invalid"
            ) as error:
                collect(output, cache)
            assert paths["source"].name in str(error.value)
            assert str(record_path_for(paths["combined"])) in str(error.value)


@pytest.mark.parametrize(
    "sources",
    [
        None,
        {},
        [None],
        [{}],
        [{"report": ""}],
        [{"report": 3}],
        [{"report": "\x00.html"}],
    ],
)
def test_malformed_sources_block_collection(tmp_path: Path, sources: tp.Any) -> None:
    output, cache, paths = _layout(tmp_path)
    _update(record_path_for(paths["combined"]), sources=sources)
    for collect in (
        collect_export_files,
        treeshake.collect_referenced,
        treeshake.collect_superseded_snapshots,
    ):
        with pytest.raises(ValueError, match="(?i)sources|source report"):
            collect(output, cache)


@pytest.mark.parametrize(
    "reference_kind", ["parent", "absolute", "symlink", "record-symlink"]
)
def test_source_escapes_are_blocked_without_outside_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reference_kind: str
) -> None:
    output, cache, paths = _layout(tmp_path)
    outside = tmp_path / "outside"
    outside_report = outside / "outside_validation.html"
    _file(outside_report)
    outside_record = record_path_for(outside_report)
    _file(outside_record)
    if reference_kind == "parent":
        reference = "../../outside/outside_validation.html"
    elif reference_kind == "absolute":
        reference = str(outside_report)
    elif reference_kind == "symlink":
        (paths["combined"].parent / "outside.html").symlink_to(outside_report)
        reference = "outside.html"
    else:
        record_path_for(paths["source"]).unlink()
        record_path_for(paths["source"]).symlink_to(outside_record)
        reference = paths["source"].name
    _update(record_path_for(paths["combined"]), sources=[{"report": reference}])
    read_text = Path.read_text

    def guarded_read(path: Path, *args: tp.Any, **kwargs: tp.Any) -> str:
        assert not path.resolve().is_relative_to(outside)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read)
    for collect in (
        collect_export_files,
        treeshake.collect_referenced,
        treeshake.collect_superseded_snapshots,
    ):
        if reference_kind == "record-symlink" and collect is not collect_export_files:
            with pytest.raises(
                ReportRecordError, match="Invalid report record path"
            ) as error:
                collect(output, cache)
            assert str(record_path_for(paths["source"])) in str(error.value)
        else:
            with pytest.raises(ValueError, match="(?i)source report"):
                collect(output, cache)
