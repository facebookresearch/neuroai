# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import json
import os
import shutil
import subprocess
import sys
import threading
import time
import typing as tp
from pathlib import Path

import pytest
from helpers import STAMP, report_rel, scatter_like_chain, write_record

from neuralreport import _utils, cache_graph, cli
from neuralreport import treeshake as ts
from neuralreport._snapshots import latest_record
from neuralreport.config import StudyValidation
from neuralreport.report import _index_record
from neuralreport.runner import _carry_forward


@pytest.mark.parametrize(
    "name, study",
    [
        ("name=Chang2019Bold5000-cdc33243", "chang2019bold5000"),
        ("name=Chang2019Bold5000,query=subject_index--1-71105d08", "chang2019bold5000"),
        ("dec_metric=Pearson-r,study.name=Gifford2022Large,x=1-8380", "gifford2022large"),
        (  # a wrapper step
            "mylab.studies.broderick2018.Broderick2018Electrophysiological."
            "_load_timelines,0",
            "broderick2018electrophysiological",
        ),
        (  # a render step
            "fmri=True,mesh=fsaverage,type=_RenderSectionStep,study=Allen2022Massive",
            "allen2022massive",
        ),
        ("something_opaque-abcd1234", None),
    ],
)
def test_study_name_for(name: str, study: str | None) -> None:
    assert ts.study_name_for(name) == study


def test_query_suffix() -> None:
    assert ts.query_suffix("name=Chang2019Bold5000-cdc33243") is None
    assert (
        ts.query_suffix("name=Chang2019Bold5000,query=subject_index--1-71105d08")
        == "subject_index--1-71105d08"
    )


def test_is_shared_prefix() -> None:
    assert ts.is_shared_prefix("neuralset.extractors.Foo._bar,0")
    assert ts.is_shared_prefix("neuralyze.chains.Whatever,1")
    assert not ts.is_shared_prefix("name=Chang2019Bold5000-cdc33243")


@pytest.mark.parametrize(
    "entry",
    [
        "neuralset.extractors.neuro.MegExtractor._get_data,1",
        "neuralyze.mapper.Mapper._iter_subject_score,1",
        "neuralyze.sliding.SlidingWindow._iter_subject_score,3",
        "neuralyze.chains.grid.ChainGrid._map,0",
    ],
)
def test_shared_prefix_is_what_saves_wrapper_step_dirs(entry: str) -> None:
    msg = "the pkg.mod.ClassName._method,version shape reads as a study"
    assert ts.study_name_for(entry) is not None, msg
    msg = "the prefix guard keeps it in shared_excluded, not a study named mapper"
    assert ts.is_shared_prefix(entry), msg


def _mkfile(path: Path, size: int = 16) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)


_SCATTER_UID = "- name: Prepare\n- name: ScatterDataset\n  over: subject\n"


def _items(n: int) -> set[str]:
    """The entry keys :func:`_mk_study_dir` indexes for an *n*-subject branch."""
    return {f"subject-{subj}" for subj in range(1, n + 1)}


#: The id of some other cache (``cache_root_id`` of a dir never used here).
OTHER_ROOT = "fedcba9876543210"


def _claim(n: int) -> dict[str, set[str]]:
    """Ownership of a single-step fixture branch (its own ``cache/``)."""
    return {".": _items(n)}


def _rec(n: int) -> dict[str, list[str]]:
    """The same claim as stored in a record (sorted lists)."""
    return {".": sorted(_items(n))}


def _mk_study_dir(cache_dir: Path, name: str, branches: dict[str, int]) -> Path:
    """Create a top-level study dir with the given scatter branch step folders.

    *branches* maps a branch folder name (e.g. ``name=Pr+name=Sc-3-abcd``) to the
    number of per-subject payload files to drop under its ``cache/data``, each
    indexed in an exca ``*-info.jsonl``; its ``uid.yaml`` lists the scatter
    step, as exca writes it.  Returns the created study dir path.
    """
    study_dir = cache_dir / name
    study_dir.mkdir(parents=True, exist_ok=True)
    (study_dir / "config.yaml").write_text("name: x\n", encoding="utf-8")
    for branch_name, n_subjects in branches.items():
        branch = study_dir / branch_name
        branch.mkdir(parents=True, exist_ok=True)
        (branch / "uid.yaml").write_text(_SCATTER_UID, encoding="utf-8")
        keys = [f"subject-{subj}" for subj in range(1, n_subjects + 1)]
        for key in keys:
            _mkfile(branch / "cache" / "data" / f"{key}-hash.h5", size=1024)
        (branch / "cache" / "host-1-info.jsonl").write_text(
            "".join(
                json.dumps({"#key": k, "filename": f"data/{k}-hash.h5"}) + "\n"
                for k in keys
            ),
            encoding="utf-8",
        )
    return study_dir


def _write_manifest(
    cache_dir: Path, key: str, manifest: dict, *, live: bool = False
) -> None:
    """Write the report record for *manifest*'s fields, beside its report in
    the output dir holding *cache_dir*.

    Its ``cache_deps`` is scoped to *cache_dir* unless it names a root, marked
    ``complete`` unless it says otherwise, and a flat ``owned`` is filed under
    that root.  The report HTML is written too when *live*; without it the
    record describes a report that is gone.
    """
    deps = manifest.get("cache_deps")
    if isinstance(deps, dict):
        root = deps.setdefault("cache_root", cache_graph.cache_root_id(cache_dir))
        deps.setdefault("complete", True)
        owned = deps.get("owned")
        if isinstance(owned, dict) and not all(
            cache_graph.is_cache_root_id(k) for k in owned
        ):
            deps["owned"] = {root: owned}
    report = manifest.get("report")
    if not isinstance(report, str) or "/" not in report:
        manifest["report"] = report_rel(key)
    if live:
        html = cache_dir.parent / manifest["report"]
        html.parent.mkdir(parents=True, exist_ok=True)
        html.write_text("<html/>", encoding="utf-8")
    write_record(cache_dir.parent, key, manifest)


def test_enumerate_cache_dirs_classifies(tmp_path: Path) -> None:
    cache = tmp_path / ".cache"
    cache.mkdir()
    _mk_study_dir(cache, "name=Chang2019Bold5000-cdc33243", {"name=Pr+name=Sc-3-a": 2})
    _mk_study_dir(
        cache,
        "name=Chang2019Bold5000,query=subject_index--1-71105d08",
        {"name=Pr+name=Sc-3-b": 1},
    )
    (cache / "neuralset.extractors.Wav2Vec._extract,0").mkdir()
    (cache / "index").mkdir()  # e.g. left over by an older run
    (cache / "totally-opaque-1234").mkdir()

    by_name = {i.name: i for i in ts.enumerate_cache_dirs(cache)}
    assert by_name["name=Chang2019Bold5000-cdc33243"].kind == "study"
    assert by_name["name=Chang2019Bold5000-cdc33243"].study == "chang2019bold5000"
    assert by_name["name=Chang2019Bold5000-cdc33243"].query is None
    assert by_name["name=Chang2019Bold5000-cdc33243"].is_canonical

    subset = by_name["name=Chang2019Bold5000,query=subject_index--1-71105d08"]
    assert subset.kind == "study"
    assert subset.query is not None
    assert not subset.is_canonical

    assert by_name["neuralset.extractors.Wav2Vec._extract,0"].kind == "shared"
    assert by_name["index"].kind == "other", "unattributable: never judged"
    assert by_name["totally-opaque-1234"].kind == "other"
    msg = "measured recursively over the payload files"
    assert by_name["name=Chang2019Bold5000-cdc33243"].size() >= 2048, msg


def test_enumerate_cache_dirs_sizes_are_lazy(tmp_path: Path, monkeypatch) -> None:
    cache = tmp_path / ".cache"
    cache.mkdir()
    _mk_study_dir(cache, "name=Chang2019Bold5000-cdc33243", {"data": 4})
    (cache / "totally-opaque-1234").mkdir()

    calls: list[Path] = []
    real_dir_size = ts.dir_size

    def _tracking_dir_size(p: Path) -> int:
        calls.append(Path(p))
        return real_dir_size(p)

    monkeypatch.setattr(ts, "dir_size", _tracking_dir_size)

    infos = ts.enumerate_cache_dirs(cache)
    msg = "the dry-run report never renders shared, other or skipped sizes: no walk"
    assert calls == [], msg
    assert all(i.size_bytes is None for i in infos)
    study = next(i for i in infos if i.kind == "study")
    first = study.size()
    assert calls == [study.path], "reading a size walks exactly that entry"
    assert study.size() == first
    assert calls == [study.path], "memoised: no second walk"


def test_enumerate_subject_branches(tmp_path: Path) -> None:
    cache = tmp_path / ".cache"
    study_dir = cache / "name=Chang2019Bold5000-cdc33243"
    prepare = study_dir / "name=Prepare-7c74f81d"
    for name, uid in (
        ("x=1+name=Sc+name=Analysis,splitt-4-aaaa", _SCATTER_UID + "- name: Analysis\n"),
        ("x=1+name=Pr...7c74f81+over=subject,name=Sc-3-bbbb", _SCATTER_UID),
    ):
        _mkfile(prepare / name / "cache" / "data" / "subject-1.h5", size=1024)
        (prepare / name / "uid.yaml").write_text(uid, encoding="utf-8")
    (prepare / "uid.yaml").write_text("- name: Prepare\n", encoding="utf-8")
    (prepare / "cache").mkdir()
    names = {b.name for b in ts.enumerate_subject_branches(study_dir)}
    assert names == {
        "x=1+name=Sc+name=Analysis,splitt-4-aaaa",
        "x=1+name=Pr...7c74f81+over=subject,name=Sc-3-bbbb",
    }, "found by their uid.yaml, not their names: the upstream Prepare is no branch"


def test_collect_referenced_from_manifests(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = output_dir / ".cache"
    cache.mkdir()

    _write_manifest(
        cache,
        "chang2019bold5000",
        {
            "study": "Chang2019Bold5000",
            "figures": {
                "decoding": "../.cache/name=Chang2019Bold5000-cdc33243/decoding.svg"
            },
            "primary": "../.cache/name=Chang2019Bold5000-cdc33243/decoding.svg",
        },
        live=True,
    )
    _write_manifest(  # its report HTML is gone
        cache,
        "ghost",
        {
            "study": "Ghost",
            "figures": {"decoding": "../.cache/name=Ghost-9999/decoding.svg"},
        },
    )

    ref = ts.collect_referenced(output_dir, cache)
    assert ref.study_names == {"chang2019bold5000"}
    msg = "a report in its study folder: ../.cache resolves from the report's own dir"
    assert "name=Chang2019Bold5000-cdc33243" in ref.top_level_dirs, msg
    msg = "a record whose report is gone is ignored"
    assert "name=Ghost-9999" not in ref.top_level_dirs, msg


def test_collect_referenced_ignores_external_urls(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = output_dir / ".cache"
    cache.mkdir()
    _write_manifest(
        cache,
        "s",
        {
            "study": "S",
            "figures": {"x": "https://example.com/a.svg"},
            "primary": "https://example.com/a.svg",
        },
        live=True,
    )
    ref = ts.collect_referenced(output_dir, cache)
    assert ref.study_names == {"s"}
    assert ref.top_level_dirs == set()


def test_collect_referenced_reads_cache_deps(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = output_dir / ".cache"
    cache.mkdir()
    _write_manifest(
        cache,
        "chang",
        {
            "study": "Chang2019Bold5000",
            "figures": {},
            "cache_deps": {
                "top_level": [
                    "name=Chang2019Bold5000-cdc33243",
                    "mylab.studies.chang._load_timelines,0",
                ],
                "branches": [
                    "name=Chang2019Bold5000-cdc33243/name=Pr+name=Sc+name=Analysis-4-current",
                ],
            },
        },
        live=True,
    )
    ref = ts.collect_referenced(output_dir, cache)
    msg = "top_level graph entries feed the referenced dirs"
    assert "name=Chang2019Bold5000-cdc33243" in ref.top_level_dirs, msg
    assert "mylab.studies.chang._load_timelines,0" in ref.top_level_dirs, msg
    assert ref.branch_paths == {
        "name=Chang2019Bold5000-cdc33243/name=Pr+name=Sc+name=Analysis-4-current"
    }, "branches feed the keep-set"
    msg = "a listed branch marks its study dir graph-covered"
    assert ref.graph_covered_dirs == {"name=Chang2019Bold5000-cdc33243"}, msg
    msg = "a graph makes the study authoritative: judged without heuristics"
    assert ref.graph_studies == {"chang2019bold5000"}, msg


def _study_info(
    name: str, size: int = 1000, *, path: Path | None = None
) -> ts.CacheDirInfo:
    return ts.CacheDirInfo(
        name=name,
        path=path or Path("/tmp") / name,
        size_bytes=size,
        mtime=0.0,
        kind="study",
        study=ts.study_name_for(name),
        query=ts.query_suffix(name),
    )


def test_diff_unreferenced_study_is_not_owned() -> None:
    dirs = [_study_info("name=Orphan2020-abcd", size=5000)]
    report = ts.diff_cache(dirs, ts.ReferencedSet())
    assert [i.name for i in report.not_owned] == ["name=Orphan2020-abcd"]
    msg = "an unreferenced study dir may be another project's: never a candidate"
    assert report.candidate_bytes() == 0, msg
    assert report.referenced == []


def test_diff_referenced_study_is_kept() -> None:
    dirs = [_study_info("name=Kept2020-abcd")]
    ref = ts.ReferencedSet(study_names={"kept2020"})
    report = ts.diff_cache(dirs, ref)
    assert [i.name for i in report.referenced] == ["name=Kept2020-abcd"]
    assert report.not_owned == []


def test_diff_query_variant_with_canonical_needs_migration() -> None:
    canonical = _study_info("name=Chang2019Bold5000-cdc33243")
    subset = _study_info("name=Chang2019Bold5000,query=subject_index--1-71105d08")
    ref = ts.ReferencedSet(study_names={"chang2019bold5000"})
    report = ts.diff_cache([canonical, subset], ref)
    assert [i.name for i in report.referenced] == ["name=Chang2019Bold5000-cdc33243"]
    assert [i.name for i in report.needs_migration] == [
        "name=Chang2019Bold5000,query=subject_index--1-71105d08"
    ]


def test_diff_query_variant_without_canonical_is_kept() -> None:
    subset = _study_info("name=Mou2024ChineseEeg,query=subject_index--1-cbed7e3d")
    ref = ts.ReferencedSet(study_names={"mou2024chineseeeg"})
    report = ts.diff_cache([subset], ref)
    assert [i.name for i in report.referenced] == [
        "name=Mou2024ChineseEeg,query=subject_index--1-cbed7e3d"
    ], "a tier-subset folder without canonical sibling is the only copy"
    assert report.needs_migration == []


def test_diff_not_owned_includes_all_variants() -> None:
    canonical = _study_info("name=Gone2020-aaaa", size=100)
    subset = _study_info("name=Gone2020,query=subject_index--1-bbbb", size=200)
    report = ts.diff_cache([canonical, subset], ts.ReferencedSet())
    assert {i.name for i in report.not_owned} == {
        "name=Gone2020-aaaa",
        "name=Gone2020,query=subject_index--1-bbbb",
    }
    assert report.candidate_bytes() == 0


def test_diff_shared_and_other_buckets() -> None:
    shared = ts.CacheDirInfo(
        name="neuralset.extractors.Foo._x,0",
        path=Path("/tmp/shared"),
        size_bytes=999,
        mtime=0.0,
        kind="shared",
    )
    other = ts.CacheDirInfo(
        name="opaque", path=Path("/tmp/opaque"), size_bytes=5, mtime=0.0, kind="other"
    )
    report = ts.diff_cache([shared, other], ts.ReferencedSet())
    assert [i.name for i in report.shared_excluded] == ["neuralset.extractors.Foo._x,0"]
    assert {i.name for i in report.skipped} == {"opaque"}
    assert report.candidate_bytes() == 0


def test_diff_orphaned_branch_is_candidate(tmp_path: Path) -> None:
    cache = tmp_path / ".cache"
    cache.mkdir()
    study_dir = _mk_study_dir(
        cache,
        "name=Chang2019Bold5000-cdc33243",
        {
            "name=Pr+name=Sc+name=Analysis-4-current": 4,
            "name=Pr+name=Sc+name=Analysis-4-stale": 4,
        },
    )
    info = _study_info("name=Chang2019Bold5000-cdc33243", path=study_dir)
    ref = ts.ReferencedSet(  # the graph lists only the current branch
        study_names={"chang2019bold5000"},
        branch_paths={
            "name=Chang2019Bold5000-cdc33243/name=Pr+name=Sc+name=Analysis-4-current"
        },
        graph_covered_dirs={"name=Chang2019Bold5000-cdc33243"},
        graph_studies={"chang2019bold5000"},
    )

    owned = {
        "name=Chang2019Bold5000-cdc33243/name=Pr+name=Sc+name=Analysis-4-stale": _claim(4)
    }

    report = ts.diff_cache([info], ref, cache_dir=cache, owned_branches=owned)
    orphaned = {b.name for b in report.orphaned_branches}
    assert orphaned == {"name=Pr+name=Sc+name=Analysis-4-stale"}
    assert report.unowned_stale_branches == []
    assert report.candidate_bytes() > 0
    msg = "the referenced study folder itself is kept"
    assert [i.name for i in report.referenced] == ["name=Chang2019Bold5000-cdc33243"], msg


def test_diff_stale_branch_not_recorded_is_kept(tmp_path: Path) -> None:
    # e.g. another project's scatter branch in a shared study dir
    cache = tmp_path / ".cache"
    cache.mkdir()
    study_dir = _mk_study_dir(
        cache,
        "name=Chang2019Bold5000-cdc33243",
        {
            "name=Pr+name=Sc+name=Analysis-4-current": 4,
            "name=Pr+name=Sc+name=Analysis-4-foreign": 4,
        },
    )
    info = _study_info("name=Chang2019Bold5000-cdc33243", path=study_dir)
    current = "name=Chang2019Bold5000-cdc33243/name=Pr+name=Sc+name=Analysis-4-current"
    ref = ts.ReferencedSet(
        study_names={"chang2019bold5000"},
        branch_paths={current},
        graph_covered_dirs={"name=Chang2019Bold5000-cdc33243"},
        graph_studies={"chang2019bold5000"},
    )

    report = ts.diff_cache(
        [info], ref, cache_dir=cache, owned_branches={current: _claim(4)}
    )
    msg = "a stale branch neuralreport never recorded is only reported"
    assert report.orphaned_branches == [], msg
    assert {b.name for b in report.unowned_stale_branches} == {
        "name=Pr+name=Sc+name=Analysis-4-foreign"
    }
    assert report.candidate_bytes() == 0
    assert ts.plan_quarantine(report, cache) == []
    unrecorded = ts.diff_cache([info], ref, cache_dir=cache)
    assert unrecorded.orphaned_branches == [], "without a record nothing is owned"


def test_diff_graphless_study_leaves_branches_intact(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cache = tmp_path / ".cache"
    cache.mkdir()
    study_dir = _mk_study_dir(
        cache,
        "name=Chang2019Bold5000-cdc33243",
        {"name=Pr+name=Sc+name=Analysis-4-a": 4, "name=Pr+name=Sc+name=Analysis-4-b": 4},
    )
    info = _study_info("name=Chang2019Bold5000-cdc33243", path=study_dir)
    ref = ts.ReferencedSet(study_names={"chang2019bold5000"})  # no cache_deps graph
    with caplog.at_level("WARNING", logger="neuralreport.treeshake"):
        report = ts.diff_cache([info], ref, cache_dir=cache)
    assert report.orphaned_branches == [], "graphless: never branch-shaken"
    assert "No dependency graph for chang2019bold5000" in caplog.text


def test_diff_no_branch_shake_without_cache_dir(tmp_path: Path) -> None:
    cache = tmp_path / ".cache"
    cache.mkdir()
    study_dir = _mk_study_dir(
        cache, "name=X2020-aaaa", {"name=Pr+name=Sc+name=Analysis-4-a": 2}
    )
    info = _study_info("name=X2020-aaaa", path=study_dir)
    ref = ts.ReferencedSet(
        study_names={"x2020"},
        graph_covered_dirs={"name=X2020-aaaa"},
        graph_studies={"x2020"},
    )
    report = ts.diff_cache([info], ref)  # cache_dir defaults to None
    msg = "without cache_dir there is no cache-relative branch key, graph or not"
    assert report.orphaned_branches == [], msg


def test_run_treeshake_end_to_end(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = output_dir / ".cache"
    cache.mkdir()

    # referenced: a live report whose graph keeps only the current branch
    _mk_study_dir(
        cache,
        "name=Kept2020-aaaa",
        {
            "name=Pr+name=Sc+name=Analysis-4-current": 3,
            "name=Pr+name=Sc+name=Analysis-4-stale": 3,
            "name=Pr+name=Sc+name=Analysis-4-foreign": 3,
        },
    )
    _write_manifest(
        cache,
        "kept2020",
        {
            "study": "Kept2020",
            "figures": {"decoding": "../.cache/name=Kept2020-aaaa/decoding.svg"},
            "primary": "../.cache/name=Kept2020-aaaa/decoding.svg",
            "cache_deps": {
                "top_level": ["name=Kept2020-aaaa"],
                "branches": [
                    "name=Kept2020-aaaa/name=Pr+name=Sc+name=Analysis-4-current"
                ],
                # carried forward: current and stale are neuralreport's, foreign not
                "owned": {
                    "name=Kept2020-aaaa/name=Pr+name=Sc+name=Analysis-4-current": _rec(3),
                    "name=Kept2020-aaaa/name=Pr+name=Sc+name=Analysis-4-stale": _rec(3),
                },
            },
        },
        live=True,
    )
    _mk_study_dir(cache, "name=Orphan2020-bbbb", {"name=Pr+name=Sc+name=Analysis-4-b": 5})
    (cache / "neuralyze.chains.Thing,0").mkdir()  # shared

    report = ts.run_treeshake(output_dir, cache)
    assert {i.name for i in report.referenced} == {"name=Kept2020-aaaa"}
    msg = "no report anywhere: not owned, never a candidate"
    assert {i.name for i in report.not_owned} == {"name=Orphan2020-bbbb"}, msg
    assert {i.name for i in report.shared_excluded} == {"neuralyze.chains.Thing,0"}
    assert report.skipped == []
    msg = "records live beside the reports, never under the cache"
    assert not (cache / "index").exists(), msg
    assert {b.name for b in report.orphaned_branches} == {
        "name=Pr+name=Sc+name=Analysis-4-stale"
    }, "only the owned stale branch is a candidate"
    assert {b.name for b in report.unowned_stale_branches} == {
        "name=Pr+name=Sc+name=Analysis-4-foreign"
    }
    assert report.candidate_bytes() > 0
    msg = "one snapshot per key: nothing superseded"
    assert report.superseded_snapshots == [], msg
    moves = ts.plan_quarantine(report, cache)
    assert [(m.kind, m.src.name) for m in moves] == [
        ("orphaned_branch", "name=Pr+name=Sc+name=Analysis-4-stale")
    ], "--execute moves the owned stale branch and nothing else"


def _live_report(
    output_dir: Path,
    cache: Path,
    key: str,
    study: str,
    deps: dict,
    *,
    stamp: str = STAMP,
) -> None:
    """A live report (HTML + manifest) for *study* with dependency graph *deps*."""
    _write_manifest(
        cache,
        key,
        {"study": study, "report": report_rel(key, stamp), "cache_deps": deps},
        live=True,
    )


def test_deleted_report_owned_branches_stay_owned(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = output_dir / ".cache"
    study = "name=Kept2020-aaaa"
    current = f"{study}/name=Pr+name=Sc+name=Analysis-4-current"
    old = f"{study}/name=Pr+name=Sc+name=Analysis-4-old"
    _mk_study_dir(cache, study, {current.split("/")[1]: 2, old.split("/")[1]: 2})
    _live_report(
        output_dir,
        cache,
        "kept2020",
        "Kept2020",
        {"top_level": [study], "branches": [current], "owned": {}},
    )
    _write_manifest(  # the report that computed old is gone, its record remains
        cache,
        "kept2020_old",
        {
            "study": "Kept2020",
            "report": "kept2020_old_validation.html",
            "cache_deps": {
                "top_level": [study],
                "branches": [old],
                "owned": {old: _rec(2)},
            },
        },
    )
    report = ts.run_treeshake(output_dir, cache)
    msg = "a dead record's owned still counts: unreferenced, a candidate"
    assert [b.name for b in report.orphaned_branches] == [old.split("/")[1]], msg
    _live_report(
        output_dir,
        cache,
        "kept2020_b",
        "Kept2020",
        {"top_level": [study], "branches": [old], "owned": {}},
    )
    msg = "kept while a live report references it"
    assert ts.run_treeshake(output_dir, cache).orphaned_branches == [], msg


def test_owned_branches_under_unreferenced_study_dir(tmp_path: Path) -> None:
    # a study-level change leaves A's top-level dir unreferenced
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = output_dir / ".cache"
    old_study, new_study = "name=Old2020-aaaa", "name=Kept2020-bbbb"
    ours = f"{old_study}/name=Pr+name=Sc+name=Analysis-4-a"
    theirs = f"{old_study}/name=Pr+name=Sc+name=Analysis-4-x"
    current = f"{new_study}/name=Pr+name=Sc+name=Analysis-4-b"
    _mk_study_dir(cache, old_study, {ours.split("/")[1]: 2, theirs.split("/")[1]: 2})
    _mk_study_dir(cache, new_study, {current.split("/")[1]: 2})
    _live_report(  # the same slug, rerun with B: owned carries A forward
        output_dir,
        cache,
        "kept2020",
        "Kept2020",
        {
            "top_level": [new_study],
            "branches": [current],
            "owned": {ours: _rec(2), current: _rec(2)},
        },
    )
    report = ts.run_treeshake(output_dir, cache)
    assert {i.name for i in report.not_owned} == {old_study}, "the dir itself never"
    assert {i.name for i in report.referenced} == {new_study}
    msg = "its owned stale branch is proposed"
    assert [b.name for b in report.orphaned_branches] == [ours.split("/")[1]], msg
    moves = ts.plan_quarantine(report, cache)
    assert [m.src for m in moves] == [cache / ours]


def test_quarantine_prunes_owned_record(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = output_dir / ".cache"
    study = "name=Kept2020-aaaa"
    current = f"{study}/name=Pr+name=Sc+name=Analysis-4-current"
    stale = f"{study}/name=Pr+name=Sc+name=Analysis-4-stale"
    _mk_study_dir(cache, study, {current.split("/")[1]: 2, stale.split("/")[1]: 2})
    owned = {current: _rec(2), stale: _rec(2)}
    _live_report(
        output_dir,
        cache,
        "kept2020",
        "Kept2020",
        {"top_level": [study], "branches": [current], "owned": owned},
    )
    _write_manifest(cache, "other", {"cache_deps": {"owned": owned}})

    report = ts.run_treeshake(output_dir, cache)
    applied = ts.apply_quarantine(
        ts.plan_quarantine(report, cache),
        cache,
        output_dir=output_dir,
        quarantine_dir=cache / ts.DEFAULT_QUARANTINE_DIRNAME,
        writers_stopped=True,
    )
    assert [m.src for m in applied] == [cache / stale]
    for name in ("kept2020", "other"):
        record_path = _utils.record_path_for(output_dir / report_rel(name))
        record = json.loads(record_path.read_text("utf-8"))
        assert record["cache_deps"]["owned"] == {
            cache_graph.cache_root_id(cache): {current: _rec(2)}
        }, "dropped from every record listing it, everything else kept"
    assert cache_graph.read_owned_branches(output_dir, cache) == {current: _claim(2)}


def test_owned_record_merge_and_read(tmp_path: Path) -> None:
    cache = tmp_path / ".cache"  # records land in tmp_path, beside the reports
    root = cache_graph.cache_root_id(cache)
    a = "name=X2020-aaaa/name=Pr+name=Sc+name=Analysis-4-a"
    b = "name=X2020-aaaa/name=Pr+name=Sc+name=Analysis-4-b"
    msg = "no record: nothing owned"
    assert cache_graph.read_owned_branches(tmp_path, cache) == {}, msg
    other = {b: {".": ["s7"]}}
    previous = {
        "cache_deps": {
            "cache_root": root,
            "owned": {root: {a: {".": ["s1"]}}, OTHER_ROOT: other},
        }
    }
    computed = {a: {".": {"s2"}, "x=1-4-c": {"s1"}}, b: {".": {"s1"}}}
    assert cache_graph.merge_owned(previous, computed, root) == {
        root: {a: {".": ["s1", "s2"], "x=1-4-c": ["s1"]}, b: {".": ["s1"]}},
        OTHER_ROOT: other,
    }, "carried forward per step folder for this root, other roots' claims unchanged"
    assert cache_graph.merge_owned(previous, {a: {".": {"s3"}}}, OTHER_ROOT) == {
        root: {a: {".": ["s1"]}},
        OTHER_ROOT: {a: {".": ["s3"]}, b: {".": ["s7"]}},
    }, "a rerun against another cache files its items under that root"
    assert cache_graph.merge_owned(None, {}, root) == {}
    flat = {"cache_deps": {"owned": {a: {".": ["s1"]}}}}
    msg = "a flat owned without root keys is dropped: a fresh start"
    assert cache_graph.merge_owned(flat, {}, root) == {}, msg
    _write_manifest(
        cache,
        "live",
        {
            "report": "live/live_validation.html",
            "cache_deps": {"owned": {a: {".": ["s1"]}}},
        },
    )
    _write_manifest(
        cache,
        "dead",  # its report HTML no longer exists
        {
            "report": "gone/gone_validation.html",
            "cache_deps": {
                "owned": {
                    a: {".": ["s2"], "../x": ["s9"]},
                    b: {".": ["s1", 3]},
                    "top": {".": ["s9"]},
                    "/abs/x": {".": ["s9"]},
                }
            },
        },
    )
    _write_manifest(cache, "bad", {"cache_deps": {"owned": {b: ["s9"]}}})
    _write_manifest(
        cache,
        "elsewhere",
        {"cache_deps": {"cache_root": OTHER_ROOT, "owned": {b: {".": ["s9"]}}}},
    )
    torn = tmp_path / "torn" / "torn_validation.summary.json"
    torn.parent.mkdir()
    torn.write_text('{"cache_deps": {"ow', "utf-8")
    assert cache_graph.read_owned_branches(tmp_path, cache) == {
        a: {".": {"s1", "s2"}},
        b: {".": {"s1"}},
    }, (
        "the union of every record's claims for this root, a dead report's included; "
        "other roots and malformed entries skipped"
    )


def test_records_of_another_cache_root_are_ignored(tmp_path: Path) -> None:
    # an output dir reused with cache A, then treeshaken against cache B
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache_a, cache_b = tmp_path / "cache_a", tmp_path / "cache_b"
    study = "name=Kept2020-aaaa"
    current = f"{study}/name=Pr+name=Sc+name=Analysis-4-current"
    stale = f"{study}/name=Pr+name=Sc+name=Analysis-4-stale"
    for cache in (cache_a, cache_b):  # the same relative layout in both
        _mk_study_dir(cache, study, {current.split("/")[1]: 2, stale.split("/")[1]: 2})
    # built against cache A: owns stale there, references current
    report = output_dir / report_rel("kept2020")
    report.parent.mkdir()
    report.write_text("<html/>", encoding="utf8")
    root_a = cache_graph.cache_root_id(cache_a)
    write_record(
        output_dir,
        "kept2020",
        {
            "study": "Kept2020",
            "report": report_rel("kept2020"),
            "cache_deps": {
                "cache_root": root_a,
                "complete": True,
                "top_level": [study],
                "branches": [current],
                "owned": {root_a: {current: _rec(2), stale: _rec(2)}},
            },
        },
    )
    shake_a = ts.run_treeshake(output_dir, cache_a)
    assert [b.path for b in shake_a.orphaned_branches] == [cache_a / stale]
    shake_b = ts.run_treeshake(output_dir, cache_b)
    assert shake_b.orphaned_branches == []
    assert cache_graph.read_owned_branches(output_dir, cache_b) == {}
    msg = "nor are A's references applied to B"
    assert {i.name for i in shake_b.not_owned} == {study}, msg
    cache_graph.prune_owned_branches(output_dir, cache_b, [stale])
    owned_a = set(cache_graph.read_owned_branches(output_dir, cache_a))
    assert owned_a == {current, stale}, "pruning against B leaves A's claims"


def test_rerun_with_another_cache_keeps_the_first_caches_claims(tmp_path: Path) -> None:
    # built with cache A, the same slug rerun with cache B
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache_a, cache_b = tmp_path / "cache_a", tmp_path / "cache_b"
    study = "name=Kept2020-aaaa"
    branch = f"{study}/name=Pr+name=Sc+name=Analysis-4-x"
    for cache in (cache_a, cache_b):
        _mk_study_dir(cache, study, {branch.split("/")[1]: 2})
    report_path = output_dir / report_rel("kept2020")
    report_path.parent.mkdir()
    report_path.write_text("<html/>", encoding="utf8")
    record_path = _utils.record_path_for(report_path)
    prev: dict[str, tp.Any] | None = None
    for cache in (cache_a, cache_b):  # first run, then the rerun
        root = cache_graph.cache_root_id(cache)
        record: dict[str, tp.Any] = {
            "index": {"study": "Kept2020", "report": report_rel("kept2020")},
            "cache_deps": {
                "cache_root": root,
                "complete": True,
                "top_level": [study],
                "branches": [branch],
                "owned": {root: {branch: _claim(2)}},
            },
        }
        _carry_forward(record, prev, fresh_timings={"schema": 0}, disk_usage={})
        record_path.write_text(json.dumps(record), encoding="utf-8")
        prev = record
    assert prev is not None
    assert set(prev["cache_deps"]["owned"]) == {
        cache_graph.cache_root_id(cache_a),
        cache_graph.cache_root_id(cache_b),
    }, "A's claims stay in the record"

    shake_a = ts.run_treeshake(output_dir, cache_a)
    msg = "unreferenced for A, so reclaimable there"
    assert [b.path for b in shake_a.orphaned_branches] == [cache_a / branch], msg
    shake_b = ts.run_treeshake(output_dir, cache_b)
    msg = "referenced for B, A's claims ignored"
    assert shake_b.orphaned_branches == [], msg
    assert cache_graph.read_owned_branches(output_dir, cache_b) == {branch: _claim(2)}


def test_partial_graph_blocks_branch_judgement(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = output_dir / ".cache"
    study = "name=Kept2020-aaaa"
    live = f"{study}/name=Pr+name=Sc+name=Analysis-4-live"
    _mk_study_dir(cache, study, {live.split("/")[1]: 2})
    _write_manifest(  # another (dead) record of ours owns the branch
        cache,
        "kept2020_old",
        {"report": "gone_validation.html", "cache_deps": {"owned": {live: _rec(2)}}},
    )
    for complete in (False, None):  # flagged partial, or not marked complete
        deps = {"top_level": [study], "branches": [], "complete": complete}
        _live_report(output_dir, cache, "kept2020", "Kept2020", deps)
        report = ts.run_treeshake(output_dir, cache)
        msg = "a graph not known complete (e.g. a failed lookup) keeps its branches"
        assert report.orphaned_branches == [], msg
        assert ts.plan_quarantine(report, cache) == []
    _live_report(
        output_dir,
        cache,
        "kept2020",
        "Kept2020",
        {"top_level": [study], "branches": [], "complete": True},
    )
    orphaned = ts.run_treeshake(output_dir, cache).orphaned_branches
    msg = "complete and listing nothing there: the owned branch is proposed"
    assert [b.path for b in orphaned] == [cache / live], msg


def test_partial_graph_protects_the_whole_study(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = output_dir / ".cache"
    dir_a, dir_b = "name=Kept2020-aaaa", "name=Kept2020-bbbb"
    branch_b = f"{dir_b}/name=Pr+name=Sc+name=Analysis-4-b"
    _mk_study_dir(cache, dir_a, {})
    _mk_study_dir(cache, dir_b, {branch_b.split("/")[1]: 2})
    _write_manifest(
        cache,
        "kept2020_old",
        {"report": "gone_validation.html", "cache_deps": {"owned": {branch_b: _rec(2)}}},
    )
    deps = {"top_level": [dir_a], "branches": [], "complete": False}
    _live_report(output_dir, cache, "kept2020", "Kept2020", deps)
    report = ts.run_treeshake(output_dir, cache)
    msg = "an incomplete record on dir A may have missed branches under B"
    assert report.orphaned_branches == [], msg
    assert ts.plan_quarantine(report, cache) == []
    deps = {"top_level": [dir_a], "branches": [], "complete": True}
    _live_report(output_dir, cache, "kept2020", "Kept2020", deps)
    orphaned = ts.run_treeshake(output_dir, cache).orphaned_branches
    msg = "complete again: B's owned branch is proposed"
    assert [b.path for b in orphaned] == [cache / branch_b], msg


def test_non_hidden_cache_dir_is_never_scanned_for_records(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    cache = output_dir / "cache"
    stray = cache / "x_validation.summary.json"  # e.g. a file inside the cache
    stray.parent.mkdir(parents=True)
    stray.write_text(json.dumps({"cache_deps": {}}), encoding="utf-8")
    assert [p for p, _ in _utils.iter_report_records(output_dir)] == [stray]
    msg = "a non-hidden cache is skipped when passed as exclude, as every reader does"
    assert list(_utils.iter_report_records(output_dir, exclude=cache)) == [], msg
    assert ts.run_treeshake(output_dir, cache).skipped == []


def test_record_scan_never_follows_symlinks_out_of_the_output_dir(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "out"
    cache = output_dir / ".cache"
    outside = tmp_path / "elsewhere"
    root = cache_graph.cache_root_id(cache)
    branch = "name=X2020-aaaa/name=Pr+name=Sc-3-a"
    fields = {"report": "foo/foo_validation.html", "cache_deps": {}}
    inside = write_record(output_dir, "foo", fields)
    payload = {"cache_deps": {"cache_root": root, "owned": {root: {branch: _rec(1)}}}}
    (outside / "bar").mkdir(parents=True)
    target = outside / "bar" / "bar_validation.summary.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    (output_dir / "bar").symlink_to(outside / "bar")  # symlinked study dir
    (output_dir / "foo" / "baz_validation.summary.json").symlink_to(target)

    msg = "readers ignore symlinked records and study dirs pointing outside"
    assert [p for p, _ in _utils.iter_report_records(output_dir)] == [inside], msg
    assert cache_graph.read_owned_branches(output_dir, cache) == {}, msg
    before = target.read_text("utf-8")
    cache_graph.prune_owned_branches(output_dir, cache, [branch])
    msg = "pruning never rewrites a file outside the output dir"
    assert target.read_text("utf-8") == before, msg


def test_symlinked_owned_branch_escaping_the_cache_is_never_proposed(
    tmp_path: Path,
) -> None:
    # a crafted record owning a branch path that symlinks out of the cache
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = output_dir / ".cache"
    study = "name=Kept2020-aaaa"
    _mk_study_dir(cache, study, {})
    outside = _mk_study_dir(tmp_path / "elsewhere", study, {"real-branch": 2})
    branch = f"{study}/name=Pr+name=Sc-3-link"
    (cache / branch).symlink_to(outside / "real-branch")
    _write_manifest(
        cache,
        "crafted",
        {"report": "gone_validation.html", "cache_deps": {"owned": {branch: _rec(2)}}},
    )
    report = ts.run_treeshake(output_dir, cache)
    assert report.orphaned_branches == [] and report.unowned_stale_branches == []
    assert ts.plan_quarantine(report, cache) == []
    assert (outside / "real-branch").is_dir()


def _lock_record(output_dir: Path, cache: Path, branches: list[str]) -> Path:
    root = cache_graph.cache_root_id(cache)
    return write_record(
        output_dir,
        "foo",
        {
            "report": "foo/foo_validation.html",
            "cache_deps": {
                "cache_root": root,
                "owned": {root: {b: _rec(1) for b in branches}},
            },
        },
    )


def test_prune_skips_a_record_whose_lock_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # e.g. a share refusing the lock file
    output_dir, cache = tmp_path / "out", tmp_path / "out" / ".cache"
    a, b = "name=X2020-aaaa/x=1-3-a", "name=X2020-aaaa/x=1-3-b"
    path = _lock_record(output_dir, cache, [a, b])
    before = path.read_text("utf-8")

    def _refused(*_a: object) -> bool:
        raise PermissionError("share refuses creating files here")

    monkeypatch.setattr(_utils, "_try_create_lock", _refused)
    with caplog.at_level("WARNING"):
        cache_graph.prune_owned_branches(output_dir, cache, [a])
    msg = "left alone: its stale claim is harmless, the branch is already moved"
    assert path.read_text("utf-8") == before, msg
    assert "could not take its lock" in caplog.text


def test_prune_under_lock_is_quiet(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    output_dir, cache = tmp_path / "out", tmp_path / "out" / ".cache"
    a, b = "name=X2020-aaaa/x=1-3-a", "name=X2020-aaaa/x=1-3-b"
    path = _lock_record(output_dir, cache, [a, b])
    with caplog.at_level("WARNING"):
        cache_graph.prune_owned_branches(output_dir, cache, [a])
    record = json.loads(path.read_text("utf-8"))
    assert set(record["cache_deps"]["owned"][cache_graph.cache_root_id(cache)]) == {b}
    assert caplog.text == ""
    assert not (path.parent / f".{path.name}.lock").exists()


def test_record_lock_waits_for_another_process(tmp_path: Path) -> None:
    record = tmp_path / "foo_validation.summary.json"
    record.write_text("{}", encoding="utf-8")
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, time\n"
            "from neuralreport._utils import record_lock\n"
            "with record_lock(sys.argv[1]) as locked:\n"
            "    print('locked' if locked else 'failed', flush=True)\n"
            "    time.sleep(1.0)\n",
            str(record),
        ],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert holder.stdout is not None and holder.stdout.readline().strip() == "locked"
    started = time.monotonic()
    with _utils.record_lock(record) as locked:
        waited = time.monotonic() - started
        assert locked
    holder.wait(timeout=30)
    assert waited >= 0.5, "the second process waits for the holder's release"
    assert not (tmp_path / f".{record.name}.lock").exists()


def test_lock_held_past_timeout_skips_pruning_and_is_never_touched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    output_dir, cache = tmp_path / "out", tmp_path / "out" / ".cache"
    a, b = "name=X2020-aaaa/x=1-3-a", "name=X2020-aaaa/x=1-3-b"
    path = _lock_record(output_dir, cache, [a, b])
    before = path.read_text("utf-8")
    lock = path.parent / f".{path.name}.lock"
    lock.write_text("crashed-host 4242 0", encoding="utf-8")  # left by a crashed run
    old = time.time() - 3600
    os.utime(lock, (old, old))
    monkeypatch.setattr(_utils, "LOCK_TIMEOUT_S", 0.2)
    with caplog.at_level("WARNING"):
        cache_graph.prune_owned_branches(output_dir, cache, [a])
    assert path.read_text("utf-8") == before, "skipped"
    msg = "the warning names the lock file, its holder and age"
    assert str(lock) in caplog.text, msg
    assert "crashed-host" in caplog.text and "4242" in caplog.text, msg
    assert "remove it by hand" in caplog.text
    msg = "a lock held past the timeout is never broken, however old"
    assert lock.read_text("utf-8") == "crashed-host 4242 0", msg
    assert lock.stat().st_mtime == pytest.approx(old), msg


def test_quarantine_revalidates_each_branch_before_moving(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = output_dir / ".cache"
    study = "name=Kept2020-aaaa"
    current = f"{study}/name=Pr+name=Sc+name=Analysis-4-current"
    stale = f"{study}/name=Pr+name=Sc+name=Analysis-4-stale"
    _mk_study_dir(cache, study, {current.split("/")[1]: 2, stale.split("/")[1]: 2})
    _live_report(
        output_dir,
        cache,
        "kept2020",
        "Kept2020",
        {
            "top_level": [study],
            "branches": [current],
            "owned": {current: _rec(2), stale: _rec(2)},
        },
    )
    moves = ts.plan_quarantine(ts.run_treeshake(output_dir, cache), cache)
    assert [m.src for m in moves] == [cache / stale]
    # another writer adds an item to the stale branch after the plan
    with (cache / stale / "cache" / "host-2-info.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps({"#key": "foreign", "filename": "data/f.h5"}) + "\n")
    assert (
        ts.apply_quarantine(
            moves,
            cache,
            output_dir=output_dir,
            quarantine_dir=cache / ts.DEFAULT_QUARANTINE_DIRNAME,
            writers_stopped=True,
        )
        == []
    )
    assert (cache / stale).is_dir(), "an unclaimed item keeps the branch in place"


def test_quarantine_recheck_sees_a_new_canonical_sibling(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = output_dir / ".cache"
    subset = "name=Kept2020,query=subject_index--1-bbbb"
    stale = f"{subset}/name=Pr+name=Sc+name=Analysis-4-stale"
    _mk_study_dir(cache, subset, {stale.split("/")[1]: 2})
    _live_report(
        output_dir,
        cache,
        "kept2020",
        "Kept2020",
        {"top_level": [subset], "branches": [], "owned": {stale: _rec(2)}},
    )
    moves = ts.plan_quarantine(ts.run_treeshake(output_dir, cache), cache)
    assert [m.src for m in moves] == [cache / stale]
    _mk_study_dir(cache, "name=Kept2020-aaaa", {})  # the canonical sibling
    report = ts.run_treeshake(output_dir, cache)
    assert [item.name for item in report.needs_migration] == [subset]
    assert (
        ts.apply_quarantine(
            moves,
            cache,
            output_dir=output_dir,
            quarantine_dir=cache / ts.DEFAULT_QUARANTINE_DIRNAME,
            writers_stopped=True,
        )
        == []
    )
    assert (cache / stale).is_dir()


def test_quarantine_recheck_sees_a_new_graphless_report(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = output_dir / ".cache"
    study = "name=Kept2020-aaaa"
    stale = f"{study}/name=Pr+name=Sc+name=Analysis-4-stale"
    _mk_study_dir(cache, study, {stale.split("/")[1]: 2})
    _write_manifest(cache, "kept2020_old", {"cache_deps": {"owned": {stale: _rec(2)}}})
    moves = ts.plan_quarantine(ts.run_treeshake(output_dir, cache), cache)
    assert [m.src for m in moves] == [cache / stale]
    report = output_dir / report_rel("kept2020")
    report.parent.mkdir(exist_ok=True)
    report.write_text("<html/>", encoding="utf8")
    write_record(  # live, but no dependency graph at all
        output_dir,
        "kept2020",
        {"study": "Kept2020", "report": report_rel("kept2020")},
    )
    assert (
        ts.apply_quarantine(
            moves,
            cache,
            output_dir=output_dir,
            quarantine_dir=cache / ts.DEFAULT_QUARANTINE_DIRNAME,
            writers_stopped=True,
        )
        == []
    )
    msg = "a new live graphless report: its references are unknown"
    assert (cache / stale).is_dir(), msg


def test_quarantine_per_move_check_sees_changes_after_apply_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = output_dir / ".cache"
    study = "name=Kept2020-aaaa"
    current = f"{study}/name=Pr+name=Sc+name=Analysis-4-current"
    first = f"{study}/name=Pr+name=Sc+name=Analysis-4-a"
    second = f"{study}/name=Pr+name=Sc+name=Analysis-4-b"
    _mk_study_dir(cache, study, {b.split("/")[1]: 2 for b in (current, first, second)})
    _live_report(
        output_dir,
        cache,
        "kept2020",
        "Kept2020",
        {
            "top_level": [study],
            "branches": [current],
            "owned": {b: _rec(2) for b in (current, first, second)},
        },
    )
    moves = ts.plan_quarantine(ts.run_treeshake(output_dir, cache), cache)
    assert sorted(m.src.name for m in moves) == sorted(
        b.split("/")[1] for b in (first, second)
    )
    moves.sort(key=lambda m: m.src.name)  # ``first`` (…-a) moves first

    reads = {"owned": 0, "referenced": 0}
    real_owned, real_referenced = ts.read_owned_branches, ts.collect_referenced

    def _owned(output_dir: str | Path, cache_dir: str | Path) -> cache_graph.OwnedMap:
        reads["owned"] += 1
        return real_owned(output_dir, cache_dir)

    def _referenced(
        output_dir: str | Path, cache_dir: str | Path | None = None
    ) -> ts.ReferencedSet:
        reads["referenced"] += 1
        return real_referenced(output_dir, cache_dir)

    real_move = shutil.move

    def _move_then_race(src: str, dest: str):
        result = real_move(src, dest)
        # another writer adds an unclaimed item to second mid-apply
        with (cache / second / "cache" / "host-2-info.jsonl").open(
            "a", encoding="utf8"
        ) as f:
            f.write(json.dumps({"#key": "foreign", "filename": "data/f.h5"}) + "\n")
        return result

    monkeypatch.setattr(ts, "read_owned_branches", _owned)
    monkeypatch.setattr(ts, "collect_referenced", _referenced)
    monkeypatch.setattr(shutil, "move", _move_then_race)
    applied = ts.apply_quarantine(
        moves,
        cache,
        output_dir=output_dir,
        quarantine_dir=cache / ts.DEFAULT_QUARANTINE_DIRNAME,
        writers_stopped=True,
    )

    assert [m.src.name for m in applied] == [first.split("/")[1]]
    msg = "the target is re-checked right before its own move"
    assert (cache / second).is_dir(), msg
    assert reads == {"owned": 1, "referenced": 1}, "records read once per apply"


def test_unreadable_nested_step_makes_the_branch_unowned(tmp_path: Path) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root can list any folder")

    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = output_dir / ".cache"
    study = "name=Kept2020-aaaa"
    stale = f"{study}/name=Pr+name=Sc+name=Analysis-4-stale"
    _mk_study_dir(cache, study, {stale.split("/")[1]: 2})
    _write_manifest(
        cache,
        "kept2020_old",
        {"report": "gone_validation.html", "cache_deps": {"owned": {stale: _rec(2)}}},
    )
    assert cache_graph.is_owned_branch(cache / stale, _claim(2))
    hidden = cache / stale / "x=1+name=Analysis-4-theirs"
    (hidden / "cache").mkdir(parents=True)
    hidden.chmod(0)
    try:
        msg = "an unlistable nested folder may hold another writer's step"
        assert not cache_graph.is_owned_branch(cache / stale, _claim(2)), msg
        report = ts.run_treeshake(output_dir, cache)
        assert report.orphaned_branches == []
        assert ts.plan_quarantine(report, cache) == []
    finally:
        hidden.chmod(0o755)
    assert (cache / stale).is_dir()


def test_atomic_record_write_never_follows_planted_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_utils, "LOCK_TIMEOUT_S", 0.2)

    output_dir = tmp_path / "out"
    path = write_record(output_dir, "foo", {"report": "foo/foo_validation.html"})
    victim = tmp_path / "victim.txt"
    victim.write_text("untouched", encoding="utf-8")
    old_tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    old_tmp.symlink_to(victim)
    (path.parent / f".{path.name}.lock").symlink_to(victim)

    _utils.write_json_atomic(path, {"x": 1})
    assert json.loads(path.read_text("utf-8")) == {"x": 1}
    with _utils.record_lock(path) as locked:
        msg = "lock files are created with O_NOFOLLOW: a planted symlink is not taken"
        assert locked is False, msg
    msg = "pruning-style rewrites skip the record, never writing through the link"
    assert not _utils.rewrite_record(path, lambda data: data.update(y=2) is None), msg
    assert json.loads(path.read_text("utf-8")) == {"x": 1}
    assert victim.read_text("utf-8") == "untouched"
    msg = "temp files take an unpredictable name: the old one is never written"
    assert old_tmp.is_symlink(), msg
    assert not [
        p for p in path.parent.iterdir() if p.name.endswith(".tmp") and p != old_tmp
    ], "no temp file is left behind"


def test_record_fields_claim_only_written_branches(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = (output_dir / ".cache").resolve()
    scatter_like_chain(cache, coeff=3.0).run()  # another writer, earlier
    study_cls = type(
        "Chang2019Bold5000", (), {"neuro_types": classmethod(lambda cls: {"Fmri"})}
    )
    report_path = output_dir / "chang2019bold5000_validation.html"
    report_path.write_text("<html></html>", encoding="utf-8")

    with cache_graph.record_cache_usage(cache):
        scatter_like_chain(cache, coeff=3.0).run()  # cache hit: read only
        theirs = set(cache_graph.snapshot_dependencies(cache)["branches"])
        scatter_like_chain(cache, coeff=2.0).run()  # computed by this run
        ours = set(cache_graph.snapshot_dependencies(cache)["branches"]) - theirs
        deps = _index_record(study_cls, StudyValidation(), report_path, cache, None)[
            "cache_deps"
        ]

    assert len(theirs) == 1 and len(ours) == 1
    assert set(deps["branches"]) == ours | theirs
    (branch,) = ours
    keys = cache_graph.cache_entry_keys(cache / branch)
    assert (
        deps["cache_root"] == cache_graph.cache_root_id(cache)
        and deps["complete"] is True
    )
    assert cache_graph.is_cache_root_id(deps["cache_root"])
    msg = "opaque: the served record never publishes the cache path"
    assert str(cache) not in json.dumps(deps), msg
    assert keys and deps["owned"] == {
        cache_graph.cache_root_id(cache): {branch: {".": sorted(keys)}}
    }, "only the branch this run computed is claimed, not the one it read"
    assert not (cache / "index").exists()


def test_record_rewrite_carries_owned_forward(tmp_path: Path) -> None:
    # each run is its own snapshot: the predecessor is read as the runner does
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = (output_dir / ".cache").resolve()
    study_cls = type(
        "Chang2019Bold5000", (), {"neuro_types": classmethod(lambda cls: {"Fmri"})}
    )
    key = "chang2019bold5000"

    deps: list[dict] = []
    for coeff, stamp in ((2.0, "20260101T000000Z"), (3.0, "20260102T000000Z")):
        report_path = output_dir / report_rel(key, stamp)
        report_path.parent.mkdir(exist_ok=True)
        report_path.write_text("<html></html>", encoding="utf-8")
        record_path = _utils.record_path_for(report_path)
        with cache_graph.record_cache_usage(cache):
            scatter_like_chain(cache, coeff=coeff).run()
            record = _index_record(
                study_cls,
                StudyValidation(),
                report_path,
                cache,
                None,
                served_root=output_dir,
            )
        previous = latest_record(report_path.parent, key)
        prev = json.loads(previous.read_text("utf-8")) if previous is not None else None
        _carry_forward(record, prev, fresh_timings={"schema": 0}, disk_usage={})
        record_path.write_text(json.dumps(record), encoding="utf-8")
        deps.append(record["cache_deps"])
    (a_branch,) = deps[0]["branches"]
    (b_branch,) = deps[1]["branches"]
    assert a_branch != b_branch
    owned = set(deps[1]["owned"][cache_graph.cache_root_id(cache)])
    msg = "branches is this run's references only, owned carries A forward"
    assert owned == {a_branch, b_branch}, msg
    assert set(cache_graph.read_owned_branches(output_dir, cache)) == {a_branch, b_branch}
    shaken = ts.run_treeshake(output_dir, cache)
    assert [(s.key, s.stamp) for s in shaken.superseded_snapshots] == [
        (key, "20260101T000000Z")
    ], "only the newer snapshot is a live report"


def _owned_orphan_report(cache: Path) -> tuple[Path, ts.TreeShakeReport]:
    """A report whose one candidate is an owned stale branch; returns its path."""
    study_dir = _mk_study_dir(
        cache,
        "name=Chang2019Bold5000-cdc33243",
        {
            "name=Pr+name=Sc+name=Analysis-4-current": 2,
            "name=Pr+name=Sc+name=Analysis-4-stale": 2,
        },
    )
    info = _study_info("name=Chang2019Bold5000-cdc33243", path=study_dir)
    ref = ts.ReferencedSet(
        study_names={"chang2019bold5000"},
        branch_paths={
            "name=Chang2019Bold5000-cdc33243/name=Pr+name=Sc+name=Analysis-4-current"
        },
        graph_covered_dirs={"name=Chang2019Bold5000-cdc33243"},
        graph_studies={"chang2019bold5000"},
    )
    owned = {
        "name=Chang2019Bold5000-cdc33243/name=Pr+name=Sc+name=Analysis-4-stale": _claim(2)
    }
    report = ts.diff_cache([info], ref, cache_dir=cache, owned_branches=owned)
    assert len(report.orphaned_branches) == 1
    return study_dir / "name=Pr+name=Sc+name=Analysis-4-stale", report


def test_plan_quarantine_never_includes_not_owned(tmp_path: Path) -> None:
    cache = tmp_path / ".cache"
    cache.mkdir()
    study_dir = _mk_study_dir(cache, "name=Orphan2020-aaaa", {"name=Pr+name=Sc-3-a": 2})
    info = _study_info("name=Orphan2020-aaaa", path=study_dir)
    report = ts.diff_cache([info], ts.ReferencedSet(), cache_dir=cache)
    assert report.not_owned
    msg = "never moved whole, and nothing inside it is proposed without a record"
    assert ts.plan_quarantine(report, cache) == [], msg
    report = ts.diff_cache(
        [info],
        ts.ReferencedSet(),
        cache_dir=cache,
        owned_branches={"name=Orphan2020-aaaa/name=Pr+name=Sc-3-a": _claim(2)},
    )
    assert [m.src for m in ts.plan_quarantine(report, cache)] == [
        study_dir / "name=Pr+name=Sc-3-a"
    ], "a recorded branch inside it is proposed, only that branch"


def test_plan_quarantine_orphaned_branch_preserves_relpath(tmp_path: Path) -> None:
    cache = tmp_path / ".cache"
    cache.mkdir()
    branch_dir, report = _owned_orphan_report(cache)

    moves = ts.plan_quarantine(report, cache)
    assert len(moves) == 1
    move = moves[0]
    assert move.kind == "orphaned_branch"
    assert move.src == branch_dir
    assert move.dest == (
        cache
        / "_quarantined"
        / "name=Chang2019Bold5000-cdc33243"
        / "name=Pr+name=Sc+name=Analysis-4-stale"
    )


def test_plan_quarantine_excludes_referenced_and_needs_migration() -> None:
    canonical = _study_info("name=Chang2019Bold5000-cdc33243")
    subset = _study_info("name=Chang2019Bold5000,query=subject_index--1-71105d08")
    ref = ts.ReferencedSet(study_names={"chang2019bold5000"})
    report = ts.diff_cache([canonical, subset], ref)
    assert report.referenced and report.needs_migration
    moves = ts.plan_quarantine(report, Path("/tmp/.cache"))
    assert moves == []


def test_plan_quarantine_custom_quarantine_dir(tmp_path: Path) -> None:
    cache = tmp_path / ".cache"
    cache.mkdir()
    _branch_dir, report = _owned_orphan_report(cache)
    quarantine_dir = tmp_path / "elsewhere"
    moves = ts.plan_quarantine(report, cache, quarantine_dir)
    assert moves[0].dest == (
        quarantine_dir.resolve()
        / "name=Chang2019Bold5000-cdc33243"
        / "name=Pr+name=Sc+name=Analysis-4-stale"
    ), "resolved as cache_root: relative dirs and symlinked temp roots stay stable"


def test_quarantine_to_dict_is_json_serializable(tmp_path: Path) -> None:
    cache = tmp_path / ".cache"
    cache.mkdir()
    _branch_dir, report = _owned_orphan_report(cache)
    moves = ts.plan_quarantine(report, cache)

    payload = ts.quarantine_to_dict(moves)
    assert json.loads(json.dumps(payload)) == payload
    assert payload[0]["kind"] == "orphaned_branch"
    assert payload[0]["src"] == str(moves[0].src)
    assert payload[0]["dest"] == str(moves[0].dest)
    assert payload[0]["size_bytes"] == moves[0].size_bytes


def test_quarantine_refuses_mixed_plan_before_any_changes(tmp_path, monkeypatch):
    old, new = "20260101T000000Z", "20260102T000000Z"
    output, cache = _snapshot_study(tmp_path, (old, new))
    quarantine = cache / ts.DEFAULT_QUARANTINE_DIRNAME
    moves = ts.plan_quarantine(ts.run_treeshake(output, cache), cache)
    snapshots = [move for move in moves if move.kind == "superseded_snapshot"]
    assert snapshots and len(snapshots) < len(moves)
    pruned = []
    monkeypatch.setattr(ts, "prune_owned_branches", lambda *a: pruned.append(a))

    with pytest.raises(TypeError, match="cache_dir"):
        ts.apply_quarantine(moves, writers_stopped=True)
    with pytest.raises(PermissionError, match="--writers-stopped"):
        ts.apply_quarantine(moves, cache, output_dir=output, quarantine_dir=quarantine)
    assert all(move.src.exists() for move in moves)
    assert not quarantine.exists()
    assert pruned == []
    assert (
        ts.apply_quarantine(
            snapshots, cache, output_dir=output, quarantine_dir=quarantine
        )
        == snapshots
    )
    assert all(move.dest.is_file() for move in snapshots)
    assert all(move.src.is_dir() for move in moves if move not in snapshots)
    assert pruned == []


@pytest.fixture
def two_snapshots(tmp_path: Path) -> tuple[Path, Path]:
    return _snapshot_study(tmp_path, ("20260101T000000Z", "20260102T000000Z"))


def test_apply_quarantine_moves_files(
    tmp_path: Path, two_snapshots: tuple[Path, Path]
) -> None:
    output, cache = two_snapshots
    quarantine = tmp_path / "holding"
    moves = ts.plan_quarantine(ts.run_treeshake(output, cache), cache, quarantine)
    (branch,) = [move for move in moves if move.kind == "orphaned_branch"]

    assert ts.apply_quarantine(
        [branch],
        cache,
        output_dir=output,
        quarantine_dir=quarantine,
        writers_stopped=True,
    ) == [branch]
    assert not branch.src.exists()
    assert (branch.dest / "cache" / "data").is_dir()
    assert (output / report_rel("kept2020", "20260102T000000Z")).is_file()


def test_foreign_entry_in_owned_branch_is_not_proposed(tmp_path: Path) -> None:
    cache = tmp_path / ".cache"
    cache.mkdir()
    branch_dir, report = _owned_orphan_report(cache)
    with (branch_dir / "cache" / "host-2-info.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps({"#key": "foreign", "filename": "data/f.h5"}) + "\n")
    info = _study_info("name=Chang2019Bold5000-cdc33243", path=branch_dir.parent)
    ref = ts.ReferencedSet(
        study_names={"chang2019bold5000"},
        branch_paths={
            "name=Chang2019Bold5000-cdc33243/name=Pr+name=Sc+name=Analysis-4-current"
        },
        graph_covered_dirs={"name=Chang2019Bold5000-cdc33243"},
        graph_studies={"chang2019bold5000"},
    )
    owned = {f"name=Chang2019Bold5000-cdc33243/{branch_dir.name}": _claim(2)}
    again = ts.diff_cache([info], ref, cache_dir=cache, owned_branches=owned)
    msg = "another writer's entry in a recorded branch: no longer ours"
    assert again.orphaned_branches == [], msg
    assert [b.path for b in again.unowned_stale_branches] == [branch_dir]
    assert ts.plan_quarantine(again, cache) == []


def test_apply_quarantine_skips_missing_source(tmp_path: Path) -> None:
    cache = tmp_path / ".cache"
    cache.mkdir()

    ghost_move = ts.QuarantineMove(
        src=cache / "does-not-exist",
        dest=cache / "_quarantined" / "does-not-exist",
        kind="orphaned_branch",
        size_bytes=0,
    )
    applied = ts.apply_quarantine(
        [ghost_move],
        cache,
        output_dir=tmp_path,
        quarantine_dir=cache / ts.DEFAULT_QUARANTINE_DIRNAME,
        writers_stopped=True,
    )
    assert applied == []


def test_apply_quarantine_skips_existing_destination(
    two_snapshots: tuple[Path, Path],
) -> None:
    output, cache = two_snapshots
    quarantine = cache / ts.DEFAULT_QUARANTINE_DIRNAME
    moves = ts.plan_quarantine(ts.run_treeshake(output, cache), cache)
    (branch,) = [move for move in moves if move.kind == "orphaned_branch"]
    branch.dest.mkdir(parents=True)

    assert (
        ts.apply_quarantine(
            [branch],
            cache,
            output_dir=output,
            quarantine_dir=quarantine,
            writers_stopped=True,
        )
        == []
    )
    assert branch.src.is_dir()
    assert list(branch.dest.iterdir()) == []


def test_apply_quarantine_rejects_mismatched_destination_before_moves(
    tmp_path: Path, mocker, two_snapshots: tuple[Path, Path]
):
    output, cache = two_snapshots
    quarantine = tmp_path / "holding"
    moves = ts.plan_quarantine(ts.run_treeshake(output, cache), cache, quarantine)
    assert len(moves) > 1
    moves[-1].dest = tmp_path / "other-holding" / moves[-1].dest.name
    move_file = mocker.patch.object(shutil, "move")
    with pytest.raises(ValueError, match="Invalid quarantine destination"):
        ts.apply_quarantine(
            moves,
            cache,
            output_dir=output,
            quarantine_dir=quarantine,
            writers_stopped=True,
        )
    move_file.assert_not_called()
    assert not quarantine.exists()
    assert all(move.src.exists() for move in moves)


def _snapshot_study(tmp_path: Path, stamps: tuple[str, ...]) -> tuple[Path, Path]:
    """A study with one snapshot per stamp, each referencing its own branch."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    cache = output_dir / ".cache"
    study = "name=Kept2020-aaaa"
    _mk_study_dir(
        cache, study, {f"name=Pr+name=Sc+name=Analysis-4-{s}": 2 for s in stamps}
    )
    for stamp in stamps:
        branch = f"{study}/name=Pr+name=Sc+name=Analysis-4-{stamp}"
        _live_report(
            output_dir,
            cache,
            "kept2020",
            "Kept2020",
            {
                "top_level": [study],
                "branches": [branch],
                # every earlier claim carried forward, as the runner does
                "owned": {
                    f"{study}/name=Pr+name=Sc+name=Analysis-4-{s}": _rec(2)
                    for s in stamps[: stamps.index(stamp) + 1]
                },
            },
            stamp=stamp,
        )
    return output_dir, cache


def test_oversize_record_stops_quarantine_but_not_index(tmp_path, monkeypatch):
    old, new = "20260101T000000Z", "20260102T000000Z"
    output, cache = _snapshot_study(tmp_path, (old, new))
    quarantine = cache / ts.DEFAULT_QUARANTINE_DIRNAME
    moves = ts.plan_quarantine(ts.run_treeshake(output, cache), cache)
    assert moves
    record = _utils.record_path_for(output / report_rel("kept2020", new))
    monkeypatch.setattr(_utils, "_MAX_REPORT_RECORD_BYTES", 16_384)
    record.write_bytes(record.read_bytes() + b" " * 16_384)

    assert [s.stamp for s in ts.split_snapshots(output, cache)[0]] == [old]
    with pytest.raises(_utils.ReportRecordError, match="metadata inspection budget"):
        ts.run_treeshake(output, cache)
    with pytest.raises(_utils.ReportRecordError, match="metadata inspection budget"):
        ts.apply_quarantine(
            moves,
            cache,
            output_dir=output,
            quarantine_dir=quarantine,
            writers_stopped=True,
        )
    assert all(move.src.exists() for move in moves)
    assert not quarantine.exists()


def test_treeshake_cli_requires_offline_acknowledgment(tmp_path, capsys):
    old, new = "20260101T000000Z", "20260102T000000Z"
    output, cache = _snapshot_study(tmp_path, (old, new))
    args = ["treeshake", "--output-dir", str(output), "--cache-dir", str(cache), "--json"]
    cli.main(args)
    dry = json.loads(capsys.readouterr().out)
    assert "quarantined" not in dry
    assert dry["orphaned_branches"]
    with pytest.raises(SystemExit, match="--writers-stopped"):
        cli.main([*args, "--execute"])
    assert not (cache / "_quarantined").exists()
    cli.main([*args, "--execute", "--writers-stopped"])
    applied = json.loads(capsys.readouterr().out)["quarantined"]
    assert {m["kind"] for m in applied} == {"orphaned_branch", "superseded_snapshot"}
    assert (output / report_rel("kept2020", new)).is_file()


def test_superseded_snapshot_is_a_candidate_with_its_cache(tmp_path: Path) -> None:
    old, new = "20260101T000000Z", "20260102T000000Z"
    output_dir, cache = _snapshot_study(tmp_path, (old, new))

    report = ts.run_treeshake(output_dir, cache)
    msg = "only the newest snapshot is live"
    assert [(s.key, s.stamp) for s in report.superseded_snapshots] == [
        ("kept2020", old)
    ], msg
    (superseded,) = report.superseded_snapshots
    assert sorted(f.name for f in superseded.files) == sorted(
        [
            f"kept2020_{old}_validation.html",
            f"kept2020_{old}_validation.summary.json",
        ]
    ), "its HTML and the record beside it, nothing else"
    assert superseded.size_bytes > 0
    assert [b.name for b in report.orphaned_branches] == [
        f"name=Pr+name=Sc+name=Analysis-4-{old}"
    ], "the branch only that snapshot used falls out of the referenced set"
    assert report.candidate_bytes() > sum(b.size_bytes for b in report.orphaned_branches)


def test_quarantine_moves_a_superseded_snapshot_under_reports(tmp_path: Path) -> None:
    old, new = "20260101T000000Z", "20260102T000000Z"
    output_dir, cache = _snapshot_study(tmp_path, (old, new))
    report = ts.run_treeshake(output_dir, cache)

    applied = ts.apply_quarantine(
        ts.plan_quarantine(report, cache),
        cache,
        output_dir=output_dir,
        quarantine_dir=cache / ts.DEFAULT_QUARANTINE_DIRNAME,
        writers_stopped=True,
    )
    kinds = {m.kind for m in applied}
    assert kinds == {"orphaned_branch", "superseded_snapshot"}
    reports_root = cache / "_quarantined" / "_reports"
    assert (reports_root / "kept2020" / f"kept2020_{old}_validation.html").is_file()
    assert (
        reports_root / "kept2020" / f"kept2020_{old}_validation.summary.json"
    ).is_file()
    assert (output_dir / report_rel("kept2020", new)).is_file(), "the live one stays"
    assert ts.run_treeshake(output_dir, cache).superseded_snapshots == []


def test_quarantine_recheck_keeps_a_resurrected_latest_snapshot(tmp_path: Path) -> None:
    old, new = "20260101T000000Z", "20260102T000000Z"
    output_dir, cache = _snapshot_study(tmp_path, (old, new))
    moves = [
        m
        for m in ts.plan_quarantine(ts.run_treeshake(output_dir, cache), cache)
        if m.kind == "superseded_snapshot"
    ]
    assert moves
    (output_dir / report_rel("kept2020", new)).unlink()  # between plan and execute
    assert (
        ts.apply_quarantine(
            moves,
            cache,
            output_dir=output_dir,
            quarantine_dir=cache / ts.DEFAULT_QUARANTINE_DIRNAME,
            writers_stopped=True,
        )
        == []
    )
    msg = "the older snapshot is the live report again"
    assert (output_dir / report_rel("kept2020", old)).is_file(), msg


def test_quarantine_dir_is_never_a_future_candidate(tmp_path: Path) -> None:
    cache = tmp_path / ".cache"
    cache.mkdir()
    (cache / "_quarantined").mkdir()
    infos = ts.enumerate_cache_dirs(cache)
    by_name = {i.name: i for i in infos}
    msg = "no name= or study= shape: repeated --execute runs never recurse into it"
    assert by_name["_quarantined"].kind == "other", msg


def test_top_level_dir_for_url_maps_the_virtual_cache_prefix(tmp_path: Path) -> None:
    out, cache = tmp_path / "out", tmp_path / "cache"
    (out / "foo").mkdir(parents=True)
    (cache / "fig=Foo-1").mkdir(parents=True)
    url = "../_cache/fig=Foo-1/data/a.svg"
    assert (
        ts._top_level_dir_for_url(url, out / "foo", cache.resolve(), out) == "fig=Foo-1"
    )
    assert (
        ts._top_level_dir_for_url("../elsewhere/a.svg", out / "foo", cache, out) is None
    )
