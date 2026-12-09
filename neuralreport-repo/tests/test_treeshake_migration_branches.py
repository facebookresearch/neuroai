# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import sqlite3
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from exca import cachedict
from test_treeshake import _mk_study_dir, _rec, _write_manifest

from neuralreport import _output, cache_graph
from neuralreport import treeshake as ts

_INFLIGHT_TABLE = "CREATE TABLE inflight (item_uid TEXT PRIMARY KEY, token TEXT NOT NULL, liveness TEXT NOT NULL, claimed_at REAL NOT NULL)"


@pytest.fixture
def owned_branch(tmp_path, request):
    output = tmp_path / "reports"
    output.mkdir()
    cache = output / ".cache"
    parent = getattr(request, "param", "name=Example2020-old")
    branch = parent + "/name=ScatterDataset-stale"
    current = "name=Example2020-current"
    _mk_study_dir(cache, current, {"name=ScatterDataset-current": 1})
    _mk_study_dir(
        cache, parent, {"name=ScatterDataset-stale": 1, "name=ScatterDataset-unique": 1}
    )
    _write_manifest(
        cache,
        "example2020",
        {
            "study": "Example2020",
            "cache_deps": {
                "top_level": [current],
                "branches": [current + "/name=ScatterDataset-current"],
                "owned": {branch: _rec(1)},
            },
        },
        live=True,
    )
    return output, cache, cache / branch, parent


@pytest.mark.parametrize(
    "owned_branch",
    [
        "name=Example2020,query=subject_index--3-old",
        "query=subject_index--3,name=Example2020-old",
    ],
    indirect=True,
)
def test_migration_parents_are_excluded_without_claim_coordination(
    owned_branch, monkeypatch
):
    output, cache, branch, parent = owned_branch
    enumeration = mock.Mock(wraps=ts.enumerate_subject_branches)
    monkeypatch.setattr(ts, "enumerate_subject_branches", enumeration)
    report = ts.run_treeshake(output, cache)
    assert [item.name for item in report.needs_migration] == [parent]
    assert report.orphaned_branches == []
    assert cache / parent not in [call.args[0] for call in enumeration.call_args_list]
    assert ts.plan_quarantine(report, cache) == []
    report_html = next((output / "example2020").glob("*.html"))
    report_html.unlink()
    assert branch.relative_to(cache).as_posix() in cache_graph.read_owned_branches(
        output, cache
    )
    report = ts.run_treeshake(output, cache)
    assert report.orphaned_branches == []
    assert ts.plan_quarantine(report, cache) == []
    stale = ts.QuarantineMove(
        branch, cache / "_quarantined" / parent / branch.name, "orphaned_branch", 0
    )
    assert (
        ts.apply_quarantine(
            [stale],
            cache,
            output_dir=output,
            quarantine_dir=cache / ts.DEFAULT_QUARANTINE_DIRNAME,
            writers_stopped=True,
        )
        == []
    )
    assert branch.is_dir() and not stale.dest.exists()


@pytest.mark.parametrize(
    "problem",
    [
        "foreign-item",
        "graphless",
        "malformed-ownership",
        "partial",
        "referenced",
        "wrong-root",
    ],
)
def test_owned_orphan_keeps_all_existing_safety_gates(owned_branch, problem):
    output, cache, branch, _parent = owned_branch
    record_path = next((output / "example2020").glob("*.summary.json"))
    record = json.loads(record_path.read_text("utf8"))
    if problem == "foreign-item":
        (branch / "cache" / "foreign-info.jsonl").write_text(
            json.dumps({"#key": "other", "filename": "other.h5"}) + "\n", "utf8"
        )
    elif problem == "graphless":
        record["cache_deps"].pop("top_level")
        record["cache_deps"].pop("branches")
    elif problem == "malformed-ownership":
        record["cache_deps"]["owned"] = {
            cache_graph.cache_root_id(cache): {
                branch.relative_to(cache).as_posix(): ["invalid"]
            }
        }
    elif problem == "partial":
        record["cache_deps"]["complete"] = False
    elif problem == "referenced":
        record["cache_deps"]["branches"].append(branch.relative_to(cache).as_posix())
    else:
        record["cache_deps"]["owned"] = {
            "fedcba9876543210": {branch.relative_to(cache).as_posix(): _rec(1)}
        }
    record_path.write_text(json.dumps(record), "utf8")
    assert ts.run_treeshake(output, cache).orphaned_branches == []


@pytest.mark.parametrize(
    "state,late",
    [(state, False) for state in ("corrupt", "journal", "row", "schema", "shm", "wal")]
    + [("row", True)],
)
def test_inflight_or_unreadable_registry_blocks_owned_orphan(owned_branch, state, late):
    output, cache, branch, _parent = owned_branch
    moves = ts.plan_quarantine(ts.run_treeshake(output, cache), cache) if late else []
    registry = branch / "inflight.db"
    if state == "corrupt":
        registry.write_bytes(b"invalid registry")
    else:
        with sqlite3.connect(registry) as conn:
            conn.execute(_INFLIGHT_TABLE)
            if state == "schema":
                conn.execute("DROP TABLE inflight")
                conn.execute("CREATE TABLE inflight (item_uid TEXT)")
            elif state == "row":
                conn.execute("INSERT INTO inflight VALUES ('claimed', 'token', '{}', 0)")
        if state in {"journal", "shm", "wal"}:
            registry.with_name("inflight.db-" + state).write_bytes(b"pending journal")
    original = registry.read_bytes()
    if late:
        assert len(moves) == 1
        assert (
            ts.apply_quarantine(
                moves,
                cache,
                output_dir=output,
                quarantine_dir=cache / ts.DEFAULT_QUARANTINE_DIRNAME,
                writers_stopped=True,
            )
            == []
        )
    else:
        assert ts.run_treeshake(output, cache).orphaned_branches == []
    assert registry.read_bytes() == original
    assert branch.is_dir()


def test_registry_presence_and_reads_are_fail_closed(owned_branch, monkeypatch):
    output, cache, branch, _parent = owned_branch
    registry = branch / "inflight.db"
    assert [item.path for item in ts.run_treeshake(output, cache).orphaned_branches] == [
        branch
    ]
    assert not registry.exists()
    with sqlite3.connect(registry) as conn:
        conn.execute(_INFLIGHT_TABLE)
    before = {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in branch.iterdir()
        if path.is_file()
    }
    assert [item.path for item in ts.run_treeshake(output, cache).orphaned_branches] == [
        branch
    ]
    read = _output.read_bytes_at

    def unreadable(fd, name, **kwargs):
        if name == "inflight.db":
            raise PermissionError("Synthetic unreadable registry")
        return read(fd, name, **kwargs)

    monkeypatch.setattr(_output, "read_bytes_at", unreadable)
    assert ts.run_treeshake(output, cache).orphaned_branches == []
    assert before == {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in branch.iterdir()
        if path.is_file()
    }


@pytest.mark.parametrize("late", [False, True])
def test_inflight_nested_step_is_not_hidden_by_missing_cache(owned_branch, late):
    output, cache, branch, _parent = owned_branch
    moves = ts.plan_quarantine(ts.run_treeshake(output, cache), cache) if late else []
    nested = branch / "name=NestedStep"
    nested.mkdir()
    with sqlite3.connect(nested / "inflight.db") as conn:
        conn.execute(_INFLIGHT_TABLE)
        conn.execute("INSERT INTO inflight VALUES ('work', 'token', '{}', 0)")
    assert not (nested / "cache").exists()
    if late:
        assert (
            ts.apply_quarantine(
                moves,
                cache,
                output_dir=output,
                quarantine_dir=cache / ts.DEFAULT_QUARANTINE_DIRNAME,
                writers_stopped=True,
            )
            == []
        )
    else:
        assert ts.run_treeshake(output, cache).orphaned_branches == []


@pytest.mark.parametrize(
    "target,late",
    [(target, False) for target in ("branch", "cache", "index", "registry", "uid")]
    + [("cache", True), ("registry", True), ("uid", True)],
)
def test_owned_orphan_never_follows_planted_links(owned_branch, target, late):
    output, cache, branch, _parent = owned_branch
    moves = ts.plan_quarantine(ts.run_treeshake(output, cache), cache) if late else []
    path = {
        "branch": branch,
        "cache": branch / "cache",
        "index": branch / "cache" / "host-1-info.jsonl",
        "registry": branch / "inflight.db",
        "uid": branch / "uid.yaml",
    }[target]
    if target == "registry":
        with sqlite3.connect(path) as conn:
            conn.execute(_INFLIGHT_TABLE)
    saved = path.with_name(path.name + ".saved")
    path.rename(saved)
    path.symlink_to(saved, target_is_directory=saved.is_dir())
    if late:
        assert (
            ts.apply_quarantine(
                moves,
                cache,
                output_dir=output,
                quarantine_dir=cache / ts.DEFAULT_QUARANTINE_DIRNAME,
                writers_stopped=True,
            )
            == []
        )
    else:
        assert ts.run_treeshake(output, cache).orphaned_branches == []
    assert path.is_symlink()


@pytest.mark.parametrize(
    "kind,late",
    [(kind, False) for kind in ("escape", "file-link", "parent-link")]
    + [("parent-link", True)],
)
def test_indexed_nested_payload_paths_are_contained_and_unlinked(
    owned_branch, late, kind
):
    output, cache, branch, _parent = owned_branch
    moves = ts.plan_quarantine(ts.run_treeshake(output, cache), cache) if late else []
    payload = branch / "cache" / "data" / "subject-1-hash.h5"
    if kind == "escape":
        index = branch / "cache" / "host-1-info.jsonl"
        index.write_text(
            json.dumps({"#key": "subject-1", "filename": "../../../../outside"}) + "\n",
            "utf8",
        )
    else:
        if kind == "parent-link":
            nested = payload.parent / "nested"
            nested.mkdir()
            payload.rename(nested / payload.name)
            (branch / "cache" / "host-1-info.jsonl").write_text(
                json.dumps(
                    {
                        "#key": "subject-1",
                        "#type": "Auto",
                        "content": {
                            "resource": {
                                "#type": "Pickle",
                                "filename": "data/nested/" + payload.name,
                            }
                        },
                    }
                )
                + "\n",
                "utf8",
            )
            path = nested
        else:
            path = payload
        saved = path.with_name(path.name + ".saved")
        path.rename(saved)
        path.symlink_to(saved, target_is_directory=saved.is_dir())
    if late:
        assert (
            ts.apply_quarantine(
                moves,
                cache,
                output_dir=output,
                quarantine_dir=cache / ts.DEFAULT_QUARANTINE_DIRNAME,
                writers_stopped=True,
            )
            == []
        )
    else:
        assert ts.run_treeshake(output, cache).orphaned_branches == []
    assert branch.is_dir()


@pytest.mark.parametrize(
    "filename", ["", "../outside", "/outside", "data/\u0000bad", None, 42]
)
def test_invalid_indexed_filename_is_not_probed_or_reclaimed(
    owned_branch, filename, monkeypatch
):
    output, cache, branch, _parent = owned_branch
    index = branch / "cache" / "host-1-info.jsonl"
    index.write_text(
        json.dumps({"#key": "subject-1", "filename": filename}) + "\n", "utf8"
    )
    read = mock.Mock(wraps=_output.read_bytes_at)
    monkeypatch.setattr(_output, "read_bytes_at", read)
    assert ts.run_treeshake(output, cache).orphaned_branches == []
    assert all(call.args[1] != "outside" for call in read.call_args_list)


@pytest.mark.parametrize("directory", [False, True])
def test_indexed_file_or_directory_paths_are_checked_without_payload_reads(
    owned_branch, directory, monkeypatch
):
    output, cache, branch, _parent = owned_branch
    filename = "data/export" if directory else "data/subject-1-hash.h5"
    if directory:
        (branch / "cache" / filename).mkdir()
        (branch / "cache" / filename / "raw.html").write_text("no payload reads", "utf8")
    index = branch / "cache" / "host-1-info.jsonl"
    index.write_text(
        " malformed deleted tombstone\n\n"
        + json.dumps(
            {
                "#key": "subject-1",
                "#type": "Auto",
                "content": {
                    "resource": {
                        "#type": "MneRawBrainVision" if directory else "Pickle",
                        "filename": filename,
                    }
                },
            }
        )
        + "\n",
        "utf8",
    )
    read = mock.Mock(wraps=_output.read_bytes_at)
    monkeypatch.setattr(_output, "read_bytes_at", read)
    assert [item.path for item in ts.run_treeshake(output, cache).orphaned_branches] == [
        branch
    ]
    assert all(
        not call.args[1].endswith((".h5", ".html")) for call in read.call_args_list
    )


@pytest.mark.parametrize("cache_type", ["Json", "Auto"])
def test_inline_json_filenames_are_data_not_payload_paths(tmp_path, cache_type):
    branch = tmp_path / "branch"
    cache = cachedict.CacheDict(folder=branch / "cache", cache_type=cache_type)
    value = {"filename": "logical-name.csv", "nested": {"filename": "../logical-only"}}
    with cache.write():
        cache["item"] = value
    before = {
        p.relative_to(branch): p.read_bytes() for p in branch.rglob("*") if p.is_file()
    }
    assert ts._branch_is_idle(branch)
    assert before == {
        p.relative_to(branch): p.read_bytes() for p in branch.rglob("*") if p.is_file()
    }


@pytest.mark.parametrize(
    "handler,problem", [("Auto", "escape"), ("AutoPickle", "unknown")]
)
def test_auto_json_transport_keeps_nested_payload_checks(owned_branch, handler, problem):
    output, cache, branch, _parent = owned_branch
    payload = {"#type": "Pickle", "filename": "data/subject-1-hash.h5"}
    record = {
        "#key": "subject-1",
        "#type": handler,
        "content": {
            "#type": "Json",
            "content": {
                "resource": payload,
                "literal": {"#type": "Json", "content": {"filename": "logical-name.csv"}},
            },
        },
    }
    index = branch / "cache/host-1-info.jsonl"
    index.write_text(json.dumps(record) + "\n", "utf8")
    assert [item.path for item in ts.run_treeshake(output, cache).orphaned_branches] == [
        branch
    ]
    if problem == "escape":
        payload["filename"] = "../outside.pkl"
    else:
        payload["#type"] = "UnknownHandler"
    index.write_text(json.dumps(record) + "\n", "utf8")
    assert ts.run_treeshake(output, cache).orphaned_branches == []


@pytest.mark.parametrize(
    "problem",
    [
        "escape",
        "missing",
        "file-link",
        "parent-link",
        "range",
        "truncated",
        "nonfinite",
        "non-json-file",
    ],
)
def test_file_backed_auto_metadata_paths_are_safe(owned_branch, monkeypatch, problem):
    output, cache, branch, _parent = owned_branch
    folder = branch / "cache"
    with cachedict.DumpContext(folder) as ctx:
        entry = ctx.dump_entry(
            "subject-1",
            {
                "array": np.array([1.0]),
                "padding": "x" * 600,
                "literal": {"filename": "logical-name.csv"},
            },
            cache_type="Auto",
        )
    info = entry["content"]
    transport = info["content"]
    assert (
        info["#type"] == "Auto"
        and transport["#type"] == "Json"
        and "content" not in transport
    )
    blob = folder / transport["filename"]
    raw = blob.read_bytes()[
        transport["offset"] : transport["offset"] + transport["length"]
    ]
    data = json.loads(raw)
    prefix = b"not-json-prefix"
    blob.write_bytes(prefix + raw + b"not-json-neighbor")
    transport["offset"] = len(prefix)
    index = folder / entry["jsonl"]
    index.write_text(json.dumps(info) + "\n", "utf8")
    read = _output.read_bytes_at
    reads = []

    def metadata_only(fd, name, **kwargs):
        assert not name.endswith((".h5", ".data", ".pkl"))
        reads.append(name)
        return read(fd, name, **kwargs)

    monkeypatch.setattr(_output, "read_bytes_at", metadata_only)
    assert [item.path for item in ts.run_treeshake(output, cache).orphaned_branches] == [
        branch
    ]
    reads.clear()
    payload = data["array"]
    if problem == "escape":
        payload["filename"] = "../../../outside"
    elif problem == "missing":
        payload["filename"] = "data/missing.data"
    elif problem in {"file-link", "parent-link"}:
        path = folder / payload["filename"]
        if problem == "parent-link":
            nested = folder / "payload/linked"
            nested.mkdir(parents=True)
            path.rename(nested / "raw.data")
            payload["filename"] = "payload/linked/raw.data"
            path = nested
        saved = path.with_name(path.name + ".saved")
        path.rename(saved)
        path.symlink_to(saved, target_is_directory=saved.is_dir())
    elif problem == "range":
        transport["offset"] = True
    elif problem == "truncated":
        transport["length"] = blob.stat().st_size + 1
    elif problem == "nonfinite":
        data = {"invalid": float("nan")}
    else:
        transport["filename"] = "data/subject-1-hash.h5"
        transport["offset"], transport["length"] = 0, 1
    if problem not in {"range", "truncated", "non-json-file"}:
        raw = json.dumps(data).encode("utf8")
        blob.write_bytes(prefix + raw + b"not-json-neighbor")
        transport["length"] = len(raw)
    index.write_text(json.dumps(info) + "\n", "utf8")
    assert ts.run_treeshake(output, cache).orphaned_branches == []
    if problem in {"range", "non-json-file"}:
        assert blob.name not in reads
    if problem == "truncated":
        transport["length"] = len(raw)
        index.write_text(json.dumps(info) + "\n", "utf8")
        monkeypatch.setattr(_output.os, "pread", lambda *args: b"{}")
        assert ts.run_treeshake(output, cache).orphaned_branches == []
        reads.clear()
        transport["length"] = 8 * 1024 * 1024 + 1
        index.write_text(json.dumps(info) + "\n", "utf8")
        assert ts.run_treeshake(output, cache).orphaned_branches == []
        assert blob.name not in reads


def test_nested_auto_transport_is_not_treated_as_plain_json(owned_branch):
    output, cache, branch, _parent = owned_branch
    record = {
        "#key": "subject-1",
        "#type": "Auto",
        "content": {
            "#type": "Auto",
            "content": {
                "resource": {
                    "#type": "Json",
                    "content": {
                        "#type": "Pickle",
                        "filename": "../outside.pkl",
                    },
                },
            },
        },
    }
    (branch / "cache/host-1-info.jsonl").write_text(json.dumps(record) + "\n", "utf8")
    assert ts.run_treeshake(output, cache).orphaned_branches == []


@pytest.mark.parametrize("kind", ["view", "unrelated-page-corruption"])
def test_idle_registry_requires_real_table_and_database_integrity(owned_branch, kind):
    output, cache, branch, _parent = owned_branch
    registry = branch / "inflight.db"
    with sqlite3.connect(registry) as conn:
        if kind == "view":
            conn.execute(
                "CREATE VIEW inflight AS SELECT NULL AS item_uid, NULL AS token, NULL AS liveness, NULL AS claimed_at WHERE 0"
            )
        else:
            conn.execute(_INFLIGHT_TABLE)
            conn.execute("CREATE TABLE unused (value TEXT)")
            conn.execute("INSERT INTO unused VALUES ('unused')")
            root = conn.execute(
                "SELECT rootpage FROM sqlite_schema WHERE name='unused'"
            ).fetchone()[0]
            page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    if kind == "unrelated-page-corruption":
        data = bytearray(registry.read_bytes())
        data[(root - 1) * page_size] = 0
        registry.write_bytes(data)
    original = registry.read_bytes()
    assert ts.run_treeshake(output, cache).orphaned_branches == []
    assert registry.read_bytes() == original


@pytest.mark.parametrize("late", ["partial", "presentation", "referenced"])
def test_execution_rechecks_references_for_owned_branch(owned_branch, late):
    output, cache, branch, _parent = owned_branch
    moves = ts.plan_quarantine(ts.run_treeshake(output, cache), cache)
    assert len(moves) == 1
    if late == "presentation":
        current = {"top_level": ["name=Example2020-current"], "branches": []}
        referenced = {
            "top_level": [branch.parts[-2]],
            "branches": [branch.relative_to(cache).as_posix()],
        }
        for stamp, deps in (
            ("20260101T000000Z", referenced),
            ("20260102T000000Z", current),
        ):
            _write_manifest(
                cache,
                "retained",
                {
                    "study": "Example2020",
                    "report": f"retained/retained_{stamp}_validation.html",
                    "cache_deps": deps,
                },
                live=True,
            )
        _write_manifest(
            cache,
            "presentation",
            {
                "study": "Example2020",
                "sources": [
                    {"report": "../retained/retained_20260101T000000Z_validation.html"}
                ],
                "cache_deps": current,
            },
            live=True,
        )
    else:
        record_path = next((output / "example2020").glob("*.summary.json"))
        record = json.loads(record_path.read_text("utf8"))
        if late == "partial":
            record["cache_deps"]["complete"] = False
        else:
            record["cache_deps"]["branches"].append(branch.relative_to(cache).as_posix())
        record_path.write_text(json.dumps(record), "utf8")
    assert (
        ts.apply_quarantine(
            moves,
            cache,
            output_dir=output,
            quarantine_dir=cache / ts.DEFAULT_QUARANTINE_DIRNAME,
            writers_stopped=True,
        )
        == []
    )
    assert branch.is_dir()


def test_borrowed_directory_handle_stays_pinned(tmp_path):
    cache = tmp_path / "cache"
    (cache / "data").mkdir(parents=True)
    (cache / "data/value.txt").write_text("original", "utf8")
    with _output.open_existing_directory(tmp_path, cache) as root_fd:
        saved = tmp_path / "saved"
        cache.rename(saved)
        (cache / "data").mkdir(parents=True)
        (cache / "data/value.txt").write_text("replacement", "utf8")
        with _output.open_existing_directory(root_fd, Path("data")) as parent_fd:
            assert _output.read_text_at(parent_fd, "value.txt") == "original"
        assert os.fstat(root_fd).st_ino == saved.stat().st_ino
        for invalid in (Path("../outside"), tmp_path / "outside"):
            with (
                pytest.raises(ValueError),
                _output.open_existing_directory(root_fd, invalid),
            ):
                pass


def test_metadata_budgets_reject_large_and_growing_files(owned_branch, monkeypatch):
    output, cache, branch, _parent = owned_branch
    read = mock.Mock(wraps=_output.read_bytes_at)
    monkeypatch.setattr(_output, "read_bytes_at", read)
    for name in ("uid.yaml", "inflight.db"):
        path = branch / name
        if name == "inflight.db":
            with sqlite3.connect(path) as conn:
                conn.execute(_INFLIGHT_TABLE)
        original = path.read_bytes()
        assert [
            item.path for item in ts.run_treeshake(output, cache).orphaned_branches
        ] == [branch]
        assert any(
            call.args[1] == name and call.kwargs.get("max_bytes") == 8 * 1024 * 1024
            for call in read.call_args_list
        )
        read.reset_mock()
        with path.open("wb") as stream:
            stream.truncate(8 * 1024 * 1024 + 1)
        assert ts.run_treeshake(output, cache).orphaned_branches == []
        assert any(
            call.args[1] == name and call.kwargs.get("max_bytes") == 8 * 1024 * 1024
            for call in read.call_args_list
        )
        path.write_bytes(original)
    index = branch / "cache/oversized-info.jsonl"
    with index.open("wb") as stream:
        stream.truncate(8 * 1024 * 1024 + 1)
    assert not ts._branch_is_idle(branch)
    index.write_bytes(b"small")
    with _output.open_existing_directory(branch, branch / "cache") as fd:
        assert _output.read_bytes_at(fd, index.name, max_bytes=5) == b"small"
        with pytest.raises(ValueError, match="inspection budget"):
            _output.read_bytes_at(fd, index.name, max_bytes=4)
        info = list(index.stat())
        info[6] = 4
        monkeypatch.setattr(_output.os, "fstat", lambda unused: os.stat_result(info))
        with pytest.raises(ValueError, match="grew beyond"):
            _output.read_bytes_at(fd, index.name, max_bytes=4)


def test_indexed_cache_replacement_remains_unreclaimable(owned_branch, monkeypatch):
    _output_dir, _cache, branch, _parent = owned_branch
    directory = branch / "cache"
    read = _output.read_bytes_at
    replaced = False

    def replace_after_read(fd, name, **kwargs):
        nonlocal replaced
        data = read(fd, name, **kwargs)
        if name.endswith("-info.jsonl") and not replaced:
            directory.rename(branch / "cache.saved")
            directory.mkdir()
            replaced = True
        return data

    monkeypatch.setattr(_output, "read_bytes_at", replace_after_read)
    assert not ts._branch_is_idle(branch)
    assert replaced
