# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import io
import json
import os
import typing as tp
from pathlib import Path

import pytest
from helpers import write_record

import neuralreport._overview as overview
import neuralreport.cache_graph as cache_graph
import neuralreport.export as export
import neuralreport.publish as publish
from neuralreport._assets import write_static_bundle
from neuralreport.cli import main
from neuralreport.publish import destinations

_FIG = "type=_RenderSectionStep,study=Foo-abcd"
_SVG = f".cache/{_FIG}/data/section/decoding.svg"
_PARQUET = ".cache/name=Foo-1234/data/ses-01.parquet"


@pytest.fixture(autouse=True)
def _private_hash_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEURALREPORT_PUBLISH_HASH_CACHE", str(tmp_path / "hashes.json"))


def _mkfile(path: Path, data: bytes | str = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)


def _report(output_dir: Path, key: str) -> str:
    report = f"foo/{key}_validation.html"
    _mkfile(
        output_dir / report,
        f'<html><body><p>{key}</p><img src="../{_SVG}">'
        f'<a href="../{_PARQUET}">events</a></body></html>',
    )
    write_record(
        output_dir,
        key,
        {
            "study": "Foo",
            "task": "Image",
            "device": "MEG",
            "report": report,
            "figures": {},
            "cache_deps": {"top_level": [_FIG, "name=Foo-1234"], "branches": []},
        },
    )
    return report


def _layout(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    _report(out, "foo_20261101T000000Z")
    _mkfile(out / _SVG, "<svg/>")
    _mkfile(out / _PARQUET, b"PAR1")
    _mkfile(out / "index.html", "<html>index v1</html>")
    _mkfile(out / "index.manifest.json", "{}")
    _mkfile(out / "_static" / "index.js", "export {}")
    return out


class _Recording(destinations.LocalDestination):
    def __init__(self, root: Path, fail_after: int | None = None) -> None:
        super().__init__(root)
        self.order: list[str] = []
        self.fail_after = fail_after

    def upload(self, files: tp.Sequence[tuple[Path, str]], *, jobs: int = 8) -> None:
        for local, rel in files:
            if self.fail_after is not None and len(self.order) >= self.fail_after:
                raise RuntimeError("simulated network failure")
            super().upload([(local, rel)], jobs=1)
            if rel != publish.STATE_NAME:
                self.order.append(rel)


def _publish(out: Path, dest: tp.Any, **kwargs: tp.Any) -> publish.PublishResult:
    kwargs.setdefault("build_index", False)
    return publish.publish(out, dest, out / ".cache", **kwargs)


def _state(site: Path) -> dict[str, tp.Any]:
    return json.loads((site / publish.STATE_NAME).read_text("utf-8"))


def test_incremental_publish_and_prune(tmp_path: Path) -> None:
    out, site = _layout(tmp_path), tmp_path / "site"
    dest = _Recording(site)
    result = publish.publish(out, dest, out / ".cache", batch_size=2)
    assert result.verified and result.uploaded == len(result.plan.files)
    assert dest.order[-2:] == ["index.manifest.json", "index.html"]
    state = _state(site)
    assert state["complete"] and set(state["files"]) == {
        f.rel_path for f in result.plan.files
    }
    assert str(out) not in json.dumps(state)
    for f in result.plan.files:
        data = (site / f.rel_path).read_bytes()
        assert state["files"][f.rel_path] == {
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
        }

    assert _publish(out, dest).uploaded == 0
    dest.order.clear()
    _mkfile(out / _SVG, "<svg>v2</svg>")
    _mkfile(
        out / "index.html", (out / "index.html").read_text("utf-8") + "<!-- refreshed -->"
    )
    _publish(out, dest)
    assert dest.order == [_SVG, "index.html"]
    assert (site / _SVG).read_bytes() == (out / _SVG).read_bytes()

    _mkfile(site / "hand-uploaded.txt", "not ours")
    old = "foo/foo_20261101T000000Z_validation.html"
    new = _report(out, "foo_20261102T000000Z")
    preview = publish.publish(out, dest, out / ".cache", dry_run=True)
    actual = publish.publish(out, dest, out / ".cache")
    upload_keys = {f.rel_path for f in preview.plan.to_upload}
    assert upload_keys == {f.rel_path for f in actual.plan.to_upload}
    assert {"index.html", "index.manifest.json", new} <= upload_keys
    assert actual.plan.stale == [old] and actual.deleted == 0
    assert (site / old).exists() and (site / new).exists()
    assert old in _state(site)["files"]

    pruned = _publish(out, dest, prune=True)
    assert pruned.deleted == 1 and not (site / old).exists()
    assert old not in _state(site)["files"]
    assert (site / "hand-uploaded.txt").read_text("utf-8") == "not ours"


def test_publish_resumes_and_verifies_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, site = _layout(tmp_path), tmp_path / "site"
    with pytest.raises(RuntimeError, match="simulated"):
        _publish(out, _Recording(site, fail_after=3), batch_size=2)
    state = _state(site)
    assert state["complete"] is False and len(state["files"]) == 2
    assert not (site / "index.html").exists()
    dest = _Recording(site)
    result = _publish(out, dest, batch_size=2)
    assert result.uploaded == 4 and dest.order[-2:] == [
        "index.manifest.json",
        "index.html",
    ]
    assert _state(site)["complete"] is True

    read = dest.read
    for name in ("index.html", "index.manifest.json"):
        monkeypatch.setattr(
            dest, "read", lambda rel, name=name: b"corrupt" if rel == name else read(rel)
        )
        with pytest.raises(RuntimeError, match="read back"):
            _publish(out, dest)


def test_cli_dry_run_and_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out, site, cache = _layout(tmp_path), tmp_path / "site", tmp_path / "hashes.json"
    monkeypatch.setattr(destinations, "_FACTORIES", dict(destinations._FACTORIES))
    publish.register_destination(
        "test", lambda uri: destinations.LocalDestination(site, uri=uri)
    )
    monkeypatch.setenv(publish.DESTINATION_ENV, "test://site")
    argv = [
        "publish",
        "--output-dir",
        str(out),
        "--cache-dir",
        str(out / ".cache"),
        "--json",
    ]
    before = sorted(
        (p, p.read_bytes(), p.stat().st_mtime_ns) for p in out.rglob("*") if p.is_file()
    )
    for previous in (None, "{}"):
        if previous is not None:
            cache.write_text(previous, encoding="utf-8")
        main([*argv, "--dry-run"])
        summary = json.loads(capsys.readouterr().out)
        assert summary["dry_run"] and summary["uploaded"] == 0
        assert not site.exists()
        assert (cache.read_text("utf-8") if cache.exists() else None) == previous
        after = sorted(
            (p, p.read_bytes(), p.stat().st_mtime_ns)
            for p in out.rglob("*")
            if p.is_file()
        )
        assert before == after
    main(argv)
    summary = json.loads(capsys.readouterr().out)
    assert summary["verified"] and summary["uploaded"] > 0
    assert summary["destination"] == "test://site"


@pytest.mark.parametrize("rel", ["../x", "/abs", "a\\b"])
def test_unsafe_keys_are_rejected(tmp_path: Path, rel: str) -> None:
    with pytest.raises(ValueError, match="unsafe key"):
        destinations.LocalDestination(tmp_path).read(rel)


@pytest.mark.parametrize("operation", ["read", "upload", "delete"])
def test_local_destination_refuses_symlinked_parents(
    tmp_path: Path, operation: str
) -> None:
    site, outside = tmp_path / "site", tmp_path / "outside"
    site.mkdir()
    outside.mkdir()
    (outside / "old.html").write_text("unrelated", encoding="utf-8")
    (site / "foo").symlink_to(outside, target_is_directory=True)
    source = tmp_path / "source.html"
    source.write_text("new", encoding="utf-8")
    dest = destinations.LocalDestination(site)
    with pytest.raises(ValueError, match="symlink"):
        if operation == "read":
            dest.read("foo/old.html")
        elif operation == "upload":
            dest.upload([(source, "foo/new.html")], jobs=1)
        else:
            dest.delete(["foo/old.html"])
    assert (outside / "old.html").read_text("utf-8") == "unrelated"
    assert not (outside / "new.html").exists()


def test_local_destination_never_follows_a_file_symlink(tmp_path: Path) -> None:
    site, outside = tmp_path / "site", tmp_path / "outside.html"
    site.mkdir()
    outside.write_text("secret", encoding="utf-8")
    (site / "index.html").symlink_to(outside)
    dest = destinations.LocalDestination(site)
    with pytest.raises(ValueError, match="symlink"):
        dest.read("index.html")
    source = tmp_path / "new.html"
    source.write_text("new", encoding="utf-8")
    dest.upload([(source, "index.html")], jobs=1)
    assert outside.read_text("utf-8") == "secret"
    assert not (site / "index.html").is_symlink()
    assert (site / "index.html").read_text("utf-8") == "new"
    (site / "gone.html").symlink_to(outside)
    dest.delete(["gone.html"])
    assert outside.exists() and not (site / "gone.html").exists()


@pytest.mark.parametrize("hook", ["split_snapshots", "_render_index_payload"])
def test_index_and_export_use_same_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hook: str
) -> None:
    out, site = _layout(tmp_path), tmp_path / "site"
    original = getattr(publish, hook)

    def report_finishes(*args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        selection_or_index = original(*args, **kwargs)
        _report(out, "foo_20261102T000000Z")
        return selection_or_index

    monkeypatch.setattr(publish, hook, report_finishes)
    result = publish.publish(out, destinations.LocalDestination(site), out / ".cache")
    assert result.verified
    links = publish._index_report_links((site / "index.manifest.json").read_bytes())
    assert links == {"foo/foo_20261101T000000Z_validation.html"}
    assert all((site / rel).exists() for rel in links)


@pytest.mark.parametrize("problem", ["cache_root", "unsafe_path"])
def test_incomplete_export_cannot_be_published(tmp_path: Path, problem: str) -> None:
    out, site = _layout(tmp_path), tmp_path / "site"
    dest = _Recording(site)
    assert _publish(out, dest).verified
    before = sorted(
        (p, p.read_bytes(), p.stat().st_mtime_ns) for p in site.rglob("*") if p.is_file()
    )
    hashes = Path(os.environ["NEURALREPORT_PUBLISH_HASH_CACHE"])
    original_hashes = hashes.read_bytes()
    report = out / "foo/foo_20261101T000000Z_validation.html"
    record_path = report.with_suffix(".summary.json")
    original_report, original_record = report.read_bytes(), record_path.read_bytes()
    if problem == "cache_root":
        record = json.loads(original_record)
        record["cache_deps"]["cache_root"] = cache_graph.cache_root_id(tmp_path / "other")
        record_path.write_text(json.dumps(record), encoding="utf-8")
        error = "--cache-dir"
    else:
        report.write_bytes(
            original_report.replace(b"</body>", b'<img src="../../outside.svg"></body>')
        )
        error = "unsafe"
    manifest = export.collect_export_files(out, out / ".cache")
    assert manifest.other_cache_root if problem == "cache_root" else manifest.unsafe_paths
    for dry_run in (True, False):
        with pytest.raises(RuntimeError, match=error):
            _publish(out, dest, dry_run=dry_run, prune=True)
        assert before == sorted(
            (p, p.read_bytes(), p.stat().st_mtime_ns)
            for p in site.rglob("*")
            if p.is_file()
        )
        assert hashes.read_bytes() == original_hashes
    report.write_bytes(original_report)
    record_path.write_bytes(original_record)
    assert _publish(out, dest).verified


def test_stale_existing_index_is_refused(tmp_path: Path) -> None:
    out, site = _layout(tmp_path), tmp_path / "site"
    missing = "foo/foo_20261031T000000Z_validation.html"
    (out / "index.manifest.json").write_text(
        json.dumps({"cells": [{"studies": [{"reports": [{"report": missing}]}]}]}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="does not carry"):
        _publish(out, destinations.LocalDestination(site))
    assert not site.exists()


def test_hash_is_for_uploaded_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, site = _layout(tmp_path), tmp_path / "site"
    real_stage = publish._stage

    def source_changes_before_staging(files: tp.Any, stage: Path) -> tp.Any:
        for f in files:
            if f.rel_path == _SVG:
                (out / _SVG).write_text(
                    "<svg>changed while publishing</svg>", encoding="utf-8"
                )
            if f.rel_path == "index.html":
                (out / "index.html").write_text(
                    "<html>rewritten locally</html>", encoding="utf-8"
                )
        staged = real_stage(files, stage)
        assert all(f.path.stat().st_mode & 0o222 == 0 for f in staged)
        return staged

    monkeypatch.setattr(publish, "_stage", source_changes_before_staging)
    result = publish.publish(out, destinations.LocalDestination(site), out / ".cache")
    assert result.verified and result.changed_during_publish == 1
    state = _state(site)["files"]
    for rel in (_SVG, "index.html", "index.manifest.json"):
        data = (site / rel).read_bytes()
        assert state[rel] == {
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
        }
    assert (site / "index.html").read_text("utf-8") != "<html>rewritten locally</html>"


class _FakeS3:
    class _Missing(Exception):
        response = {"Error": {"Code": "NoSuchKey"}}

    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, dict[str, str]]] = {}
        self.delete_calls = 0

    def upload_file(self, path: str, bucket: str, key: str, ExtraArgs: dict) -> None:
        assert bucket == "bkt"
        self.objects[key] = (Path(path).read_bytes(), ExtraArgs)

    def put_object(self, Bucket: str, Key: str, Body: bytes, **extra: str) -> None:
        self.objects[Key] = (Body, extra)

    def get_object(self, Bucket: str, Key: str) -> dict[str, tp.Any]:
        if Key not in self.objects:
            raise self._Missing()
        return {"Body": io.BytesIO(self.objects[Key][0])}

    def delete_objects(self, Bucket: str, Delete: dict) -> dict[str, tp.Any]:
        self.delete_calls += 1
        assert len(Delete["Objects"]) <= 1000
        for obj in Delete["Objects"]:
            self.objects.pop(obj["Key"], None)
        return {}


def test_s3_destination_round_trip(tmp_path: Path) -> None:
    out, client = _layout(tmp_path), _FakeS3()
    dest = destinations.S3Destination("bkt", "/team/latest/", client=client)
    result = _publish(out, dest)
    assert result.verified
    _, extra = client.objects["team/latest/index.html"]
    assert extra == {
        "ContentType": "text/html; charset=utf-8",
        "CacheControl": "no-cache",
    }
    assert client.objects[f"team/latest/{_PARQUET}"][1] == {
        "ContentType": "application/vnd.apache.parquet"
    }
    assert client.objects["team/latest/_static/index.js"][1]["ContentType"].startswith(
        "text/javascript"
    )
    assert "team/latest/publish-state.json" in client.objects
    assert dest.read("missing.html") is None
    dest.delete([f"k{i}" for i in range(2500)])
    assert client.delete_calls == 3


def test_publishing_keeps_new_static_assets_group_writable(tmp_path: Path) -> None:
    out, site = _layout(tmp_path), tmp_path / "site"
    (out / "_static" / "index.js").unlink()
    (out / "_static").rmdir()
    out.chmod(0o2775)
    previous = os.umask(0o022)
    try:
        result = publish.publish(out, destinations.LocalDestination(site), out / ".cache")
    finally:
        os.umask(previous)
    assert result.verified
    assert (out / "_static").stat().st_mode & 0o7777 == 0o2775
    assert (out / "_static" / "index.js").stat().st_mode & 0o777 == 0o664


def test_rebuilding_refreshes_local_index_before_dependency_collection(
    tmp_path: Path,
) -> None:
    out, site = _layout(tmp_path), tmp_path / "site"
    report = out / "foo/foo_20261101T000000Z_validation.html"
    report.write_text(
        report.read_text("utf-8").replace(
            "</body>", '<a href="../index.html">index</a></body>'
        ),
        encoding="utf-8",
    )
    (out / "index.html").write_text(
        '<html><link rel="stylesheet" href="obsolete.css"></html>', encoding="utf-8"
    )
    result = publish.publish(out, destinations.LocalDestination(site), out / ".cache")
    assert result.verified
    assert b"obsolete.css" not in result.plan.index_payload["index.html"]
    assert (out / "index.html").read_bytes() == (site / "index.html").read_bytes()


def test_dry_run_and_publish_handle_overview_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(overview, "_topomap_svg", lambda grid, metric: "<svg>avg</svg>")
    out = _layout(tmp_path)
    write_static_bundle(out)
    for name in ("index.html", "index.manifest.json"):
        (out / name).unlink()
    spatial_rel = f".cache/{_FIG}/data/section/spatial.json"
    _mkfile(
        out / spatial_rel,
        json.dumps({"kind": "topomap", "metric": "Pearson r", "grid": [[1.0, None]] * 2}),
    )
    record_path = out / "foo" / "foo_20261101T000000Z_validation.summary.json"
    record = json.loads(record_path.read_text("utf-8"))
    record["index"]["spatial"] = f"../{spatial_rel}"
    record["analyses"] = {"encoding": {"metric": "Pearson r"}}
    record_path.write_text(json.dumps(record), encoding="utf-8")

    site = tmp_path / "site"
    dest = destinations.LocalDestination(site)
    preview = publish.publish(out, dest, out / ".cache", dry_run=True)
    overview_keys = [
        f.rel_path for f in preview.plan.to_upload if f.rel_path.startswith("_overview/")
    ]
    assert len(overview_keys) == 1
    assert not (out / "_overview").exists() and not site.exists()
    assert (
        not (out / "index.html").exists() and not (out / "index.manifest.json").exists()
    )

    actual = publish.publish(out, dest, out / ".cache")
    assert actual.verified
    assert (out / overview_keys[0]).read_text("utf-8") == "<svg>avg</svg>"
    assert (site / overview_keys[0]).read_text("utf-8") == "<svg>avg</svg>"
    assert {f.rel_path for f in preview.plan.to_upload} == {
        f.rel_path for f in actual.plan.to_upload
    }

    original_id = cache_graph.cache_root_id(out / ".cache")
    record["cache_deps"]["cache_root"] = original_id
    record_path.write_text(json.dumps(record), encoding="utf-8")
    original_record = record_path.read_bytes()
    relocated = tmp_path / "relocated"
    (out / ".cache").rename(relocated)
    expected_spatial = relocated / Path(spatial_rel).relative_to(".cache")
    original_spatial = expected_spatial.read_bytes()
    default = tmp_path / "default"
    _mkfile(
        default / expected_spatial.relative_to(relocated),
        '{"kind":"topomap","grid":[[9,9]]}',
    )
    loaded: list[Path] = []
    load_spatial = overview._load_spatial

    def load_declared_spatial(path: Path) -> tp.Any:
        loaded.append(path)
        return load_spatial(path)

    monkeypatch.setattr(overview, "_load_spatial", load_declared_spatial)
    before = sorted(
        (p, p.read_bytes(), p.stat().st_mtime_ns) for p in out.rglob("*") if p.is_file()
    )
    roots = {original_id: relocated}
    publish.publish(out, dest, default, dry_run=True, resource_roots=roots)
    assert before == sorted(
        (p, p.read_bytes(), p.stat().st_mtime_ns) for p in out.rglob("*") if p.is_file()
    )
    result = publish.publish(out, dest, default, resource_roots=roots)
    assert result.verified
    assert loaded and set(loaded) == {expected_spatial}
    assert record_path.read_bytes() == original_record
    assert expected_spatial.read_bytes() == original_spatial
    assert (site / _SVG).read_bytes() == (
        relocated / Path(_SVG).relative_to(".cache")
    ).read_bytes()
    assert str(relocated) not in json.dumps(_state(site))
