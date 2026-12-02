# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import base64
import json
import os
import typing as tp
from pathlib import Path
from unittest import mock

import helpers
import pytest

from neuralreport import _snapshots
from neuralreport._utils import record_path_for
from neuralreport.cache_graph import cache_root_id
from neuralreport.cli.serve import _make_handler
from neuralreport.single_file import build_single_file_html


@pytest.fixture
def cache_server(tmp_path: Path) -> tp.Iterator[tuple[str, Path, Path]]:
    output = tmp_path / "reports"
    cache = tmp_path / "cache"
    output.mkdir()
    (cache / "figures").mkdir(parents=True)
    (cache / "figures" / "score.svg").write_text("<svg/>", encoding="utf-8")
    helpers.record_cache_dependencies(output, cache, ["figures"])
    with helpers.serving(_make_handler(output, cache)) as base:
        yield base, cache, tmp_path


def test_cache_authorization_reuses_one_snapshot_index_per_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output, cache = tmp_path / "reports", tmp_path / "cache"
    (cache / "retained").mkdir(parents=True)
    (cache / "retained" / "score.svg").write_text("<svg/>", encoding="utf8")
    for stamp in ("20261107T100000Z", "20261107T110000Z"):
        helpers.write_snapshot(
            output,
            "source",
            {
                "study": "Source",
                "cache_deps": {
                    "cache_root": cache_root_id(cache),
                    "top_level": ["retained"] if stamp.endswith("100000Z") else [],
                },
            },
            stamp=stamp,
        )
    for key in ("first", "second"):
        helpers.write_snapshot(
            output,
            key,
            {
                "study": key,
                "sources": [
                    {"report": "../" + helpers.report_rel("source", "20261107T100000Z")}
                ],
            },
        )
    closure = mock.Mock(wraps=_snapshots.source_snapshot_closure)
    monkeypatch.setattr(_snapshots, "source_snapshot_closure", closure)
    indexes: list[tp.Mapping[Path, _snapshots.Snapshot]] = []
    with helpers.serving(_make_handler(output, cache)) as base:
        for _request in range(2):
            closure.reset_mock()
            with helpers.fetch(base + "/_cache/retained/score.svg") as response:
                assert response.status == 200
                assert response.read() == b"<svg/>"
            assert closure.call_count == 3
            index = closure.call_args_list[0].args[2]
            assert isinstance(index, tp.Mapping)
            assert len(index) == 4
            assert all(call.args[2] is index for call in closure.call_args_list)
            indexes.append(index)
    assert indexes[0] is not indexes[1]


@pytest.mark.parametrize(
    "relative",
    [
        "unrelated/score.svg",
        "figures/private.pkl",
        "figures/data.npy",
        "figures/index.jsonl",
        "figures/scan.nii",
        "leak.txt",  # symlink out of the cache
        "figures/leak.svg",  # symlink out of the cache, under a listed top
        "",  # listing
        "figures/",  # listing
    ],
)
def test_cache_http_refuses_unlisted_roots_build_data_links_and_listings(
    cache_server: tuple[str, Path, Path], relative: str
) -> None:
    base, cache, root = cache_server
    private = cache / relative
    if "leak" in relative:
        (root / "secret.txt").write_text("private", encoding="utf8")
        private.symlink_to(root / "secret.txt")
    elif relative and not relative.endswith("/"):
        private.parent.mkdir(exist_ok=True)
        private.write_text("not a published report artifact", encoding="utf8")
    assert helpers.status(base + "/_cache/" + relative) == 404


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_cache_authorization_precedes_range_and_conditionals(
    cache_server: tuple[str, Path, Path], method: str
) -> None:
    base, cache, root = cache_server
    private = cache / "private" / "events.parquet"
    private.parent.mkdir()
    private.write_bytes(b"not a report dependency")
    (cache / "figures" / "private.pkl").write_bytes(b"not an export-supported asset")
    report = root / "reports" / "study" / "study_validation.html"
    report.write_text('<html data-cache-root="private"/>', encoding="utf8")
    headers = {
        "Range": "bytes=999999-",
        "If-Modified-Since": "Wed, 01 Jan 2031 00:00:00 GMT",
    }
    for relative in ("private/events.parquet", "figures/private.pkl"):
        assert helpers.status(base + "/_cache/" + relative, method, headers) == 404
    report.unlink()
    assert helpers.status(base + "/_cache/figures/score.svg", method, headers) == 404


def test_cache_dependency_updates_and_report_removal(
    cache_server: tuple[str, Path, Path],
) -> None:
    base, cache, root = cache_server
    report = root / "reports" / "study" / "study_validation.html"
    assert helpers.status(base + "/_cache/figures/score.svg") == 200
    new = cache / "new"
    new.mkdir()
    (new / "score.svg").write_text("<svg/>", encoding="utf8")
    with helpers.edit_record(report) as record:
        record["cache_deps"]["top_level"] = ["new"]
    assert helpers.status(base + "/_cache/new/score.svg") == 200
    assert helpers.status(base + "/_cache/figures/score.svg") == 404
    report.unlink()
    assert helpers.status(base + "/_cache/new/score.svg") == 404


@pytest.mark.parametrize("replace_file", [False, True])
def test_cache_authorization_refreshes_when_record_mtime_is_preserved(
    cache_server: tuple[str, Path, Path], replace_file: bool
) -> None:
    base, cache, root = cache_server
    record_path = record_path_for(root / "reports" / "study" / "study_validation.html")
    assert helpers.status(base + "/_cache/figures/score.svg") == 200
    original = record_path.stat()
    record = json.loads(record_path.read_text("utf8"))
    record["cache_deps"]["top_level"] = ["private"]
    (cache / "private").mkdir()
    (cache / "private" / "score.svg").write_text("<svg/>", encoding="utf8")
    target = record_path.with_suffix(".replacement") if replace_file else record_path
    target.write_text(json.dumps(record), encoding="utf8")
    os.utime(target, ns=(original.st_atime_ns, original.st_mtime_ns))
    if replace_file:
        target.replace(record_path)
    assert record_path.stat().st_mtime_ns == original.st_mtime_ns
    assert helpers.status(base + "/_cache/figures/score.svg") == 404
    assert helpers.status(base + "/_cache/private/score.svg") == 200


@pytest.mark.parametrize("cache_identity", ["another-cache", None, "", 42, {}, "missing"])
def test_cache_mismatched_record_root_is_not_authority(
    cache_server: tuple[str, Path, Path], cache_identity: tp.Any
) -> None:
    base, _cache, root = cache_server
    with helpers.edit_record(
        root / "reports" / "study" / "study_validation.html"
    ) as record:
        if cache_identity == "missing":
            record["cache_deps"].pop("cache_root")
        else:
            record["cache_deps"]["cache_root"] = cache_identity
    assert helpers.status(base + "/_cache/figures/score.svg") == 404


@pytest.mark.parametrize("replacement", ["symlink", "other-report"])
def test_cache_authorization_requires_matching_regular_report(
    cache_server: tuple[str, Path, Path], replacement: str
) -> None:
    base, _cache, root = cache_server
    report = root / "reports" / "study" / "study_validation.html"
    assert helpers.status(base + "/_cache/figures/score.svg") == 200
    if replacement == "symlink":
        outside = root / "outside.html"
        outside.write_text("<html/>", encoding="utf8")
        report.unlink()
        report.symlink_to(outside)
    else:
        another = report.with_name("other_validation.html")
        another.write_text("<html/>", encoding="utf8")
        with helpers.edit_record(report) as record:
            record["index"]["report"] = "study/other_validation.html"
    assert helpers.status(base + "/_cache/figures/score.svg") == 404


@pytest.mark.parametrize("retain_source", [False, True])
def test_cache_http_retains_only_live_snapshot_dependencies(
    cache_server: tuple[str, Path, Path], retain_source: bool
) -> None:
    base, cache, root = cache_server
    output = root / "reports"
    (output / "study" / "study_validation.html").unlink()
    old_name = "study_20261107T100000Z_validation.html"
    new_name = "study_20261107T110000Z_validation.html"
    for name, top in ((old_name, "old"), (new_name, "new")):
        (cache / top).mkdir()
        (cache / top / "score.svg").write_text("<svg/>", encoding="utf8")
        (output / "study" / name).write_text("<html/>", encoding="utf8")
        fields: dict[str, tp.Any] = {
            "study": "Study",
            "report": "study/" + name,
            "cache_deps": {"cache_root": cache_root_id(cache), "top_level": [top]},
        }
        if name == new_name and retain_source:
            fields["sources"] = [{"task": "old", "report": old_name}]
        helpers.write_record(output, "study", fields)
    assert helpers.status(base + "/_cache/new/score.svg") == 200
    msg = "a superseded snapshot's tops stay served only while a live source keeps it"
    assert helpers.status(base + "/_cache/old/score.svg") == (
        200 if retain_source else 404
    ), msg


@pytest.mark.parametrize(
    "problem",
    ["malformed", "missing", "missing-record", "invalid-reference", "partial", "nested"],
)
def test_invalid_presentation_does_not_disable_unrelated_cache(
    cache_server: tuple[str, Path, Path],
    caplog: pytest.LogCaptureFixture,
    problem: str,
) -> None:
    base, cache, root = cache_server
    output = root / "reports"
    identity = cache_root_id(cache)
    caplog.set_level("WARNING", logger="neuralreport.cli.serve")
    old_name = "source_20261107T100000Z_validation.html"
    for key, top, stamp in (
        ("source", "retained", "20261107T100000Z"),
        ("source", "current", "20261107T110000Z"),
        ("combined", "invalid-own", "20261107T110000Z"),
    ):
        (cache / top).mkdir()
        (cache / top / "score.svg").write_text("<svg/>", encoding="utf8")
        helpers.write_snapshot(
            output,
            key,
            {"study": key, "cache_deps": {"cache_root": identity, "top_level": [top]}},
            stamp=stamp,
        )
    old_source = {"report": "../source/" + old_name}
    missing = {"report": "missing_validation.html"}
    if problem == "malformed":
        sources: tp.Any = {"report": "missing_validation.html"}
    elif problem == "invalid-reference":
        sources = [{"report": None}]
    elif problem == "missing-record":
        (output / "combined" / missing["report"]).write_text("<html/>", encoding="utf8")
        sources = [missing]
    elif problem == "partial":
        sources = [old_source, missing]
    elif problem == "nested":
        for stamp in ("20261107T100000Z", "20261107T110000Z"):
            helpers.write_snapshot(
                output,
                "nested",
                {
                    "study": "Nested",
                    "sources": [missing] if stamp.endswith("100000Z") else [],
                    "cache_deps": {
                        "cache_root": identity,
                        "top_level": [
                            "retained" if stamp.endswith("100000Z") else "current"
                        ],
                    },
                },
                stamp=stamp,
            )
        # A later nested source fails after a valid superseded source was visited.
        sources = [
            old_source,
            {"report": "../nested/nested_20261107T100000Z_validation.html"},
        ]
    else:
        sources = [missing]
    record_path = helpers.write_record(
        output,
        "combined",
        {
            "study": "Combined",
            "report": "combined/combined_20261107T110000Z_validation.html",
            "render_only": True,
            "sources": sources,
            "cache_deps": {"cache_root": identity, "top_level": ["invalid-own"]},
        },
    )
    url = base + "/_cache/figures/score.svg"
    with helpers.fetch(url) as response:
        assert response.status == 200
        assert response.read() == b"<svg/>"
    with helpers.fetch(url, method="HEAD") as response:
        assert response.status == 200
        assert response.headers["Content-Length"] == "6"
        assert response.read() == b""
    with helpers.fetch(url, headers={"Range": "bytes=2-4"}) as response:
        assert response.status == 206
        assert response.headers["Content-Range"] == "bytes 2-4/6"
        assert response.read() == b"vg/"
    for top in ("invalid-own", "retained"):
        assert helpers.status(base + f"/_cache/{top}/score.svg") == 404
    assert helpers.status(base + "/_cache/current/score.svg") == 200
    assert any(
        str(record_path) in record.getMessage()
        and "Ignoring cache authority for invalid presentation" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize("nested", [False, True])
def test_valid_retained_source_closure_survives_invalid_presentation(
    cache_server: tuple[str, Path, Path], nested: bool
) -> None:
    base, cache, root = cache_server
    output = root / "reports"
    identity = cache_root_id(cache)
    for top in ("retained", "middle-retained", "current", "presentation", "invalid-own"):
        (cache / top).mkdir()
        (cache / top / "score.svg").write_text("<svg/>", encoding="utf8")
    old_source = "source_20261107T100000Z_validation.html"
    for key in ["source", "middle"] if nested else ["source"]:
        for stamp, top in (
            ("20261107T100000Z", "retained"),
            ("20261107T110000Z", "current"),
        ):
            fields: dict[str, tp.Any] = {
                "study": key,
                "cache_deps": {
                    "cache_root": identity,
                    "top_level": [
                        "middle-retained"
                        if key == "middle" and top == "retained"
                        else top
                    ],
                },
            }
            if key == "middle" and top == "retained":
                fields["sources"] = [{"report": "../source/" + old_source}]
            helpers.write_snapshot(output, key, fields, stamp=stamp)
    reference = (
        "../middle/middle_20261107T100000Z_validation.html"
        if nested
        else "../source/" + old_source
    )
    helpers.write_snapshot(
        output,
        "presentation",
        {
            "study": "Presentation",
            "render_only": True,
            "sources": [{"report": reference}],
            "cache_deps": {"cache_root": identity, "top_level": ["presentation"]},
        },
    )
    helpers.write_snapshot(
        output,
        "broken",
        {
            "study": "Broken",
            "render_only": True,
            "sources": [{"report": "missing_validation.html"}],
            "cache_deps": {"cache_root": identity, "top_level": ["invalid-own"]},
        },
    )
    bad = output / helpers.report_rel("broken")
    for top in ["figures", "current", "presentation", "retained"] + (
        ["middle-retained"] if nested else []
    ):
        assert helpers.status(base + f"/_cache/{top}/score.svg") == 200
    assert helpers.status(base + "/_cache/invalid-own/score.svg") == 404
    msg = "repair/removal is observed on the next request even with an unchanged mtime"
    with helpers.edit_record(bad, keep_mtime=True) as record:
        record["sources"] = []
    assert helpers.status(base + "/_cache/invalid-own/score.svg") == 200, msg
    with helpers.edit_record(bad, keep_mtime=True) as record:
        record["sources"] = [{"report": "missing_again_validation.html"}]
    assert helpers.status(base + "/_cache/invalid-own/score.svg") == 404, msg
    assert helpers.status(base + "/_cache/retained/score.svg") == 200


def test_implicit_cache_symlink_does_not_expand_offline_read_root(
    tmp_path: Path,
) -> None:
    output, outside = tmp_path / "reports", tmp_path / "outside"
    output.mkdir()
    outside.mkdir()
    sentinel = b"outside cache sentinel"
    (outside / "secret.png").write_bytes(sentinel)
    (output / ".cache").symlink_to(outside, target_is_directory=True)
    report = output / "report.html"
    report.write_text(
        '<html><body><img src="_cache/secret.png"></body></html>', encoding="utf8"
    )
    exported = build_single_file_html(report, served_root=output)
    assert base64.b64encode(sentinel).decode("ascii") not in exported


def test_materialized_cache_is_read_without_external_configuration(
    tmp_path: Path,
) -> None:
    output = tmp_path / "reports"
    (output / "_cache").mkdir(parents=True)
    sentinel = b"materialized cache sentinel"
    (output / "_cache" / "image.png").write_bytes(sentinel)
    report = output / "report.html"
    report.write_text(
        '<html><body><img src="_cache/image.png"></body></html>', encoding="utf8"
    )
    exported = build_single_file_html(report, served_root=output)
    assert base64.b64encode(sentinel).decode("ascii") in exported
