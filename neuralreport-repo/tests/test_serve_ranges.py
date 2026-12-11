# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Loopback-only byte ranges over synthetic event Parquet, never study data."""

import io
import os
import threading
import typing as tp
from email.utils import formatdate
from pathlib import Path

import helpers
import pandas as pd
import pyarrow.parquet as pq
import pytest

from neuralreport import index
from neuralreport.cli import serve
from neuralreport.cli.serve import _make_handler


def test_index_refresh_retries_the_same_records_after_failure(tmp_path, mocker) -> None:
    signature = (("study/study_validation.summary.json", 1.0),)
    mocker.patch.object(serve, "_record_signature", return_value=signature)
    build = mocker.patch.object(
        index, "build_index", side_effect=[OSError("Index busy"), tmp_path / "index.html"]
    )
    stopped = mocker.Mock()
    stopped.wait.side_effect = [False, False, False, True]

    serve._watch_and_rebuild(tmp_path, None, 5, stopped, cache_root=None, last_success=())

    assert build.call_args_list == [mocker.call(tmp_path, None)] * 2
    assert stopped.wait.call_args_list == [
        mocker.call(5),
        mocker.call(10),
        mocker.call(5),
        mocker.call(5),
    ]


@pytest.fixture(params=["external", "colocated", "export"])
def events_server(
    tmp_path: Path, request: pytest.FixtureRequest
) -> tp.Iterator[tuple[str, Path, tp.Any]]:
    output = tmp_path / "reports"
    output.mkdir()
    if request.param == "external":
        cache = tmp_path / "cache"
        relative = "_cache/events/timeline.parquet"
        resource = cache / "events" / "timeline.parquet"
    else:
        cache = None
        folder = ".cache" if request.param == "colocated" else "_cache"
        relative = f"{folder}/events/timeline.parquet"
        resource = output / relative
    resource.parent.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "type": ["Word"] * 3000,
            "start": [i / 10 for i in range(3000)],
            "duration": [0.1] * 3000,
            "text": [f"Synthetic event {i:04d}" for i in range(3000)],
        }
    )
    frame.to_parquet(resource, compression=None, index=False)
    os.utime(resource, (1700000000, 1700000000))
    if cache is not None:
        helpers.record_cache_dependencies(output, cache, ["events"])
    factory = _make_handler(output, cache)
    with helpers.serving(factory) as base:
        yield f"{base}/{relative}", resource, factory.func  # type: ignore[attr-defined]


# same HTTP handling across layouts once the file is opened
@pytest.mark.parametrize("events_server", ["external"], indirect=True)
@pytest.mark.parametrize(
    "range_header, start, stop",
    [
        ("bytes=0-0", 0, 1),
        ("bytes=19-48", 19, 49),
        ("bytes=7-65579", 7, 65580),
        ("bytes=-8", -8, None),
        ("bytes=31-", 31, None),
        ("bytes=23-999999", 23, None),
        ("bytes=-999999", 0, None),
    ],
)
def test_event_byte_ranges(
    events_server: tuple[str, Path, tp.Any],
    range_header: str,
    start: int,
    stop: int | None,
) -> None:
    url, resource, _handler_cls = events_server
    content = resource.read_bytes()
    expected = content[start:stop]
    offset = start if start >= 0 else len(content) + start
    with helpers.fetch(url + "?version=1", headers={"Range": range_header}) as response:
        assert response.status == 206
        assert response.headers["Accept-Ranges"] == "bytes"
        assert response.headers["Content-Length"] == str(len(expected))
        assert response.headers["Content-Range"] == (
            f"bytes {offset}-{offset + len(expected) - 1}/{len(content)}"
        )
        assert response.headers["Content-Type"] == "application/vnd.apache.parquet"
        assert response.headers["Last-Modified"] == formatdate(1700000000, usegmt=True)
        assert response.read() == expected


def test_parquet_footer_and_column_chunks(
    events_server: tuple[str, Path, tp.Any],
) -> None:
    url, resource, _handler_cls = events_server
    content = resource.read_bytes()
    with helpers.fetch(url, method="HEAD") as response:
        size = int(response.headers["Content-Length"])
        assert response.status == 200
        assert response.read() == b""

    def read_slice(start: int, stop: int) -> bytes:
        with helpers.fetch(
            url, headers={"Range": f"bytes={start}-{stop - 1}"}
        ) as response:
            assert response.status == 206
            assert response.headers["Content-Length"] == str(stop - start)
            assert response.headers["Content-Range"] == f"bytes {start}-{stop - 1}/{size}"
            result = response.read()
        assert result == content[start:stop]
        return result

    footer = read_slice(size - 8, size)
    assert footer[-4:] == b"PAR1"
    metadata_start = size - 8 - int.from_bytes(footer[:4], "little")
    metadata_bytes = read_slice(metadata_start, size)
    metadata = pq.ParquetFile(io.BytesIO(b"PAR1" + metadata_bytes)).metadata
    assembled = bytearray(size)
    assembled[:4] = read_slice(0, 4)
    assembled[metadata_start:] = metadata_bytes
    for group in range(metadata.num_row_groups):
        row_group = metadata.row_group(group)
        for column_id in range(row_group.num_columns):
            column = row_group.column(column_id)
            offset = column.dictionary_page_offset or column.data_page_offset
            stop = offset + column.total_compressed_size
            assert 0 < offset < stop <= metadata_start
            assembled[offset:stop] = read_slice(offset, stop)
    assert bytes(assembled) == content
    pd.testing.assert_frame_equal(
        pd.read_parquet(io.BytesIO(assembled)), pd.read_parquet(resource)
    )


@pytest.mark.parametrize(
    "range_header", ["bytes=999999-", "bytes=-0", "bytes=999999-9999999"]
)
def test_unsatisfiable_range(
    events_server: tuple[str, Path, tp.Any], range_header: str
) -> None:
    url, resource, _handler_cls = events_server
    with helpers.fetch(url, headers={"Range": range_header}) as response:
        assert response.status == 416
        assert response.headers["Content-Range"] == f"bytes */{resource.stat().st_size}"
        assert response.headers["Content-Length"] == "0"
        assert response.read() == b""


@pytest.mark.parametrize(
    "range_header, status",
    [("bytes=0-0", 416), ("bytes=-8", 200), ("bytes=2-", 416), ("bytes=-0", 416)],
)
def test_empty_file_range_responses(
    events_server: tuple[str, Path, tp.Any], range_header: str, status: int
) -> None:
    url, resource, _handler_cls = events_server
    resource.write_bytes(b"")
    with helpers.fetch(url, headers={"Range": range_header}) as response:
        assert response.status == status
        if status == 416:
            assert response.headers["Content-Range"] == "bytes */0"
        else:
            assert "Content-Range" not in response.headers
        assert response.headers["Content-Length"] == "0"
        assert response.read() == b""


@pytest.mark.parametrize("events_server", ["external"], indirect=True)
@pytest.mark.parametrize(
    "range_header",
    ["bytes=0-0,2-3", "bytes=", "bytes=-", "bytes=3-2", "bytes=abc-4", "items=0-1"],
)
def test_invalid_or_multiple_ranges_are_ignored(
    events_server: tuple[str, Path, tp.Any], range_header: str
) -> None:
    url, resource, _handler_cls = events_server
    with helpers.fetch(url, headers={"Range": range_header}) as response:
        assert response.status == 200
        assert "Content-Range" not in response.headers
        assert response.headers["Content-Length"] == str(resource.stat().st_size)
        assert response.read() == resource.read_bytes()


@pytest.mark.parametrize("range_header", ["bytes=19-48", "bytes=999999-"])
def test_head_ignores_range(
    events_server: tuple[str, Path, tp.Any], range_header: str
) -> None:
    url, resource, _handler_cls = events_server
    with helpers.fetch(url, method="HEAD", headers={"Range": range_header}) as response:
        assert response.status == 200
        assert response.headers["Content-Length"] == str(resource.stat().st_size)
        assert response.headers["Accept-Ranges"] == "bytes"
        assert "Content-Range" not in response.headers
        assert response.read() == b""


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize("range_headers", [{"Range": "bytes=999999-"}, {}])
def test_not_modified_precedes_range(
    events_server: tuple[str, Path, tp.Any], method: str, range_headers: dict[str, str]
) -> None:
    url, _resource, _handler_cls = events_server
    headers = {"If-Modified-Since": formatdate(1700000000, usegmt=True), **range_headers}
    with helpers.fetch(url, method, headers) as response:
        assert response.status == 304
        assert "Content-Range" not in response.headers
        assert response.read() == b""


@pytest.mark.parametrize(
    "headers",
    [
        {"If-Modified-Since": "invalid"},
        {"If-Modified-Since": formatdate(1699999999, usegmt=True)},
        {
            "If-Modified-Since": formatdate(1700000000, usegmt=True),
            "If-None-Match": '"unused"',
        },
    ],
)
def test_conditional_get_still_serves_range(
    events_server: tuple[str, Path, tp.Any], headers: dict[str, str]
) -> None:
    url, resource, _handler_cls = events_server
    with helpers.fetch(url, headers={"Range": "bytes=19-48", **headers}) as response:
        assert response.status == 206
        assert response.read() == resource.read_bytes()[19:49]


@pytest.mark.parametrize("events_server", ["external"], indirect=True)
@pytest.mark.parametrize(
    "if_range, status",
    [
        (formatdate(1700000000, usegmt=True), 206),
        (formatdate(1699999999, usegmt=True), 200),
        (formatdate(1700000001, usegmt=True), 200),
        ('"unknown-etag"', 200),
        ('W/"unknown-etag"', 200),
        ("invalid", 200),
    ],
)
def test_if_range_requires_exact_date(
    events_server: tuple[str, Path, tp.Any], if_range: str, status: int
) -> None:
    url, resource, _handler_cls = events_server
    with helpers.fetch(
        url, headers={"Range": "bytes=19-48", "If-Range": if_range}
    ) as response:
        assert response.status == status
        content = resource.read_bytes()
        assert response.read() == (content[19:49] if status == 206 else content)
        assert ("Content-Range" in response.headers) == (status == 206)


@pytest.mark.parametrize("swap", ["file", "directory", "grow"])
@pytest.mark.parametrize(
    "headers, partial",
    [
        ({"Range": "bytes=-8"}, True),
        ({}, False),
        ({"Range": "bytes=invalid"}, False),
        ({"Range": "bytes=-8", "If-Range": "invalid"}, False),
    ],
)
def test_response_uses_same_pinned_stream_and_bounds(
    events_server: tuple[str, Path, tp.Any],
    monkeypatch: pytest.MonkeyPatch,
    swap: str,
    headers: dict[str, str],
    partial: bool,
) -> None:
    url, resource, handler_cls = events_server
    content = resource.read_bytes()
    original_end_headers = handler_cls.end_headers
    original_copyfile = handler_cls.copyfile
    original_finish = handler_cls.finish
    finished = threading.Event()
    streams: list[tp.Any] = []
    positions: list[tuple[int, int]] = []

    def end_headers(handler: tp.Any) -> None:
        if swap == "file":
            resource.rename(resource.with_suffix(".original"))
            outside = resource.parent.parent / "outside.parquet"
            outside.write_bytes(b"not the authorized stream" * 100)
            resource.symlink_to(outside)
        elif swap == "directory":
            parent = resource.parent
            parent.rename(parent.with_name("original"))
            outside = parent.parent / "outside"
            outside.mkdir()
            (outside / resource.name).write_bytes(b"not the authorized stream" * 100)
            parent.symlink_to(outside, target_is_directory=True)
        else:
            with resource.open("ab") as stream:
                stream.write(b"must not be sent" * 100)
        original_end_headers(handler)

    def copyfile(handler: tp.Any, source: tp.Any, outputfile: tp.Any) -> None:
        streams.append(source)
        start = source.tell()
        original_copyfile(handler, source, outputfile)
        positions.append((start, source.tell()))

    def finish(handler: tp.Any) -> None:
        original_finish(handler)
        finished.set()

    monkeypatch.setattr(handler_cls, "end_headers", end_headers)
    monkeypatch.setattr(handler_cls, "copyfile", copyfile)
    monkeypatch.setattr(handler_cls, "finish", finish)
    start = len(content) - 8 if partial else 0
    with helpers.fetch(url, headers=headers) as response:
        assert response.status == (206 if partial else 200)
        if partial:
            assert response.headers["Content-Range"] == (
                f"bytes {start}-{len(content) - 1}/{len(content)}"
            )
        else:
            assert "Content-Range" not in response.headers
        assert response.headers["Content-Length"] == str(len(content) - start)
        assert response.read() == content[start:]
    assert finished.wait(5)
    assert positions == [(start, len(content))]
    assert len(streams) == 1
    assert streams[0].closed


@pytest.mark.parametrize("replacement", ["directory", "fifo", "symlink"])
def test_range_refuses_non_regular_or_linked_files(
    events_server: tuple[str, Path, tp.Any], replacement: str
) -> None:
    url, resource, _handler_cls = events_server
    resource.rename(resource.with_suffix(".original"))
    if replacement == "directory":
        resource.mkdir()
    elif replacement == "fifo":
        os.mkfifo(resource)
    else:
        resource.symlink_to(resource.with_suffix(".original"))
    assert helpers.status(url, headers={"Range": "bytes=19-48"}) == 404


@pytest.mark.parametrize(
    "method, status", [("GET", 206), ("HEAD", 200), ("GET", 304), ("GET", 416)]
)
def test_pinned_descriptor_closes_for_every_response(
    events_server: tuple[str, Path, tp.Any],
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    status: int,
) -> None:
    url, resource, handler_cls = events_server
    identity = resource.stat()
    original_fstat = os.fstat
    original_finish = handler_cls.finish
    descriptors: list[int] = []
    finished = threading.Event()

    def fstat(fd: int) -> os.stat_result:
        info = original_fstat(fd)
        if (info.st_dev, info.st_ino) == (identity.st_dev, identity.st_ino):
            descriptors.append(fd)
        return info

    def finish(handler: tp.Any) -> None:
        original_finish(handler)
        finished.set()

    monkeypatch.setattr(os, "fstat", fstat)
    monkeypatch.setattr(handler_cls, "finish", finish)
    headers = {"Range": "bytes=19-48"}
    if status == 304:
        headers["If-Modified-Since"] = formatdate(1700000000, usegmt=True)
    elif status == 416:
        headers["Range"] = "bytes=999999-"
    with helpers.fetch(url, method, headers) as response:
        assert response.status == status
        response.read()
    assert finished.wait(5)
    assert len(descriptors) == 1
    with pytest.raises(OSError):
        original_fstat(descriptors[0])


@pytest.mark.parametrize("headers", [{"Range": "bytes=0-0"}, {}])
def test_parent_symlink_swap_before_open_is_refused(
    events_server: tuple[str, Path, tp.Any],
    monkeypatch: pytest.MonkeyPatch,
    headers: dict[str, str],
) -> None:
    url, resource, handler_cls = events_server
    original_translate = handler_cls.translate_path
    swapped = False

    def translate(handler: tp.Any, path: str) -> str:
        nonlocal swapped
        target = original_translate(handler, path)
        if not swapped:
            parent = resource.parent
            parent.rename(parent.with_name("original"))
            outside = parent.parent / "outside"
            outside.mkdir()
            (outside / resource.name).write_bytes(b"not authorized")
            parent.symlink_to(outside, target_is_directory=True)
            swapped = True
        return target

    monkeypatch.setattr(handler_cls, "translate_path", translate)
    assert helpers.status(url, headers=headers) == 404
    assert swapped


def test_parquet_trailing_slash_is_not_a_file(
    events_server: tuple[str, Path, tp.Any],
) -> None:
    url, _resource, _handler_cls = events_server
    assert helpers.status(url + "/") == 404
