# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import base64
import contextlib
import json
import os
import typing as tp
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from helpers import edit_record
from lxml import html

from neuralreport import (
    _output,
    _utils,
    cache_graph,
    cache_urls,
    combine,
    single_file,
)
from neuralreport.cli import _export


@pytest.fixture
def sources(tmp_path):
    output, cache = tmp_path / "reports", tmp_path / "cache"
    (output / "study").mkdir(parents=True)
    paths = []
    for task in ("a", "b"):
        folder = cache / task
        folder.mkdir(parents=True)
        for name in ("score.svg", "secret.html", "secret.svg"):
            (folder / name).write_text(
                f'<svg xmlns="http://www.w3.org/2000/svg"><text>{task}-{name}</text></svg>',
                encoding="utf-8",
            )
        (folder / "secret.png").write_bytes(f"{task}-secret.png".encode())
        path = output / "study" / f"study_{task}_validation.html"
        path.write_text(
            '<html><body><main><section class="report-section" id="decoding">'
            '<h2>Decoding</h2></section><section class="report-section" id="encoding">'
            f'<h2>Encoding</h2><img src="../_cache/{task}/score.svg"></section>'
            '<section class="report-section" id="validation-configuration">'
            '<h2>Configuration</h2><code id="merged-config-toml">'
            'study_name = "Test2023Meg"\n[decoding]\n[encoding]\n'
            "</code></section></main></body></html>",
            encoding="utf-8",
        )
        record = {
            "task": task,
            "generated_at": "2026-11-13T12:00:00Z",
            "invocation_id": "synthetic",
            "effective_query": None,
            "analyses": {"decoding": {"n_subjects_scored": 1}},
            "index": {
                "study": "Test2023Meg",
                "report": path.relative_to(output).as_posix(),
                "figures": {"decoding": f"../_cache/{task}/score.svg"},
            },
            "cache_deps": {
                "cache_root": cache_graph.cache_root_id(cache),
                "top_level": [task],
            },
        }
        _utils.record_path_for(path).write_text(json.dumps(record), encoding="utf-8")
        paths.append(path)
    return output, cache, paths


_PAYLOADS = {  # markup referencing a secret file, by resource kind
    "raster": '<img src="{prefix}/secret.png">',
    "svg": '<img src="{prefix}/secret.svg">',
    "surface": '<div class="task-panel"><iframe src="{prefix}/secret.html"></iframe></div>',
    "plotly": '<div class="figure-toolbar"><button data-src="{prefix}/secret.svg"></button>'
    '</div><div class="plotly-graph-div"></div>',
    "css": '<p style="background:url({prefix}/secret.png)">metric</p>',
}


def _payload(kind: str, prefix: str = "../_cache/b") -> str:
    return _PAYLOADS[kind].format(prefix=prefix)


@pytest.fixture
def reads(monkeypatch) -> list[str]:
    """Names of the files read through ``_output.read_bytes_at``."""
    names: list[str] = []
    read = _output.read_bytes_at

    def spy(fd, name):
        names.append(name)
        return read(fd, name)

    monkeypatch.setattr(_output, "read_bytes_at", spy)
    return names


@pytest.fixture
def read_dirs(monkeypatch) -> list[Path]:
    """Directories of the files read through ``_output.read_bytes_at`` (Linux /proc)."""
    directories: list[Path] = []
    read = _output.read_bytes_at

    def spy(fd, name):
        directories.append(Path(os.readlink(f"/proc/self/fd/{fd}")))
        return read(fd, name)

    monkeypatch.setattr(_output, "read_bytes_at", spy)
    return directories


@pytest.fixture
def external_authority_forbidden(monkeypatch) -> mock.Mock:
    """``_external_cache_tops``, failing if anything asks for external authority."""
    tops = mock.Mock(side_effect=AssertionError("external cache authority requested"))
    monkeypatch.setattr(cache_urls, "_external_cache_tops", tops)
    return tops


def _images(page: str) -> list[bytes]:
    """Decoded bytes of every ``<img>`` data URI in *page*."""
    return [
        base64.b64decode(src.split(",", 1)[1])
        for src in html.fromstring(page).xpath("//img/@src")
    ]


def _add_section(path: Path, kind: str) -> None:
    path.write_text(
        path.read_text("utf8").replace(
            "</main>",
            '<section class="report-section" id="extra"><h2>Extra</h2>'
            + _payload(kind)
            + "</section></main>",
        ),
        encoding="utf8",
    )


def _combine(output: Path, paths: list[Path], **options: tp.Any) -> Path:
    dest = output / "study" / "combined_validation.html"
    combine.combine_reports(paths, dest, served_root=output, **options)
    return dest


@contextlib.contextmanager
def _edit_html(path: Path) -> tp.Iterator[tp.Any]:
    tree = html.fromstring(path.read_text("utf8"))
    yield tree
    path.write_text(html.tostring(tree, encoding="unicode"), encoding="utf8")


def _swap_after_resolve(monkeypatch, materialized: Path, target: Path | None = None):
    """Unlink *materialized* (relinked to *target*) once ``_resolve`` returns it.

    Returns the list holding ``True`` once the swap happened.
    """
    resolve = single_file._resolve
    changed: list[bool] = []

    def substitute(*args):
        result = resolve(*args)
        if result == materialized and not changed:
            changed.append(True)
            materialized.unlink()
            if target is not None:
                materialized.symlink_to(target)
        return result

    monkeypatch.setattr(single_file, "_resolve", substitute)
    return changed


@pytest.mark.parametrize("configuration", ["argument", "environment"])
@pytest.mark.parametrize("kind", ["css", "plotly", "raster", "surface", "svg"])
def test_single_source_cannot_read_undeclared_cache_top(
    sources, monkeypatch, reads, configuration, kind
):
    output, cache, paths = sources
    path = paths[0]
    path.write_text(
        path.read_text("utf8").replace("</main>", _payload(kind) + "</main>"),
        encoding="utf8",
    )
    options = {"cache_dir": cache} if configuration == "argument" else {}
    if configuration == "environment":
        monkeypatch.setenv("NEURALREPORT_CACHE_DIR", str(cache))
    result = single_file.build_single_file_html(path, served_root=output, **options)
    assert b"a-score.svg" in _images(result)[0]
    assert not any(name.startswith("secret.") for name in reads)
    assert "b-secret" not in result


@pytest.mark.parametrize(
    "prefix",
    ["../_cache/%62", "../_cache/%2562", "../_cache/a/../b", "../_cache/a/%252e%252e/b"],
)
def test_encoded_and_traversal_cache_tops_are_checked_after_normalization(
    sources, reads, prefix
):
    output, cache, paths = sources
    paths[0].write_text(
        "<html><body>" + _payload("raster", prefix) + "</body></html>", encoding="utf8"
    )
    result = single_file.build_single_file_html(
        paths[0], served_root=output, cache_dir=cache
    )
    assert not html.fromstring(result).xpath("//img")
    assert "secret.png" not in reads


@pytest.mark.parametrize("api", ["builder", "cli", "writer"])
@pytest.mark.parametrize(
    "problem,configuration",
    [
        ("deps", "argument"),
        ("deps-missing", "environment"),
        ("identity", "argument"),
        ("identity", "environment"),
        ("index", "argument"),
        ("json", "environment"),
        ("missing", "argument"),
        ("object", "environment"),
        ("symlink", "argument"),
        ("top-entry", "environment"),
        ("top-missing", "argument"),
        ("tops", "environment"),
    ],
)
def test_external_entrypoints_require_valid_source_authority(
    sources, tmp_path, monkeypatch, configuration, api, problem
):
    output, cache, paths = sources
    path = paths[0]
    record_path = _utils.record_path_for(path)
    if problem == "missing":
        record_path.unlink()
    elif problem == "json":
        record_path.write_text("{", encoding="utf8")
    elif problem == "object":
        record_path.write_text("[]", encoding="utf8")
    elif problem == "symlink":
        target = tmp_path / "record.json"
        target.write_bytes(record_path.read_bytes())
        record_path.unlink()
        record_path.symlink_to(target)
    else:
        with edit_record(path) as record:
            if problem == "index":
                record["index"]["report"] = paths[1].relative_to(output).as_posix()
            elif problem == "identity":
                record["cache_deps"]["cache_root"] = cache_graph.cache_root_id(
                    tmp_path / "other"
                )
            elif problem == "deps":
                record["cache_deps"] = []
            elif problem == "deps-missing":
                del record["cache_deps"]
            elif problem == "tops":
                record["cache_deps"]["top_level"] = "a"
            elif problem == "top-missing":
                del record["cache_deps"]["top_level"]
            else:
                record["cache_deps"]["top_level"] = ["a", "../b"]
    resource = mock.Mock(
        side_effect=AssertionError("Invalid authority must fail before resource reads")
    )
    monkeypatch.setattr(single_file, "_read_resource", resource)
    cache_dir = cache if configuration == "argument" else None
    if configuration == "environment":
        monkeypatch.setenv("NEURALREPORT_CACHE_DIR", str(cache))
    dest = tmp_path / "dest"
    if api == "cli":
        writer = mock.Mock(wraps=single_file.write_single_file)
        monkeypatch.setattr(single_file, "write_single_file", writer)
        result = _export._convert_single_file(
            SimpleNamespace(path=path, rel_path="study/" + path.name),
            str(dest),
            output,
            cache_dir=None if cache_dir is None else str(cache_dir),
        )
        assert result["error"] is not None
        assert result["path"] is None
        msg = "the CLI hands the resolved cache to the writer, whose check fails"
        assert writer.call_args.kwargs["cache_dir"] == str(cache.resolve()), msg
    else:
        with pytest.raises(RuntimeError):
            if api == "writer":
                single_file.write_single_file(
                    path, dest_dir=dest, served_root=output, cache_dir=cache_dir
                )
            else:
                single_file.build_single_file_html(
                    path, served_root=output, cache_dir=cache_dir
                )
    resource.assert_not_called()
    assert not dest.exists()


@pytest.mark.parametrize("kind", ["css", "plotly", "raster", "surface", "svg"])
def test_combination_cannot_lend_other_source_cache_authority(sources, reads, kind):
    output, cache, paths = sources
    _add_section(paths[0], kind)
    dest = _combine(output, paths, cache_dir=cache)
    result = single_file.build_single_file_html(dest, served_root=output, cache_dir=cache)
    for name in ("secret.svg", "secret.html", "secret.png"):
        assert name not in reads
    decoded = b" ".join(_images(result))
    assert b"a-score.svg" in decoded and b"b-score.svg" in decoded
    assert b"b-secret" not in decoded


def test_required_decoding_figure_cannot_borrow_other_source_authority(sources):
    output, cache, paths = sources
    with edit_record(paths[0]) as record:
        record["index"]["figures"]["decoding"] = "../_cache/b/score.svg"
    with pytest.raises(FileNotFoundError, match="cached decoding figure"):
        _combine(output, paths, cache_dir=cache)
    assert not (output / "study" / "combined_validation.html").exists()


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("layout", ["tabs", "flat"])
def test_offline_combined_page_uses_each_validated_source_not_union(
    sources, reads, nested, layout
):
    output, cache, paths = sources
    dest = _combine(output, paths, cache_dir=cache)
    payload = _payload("raster")
    if nested:
        payload = '<div data-task-panel="b">' + payload + "</div>"
    with _edit_html(dest) as tree:
        tree.xpath('//*[@data-task-panel="a"]')[0].append(html.fromstring(payload))
    reads.clear()  # only the export's reads
    with pytest.raises(RuntimeError, match="rebuild the combined report"):
        single_file.build_single_file_html(
            dest, served_root=output, cache_dir=cache, layout=layout
        )
    assert "secret.png" not in reads
    assert "score.svg" not in reads


@pytest.mark.parametrize("kind", ["raster", "surface"])
@pytest.mark.parametrize("tamper", ["content", "keys"])
def test_combined_panel_tampering_fails_before_external_reads(
    sources, reads, kind, tamper
):
    output, cache, paths = sources
    if kind == "raster":
        _add_section(paths[0], kind)
    dest = _combine(output, paths, cache_dir=cache)
    with _edit_html(dest) as tree:
        panels = tree.xpath("//main/section[@id='results']/div/div[@data-task-panel]")
        if kind == "surface" or tamper == "content":
            panels[0].append(html.fromstring(_payload(kind)))
        if tamper == "keys":
            panels[0].set("data-task-panel", "b")
            panels[1].set("data-task-panel", "a")
        else:
            panels[1].append(html.fromstring(_payload(kind)))
    reads.clear()  # only the export's reads
    error = None
    try:
        single_file.build_single_file_html(dest, served_root=output, cache_dir=cache)
    except RuntimeError as exc:
        error = exc
    assert not any(name.startswith("secret.") for name in reads), reads
    assert error is not None and "rebuild" in str(error).lower()
    assert "score.svg" not in reads


@pytest.mark.parametrize("kind", ["raster", "surface"])
def test_combined_page_outside_panels_has_no_external_authority(sources, reads, kind):
    output, cache, paths = sources
    dest = _combine(output, paths, cache_dir=cache)
    with _edit_html(dest) as tree:
        tree.xpath("//body")[0].append(html.fromstring(_payload(kind, "../_cache/a")))
    result = single_file.build_single_file_html(dest, served_root=output, cache_dir=cache)
    assert not any(name.startswith("secret.") for name in reads), reads
    assert base64.b64encode(b"a-secret.png").decode() not in result


@pytest.mark.parametrize("invalid_source", [0, 1])
@pytest.mark.parametrize("digest", [None, "incorrect", "missing", []])
def test_combined_panel_requires_trusted_digest(
    sources, monkeypatch, invalid_source, digest
):
    output, cache, paths = sources
    dest = _combine(output, paths, cache_dir=cache)
    with edit_record(dest) as record:
        entry = record["sources"][invalid_source]
        if digest == "missing":
            entry.pop("panel_sha256", None)
        else:
            entry["panel_sha256"] = digest
    resource = mock.Mock(
        side_effect=AssertionError("Unbound panels must not read external resources")
    )
    monkeypatch.setattr(single_file, "_read_resource", resource)
    with pytest.raises(RuntimeError, match="rebuild the combined report"):
        single_file.build_single_file_html(dest, served_root=output, cache_dir=cache)
    resource.assert_not_called()


def test_combined_panel_digest_survives_equivalent_serialization(sources):
    output, cache, paths = sources
    dest = _combine(output, paths, cache_dir=cache)
    with _edit_html(dest) as tree:
        panels = tree.xpath("//main/section[@id='results']/div/div[@data-task-panel]")
        for panel in panels:
            for el in panel.iter():
                attributes = list(el.attrib.items())
                el.attrib.clear()
                el.attrib.update(reversed(attributes))
        panels[0].addprevious(panels[1])
    result = single_file.build_single_file_html(dest, served_root=output, cache_dir=cache)
    decoded = b" ".join(_images(result))
    assert b"a-score.svg" in decoded and b"b-score.svg" in decoded


@pytest.mark.parametrize("invalid_source", [0, 1])
@pytest.mark.parametrize("problem", ["identity", "missing", "tops"])
def test_combined_offline_reads_revalidate_each_source_record(
    sources, read_dirs, invalid_source, problem
):
    output, cache, paths = sources
    dest = _combine(output, paths, cache_dir=cache)
    if problem == "missing":
        _utils.record_path_for(paths[invalid_source]).unlink()
    else:
        with edit_record(paths[invalid_source]) as record:
            if problem == "identity":
                record["cache_deps"]["cache_root"] = "invalid"
            else:
                record["cache_deps"]["top_level"] = None
    read_dirs.clear()  # only the export's reads
    with pytest.raises(RuntimeError):
        single_file.build_single_file_html(dest, served_root=output, cache_dir=cache)
    assert cache / ("a", "b")[invalid_source] not in read_dirs
    if invalid_source == 1 and problem != "missing":
        assert cache / "a" in read_dirs


def test_empty_source_dependencies_grant_no_external_reads(sources, monkeypatch):
    output, cache, paths = sources
    with edit_record(paths[0]) as record:
        record["cache_deps"]["top_level"] = []
    resource = mock.Mock(
        side_effect=AssertionError("Empty dependencies must not read the cache")
    )
    monkeypatch.setattr(single_file, "_read_resource", resource)
    result = single_file.build_single_file_html(
        paths[0], served_root=output, cache_dir=cache
    )
    assert not html.fromstring(result).xpath("//img")
    resource.assert_not_called()


def _convert_page(api, path, output, destination, cache_dir=None):
    if api == "builder":
        return single_file.build_single_file_html(
            path, served_root=output, cache_dir=cache_dir
        )
    if api == "cli":
        row = _export._convert_single_file(
            SimpleNamespace(path=path, rel_path=path.relative_to(output).as_posix()),
            str(destination),
            output,
            cache_dir=None if cache_dir is None else str(cache_dir),
        )
        assert row["error"] is None, row["error"]
        return (
            destination / path.relative_to(output).with_name(path.stem + ".single.html")
        ).read_text("utf8")
    result = single_file.write_single_file(
        path, dest_dir=destination, served_root=output, cache_dir=cache_dir
    )
    return result.read_text("utf8")


@pytest.mark.parametrize("api", ["builder", "cli", "writer"])
@pytest.mark.parametrize(
    "kind,metadata,configuration,prefix",
    [
        ("plotly", "colocated", "argument", "../.cache/_cache"),
        ("plotly", "external", "environment", "../%2ecache/_cache"),
        ("plotly", "missing", "argument", "../%2ecache/_cache"),
        ("raster", "colocated", "environment", "../.cache/_cache"),
        ("raster", "external", "argument", "../%2ecache/_cache"),
        ("raster", "missing", "environment", "../%2ecache/_cache"),
        ("surface", "colocated", "argument", "../%2ecache/_cache"),
        ("surface", "external", "environment", "../.cache/_cache"),
        ("surface", "missing", "argument", "../.cache/_cache"),
        ("svg", "colocated", "environment", "../%2ecache/_cache"),
        ("svg", "external", "argument", "../.cache/_cache"),
        ("svg", "missing", "environment", "../.cache/_cache"),
    ],
)
def test_local_only_report_does_not_require_external_authority(
    sources,
    monkeypatch,
    external_authority_forbidden,
    configuration,
    prefix,
    api,
    kind,
    metadata,
):
    output, cache, paths = sources
    local = output / ".cache" / "_cache"
    local.mkdir(parents=True)
    svg = '<svg xmlns="http://www.w3.org/2000/svg"><text>local sentinel</text></svg>'
    (local / "secret.png").write_bytes(b"local sentinel")
    for name in ("secret.html", "secret.svg"):
        (local / name).write_text(svg, encoding="utf8")
    path = paths[0]
    path.write_text(
        "<html><body><p>Text mentions _cache/unused</p>"
        + _payload(kind, prefix)
        + "</body></html>",
        encoding="utf8",
    )
    if metadata == "missing":
        _utils.record_path_for(path).unlink()
    elif metadata == "colocated":
        with edit_record(path) as record:
            record["cache_deps"]["cache_root"] = cache_graph.cache_root_id(
                output / ".cache"
            )
    cache_dir = cache if configuration == "argument" else None
    if configuration == "environment":
        monkeypatch.setenv("NEURALREPORT_CACHE_DIR", str(cache))
    result = _convert_page(api, path, output, output.parent / "copies", cache_dir)
    assert (
        "local sentinel" in result
        or base64.b64encode(b"local sentinel").decode() in result
        or b"local sentinel" in b" ".join(_images(result))
    )
    assert not external_authority_forbidden.called, (
        "Local resources must not request external authority"
    )


@pytest.mark.parametrize("api", ["builder", "cli", "writer"])
@pytest.mark.parametrize("kind", ["raster", "svg"])
def test_materialized_cache_precedes_external_environment(
    sources, monkeypatch, external_authority_forbidden, api, kind
):
    output, cache, paths = sources
    folder = output / "_cache" / "a"
    folder.mkdir(parents=True)
    (folder / "secret.png").write_bytes(b"materialized sentinel")
    (folder / "secret.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><text>materialized sentinel</text></svg>',
        encoding="utf8",
    )
    paths[0].write_text(
        "<html><body>" + _payload(kind, "../_cache/a") + "</body></html>", encoding="utf8"
    )
    _utils.record_path_for(paths[0]).unlink()
    monkeypatch.setenv("NEURALREPORT_CACHE_DIR", str(cache))
    result = _convert_page(api, paths[0], output, output.parent / "copies")
    assert b"materialized sentinel" in _images(result)[0]
    assert not external_authority_forbidden.called, (
        "Materialized resources must stay local"
    )


def test_local_only_combine_does_not_require_external_authority(
    sources, monkeypatch, external_authority_forbidden
):
    output, cache, paths = sources
    local = output / ".cache"
    local.mkdir()
    (local / "score.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><text>local score</text></svg>',
        encoding="utf8",
    )
    for path in paths:
        path.write_text(
            path.read_text("utf8")
            .replace("../_cache/a/", "../.cache/")
            .replace("../_cache/b/", "../.cache/"),
            encoding="utf8",
        )
        with edit_record(path) as record:
            record["index"]["figures"]["decoding"] = "../.cache/score.svg"
            record["cache_deps"]["cache_root"] = cache_graph.cache_root_id(local)
    monkeypatch.setenv("NEURALREPORT_CACHE_DIR", str(cache))
    dest = _combine(output, paths)
    result = single_file.build_single_file_html(dest, served_root=output)
    assert b"local score" in b" ".join(_images(result))
    msg = "Local-only combine must not request external authority"
    assert not external_authority_forbidden.called, msg


@pytest.mark.parametrize("layout", ["flat", "tabs"])
@pytest.mark.parametrize("tamper", [False, True])
def test_late_external_read_binds_original_panel_before_local_transforms(
    sources, reads, layout, tamper
):
    output, cache, paths = sources
    local = output / ".cache"
    local.mkdir()
    (local / "local.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><text>local transform</text></svg>',
        encoding="utf8",
    )
    paths[0].write_text(
        paths[0]
        .read_text("utf8")
        .replace(
            "<h2>Encoding</h2>",
            '<h2>Encoding</h2><div class="figure-toolbar"><button data-src="../.cache/local.svg"></button></div><div>local plot</div>',
        ),
        encoding="utf8",
    )
    dest = _combine(output, paths, cache_dir=cache)
    if tamper:
        with _edit_html(dest) as tree:
            tree.xpath('//*[@data-task-panel="a"]')[0].append(
                html.fromstring(_payload("raster"))
            )
    reads.clear()  # only the export's reads
    if tamper:
        with pytest.raises(RuntimeError, match="rebuild"):
            single_file.build_single_file_html(
                dest, served_root=output, cache_dir=cache, layout=layout
            )
        assert "score.svg" not in reads
    else:
        result = single_file.build_single_file_html(
            dest, served_root=output, cache_dir=cache, layout=layout
        )
        assert "local transform" in result
        assert "score.svg" in reads


@pytest.mark.parametrize("kind", ["plotly", "raster", "surface", "svg"])
@pytest.mark.parametrize("prefix", ["../_cache/b", "../%255fcache/a/%252e%252e/b"])
@pytest.mark.parametrize("metadata", ["identity", "missing"])
def test_mixed_local_and_virtual_reads_require_external_authority(
    sources, monkeypatch, read_dirs, kind, prefix, metadata
):
    output, cache, paths = sources
    local = output / ".cache"
    local.mkdir()
    (local / "local.png").write_bytes(b"local image")
    paths[0].write_text(
        '<html><body><img src="../.cache/local.png">'
        + _payload(kind, prefix)
        + "</body></html>",
        encoding="utf8",
    )
    if metadata == "missing":
        _utils.record_path_for(paths[0]).unlink()
    else:
        with edit_record(paths[0]) as record:
            record["cache_deps"]["cache_root"] = cache_graph.cache_root_id(local)
    monkeypatch.setenv("NEURALREPORT_CACHE_DIR", str(cache))
    with pytest.raises(RuntimeError):
        single_file.build_single_file_html(paths[0], served_root=output)
    assert [path for path in read_dirs if cache in path.parents] == []


@pytest.mark.parametrize("replacement", ["missing", "symlink"])
@pytest.mark.parametrize("metadata", ["missing", "valid"])
def test_materialized_replacement_rechecks_external_authority(
    sources, monkeypatch, metadata, replacement
):
    output, cache, paths = sources
    materialized = output / "_cache" / "a" / "secret.png"
    materialized.parent.mkdir(parents=True)
    materialized.write_bytes(b"materialized image")
    paths[0].write_text(
        '<html><body><img src="../_cache/a/secret.png"></body></html>', encoding="utf8"
    )
    if metadata == "missing":
        _utils.record_path_for(paths[0]).unlink()
    monkeypatch.setenv("NEURALREPORT_CACHE_DIR", str(cache))
    target = cache / "b" / "secret.png" if replacement == "symlink" else None
    changed = _swap_after_resolve(monkeypatch, materialized, target)
    if metadata == "missing" and replacement == "missing":
        with pytest.raises(RuntimeError):
            single_file.build_single_file_html(paths[0], served_root=output)
    else:
        result = single_file.build_single_file_html(paths[0], served_root=output)
        images = _images(result)
        if replacement == "symlink":
            assert not images
        else:
            assert images[0] == b"a-secret.png"
        assert base64.b64encode(b"b-secret.png").decode() not in result
    assert changed


def test_non_reading_virtual_references_do_not_request_authority(
    sources, monkeypatch, external_authority_forbidden
):
    output, cache, paths = sources
    paths[0].write_text(
        '<html><body><p style="background:url(../_cache/b/secret.png)">metric _cache/b/secret.png</p><button data-src="../_cache/b/secret.svg">Not a figure toolbar</button></body></html>',
        encoding="utf8",
    )
    _utils.record_path_for(paths[0]).unlink()
    monkeypatch.setenv("NEURALREPORT_CACHE_DIR", str(cache))
    assert "metric" in single_file.build_single_file_html(paths[0], served_root=output)
    msg = "Non-reading references cannot require cache authority"
    assert not external_authority_forbidden.called, msg


@pytest.mark.parametrize("api", ["builder", "writer"])
@pytest.mark.parametrize("kind", ["plotly", "raster", "surface", "svg"])
@pytest.mark.parametrize("metadata", ["identity", "missing"])
def test_authority_failure_after_materialized_resolution_is_not_omitted(
    sources, monkeypatch, api, kind, metadata
):
    output, cache, paths = sources
    folder = output / "_cache" / "a"
    folder.mkdir(parents=True)
    name = {
        "plotly": "secret.svg",
        "raster": "secret.png",
        "surface": "secret.html",
        "svg": "secret.svg",
    }[kind]
    materialized = folder / name
    materialized.write_bytes(b"materialized")
    paths[0].write_text(
        "<html><body>" + _payload(kind, "../_cache/a") + "</body></html>", encoding="utf8"
    )
    if metadata == "missing":
        _utils.record_path_for(paths[0]).unlink()
    else:
        with edit_record(paths[0]) as record:
            record["cache_deps"]["cache_root"] = cache_graph.cache_root_id(
                output / ".cache"
            )
    monkeypatch.setenv("NEURALREPORT_CACHE_DIR", str(cache))
    changed = _swap_after_resolve(monkeypatch, materialized)
    copies = output.parent / "copies"
    with pytest.raises(RuntimeError, match="authority|cache identity"):
        _convert_page(api, paths[0], output, copies)
    assert changed and not copies.exists()


@pytest.mark.parametrize("api", ["builder", "writer"])
@pytest.mark.parametrize("kind", ["surface", "svg"])
@pytest.mark.parametrize("layout", ["flat", "tabs"])
def test_panel_digest_failure_after_materialized_resolution_propagates(
    sources, monkeypatch, api, kind, layout
):
    output, cache, paths = sources
    dest = _combine(output, paths, cache_dir=cache)
    with _edit_html(dest) as tree:
        panel = tree.xpath('//*[@data-task-panel="a"]')[0]
        panel.append(html.fromstring(_payload(kind, "../_cache/a")))
    for task in ("a", "b"):
        folder = output / "_cache" / task
        folder.mkdir(parents=True)
        (folder / "score.svg").write_text(
            '<svg xmlns="http://www.w3.org/2000/svg"/>', encoding="utf8"
        )
    materialized = (
        output / "_cache" / "a" / ("secret.html" if kind == "surface" else "secret.svg")
    )
    materialized.write_bytes(b"materialized")
    monkeypatch.setenv("NEURALREPORT_CACHE_DIR", str(cache))
    changed = _swap_after_resolve(monkeypatch, materialized)
    copies = output.parent / "copies"
    with pytest.raises(RuntimeError, match="rebuild"):
        if api == "builder":
            single_file.build_single_file_html(dest, served_root=output, layout=layout)
        else:
            single_file.write_single_file(
                dest, dest_dir=copies, served_root=output, layout=layout
            )
    assert changed and not copies.exists()


_SVG = '<svg xmlns="http://www.w3.org/2000/svg"><text>{}</text></svg>'


@pytest.mark.parametrize(
    "page, name, original, secret, marker, swap_images",
    [
        (
            '<html><body><img src="../_cache/a/image.png"></body></html>',
            "image.png",
            b"original",
            b"outside-secret",
            base64.b64encode(b"original").decode(),
            [b"original"],
        ),
        (
            '<html><head><style id="report-style"></style></head><body>'
            '<section class="report-section"><div class="figure-toolbar">'
            '<button data-src="../_cache/a/image.svg">Download</button></div>'
            "<div>figure</div></section></body></html>",
            "image.svg",
            _SVG.format("cache-score").encode(),
            _SVG.format("outside-secret").encode(),
            "cache-score",
            [],
        ),
    ],
    ids=["img", "toolbar"],
)
@pytest.mark.parametrize("kind", ["directory", "file", "swap"])
def test_declared_external_resources_remain_no_follow(
    sources,
    tmp_path,
    monkeypatch,
    page,
    name,
    original,
    secret,
    marker,
    swap_images,
    kind,
):
    output, cache, paths = sources
    (cache / "a" / name).write_bytes(original)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / name).write_bytes(secret)
    if kind == "file":
        (cache / "a" / name).unlink()
        (cache / "a" / name).symlink_to(outside / name)
    elif kind == "directory":
        (cache / "a").rename(cache / "saved")
        (cache / "a").symlink_to(outside, target_is_directory=True)
    else:
        read = _output.read_bytes_at

        def swap(fd, read_name):
            if read_name == name:
                (cache / "a").rename(cache / "saved")
                (cache / "a").symlink_to(outside, target_is_directory=True)
            return read(fd, read_name)

        monkeypatch.setattr(_output, "read_bytes_at", swap)
    paths[0].write_text(page, encoding="utf8")
    result = single_file.build_single_file_html(
        paths[0], served_root=output, cache_dir=cache
    )
    msg = "only the descriptor opened before the swap is read"
    assert (marker in result) is (kind == "swap"), msg
    assert _images(result) == (swap_images if kind == "swap" else [])
    assert "outside-secret" not in result
    assert base64.b64encode(secret).decode() not in result
    assert "../_cache/" not in result
