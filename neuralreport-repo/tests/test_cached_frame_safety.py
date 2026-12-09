# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Cached HTML is inert input data, never an executable combined iframe."""

import base64
import os
from pathlib import Path
from unittest.mock import Mock

import pytest
from lxml import html
from test_combine import source

from neuralreport import combine, runner
from neuralreport._utils import record_path_for
from neuralreport.plots.encoding import _brain_comparison_html


@pytest.fixture
def context(tmp_path: Path):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    cached = tmp_path / ".cache" / "frame.html"
    output = tmp_path / "study" / "combined_validation.html"
    return tmp_path, paths, combine._load(paths[0], tmp_path), cached, output


def _prepare(context, payload):
    _root, _paths, original, _cached, output = context
    return combine._prepare(
        html.fromstring('<section id="frames"><h2>Results</h2>' + payload + "</section>"),
        original,
        output,
        "video",
    )


def _svg(label="safe"):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><title>{label}</title><rect width="10" height="10"/></svg>'


def _image_text(node):
    (url,) = node.xpath(".//img/@data-task-src")
    assert url.startswith("data:image/")
    return base64.b64decode(url.split(",", 1)[1]).decode()


@pytest.mark.parametrize(
    "script",
    [
        "<script>window.parent.attack()</script>",
        '<img src="https://evil.test/tracker" onerror="attack()">',
        '<iframe src="https://evil.test/frame"></iframe><meta http-equiv="refresh" content="0;url=https://evil.test">',
    ],
)
def test_cached_html_only_sanitized_svg_survives(context, script):
    _root, _paths, _original, cached, _output = context
    cached.write_text(
        "<html><body>"
        + script
        + _svg()
        + '<script src="https://evil.test/code.js"></script></body></html>',
        encoding="utf8",
    )
    original = cached.read_bytes()
    node = _prepare(
        context, '<iframe src="../.cache/frame.html" srcdoc="attack()"></iframe>'
    )
    image = _image_text(node)
    assert "safe" in image and "evil.test" not in image and "attack()" not in image
    assert not node.xpath(".//iframe|.//script|.//object|.//embed")
    assert cached.read_bytes() == original


def test_cached_svg_handlers_fetches_and_html_are_removed(context):
    _root, _paths, _original, cached, _output = context
    cached.write_text(
        "<html>"
        + """<svg xmlns="http://www.w3.org/2000/svg" onload="attack()">
      <script>attack()</script><foreignObject><div>attack</div></foreignObject>
      <image href="https://evil.test/x"/><rect fill="url(https://evil.test/paint)"/>
      <animate attributeName="href" to="javascript:attack()"/><path d="M0 0L1 1"/>
      </svg></html>""",
        encoding="utf8",
    )
    image = _image_text(_prepare(context, '<iframe src="../.cache/frame.html"></iframe>'))
    assert "<path" in image
    assert "attack" not in image and "evil.test" not in image


def test_no_safe_cached_image_is_explicitly_omitted(context):
    _root, _paths, _original, cached, _output = context
    cached.write_text(
        '<html><script>attack()</script><img src="https://evil.test/tracker"></html>',
        encoding="utf8",
    )
    node = _prepare(context, '<iframe src="../.cache/frame.html"></iframe>')
    assert not node.xpath(".//iframe|.//img|.//script")
    assert "no safe static image" in node.text_content()


def test_realistic_decoding_toolbar_twin_takes_precedence(context):
    root, paths, _original, _cached, output = context
    cached = root / ".cache" / "decoding.html"
    cached.write_text(
        '<html><div class="plotly-graph-div"></div><script>Plotly.newPlot("plot",[])</script></html>',
        encoding="utf8",
    )
    (root / ".cache" / "decoding.svg").write_text(_svg("decoding curve"), encoding="utf8")
    paths[0].write_text(
        paths[0]
        .read_text("utf8")
        .replace(
            '<div id="duplicate-figure">',
            '<div class="figure-toolbar"><button data-src="../.cache/decoding.svg"></button></div><div id="duplicate-figure">',
        ),
        encoding="utf8",
    )
    originals = {
        p: p.read_bytes() for path in paths for p in (path, record_path_for(path))
    }
    combine.combine_reports(paths, output, served_root=root)
    tree = html.fromstring(output.read_text("utf8"))
    assert not tree.xpath("//iframe|//main//script")
    images = tree.xpath('//img[contains(@class,"cached-decoding-frame")]/@data-task-src')
    assert len(images) == 2
    assert all(
        "decoding curve" in base64.b64decode(url.split(",", 1)[1]).decode()
        for url in images
    )
    assert all(path.read_bytes() == content for path, content in originals.items())


def test_toolbar_svg_different_name_from_html_is_used(context):
    root, _paths, _original, cached, _output = context
    cached.write_text("<html><script>attack()</script></html>", encoding="utf8")
    (root / ".cache" / "curve.svg").write_text(_svg("toolbar twin"), encoding="utf8")
    node = _prepare(
        context,
        '<div class="figure-toolbar"><button data-src="../.cache/curve.svg"></button></div><iframe src="../.cache/frame.html"></iframe>',
    )
    assert "toolbar twin" in _image_text(node)


@pytest.mark.parametrize("target", ["outside", "inside"])
def test_cached_html_symlink_never_followed(context, tmp_path, target):
    root, _paths, _original, cached, _output = context
    linked = (tmp_path if target == "outside" else root / ".cache") / "linked.html"
    linked.write_text(_svg("must not read target"), encoding="utf8")
    cached.symlink_to(linked)
    node = _prepare(context, '<iframe src="../.cache/frame.html"></iframe>')
    assert not node.xpath(".//iframe|.//img")
    assert "no safe static image" in node.text_content()


@pytest.mark.parametrize(
    "value",
    [
        "../../outside.html",
        "https://evil.test/x",
        "javascript:attack()",
        "data:text/html,attack()",
    ],
)
def test_unsafe_frame_reference_not_read(context, tmp_path, monkeypatch, value):
    _root, _paths, _original, _cached, _output = context
    read = combine.open_existing_directory

    def guarded(root, parent):
        assert parent.is_relative_to(root)
        return read(root, parent)

    monkeypatch.setattr(combine, "open_existing_directory", guarded)
    node = _prepare(context, f'<iframe src="{value}"></iframe>')
    assert not node.xpath(".//iframe|.//img")


def test_pinned_cached_parent_swap_cannot_read_outside(context, tmp_path, monkeypatch):
    root, _paths, _original, cached, _output = context
    cached.write_text(_svg("original pinned"), encoding="utf8")
    outside = tmp_path / "outside"
    outside.mkdir()
    for suffix in (".html", ".svg", ".png"):
        (outside / f"frame{suffix}").write_text(_svg("outside sentinel"), encoding="utf8")
    parent = cached.parent
    saved = root / ".cache.saved"
    open_entry = os.open
    triggered = False

    def substitute(path, flags, *args, **kwargs):
        nonlocal triggered
        if path == "frame.html" and kwargs.get("dir_fd") is not None and not triggered:
            triggered = True
            parent.rename(saved)
            parent.symlink_to(outside, target_is_directory=True)
        return open_entry(path, flags, *args, **kwargs)

    monkeypatch.setattr(combine.os, "open", substitute)
    node = _prepare(context, '<iframe src="../.cache/frame.html"></iframe>')
    assert triggered
    assert "original pinned" in _image_text(node)
    assert "outside sentinel" not in html.tostring(node, encoding="unicode")


def test_html_participant_controls_removed_static_views_preserved(context):
    root, _paths, _original, _cached, _output = context
    maps = root / ".cache" / "maps"
    maps.mkdir()
    for name in ("grand_average", "001"):
        (maps / f"{name}.html").write_text(
            "<html><script>attack()</script>" + _svg(name) + "</html>", encoding="utf8"
        )
    widget = _brain_comparison_html(
        "001",
        [{"short_id": "001", "label": "One"}, {"short_id": "002", "label": "Two"}],
        base_url="../.cache/maps",
    )
    node = _prepare(context, widget)
    assert len(node.xpath(".//img")) == 2
    assert not node.xpath(".//iframe|.//select|.//*[@x-data]|.//*[@x-init]")
    assert "interactive HTML frame controls are omitted" in node.text_content()


def test_frame_conversion_never_refits(context, monkeypatch):
    _root, _paths, _original, cached, _output = context
    cached.write_text(_svg(), encoding="utf8")
    forbidden = Mock(side_effect=AssertionError("No compute during frame conversion"))
    monkeypatch.setattr(runner, "_run_scoring_chains", forbidden)
    monkeypatch.setattr(runner, "_make_report_figures", forbidden)
    assert _prepare(context, '<iframe src="../.cache/frame.html"></iframe>').xpath(
        ".//img"
    )
    assert not forbidden.called


def test_cached_png_frame_is_inert_image_data(context):
    root, _paths, _original, _cached, _output = context
    png = root / ".cache" / "frame.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nsynthetic")
    node = _prepare(context, '<iframe src="../.cache/frame.png"></iframe>')
    (url,) = node.xpath(".//img/@data-task-src")
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == png.read_bytes()
    assert not node.xpath(".//iframe")


@pytest.mark.parametrize("kind", ["directory", "fifo"])
def test_cached_nonregular_frame_omitted(context, kind):
    _root, _paths, _original, cached, _output = context
    if kind == "directory":
        cached.mkdir()
    else:
        os.mkfifo(cached)
    node = _prepare(context, '<iframe src="../.cache/frame.html"></iframe>')
    assert not node.xpath(".//img|.//iframe")
    assert "no safe static image" in node.text_content()


def test_cached_entry_replaced_by_link_before_open_not_followed(
    context, tmp_path, monkeypatch
):
    _root, _paths, _original, cached, _output = context
    cached.write_text(_svg("old"), encoding="utf8")
    target = tmp_path / "target.html"
    target.write_text(_svg("target not read"), encoding="utf8")
    open_entry = os.open
    triggered = False

    def substitute(path, flags, *args, **kwargs):
        nonlocal triggered
        if path == cached.name and kwargs.get("dir_fd") is not None:
            triggered = True
            cached.unlink()
            cached.symlink_to(target)
        return open_entry(path, flags, *args, **kwargs)

    monkeypatch.setattr(combine.os, "open", substitute)
    node = _prepare(context, '<iframe src="../.cache/frame.html"></iframe>')
    assert triggered and not node.xpath(".//img|.//iframe")
    assert target.read_text("utf8") == _svg("target not read")


def test_inline_image_frame_sanitized_not_loaded_as_document(context):
    value = (
        "data:image/svg+xml;base64," + base64.b64encode(_svg("inline").encode()).decode()
    )
    node = _prepare(context, f'<iframe src="{value}"></iframe>')
    assert "inline" in _image_text(node)
    assert not node.xpath(".//iframe")
