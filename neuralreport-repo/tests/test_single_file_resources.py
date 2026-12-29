# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Ordinary source resources and executable attrs cannot leak into offline HTML."""

import base64
from pathlib import Path
from unittest.mock import Mock

import pytest
from lxml import html

from neuralreport.single_file import build_single_file_html
from neuralreport.template import render_report


def _report(tmp_path: Path, payload: str) -> Path:
    root = tmp_path / "served"
    (root / "study").mkdir(parents=True)
    cache = root / ".cache"
    cache.mkdir()
    (cache / "image.png").write_bytes(b"\x89PNG\r\n\x1a\nsynthetic")
    (cache / "image.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><rect width="4" height="4"/></svg>',
        encoding="utf-8",
    )
    path = root / "study" / "example_validation.html"
    path.write_text(
        render_report(
            "Example",
            [{"id": "results", "title": "Results", "group": "Results", "html": payload}],
            static_url="../_static",
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.test/tracker",
        "HTTP://evil.test/tracker",
        "https://[invalid",
        r"\\evil.test/tracker",
        "//evil.test/tracker",
        "java&#10;script:attack()",
        "%68%74%74%70%73%3a//evil.test/tracker",
        "data:text/html,&lt;script&gt;attack()&lt;/script&gt;",
    ],
)
def test_ordinary_source_fetches_and_handlers_removed(tmp_path, url):
    payload = f'''<a href="https://example.org/paper">Reference</a><p>metric 0.42</p><img src="{url}" onerror="attack()" srcset="{url} 2x">
    <audio src="{url}"><source src="{url}"></audio><video src="{url}" poster="{url}"><track src="{url}"></video>
    <object data="{url}"></object><embed src="{url}"><base href="{url}"><meta http-equiv="refresh" content="0;url={url}">
    <link rel="icon" href="{url}"><link rel="preload" href="{url}" as="script">
    <div x-data="{{}}" x-init="attack()" x-html="attack()" @click="attack()" x-bind:src="'{url}'" onmouseover="attack()" data-src="{url}"></div>
    '''
    path = _report(tmp_path, payload)
    original = path.read_bytes()
    text = build_single_file_html(path, served_root=path.parent.parent)
    tree = html.fromstring(text)
    assert "metric 0.42" in tree.text_content()
    assert tree.xpath("//a/@href")[-1] == "https://example.org/paper"
    assert not tree.xpath(
        '//audio|//video|//source|//track|//object|//embed|//base|//meta[@http-equiv]|//link[@rel="preload"]'
    )
    assert not tree.xpath("//img|//script[@src]")
    assert "evil.test" not in text and "attack()" not in text
    for el in tree.iter():
        assert not any(name.startswith(("on", "x-", "@", ":")) for name in el.attrib)
        assert not any(name in {"srcset", "poster", "data-src"} for name in el.attrib)
    assert path.read_bytes() == original


def test_contained_raster_svg_and_data_images_inline(tmp_path):
    data = "data:image/png;base64," + base64.b64encode(b"inline png").decode()
    path = _report(
        tmp_path,
        '<img src="../.cache/image.png" alt="Résumé &amp; details" '
        'style="width:100%; height:auto; color:var(--color-foreground-secondary)">'
        f'<img src="../.cache/image.svg"><img src="{data}">',
    )
    text = build_single_file_html(path, served_root=path.parent.parent)
    tree = html.fromstring(text)
    images = tree.xpath("//img/@src")
    assert len(images) == 3
    assert all(url.startswith("data:image/") for url in images)
    first = tree.xpath("//img")[0]
    assert first.get("alt") == "Résumé & details"
    assert first.get("style") == (
        "width:100%; height:auto; color:var(--color-foreground-secondary)"
    )
    assert b"synthetic" in base64.b64decode(images[0].split(",", 1)[1])
    assert b"<rect" in base64.b64decode(images[1].split(",", 1)[1])
    assert ".cache/" not in text
    for relation in ("icon", "apple-touch-icon"):
        assert tree.xpath(f'//link[@rel="{relation}"]/@href')[0].startswith("data:image/")


def test_embedded_svg_image_and_page_css_sanitized(tmp_path):
    svg = '<svg xmlns="http://www.w3.org/2000/svg" onload="attack()"><script>attack()</script><image href="https://evil.test/img"/><rect fill="url(https://evil.test/paint)"/></svg>'
    data = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    path = _report(
        tmp_path,
        f'<img src="{data}" onerror="attack()"><p style="background:u\\72l(https://evil.test/css);width:expression(attack())">metric</p>',
    )
    text = path.read_text("utf8").replace(
        'id="report-style">',
        'id="report-style">@import url(https://evil.test/import);.a{background:url(https://evil.test/bg)}',
    )
    path.write_text(text, encoding="utf8")
    result = build_single_file_html(path, served_root=path.parent.parent)
    tree = html.fromstring(result)
    image = base64.b64decode(tree.xpath("//img/@src")[0].split(",", 1)[1]).decode()
    assert "evil.test" not in result + image and "attack()" not in result + image
    assert tree.xpath('//*[@id="theme-toggle"]')
    assert tree.xpath('//script[contains(text(),"alpine:init")]')


def test_escaping_local_image_not_read(tmp_path, monkeypatch):
    path = _report(tmp_path, '<img src="../../outside.png">')
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"outside sentinel")
    read = Path.read_bytes

    def guarded(candidate):
        assert candidate != outside, "Escaping image must not be read"
        return read(candidate)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    tree = html.fromstring(build_single_file_html(path, served_root=path.parent.parent))
    assert not tree.xpath("//img")


def test_remote_image_never_triggers_fetch_or_source_program(tmp_path, monkeypatch):
    path = _report(
        tmp_path,
        '<img src="https://evil.test/x"><script>attack()</script><div x-init="attack()"></div>',
    )
    forbidden = Mock(
        side_effect=AssertionError("No source code or remote fetch permitted")
    )
    monkeypatch.setattr("urllib.request.urlopen", forbidden)
    result = build_single_file_html(path, served_root=path.parent.parent)
    assert "attack()" not in result and "evil.test" not in result
    assert not forbidden.called
