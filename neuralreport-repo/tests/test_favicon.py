# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Bundled icons survive report, index, task-tab and standalone rendering."""

import base64
from importlib import resources
from pathlib import Path

import pytest
from lxml import html

from neuralreport._assets import write_static_bundle
from neuralreport.index import build_index
from neuralreport.single_file import build_single_file_html
from neuralreport.template import Section, render_report


def _assert_icons(page: str) -> None:
    tree = html.fromstring(page)
    assets = resources.files("neuralreport").joinpath("static")
    for relation, name, mime in (
        ("icon", "neuralreport.ico", "image/x-icon"),
        ("apple-touch-icon", "neuralreport-apple-touch-icon-180.png", "image/png"),
    ):
        (link,) = tree.xpath(f"//head/link[@rel='{relation}']")
        assert link.get("type") == mime
        prefix = f"data:{mime};base64,"
        assert link.get("href").startswith(prefix)
        assert (
            base64.b64decode(link.get("href")[len(prefix) :], validate=True)
            == assets.joinpath(name).read_bytes()
        )
    assert tree.xpath("//head/link[@rel='apple-touch-icon']/@sizes") == ["180x180"]


@pytest.mark.parametrize("count", [0, 1, 2])
def test_reports_embed_supplied_icons(count: int) -> None:
    panels = [
        {
            "key": key,
            "label": key.title(),
            "state": "complete",
            "state_label": "Scored",
            "summary_html": "",
            "sections": [],
        }
        for key in ("image", "word")[:count]
    ]
    sections: list[Section] = [
        {"id": "results", "title": "Results", "group": "Results", "html": ""}
    ]
    page = render_report("Example", sections, task_panels=panels)
    assert len(html.fromstring(page).xpath("//*[@role='tab']")) == (
        count if count > 1 else 0
    )
    _assert_icons(page)


def test_index_embeds_supplied_icons(tmp_path: Path) -> None:
    _assert_icons(build_index(tmp_path).read_text(encoding="utf-8"))


def test_standalone_export_keeps_embedded_icons(tmp_path: Path) -> None:
    write_static_bundle(tmp_path)
    report = tmp_path / "example_validation.html"
    report.write_text(render_report("Example", []), encoding="utf-8")
    _assert_icons(build_single_file_html(report, served_root=tmp_path))
