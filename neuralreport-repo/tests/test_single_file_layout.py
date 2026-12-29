# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""One offline export supports tabs/flat, without changing source reports."""

import base64
import inspect
from pathlib import Path

import pytest
from lxml import html

from neuralreport._assets import read_static
from neuralreport.single_file import _render_single_file_html, build_single_file_html
from neuralreport.template import render_report


def _page(count: int) -> str:
    panels = [
        {
            "key": f"task-{index}",
            "label": f"Task {index}",
            "state": "complete",
            "state_label": "Scored",
            "summary_html": "<p class='task-provenance'><a href='original.html'>Original task report</a></p>",
            "sections": [
                {
                    "id": f"map-{index}",
                    "title": "Map",
                    "group": "Results",
                    "html": f'<iframe title="Map {index}" data-task-src="../.cache/map-{index}.html"></iframe>',
                }
            ],
        }
        for index in range(count)
    ]
    return render_report(
        "Example",
        [{"id": "results", "title": "Results", "group": "Results", "html": ""}],
        task_panels=panels,
        static_url="../_static",
    )


def _report(tmp_path: Path, count: int) -> Path:
    root = tmp_path / "served"
    cache = root / ".cache"
    cache.mkdir(parents=True)
    for index in range(count):
        (cache / f"map-{index}.html").write_text(
            '<html><body><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
            f'<title>Map {index}</title><rect width="10" height="10"/>'
            "</svg></body></html>",
            encoding="utf-8",
        )
    directory = root / "study"
    directory.mkdir()
    path = directory / "example_validation.html"
    path.write_text(_page(count), encoding="utf-8")
    return path


@pytest.mark.parametrize("count", [0, 1, 2])
def test_export_layout_control_only_for_multiple_tasks(count):
    tree = html.fromstring(_page(count))
    assert len(tree.xpath("//*[@role='tab']")) == (count if count > 1 else 0)
    choices = tree.xpath("//*[@id='export-layout']")
    assert len(choices) == (1 if count > 1 else 0)
    if choices:
        assert choices[0].xpath("./option/@value") == ["tabs", "flat"]
        assert choices[0].xpath("./option[@selected]/@value") == ["tabs"]
    assert tree.xpath("//*[@id='export-single-file']")
    assert tree.xpath("//details[@class='toc-details' and not(@open)]/summary")
    assert (
        ".content table { display: block;"
        in tree.xpath("//style[@id='report-style']/text()")[0]
    )


@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize("layout", ["tabs", "flat"])
def test_single_file_layouts_keep_plots_icons_and_all_tasks(tmp_path, count, layout):
    path = _report(tmp_path, count)
    original = path.read_bytes()
    if count == 2 and layout == "tabs":
        text = build_single_file_html(path, served_root=path.parent.parent)
    else:
        text = build_single_file_html(path, served_root=path.parent.parent, layout=layout)
    tree = html.fromstring(text)
    tabs = layout == "tabs" and count > 1
    assert len(tree.xpath("//*[@role='tab']")) == (count if tabs else 0)
    assert len(tree.xpath("//*[@data-task-panel]")) == (count if tabs else 0)
    assert not tree.xpath("//*[@id='export-single-file' or @id='export-layout']")
    assert not tree.xpath("//script[@src]|//iframe|//select|//*[@data-task-src]")
    if not tabs:
        assert not tree.xpath(
            "//*[@role='tablist' or @role='tabpanel' or @hidden or @data-owner-task or @data-task-toc]"
        )
    assert ".cache/" not in text and "cdn.jsdelivr.net" not in text
    assert bool(tree.xpath('//script[contains(text(),"initTaskTabs")]')) is tabs
    images = tree.xpath("//img/@src")
    assert len(images) == count
    for index, image in enumerate(images):
        assert image.startswith("data:image/svg+xml;base64,")
        assert f"Map {index}".encode() in base64.b64decode(image.split(",", 1)[1])
        assert f"Task {index}" in tree.text_content()
    for relation in ("icon", "apple-touch-icon"):
        (url,) = tree.xpath(f"//link[@rel='{relation}']/@href")
        assert url.startswith("data:image/") and ";base64," in url
    assert not tree.xpath("//*[contains(@class,'task-provenance')]//a/@href")
    assert path.read_bytes() == original


def test_single_file_layout_and_cache_parameters():
    parameters = inspect.signature(build_single_file_html).parameters
    assert list(parameters) == ["report_path", "served_root", "layout", "cache_dir"]
    assert parameters["layout"].default == "tabs"
    assert parameters["cache_dir"].default is None
    assert parameters["cache_dir"].kind is inspect.Parameter.KEYWORD_ONLY


def test_single_native_panel_is_flattened_even_in_tabs_layout(tmp_path):
    root = html.fromstring("""<html><body><div data-task-tabs>
      <div role="tablist"><button role="tab" data-task="one">One</button></div>
      <div data-task-panel="one" role="tabpanel" hidden aria-hidden="true"><h3>One task</h3><p>Scored result</p></div>
      </div></body></html>""")
    text = _render_single_file_html(root, tmp_path / "example_validation.html", tmp_path)
    tree = html.fromstring(text)
    assert "Scored result" in tree.text_content()
    assert not tree.xpath(
        "//*[@role='tab' or @role='tabpanel' or @role='tablist' or @hidden or @data-task-panel or @data-task-tabs]"
    )
    assert not tree.xpath('//script[contains(text(),"initTaskTabs")]')


@pytest.mark.parametrize("layout", ["cards", None])
def test_invalid_single_file_layout_is_rejected(tmp_path, layout):
    path = _report(tmp_path, 0)
    with pytest.raises(ValueError, match="Unknown single-file layout"):
        build_single_file_html(path, served_root=path.parent.parent, layout=layout)


def test_browser_layout_contract_matches_python():
    js = read_static("single_file_export.js")
    assert 'async function buildDocument(layout = "tabs")' in js
    assert (
        'layout === "tabs"' in js
        and 'querySelectorAll("[data-task-panel]").length > 1' in js
    )
    assert "if (!preserveTabs) flattenTaskPanels(doc)" in js
    assert 'layout?.value || "tabs"' in js
    assert "await fetchExportAlpine(exportAssets.alpine)" in js
    assert "if (preserveTabs) scripts.push(tabs)" in js
    assert "inlineTaskFrame(doc, el, servedRoot)" in js
    assert "const source = taskResource(frame)" in js
    assert "fetchTextInside(source, servedRoot)" in js
    assert 'parseFromString(text, "text/html")' not in js
    assert '`${base || "report"}.single.html`' in js
    assert ".portable.html" not in js
