# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Untrusted copied fragments never add code to the combined parent page."""

import json
from urllib.parse import urlsplit

import pytest
from lxml import html
from test_combine import source

from neuralreport import cache_graph, combine
from neuralreport.plots._common import plotly_cdn_url
from neuralreport.plots.encoding import _brain_comparison_html, _encoding_comparison_html
from neuralreport.plots.events import _events_browser_html


@pytest.fixture
def context(tmp_path):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    return (
        tmp_path,
        paths,
        combine._load(paths[0], tmp_path),
        tmp_path / "study" / "combined_validation.html",
    )


def _prepare(context, payload):
    _root, _paths, original, output = context
    element = html.fromstring(
        '<section id="attack"><h2>Results</h2>' + payload + "</section>"
    )
    return combine._prepare(element, original, output, "video")


@pytest.mark.parametrize(
    "payload",
    [
        "<script>window.attack = 1</script><p>metric 0.42</p>",
        '<object data="javascript:attack()"></object><embed src="data:text/html,bad"><base href="https://evil.test"><meta http-equiv="refresh" content="0;url=javascript:attack()">',
        '<link rel="stylesheet" href="https://evil.test"><style>@import "https://evil.test"</style>',
        '<img src="../.cache/network.svg" onerror="attack()" onload="attack()">',
        '<a href="jAvAsCrIpT:attack()">link</a><a href="java&#10;script:attack()">encoded</a>',
        '<img src="data:text/html,&lt;script&gt;attack()&lt;/script&gt;">',
        '<div x-data="({attack(){alert(1)}})" x-init="attack()" x-html="attack()" x-bind="attack()" @click="attack()" x-on:error="attack()">plain</div>',
        '<div style="background:u\\72l(https://evil.test); width:expression(attack())" onmouseover="attack()">plain</div>',
        '<iframe srcdoc="&lt;script&gt;attack()&lt;/script&gt;" src="javascript:attack()"></iframe>',
    ],
)
def test_active_copied_markup_removed(context, payload):
    node = html.fromstring(html.tostring(_prepare(context, payload)))
    assert not node.xpath(".//script|.//object|.//embed|.//base|.//meta|.//link|.//style")
    for element in node.iter():
        for name, value in element.attrib.items():
            assert not name.lower().startswith(("on", "x-", "@", ":"))
            if name in {"href", "src"}:
                assert urlsplit(value).scheme.lower() not in {"javascript", "vbscript"}
                assert not value.lower().startswith("data:text/html")
    assert "evil.test" not in html.tostring(node, encoding="unicode")


@pytest.mark.parametrize(
    "expression",
    [
        'figureSwitch({"base":"javascript:attack()"})',
        'figureSwitch({"base":"../.cache","__proto__":{"x-init":"attack()"}})',
        'figureSwitch({"base":"../.cache","unknown":"attack"})',
        'figureSwitch({"base":NaN})',
        'eventsBrowser({"manifest":{},"constructor":{"prototype":{}}})',
        'eventsBrowser({"manifest":{},"neuralTypes":[Infinity]})',
        'eventsBrowser({"manifest":{"p":[{"i":0,"label":"x","url":"https://evil.test"}]}})',
        "figureSwitch({}); attack()",
    ],
)
def test_unknown_or_executable_widget_config_removed(context, expression):
    node = _prepare(
        context,
        '<div x-data="'
        + expression.replace('"', "&quot;")
        + '"><select @change="swap($event.target.value)"></select></div>',
    )
    assert not node.xpath(".//*[@x-data]")
    assert all("@change" not in el.attrib for el in node.iter())


def test_packaged_widgets_preserved_and_script_loader_url_pinned(context):
    browser = _events_browser_html(
        {"p0": [{"i": 0, "label": "timeline", "url": "../.cache/events.parquet"}]},
        scored_type="Video",
        neural_types=["Fmri"],
    )
    browser = browser.replace(plotly_cdn_url(), "https://evil.test/attack.js")
    node = _prepare(context, browser)
    wrapper = node.xpath('.//*[@class="events-browser"]')[0]
    cfg = json.loads(wrapper.get("x-data")[len("eventsBrowser(") : -1])
    assert cfg["plotlyUrl"] == plotly_cdn_url()
    assert cfg["scoredType"] is None
    assert cfg["manifest"]["p0"][0]["url"] == "../.cache/events.parquet"
    assert len([el for el in node.iter() if "@change" in el.attrib]) == 4
    assert node.xpath('.//*[@x-model="participant"]')
    assert node.xpath('.//*[@x-for="t in timelines"]')
    assert "evil.test" not in html.tostring(node, encoding="unicode")
    figure = _encoding_comparison_html(
        "001",
        [{"short_id": "001", "label": "One"}, {"short_id": "002", "label": "Two"}],
        base_url="../.cache/maps",
    )
    prepared = _prepare(context, figure)
    (widget,) = prepared.xpath(".//*[@x-data]")
    figure_cfg = json.loads(widget.get("x-data")[len("figureSwitch(") : -1])
    assert figure_cfg["swapTarget"].startswith("video--")
    assert not prepared.xpath(".//iframe")
    assert not any(el.get("x-init") for el in prepared.iter())
    assert any(el.get("@change") == "swap($event.target.value)" for el in prepared.iter())
    brain = _prepare(
        context,
        _brain_comparison_html(
            "001",
            [{"short_id": "001", "label": "One"}, {"short_id": "002", "label": "Two"}],
            base_url="../.cache/maps",
        ),
    )
    assert not brain.xpath(".//iframe|.//select|.//*[@x-data]")
    assert len(brain.xpath('.//*[@class="source-plot-omission"]')) == 2


def test_exact_widget_scope_handlers_only(context):
    node = _prepare(
        context,
        '<div x-data="figureSwitch({&quot;base&quot;:&quot;../.cache/maps&quot;})"><select @change="swap($event.target.value); attack()" x-html="attack()" x-init="fit($el);attack()"></select></div>',
    )
    select = node.xpath(".//select")[0]
    assert (
        "@change" not in select.attrib
        and "x-html" not in select.attrib
        and "x-init" not in select.attrib
    )
    assert node.xpath(".//*[@x-data]")


def test_svg_code_removed_and_local_drawing_references_preserved(context):
    payload = """<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 10 10" onload="attack()">
    <script>attack()</script><foreignObject><div x-init="attack()">bad</div></foreignObject>
    <defs><path id="glyph" d="M0 0L1 1"/><clipPath id="clip"><rect width="1" height="1"/></clipPath></defs>
    <use xlink:href="#glyph" clip-path="url(#clip)"/><image href="https://evil.test/x.png"/>
    <animate attributeName="href" to="javascript:attack()"/><rect style="fill:url(https://evil.test/paint)"/>
    </svg>"""
    node = _prepare(context, payload)
    svg = node.xpath('.//*[local-name()="svg"]')[0]
    text = html.tostring(svg, encoding="unicode")
    assert "attack()" not in text and "evil.test" not in text
    assert not svg.xpath(
        './/*[local-name()="script" or local-name()="foreignobject" or local-name()="animate"]'
    )
    (use,) = svg.xpath('.//*[local-name()="use"]')
    assert use.get("{http://www.w3.org/1999/xlink}href") == "#video--glyph"
    assert use.get("clip-path") == "url(#video--clip)"


def test_escaped_section_text_not_reparsed_as_markup(context):
    _root, _paths, original, output = context
    element = html.fromstring(
        '<section id="text">&lt;img id="smuggled" src=x onerror="attack()"&gt;<h2>Title</h2><p>metric 0.42</p></section>'
    )
    section = combine._section(element, original, output, "video")
    tree = html.fromstring("<div>" + section["html"] + "</div>")
    assert not tree.xpath('.//*[@id="smuggled"]')
    assert "metric 0.42" in tree.text_content()


@pytest.mark.parametrize("external", [False, True])
def test_inline_plot_static_twin_or_explicit_omission(context, external):
    root, _paths, original, _output = context
    no_cache = _prepare(
        context,
        '<div class="plotly-graph-div" id="plot"></div><script>Plotly.newPlot("plot",[])</script>',
    )
    assert no_cache.xpath('.//*[@class="source-plot-omission"]')
    assert not no_cache.xpath('.//script|.//*[contains(@class,"plotly-graph-div")]')
    (root / ".cache" / "twin.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"/>', encoding="utf8"
    )
    prefix = ".cache"
    if external:
        external_root = root.parent / "external-cache"
        external_root.mkdir()
        (root / ".cache").rename(external_root / "figures")
        record_path = original.path.with_suffix(".summary.json")
        record = json.loads(record_path.read_text("utf8"))
        record["cache_deps"] = {
            "cache_root": cache_graph.cache_root_id(external_root),
            "top_level": ["figures"],
        }
        record_path.write_text(json.dumps(record), encoding="utf8")
        original = combine._load(original.path, root, external_root)
        context = (root, _paths, original, _output)
        prefix = "_cache/figures"
    cached = _prepare(
        context,
        f'<div class="figure-toolbar"><button data-src="../{prefix}/twin.svg"></button></div><div class="plotly-graph-div"></div><script>attack()</script>',
    )
    images = cached.xpath(".//img/@data-task-src")
    assert len(images) == 1 and images[0].startswith("data:image/svg+xml;base64,")
    assert not cached.xpath('.//*[@class="source-plot-omission"]')


def test_shared_overview_row_and_copied_sections_sanitized(context):
    root, paths, _original, output = context
    row = '<table><tr><th>Modality</th><td>fMRI<img src="../.cache/network.svg" onerror="attack()"><script>attack()</script></td></tr></table>'
    payload = '<section class="report-section" id="study-overview"><h2>Study Overview</h2><div class="plotly-graph-div"></div><script>attack()</script></section>'
    text = (
        paths[0]
        .read_text("utf8")
        .replace("<p>video target</p>", row)
        .replace("</main>", payload + "</main>")
    )
    paths[0].write_text(text, encoding="utf8")
    originals = {
        p: p.read_bytes()
        for path in paths
        for p in (path, path.with_suffix(".summary.json"))
    }
    combine.combine_reports(paths, output, served_root=root)
    tree = html.fromstring(output.read_text("utf8"))
    assert not tree.xpath("//main//script|//main//object|//main//embed")
    assert all(
        not any(name.startswith("on") for name in element.attrib)
        for element in tree.xpath("//main//*")
    )
    assert "fMRI" in tree.xpath('//*[@id="overview"]')[0].text_content()
    assert tree.xpath('//*[@id="study-overview"]//*[@class="source-plot-omission"]')
    assert not tree.xpath("//iframe")
    assert all(path.read_bytes() == data for path, data in originals.items())


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.test/tracker",
        "HTTP://evil.test/tracker",
        "https://[invalid",
        r"\\evil.test/tracker",
        "//evil.test/tracker",
        "ht&#10;tps://evil.test/tracker",
        "%68%74%74%70%73%3a//evil.test/tracker",
        "data:text/html,attack",
        "javascript:attack()",
    ],
)
def test_navigation_only_remote_urls_never_become_resources(context, url):
    payload = f'''<a href="https://example.org/paper">Reference</a>
    <img src="{url}"><audio src="{url}"></audio><video src="{url}" poster="{url}"></video>
    <source src="{url}"><button data-src="{url}"></button><div data-base-svg="{url}"></div>'''
    node = _prepare(context, payload)
    assert node.xpath(".//a/@href") == ["https://example.org/paper"]
    assert not node.xpath(
        ".//img/@data-task-src|.//audio/@src|.//video/@src|.//video/@poster|.//source/@src|.//button/@data-src|.//div/@data-base-svg"
    )


def test_local_and_inline_image_resource_urls_preserved(context):
    node = _prepare(
        context,
        '<img src="../.cache/network.svg"><img src="data:image/png;base64,iVBORw0KGgo=">',
    )
    assert node.xpath(".//img/@data-task-src") == [
        "../.cache/network.svg",
        "data:image/png;base64,iVBORw0KGgo=",
    ]
