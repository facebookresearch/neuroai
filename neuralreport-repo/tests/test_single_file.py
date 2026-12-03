# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import argparse
import hashlib
import html
import io
import json
import types
from pathlib import Path

import pytest
from helpers import write_record
from lxml import html as LH

from neuralreport import _assets, single_file, template
from neuralreport._assets import export_alpine as _fetch_alpine
from neuralreport.cli import _export
from neuralreport.plots import _common
from neuralreport.plots.encoding import _brain_comparison_html

#: A minimal but real SVG, so lxml parses it as XML and ``viewBox`` must survive.
SVG = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<svg xmlns="http://www.w3.org/2000/svg" width="460pt" height="345pt" '
    'viewBox="0 0 460 345">'
    # matplotlib ships its stroke defaults as a <style> inside <defs>; it is
    # part of the figure, not of the page, and must outlive the stylesheet
    # cleanup that strips Plotly's and DataTables' injected CSS.
    "<defs><style>*{{stroke-linejoin: round; stroke-linecap: butt}}</style></defs>"
    '<rect width="460" height="345" fill="#fff"/>'
    "<title>{label}</title></svg>"
)

PANELS = ("001", "002", "Pôle #3")

#: The page's own ``<style>`` elements. Re-parsing the output as HTML flattens
#: the SVG namespace lxml keeps internally, so a bare ``//style`` would also
#: pick up the stylesheet every inlined figure carries.
_PAGE_STYLES = "//style[not(ancestor::svg)]"

#: Every SVG the export must produce: the sensor widget's panel set, the
#: single-panel decoding figure, and the encoding comparison's fixed grand
#: average plus its own panel set.
EXPECTED_SVGS = len(PANELS) + 1 + 1 + len(PANELS)


def _switch_select(base: str, target: str, uid: str = "s3d") -> str:
    """The participant dropdown, mirroring ``plots`` widget markup.

    The config is HTML-escaped into the attribute exactly as the real widget
    does it -- raw JSON would close the double-quoted attribute at its first
    key.  ``dlBtn`` / ``copyBtn`` name the toolbar buttons the dropdown
    repoints, which is also what ties it to *its* toolbar rather than to every
    toolbar in the section.
    """
    cfg = html.escape(
        json.dumps(
            {
                "base": base,
                "swapTarget": target,
                "swapExt": ".html",
                "toolbarExt": ".svg",
                "dlBtn": f"dl-btn-{uid}",
                "copyBtn": f"copy-btn-{uid}",
            }
        ),
        quote=True,
    )
    options = "".join(
        f'<option value="{p}"{" selected" if p == "002" else ""}>{p}</option>'
        for p in PANELS
    )
    # The caption is a sibling ``<label for=...>`` inside a flex row, which is
    # how the real widget emits it -- not a wrapping ``<label>``.
    return (
        '<div style="display:flex; min-height:31px;">'
        f'<label for="{uid}-select">Select:</label>'
        f'<select id="{uid}-select" class="form-select form-select-sm figure-switch"'
        f' x-data="figureSwitch({cfg})">{options}</select>'
        "</div>"
    )


@pytest.fixture
def report(tmp_path: Path) -> Path:
    """A report in its study folder, with the cached SVG twins its figures point
    at one level up: a figure URL (``../.cache/...``) leaves the report's dir."""
    root = tmp_path / "served"
    figs = root / ".cache" / "figs"
    figs.mkdir(parents=True)
    for panel in PANELS:
        (figs / f"{panel}.svg").write_text(SVG.format(label=panel), encoding="utf-8")
    (figs / "decoding.svg").write_text(SVG.format(label="decoding"), encoding="utf-8")
    (figs / "grand_average.svg").write_text(SVG.format(label="ga"), encoding="utf-8")

    base = "../.cache/figs"
    # A multi-panel figure: toolbar, then the iframe the dropdown swaps.
    sensor = (
        "<div>"
        + _switch_select(base, "s3d-frame")
        + _common._figure_toolbar_html(
            f"{base}/001.svg", "001.svg", button_id_suffix="s3d"
        )
        + f'<iframe id="s3d-frame" src="{base}/001.html"></iframe>'
        + "</div>"
    )
    # A single-panel figure: toolbar, then the div wrapping the Plotly graph.
    decoding = _common._figure_toolbar_html(f"{base}/decoding.svg", "decoding.svg") + (
        '<div><div id="plot-1" class="plotly-graph-div"></div>'
        f'<script src="{_common.plotly_cdn_url()}"></script>'
        '<script>Plotly.newPlot("plot-1", []);</script></div>'
    )
    # Two toolbars against one dropdown, as the encoding comparison emits them:
    # a fixed grand average beside a selectable participant.  Only the second
    # toolbar carries the ids the dropdown names.
    encoding = (
        "<div>"
        + _common._figure_toolbar_html(f"{base}/grand_average.svg", "grand_average.svg")
        + f'<img src="{base}/grand_average.svg">'
        + _switch_select(base, "enc-img", uid="enc")
        + _common._figure_toolbar_html(
            f"{base}/002.svg", "002_encoding.svg", button_id_suffix="enc"
        )
        + f'<img id="enc-img" src="{base}/002.svg">'
        + "</div>"
    )
    # A figure with no cached twin, including controls around its Plotly div.
    overview = (
        '<div class="ga-toggle" data-ga-div="plot-2">'
        '<button class="ga-toggle-btn">Hide participants</button>'
        '<div id="plot-2" class="plotly-graph-div"></div></div>'
    )
    study_overview = (
        '<div style="height:600px; width:100%">'
        '<div class="plotly-graph-div" style="height:100%"></div>'
        '<script>Plotly.newPlot("study-overview-plot", []);</script></div>'
        '<div style="width:100%"><div class="plotly-graph-div"></div>'
        "<p>Plot caption to keep</p></div>"
    )
    events = '<div class="events-browser" x-data="eventsBrowser({})">table</div>'

    sections: list[template.Section] = [
        {"id": "sensor", "title": "Sensors", "group": "QC", "html": sensor},
        {"id": "decoding", "title": "Decoding", "group": "QC", "html": decoding},
        {"id": "encoding", "title": "Encoding", "group": "QC", "html": encoding},
        {"id": "overview", "title": "Overview", "group": "Meta", "html": overview},
        {
            "id": "study-overview",
            "title": "Study Overview",
            "group": "Meta",
            "html": study_overview,
        },
        {"id": "events", "title": "Events", "group": "Meta", "html": events},
    ]
    out_dir = root / "slug"
    out_dir.mkdir()
    path = out_dir / "slug_light_validation.html"
    path.write_text(
        template.render_report(
            "Test", sections, verdict="ok", static_url="../_static", served_root_url="../"
        ),
        encoding="utf-8",
    )
    return path


def test_single_file_export(report: Path) -> None:
    # parsed, not compared as bytes: lxml normalises quoting and void tags
    live = LH.fromstring(report.read_text(encoding="utf-8"))
    assert live.xpath('//nav[@class="toc"]/div[@class="toc-brand"]/*/@class') == [
        "title",
        "theme-toggle",
    ]
    assert live.xpath('//*[@id="back-to-index"]/@href') == ["../index.html"]
    out = single_file.build_single_file_html(report, served_root=report.parent.parent)
    doc = LH.fromstring(out)
    assert not doc.xpath('//*[@id="back-to-index"]')
    msg = "no network and no sibling files: no external reference survives"
    assert not doc.xpath("//script/@src"), msg
    assert not doc.xpath('//link[@rel="stylesheet"]'), msg
    assert ".cache/" not in out, msg
    for host in ("cdn.plot.ly", "cdn.jsdelivr.net", "cdn.datatables.net"):
        assert host not in out, f"{host} still referenced"
    body = out[out.index("<body") :]
    for chunk in body.split("</script")[1:]:
        assert chunk.startswith(">"), "a literal </script in inlined JS truncates"

    svgs = doc.xpath("//*[local-name()='svg']")
    msg = "every figure inlined: all panels of a multi-panel one"
    assert len(svgs) == EXPECTED_SVGS, msg
    for svg in svgs:
        assert "exported-figure" in (svg.get("class") or "")
        msg = "matplotlib's stroke defaults move to the root"
        assert svg.get("stroke-linejoin") == "round", msg
        assert svg.get("stroke-linecap") == "butt", msg
    assert not doc.xpath("//svg//style"), "a figure's CSS cannot restyle the page"
    assert not doc.xpath("//iframe")
    assert not doc.xpath('//*[contains(@class,"plotly-graph-div")]')
    # in the serialized text: lxml's HTML parser would report a lowercased viewbox
    msg = "scaling keeps viewBox and drops the fixed size"
    assert out.count('viewBox="0 0 460 345"') == EXPECTED_SVGS, msg
    assert "460pt" not in out and "345pt" not in out, msg

    details = doc.get_element_by_id("sensor").xpath(
        './/details[contains(@class,"exported-panel")]'
    )
    assert [d.findtext("summary") for d in details] == list(PANELS)
    open_panels = [d.findtext("summary") for d in details if d.get("open") is not None]
    assert open_panels == ["002"], "only the dropdown's selected panel starts open"

    encoding = doc.get_element_by_id("encoding")
    titles = [t.text_content() for t in encoding.xpath(".//*[local-name()='title']")]
    assert titles == ["ga", *PANELS], (
        "the panels go to the toolbar the dropdown names, not the section's first: "
        "else the grand average is dropped and the participants duplicated"
    )
    details = encoding.xpath('.//details[contains(@class,"exported-panel")]')
    assert [d.findtext("summary") for d in details] == list(PANELS)
    assert [d.findtext("summary") for d in details if d.get("open") is not None] == [
        "002"
    ]

    assert not doc.xpath("//select")
    msg = "removing only the select would strand its Select: label"
    assert not doc.xpath("//label"), msg
    assert "Select:" not in doc.text_content(), msg
    rows = doc.xpath('//div[contains(@style,"min-height:31px")]')
    assert rows, "the row stays, titled, so the figure keeps its height"
    for row in rows:
        assert row.text_content().strip() == "Participants"
        assert "font-weight:600" in row.get("style").replace(" ", "")

    notes = [n.text_content() for n in doc.xpath('//p[@class="export-note"]')]
    msg = "dropped content is visibly absent, not silent"
    assert single_file.EVENTS_NOTE in notes and single_file.NO_TWIN_NOTE in notes, msg
    assert not doc.xpath('//*[contains(@class,"events-browser")]')
    assert "Hide participants" not in doc.text_content()
    assert not doc.xpath('//*[contains(@class,"ga-toggle")]')
    study_overview = doc.get_element_by_id("study-overview")
    assert study_overview.xpath('./p[@class="export-note"]/text()') == [
        single_file.NO_TWIN_NOTE
    ]
    assert not study_overview.xpath('.//div[contains(@style, "height:600px")]')
    assert study_overview.xpath("./div/p/text()") == [
        single_file.NO_TWIN_NOTE,
        "Plot caption to keep",
    ]

    scripts = [s.text or "" for s in doc.xpath("//script")]
    assert any("alpine:init" in s for s in scripts), "chrome bundle missing"
    assert any('version:"3.14.1"' in s for s in scripts), "alpine runtime missing"
    msg = "no invitation to re-export from a file that cannot"
    assert not doc.xpath('//*[@id="export-single-file"]'), msg
    assert doc.xpath('//*[@id="theme-toggle"]'), "theme toggle should survive"


def test_export_uses_only_packaged_styles_and_scripts(report: Path) -> None:
    text = (
        report.read_text(encoding="utf-8")
        .replace(
            '<style id="report-style">',
            '<style id="report-style">.source-theme{color:teal}',
        )
        .replace("</head>", "<style>.source-plot{direction:ltr}</style></head>")
    )
    report.write_text(text, encoding="utf-8")
    out = single_file.build_single_file_html(report, served_root=report.parent.parent)
    doc = LH.fromstring(out)
    styles = doc.xpath(_PAGE_STYLES)
    assert [style.get("id") for style in styles] == ["report-style"]
    assert styles[0].text == _assets.export_page_style()
    assert "source-theme" not in out and "source-plot" not in out
    assert doc.xpath("//script/text()") == [
        _assets.export_scripts()[0],
        _assets.export_alpine(),
    ]


@pytest.fixture
def brain_report(tmp_path: Path) -> Path:
    """A report holding the real fMRI brain-comparison widget, which keeps
    finding holes in the transform: an imitation would stop matching it."""
    root = tmp_path / "served"
    (root / ".cache" / "figs").mkdir(parents=True)
    out_dir = root / "slug"
    out_dir.mkdir()
    path = out_dir / "slug_light_validation.html"
    frag = _brain_comparison_html(
        "001",
        [{"short_id": "001", "label": "001"}, {"short_id": "002", "label": "002"}],
        base_url="../.cache/figs/encoding-9f3c1a20",
    )
    path.write_text(
        template.render_report(
            "Test",
            [{"id": "enc", "title": "Encoding", "group": "QC", "html": frag}],
            verdict="ok",
            static_url="../_static",
        ),
        encoding="utf-8",
    )
    return path


def test_brain_widget_export(brain_report: Path) -> None:
    out = single_file.build_single_file_html(
        brain_report, served_root=brain_report.parent.parent
    )
    doc = LH.fromstring(out)
    msg = "a dropdown with no toolbar goes too: cleanup is not driven by toolbars"
    assert not doc.xpath("//select"), msg
    assert "Select:" not in doc.text_content(), msg
    assert not doc.xpath("//iframe")
    msg = "the config on the wrapper goes with its dropdown"
    assert not doc.xpath('//*[contains(@x-data,"figureSwitch")]'), msg
    assert ".cache/" not in out
    assert "encoding-9f3c1a20" not in out, "the cache uid must not ship"


def test_a_legacy_alpine_toggle_is_replaced_whole(report: Path) -> None:
    # a report predating the self-contained toggle: an Alpine wrapper, no ga-toggle
    report.write_text(
        report.read_text(encoding="utf-8").replace(
            '<div class="ga-toggle" data-ga-div="plot-2">',
            "<div x-data=\"gaToggle('plot-2', 3, 0.2)\">",
        ),
        encoding="utf-8",
    )
    doc = LH.fromstring(
        single_file.build_single_file_html(report, served_root=report.parent.parent)
    )
    notes = [n.text_content() for n in doc.xpath('//p[@class="export-note"]')]
    assert single_file.NO_TWIN_NOTE in notes
    msg = "replaced whole: not a dead button beside the note"
    assert "Hide participants" not in doc.text_content(), msg
    assert not doc.xpath('//*[contains(@x-data,"gaToggle")]')


def test_figures_outside_the_served_root_are_refused(
    report: Path, tmp_path: Path
) -> None:
    secret = tmp_path / "secret.svg"
    secret.write_text(SVG.format(label="secret"), encoding="utf-8")
    text = report.read_text(encoding="utf-8").replace(
        "../.cache/figs/decoding.svg", "../../secret.svg"
    )
    report.write_text(text, encoding="utf-8")
    doc = LH.fromstring(
        single_file.build_single_file_html(report, served_root=report.parent.parent)
    )
    msg = "a figure URL escaping the served tree is not read"
    assert "secret" not in LH.tostring(doc, encoding="unicode"), msg
    notes = [n.text_content() for n in doc.xpath('//p[@class="export-note"]')]
    assert notes.count(single_file.NO_TWIN_NOTE) >= 1


def test_write_single_file(report: Path, tmp_path: Path) -> None:
    victim = tmp_path / "victim"
    victim.write_text("leave me alone", encoding="utf-8")
    out = report.with_name(f"{report.stem}{single_file.SINGLE_FILE_SUFFIX}")
    out.symlink_to(victim)  # pre-created by another user of a shared directory
    assert single_file.write_single_file(report, served_root=report.parent.parent) == out
    msg = "the symlink is replaced, never followed"
    assert not out.is_symlink(), msg
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert victim.read_text(encoding="utf-8") == "leave me alone", msg
    elsewhere = tmp_path / "out"
    moved = single_file.write_single_file(
        report, elsewhere, served_root=report.parent.parent
    )
    assert moved.parent == elsewhere / report.parent.name
    assert moved.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


#: Everything an SVG can carry that runs code or fetches something. Inert in
#: the served report, where figures load through <img>; live once inlined.
HOSTILE_SVG = (
    '<?xml version="1.0"?>\n'
    '<svg xmlns="http://www.w3.org/2000/svg" '
    'xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 10 10" '
    'xml:base="https://evil.test/base.svg" '
    'onload="alert(1)" x-init="alert(\'alpine root\')">'
    "<defs><style>@import url(https://evil.test/x.css); *{stroke-width:1}</style>"
    "</defs>"
    "<script>alert('svg script')</script>"
    '<a xlink:href="javascript:alert(2)"><rect/></a>'
    '<image href="https://evil.test/tracker.png"/>'
    '<image xlink:href="data:image/png;base64,AAAA"/>'
    '<foreignObject><div xmlns="http://www.w3.org/1999/xhtml">html</div>'
    "</foreignObject>"
    '<rect style="fill:url(https://evil.test/p.svg#g)" width="10" height="10"/>'
    # Presentation attributes take a url() too, and there are a lot of them --
    # which is why the sanitiser keys on the value rather than the name.
    '<rect fill="url(https://evil.test/p.svg#paint)" width="10" height="10"/>'
    # CSS comments and escapes are resolved before tokenisation, so a regex
    # over the raw source does not see either fetch primitive.
    '<rect fill="u\\72l(https://evil.test/escaped.svg#paint)" '
    'stroke="u/**/rl(https://evil.test/comment.svg#paint)" '
    'style="@im\\70ort url(https://evil.test/escaped.css);'
    "mask-image:image-set('https://evil.test/image-set' 1x)\"/>"
    # Harmless CSS escapes stay escaped in the serialized XML.
    '<rect style="fill:\\d800;stroke:\\1 "/>'
    '<g filter="url(https://evil.test/f.svg#blur)" '
    'clip-path="url(https://evil.test/c.svg#clip)" '
    'marker-end="url(https://evil.test/m.svg#arrow)"/>'
    '<circle fill="url(#local-gradient)" r="1"/>'
    # SMIL gets past every attribute rule by running after them: the animation
    # rewrites a *different* element's href, and its own href is the local
    # target, so the address only ever appears in `values` / `to`, where it is
    # indistinguishable from data.
    '<image id="tracked" xlink:href="data:image/png;base64,AAAA"/>'
    '<animate xlink:href="#tracked" attributeName="href" '
    'values="https://evil.test/smil.png" dur="1s" fill="freeze"/>'
    '<set xlink:href="#tracked" attributeName="href" to="https://evil.test/s.png"/>'
    '<animateTransform xlink:href="#tracked" attributeName="transform" '
    'to="https://evil.test/t"/>'
    '<animateMotion><mpath xlink:href="#path-a"/></animateMotion>'
    # SVG parses as XML, so these are elements and attributes distinct from the
    # ones above and slip a case-sensitive test -- until the HTML parser
    # lowercases them all again on the way into the exported page.
    "<SCRIPT>alert('upper')</SCRIPT>"
    "<FOREIGNOBJECT><div/></FOREIGNOBJECT>"
    '<image HREF="https://evil.test/upper.png"/>'
    '<ANIMATE attributeName="href" values="https://evil.test/upper-smil.png"/>'
    '<rect ONLOAD="alert(3)" width="1" height="1"/>'
    '<g X-INIT="alert(\'alpine child\')"><circle r="1"/></g>'
    # title/desc are SVG-to-HTML integration points. Their children become HTML
    # elements when the exported page is parsed, so attributes other than href
    # and src (data, srcset, poster, ping) would otherwise initiate requests.
    '<desc><object data="https://evil.test/object"></object>'
    '<img srcset="https://evil.test/srcset 1x"/></desc>'
    '<not-an-svg-element data="https://evil.test/unknown"/>'
    '<use xlink:href="#glyph-a"/>'
    "</svg>"
)


def test_an_inlined_figure_cannot_smuggle_in_active_content(report: Path) -> None:
    # enforcement: SVG sits in its own namespace, out of the page-level cleanup
    (report.parent.parent / ".cache" / "figs" / "decoding.svg").write_text(
        HOSTILE_SVG, encoding="utf-8"
    )
    out = single_file.build_single_file_html(report, served_root=report.parent.parent)
    doc = LH.fromstring(out)  # scoped to the figures: the chrome has img.onload
    figures = "".join(LH.tostring(s, encoding="unicode") for s in doc.xpath("//svg"))

    # lower case: the HTML parser normalises <SCRIPT> and HREF for the browser
    lowered = figures.lower()
    for active in (
        "<script",
        "onload",
        "javascript:",
        "<foreignobject",
        "<object",
        "<img",
        "<not-an-svg-element",
        "x-init",
        "@import",
        "alert(",
        "<animate",  # also covers animateTransform and animateMotion
        "<set",
        "<mpath",
    ):
        assert active not in lowered, f"{active} survived the export"
    assert "evil.test" not in out, "nothing may point at the outside world"
    assert "data:image/png;base64,AAAA" in figures, "inline images are not a fetch"
    assert "#glyph-a" in figures, "same-document references are not a fetch"
    assert "url(#local-gradient)" in figures, "a local paint server is not a fetch"
    assert 'style="fill:\\d800;stroke:\\1 "' in figures


@pytest.mark.parametrize(
    "root",
    [
        '<iframe xmlns="http://www.w3.org/2000/svg" srcdoc="&lt;script&gt;x&lt;/script&gt;"/>',
        '<object xmlns="http://www.w3.org/2000/svg" data="https://evil.test/x.html"/>',
        '<script xmlns="http://www.w3.org/2000/svg">alert(1)</script>',
    ],
    ids=["iframe", "object", "script"],
)
def test_a_figure_that_is_not_an_svg_is_refused(report: Path, root: str) -> None:
    (report.parent.parent / ".cache" / "figs" / "decoding.svg").write_text(
        root, encoding="utf-8"
    )
    out = single_file.build_single_file_html(report, served_root=report.parent.parent)

    doc = LH.fromstring(out)
    msg = "the sanitiser removes elements from their parents: the root has none"
    assert not doc.xpath("//iframe | //object"), msg
    assert "evil.test" not in out, msg
    assert "alert(1)" not in out, msg
    assert single_file.NO_TWIN_NOTE in out, (
        "refused as an unusable figure, not failing the export"
    )


def _export_tree(report: Path) -> tuple[Path, Path]:
    """Record the ``report`` fixture so ``collect_export_files`` finds it."""
    output_dir = report.parent.parent
    cache_dir = output_dir / ".cache"
    _assets.write_static_bundle(output_dir)
    for panel in PANELS:
        (cache_dir / "figs" / f"{panel}.html").write_text(
            "<html>interactive panel</html>", encoding="utf-8"
        )
    write_record(
        output_dir,
        "slug",
        {
            "study": "Slug",
            "report": str(report.relative_to(output_dir).as_posix()),
            "figures": {},
            "cache_deps": {"top_level": ["figs"], "branches": []},
        },
    )
    return output_dir, cache_dir


def _export_args(output_dir: Path, cache_dir: Path, as_json: bool) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    _export.add_arguments(parser)
    argv = [
        "--output-dir",
        str(output_dir),
        "--cache-dir",
        str(cache_dir),
        "--no-build-index",
        "--single-file",
    ]
    if as_json:
        argv.append("--json")
    return parser.parse_args(argv)


def test_export_command(
    report: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    output_dir, cache_dir = _export_tree(report)
    # Independent matplotlib SVGs reuse IDs. Both figures must survive inlining
    # and the second manifest collection performed by `export --single-file`.
    for name in ("decoding", "grand_average"):
        svg = cache_dir / "figs" / f"{name}.svg"
        svg.write_text(
            svg.read_text(encoding="utf-8").replace("<rect ", '<rect id="patch_1" '),
            encoding="utf-8",
        )
    _export.run(_export_args(output_dir, cache_dir, as_json=True))
    payload = json.loads(capsys.readouterr().out)  # --json feeds a sync step
    msg = "progress lines beside the manifest would leave stdout unparsable"
    assert [Path(e["path"]).name for e in payload["single_file"]] == [
        f"{report.stem}{single_file.SINGLE_FILE_SUFFIX}"
    ], msg
    row = payload["single_file"][0]
    assert row["size_bytes"] > 0
    msg = "a converted and a failed report share their keys"
    assert set(row) == {"rel_path", "source", "path", "size_bytes", "error"}, msg
    assert row["error"] is None
    offline = Path(row["path"])
    assert offline.read_text(encoding="utf-8").count('id="patch_1"') == 2
    assert any(
        f["path"] == str(offline) and f["kind"] == "single_file" for f in payload["files"]
    )
    _export.run(_export_args(output_dir, cache_dir, as_json=False))
    out = capsys.readouterr().out
    assert "Self-contained copies:" in out
    assert f"{report.stem}{single_file.SINGLE_FILE_SUFFIX}" in out

    def blocked(*args, **kwargs):
        raise OSError("CDN unavailable")

    previous = offline.read_bytes()
    monkeypatch.setattr(_assets, "export_alpine", _fetch_alpine)
    monkeypatch.setattr(
        _assets, "build_opener", lambda *_: types.SimpleNamespace(open=blocked)
    )
    _export.run(_export_args(output_dir, cache_dir, as_json=True))
    failure = json.loads(capsys.readouterr().out)["single_file"][0]
    assert failure["path"] is None
    assert "Check access to" in failure["error"]
    assert offline.read_bytes() == previous


def test_export_command_refuses_a_report_outside_the_output_tree(
    report: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "elsewhere" / "report.html"
    outside.parent.mkdir(parents=True)
    outside.write_text("<html></html>", encoding="utf-8")
    manifest = types.SimpleNamespace(
        files=[
            types.SimpleNamespace(
                kind="report", rel_path="../elsewhere/report.html", path=outside
            )
        ]
    )
    results = _export._write_single_files(
        manifest, report.parent.parent, None, progress=False
    )
    msg = "the copy lands beside a source the manifest points out of the tree"
    assert [r["path"] for r in results] == [None], msg
    assert "outside" in results[0]["error"]
    assert set(results[0]) == {"rel_path", "source", "path", "size_bytes", "error"}
    assert not list(outside.parent.glob(f"*{single_file.SINGLE_FILE_SUFFIX}")), msg


def test_chrome_bundle() -> None:
    bundle = _assets.bundle_export_chrome()
    offenders = [
        line for line in bundle.splitlines() if line.startswith(("import ", "export "))
    ]
    assert not offenders, "import / export are syntax errors in a classic <script>"
    for symbol in (
        "function onReady",
        "function fitIframe",
        "function figureSwitch",
        "alpine:init",
    ):
        assert symbol in bundle, f"{symbol} missing from the bundle"
    msg = "the events browser would drag in six CDN libraries and the cached parquet"
    assert "eventsBrowser" not in bundle, msg


def test_export_fetches_alpine_only_on_demand_and_rejects_changed_bytes(monkeypatch):
    script_url = _assets.ALPINE_CDN
    notice_url = _assets._ALPINE_LICENSE_URL
    payloads = {script_url: b'void "</script>";', notice_url: b"Example notice\n"}
    calls = []

    def open_asset(url, *, timeout):
        calls.append((url, timeout))
        return io.BytesIO(payloads[url])

    monkeypatch.setattr(
        _assets, "build_opener", lambda *_: types.SimpleNamespace(open=open_asset)
    )
    _fetch_alpine.cache_clear()
    try:
        _assets.static_bundle_contents()
        assert calls == []
        with pytest.raises(RuntimeError, match="Alpine.js failed its integrity check"):
            _fetch_alpine()
        monkeypatch.setattr(
            _assets, "_ALPINE_SHA256", hashlib.sha256(payloads[script_url]).hexdigest()
        )
        with pytest.raises(RuntimeError, match="MIT notice failed its integrity check"):
            _fetch_alpine()
        monkeypatch.setattr(
            _assets,
            "_ALPINE_LICENSE_SHA256",
            hashlib.sha256(payloads[notice_url]).hexdigest(),
        )
        script = _fetch_alpine()
        assert "Example notice" in script and "<\\/script>" in script
        assert script == _fetch_alpine()
        assert calls == [(script_url, 10), (script_url, 10), (notice_url, 10)] + [
            (script_url, 10),
            (notice_url, 10),
        ]
        _fetch_alpine.cache_clear()
        payloads[script_url] = b" " * (128 * 1024 + 1)
        with pytest.raises(RuntimeError, match="exceeds the .* download limit"):
            _fetch_alpine()
    finally:
        _fetch_alpine.cache_clear()


def test_js_and_python_exports_agree() -> None:
    # the button and the CLI are two implementations of one transform
    js = _assets.read_static("single_file_export.js")
    module = _assets.static_bundle_contents()[_assets.EXPORT_MESSAGES_FILE]
    messages = json.loads(
        module.removeprefix("export const messages = ").removesuffix(";\n")
    )
    assert "const NO_TWIN_NOTE = messages.no_twin;" in js
    assert "const EVENTS_NOTE = messages.events;" in js
    msg = "a reader gets the same wording whichever path ran"
    assert messages["no_twin"] == single_file.NO_TWIN_NOTE, msg
    assert messages["events"] == single_file.EVENTS_NOTE, msg
    assets = _assets.static_bundle_contents()
    prefix = assets["single_file_export.js"].splitlines()[0]
    packaged = json.loads(prefix.removeprefix("const exportAssets = ").removesuffix(";"))
    assert packaged["stylesheet"] == _assets.export_page_style()
    assert packaged["scripts"] == list(_assets.export_scripts())
    assert packaged["alpine"] == {
        "script": {
            "url": _assets.ALPINE_CDN,
            "integrity": "sha256-NY2a+7GrW++i9IBhowd25bzXcH9BCmBrqYX5i8OxwDQ=",
        },
        "license": _assets._asset_pin(
            _assets._ALPINE_LICENSE_URL, _assets._ALPINE_LICENSE_SHA256
        ),
    }
    assert "alpine-3.14.1.min.js" not in assets
    msg = "a dropdown claims the toolbar it names, else the grand average is lost"
    assert "cfg.dlBtn" in js and "cfg.copyBtn" in js, msg
    assert "switchConfigFor(section, toolbar)" in js, msg
    assert "removeSwitchControls(doc)" in js, "removal must be a final sweep"
    msg = "importNode copies a select's attributes, not the reader's selection"
    assert "copyLiveSelections(doc)" in js, msg
    assert "selectedIndex" in js, "pair options by index, not by value"
    assert "sanitizeSvg(root)" in js
    for tag in single_file._SVG_ALLOWED_TAGS:  # two sanitisers: their lists must be equal
        assert f'"{tag}"' in js, f"{tag} not allowed by the browser path"
    for attr in (*single_file._SVG_REF_ATTRS, *single_file._SVG_FETCH_ATTRS):
        assert f'"{attr}"' in js, attr
    assert "canonicalCss" in js and "@import" in js and "data:" in js
    assert 'local.startsWith("x-")' in js
    assert "fetchTextInside(panel.url, servedRoot)" in js
    assert "canonicalResourceUrl(target)" in js
    assert "decodeURIComponent(path)" in js
    assert "canonicalTarget.origin !== canonicalRoot.origin" in js
    assert "!canonicalTarget.pathname.startsWith(rootPath)" in js
    assert 'classList.contains("ga-toggle")' in js
    assert '.includes("gaToggle")' in js, "the Python path's fallback for old reports"
    assert 'el.tagName === "IFRAME" ? el : plotlyWrapper(el)' in js
    assert "target.replaceWith(noteNode(doc, NO_TWIN_NOTE))" in js
    msg = "the fMRI widget's config sits on a <div>, not on its select"
    assert 'removeAttribute("x-data")' in js, msg
    allowed = js.split("const SVG_ALLOWED_TAGS", 1)[1].split("]);", 1)[0]
    msg = "SVG selectors must not join the page's cascade"
    assert '"style",' not in allowed, msg
    assert 'root.setAttribute("stroke-linejoin", "round")' in js


def test_resolve_reads_the_virtual_cache_prefix_and_refuses_escapes(
    tmp_path: Path,
) -> None:
    served = tmp_path / "out"
    report = served / "foo" / "foo_validation.html"
    report.parent.mkdir(parents=True)
    shared = tmp_path / "cache"
    (shared / "fig").mkdir(parents=True)
    (shared / "fig" / "a.svg").write_text(SVG, encoding="utf-8")

    assert single_file._resolve(served, report, "../_cache/fig/a.svg", shared) is None
    allowed_tops = frozenset({"fig"})
    found = single_file._resolve(
        served, report, "../_cache/fig/a.svg", shared, allowed_tops
    )
    assert found == served / "_cache" / "fig" / "a.svg"
    with pytest.raises(ValueError, match="not a source dependency"):
        single_file._read_resource(found, served, shared)
    assert (
        single_file._read_resource(found, served, shared, allowed_tops).decode("utf8")
        == SVG
    )
    msg = "no cache root"
    assert single_file._resolve(served, report, "../_cache/fig/a.svg") is None, msg
    assert single_file._resolve(served, report, "../../cache/fig/a.svg", shared) is None
