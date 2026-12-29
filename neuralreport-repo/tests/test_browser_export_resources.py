# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Static browser/Python resource contracts; these do not execute a browser DOM."""

from neuralreport._assets import read_static


def test_browser_cleanup_runs_after_figures_before_packaged_scripts():
    js = read_static("single_file_export.js")
    body = js.split('async function buildDocument(layout = "tabs")', 1)[1]
    cleanup = body.index("await cleanOfflineResources(")
    assert body.index("await inlineFigure(") < cleanup
    assert body.index("removeSwitchControls(doc)") < cleanup
    assert body.index('"#export-single-file, #export-layout, #back-to-index"') < cleanup
    assert cleanup < body.index("style.textContent = exportAssets.stylesheet")
    assert cleanup < body.index("doc.body.appendChild(tag)")
    assert 'new URL("../", import.meta.url)' in body
    assert "rootHint ? new URL(rootHint, location.href)" in body
    assert "servedRoot.origin !== location.origin" in body
    assert "fetchTextInside(" not in body


def test_browser_resource_policy_rejects_remote_and_encoded_fetches():
    js = read_static("single_file_export.js")
    assert "async function inlineImageUrl" in js
    assert "decodeURIComponent(probe)" in js
    assert 'startsWith("//")' in js
    assert "IMAGE_MIMES[extension]" in js
    assert "await fetchResourceInside(raw, servedRoot)" in js
    assert 'redirect: "error"' in js
    assert "canonicalTarget.origin !== canonicalRoot.origin" in js
    assert "!canonicalTarget.pathname.startsWith(rootPath)" in js
    assert "new Blob([await res.arrayBuffer()], { type: mime })" in js
    assert "reader.readAsDataURL(blob)" in js


def test_browser_final_cleanup_removes_resource_elements_and_attrs():
    js = read_static("single_file_export.js")
    cleanup = js.split("async function cleanOfflineResources", 1)[1].split(
        "// Export every task", 1
    )[0]
    for name in (
        "audio",
        "video",
        "source",
        "track",
        "object",
        "embed",
        "applet",
        "base",
        "iframe",
        "script",
        "frame",
        "frameset",
        "srcdoc",
        "srcset",
        "poster",
        "ping",
        "action",
        "formaction",
        "background",
        "lowsrc",
        "dynsrc",
        "codebase",
        "archive",
        "manifest",
        "data-src",
        "data-base-svg",
        "data-task-src",
    ):
        assert f'"{name}"' in cleanup
    assert 'local.startsWith("on")' in cleanup
    assert 'name.startsWith("x-")' in cleanup
    assert 'name.startsWith("@")' in cleanup
    assert 'name.startsWith(":")' in cleanup
    assert "el.removeAttributeNode(attr)" in cleanup
    assert "else el.remove()" in cleanup


def test_browser_images_svg_css_and_navigation_preservation():
    js = read_static("single_file_export.js")
    assert "svgNode(doc, text)" in js
    assert "new XMLSerializer().serializeToString(svg)" in js
    assert 'doc.querySelectorAll("svg").forEach(sanitizeSvg)' in js
    assert "const style = reportInlineStyle(attr.value)" in js
    assert 'tag === "img" ? taskResource(el) : el.getAttribute(attr)' in js
    assert '["http", "https"].includes' in js
    assert '["a", "area"].includes(tag)' in js
    assert '["icon", "apple-touch-icon"].includes(r)' in js
    assert 'name?.toLowerCase() === "viewport"' in js
    assert 'charset?.toLowerCase() === "utf-8"' in js
    assert 'layout === "tabs"' in js
    assert '`${base || "report"}.single.html`' in js
