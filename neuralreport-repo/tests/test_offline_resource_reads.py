# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Offline resource reads cannot use upward hints or follow changed cache links."""

import base64
from unittest.mock import Mock

import pytest
from lxml import html

from neuralreport import _output, cli, single_file


@pytest.mark.parametrize(
    "api", [single_file.build_single_file_html, single_file.write_single_file]
)
@pytest.mark.parametrize(
    "control",
    [
        '<button id="export-single-file" data-served-root="../">Export</button>',
        '<button id="export-single-file" data-static-url="../_static">Export</button>',
        '<script src="../_static/report.js"></script>',
    ],
)
def test_flat_html_cannot_authorize_parent_resources(tmp_path, monkeypatch, api, control):
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    report = report_dir / "flat_validation.html"
    report.write_text(
        f'<html><head>{control}</head><body><img src="../secret.png"></body></html>',
        encoding="utf-8",
    )
    (tmp_path / "secret.png").write_bytes(b"parent secret sentinel")
    resource = Mock(
        side_effect=AssertionError("Upward hints must fail before resource reading")
    )
    monkeypatch.setattr(single_file, "_read_resource", resource)
    with pytest.raises(ValueError, match="explicit trusted served_root"):
        api(report)
    assert not resource.called
    assert not report.with_name(report.stem + ".single.html").exists()


def test_no_hint_uses_only_report_directory(tmp_path):
    directory = tmp_path / "reports"
    directory.mkdir()
    report = directory / "flat_validation.html"
    report.write_text(
        '<html><body><img src="../secret.png"></body></html>', encoding="utf-8"
    )
    secret = b"parent secret sentinel"
    (tmp_path / "secret.png").write_bytes(secret)
    result = single_file.build_single_file_html(report)
    assert not html.fromstring(result).xpath("//img")
    assert base64.b64encode(secret).decode() not in result


@pytest.mark.parametrize("kind", ["raster", "svg", "cached-html"])
def test_resource_substitution_after_resolve_is_not_followed(tmp_path, monkeypatch, kind):
    root = tmp_path / "served"
    root.mkdir()
    suffix = {"raster": ".png", "svg": ".svg", "cached-html": ".html"}[kind]
    resource = root / ("figure" + suffix)
    svg = '<svg xmlns="http://www.w3.org/2000/svg"><text>original figure</text></svg>'
    resource.write_text(svg if kind != "raster" else "original raster", encoding="utf-8")
    report = root / "report_validation.html"
    if kind == "svg":
        content = '<section><div class="figure-toolbar"><button data-src="figure.svg"></button></div><img src="figure.svg"></section>'
    elif kind == "cached-html":
        content = '<div class="task-panel" data-task-panel="first"><iframe src="figure.html"></iframe></div>'
    else:
        content = '<img src="figure.png">'
    report.write_text(f"<html><body>{content}</body></html>", encoding="utf-8")
    outside = tmp_path / ("secret" + suffix)
    secret = b"secret file contents sentinel"
    outside.write_bytes(secret)
    resolve = single_file._resolve
    triggered = False

    def substitute(
        served_root, report_path, url, cache_root=None, allowed_tops=frozenset()
    ):
        nonlocal triggered
        result = resolve(served_root, report_path, url, cache_root, allowed_tops)
        if result == resource and not triggered:
            triggered = True
            resource.rename(resource.with_name("parked" + suffix))
            resource.symlink_to(outside)
        return result

    monkeypatch.setattr(single_file, "_resolve", substitute)
    result = single_file.build_single_file_html(report, served_root=root)
    assert triggered
    assert not html.fromstring(result).xpath("//img|//svg|//iframe")
    assert base64.b64encode(secret).decode() not in result
    assert outside.read_bytes() == secret


def test_resource_parent_swap_stays_on_opened_directory(tmp_path, monkeypatch):
    root = tmp_path / "served"
    images = root / "images"
    images.mkdir(parents=True)
    original = b"original image sentinel"
    (images / "plot.png").write_bytes(original)
    report = root / "flat_validation.html"
    report.write_text(
        '<html><body><img src="images/plot.png"></body></html>', encoding="utf-8"
    )
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = b"outside secret sentinel"
    (outside / "plot.png").write_bytes(secret)
    read = _output.read_bytes_at
    triggered = False

    def swap(directory_fd, name):
        nonlocal triggered
        if name == "plot.png" and not triggered:
            triggered = True
            images.rename(root / "parked")
            images.symlink_to(outside, target_is_directory=True)
        return read(directory_fd, name)

    monkeypatch.setattr(_output, "read_bytes_at", swap)
    result = single_file.build_single_file_html(report, served_root=root)
    image = html.fromstring(result).xpath("//img/@src")[0]
    assert triggered and base64.b64decode(image.split(",", 1)[1]) == original
    assert base64.b64encode(secret).decode() not in result
    assert (outside / "plot.png").read_bytes() == secret


@pytest.mark.parametrize("entry", ["directory", "symlink"])
def test_nonregular_resources_are_refused(tmp_path, entry):
    root = tmp_path / "served"
    root.mkdir()
    resource = root / "plot.png"
    if entry == "directory":
        resource.mkdir()
    else:
        target = tmp_path / "outside.png"
        target.write_bytes(b"outside")
        resource.symlink_to(target)
    report = root / "flat_validation.html"
    report.write_text('<html><body><img src="plot.png"></body></html>', encoding="utf-8")
    assert not html.fromstring(
        single_file.build_single_file_html(report, served_root=root)
    ).xpath("//img")


def test_dry_run_unknown_task_matches_real_validation_error(tmp_path, monkeypatch):
    config = tmp_path / "tasks.toml"
    config.write_text('study_name = "Test2023Meg"\n[tasks.known]\n', encoding="utf-8")
    forbidden = Mock(side_effect=AssertionError("Dry-run must not load or score a study"))
    monkeypatch.setattr(cli, "validate_study", forbidden)
    with pytest.raises(ValueError, match="Task 'missing' not found"):
        cli.main(
            [
                "--config",
                str(config),
                "--task",
                "missing",
                "--dry-run",
                "--output-dir",
                str(tmp_path),
            ]
        )
    assert not forbidden.called
