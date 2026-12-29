# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import pytest

import neuralset as ns
from neuralfetch._explorer import renderer
from neuralreport import _assets, index, study_explorer
from neuralset.events import study


@pytest.fixture
def catalog(monkeypatch):
    info = study.StudyInfo(
        data_shape=(8, 360_000),
        event_types_in_query={"Eeg", "Word"},
        frequency=100,
        num_events_in_query=10,
        num_subjects=3,
        num_timelines=2,
    )
    entries = {
        "Example": SimpleNamespace(
            __module__="neuralfetch.studies.example",
            _info=info,
            aliases=(),
            description="Synthetic report adapter fixture",
            neuro_types=lambda: frozenset({"Eeg"}),
            requirements=(),
            url="https://example.org/study",
        )
    }
    monkeypatch.setattr(ns.Study, "catalog", lambda: entries)


def test_build_explorer_runtime(catalog, tmp_path, capsys):
    config = {"report_index_url": "https://example.org/reports", "title": "Example"}
    html = study_explorer.build_explorer(str(tmp_path), config=config)
    assert (tmp_path / index.EXPLORER_FRAGMENT).read_text(encoding="utf-8") == html
    assert index.study_preview_actions() in html
    assert html == renderer.StudyInfoSummaries.model_validate(
        config | {"report_index_url": "index.html"}
    ).render_html_fragment(preview_html=index.study_preview_actions())
    assert '<div id="study-explorer"' in html
    assert '<script type="module">' in html
    assert not any(
        marker in html
        for marker in (
            "<!doctype",
            "<html",
            "<body",
            "<dialog",
            "x-data=",
            'class="explorer-header"',
            'class="explorer-site-nav"',
        )
    )
    assert 'data-report-index-url="index.html"' in html
    assert config["report_index_url"] == "https://example.org/reports"
    assets = _assets.static_bundle_contents()
    assert {p.name for p in (tmp_path / "_static").iterdir()} == set(assets)
    assert all(
        (tmp_path / "_static" / name).read_text(encoding="utf-8") == text
        for name, text in assets.items()
    )
    assert capsys.readouterr().out == ""
    (tmp_path / "_static" / "index_app.js").unlink()
    study_explorer.build_explorer(tmp_path, config=config)
    assert (tmp_path / "_static" / "index_app.js").read_text(encoding="utf-8") == assets[
        "index_app.js"
    ]


def test_build_explorer_writes_to_its_pinned_root(catalog, monkeypatch, tmp_path):
    root = tmp_path / "site"
    root.mkdir()
    retained = tmp_path / "original-site"
    write_assets = _assets._write_static_bundle_at

    def replace_path(fd):
        root.rename(retained)
        root.mkdir()
        write_assets(fd)

    monkeypatch.setattr(_assets, "_write_static_bundle_at", replace_path)
    study_explorer.build_explorer(root)
    assert list(root.iterdir()) == []
    assert (retained / index.EXPLORER_FRAGMENT).is_file()
    assert (retained / "_static" / "index_app.js").is_file()


def test_failure_preserves_previous_output(catalog, monkeypatch, tmp_path):
    output = tmp_path / index.EXPLORER_FRAGMENT
    output.write_text("previous", encoding="utf-8")
    for config in (
        {"unknown": True},
        {"report_index_url": "javascript:alert(1)"},
        {"device_colors": {"Eeg": "red; background:url(x)"}},
    ):
        with pytest.raises(ValueError):
            study_explorer.build_explorer(tmp_path, config=config)
    with monkeypatch.context() as patch:
        patch.setattr(ns.Study, "catalog", dict)
        with pytest.raises(RuntimeError, match="No studies with StudyInfo"):
            study_explorer.build_explorer(tmp_path)
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise RuntimeError("render failed")

        patch.setattr(renderer.StudyInfoSummaries, "_render_body", fail)
        with pytest.raises(RuntimeError, match="render failed"):
            study_explorer.build_explorer(tmp_path)
    assert output.read_text(encoding="utf-8") == "previous"
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("link", ["root", "component", "static", "html", "asset"])
def test_build_explorer_rejects_symlinks(catalog, tmp_path, link):
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "sentinel"
    sentinel.write_text("protected", encoding="utf-8")
    root = tmp_path / "site"
    if link == "root":
        root.symlink_to(outside, target_is_directory=True)
    elif link == "component":
        root.symlink_to(outside, target_is_directory=True)
        root = root / "child"
        (outside / "child").mkdir()
    else:
        root.mkdir()
        if link == "static":
            (root / "_static").symlink_to(outside, target_is_directory=True)
        elif link == "html":
            (root / index.EXPLORER_FRAGMENT).symlink_to(sentinel)
        else:
            (root / "_static").mkdir()
            (root / "_static" / "index_app.js").symlink_to(sentinel)
    with pytest.raises((OSError, ValueError)):
        study_explorer.build_explorer(root)
    assert sentinel.read_text(encoding="utf-8") == "protected"
    assert not (outside / index.EXPLORER_FRAGMENT).exists()
    assert not (outside / "_static").exists()
    if link == "component":
        assert not list((outside / "child").iterdir())
    if link == "asset":
        assert list((root / "_static").iterdir()) == [root / "_static" / "index_app.js"]
        assert not (root / index.EXPLORER_FRAGMENT).exists()


def test_existing_root_required(catalog, tmp_path):
    with pytest.raises(FileNotFoundError):
        study_explorer.build_explorer(tmp_path / "missing")
    with pytest.raises(ValueError, match="parent traversal"):
        study_explorer.build_explorer(tmp_path / "missing" / "..")
    assert not list(tmp_path.iterdir())
