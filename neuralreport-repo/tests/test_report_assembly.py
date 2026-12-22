# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import re
import stat
import typing as tp
from pathlib import Path

import exca
import mne
import numpy as np
import pandas as pd
import pydantic
import pytest
from exca.steps import backends
from helpers import DISCOVERED, STAMP, _make_synthetic_scores, report_rel

import neuralreport as validation_runner
import neuralset as ns
from neuralreport import (
    StudyValidation,
    _analysis,
    _assets,
    builders,
    cache_urls,
    figures,
    report,
    template,
)
from neuralreport._timeline_cache import events_url_map
from neuralreport._utils import record_path_for
from neuralreport.ascii_summary import render_summary, sparkline
from neuralreport.cache_urls import served_path
from neuralreport.config import _resolve_validation
from neuralreport.figures import _sections, _steps
from neuralreport.neural_report import _collect_results
from neuralreport.report._assemble import ReportContext
from neuralreport.report._common import _figure_section_url
from neuralreport.verdict import build_summary
from neuralset.events import study

if tp.TYPE_CHECKING:
    import pytest_mock


def test_generate_report(tmp_path: Path) -> None:
    study_cls = study.STUDIES["Test2023Meg"]
    base = DISCOVERED["Test2023Meg"]
    assert base.decoding is not None
    v = base.model_copy(  # the peak-score table is off by default
        update={"decoding": base.decoding.model_copy(update={"show_peak_table": True})}
    )
    scores = _make_synthetic_scores(n_subjects=1, n_times=3)
    report_path = tmp_path / "Test2023Meg_validation.html"
    out = validation_runner.generate_report(
        study_cls, v, report_path, decoding_scores=scores
    )
    assert out == report_path, "the flat HTML is written at the given path"
    assert out.is_file()
    content = out.read_text("utf-8")
    assert "Test2023Meg" in content
    assert "neuralset" in content
    assert "Peak Score" in content
    assert "Generated on" in content
    assert 'id="back-to-index" class="theme-toggle" href="./index.html"' in content
    msg = "figures are linked from the cache: no legacy assets/ dir"
    assert not (tmp_path / "assets").exists(), msg
    msg = "the JS is served as ES modules from a colocated _static/, not inlined"
    assert '<script type="module" src="_static/report.js"></script>' in content, msg
    msg = "before the Alpine CDN tag"
    assert content.index('src="_static/report.js"') < content.index("<script defer"), msg
    for name in (
        "report.js",
        "figure_switch.js",
        "ui.js",
        "events_browser.js",
    ):
        assert (tmp_path / "_static" / name).is_file()


def test_render_report_static_url_passthrough() -> None:
    sections: list[template.Section] = [
        {"id": "meta", "title": "Meta", "group": "Metadata", "html": "<p>x</p>"}
    ]
    flat = template.render_report("T", sections)
    assert '<script type="module" src="_static/report.js"></script>' in flat
    nested = template.render_report("T", sections, static_url="../_static")
    msg = "a report in its study folder loads ../_static"
    assert '<script type="module" src="../_static/report.js"></script>' in nested, msg


def test_write_static_bundle_memoized_per_root(tmp_path: Path) -> None:
    # a runner batch writes the bundle per report and for the index, in one root
    _assets._write_static_bundle_once.cache_clear()  # isolated from sibling tests

    dest = _assets.write_static_bundle(tmp_path)
    for name in _assets.STATIC_MODULE_FILES:
        assert (dest / name).is_file()

    victim = dest / _assets.STATIC_MODULE_FILES[0]
    victim.unlink()
    again = _assets.write_static_bundle(tmp_path / ".")  # another spelling of the root
    assert again == dest
    msg = "memoized per directory pair: a rewrite would recreate the deleted module"
    assert not victim.exists(), msg
    sentinel = tmp_path / "outside.js"
    sentinel.write_text("protected", encoding="utf8")
    victim.symlink_to(sentinel)
    with pytest.raises(ValueError, match="regular file"):
        _assets.write_static_bundle(tmp_path)
    assert sentinel.read_text(encoding="utf8") == "protected"
    victim.unlink()
    dest.rename(tmp_path / "old-static")
    refreshed = _assets.write_static_bundle(tmp_path)
    assert (refreshed / victim.name).read_text(encoding="utf8") == _assets.read_static(
        victim.name
    )

    _assets._write_static_bundle_once.cache_clear()


def test_static_bundle_safe_writes_and_shared_permissions(tmp_path: Path) -> None:
    root = tmp_path / "site"
    root.mkdir(mode=0o2770)
    root.chmod(0o2770)
    previous = os.umask(0o022)
    try:
        static = _assets.write_static_bundle(root)
        assert static.stat().st_mode & stat.S_IWGRP
        assert all(
            (static / name).stat().st_mode & stat.S_IWGRP
            for name in _assets.static_bundle_contents()
        )
        outside = tmp_path / "outside"
        outside.mkdir()
        alias = tmp_path / "alias"
        alias.symlink_to(outside, target_is_directory=True)
        with pytest.raises(OSError):
            _assets.write_static_bundle(alias)
        static.rename(root / "old-static")
        static.symlink_to(outside, target_is_directory=True)
        with pytest.raises(OSError):
            _assets.write_static_bundle(root)
        assert not list(outside.iterdir())
    finally:
        os.umask(previous)


def test_generate_report_includes_verdict_section_and_pill(tmp_path: Path) -> None:
    study_cls, v = _resolve_validation("Test2023Meg", DISCOVERED)
    scores = _make_synthetic_scores(n_subjects=1, n_times=3)
    summary = build_summary(
        study_name="Test2023Meg",
        validation=v,
        decoding_scores=scores,
        tier="light",
    )
    report_path = tmp_path / "Test2023Meg_validation.html"
    out = validation_runner.generate_report(
        study_cls, v, report_path, decoding_scores=scores, summary=summary
    )
    content = out.read_text("utf-8")
    assert "Validation Verdict" in content
    assert "Overall verdict" in content
    assert "verdict-pill" in content
    msg = "the header pill links to the verdict section"
    assert 'href="#validation-verdict"' in content, msg
    assert "verdict-table" in content


def test_generate_report_sections_and_events_browser(tmp_path: Path) -> None:
    study_cls = study.STUDIES["Test2023Meg"]
    study_instance = study_cls(path=tmp_path / "study")
    events = study_instance.run()
    base = DISCOVERED["Test2023Meg"]
    assert base.evoked is not None
    v = base.model_copy(
        update={"evoked": base.evoked.model_copy(update={"show_qc": True})}
    )
    scores = _make_synthetic_scores(n_subjects=2, n_times=4)
    url_map = {  # events are read client-side from the colocated parquet cache
        str(tl): f".cache/fake/{i}.parquet"
        for i, tl in enumerate(events["timeline"].unique())
    }
    report_path = tmp_path / "Test2023Meg_validation.html"
    out = validation_runner.generate_report(
        study_cls,
        v,
        report_path,
        decoding_scores=scores,
        events=events,
        events_url_map=url_map,
    )
    assert out == report_path
    assert out.is_file()
    content = out.read_text("utf-8")
    assert "Group Grand Average" in content
    assert "Validation Configuration" in content
    msg = "the merged config as a copy-pasteable, highlighted TOML block"
    assert "Full Configuration (TOML)" in content, msg
    assert 'id="merged-config-toml"' in content
    assert 'data-copy-target="merged-config-toml"' in content
    assert 'class="tok-table"' in content
    msg = "decoding is an interactive plot, events the interactive browser"
    assert "Grand Average (Decoding)" not in content, msg
    assert "Events Preview" not in content, msg
    msg = "the served events_browser.js Alpine component, mounted with its config"
    assert 'x-data="eventsBrowser(' in content, msg
    assert 'x-ref="table"' in content
    assert 'x-ref="slider"' in content
    assert "data-events-browser=" not in content
    msg = "the parquet URL rides in the config, read client-side with hyparquet"
    assert ".cache/fake/0.parquet" in content, msg
    msg = "nothing is copied next to the report"
    assert not (tmp_path / "assets" / "participants").exists(), msg


def test_generate_report_raises_without_url_map(tmp_path: Path) -> None:
    study_cls = study.STUDIES["Test2023Meg"]
    study_instance = study_cls(path=tmp_path / "study")
    events = study_instance.run()
    v = DISCOVERED["Test2023Meg"]

    with pytest.raises(ValueError, match="cached parquet URL"):
        validation_runner.generate_report(
            study_cls,
            v,
            tmp_path / "Test2023Meg_validation.html",
            events=events,
        )


def test_filedir_handler_and_version_coupling(tmp_path: Path) -> None:
    class _Inner(pydantic.BaseModel):
        infra: exca.MapInfra = exca.MapInfra(version="1")

        @infra.apply(item_uid=str)
        def go(self, items: tp.Sequence[int]) -> tp.Iterator[int]:
            for i in items:
                yield i * 2

    class _Figs(pydantic.BaseModel):
        inner: _Inner = _Inner()
        label: str = "x"
        figures_infra: exca.MapInfra = exca.MapInfra(version="0")

        @figures_infra.apply(item_uid=str, cache_type="FileDir")
        def render(self, sections: tp.Sequence[str]) -> tp.Iterator[dict]:
            for s in sections:
                yield {f"{s}.svg": f"<svg>{self.label}:{s}</svg>"}

    served = tmp_path / "out"
    cache = served / ".cache"
    cache.mkdir(parents=True)

    figs = _Figs(figures_infra=exca.MapInfra(folder=str(cache), cluster=None))
    dirs = list(figs.render(["encoding", "drop_grid"]))
    msg = "FileDir caches each {filename: content} as a directory"
    assert all(Path(str(d)).is_dir() for d in dirs), msg

    cd = figs.figures_infra.cache_dict
    keys = sorted(cd.keys())
    assert keys == ["drop_grid", "encoding"]
    enc_dir = cache_urls.cache_entry_path(cd, "encoding")
    assert (enc_dir / "encoding.svg").read_text("utf-8") == "<svg>x:encoding</svg>"
    url = cache_urls.cache_relative_url(enc_dir, served, served)
    msg = "resolved under the served root"
    assert url is not None and url.startswith(".cache/") and "/encoding-" in url, msg

    uid0 = figs.figures_infra.uid()
    bumped = _Figs(
        inner=_Inner(infra=exca.MapInfra(version="2")),
        figures_infra=exca.MapInfra(folder=str(cache), cluster=None),
    )
    msg = "a nested infra.version bump changes the figure uid"
    assert bumped.figures_infra.uid() != uid0, msg
    other = _Figs(figures_infra=exca.MapInfra(folder=str(served / ".c2"), cluster=None))
    (served / ".c2").mkdir()
    assert other.figures_infra.uid() == uid0, "the cache folder is not in the uid"
    relabel = _Figs(
        label="y", figures_infra=exca.MapInfra(folder=str(cache), cluster=None)
    )
    assert relabel.figures_infra.uid() != uid0, "a render parameter is in the uid"


def test_figures_drop_grid_cached_and_servable(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    cache = out_dir / ".cache"
    study_folder = tmp_path / "study"

    study_cls, base = _resolve_validation("Test2023Meg", DISCOVERED)
    assert base.evoked is not None
    v = base.model_copy(
        update={"evoked": base.evoked.model_copy(update={"show_qc": True})}
    )
    assert v.decoding is not None, "Test2023Meg must have a [decoding] section"

    # scored on a clone: the canonical object stays deep-copyable for the figure uid
    dec = builders._build_sliding_window(
        "Test2023Meg",
        v,
        step_cfg=v.decoding,
        mode="decod",
        study_folder=study_folder,
        cache_dir=cache,
    )
    dec_scores = dec.model_copy(deep=True).run()

    study_config, _ = builders._build_study_config(
        "Test2023Meg", study_folder, cache, None, None
    )
    events_study = ns.Study.model_validate(study_config)
    events = events_study.run()
    url_map = events_url_map(events_study, report_dir=out_dir, served_root=out_dir)

    neuro = builders._build_neuro_extractor(v, cache_dir=cache)._extractor

    def _make_figures(decoding_obj: object) -> figures.ReportFigures:
        rf = figures.ReportFigures(
            validation=v,
            fmri=report._is_fmri(v),
            mesh=report._fmri_mesh(v),
            enc_metric=report._resolve_metric(v.encoding, v),
            study=ns.Study.model_validate(study_config),
            decoding=decoding_obj,
            encoding=None,
            neuro_extractor=neuro,
        )
        rf.figures_backend = backends.Cached(folder=cache)
        rf.matrices_backend = backends.Cached(folder=cache)
        rf.evoked_backend = backends.Cached(folder=cache)
        return rf

    rf = _make_figures(dec)
    report_path = out_dir / "test2023meg_validation.html"
    out = validation_runner.generate_report(
        study_cls,
        v,
        report_path,
        decoding_scores=dec_scores,
        events=events,
        cache_path=cache,
        study_path=study_folder,
        events_url_map=url_map,
        report_figures=rf,
    )
    content = out.read_text("utf-8")
    assert "Participants x Channels" in content
    m = re.search(r'<img src="([^"]*drop_grid\.svg)"', content)
    assert m is not None, "drop grid <img> not found in report"
    src = m.group(1)
    msg = "the drop grid is linked with a servable .cache/ URL"
    assert src.startswith(".cache/") and src.endswith("drop_grid.svg"), msg
    grid = cache_urls.resolve_cache_url(src, out_dir, out_dir)
    assert grid is not None and grid.is_file(), (
        "the linked SVG exists under the served root"
    )
    msg = "every figure lives in the colocated cache"
    assert not (out_dir / "assets").exists(), msg
    dm = re.search(r'data-src="([^"]*decoding\.svg)"', content)
    assert dm is not None, "decoding toolbar data-src not found in report"
    assert "download-img-btn" in content and "copy-img-btn" in content
    msg = "the decoding toolbar points at its cached static twin"
    twin = cache_urls.resolve_cache_url(dm.group(1), out_dir, out_dir)
    assert twin is not None and twin.is_file(), msg
    assert "Trial-averaged sensor responses" in content
    ga_svgs = list(cache.glob("**/grand_average.svg"))
    assert not ga_svgs, "synthetic participants have different sensor layouts"
    assert "Grand average withheld" in content
    participant_svgs = [p for p in cache.glob("**/*.svg") if p.stem.isdecimal()]
    assert participant_svgs
    msg = "the toy MEG config has no scaler: native units (fT)"
    assert all("fT" in p.read_text("utf-8") for p in participant_svgs), msg
    msg = "per-subject evoked objects are cached apart, reused by SVG re-renders"
    assert list(cache.glob("*_EvokedBuildStep*")), msg

    def _uid(step: tp.Any) -> str:
        return exca.ConfDict.from_model(step, uid=True, exclude_defaults=True).to_uid()

    uid0 = _uid(rf._render_step(figures.SECTION_DECODING))
    dec2 = builders._build_sliding_window(
        "Test2023Meg",
        v,
        step_cfg=v.decoding,
        mode="decod",
        study_folder=study_folder,
        cache_dir=cache,
    )
    assert isinstance(dec2[-1], _analysis.ScatterDataset)
    assert isinstance(dec2[-1].body, _analysis.Analysis)
    dec2[-1].body.estimator.train_query = "index >= 1"
    uid1 = _uid(_make_figures(dec2)._render_step(figures.SECTION_DECODING))
    msg = "the analysis chain's full config flows into the render-step uid"
    assert uid1 != uid0, msg


def test_report_figures_scores_degrades_gracefully_on_run_failure(
    mocker: "pytest_mock.MockerFixture",
) -> None:
    v = StudyValidation(event_type="Action", start=-0.1, stop=0.5)
    broken = mocker.Mock()
    broken.model_copy.return_value.run.side_effect = RuntimeError("boom")

    rf = figures.ReportFigures(validation=v, encoding=broken, decoding=None)
    msg = "a failing analysis (e.g. AlignmentError) drops its section, as in runner.py"
    assert rf._scores("encoding") is None, msg
    broken.model_copy.assert_called_once_with(deep=True)
    assert rf._scores("encoding") is None
    broken.model_copy.assert_called_once_with(deep=True)  # memoized: not re-run


def _cached_figures(folder: Path, **kwargs: tp.Any) -> tp.Any:
    """A ``ReportFigures`` whose section renders cache into *folder*."""
    v = StudyValidation(event_type="Action", start=-0.1, stop=0.5)
    rf = figures.ReportFigures(validation=v, decoding=None, encoding=None, **kwargs)
    rf.figures_backend = backends.Cached(folder=folder)
    return rf


def _stub_render(
    rf: tp.Any, monkeypatch: pytest.MonkeyPatch, files: dict[str, str]
) -> list[str]:
    """Make ``_render_section`` return *files*; return the list of sections it saw."""
    seen: list[str] = []

    def _render_section(section: str) -> dict[str, str]:
        seen.append(section)
        return files

    monkeypatch.setattr(rf, "_render_section", _render_section)
    return seen


@pytest.mark.parametrize("with_scores", [False, True])
def test_evoked_render_includes_unscored_participants(
    with_scores: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v = StudyValidation(event_type="Stimulus", evoked={})
    events = pd.DataFrame({"subject": ["Demo/100", "Demo/2"]})
    scores = (
        _make_synthetic_scores(n_subjects=1).assign_coords(subject=["Demo/100"])
        if with_scores
        else None
    )
    rf = figures.ReportFigures(
        validation=v, figures_backend=backends.Cached(folder=tmp_path)
    )
    rf.inject_results(events=events, decoding_scores=scores)
    evoked = mne.EvokedArray(
        np.ones((2, 10)) * 1e-6,
        mne.create_info(["Fz", "Cz"], 100.0, "eeg"),
        tmin=-0.1,
    )

    def participant_evokeds(
        self: figures.ReportFigures, participants: tp.Sequence[str]
    ) -> tp.Iterator[tuple]:
        assert list(participants) == ["Demo/2", "Demo/100"]
        return iter([(evoked, "ERP", True)] * len(participants))

    monkeypatch.setattr(figures.ReportFigures, "participant_evokeds", participant_evokeds)
    ctx = ReportContext.build(
        study_cls=study.STUDIES["Test2023Meg"],
        validation=v,
        decoding_scores=scores,
        encoding_scores=None,
        events=events,
        study_path=None,
        events_url_map={},
        report_figures=rf,
        summary=None,
        output_dir=tmp_path,
        served_root=tmp_path,
    )
    assert ctx.all_participants == rf._union_participants() == ["Demo/2", "Demo/100"]
    assert ctx.participant_short_id == {"Demo/2": "002", "Demo/100": "100"}
    assert rf._section_has_scores(figures.SECTION_DROP_GRID)
    (rendered,) = list(rf.render([figures.SECTION_EVOKED]))
    assert {p.name for p in Path(str(rendered)).glob("*.svg")} == {
        "002.svg",
        "100.svg",
        "grand_average.svg",
    }


@pytest.mark.parametrize("section", [figures.SECTION_EVOKED, figures.SECTION_DROP_GRID])
def test_render_skips_missing_event_source_without_caching(
    section: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rf = _cached_figures(tmp_path)
    seen = _stub_render(rf, monkeypatch, {"x.svg": "<svg/>"})
    assert list(rf.render([section])) == []
    assert seen == []
    assert not list(tmp_path.iterdir())

    rf.inject_results(events=pd.DataFrame({"subject": ["Demo/1"]}))
    (rendered,) = list(rf.render([section]))
    assert seen == [section]
    assert (Path(str(rendered)) / "x.svg").read_text("utf-8") == "<svg/>"


def test_render_skips_a_scoreless_section_without_caching_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rf = _cached_figures(tmp_path)
    seen = _stub_render(rf, monkeypatch, {"grand_average.svg": "<svg/>"})
    assert list(rf.render(["encoding"])) == []
    assert seen == []
    msg = "an empty render caches as a dir later runs read as nothing to draw"
    assert list(tmp_path.iterdir()) == [], msg
    recovered = _cached_figures(tmp_path)
    monkeypatch.setattr(recovered, "_scores", lambda which: object())
    _stub_render(recovered, monkeypatch, {"grand_average.svg": "<svg/>"})

    (rendered,) = list(recovered.render(["encoding"]))
    msg = "a later run with scores renders: the shared uid was not poisoned"
    assert (Path(str(rendered)) / "grand_average.svg").read_text("utf-8") == "<svg/>", msg


def test_connectivity_render_checks_modality_before_cache_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    section = figures.SECTION_CONNECTIVITY
    rf = _cached_figures(tmp_path, fmri=True)
    seen = _stub_render(rf, monkeypatch, {"grand_average.svg": "<svg/>"})
    cached = rf._render_step(section).run(rf)
    assert (Path(str(cached)) / "grand_average.svg").is_file()
    assert _figure_section_url(rf, section, tmp_path) == (None, None)
    assert seen == [section]

    sensor_figures = _cached_figures(tmp_path)
    _stub_render(sensor_figures, monkeypatch, {"c.svg": "<svg/>"})
    (rendered,) = list(sensor_figures.render([section]))
    assert (Path(str(rendered)) / "c.svg").is_file()


@pytest.mark.parametrize("section", ["decoding", "encoding", "sensor_3d"])
def test_every_score_derived_section_is_skipped_when_unscored(
    section: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rf = _cached_figures(tmp_path)
    seen = _stub_render(rf, monkeypatch, {"x.svg": "<svg/>"})

    assert list(rf.render([section])) == []
    assert seen == []
    assert list(tmp_path.iterdir()) == []


def test_figure_section_url_tolerates_a_skipped_section(tmp_path: Path) -> None:
    class _SkipsEverything:
        def render(self, sections: tp.Sequence[str]) -> tp.Iterator[dict[str, str]]:
            return iter(())

    msg = "a skipped section resolves to no figures, not StopIteration"
    assert _figure_section_url(_SkipsEverything(), "encoding", tmp_path) == (
        None,
        None,
    ), msg


def test_cache_relative_url_servable_and_not(tmp_path: Path) -> None:
    served_root = tmp_path / "out"
    report_dir = served_root  # flat layout
    parquet = served_root / ".cache" / "tl" / "events.parquet"
    parquet.parent.mkdir(parents=True)
    parquet.write_text("x", encoding="utf-8")

    url = cache_urls.cache_relative_url(parquet, report_dir, served_root)
    assert url == ".cache/tl/events.parquet"

    outside = tmp_path / "elsewhere" / "events.parquet"
    outside.parent.mkdir(parents=True)
    outside.write_text("x", encoding="utf-8")
    msg = "a target outside the served root is not servable"
    assert cache_urls.cache_relative_url(outside, report_dir, served_root) is None, msg


def test_cache_relative_url_links_a_sibling_cache_through_the_prefix(
    tmp_path: Path,
) -> None:
    served_root = tmp_path / "out"
    report_dir = served_root / "foo"
    report_dir.mkdir(parents=True)
    shared = tmp_path / "cache"
    parquet = shared / "tl #lé" / "events?.parquet"
    parquet.parent.mkdir(parents=True)
    parquet.write_text("x", encoding="utf-8")

    url = cache_urls.cache_relative_url(parquet, report_dir, served_root, shared)
    assert url == "../_cache/tl%20%23l%C3%A9/events%3F.parquet"
    assert (
        cache_urls.resolve_cache_url(url, report_dir, served_root, shared)
        == parquet.resolve()
    )
    # Without the cache root (or outside it) the target is not servable.
    assert cache_urls.cache_relative_url(parquet, report_dir, served_root) is None
    stray = tmp_path / "elsewhere.parquet"
    assert cache_urls.cache_relative_url(stray, report_dir, served_root, shared) is None
    # Reading back refuses ``..`` escapes from both the served tree and the cache.
    assert served_path(served_root / ".." / "x", served_root, shared) is None
    escape = served_root / "_cache" / ".." / ".." / "cache" / "tl" / "events.parquet"
    assert served_path(escape, served_root, shared) is None


def test_highlight_toml_token_classes() -> None:
    sample = '# a comment\n[table]\nkey = "value"\nnum = 42\nflag = true\n'
    out = report._highlight_toml(sample)
    for cls in (
        "tok-comment",
        "tok-table",
        "tok-key",
        "tok-str",
        "tok-num",
        "tok-bool",
    ):
        assert f'class="{cls}"' in out, cls


def test_render_step_cache_schemas() -> None:
    assert _sections._SECTION_SCHEMA == {
        _sections.SECTION_DECODING: 1,
        _sections.SECTION_ENCODING: 4,
        _sections.SECTION_EVOKED: 2,
        _sections.SECTION_DROP_GRID: 2,
        _sections.SECTION_CONNECTIVITY: 3,
        _sections.SECTION_SENSOR_3D: 3,
    }
    assert _sections._EVOKED_BUILD_SCHEMA == 1
    assert _steps._EvokedBuildStep.model_fields["schema_version"].default == 0
    assert _steps._RenderSectionStep.model_fields["schema_version"].default == 0


def _write_report_snapshot(
    output_dir: Path, slug: str, task: str | None, verdict: str, *, stamp: str = STAMP
) -> Path:
    """Write one report snapshot of *slug* (and *task*) as the runner does, and
    return its HTML path: the record carries the verdict next to its index block."""
    rel = report_rel(slug if task is None else f"{slug}_{task}", stamp)
    path = output_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("<html></html>", encoding="utf-8")
    record_path_for(path).write_text(
        json.dumps(
            {
                "task": task,
                "verdict": verdict,
                "analyses": {"decoding": {"n_subjects_scored": 3}},
                "index": {"report": rel},
            }
        ),
        encoding="utf-8",
    )
    return path


def test_collect_results_rolls_up_multi_task(tmp_path: Path) -> None:
    reports = [
        _write_report_snapshot(tmp_path, "demo", "hfo", "ok"),
        _write_report_snapshot(tmp_path, "demo", "soz", "alignment_suspect"),
    ]

    result = _collect_results(
        study="Demo",
        tier="light",
        output_dir=tmp_path,
        slug="demo",
        fields={"device": "ieeg"},
        report_outputs=reports,
        validation=StudyValidation.model_validate(
            {"decoding": {}, "tasks": {"hfo": {}, "soz": {}}}
        ),
    )

    assert {t.task for t in result.tasks} == {"hfo", "soz"}
    assert result.verdict == "alignment_suspect", "the worst across tasks"
    assert result.passed is False
    manifest = json.loads(result.manifest_path.read_text("utf-8"))
    assert manifest["verdict"] == "alignment_suspect"
    assert manifest["passed"] is False
    assert manifest["fields"] == {"device": "ieeg"}
    assert len(manifest["tasks"]) == 2
    assert result.manifest_path == tmp_path / "demo_neural_report.json"


def test_collect_results_single_task_passes(tmp_path: Path) -> None:
    report = _write_report_snapshot(tmp_path, "demo", None, "ok")

    result = _collect_results(
        study="Demo",
        tier=None,
        output_dir=tmp_path,
        slug="demo",
        fields={},
        report_outputs=[report],
        validation=StudyValidation.model_validate({"decoding": {}}),
    )

    assert len(result.tasks) == 1
    assert result.tasks[0].task is None
    msg = "the HTML is paired from the record's own folder"
    assert result.tasks[0].html_path == report, msg
    assert result.verdict == "ok"
    assert result.passed is True
    msg = "an ASCII summary beside the JSON manifest"
    assert result.ascii_path == tmp_path / "demo_summary.txt", msg
    assert result.ascii_path.read_text("utf-8").strip() == result.ascii_summary.strip()
    assert "VERDICT: ok" in result.ascii_summary


def test_collect_results_reads_only_the_latest_snapshot(tmp_path: Path) -> None:
    report = _write_report_snapshot(tmp_path, "demo", None, "fail")
    latest = _write_report_snapshot(
        tmp_path, "demo", None, "ok", stamp="20260202T000000Z"
    )

    result = _collect_results(
        study="Demo",
        tier=None,
        output_dir=tmp_path,
        slug="demo",
        fields={},
        report_outputs=[latest],
        validation=StudyValidation.model_validate({"decoding": {}}),
    )

    assert report.is_file(), "the superseded snapshot stays on disk"
    msg = "the rollup describes the run that just happened, not the ones before"
    assert len(result.tasks) == 1, msg
    assert result.tasks[0].html_path == latest
    assert result.verdict == "ok"


def test_sparkline_scaling_flat_and_empty() -> None:
    assert sparkline([]) == ""
    ramp = sparkline([0.0, 1.0, 2.0, 3.0])
    assert (ramp[0], ramp[-1]) == ("▁", "█"), "a ramp from the shortest to the tallest"
    msg = "a flat series on the baseline only"
    assert set(sparkline([0.5, 0.5, 0.5])) == {"▁"}, msg
    assert sparkline([0.0, None, 1.0])[1] == " ", "missing entries render as spaces"


def test_render_summary_includes_verdict_and_curve() -> None:
    summary = {
        "study": "Demo",
        "task": "main",
        "tier": "light",
        "modality": "fast_ep",
        "epoch_window": [-0.1, 0.5],
        "verdict": "ok",
        "analyses": {
            "decoding": {
                "metric": "corr",
                "chance": 0.0,
                "verdict": "ok",
                "flags": [],
                "grand_peak_r": 0.18,
                "grand_peak_time": 0.12,
                "curve": {
                    "times": [-0.1, 0.0, 0.12, 0.3, 0.5],
                    "values": [0.0, 0.05, 0.18, 0.07, 0.01],
                },
            }
        },
    }
    text = render_summary(summary)
    assert "Demo [main]" in text
    assert "verdict: ok" in text
    assert "peak r=0.180 @ 0.12s" in text
    assert "█" in text, "a sparkline with its peak block at the 0.18 sample"
