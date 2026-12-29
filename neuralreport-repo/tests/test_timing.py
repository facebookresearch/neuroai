# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import time
import typing as tp
from pathlib import Path

import numpy as np
import pytest
import scipy.io.wavfile
from helpers import DISCOVERED, STAMP, _make_synthetic_scores, write_snapshot

import neuralreport as validation_runner
from neuralreport import _extractor_timing, compute
from neuralreport._analysis.analysis import subject_timings
from neuralreport._step_timing import collect_step_timings
from neuralreport._timing import Channel
from neuralreport._timing_record import parse_timing_block
from neuralreport.builders import _build_decoding
from neuralreport.report.runtime import render_timing_tables
from neuralreport.timings import aggregate_timings
from neuralset.events import etypes, study
from neuralset.extractors import audio


def test_exclusive_channel_partitions_nested_spans() -> None:
    for exclusive in (True, False):
        ch = Channel(f"t{exclusive}", exclusive=exclusive)
        with ch.collect() as out:
            with ch.span("outer") as outer:
                time.sleep(0.02)
                with ch.span("inner"):
                    time.sleep(0.05)
        if exclusive:
            msg = "nested spans credit the inner label only"
            assert out["inner"] >= 0.05 and out["outer"] < 0.05, msg
            assert out["inner"] + out["outer"] == pytest.approx(outer.seconds)
        else:
            assert out["outer"] == pytest.approx(outer.seconds)
            assert out["outer"] >= 0.07, "inclusive keeps full durations"
    with ch.span("ignored"):
        pass
    assert "ignored" not in out, "no collector: measured, never recorded"


def test_channel_instrument_times_calls_and_iterations() -> None:
    class Work:
        def __init__(self, tag: str | None) -> None:
            self.tag = tag

        def run(self) -> int:
            time.sleep(0.02)
            return 1

        def items(self) -> tp.Iterator[int]:
            for i in range(3):
                time.sleep(0.01)
                yield i

    ch = Channel("t-instrument", exclusive=True)
    assert ch.instrument(Work, "run", lambda w: w.tag)
    assert not ch.instrument(Work, "run", lambda w: w.tag), "wraps once"
    assert ch.instrument(Work, "items", lambda w: w.tag, iterates=True)
    assert Work(None).run() == 1  # no collector: plain call
    with ch.collect() as out:
        assert Work("a").run() == 1
        assert list(Work("b").items()) == [0, 1, 2]
        Work(None).run()  # None label: not recorded
    assert set(out) == {"a", "b"}, "labelled by instance"
    assert out["a"] >= 0.02 and out["b"] >= 0.03, "each next is timed"


def test_phase_timings() -> None:
    pt = compute.PhaseTimings()
    pt.record("routing", 2.0)
    with pt.phase("scoring"):
        pass
    items = pt.items()
    assert items[0] == ("routing", 2.0), "record folds in a measured duration"
    assert items[1][0] == "scoring" and items[1][1] >= 0.0
    items.append(("bogus", 1.0))
    assert len(pt.items()) == 2, "items returns a copy"
    with pytest.raises(RuntimeError), pt.phase("boom"):
        raise RuntimeError
    assert pt.items()[2][0] == "boom", "a phase that raises still records"


def test_step_and_subject_timings_on_a_real_decoding_chain(tmp_path: Path) -> None:
    chain = _build_decoding(
        "Test2023Meg",
        DISCOVERED["Test2023Meg"],
        study_folder=tmp_path,
        cache_dir=tmp_path / ".cache",
        query="subject_index < 2",
    )
    start = time.perf_counter()
    with collect_step_timings(chain) as steps:
        scores = chain.model_copy(deep=True).run()
    wall = time.perf_counter() - start
    msg = "the driver time is split by step"
    assert {"events loading", "segmentation", "extractor preparation"} <= set(steps), msg
    assert any(label.startswith("scoring") for label in steps)
    assert all(s >= 0.0 for s in steps.values())
    assert sum(steps.values()) <= wall
    per_subject = subject_timings(scores)
    assert len(per_subject) == 2
    msg = "each subject's load / fit time is cached with its scores"
    assert all(r["load_s"] > 0 and r["fit_s"] > 0 for r in per_subject.values()), msg
    assert not any(k.startswith("nr_") and k.endswith("_s") for k in scores.attrs)
    msg = "a warm run reports the original measurement"
    assert subject_timings(chain.model_copy(deep=True).run()) == per_subject, msg


def test_collect_extractor_timings_records_per_class(tmp_path: Path) -> None:
    fp = tmp_path / "noise.wav"
    scipy.io.wavfile.write(fp, 44100, np.random.randn(44100 * 10))
    event = etypes.Audio(start=0, timeline="whatever", filepath=fp)
    feat = audio.MelSpectrum(frequency=50)

    msg = "no collector: the BaseExtractor.extract hook is inert"
    assert feat(event, start=8, duration=4).shape == (40, 200), msg

    with _extractor_timing.collect_extractor_timings() as timings:
        out = feat(event, start=8, duration=4)
    assert out.shape == (40, 200)
    assert set(timings) == {"MelSpectrum"}, "wall time per extractor class"
    assert timings["MelSpectrum"] > 0.0
    feat(event, start=8, duration=4)
    assert set(timings) == {"MelSpectrum"}, "the closed collector records nothing new"


def test_collect_prepare_stats_tracks_cache_provenance(tmp_path: Path) -> None:
    fp = tmp_path / "noise.wav"
    scipy.io.wavfile.write(fp, 44100, np.random.randn(44100 * 2))
    events = [etypes.Audio(start=0, timeline="whatever", filepath=fp)]

    infra: tp.Any = {"folder": tmp_path / "c"}

    def feat() -> audio.MelSpectrum:
        return audio.MelSpectrum(frequency=50, infra=infra)

    with _extractor_timing.collect_prepare_stats() as cold:
        feat().prepare(events)
    rec = cold["MelSpectrum"]
    assert rec["seconds"] > 0.0
    msg = "computed on a cold cache"
    assert (rec["items"], rec["cached"], rec["computed"]) == (1, 0, 1), msg
    assert rec["from_concurrent_run"] == 0 and rec["wait_s"] == 0.0
    assert "slurm_jobs" not in rec

    with _extractor_timing.collect_prepare_stats() as warm:
        feat().prepare(events)
    rec = warm["MelSpectrum"]
    msg = "served from the shared cache to a later collector (a later study)"
    assert (rec["items"], rec["cached"], rec["computed"]) == (1, 1, 0), msg
    feat().prepare(events)
    assert warm["MelSpectrum"]["items"] == 1, "no collector: the hooks are inert"


def test_prepare_record_buckets_are_disjoint() -> None:
    rec = _extractor_timing._PrepareRecord(
        needed={("root", "u", "a"), ("root", "u", "b"), ("root", "u", "c")},
        cached={("root", "u", "a"), ("root", "u", "b")},
        from_concurrent={("root", "u", "b")},
        computed={("root", "u", "c")},
    )
    out = rec.as_dict()
    assert (out["items"], out["cached"], out["from_concurrent_run"], out["computed"]) == (
        3,
        1,
        1,
        1,
    ), "an item another run finished keeps that origin when later found cached"


def test_runtime_section_renders_prepare_table_on_slurm(tmp_path: Path) -> None:
    runtime = _render_runtime(
        tmp_path,
        phase_timings=[("encoding", 600.0)],
        prepare_timings={
            "SpacyEmbedding": {
                "seconds": 95.0,
                "items": 4210,
                "cached": 3890,
                "from_concurrent_run": 0,
                "computed": 320,
                "wait_s": 40.0,
                "slurm_task_max_s": 30.0,
                "slurm_task_states": ["TIMEOUT"],
            }
        },
        infra={"cluster": "slurm"},
    )
    assert "Extractor preparation" in runtime
    assert "SpacyEmbedding" in runtime
    assert "3,890 (92%)" in runtime
    assert "320 (8%)" in runtime
    assert "TIMEOUT" in runtime
    msg = "on a cluster route the prepare table replaces the note"
    assert "not broken out" not in runtime, msg


def test_runtime_section_renders_subject_compute(tmp_path: Path) -> None:
    runtime = _render_runtime(
        tmp_path,
        subject_timings={
            "encoding": {
                "sub-01": {
                    "load_s": 600.0,
                    "fit_s": 3000.0,
                    "score_s": 60.0,
                    "computed_at": "2026-10-01T12:00:00+00:00",
                }
            }
        },
    )
    assert "Per-subject encoding compute" in runtime
    assert "sub-01" in runtime and compute._fmt_duration(3660.0) in runtime
    assert "2026-10-01 12:00 UTC" in runtime


def test_generate_report_renders_runtime_section(tmp_path: Path) -> None:
    study_cls = study.STUDIES["Test2023Meg"]
    v = DISCOVERED["Test2023Meg"]
    scores = _make_synthetic_scores(n_subjects=1, n_times=3)
    report_path = tmp_path / "Test2023Meg_validation.html"

    section_timings: dict[str, float] = {}  # read back for the JSON sidecar
    out = validation_runner.generate_report(
        study_cls,
        v,
        report_path,
        decoding_scores=scores,
        phase_timings=[("routing", 1.5), ("decoding", 12.0)],
        extractor_timings={"MelSpectrum": 3.0},
        section_timings=section_timings,
    )
    content = out.read_text("utf-8")
    assert 'id="runtime"' in content
    assert "Pipeline phases" in content
    assert "Observed base-extractor calls" in content
    assert "MelSpectrum" in content
    assert "Report sections" in content
    assert "sections subtotal" in content
    msg = "per-section heading badges, from build_sections' duration_s"
    assert 'class="section-timing"' in content, msg
    assert section_timings, "build_sections fills the caller's dict in place"
    assert "decoding" in section_timings
    assert "runtime" in section_timings, "the Runtime builder times itself too"


def test_runtime_section_absent_without_any_timings(tmp_path: Path) -> None:
    study_cls = study.STUDIES["Test2023Meg"]
    v = DISCOVERED["Test2023Meg"]
    scores = _make_synthetic_scores(n_subjects=1, n_times=3)
    report_path = tmp_path / "Test2023Meg_validation.html"

    out = validation_runner.generate_report(
        study_cls, v, report_path, decoding_scores=scores
    )
    content = out.read_text("utf-8")
    assert 'id="runtime"' in content
    msg = "build_sections always records per-builder render times"
    assert "Report sections" in content, msg
    assert "Pipeline phases" not in content
    assert "Embedding / feature extraction" not in content


def _render_runtime(tmp_path: Path, **kwargs: object) -> str:
    """Render the Test2023Meg report and return just the Runtime section HTML."""
    out = validation_runner.generate_report(
        study.STUDIES["Test2023Meg"],
        DISCOVERED["Test2023Meg"],
        tmp_path / "Test2023Meg_validation.html",
        decoding_scores=_make_synthetic_scores(n_subjects=1, n_times=3),
        **kwargs,  # type: ignore[arg-type]
    )
    content = out.read_text("utf-8")
    start = content.index('id="runtime"')
    return content[start : content.index("</section>", start)]


_PRIOR = {
    "schema": 0,
    "total_s": 900.0,
    "phases": {"routing": 4.0, "decoding": 800.0},
    "extractors": {"Wav2VecBert": 640.0},
    "sections": {"decoding": 2.0},
    "mode": "force",
    "recorded_at": "2026-09-20T14:03:11+00:00",
}


def test_runtime_section_renders_step_breakdown(tmp_path: Path) -> None:
    runtime = _render_runtime(
        tmp_path,
        phase_timings=[("decoding", 70.0)],
        step_timings={
            "decoding": {"events loading": 30.0, "extractor preparation": 30.0}
        },
    )
    assert "Decoding / encoding steps (driver)" in runtime
    assert "decoding: events loading" in runtime
    assert "decoding: extractor preparation" in runtime
    msg = "the untracked remainder of the inclusive 70 s phase: 10 s"
    assert '<td>decoding: other</td><td class="num">10.0s</td>' in runtime, msg


def test_runtime_section_shows_measured_date(tmp_path: Path) -> None:
    runtime = _render_runtime(
        tmp_path,
        phase_timings=[("decoding", 12.0)],
        generated_at="2026-09-24T19:03:11+00:00",
    )
    assert "current invocation, measured on 2026-09-24 19:03 utc" in runtime.lower()
    assert "This render (cached)" not in runtime


def test_generated_at_drives_the_page_stamp(tmp_path: Path) -> None:
    out = validation_runner.generate_report(
        study.STUDIES["Test2023Meg"],
        DISCOVERED["Test2023Meg"],
        tmp_path / "Test2023Meg_validation.html",
        decoding_scores=_make_synthetic_scores(n_subjects=1, n_times=3),
        generated_at="2026-09-24T19:03:11+00:00",
    )
    msg = "the caller's timestamp: the HTML and the sidecar agree"
    assert "2026-09-24 19:03 UTC" in out.read_text("utf-8"), msg


def test_runtime_section_explains_missing_extractors_off_the_inline_route(
    tmp_path: Path,
) -> None:
    runtime = _render_runtime(
        tmp_path / "local",
        phase_timings=[("decoding", 12.0)],
        extractor_timings={"MegExtractor": 0.003},  # the driver's Prepare sample call
        infra={"cluster": "local"},
    )
    assert "Observed extractor call time (diagnostic)" in runtime
    assert "MegExtractor" in runtime
    msg = "a local run has no SLURM jobs, yet extracts out of the collector's sight"
    assert "Incomplete diagnostic" in runtime, msg

    inline = _render_runtime(tmp_path / "inline", phase_timings=[("decoding", 12.0)])
    assert "not broken out" not in inline


def test_runtime_section_shows_slurm_queue_column(tmp_path: Path) -> None:
    runtime = _render_runtime(
        tmp_path,
        phase_timings=[("decoding", 12.0)],
        slurm_timings={"77_0": 300.0, "77_1": 200.0},
        slurm_queue={"77_0": 1234.0},
        infra={"cluster": "slurm"},
    )
    assert "<th>Queued</th>" in runtime and compute._fmt_duration(1234.0) in runtime


def test_runtime_section_headlines_prior_timings(tmp_path: Path) -> None:
    runtime = _render_runtime(
        tmp_path,
        phase_timings=[("decoding", 0.5)],
        extractor_timings={"MelSpectrum": 0.1},
        prior_timings=_PRIOR,
        generated_at="2026-09-24T19:03:11+00:00",
    )
    assert (
        "Previous invocation requested <code>force</code> mode, on 2026-09-20 14:03 UTC"
        in runtime
    )
    assert "Current invocation, measured on 2026-09-24 19:03 UTC" in runtime
    head, details = runtime.split(
        '<summary style="cursor:pointer;">Previous invocation</summary>', 1
    )
    msg = "the current invocation is primary, prior timings a dated comparison"
    assert "MelSpectrum" in head and "Wav2VecBert" not in head, msg
    assert "Wav2VecBert" in details and "MelSpectrum" not in details, msg


def test_runtime_section_prior_date_fallbacks(tmp_path: Path) -> None:
    approx = {**_PRIOR, "recorded_at_source": "file_mtime"}
    runtime = _render_runtime(tmp_path / "a", prior_timings=approx)
    assert "on or before 2026-09-20 14:03 UTC (approximate, from file timestamp)" in (
        runtime
    )

    undated = {k: v for k, v in _PRIOR.items() if k != "recorded_at"}
    runtime = _render_runtime(tmp_path / "b", prior_timings=undated)
    assert "date unknown" in runtime


def _write_sidecar(
    output_dir: Path,
    slug: str,
    total: float,
    *,
    mode: str = "force",
    stamp: str = STAMP,
) -> None:
    """One snapshot of *slug* whose record carries a timings block."""
    write_snapshot(
        output_dir,
        slug,
        {
            "study": slug,
            "verdict": "ok",
            "timings": {
                "schema": 0,
                "total_s": total,
                "phases": {"decoding": total / 2, "routing": 1.0},
                "extractors": {"MelSpectrum": total / 4},
                "steps": {"decoding": {"segmentation": total / 10}},
                "extractor_prepare": {"MelSpectrum": {"seconds": total / 5, "items": 3}},
                "sections": {"decoding": 0.1},
                "mode": mode,
            },
        },
        stamp=stamp,
    )


def test_aggregate_timings_across_sidecars(tmp_path: Path) -> None:
    _write_sidecar(tmp_path, "a", 100.0)
    _write_sidecar(tmp_path, "b", 300.0)
    _write_sidecar(tmp_path, "c", 999.0, mode="cached")
    agg = aggregate_timings(tmp_path, mode="force")
    total = agg["total"]["total_s"]
    assert total.n == 2, "the cached run is filtered out"
    assert total.mean_s == 200.0
    assert total.min_s == 100.0 and total.max_s == 300.0
    assert agg["phases"]["decoding"].n == 2
    assert agg["extractors"]["MelSpectrum"].mean_s == 50.0
    assert agg["steps"]["decoding: segmentation"].mean_s == 20.0
    assert agg["extractor_prepare"]["MelSpectrum"].mean_s == 40.0

    agg_all = aggregate_timings(tmp_path, mode=None)
    assert agg_all["total"]["total_s"].n == 3, "mode=None keeps every run"


def test_aggregate_timings_counts_each_report_once(tmp_path: Path) -> None:
    _write_sidecar(tmp_path, "a", 100.0, stamp="20260101T000000Z")
    _write_sidecar(tmp_path, "a", 100.0, stamp="20260102T000000Z")
    _write_sidecar(tmp_path, "b", 300.0)

    total = aggregate_timings(tmp_path)["total"]["total_s"]
    msg = "a re-render carries its block forward: superseded snapshots are not counted"
    assert total.n == 2, msg
    assert total.mean_s == 200.0


def test_aggregate_timings_empty_when_no_sidecars(tmp_path: Path) -> None:
    assert aggregate_timings(tmp_path) == {}


def test_prepare_table_distinguishes_missing_measurements_from_zero() -> None:
    missing = render_timing_tables(
        parse_timing_block(
            {"schema": 0, "extractor_prepare": {"Feature": {"seconds": 12.0}}}
        )
    )
    assert '<td class="num">0</td>' not in missing
    assert "unavailable, not zero" in missing
    measured = render_timing_tables(
        parse_timing_block(
            {
                "schema": 0,
                "extractor_prepare": {
                    "Feature": {
                        "seconds": 12.0,
                        "items": 0,
                        "cached": 0,
                        "from_concurrent_run": 0,
                        "computed": 0,
                        "wait_s": 0.0,
                        "slurm_task_max_s": 0.0,
                    }
                },
            }
        )
    )
    assert '<td class="num">0</td>' in measured
    assert measured.count('<td class="num">0.0s</td>') == 2
