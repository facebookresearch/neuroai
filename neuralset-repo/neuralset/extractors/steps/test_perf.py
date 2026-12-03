# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in per-segment benchmark for the step-based extractors."""
# This is a temporary file that will be removed once the transition is over.

import cProfile
import os
import statistics
import time
import typing as tp
from pathlib import Path

import numpy as np
import pytest

import neuralset as ns
from neuralset.events import etypes

from . import fmri
from .pipeline import StepPulse

pytestmark = pytest.mark.skipif(
    os.environ.get("NEURO_PERF") != "1",
    reason="set NEURO_PERF=1 to run the per-segment benchmarks",
)

_TIMELINES: tp.Any = {"infra": None}
_STARTS = [float(s) for s in np.linspace(0.0, 5.0, 200)]


def _out(tmp_path: Path) -> Path:
    folder = os.environ.get("NEURO_PERF_DIR")
    return Path(folder) if folder is not None else tmp_path / "perf-profiles"


def _per_segment(extractor: tp.Any, evs: list) -> float:
    run = lambda s: list(extractor._get_timed_arrays(evs, s, 1.0))  # noqa: E731
    for s in _STARTS:  # warm caches / warm path
        run(s)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        for s in _STARTS:
            run(s)
        times.append((time.perf_counter() - t0) / len(_STARTS) * 1e6)
    return statistics.median(times)


def _dump(extractor: tp.Any, evs: list, path: Path) -> None:
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(5):
        for s in _STARTS:
            list(extractor._get_timed_arrays(evs, s, 1.0))
    pr.disable()
    path.parent.mkdir(parents=True, exist_ok=True)
    pr.dump_stats(str(path))


def _report(name: str, ref: float, step: float, out: Path) -> None:
    print(f"\n{name} reference : {ref:7.1f} µs/segment")
    print(f"{name} step      : {step:7.1f} µs/segment  (+{step - ref:.1f} exca overhead)")
    print(f"profiles under {out.resolve()}")


def test_fmri_pipeline_per_segment(test_data_path: Path, tmp_path: Path) -> None:
    study = ns.Study(
        name="Test2023Fmri",
        path=test_data_path,
        query="timeline_index<1",
        timelines=_TIMELINES,
    ).run()
    event = study.query('type=="Fmri"').iloc[:1]
    ref_infra: tp.Any = {"folder": tmp_path / "ref"}
    ref = ns.extractors.FmriExtractor(cleaning=None, infra=ref_infra)
    step_infra: tp.Any = {"backend": "Cached", "folder": tmp_path / "step"}
    patch: tp.Any = {"clean.cleaning": None}
    step = fmri.FmriPipeline(pipeline=patch, infra=step_infra)
    ref.prepare(event)
    step.prepare(event)
    r_evs = ref._event_types_helper.extract(event)
    s_evs = step._event_types_helper.extract(event)
    r = _per_segment(ref, r_evs)
    s = _per_segment(step, s_evs)
    out = _out(tmp_path)
    _dump(ref, r_evs, out / "fmri.prof")
    _dump(step, s_evs, out / "pipeline.prof")
    _report("FmriExtractor/FmriPipeline", r, s, out)
    # 2026-08-24 local: 16.3 -> 32.2 µs/segment (+15.9)
    assert s < 4 * r, {"ref µs": r, "step µs": s}


def test_pulse_per_segment(tmp_path: Path) -> None:
    events = [etypes.Stimulus(start=1.0, duration=4.0, timeline="t")]
    ref = ns.extractors.Pulse()
    step_infra: tp.Any = {"backend": "Cached", "folder": tmp_path / "step"}
    step = StepPulse(infra=step_infra)
    ref.prepare(events)
    step.prepare(events)
    r = _per_segment(ref, events)
    s = _per_segment(step, events)
    out = _out(tmp_path)
    _dump(ref, events, out / "pulse.prof")
    _dump(step, events, out / "steppulse.prof")
    _report("Pulse/StepPulse", r, s, out)
    # overhead is ~fixed -> absolute budget, not a ratio
    # 2026-08-24 local: 2.9 -> 34.5 µs/segment (25 µs of it StepPulse.item_uid=repr)
    assert s < 80, {"ref µs": r, "step µs": s}
