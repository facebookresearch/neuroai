# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""One invocation clock, with phases as an inclusive breakdown."""

import math

import pytest

from neuralreport import compute
from neuralreport.compute import PhaseTimings


def test_snapshot_keeps_external_work_outside_elapsed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [0.0]
    monkeypatch.setattr(compute.time, "perf_counter", lambda: clock[0])
    measured = PhaseTimings()
    measured.record("routing", 100.0, external=True)
    clock[0] = 2.0
    with measured.phase("decoding"):
        clock[0] = 7.0
    measured.steps["decoding"] = {"extractor preparation": 3.0, "scoring": 2.0}
    clock[0] = 12.0
    snapshot = measured.snapshot()
    assert snapshot["total_s"] == 12.0
    assert snapshot["accounted_s"] == 5.0
    assert snapshot["overhead_s"] == 7.0
    assert snapshot["phases"] == {"routing": 100.0, "decoding": 5.0}
    assert snapshot["steps"]["decoding"]["extractor preparation"] == 3.0
    snapshot["steps"]["decoding"]["scoring"] = 999.0
    assert measured.steps["decoding"]["scoring"] == 2.0


def test_repeated_phases_have_consistent_totals(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(compute.time, "perf_counter", lambda: clock[0])
    measured = PhaseTimings()
    for end in (2.0, 5.0):
        with measured.phase("load"):
            clock[0] = end
    assert measured.items() == [("load", 5.0)]
    assert measured.snapshot()["phases"] == {"load": 5.0}
    assert measured.snapshot()["accounted_s"] == 5.0
    assert measured.snapshot()["overhead_s"] == 0.0


def test_nested_coarse_phases_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(compute.time, "perf_counter", lambda: clock[0])
    measured = PhaseTimings()
    with measured.phase("decoding"):
        clock[0] = 2.0
        with pytest.raises(RuntimeError, match="must be sequential"):
            with measured.phase("preparation"):
                pass
        clock[0] = 5.0
    assert measured.snapshot()["phases"] == {"decoding": 5.0}
    assert measured.snapshot()["accounted_s"] == 5.0
    with measured.phase("encoding"):
        clock[0] = 7.0
    assert measured.snapshot()["accounted_s"] == 7.0


def test_same_label_external_duration_does_not_erase_internal_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [0.0]
    monkeypatch.setattr(compute.time, "perf_counter", lambda: clock[0])
    measured = PhaseTimings()
    measured.record("load", 1e100, external=True)
    with measured.phase("load"):
        clock[0] = 2.0
    assert measured.snapshot()["accounted_s"] == 2.0
    assert measured.snapshot()["overhead_s"] == 0.0


def test_phase_error_is_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(compute.time, "perf_counter", lambda: clock[0])
    measured = PhaseTimings()
    with pytest.raises(RuntimeError, match="backend failed"):
        with measured.phase("fit"):
            clock[0] = 3.0
            raise RuntimeError("backend failed")
    assert measured.snapshot()["phases"] == {"fit": 3.0}


@pytest.mark.parametrize("bad", [-1.0, math.inf, math.nan, True])
def test_invalid_manual_phase_is_not_reported_as_zero(bad: float) -> None:
    measured = PhaseTimings()
    measured.record("bad", bad)
    assert measured.items() == []


def test_summary_distinguishes_elapsed_and_accounted(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = [0.0]
    monkeypatch.setattr(compute.time, "perf_counter", lambda: clock[0])
    measured = PhaseTimings()
    measured.record("routing", 50.0, external=True)
    clock[0] = 5.0
    with caplog.at_level("INFO", logger="neuralreport.compute"):
        measured.log_summary()
    assert "ELAPSED" in caplog.text
    assert "ACCOUNTED" in caplog.text
    assert "OVERHEAD" in caplog.text
    assert "TOTAL" not in caplog.text
