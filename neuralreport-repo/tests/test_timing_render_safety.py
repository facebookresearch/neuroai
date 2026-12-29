# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Derived timing values cannot turn malformed data into report failures."""

import typing as tp
from pathlib import Path

import pytest
from helpers import DISCOVERED, _make_synthetic_scores

from neuralreport import _timing_record, generate_report
from neuralreport._timing_record import parse_phase_timings, parse_timing_block
from neuralreport.report.runtime import render_runtime, render_timing_tables
from neuralset.events import study


def test_phase_rows_are_validated_individually(tmp_path: Path) -> None:
    rows = [("good", 1), None, ("bad", -1), ("zero", 0), ("nan", float("nan"))]
    assert parse_phase_timings(rows) == {"good": 1.0, "zero": 0.0}
    path = generate_report(
        study.STUDIES["Test2023Meg"],
        DISCOVERED["Test2023Meg"],
        tmp_path / "report.html",
        decoding_scores=_make_synthetic_scores(n_subjects=1),
        phase_timings=rows,  # type: ignore[arg-type]
    )
    text = path.read_text("utf-8")
    assert "Pipeline phases" in text and "good" in text and "zero" in text


def test_overflowing_timing_total_keeps_individual_cells(
    caplog: pytest.LogCaptureFixture,
) -> None:
    table = render_timing_tables(
        parse_timing_block({"schema": 0, "phases": {"first": 1e308, "second": 1e308}})
    )
    assert "first" in table and "second" in table
    assert "nan" not in table.lower() and "inf" not in table.lower()
    assert "Timing total overflowed" in caplog.text
    assert '<td class="num"></td>' in table


def test_overflowing_subject_total_is_unknown(caplog: pytest.LogCaptureFixture) -> None:
    table = render_timing_tables(
        parse_timing_block(
            {
                "schema": 0,
                "subject_compute": {
                    "decoding": {
                        "subject": {"load_s": 1e308, "fit_s": 1e308, "score_s": 1e308}
                    }
                },
            }
        )
    )
    assert "subject" in table and "Timing total overflowed" in caplog.text
    assert '<td class="num"></td>' in table


def test_huge_valid_item_counts_do_not_overflow_percentages() -> None:
    table = render_timing_tables(
        parse_timing_block(
            {
                "schema": 0,
                "extractor_prepare": {
                    "Feature": {"seconds": 1, "items": 10**400, "computed": 10**400}
                },
            }
        )
    )
    assert "(100%)" in table
    table = render_timing_tables(
        parse_timing_block(
            {
                "schema": 0,
                "extractor_prepare": {
                    "Feature": {"seconds": 1, "items": 1, "computed": 10**400}
                },
            }
        )
    )
    assert "Feature" in table and "inf" not in table.lower()


def test_overflowing_step_totals_do_not_make_an_infinite_other_row() -> None:
    table = render_timing_tables(
        parse_timing_block(
            {
                "schema": 0,
                "phases": {"decoding": 1e308},
                "steps": {"decoding": {"one": 1e308, "two": 1e308}},
            }
        )
    )
    assert "Decoding / encoding steps" in table
    assert "decoding: other" not in table


def test_step_remainder_uses_only_its_coarse_phase() -> None:
    table = render_timing_tables(
        parse_timing_block(
            {
                "schema": 0,
                "phases": {"decoding": 70, "decoding extractor prep (driver)": 30},
                "steps": {
                    "decoding": {"events loading": 30, "extractor preparation": 30}
                },
            }
        )
    )
    assert '<td>decoding: other</td><td class="num">10.0s</td>' in table
    assert "decoding extractor prep (driver)" in table


def test_missing_subject_stage_is_not_zero() -> None:
    table = render_timing_tables(
        parse_timing_block(
            {
                "schema": 0,
                "subject_compute": {"decoding": {"partial": {"load_s": 0, "fit_s": 2}}},
            }
        )
    )
    assert (
        '<td>partial</td><td class="num">0.0s</td><td class="num">2.0s</td>'
        '<td class="num"></td><td class="num"></td>'
    ) in table


def test_runtime_empty_and_zero_elapsed_snapshot() -> None:
    assert render_runtime(parse_timing_block({"schema": 0})) == ""
    rendered = render_runtime(
        parse_timing_block({"schema": 0}),
        elapsed_snapshot=parse_timing_block({"schema": 0, "total_s": 0}),
    )
    assert "Elapsed before report rendering: 0.0s" in rendered


def test_public_boundary_validates_inputs_and_live_sections_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parsed_subjects: list[object] = []
    original = _timing_record.parse_subject_timings

    def parse_subjects(value: object) -> dict:
        parsed_subjects.append(value)
        return original(value)

    monkeypatch.setattr(_timing_record, "parse_subject_timings", parse_subjects)
    # Builder-label collisions are overwritten by this render's measurements;
    # other caller-supplied observations are validated when Runtime reads them.
    section_timings: dict[str, tp.Any] = {
        "decoding": "bad",
        "bad-section": -1,
        "zero-section": 0,
    }
    subjects: dict[str, tp.Any] = {
        "bad-subject": None,
        "partial": {"load_s": 0, "fit_s": "bad"},
    }
    path = generate_report(
        study.STUDIES["Test2023Meg"],
        DISCOVERED["Test2023Meg"],
        tmp_path / "report.html",
        decoding_scores=_make_synthetic_scores(n_subjects=1),
        extractor_timings={"valid-extractor": 0, "bad-extractor": True},
        step_timings={"decoding": {"good-step": 0, "bad-step": -1}},
        prepare_timings={
            "valid-prepare": {"seconds": 0, "computed": True},
            "bad-prepare": None,  # type: ignore[dict-item]
        },
        slurm_timings={"good-job": 0, "bad-job": float("nan")},
        slurm_queue={"good-job": 0, "bad-job": float("inf")},
        subject_timings={"decoding": subjects},
        section_timings=section_timings,
        invocation_timings={"schema": 0, "total_s": float("nan")},
        prior_timings={"schema": 0, "subject_compute": {"encoding": subjects}},
        infra={"cluster": ["malformed"]},
    )
    content = path.read_text("utf-8")
    start = content.index('id="runtime"')
    runtime = content[start : content.index("</section>", start)]
    assert len(parsed_subjects) == 2  # once per phase at the public boundary
    assert isinstance(section_timings["decoding"], float)
    assert "config" in section_timings and "runtime" in section_timings
    assert "zero-section" in runtime and "<td>config</td>" in runtime
    assert "partial" in runtime and "good-job" in runtime and "valid-prepare" in runtime
    for bad in (
        "bad-subject",
        "bad-job",
        "bad-extractor",
        "bad-prepare",
        "bad-step",
        "bad-section",
    ):
        assert bad not in runtime


@pytest.mark.parametrize(
    "field",
    [
        "extractor_timings",
        "phase_timings",
        "prepare_timings",
        "section_timings",
        "slurm_queue",
        "slurm_timings",
        "step_timings",
        "subject_timings",
    ],
)
def test_public_boundary_skips_malformed_timing_containers(
    tmp_path: Path, field: str
) -> None:
    kwargs = {field: "bad"}
    path = generate_report(
        study.STUDIES["Test2023Meg"],
        DISCOVERED["Test2023Meg"],
        tmp_path / "report.html",
        **kwargs,  # type: ignore[arg-type]
    )
    assert "Report sections" in path.read_text("utf-8")


@pytest.mark.parametrize("value", [[], "bad", {"schema": 2}])
def test_public_boundary_skips_malformed_history(tmp_path: Path, value: object) -> None:
    path = generate_report(
        study.STUDIES["Test2023Meg"],
        DISCOVERED["Test2023Meg"],
        tmp_path / "report.html",
        prior_timings=value,  # type: ignore[arg-type]
        invocation_timings=value,  # type: ignore[arg-type]
    )
    content = path.read_text("utf-8")
    assert "Report sections" in content
    assert "Elapsed before report rendering" not in content
