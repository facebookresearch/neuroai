# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Timing additions preserve the report generator's positional arguments."""

import inspect
from pathlib import Path

from helpers import DISCOVERED

from neuralreport import generate_report
from neuralset.events import study

_REPORT_ARGUMENTS = [
    "study_cls",
    "validation",
    "report_path",
    "decoding_scores",
    "encoding_scores",
    "events",
    "query",
    "infra",
    "cache_path",
    "study_path",
    "events_url_map",
    "report_figures",
    "summary",
    "tier",
    "tier_description",
    "tier_query",
    "served_root",
    "phase_timings",
    "extractor_timings",
    "slurm_timings",
    "section_timings",
    "prior_timings",
    "generated_at",
    "disk_usage_cache",
    "disk_usage_out",
    "record_out",
]


def test_report_positional_arguments_keep_their_names() -> None:
    signature = inspect.signature(generate_report)
    assert list(signature.parameters)[: len(_REPORT_ARGUMENTS)] == _REPORT_ARGUMENTS
    values = [object() for _ in _REPORT_ARGUMENTS]
    bound = signature.bind(*values)
    assert all(
        bound.arguments[name] is value for name, value in zip(_REPORT_ARGUMENTS, values)
    )


def test_report_accepts_positional_slurm_timings(tmp_path: Path) -> None:
    args = [
        study.STUDIES["Test2023Meg"],
        DISCOVERED["Test2023Meg"],
        tmp_path / "report.html",
        *([None] * 16),
        {"77_0": 300.0},
    ]
    path = generate_report(*args)
    content = path.read_text("utf-8")
    assert "Per-subject scoring jobs" in content
    assert "77_0" in content
