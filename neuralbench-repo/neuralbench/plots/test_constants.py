# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import re

import pytest

from neuralbench.aggregator import BenchmarkAggregator
from neuralbench.plots import _constants as _c
from neuralbench.plots.tables import eval_mode_suffix


@pytest.mark.parametrize(
    "metric",
    [
        *BenchmarkAggregator.model_fields["loss_to_metric_mapping"].default.values(),
        *(m for metrics in _c.DEVICE_TASK_METRICS.values() for m in metrics.values()),
    ],
)
def test_headline_metrics_have_a_direction_and_perfect_score(metric: str) -> None:
    assert metric in _c.METRIC_HIGHER_IS_BETTER, (
        "normalization would assume higher=better"
    )
    assert metric in _c.METRIC_PERFECT_SCORE, "the perfect ceiling would default to 100"


@pytest.mark.parametrize(
    "tag",
    [
        "ft",
        "ft_mean_linear",
        "frozen_flatten_linear",
        "frozen_no-agg_attentive",
        "frozen_mean_mlp",
        "lora-r32_mean_linear",
        "lplora-r8_no-agg_attentive",
        "lpft_no-agg_attentive",
        "some_future_strategy",
    ],
)
def test_adaptation_mode_round_trips(tag: str) -> None:
    assert _c.AdaptationMode.parse(tag).tag == tag


@pytest.mark.parametrize(
    "tag, mode",
    [
        ("ft", _c.AdaptationMode("ft")),
        (
            "lpft_no-agg_attentive",
            _c.AdaptationMode("lpft", "no-agg", "attentive"),
        ),
        (
            "lplora-r8_mean_linear",
            _c.AdaptationMode("lplora", "mean", "linear", 8),
        ),
        # malformed: unranked LoRA, ranked LP-FT, missing or unknown probe
        ("lplora_mean_linear", _c.AdaptationMode("lplora_mean_linear")),
        ("lpft-r8_mean_linear", _c.AdaptationMode("lpft-r8_mean_linear")),
        ("frozen_mean", _c.AdaptationMode("frozen_mean")),
        ("frozen_mean_knn", _c.AdaptationMode("frozen_mean_knn")),
    ],
)
def test_adaptation_mode_parses_fields(tag: str, mode: _c.AdaptationMode) -> None:
    assert _c.AdaptationMode.parse(tag) == mode


@pytest.mark.parametrize(
    "tag, label",
    [
        ("ft", "Full FT"),
        ("ft_mean_linear", "Full FT (mean)"),
        ("frozen_flatten_linear", "Linear Probe (flatten)"),
        ("frozen_no-agg_attentive", "Attentive Probe"),
        ("frozen_mean_mlp", "MLP Probe (mean)"),
        ("lplora-r8_no-agg_attentive", "AP-LoRA r8"),
        ("lplora-r8_mean_linear", "LP-LoRA r8 (mean)"),
        ("lpft_no-agg_attentive", "AP-FT"),
        ("lpft_mean_linear", "LP-FT (mean)"),
        ("lpft_mean_mlp", "MLP-FT (mean)"),
        ("some_future_strategy", "some_future_strategy"),
    ],
)
def test_eval_mode_label(tag: str, label: str) -> None:
    assert _c.eval_mode_label(tag) == label


def test_every_task_has_one_category() -> None:
    tasks = [t for ts in _c.TASK_CATEGORIES.values() for t in ts]
    assert len(tasks) == len(set(tasks))
    assert list(_c.CATEGORY_COLORS) == _c.CATEGORY_ORDER


def test_ordered_categories_put_unknown_names_last() -> None:
    present = ["Signal", "Other", "Motor", "Vision"]
    assert _c.ordered_categories(present) == ["Vision", "Motor", "Signal", "Other"]


def test_p3_is_executive_function() -> None:
    # no device's Core p3 dataset is a speller
    assert _c.task_to_category()["p3"] == "Executive function"


def test_every_mode_gets_its_own_label_and_suffix():
    # build_results_df tells strategies apart by their suffix alone
    modes = [_c.AdaptationMode("ft")] + [
        _c.AdaptationMode(approach, aggregation, probe, rank)
        for approach, rank in [
            ("frozen", None),
            ("lora", 8),
            ("lplora", 8),
            ("ft", None),
            ("lpft", None),
        ]
        for aggregation in ["mean", "flatten", "no-agg", "first", "4"]
        for probe in ["linear", "mlp", "attentive", "no-probe"]
    ]
    tags = [mode.tag for mode in modes]
    labels = {_c.eval_mode_label(tag) for tag in tags}
    suffixes = {eval_mode_suffix(tag) for tag in tags}
    assert len(labels) == len(suffixes) == len(tags)
    for suffix in suffixes:
        name = _c.FM_DISPLAY[0] + suffix
        assert suffix and _c.strip_eval_mode_suffix(name) == _c.FM_DISPLAY[0]
        assert _c.model_group(name) == "foundation"


def test_names_stored_before_probe_first_names_still_strip() -> None:
    for suffix in (" (LP-FT attentive)", " (LP-LoRA r8 attentive)"):
        assert _c.strip_eval_mode_suffix(_c.FM_DISPLAY[0] + suffix) == _c.FM_DISPLAY[0]


def test_models_are_displayed_in_release_order() -> None:
    undated = [m.name for m in _c.MODELS if m.year is not None and m.release is None]
    assert not undated, f"set ModelEntry.release (first public version) for {undated}"
    # zero-padded, so that the dates sort as strings
    malformed = [
        m.name
        for m in _c.MODELS
        if m.release and not re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", m.release)
    ]
    assert not malformed, f"release must be YYYY-MM-DD or YYYY-MM: {malformed}"
    for names in (
        _c.EEG_CLASSIC_DISPLAY,
        _c.EEG_FM_DISPLAY,
        _c.CLASSIC_DISPLAY,
        _c.FM_DISPLAY,
    ):
        dates = [_c._RELEASE[name] for name in names]
        assert dates == sorted(dates)
