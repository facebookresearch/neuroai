# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Scientific criteria parity, fail-closed validation, and fresh consumer loads."""

import copy
import dataclasses
import importlib.util
import itertools
import json
import sys
import typing as tp

import numpy as np
import pytest
from pydantic import ValidationError
from test_verdict import (
    _bump_scores,
    _encoding_focal_scores,
    _flat_scores,
    _scores,
    _with_degenerate_channels,
)

from neuralreport import _verdict_config, verdict
from neuralreport._verdict_config import VerdictCriteria, load_verdict_criteria
from neuralreport.config import StudyValidation

BASELINE: dict[str, tp.Any] = {
    "minimum_subjects": 2,
    "flag_priority": [
        "fail",
        "alignment_suspect",
        "leakage_suspect",
        "latency_suspect",
        "no_signal_check",
    ],
    "correlation": {
        "min_effect": 0.01,
        "leakage_high": 0.2,
        "alpha": 0.05,
        "consistency_min": 0.6,
    },
    "classification": {
        "min_effect": 0.02,
        "leakage_high": 0.98,
        "alpha": 0.05,
        "consistency_min": 0.6,
    },
    "encoding": {"degenerate_corr": 0.98, "degenerate_leakage_frac": 0.5},
    "correlation_leakage_by_modality": {"emg": 0.4, "fast_ep": 0.4, "spikes": 0.4},
    "peak_latency_bands": {
        "emg": [0.0, 0.2],
        "fast_ep": [0.1, 0.4],
        "fmri": [3.0, 8.0],
        "fnirs": [5.0, 8.0],
        "spikes": [0.05, 0.24],
    },
    "metric_families": {
        "correlation": ["corr", "pearsonr", "spearmanr"],
        "balanced_accuracy": ["bac", "balancedaccuracy"],
    },
    "neuro_modalities": [
        {"match": "fmri", "modality": "fmri"},
        {"match": "fnirs", "modality": "fnirs"},
        {"match": "nirs", "modality": "fnirs"},
        {"match": "spikes", "modality": "spikes"},
        {"match": "emg", "modality": "emg"},
        {"match": "eeg", "modality": "fast_ep"},
        {"match": "meg", "modality": "fast_ep"},
        {"match": "ieeg", "modality": "fast_ep"},
    ],
    "verdict_flags": {
        "alignment_suspect": ["flat", "not_significant", "inconsistent"],
        "fail": ["negative"],
        "latency_suspect": ["latency_out_of_band"],
        "leakage_suspect": ["leakage_suspect"],
        "no_signal_check": ["chance_unknown", "insufficient_support"],
    },
    "severity": {
        "alignment_suspect": 4,
        "fail": 5,
        "latency_suspect": 2,
        "leakage_suspect": 3,
        "no_signal_check": 0,
        "ok": 1,
    },
}
FLAGS = [
    "chance_unknown",
    "flat",
    "inconsistent",
    "latency_out_of_band",
    "leakage_suspect",
    "negative",
    "not_significant",
]


def _fresh_consumer(monkeypatch, data):
    """Load the production source with a validated replacement config, not stale constants."""
    monkeypatch.setattr(
        _verdict_config, "_load", lambda name: {"criteria": copy.deepcopy(data)}
    )
    name = "neuralreport._criteria_test_verdict"
    spec = importlib.util.spec_from_file_location(name, verdict.__file__)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def test_exact_scientific_baseline_tables_and_derived_constants():
    assert load_verdict_criteria().model_dump(mode="json") == BASELINE
    assert verdict.FLAT_EPS == 0.01 and verdict.LEAKAGE_THRESHOLD == 0.2
    assert verdict.DEGENERATE_CORR == 0.98 and verdict.DEGENERATE_LEAKAGE_FRAC == 0.5
    assert verdict.PEAK_LATENCY_BANDS == {
        name: tuple(band) for name, band in BASELINE["peak_latency_bands"].items()
    }
    assert verdict._NEURO_NAME_TO_MODALITY == tuple(
        (row["match"], row["modality"]) for row in BASELINE["neuro_modalities"]
    )
    assert verdict._CORRELATION_METRICS == frozenset(
        BASELINE["metric_families"]["correlation"]
    )
    assert verdict._BALANCED_ACCURACY_METRICS == frozenset(
        BASELINE["metric_families"]["balanced_accuracy"]
    )
    assert (
        verdict._CORR_LEAKAGE_BY_MODALITY == BASELINE["correlation_leakage_by_modality"]
    )
    assert verdict._VERDICT_SEVERITY == BASELINE["severity"]
    assert dataclasses.asdict(verdict._CORR_THRESHOLDS) == BASELINE["correlation"]
    assert dataclasses.asdict(verdict._CLASS_THRESHOLDS) == BASELINE["classification"]


@pytest.mark.parametrize(
    "flags",
    [
        [],
        *([flag] for flag in FLAGS),
        *map(list, itertools.combinations(FLAGS, 2)),
        FLAGS,
    ],
)
def test_flag_precedence_is_independent_of_input_order(flags):
    if "negative" in flags:
        expected = "fail"
    elif {"flat", "not_significant", "inconsistent"}.intersection(flags):
        expected = "alignment_suspect"
    elif "leakage_suspect" in flags:
        expected = "leakage_suspect"
    elif "latency_out_of_band" in flags:
        expected = "latency_suspect"
    elif "chance_unknown" in flags:
        expected = "no_signal_check"
    else:
        expected = "ok"
    assert verdict._verdict_from_flags(flags) == expected
    assert verdict._verdict_from_flags(list(reversed(flags))) == expected


@pytest.mark.parametrize("field", list(BASELINE))
def test_missing_criteria_field_fails_closed(field):
    data = copy.deepcopy(BASELINE)
    del data[field]
    with pytest.raises(ValidationError):
        VerdictCriteria.model_validate(data)


INVALID = [
    (("minimum_subjects",), True),
    (("minimum_subjects",), 1),
    (("minimum_subjects",), "2"),
    (("correlation", "min_effect"), True),
    (("correlation", "min_effect"), float("nan")),
    (("correlation", "min_effect"), -0.01),
    (("correlation", "min_effect"), 0.2),
    (("classification", "leakage_high"), float("inf")),
    (("classification", "leakage_high"), 0.0),
    (("classification", "alpha"), 0.0),
    (("classification", "alpha"), 1.0),
    (("classification", "consistency_min"), 1.1),
    (("encoding", "degenerate_corr"), -1.0),
    (("encoding", "degenerate_leakage_frac"), True),
    (("encoding", "degenerate_leakage_frac"), float("nan")),
    (("peak_latency_bands", "fast_ep"), [0.4, 0.1]),
    (("peak_latency_bands", "fast_ep"), [0.1]),
    (("peak_latency_bands", "fast_ep"), [-0.1, 0.4]),
    (("peak_latency_bands", "fast_ep"), [False, 0.4]),
    (("peak_latency_bands", "fast_ep"), [0.1, float("inf")]),
    (("metric_families", "correlation"), ["corr", "corr"]),
    (("metric_families", "balanced_accuracy"), ["corr"]),
    (("metric_families", "correlation"), ["Corr"]),
    (("metric_families", "correlation"), []),
    (("metric_families", "correlation"), [""]),
    (("severity", "ok"), True),
    (("severity", "fail"), -1),
    (("severity", "fail"), 4),
    (("severity", "bogus"), 7),
    (("flag_priority",), ["fail"]),
    (("flag_priority",), ["fail"] * 5),
    (
        ("flag_priority",),
        ["ok", "fail", "leakage_suspect", "latency_suspect", "no_signal_check"],
    ),
    (("verdict_flags", "fail"), ["unsupported_flag"]),
    (("verdict_flags", "fail"), ["negative", "flat"]),
    (("verdict_flags", "fail"), []),
    (("correlation_leakage_by_modality", "unknown"), 0.5),
    (("neuro_modalities",), [{"match": "fmri", "modality": "unknown"}]),
    (("neuro_modalities",), [{"match": "fmri", "modality": "fmri"}] * 2),
    (("neuro_modalities",), [{"match": " Fmri", "modality": "fmri"}]),
    (("correlation", "extra"), 1.0),
    (("extra",), "unknown"),
]


@pytest.mark.parametrize(
    "path,value",
    INVALID,
    ids=["/".join(path) + ":" + str(index) for index, (path, _) in enumerate(INVALID)],
)
def test_invalid_criteria_rejected(path, value, monkeypatch):
    data = copy.deepcopy(BASELINE)
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValidationError):
        VerdictCriteria.model_validate(data)
    with pytest.raises(ValidationError):
        _fresh_consumer(monkeypatch, data)


@pytest.mark.parametrize(
    "metric,modality",
    [
        ("corr", None),
        ("corr", "fast_ep"),
        ("corr", "emg"),
        ("corr", "spikes"),
        ("corr", "fmri"),
        ("corr", "fnirs"),
        ("pearsonr", "fast_ep"),
        ("spearmanr", "fast_ep"),
        ("bac", None),
        ("bac", "fast_ep"),
        ("unknown", "fast_ep"),
    ],
)
def test_resolved_thresholds_exact_baseline(metric, modality):
    expected = dict(
        BASELINE["correlation"]
        if metric in {"corr", "pearsonr", "spearmanr"}
        else BASELINE["classification"]
    )
    if metric in {"corr", "pearsonr", "spearmanr"} and modality in {
        "fast_ep",
        "emg",
        "spikes",
    }:
        expected["leakage_high"] = 0.4
    assert dataclasses.asdict(verdict.resolve_thresholds(metric, modality)) == expected


def _flags(
    module, *, metric="corr", value=0.1, mean=0.1, time=0.2, chance=0.0, frac=0.6, n=3
):
    return module._analysis_flags(
        metric=metric,
        chance=chance,
        chance_override=None,
        modality="fast_ep",
        thr=module.resolve_thresholds(metric, "fast_ep"),
        grand_peak_r=value,
        grand_peak_time=time,
        grand_mean_r=mean,
        mean_subject_peak_r=value,
        sig={"significant": True, "frac_above": frac, "n": n},
        has_curve=True,
    )


@pytest.mark.parametrize(
    "value,flag",
    [(0.01, "flat"), (0.010001, None), (-0.010001, "negative"), (-0.01, "flat")],
)
def test_correlation_effect_boundaries_unchanged(value, flag):
    flags = _flags(verdict, value=value, mean=value)
    assert (flag in flags) if flag is not None else not flags


@pytest.mark.parametrize(
    "time,expected", [(0.1, False), (0.4, False), (0.09999, True), (0.40001, True)]
)
def test_latency_band_inclusive_endpoints(time, expected):
    assert ("latency_out_of_band" in _flags(verdict, time=time)) is expected


def test_classification_leakage_inclusive_correlation_exclusive():
    assert "leakage_suspect" not in _flags(verdict, value=0.4)
    assert "leakage_suspect" in _flags(verdict, value=0.400001)
    assert "leakage_suspect" in _flags(verdict, metric="bac", value=0.98, chance=0.5)
    assert "leakage_suspect" not in _flags(
        verdict, metric="bac", value=0.97999, chance=0.5
    )
    assert "inconsistent" not in _flags(verdict, frac=0.6)
    assert "inconsistent" in _flags(verdict, frac=0.59999)


def test_reloaded_numeric_policy_changes_actual_decisions(monkeypatch):
    data = copy.deepcopy(BASELINE)
    data["correlation"]["min_effect"] = 0.08
    data["correlation_leakage_by_modality"]["fast_ep"] = 0.1
    data["peak_latency_bands"]["fast_ep"] = [0.3, 0.5]
    changed = _fresh_consumer(monkeypatch, data)
    assert changed.FLAT_EPS == 0.08
    assert "flat" not in _flags(verdict, value=0.05)
    assert "flat" in _flags(changed, value=0.05)
    assert "leakage_suspect" not in _flags(verdict, value=0.15)
    assert "leakage_suspect" in _flags(changed, value=0.15)
    assert "latency_out_of_band" not in _flags(verdict)
    assert "latency_out_of_band" in _flags(changed)
    assert (
        verdict._verdict_for_analysis(_bump_scores(0.05, 0.2), "corr", "fast_ep")[
            "verdict"
        ]
        == "ok"
    )
    assert (
        changed._verdict_for_analysis(_bump_scores(0.05, 0.2), "corr", "fast_ep")[
            "verdict"
        ]
        == "alignment_suspect"
    )


def test_reloaded_priority_rank_and_minimum_subjects_are_live(monkeypatch):
    data = copy.deepcopy(BASELINE)
    data["flag_priority"] = [
        "leakage_suspect",
        "fail",
        "alignment_suspect",
        "latency_suspect",
        "no_signal_check",
    ]
    data["severity"]["ok"], data["severity"]["fail"] = 5, 1
    data["minimum_subjects"] = 4
    changed = _fresh_consumer(monkeypatch, data)
    assert verdict._verdict_from_flags(["negative", "leakage_suspect"]) == "fail"
    assert (
        changed._verdict_from_flags(["negative", "leakage_suspect"]) == "leakage_suspect"
    )
    assert verdict.worst_verdict(["ok", "fail"]) == "fail"
    assert changed.worst_verdict(["ok", "fail"]) == "ok"
    scores = _scores(np.array([[0.1], [0.12], [0.11]]))
    assert verdict._verdict_for_analysis(scores, "corr", "fast_ep")["p_value"] is not None
    assert changed._verdict_for_analysis(scores, "corr", "fast_ep")["p_value"] is None
    assert "inconsistent" in _flags(verdict, frac=0.5)
    assert "inconsistent" not in _flags(changed, frac=0.5)


def test_encoding_focal_and_degenerate_baseline_is_unchanged(monkeypatch):
    fresh = _fresh_consumer(monkeypatch, BASELINE)
    focal = _encoding_focal_scores()
    few = _with_degenerate_channels(focal, [10, 20])
    pervasive = _with_degenerate_channels(
        _encoding_focal_scores(peak_r=0.0, noise=0.0, n_channels=10), list(range(6))
    )
    for scores, expected in [(focal, "ok"), (few, "ok"), (pervasive, "leakage_suspect")]:
        block = fresh._verdict_for_analysis(scores, "corr", "fast_ep", per_channel=True)
        assert block == verdict._verdict_for_analysis(
            scores, "corr", "fast_ep", per_channel=True
        )
        assert block["verdict"] == expected


def test_negative_and_insufficient_subject_baseline(monkeypatch):
    fresh = _fresh_consumer(monkeypatch, BASELINE)
    assert (
        fresh._verdict_for_analysis(_flat_scores(-0.05), "corr", "fast_ep")["verdict"]
        == "fail"
    )
    scores = _scores(np.array([[0.1], [0.12]]))
    assert (
        fresh._verdict_for_analysis(scores.isel(subject=[0]), "corr", "fast_ep")[
            "p_value"
        ]
        is None
    )
    assert fresh._verdict_for_analysis(scores, "corr", "fast_ep")["p_value"] is not None


def test_summary_captures_full_criteria_and_preserves_threshold_projection():
    validation = StudyValidation.model_validate(
        {"neuro": {"name": "MegExtractor"}, "decoding": {}, "scoring": {"name": "corr"}}
    )
    block = verdict.build_summary(
        study_name="Synthetic",
        validation=validation,
        decoding_scores=_bump_scores(0.05, 0.2),
        task="words",
        tier="light",
    )
    assert block["criteria"] == BASELINE
    assert block["thresholds"] == {
        "flat_eps": 0.01,
        "leakage_threshold": 0.2,
        "peak_latency_bands": BASELINE["peak_latency_bands"],
    }
    assert block["analyses"]["decoding"]["thresholds"] == {
        **BASELINE["correlation"],
        "leakage_high": 0.4,
    }
    assert (
        block["study"],
        block["task"],
        block["tier"],
        block["modality"],
        block["verdict"],
    ) == ("Synthetic", "words", "light", "fast_ep", "ok")
    assert json.loads(json.dumps(block))["criteria"] == BASELINE
    block["criteria"]["correlation"]["min_effect"] = 0.9
    assert verdict._CRITERIA.correlation.min_effect == 0.01


@pytest.mark.parametrize(
    "case", ["unknown-band", "missing-band", "unknown-match", "missing-match"]
)
def test_criteria_vocabulary_requires_known_complete_modality_and_match_sets(case):
    data = copy.deepcopy(BASELINE)
    if case == "unknown-band":
        data["peak_latency_bands"]["fmri_typo"] = [3.0, 8.0]
    elif case == "missing-band":
        del data["peak_latency_bands"]["fmri"]
        data["neuro_modalities"][0]["modality"] = "fast_ep"
    elif case == "unknown-match":
        data["neuro_modalities"][6]["match"] = "mge"
    else:
        data["neuro_modalities"].pop(6)
    with pytest.raises(ValidationError):
        VerdictCriteria.model_validate(data)


def test_reloaded_encoding_metric_and_modality_policy_reaches_consumers(monkeypatch):
    data = copy.deepcopy(BASELINE)
    data["encoding"]["degenerate_corr"] = 0.5
    data["correlation"]["alpha"] = 0.1
    data["correlation"]["consistency_min"] = 0.8
    data["metric_families"]["correlation"].append("custom_corr")
    data["neuro_modalities"][6]["modality"] = "fmri"
    changed = _fresh_consumer(monkeypatch, data)
    assert changed.DEGENERATE_CORR == 0.5
    assert changed.resolve_thresholds("custom_corr", None).min_effect == 0.01
    assert verdict.resolve_thresholds("custom_corr", None).min_effect == 0.02
    assert changed.modality_from_neuro({"name": "MegExtractor"}) == "fmri"
    assert verdict.modality_from_neuro({"name": "MegExtractor"}) == "fast_ep"
    assert changed.resolve_thresholds("corr", None).alpha == 0.1
    assert "inconsistent" in _flags(changed, frac=0.7)
    assert "inconsistent" not in _flags(verdict, frac=0.7)
    scores = _with_degenerate_channels(
        _encoding_focal_scores(n_channels=4), [2], value=0.7
    )
    original = verdict._verdict_for_analysis(scores, "corr", "fast_ep", per_channel=True)
    updated = changed._verdict_for_analysis(scores, "corr", "fast_ep", per_channel=True)
    assert original["degenerate_frac"] == 0.0
    assert updated["degenerate_frac"] == 0.25
    assert updated["grand_peak_r"] < original["grand_peak_r"]
