# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import typing as tp
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray
from helpers import DISCOVERED

from neuralreport import _verdict_stats, verdict
from neuralreport.router import build_validation
from neuralset.events import study


def _scores(data: np.ndarray, axis: str = "train_time") -> xarray.DataArray:
    """Per-subject curves (*subject* x time over [-0.2, 0.8] s), with one split."""
    n_subjects, n_times = data.shape
    return xarray.DataArray(
        data=data[:, None, :],
        dims=["subject", "split", axis],
        coords={
            "subject": [f"S/{i}" for i in range(n_subjects)],
            "split": [0],
            axis: list(np.linspace(-0.2, 0.8, n_times)),
        },
    )


def _curve_scores(curve: tp.Any, n_subjects: int = 3) -> xarray.DataArray:
    """The same *curve* for every subject."""
    return _scores(np.tile(np.asarray(curve, dtype=float), (n_subjects, 1)))


def _bump_scores(peak_r: float, peak_time: float) -> xarray.DataArray:
    """A Gaussian bump of height *peak_r* at *peak_time*."""
    times = np.linspace(-0.2, 0.8, 51)
    return _curve_scores(peak_r * np.exp(-((times - peak_time) ** 2) / (2 * 0.08**2)))


def _flat_scores(value: float) -> xarray.DataArray:
    return _curve_scores(np.full(11, value))


def _encoding_focal_scores(
    peak_r: float = 0.15,
    n_subjects: int = 6,
    n_channels: int = 32,
    peak_time: float = 0.2,
    noise: float = 0.03,
    seed: int = 0,
    axis: str = "time",
):
    """Per-channel encoding scores: a focal channel carries the same Gaussian bump
    in every subject, the others independent noise, as in a real encoding result."""
    rng = np.random.default_rng(seed)
    times = np.linspace(-0.2, 0.8, 21)
    kernel = peak_r * np.exp(-((times - peak_time) ** 2) / (2 * 0.05**2))
    data = rng.normal(0.0, noise, size=(n_subjects, 1, times.size, n_channels))
    data[:, 0, :, 0] += kernel  # focal, identical across subjects
    return xarray.DataArray(
        data=data,
        dims=["subject", "split", axis, "dim"],
        coords={
            "subject": [f"S/{i}" for i in range(n_subjects)],
            "split": [0],
            axis: list(times),
            "dim": list(range(n_channels)),
        },
    )


@pytest.mark.parametrize("axis", ["time", "lag", "train_time"])
def test_verdict_scans_latency_axis_regardless_of_name(axis: str) -> None:
    # SlidingWindow emits time, StepwiseMapper lag
    times = np.linspace(-0.2, 0.8, 51)
    curve = 0.05 * np.exp(-((times - 0.2) ** 2) / (2 * 0.05**2))
    scores = _scores(np.tile(curve, (3, 1)), axis=axis)
    block = verdict._verdict_for_analysis(scores, "corr", "fast_ep")
    assert block["grand_peak_time"] == pytest.approx(0.2, abs=1e-6)
    msg = "scanned as train_time, not dropped to the aggregate path with no curve"
    assert block["curve"] is not None, msg
    assert block["peak_in_expected_window"] is True
    assert block["verdict"] == "ok"


def test_verdict_withholds_missing_and_unsupported_loso_scores() -> None:
    matrix = np.array(
        [[-0.2, np.nan, -0.1], [-0.8, np.nan, np.nan], [-0.6, np.nan, -0.4]]
    )
    np.testing.assert_allclose(
        _verdict_stats.loso_peak_values(matrix), [-0.1, np.nan, -0.4]
    )
    for data in (np.full((3, 3), np.nan), np.where(np.eye(3), 0.3, np.nan)):
        block = verdict._verdict_for_analysis(_scores(data), "corr", "fast_ep")
        assert block["verdict"] == "no_signal_check"
        assert block["flags"] == ["insufficient_support"]
        assert block["significant"] is None


def test_verdict_encoding_focal_signal_not_diluted() -> None:
    scores = _encoding_focal_scores()

    per_channel = verdict._verdict_for_analysis(
        scores, "corr", "fast_ep", per_channel=True
    )
    assert per_channel["significant"] is True, "searching dim recovers the focal channel"
    assert "flat" not in per_channel["flags"]
    assert "leakage_suspect" not in per_channel["flags"]
    assert per_channel["verdict"] == "ok"

    averaged = verdict._verdict_for_analysis(scores, "corr", "fast_ep", per_channel=False)
    msg = "averaging channels dilutes the focal effect to chance"
    assert averaged["verdict"] == "alignment_suspect", msg
    assert {"flat", "not_significant"} & set(averaged["flags"])


def test_verdict_encoding_pervasive_inflation_is_leakage() -> None:
    scores = _encoding_focal_scores(peak_r=0.0, noise=0.0) + 0.5
    block = verdict._verdict_for_analysis(scores, "corr", "fast_ep", per_channel=True)
    msg = "encoding leakage is a high mean map, not a single focal vertex"
    assert "leakage_suspect" in block["flags"], msg
    assert block["verdict"] == "leakage_suspect"


def _with_degenerate_channels(scores, channel_idxs, value: float = 0.999):
    """Pin *channel_idxs* to a near-perfect constant (dead/duplicated sensors)."""
    out = scores.copy()
    arr = out.values  # dims: subject, split, <time>, dim
    for c in channel_idxs:
        arr[..., c] = value
    out.values = arr
    return out


def test_verdict_encoding_drops_a_few_degenerate_channels() -> None:
    scores = _encoding_focal_scores(peak_r=0.15, n_channels=32)
    degenerate = _with_degenerate_channels(scores, [10, 20])

    block = verdict._verdict_for_analysis(degenerate, "corr", "fast_ep", per_channel=True)
    assert block["degenerate_frac"] == pytest.approx(2 / 32)
    msg = "single-trial encoding cannot reach |r| ~ 1: a few such sensors are dead"
    assert block["grand_peak_r"] < 0.9, msg
    assert block["grand_peak_time"] == pytest.approx(0.2, abs=0.05)
    assert "leakage_suspect" not in block["flags"]
    assert block["verdict"] == "ok"


def test_verdict_encoding_pervasive_degeneracy_kept_as_leakage() -> None:
    scores = _encoding_focal_scores(peak_r=0.0, noise=0.0, n_channels=10)
    degenerate = _with_degenerate_channels(scores, list(range(6)))  # 60% of channels

    block = verdict._verdict_for_analysis(degenerate, "corr", "fast_ep", per_channel=True)
    assert block["degenerate_frac"] >= 0.5
    msg = "most channels near |1|: leakage, kept in the search"
    assert block["grand_peak_r"] > 0.9, msg
    assert "leakage_suspect" in block["flags"]
    assert block["verdict"] == "leakage_suspect"


def test_modality_from_neuro() -> None:
    assert verdict.modality_from_neuro({"name": "MegExtractor"}) == "fast_ep"
    assert verdict.modality_from_neuro({"name": "EegExtractor"}) == "fast_ep"
    assert verdict.modality_from_neuro({"name": "IeegExtractor"}) == "fast_ep"
    assert verdict.modality_from_neuro({"name": "FmriExtractor"}) == "fmri"
    assert verdict.modality_from_neuro({"name": "SpikesExtractor"}) == "spikes"
    assert verdict.modality_from_neuro({"name": "SomethingElse"}) is None
    assert verdict.modality_from_neuro(None) is None


def test_verdict_aligned_fast_ep() -> None:
    block = verdict._verdict_for_analysis(_bump_scores(0.05, 0.2), "corr", "fast_ep")
    assert block["verdict"] == "ok"
    assert block["flags"] == []
    assert block["grand_peak_r"] == pytest.approx(0.05, abs=1e-6)
    assert block["grand_peak_time"] == pytest.approx(0.2, abs=1e-6)
    assert block["peak_in_expected_window"] is True
    assert block["n_subjects_scored"] == 3


@pytest.mark.parametrize(
    "scores, metric, chance, verdict_, flag",
    [
        (_flat_scores(0.0), "corr", None, "alignment_suspect", "flat"),
        (_flat_scores(-0.05), "corr", None, "fail", "negative"),  # a sign error
        (_bump_scores(0.5, 0.2), "corr", None, "leakage_suspect", "leakage_suspect"),
        (_bump_scores(0.99, 0.2), "bac", 0.5, "leakage_suspect", "leakage_suspect"),
    ],
)
def test_verdict_flags(
    scores: xarray.DataArray, metric: str, chance: float | None, verdict_: str, flag: str
) -> None:
    block = verdict._verdict_for_analysis(
        scores, metric, "fast_ep", chance_override=chance
    )
    assert block["verdict"] == verdict_
    assert flag in block["flags"]


def test_verdict_wrong_latency_is_latency_suspect() -> None:
    block = verdict._verdict_for_analysis(_bump_scores(0.05, 0.2), "corr", "fmri")
    msg = "0.2 s suits fast EP, far too early for an HRF (~5 s)"
    assert block["verdict"] == "latency_suspect", msg
    assert "latency_out_of_band" in block["flags"]
    assert block["peak_in_expected_window"] is False


def test_verdict_chance_override_classification() -> None:
    block = verdict._verdict_for_analysis(
        _bump_scores(0.5, 0.2), "bac", "fast_ep", chance_override=0.5
    )
    assert block["chance"] == 0.5
    assert "flat" in block["flags"], "a 0.5 peak at a 0.5 chance"
    msg = "the correlation leakage band does not apply to classification"
    assert "leakage_suspect" not in block["flags"], msg


def test_verdict_sign_error_caught_by_mean_not_peak() -> None:
    curve = np.full(21, -0.05)
    curve[10] = 0.02  # a single positive spike
    block = verdict._verdict_for_analysis(_curve_scores(curve), "corr", "fast_ep")
    msg = "a mostly negative curve is a sign error, whatever its positive peak"
    assert block["verdict"] == "fail", msg
    assert "negative" in block["flags"]
    assert block["grand_peak_r"] == pytest.approx(0.02, abs=1e-6)
    assert block["grand_mean_r"] < 0.0, "the mean is the sign statistic"


def test_verdict_noise_is_not_significant() -> None:
    noise = np.random.default_rng(0).normal(0.0, 0.05, size=(10, 51))
    block = verdict._verdict_for_analysis(_scores(noise), "corr", "fast_ep")
    msg = "leave-one-subject-out peak selection: no double dipping on noise"
    assert block["significant"] is False, msg
    assert "not_significant" in block["flags"]
    assert block["verdict"] == "alignment_suspect"
    assert abs(block["grand_mean_r"]) < 0.01, "around chance, not a sign error"


def test_verdict_unknown_chance_is_no_signal_check() -> None:
    block = verdict._verdict_for_analysis(_bump_scores(0.8, 0.2), "acc", "fast_ep")
    assert block["chance"] is None
    assert "chance_unknown" in block["flags"]
    assert block["verdict"] == "no_signal_check"


def test_verdict_classification_without_override_is_chance_unknown() -> None:
    block = verdict._verdict_for_analysis(
        _bump_scores(0.6, 0.2), "balancedaccuracy", "fast_ep"
    )
    msg = "chance is 1 / n_classes, which scores do not carry: never assume 0.5"
    assert block["chance"] is None, msg
    assert "chance_unknown" in block["flags"]
    assert block["verdict"] == "no_signal_check"


def test_verdict_multiclass_chance_from_override() -> None:
    block = verdict._verdict_for_analysis(
        _bump_scores(0.25, 0.2), "balancedaccuracy", "fast_ep", chance_override=0.25
    )
    assert block["chance"] == 0.25
    assert "flat" in block["flags"], "a 0.25 peak at a 4-class chance"
    block = verdict._verdict_for_analysis(
        _bump_scores(0.6, 0.2), "balancedaccuracy", "fast_ep", chance_override=0.25
    )
    assert block["chance"] == 0.25
    assert block["curve"]["chance"] == 0.25
    assert "flat" not in block["flags"], "a clearly above-chance 4-class peak"
    assert "leakage_suspect" not in block["flags"]


def test_resolve_thresholds_metric_family_and_modality() -> None:
    corr = verdict.resolve_thresholds("corr", "fast_ep")
    clf = verdict.resolve_thresholds("bac", "fast_ep")
    msg = "fast_ep widens leakage above the generic 0.2"
    assert corr.leakage_high == pytest.approx(0.4), msg
    assert clf.leakage_high == pytest.approx(0.98), "classification has its own band"
    generic = verdict.resolve_thresholds("corr", "fmri").leakage_high
    assert generic == pytest.approx(0.2), "a non-overridden modality: the generic band"
    msg = "high-SNR overrides (fast_ep, emg) are wider than the generic band"
    assert corr.leakage_high > generic, msg
    assert verdict.resolve_thresholds("corr", "emg").leakage_high > generic, msg


def test_build_summary_overall_worst_and_json(tmp_path: Path) -> None:
    v = DISCOVERED["Test2023Meg"]  # MEG -> fast_ep modality
    summary = verdict.build_summary(
        study_name="Test2023Meg",
        validation=v,
        decoding_scores=_bump_scores(0.05, 0.2),  # ok
        encoding_scores=_flat_scores(0.0),  # alignment_suspect
        dataset_info=getattr(study.STUDIES["Test2023Meg"], "_info", None),
        tier="light",
    )
    assert summary["modality"] == "fast_ep"
    assert summary["tier"] == "light"
    assert summary["analyses"]["decoding"]["verdict"] == "ok"
    assert summary["analyses"]["encoding"]["verdict"] == "alignment_suspect"
    assert summary["verdict"] == "alignment_suspect", "the worst analysis verdict"
    assert summary["verdict_reasons"]

    path = verdict.write_summary_json(summary, tmp_path / "report_dir")
    assert path.name == "summary.json"
    reloaded = json.loads(path.read_text("utf-8"))
    assert reloaded["verdict"] == "alignment_suspect"

    partial = verdict.build_summary(
        study_name="Test2023Meg",
        validation=v,
        decoding_scores=_bump_scores(0.05, 0.2),
        encoding_scores=_flat_scores(np.nan),
    )
    assert partial["analyses"]["decoding"]["verdict"] == "ok"
    assert partial["verdict"] == "no_signal_check"


def test_worst_verdict_severity_and_empty() -> None:
    assert verdict.worst_verdict([]) == "no_signal_check"
    assert verdict.worst_verdict(["ok", "ok"]) == "ok"
    assert verdict.worst_verdict(["ok", "leakage_suspect", "fail"]) == "fail"
    assert (
        verdict.worst_verdict(["ok", "latency_suspect", "leakage_suspect"])
        == "leakage_suspect"
    ), "data contamination outranks a latency mismatch"
    assert (
        verdict.worst_verdict(["leakage_suspect", "alignment_suspect"])
        == "alignment_suspect"
    )


def _categorical_events(classes_per_subject: dict[str, int]):
    rows: list[dict[str, tp.Any]] = [
        {"subject": s, "type": "Eeg", "code": None} for s in classes_per_subject
    ]
    for subject, k in classes_per_subject.items():
        rows += [
            {"subject": subject, "type": "Stimulus", "code": float(c % k)}
            for c in range(10 * k)
        ]
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    "n_classes,baseline,peak",
    [(6, 0.116, 0.240), (4, 0.238, 0.327), (2, 0.5, 0.58)],  # Maka2026 / Revers2022
)
def test_categorical_chance_from_scored_classes(
    n_classes: int, baseline: float, peak: float
) -> None:
    # class count unknown at build time
    v = build_validation("Demo2025Eeg", "eeg", "categorical")
    events = _categorical_events({f"S/{i}": n_classes for i in range(3)})
    v = verdict.with_decoding_chance(v, events)
    assert v.decoding is not None
    assert v.decoding.chance_level == pytest.approx(1 / n_classes)

    times = np.linspace(-0.2, 0.8, 51)
    curve = baseline + (peak - baseline) * np.exp(-((times - 0.3) ** 2) / 0.0128)
    summary = verdict.build_summary(
        study_name="Demo2025Eeg", validation=v, decoding_scores=_curve_scores(curve)
    )
    block = summary["analyses"]["decoding"]
    assert block["chance"] == pytest.approx(1 / n_classes)
    assert block["flags"] == []
    assert block["verdict"] == "ok"


def test_categorical_chance_replaces_configured_value() -> None:
    v = build_validation("Demo2025Eeg", "eeg", "categorical", chance_level=0.5)
    v = verdict.with_decoding_chance(
        v, _categorical_events({"S/0": 4, "S/1": 2, "S/2": 1})
    )
    assert v.decoding is not None
    msg = "the mean 1/k over scoreable subjects (S/2 has a single class)"
    assert v.decoding.chance_level == pytest.approx((1 / 4 + 1 / 2) / 2), msg


def test_decoding_chance_left_alone_for_regression() -> None:
    v = build_validation("Demo2025Eeg", "eeg", "word")
    assert verdict.with_decoding_chance(v, _categorical_events({"S/0": 4})) is v


def test_heterogeneous_class_counts_use_per_subject_chance() -> None:
    k = {f"S/{i}": 2 if i < 5 else 4 for i in range(10)}
    v = verdict.with_decoding_chance(
        build_validation("Demo2025Eeg", "eeg", "categorical"), _categorical_events(k)
    )
    times = np.linspace(-0.2, 0.8, 51)
    bump = np.exp(-((times - 0.3) ** 2) / 0.0128)
    rng = np.random.default_rng(0)
    # every subject 0.03-0.05 above its own 1/k at the peak, at chance elsewhere
    data = np.stack([1 / n + rng.uniform(0.03, 0.05) * bump for n in k.values()])[
        :, None, :
    ]
    scores = xarray.DataArray(
        data,
        dims=["subject", "split", "train_time"],
        coords={"subject": list(k), "split": [0], "train_time": list(times)},
    )
    summary = verdict.build_summary(
        study_name="Demo2025Eeg",
        validation=v,
        decoding_scores=scores,
        scored_events=_categorical_events(k),
    )
    block = summary["analyses"]["decoding"]
    assert block["chance"] == pytest.approx(0.375)
    assert block["curve"]["chance"] == pytest.approx(0.375)
    assert block["class_counts"] == [2, 4]
    assert block["frac_subjects_above_chance"] == 1.0
    assert block["verdict"] == "ok"

    # Binary participants were eligible but produced only NaN scores.
    scored_binary = scores.values[:5].copy()
    scores.values[:5] = np.nan
    partial = verdict.build_summary(
        study_name="Demo2025Eeg",
        validation=v,
        decoding_scores=scores,
        scored_events=_categorical_events(k),
    )["analyses"]["decoding"]
    assert partial["chance"] == pytest.approx(0.375), "the verdict baseline is unchanged"
    assert partial["curve"]["chance"] == pytest.approx(0.25)
    assert partial["class_counts"] == [4]

    # Only the four-class group contributes at the first latency.
    scores.values[:5, :, 1:] = scored_binary[:, :, 1:]
    varying = verdict.build_summary(
        study_name="Demo2025Eeg",
        validation=v,
        decoding_scores=scores,
        scored_events=_categorical_events(k),
    )["analyses"]["decoding"]
    assert varying["curve"]["chance"] is None
    assert varying["class_counts"] == [2, 4]


def test_categorical_chance_ignores_test_query_subsets() -> None:
    dump = build_validation("Demo2025Eeg", "eeg", "categorical").model_dump()
    dump["decoding"]["test_query"] = ["code < 2"]  # scores 2 of the 6 fitted classes
    v = type(build_validation("D", "eeg", "categorical")).model_validate(dump)
    v = verdict.with_decoding_chance(v, _categorical_events({"S/0": 6}))
    assert v.decoding is not None
    assert v.decoding.chance_level == pytest.approx(1 / 6)


def test_heterogeneous_class_counts_aggregate_path() -> None:
    k = {f"S/{i}": 2 if i < 5 else 4 for i in range(10)}
    v = verdict.with_decoding_chance(
        build_validation("Demo2025Eeg", "eeg", "categorical"), _categorical_events(k)
    )
    rng = np.random.default_rng(0)
    data = np.array([[1 / n + rng.uniform(0.03, 0.05)] for n in k.values()])
    scores = xarray.DataArray(  # no latency axis -> scalar-aggregate verdict path
        data, dims=["subject", "split"], coords={"subject": list(k), "split": [0]}
    )
    summary = verdict.build_summary(
        study_name="Demo2025Eeg",
        validation=v,
        decoding_scores=scores,
        scored_events=_categorical_events(k),
    )
    block = summary["analyses"]["decoding"]
    assert block["frac_subjects_above_chance"] == 1.0
    assert block["significant"] is True


def test_categorical_chance_counts_train_query_classes() -> None:
    dump = build_validation("Demo2025Eeg", "eeg", "categorical").model_dump()
    dump["decoding"]["train_query"] = "code < 2"  # fits 2 of the 4 classes
    v = type(build_validation("D", "eeg", "categorical")).model_validate(dump)
    v = verdict.with_decoding_chance(v, _categorical_events({"S/0": 4}))
    assert v.decoding is not None
    assert v.decoding.chance_level == pytest.approx(1 / 2)


def test_categorical_chance_counts_preset_split_train_classes() -> None:
    v = build_validation("Demo2025Eeg", "eeg", "categorical", split_column="split")
    events = _categorical_events({"S/0": 4})
    events["split"] = ["test" if c == 3 else "train" for c in events["code"]]
    v = verdict.with_decoding_chance(v, events)  # class 3 is only on the test side
    assert v.decoding is not None
    assert v.decoding.chance_level == pytest.approx(1 / 3)
