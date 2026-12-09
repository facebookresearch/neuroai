# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


from pathlib import Path

import pandas as pd
import pytest

from neuralbench.aggregator import BenchmarkAggregator
from neuralbench.plots import tables

_DEFAULT_MAPPING: dict[str, str] = BenchmarkAggregator.model_fields[
    "loss_to_metric_mapping"
].default


def _row(
    *,
    loss_name: str,
    brain_model_name: str = "EEGNet",
    eval_mode: str | None = None,
    seed: int = 0,
    task_name: str = "sleep_onset",
    **metric_values: float,
) -> dict:
    """A result row; ``seed`` keeps replicates clear of the collision guard."""
    row: dict = {
        "loss": {"name": loss_name},
        "brain_model_name": brain_model_name,
        "task_name": task_name,
        "seed": seed,
        **metric_values,
    }
    if eval_mode is not None:
        row["eval_mode"] = eval_mode
    return row


def test_build_results_df_resolves_multi_loss_to_bmae():
    results = [_row(loss_name="MultiLoss", **{"test/bmae": 42.0})]
    df = tables.build_results_df(results, _DEFAULT_MAPPING)
    assert df["metric_name"].tolist() == ["test/bmae"], "sleep-onset MultiLoss rows"
    assert df["metric_value"].tolist() == [42.0]
    results = [_row(loss_name="NewlyAddedLoss", **{"test/something": 1.0})]
    with pytest.raises(KeyError, match="NewlyAddedLoss"):  # not KeyError: nan
        tables.build_results_df(results, _DEFAULT_MAPPING)


def test_task_folds_count_as_seeds_of_their_task():
    results = [
        _row(
            loss_name="CrossEntropyLoss", task_name=task, seed=33, **{"test/bal_acc": 0.5}
        )
        for task in ("object_position", "_object_position_anti2clock")
    ]
    df = tables.build_results_df(results, _DEFAULT_MAPPING)
    assert df["task_name"].tolist() == ["object_position"] * 2
    assert df["seed"].tolist() == [33, 1033]


def test_build_results_df_task_metrics_override_the_loss_metric():
    per_window, per_item = (
        "test/full_retrieval/inv_norm_rank_mean",
        "test/full_retrieval/inv_norm_rank_mean_instance-agg",
    )
    results = [
        _row(loss_name="ClipLoss", task_name=task, **{per_window: 0.8, per_item: 0.5})
        for task in ("word", "sentence")
    ]
    df = tables.build_results_df(
        results, _DEFAULT_MAPPING, task_metrics={"word": per_item}
    )
    assert dict(zip(df.task_name, df.metric_name)) == {
        "word": per_item,
        "sentence": per_window,
    }, "task_metrics swaps the headline of the tasks it names, and only those"
    assert dict(zip(df.task_name, df.metric_value)) == {"word": 0.5, "sentence": 0.8}


def test_build_results_df_tags_spaces_only_where_a_dataset_has_several():
    spaces = {
        "Bold5000": ["mni", "mni2fsaverage5"],
        "Allen2022MassiveRaw": ["fsaverage5"],
    }
    results = [
        {
            **_row(loss_name="MultiLoss", **{"test/bmae": 1.0}),
            "dataset_name": d,
            "space_name": s,
        }
        for d, names in spaces.items()
        for s in names
    ]
    df = tables.build_results_df(results, _DEFAULT_MAPPING)
    assert dict(zip(df["space_name"], df["model_name"])) == {
        "mni": "EEGNet [space=mni]",
        "mni2fsaverage5": "EEGNet [space=mni2fsaverage5]",
        "fsaverage5": "EEGNet",
    }


@pytest.mark.parametrize("model_variant", [None, "cfg=a"])
def test_build_results_df_ignores_missing_spaces(model_variant: str | None):
    # non-fMRI rows carry space_name=None
    results = [
        _row(loss_name="MultiLoss", seed=seed)
        | {"test/bmae": 1.0, "space_name": None, "model_variant": model_variant}
        for seed in range(2)
    ]
    df = tables.build_results_df(results, _DEFAULT_MAPPING)
    assert df["model_name"].str.startswith("EEGNet").all()
    assert not df["model_name"].str.contains("space=").any()


@pytest.mark.parametrize(
    ("variants", "expected"),
    [
        ({"image": ["cfg=a"], "video": ["cfg=b"]}, {"FmriMlp"}),
        (
            {"image": ["cfg=a", "cfg=b"], "video": ["cfg=a"]},
            {"FmriMlp [cfg=a]", "FmriMlp [cfg=b]"},
        ),
    ],
)
def test_build_results_df_suffixes_variants_only_within_a_task(
    variants: dict[str, list[str]], expected: set[str]
):
    results = [
        _row(loss_name="MultiLoss", brain_model_name="FmriMlp", task_name=task)
        | {"model_variant": variant, "test/bmae": 1.0}
        for task, task_variants in variants.items()
        for variant in task_variants
    ]
    df = tables.build_results_df(results, _DEFAULT_MAPPING)
    assert set(df["model_name"]) == expected


@pytest.mark.parametrize(
    ("runs", "expected", "msg"),
    [
        ([("EEGNet", "ft")] * 2, {"EEGNet"}, "a single eval mode keeps bare names"),
        (
            [
                ("NtReve", mode)
                for mode in (
                    "ft_mean_linear",
                    "frozen_flatten_linear",
                    "frozen_mean_linear",
                    "lora-r4_flatten_linear",
                    "frozen_no-agg_attentive",
                )
            ],
            {
                "REVE (FT mean)",
                "REVE (LP flatten)",
                "REVE (LP mean)",
                "REVE (AP)",
                "REVE (LoRA r4 flatten)",
            },
            "REVE is the display name of NtReve",
        ),
        (
            [("NtReve", "ft_mean_linear")] * 2 + [("EEGNet", "frozen_mean_linear")],
            {"REVE", "EEGNet"},
            "only foundation-model strategies decide suffixing",
        ),
        (
            [("NtReve", None), ("NtReve", "frozen_mean_linear")],
            {"REVE (FT)", "REVE (LP mean)"},
            "a legacy row must be rebranded ft, not suffixed '(nan)'",
        ),
        (
            [("NtReve", "ft_mean_linear"), ("NtReve", "ft_mean_no-probe")],
            {"REVE (FT mean)", "REVE (FT mean no-probe)"},
            "a missing probe is not a linear one",
        ),
        (
            [("NtReve", "ft"), ("NtReve", "frozen_mean_linear"), ("EEGNet", "ft")],
            {"REVE (FT)", "REVE (LP mean)", "EEGNet"},
            "only foundation models get a suffix",
        ),
    ],
)
def test_build_results_df_names_eval_modes(
    runs: list[tuple[str, str | None]], expected: set[str], msg: str
) -> None:
    results = [
        _row(loss_name="MultiLoss", brain_model_name=model, eval_mode=mode, seed=seed)
        | {"test/bmae": float(seed)}
        for seed, (model, mode) in enumerate(runs)
    ]
    df = tables.build_results_df(results, _DEFAULT_MAPPING)
    assert set(df["model_name"]) == expected, msg
    assert set(df["base_model_name"]) == {name.split(" (")[0] for name in expected}


def test_foundation_eval_modes_orders_and_ignores_non_fm():
    modes = [
        "lora-r32_flatten_linear",
        "frozen_mean_linear",
        "lora-r4_flatten_linear",
        "frozen_no-agg_attentive",
        "frozen_flatten_linear",
    ]
    results = [
        _row(loss_name="MultiLoss", brain_model_name="NtReve", eval_mode=mode)
        for mode in modes
    ]
    # non-FM: must not contribute "ft"
    results.append(_row(loss_name="MultiLoss", brain_model_name="EEGNet", eval_mode="ft"))
    assert tables.foundation_eval_modes(results) == [
        "frozen_flatten_linear",
        "frozen_mean_linear",
        "frozen_no-agg_attentive",
        "lora-r4_flatten_linear",
        "lora-r32_flatten_linear",
    ]


def test_filter_results_for_eval_mode_keeps_non_fm_reference():
    results = [
        _row(loss_name="MultiLoss", brain_model_name=model, eval_mode=mode)
        | {"test/bmae": value}
        for model, mode, value in [
            ("NtReve", "frozen_mean_linear", 1.0),
            ("NtReve", "ft", 2.0),
            ("EEGNet", "ft", 3.0),
        ]
    ]
    subset = tables.filter_results_for_eval_mode(results, "frozen_mean_linear")
    df = tables.build_results_df(subset, _DEFAULT_MAPPING, suffix_eval_mode=False)
    assert set(df["model_name"]) == {"REVE", "EEGNet"}, (
        "REVE at another eval mode dropped, the non-FM reference kept"
    )


@pytest.mark.parametrize(
    ("values", "expected"),
    [((42.0,), "42.000"), ((42.0, 44.0), "43.000 \u00b1 1.414")],
)
def test_results_table_reports_spread_only_when_seeds_define_one(
    tmp_path: Path, values: tuple[float, ...], expected: str
):
    results = [
        _row(loss_name="MultiLoss", seed=seed) | {"test/bmae": value}
        for seed, value in enumerate(values)
    ]
    table = tables.make_results_table(
        tables.build_results_df(results, _DEFAULT_MAPPING), tmp_path
    )
    assert table.iloc[0, 0] == expected


def test_rank_table_average_covers_only_tasks_every_model_ranked(tmp_path: Path):
    # chance alone scores "age": averaging it in would rank models on different task sets
    results = [
        _row(loss_name="MultiLoss", brain_model_name=model, task_name=task)
        | {"test/bmae": value}
        for model, task, value in [
            ("EEGNet", "sleep_onset", 1.0),
            ("chance", "sleep_onset", 2.0),
            ("chance", "age", 3.0),
        ]
    ]
    df = tables.build_results_df(results, _DEFAULT_MAPPING)
    with pytest.warns(UserWarning, match="age"):
        table = tables.make_rank_table(df, tmp_path)
    # averaging "age" in would lift chance to 1.5 on a task EEGNet never ran
    assert table.loc["average"].to_dict() == {"EEGNet": 1.0, "chance": 2.0}


@pytest.mark.parametrize(
    "datasets_by_task",
    [
        {"age": ["Wand"], "video": ["Zhang"]},
        {"age": ["Wand"], "motor_execution": ["Wand", "HCP"]},
    ],
    ids=["all-single-dataset", "mixed-single-and-multi-dataset"],
)
def test_full_table_exports_every_task_dataset_pair(
    tmp_path: Path, datasets_by_task: dict[str, list[str]]
) -> None:
    df = pd.DataFrame(
        [
            {
                "task_name": task,
                "dataset_name": dataset,
                "metric_name": "test/pearsonr",
                "model_name": model,
                "metric_value": 0.2 + 0.1 * seed,
            }
            for task, datasets in datasets_by_task.items()
            for dataset in datasets
            for model in ["EEGNet", "REVE"]
            for seed in range(2)
        ]
    )
    table = tables.make_full_table(df, tmp_path)
    assert table is not None
    expected = {
        (task, dataset, "test/pearsonr")
        for task, datasets in datasets_by_task.items()
        for dataset in datasets
    }
    assert set(table.index) == expected
    assert set(table.columns) == {"EEGNet", "REVE"}
    assert (table == "0.250 ± 0.071").all().all()
    saved = pd.read_csv(tmp_path / "full_table.csv", index_col=[0, 1, 2])
    pd.testing.assert_frame_equal(saved, table, check_names=False)


@pytest.mark.parametrize("empty", [False, True])
def test_full_table_skips_missing_dataset_or_empty_results(
    tmp_path: Path, empty: bool
) -> None:
    df = pd.DataFrame() if empty else pd.DataFrame({"task_name": ["age"]})
    assert tables.make_full_table(df, tmp_path) is None
    assert not (tmp_path / "full_table.csv").exists()
