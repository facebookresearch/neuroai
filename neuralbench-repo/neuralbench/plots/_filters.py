# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Result-frame filters: multi-dataset tasks and each task's default dataset."""

import warnings

import pandas as pd

from neuralbench.plots._task_metadata import default_studies_per_task


def multi_dataset_tasks(df: pd.DataFrame) -> list[str]:
    """Tasks with at least two datasets (none without a ``dataset_name`` column)."""
    if "dataset_name" not in df.columns:
        return []
    counts = df.groupby("task_name")["dataset_name"].nunique()
    return counts[counts >= 2].index.tolist()


def filter_core_dataset(df: pd.DataFrame, device: str | None = None) -> pd.DataFrame:
    """Keep only the core (default) dataset for each task.

    With *device*, the defaults are that device's; without it, rows whose
    ``dataset_name`` matches *any* device's default for the task are kept
    (``image`` and ``sleep_stage``, for one, have a default per device).
    A task whose results lie only on other datasets than its default is
    left out, with a warning, rather than standing in for the core
    dataset; tasks without a known default keep their only dataset, or
    the first one.
    """
    if "dataset_name" not in df.columns:
        return df
    default_studies = default_studies_per_task(device=device)
    masks = []
    for task, group in df.groupby("task_name"):
        core_studies = default_studies.get(str(task), [])
        if core_studies:
            selected = group[group["dataset_name"].isin(core_studies)].index
            if selected.empty:
                others = sorted(group["dataset_name"].unique())
                warnings.warn(
                    f"No result on the default dataset of {task!r} ({core_studies}), "
                    f"only on {others}: left out of NeuralBench (default datasets).",
                    stacklevel=2,
                )
        elif group["dataset_name"].nunique() <= 1:
            selected = group.index
        else:
            first_ds = group["dataset_name"].iloc[0]
            warnings.warn(
                f"No default study for multi-dataset task {task!r}; "
                f"falling back to first dataset {first_ds!r}.",
                stacklevel=2,
            )
            selected = group[group["dataset_name"] == first_ds].index
        masks.append(selected)
    if not masks:
        return df
    keep = masks[0]
    for m in masks[1:]:
        keep = keep.union(m)
    return df.loc[keep]
