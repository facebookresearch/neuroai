# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, PositiveFloat
from sklearn.model_selection import GroupKFold, KFold, train_test_split


def _scope(events: pd.DataFrame) -> str:
    """Name the subject(s) in *events*.

    Analyses scatter by subject before splitting, so a failure here is
    almost always about one participant out of many.  Saying which one
    turns an opaque error into something actionable.

    Call this only from a raising branch: scanning the subject column is
    O(rows) Python work, and ``build`` runs per subject per fold.
    """
    if "subject" not in events.columns:
        return ""
    subjects = sorted({str(s) for s in events["subject"].dropna()})
    if not subjects:
        return ""
    if len(subjects) == 1:
        return f" for subject {subjects[0]!r}"
    return f" for subjects {subjects}"


class Cv(BaseModel):
    """Cross-validation splitter configuration.

    n_splits: int
        Number of folds for cross-validation. Default is 10.
    shuffle: bool
        Whether to shuffle the data before splitting into batches. Default is False.
    group: None | str
        Column name in the events DataFrame to use for group-wise splitting (GroupKFold). If None, standard KFold is used. Default is None.
    """

    name: tp.Literal["Cv"] = "Cv"
    n_splits: int = 10
    shuffle: bool = False
    group: None | str = None
    model_config = ConfigDict(extra="forbid")

    def model_post_init(self, context: tp.Any) -> None:
        super().model_post_init(context)
        if self.shuffle and self.group is not None:
            raise ValueError(
                "Cannot shuffle with group k-fold. Set `shuffle=False` or `group=None`."
            )

    def build(self, events: pd.DataFrame) -> tp.Iterable[list]:
        groups = None if self.group is None else events[self.group]
        n_units = len(events) if groups is None else groups.nunique()
        # The router sizes n_splits from one subject; others may have fewer segments.
        n_splits = min(self.n_splits, n_units)
        if n_splits < 2:
            raise ValueError(
                f"Cv needs at least 2 {'groups' if groups is not None else 'segments'} "
                f"to split, got {n_units}{_scope(events)}."
            )
        if groups is None:
            return KFold(n_splits, shuffle=self.shuffle).split(events)
        return GroupKFold(n_splits).split(events, groups=groups)


class SingleSplit(BaseModel):
    """Single split configuration.

    Splits the data into a single random train/test set by proportion. For a
    predefined split (an existing ``split`` column), use ``PresetSplit``.

    test_size: float
        Proportion of the dataset to include in the test split.
    group: None | str
        Column name to use for stratified splitting. If None, standard train_test_split is used.
    """

    name: tp.Literal["SingleSplit"] = "SingleSplit"
    test_size: PositiveFloat = 0.2
    group: None | str = None
    model_config = ConfigDict(extra="forbid")

    def build(self, events: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        stratify = None if self.group is None else events[self.group]
        train, test = train_test_split(
            np.arange(len(events)),
            test_size=self.test_size,
            stratify=stratify,
            random_state=42,
        )
        return [(train, test)]


class PresetSplit(BaseModel):
    """Predefined split configuration.

    Uses an existing split column in the events DataFrame (see ``split_column``)
    to define 'train' and 'test' sets. The column must contain 'test' and at
    least one of ``train_labels``; rows with any other value (e.g. 'oddball')
    are ignored and excluded from both sets.

    split_column: str
        Name of the column holding the 'train'/'test' designation. Defaults to
        ``"split"``.
    train_labels: tuple of str
        Values of ``split_column`` that form the training set. Defaults to
        ``("train",)``; ``("train", "val")`` folds a validation set into
        training when nothing is tuned on it.
    """

    name: tp.Literal["PresetSplit"] = "PresetSplit"
    split_column: str = "split"
    train_labels: tuple[str, ...] = ("train",)
    model_config = ConfigDict(extra="forbid")

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if not self.train_labels:
            raise ValueError("train_labels must name at least one label")
        if "test" in self.train_labels:
            raise ValueError("train_labels cannot include 'test'")

    def build(self, events: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        if self.split_column not in events.columns:
            msg = (
                f"PresetSplit needs a {self.split_column!r} column holding the "
                f"dataset's own 'train'/'test' designation, but the events"
                f"{_scope(events)} have none. "
                f"Present columns: {sorted(events.columns)}."
            )
            raise ValueError(msg)
        col = events[self.split_column]
        present = set(col.dropna().unique())
        if "test" not in present or present.isdisjoint(self.train_labels):
            if len(self.train_labels) == 1:
                wanted = f"both {self.train_labels[0]!r} and 'test'"
            else:
                wanted = f"'test' and one of {list(self.train_labels)}"
            msg = (
                f"expected {self.split_column!r} to contain "
                f"{wanted}{_scope(events)}, got {sorted(present)}. The split "
                f"is built per subject, so every subject needs both sides. A "
                f"study that assigns whole participants to one side wants Cv, "
                f"and so does one whose held-out side ships no recording to "
                f"score against."
            )
            raise ValueError(msg)

        values = col.to_numpy()
        (train,) = np.where(np.isin(values, self.train_labels))
        (test,) = np.where(values == "test")
        return [(train, test)]


Splitters = Cv | PresetSplit | SingleSplit
