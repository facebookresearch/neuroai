# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging

import pandas as pd

from neuralset.events.transforms import EventsTransform
from neuralset.events.transforms.utils import DeterministicSplitter

logger = logging.getLogger(__name__)


class SplitEvents(EventsTransform):
    """Assign a train/val split in a deterministic fashion."""

    split_by: str
    event_types: list[str] | None = None
    ratios: dict[str, float] = {"train": 0.8, "val": 0.2}

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        events = events.copy(deep=True)
        splitter = DeterministicSplitter(ratios=self.ratios)
        if self.event_types:
            select = events.type.isin(self.event_types)
        else:
            select = pd.Series(True, index=events.index)

        categories = events.loc[select, self.split_by].map(str).drop_duplicates()
        split_names = list(self.ratios)
        if len(categories) < len(split_names):
            raise ValueError(
                f"Need at least one {self.split_by} category per split, got "
                f"{len(categories)} categories for {len(split_names)} splits."
            )

        category_splits = pd.Series(
            [splitter(category) for category in categories],
            index=categories,
        )
        missing_splits = [
            split for split in split_names if split not in set(category_splits)
        ]
        for split in missing_splits:
            split_counts = category_splits.value_counts()
            donors = category_splits[category_splits.map(split_counts) > 1]
            if donors.empty:
                raise ValueError(
                    f"Could not assign at least one {self.split_by} category "
                    f"to split {split!r}."
                )
            category_splits.loc[donors.index[-1]] = split

        split_values = events.loc[select, self.split_by].map(str)
        events.loc[select, "split"] = split_values.map(category_splits)
        return events
