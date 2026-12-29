# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the pretraining event transforms."""

import numpy as np
import pandas as pd

from .transforms import SplitEvents


def test_split_events_stringifies_missing_categories() -> None:
    events = pd.DataFrame(
        {
            "type": ["Fmri", "Sentence", "Video"],
            "chunk": ["chunk-0", np.nan, "chunk-1"],
            "timeline": ["timeline-0"] * 3,
            "start": [0.0, 1.0, 2.0],
            "duration": [1.0] * 3,
        }
    )
    assert isinstance(events.loc[1, "chunk"], float)

    split = SplitEvents(
        split_by="chunk",
        ratios={"train": 0.5, "val": 0.5},
    )._run(events)

    assert split["split"].notna().all()
