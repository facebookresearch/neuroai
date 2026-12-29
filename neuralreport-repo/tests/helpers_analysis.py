# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Synthetic events transforms for the ``neuralreport._analysis`` chain tests.

Kept out of :mod:`helpers` because importing this module registers
``FakeMultiChapter`` / ``RandomWord`` in the discriminated ``EventsTransform``
union; only the chain tests want them.
"""

from pathlib import Path

import pandas as pd

import neuralset as ns
from neuralset.events import standardize_events
from neuralset.events.transforms import EventsTransform
from neuralset.extractors.test_audio import create_wav


class FakeMultiChapter(EventsTransform):
    """Continuous audio timelines: one wav per chapter, words laid over it."""

    path: Path
    n_trials: int = 2
    n_chapters: int = 2

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        out = []
        for tl, df in events.groupby("timeline"):
            kw = dict(timeline=tl, subject=df.subject.values[0])
            meg_fp = df.loc[df.type == "Meg", "filepath"].iloc[0]
            out.extend([dict(start=0, type="Meg", filepath=meg_fp, **kw)])
            for k in range(self.n_trials):
                filepath = self.path / f"noise{k % self.n_chapters}.wav"
                if not filepath.exists():
                    create_wav(filepath, fs=44100, duration=10.0)
                start = k * 10
                out.extend(
                    [
                        dict(start=start, type="Audio", filepath=filepath, **kw),
                        dict(
                            start=start + 1.0,
                            duration=0.5,
                            type="Word",
                            text="hello",
                            **kw,
                        ),
                        dict(
                            start=start + 2.0,
                            duration=0.5,
                            type="Word",
                            text="world",
                            **kw,
                        ),
                    ]
                )
        df = pd.DataFrame(out)
        df = standardize_events(df)
        return df


class RandomWord(ns.events.transforms.EventsTransform):
    """Vary word lengths and duplicate words so epoch CV folds have signal."""

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        events = events.copy()
        words = events.query('type=="Word"')
        # ensure that words have many sizes to avoid correlation of 0 or 1
        events.loc[words.index, "text"] = ["k" * (i + 1) for i in range(len(words))]
        # ensure you'll more than 2 words per split
        words = words.copy().reset_index(drop=True)
        words["start"] += 0.9
        events = pd.concat([events, words], ignore_index=True)
        events = events.reset_index(drop=True)
        return events
