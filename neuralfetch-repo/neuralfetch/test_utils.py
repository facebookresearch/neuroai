# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neuralfetch.utils import data


@pytest.mark.parametrize(
    "starts,stops,times,closed,expected",
    [
        ([1, 3, 5], [3, 5, np.inf], [0.5, 1.4, 1.6, 5, 5.5], "left", [1, -1, 3]),
        (
            pd.Series([1, 6, 11], index=[2, 8, 14]),
            [6, 11, 12],
            pd.Series([1, 6, 6, 11, 13], index=[3, 9, 15, 21, 27]),
            "right",
            [1, 3, -1],
        ),
        ([1.0, 4.0], [4.0, np.inf], [5.0, 6.0], "right", [-1, 0]),
    ],
)
def test_first_event_in_windows(starts, stops, times, closed, expected):
    np.testing.assert_array_equal(
        data.first_event_in_windows(
            np.array(starts), np.array(stops), np.array(times), closed=closed
        ),
        expected,
    )
    np.testing.assert_array_equal(
        data.first_event_in_windows(
            np.array(starts), np.array(stops), np.array([]), closed=closed
        ),
        [-1] * len(starts),
    )


def test_first_valid_response_keeps_first_nonpremature_feedback():
    responses = pd.DataFrame(
        {
            "trial": [1, 1, 2, 2, 3, 4],
            "start": [1.6, 1.4, 3.5, 4.4, 6.0, 7.0],
            "reaction_time": [0.6, 0.4, -0.5, 0.4, np.nan, 0.0],
            "is_correct": [True, False, None, True, True, True],
        },
        index=[3, 5, 7, 9, 11, 13],
    )
    original = responses.copy(deep=True)
    pd.testing.assert_frame_equal(
        data.first_valid_response_per_group(responses, "trial"), responses.loc[[5, 9, 13]]
    )
    pd.testing.assert_frame_equal(responses, original)


def test_latest_existing_file_ignores_broken_links_and_directories(tmp_path: Path):
    source = tmp_path / "a.csv"
    source.write_text("metadata", encoding="utf8")
    link = tmp_path / "b.csv"
    link.symlink_to(source)
    broken = tmp_path / "c.csv"
    broken.symlink_to(tmp_path / "missing.csv")
    directory = tmp_path / "d.csv"
    directory.mkdir()
    assert data.latest_existing_file(tmp_path.glob("*.csv")) == link
    link.unlink()
    assert data.latest_existing_file(tmp_path.glob("*.csv")) == source
    assert data.latest_existing_file([broken, directory]) is None
    assert data.latest_existing_file([]) is None
    assert source.read_text("utf8") == "metadata"


def _make_test_events():
    sentences = [f"This is sentence {i}" for i in range(3)]
    events_list = [
        dict(
            type="Word",
            text=word,
            language="english",
            split="train",
            sequence_id=i,
            start=0,
            duration=1,
            timeline="foo",
        )
        for i, sentence in enumerate(sentences)
        for word in sentence.split(" ")
    ]
    events = pd.DataFrame(events_list)
    return events


def test_add_sentences() -> None:
    from neuralfetch.utils import add_sentences

    events = _make_test_events()
    events = add_sentences(events)
    assert "Sentence" in events.type.unique()
    assert len(events.query('type=="Sentence"')) == 3
    words = events.query('type=="Word"')
    assert words.sentence.isna().sum() == 0


def test_download_things_images_missing_password_raises(tmp_path: Path) -> None:
    """download_things_images raises RuntimeError when images absent and no password."""
    from neuralfetch.utils import download_things_images

    old_val = os.environ.pop("NEURALFETCH_THINGS_PASSWORD", None)
    try:
        with pytest.raises(RuntimeError, match="THINGS-images requires"):
            download_things_images(tmp_path)
    finally:
        if old_val is not None:
            os.environ["NEURALFETCH_THINGS_PASSWORD"] = old_val
