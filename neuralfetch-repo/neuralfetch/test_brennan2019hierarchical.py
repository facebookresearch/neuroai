# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Data-free regression tests for Brennan's FieldTrip word-epoch timing."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from neuralfetch.studies.brennan2019hierarchical import SFREQ, Brennan2019Hierarchical


@pytest.mark.parametrize("include_sample_columns", [False, True])
@pytest.mark.parametrize("variable_offsets", [False, True])
def test_brennan_words_use_epoch_zero(
    tmp_path: Path, include_sample_columns: bool, variable_offsets: bool
) -> None:
    study = Brennan2019Hierarchical(path=tmp_path)
    download = study.path / "download"
    preprocessing = download / "timelock-preprocessing"
    preprocessing.mkdir(parents=True)

    # Keep the release's required trial count, but synthesize every value.
    n_words = 2129
    word_samples = 1001 + np.arange(n_words) * SFREQ
    offsets = np.full(n_words, -150.0)
    if variable_offsets:
        # Epoch offsets are per trial, not a study-wide hard-coded 300 ms.
        offsets[1::3] = -100
        offsets[2::3] = -200
    sample_columns = ["start_sample", "stop_sample", "offset"]
    savemat(
        preprocessing / "S01.mat",
        {
            "proc": {
                "trl": np.column_stack(
                    [word_samples + offsets, word_samples + 500, offsets]
                ),
                "varnames": (
                    np.asarray(sample_columns, dtype=object)
                    if include_sample_columns
                    else []
                ),
                "tot_trials": n_words,
                "tot_chans": 61,
                "impedence": {"bads": []},  # codespell:ignore impedence
                "rejections": {"badchans": []},
            }
        },
    )
    segments = np.where(np.arange(n_words) < 1000, 1, 2)
    audio_starts = np.where(segments == 1, 1.95, 1001.95)
    word_times = (word_samples - 1) / SFREQ
    onsets = word_times - audio_starts
    pd.DataFrame(
        {
            "Word": ["alice"] * n_words,
            "Position": np.arange(n_words),
            "Sentence": segments,
            "Segment": segments,
            "onset": onsets,
            "offset": onsets + 0.25,
        }
    ).to_csv(download / "AliceChapterOne-EEG.csv", index=False)

    events = study._load_timeline_events({"subject": "S01"})
    words = events.loc[events.type == "Word"].sort_values("word_id")
    np.testing.assert_allclose(words.start, word_times, atol=1e-12)
    np.testing.assert_allclose(words.duration, 0.25, atol=1e-12)
    assert set(words.modality) == {"heard"}

    audio = events.loc[events.type == "Audio"].sort_values("start")
    np.testing.assert_allclose(audio.start, [1.95, 1001.95], atol=1e-12)
    assert [Path(path).name for path in audio.filepath] == [
        "DownTheRabbitHoleFinal_SoundFile1.wav",
        "DownTheRabbitHoleFinal_SoundFile2.wav",
    ]
    sentences = events.loc[events.type == "Sentence"].sort_values("sequence_id")
    np.testing.assert_allclose(sentences.start, [2 - 1e-8, 1002 - 1e-8])
    np.testing.assert_allclose(sentences.duration, [999.25 + 1e-8, 1128.25 + 1e-8])
    assert events.loc[events.type == "Eeg", "start"].tolist() == [0]
    assert events.type.value_counts().to_dict() == {
        "Word": n_words,
        "Audio": 2,
        "Sentence": 2,
        "Eeg": 1,
    }
