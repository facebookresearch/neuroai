# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np

from neuralfetch.studies.bel2026petit import _follow_words


def test_audio_follows_words() -> None:
    played = np.arange(10) * 0.5
    heard = played + 5
    assert _follow_words(heard, played) == [(0, 9)]
    heard[6:] += 0.5  # recording stalled
    heard[7:] += 0.5  # again, before a piece of 1 s
    assert _follow_words(heard, played) == [(0, 6), (6, 7), (7, 9)]
    heard = played + 5 + 0.5 * (played >= 4.5)  # less than 1 s before the end
    assert _follow_words(heard, played) == [(0, 9)]
