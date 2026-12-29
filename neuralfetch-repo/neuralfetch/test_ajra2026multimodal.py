# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np

from neuralfetch.studies import ajra2026multimodal as ajra


def test_shared_layout() -> None:
    sources, detectors = np.asarray(ajra._SOURCES), np.asarray(ajra._DETECTORS)
    assert sources.shape == (16, 3) and detectors.shape == (4, 3)
    # the active-motor bug: sources 9-16 and detectors 3-4 copying 1-8 and 1-2
    assert not np.allclose(sources[8:], sources[:8])
    assert not np.allclose(detectors[2:], detectors[:2])
    # each detector takes four sources, 30-45 mm away
    pairs = [(s, (s - 1) // 4) for s in range(1, 17)]
    distances = [np.linalg.norm(sources[s - 1] - detectors[d]) for s, d in pairs]
    assert 0.025 < min(distances) and max(distances) < 0.05
    match = ajra._PAIR.match("S10_D3 760")
    assert match is not None and match.groups() == ("10", "3")
