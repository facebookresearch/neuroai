# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pandas as pd

from neuralfetch.studies.pinho2018individual import _hcp_blocks


def test_hcp_blocks() -> None:
    trials = [
        ("reward", 0.0),
        ("punishment", 3.5),
        ("reward", 7.0),
        ("punishment", 25.5),
        ("neutral", 29.0),
        ("punishment", 32.5),
    ]
    events = pd.DataFrame(
        [dict(type="Stimulus", start=s, duration=3.5, description=d) for d, s in trials]
    )
    blocks = _hcp_blocks(events, "HcpGambling")
    # back-to-back trials, named by the majority outcome
    assert blocks[["description", "start", "duration"]].values.tolist() == [
        ["win", 0.0, 10.5],
        ["loss", 25.5, 10.5],
    ]
