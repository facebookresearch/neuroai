# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

from neuralfetch.utils import study_info
from neuralset.events import etypes


@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.parametrize(
    "channel_types",
    [
        ["emg", "stim"],
        ["seeg", "stim"],
        ["ecog", "stim"],
        ["dbs", "stim"],
        ["seeg", "ecog", "stim"],
        ["seeg", "dbs", "stim"],
        ["stim"],
    ],
    ids=[
        "emg",
        "seeg-only",
        "ecog-only",
        "dbs-only",
        "seeg-and-ecog",
        "seeg-and-dbs",
        "no-ieeg-channels",
    ],
)
def test_compute_info_picks_inherited_neural_type(
    derived: bool,
    channel_types: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _DerivedEmg(etypes.Emg):
        pass

    class _DerivedIeeg(etypes.Ieeg):
        pass

    class _SyntheticStudy:
        _info = None

        def study_summary(self, apply_query: bool = True) -> pd.DataFrame:
            return pd.DataFrame({"subject": ["01"]})

        def run(self) -> pd.DataFrame:
            return pd.DataFrame({"type": ["Emg"]})

    event_type: type[etypes.MneRaw]
    if "emg" in channel_types:
        event_type = _DerivedEmg if derived else etypes.Emg
    else:
        event_type = _DerivedIeeg if derived else etypes.Ieeg
    event = event_type(
        start=0.0,
        frequency=100.0,
        duration=2.0,
        timeline="synthetic",
        subject="01",
        filepath=str(tmp_path),
    )
    names = [f"channel{index}" for index in range(len(channel_types))]
    raw = mne.io.RawArray(
        np.zeros((len(channel_types), 200)),
        mne.create_info(names, 100.0, channel_types),
        verbose=False,
    )
    raw.info["bads"] = [names[0]]
    monkeypatch.setattr(event_type, "read", lambda self: raw)
    monkeypatch.setattr(study_info.ns, "Study", lambda **kwargs: _SyntheticStudy())
    monkeypatch.setattr(study_info.ev.Event, "from_dict", lambda row: event)
    if channel_types == ["stim"]:
        with pytest.raises(ValueError, match="No appropriate channels"):
            study_info.compute_study_info("synthetic", tmp_path)
        return
    actual = study_info.compute_study_info("synthetic", tmp_path)
    expected = [
        name for name, kind in zip(names, channel_types, strict=True) if kind != "stim"
    ]
    assert raw.ch_names == expected
    assert actual["data_shape"] == (len(expected), 200)
    assert actual["frequency"] == 100.0


def test_format_study_info_preserves_custom_query() -> None:
    formatted = study_info.format_study_info(
        {"num_timelines": 2, "query": "timeline_index < 5"}
    )
    assert 'query="timeline_index < 5"' in formatted
