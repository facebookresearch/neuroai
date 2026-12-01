# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import mne
import numpy as np
import pytest

from neuralfetch.studies.shirazi2024hbn import Shirazi2024Hbn

_RELEASE, _SUBJECT, _TASK = "R5", "sub-NDARAA000AAA", "task-contrastChangeDetection"

# 3 trials: 1 response, 2 after the change, 1 premature; spaced for cumsum trial numbers
_EVENTS_TSV = "\n".join(
    [
        "onset\tduration\tvalue\tfeedback",
        # Trial 1: one response, 1.2 s after the target.
        "10.0\t0.0\tcontrastTrial_start\tn/a",
        "11.0\t0.0\tleft_target\tn/a",
        "12.2\t0.0\tleft_buttonPress\tsmiley_face",
        # Trial 2: the response is at 1.0 s; the second press is 2.5 s out.
        "20.0\t0.0\tcontrastTrial_start\tn/a",
        "21.0\t0.0\tright_target\tn/a",
        "22.0\t0.0\tright_buttonPress\tsmiley_face",
        "23.5\t0.0\tright_buttonPress\tsmiley_face",
        # Trial 3: a press 0.5 s *before* the target, then the response at 1.4 s.
        "30.0\t0.0\tcontrastTrial_start\tn/a",
        "30.5\t0.0\tleft_buttonPress\tnon_target",
        "31.0\t0.0\tleft_target\tn/a",
        "32.4\t0.0\tleft_buttonPress\tsad_face",
        "40.0\t0.0\tcontrastTrial_start\tn/a",
    ]
)


@pytest.fixture
def targets(tmp_path):
    """The ``target`` Stimulus rows the reaction-time task triggers on."""
    study = Shirazi2024Hbn(path=str(tmp_path))
    eeg_dir = study.path / _RELEASE / "download" / _SUBJECT / "eeg"
    eeg_dir.mkdir(parents=True)
    (eeg_dir / f"{_SUBJECT}_{_TASK}_events.tsv").write_text(_EVENTS_TSV)

    events = study._load_contrast_change_detection_events(
        {"subject": _SUBJECT, "task": _TASK, "run": None, "release": _RELEASE}
    )
    targets = events[events["event_type"] == "target"]
    return targets.set_index("trial_num")


def test_reaction_time(targets) -> None:
    assert targets.loc[1.0, "reaction_time"] == pytest.approx(1.2)
    assert targets.loc[2.0, "reaction_time"] == pytest.approx(1.0), (
        "the first press after the target, as in the EEG Foundation Challenge's "
        "trial table (the press 2.5 s out would overstate it by 1.5 s)"
    )
    assert targets.loc[3.0, "reaction_time"] == pytest.approx(1.4), (
        "a press 0.5 s before the target is premature (a negative reaction time)"
    )
    assert not targets.loc[3.0, "is_correct"]


def test_load_raw_positions(tmp_path, monkeypatch) -> None:
    template = mne.channels.make_standard_montage("GSN-HydroCel-129")
    native = template.get_positions()["ch_pos"]
    info = mne.create_info(list(native), 500.0, "eeg")
    # what read_raw_eeglab makes of HBN's chanlocs: native coordinates as head ones
    raw = mne.io.RawArray(np.zeros((len(native), 10)), info.copy())
    raw.set_montage(mne.channels.make_dig_montage(ch_pos=native, coord_frame="head"))
    monkeypatch.setattr(mne.io, "read_raw_eeglab", lambda *args, **kwargs: raw)
    study = Shirazi2024Hbn(path=tmp_path)
    download = study.path / _RELEASE / "download"
    download.mkdir(parents=True)
    (download / f"{_TASK}_eeg.json").write_text('{"EEGReference": "Cz"}', encoding="utf8")

    loaded = study._load_raw(
        {"subject": _SUBJECT, "task": _TASK, "run": None, "release": _RELEASE}
    )
    head = info.set_montage(template)
    np.testing.assert_allclose(
        [ch["loc"][:3] for ch in loaded.info["chs"]],
        [ch["loc"][:3] for ch in head["chs"]],
        atol=1e-9,
    )
