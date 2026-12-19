# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from exca import cachedict

from neuralset import segments
from neuralset.events import etypes, utils

from .test_etypes import FMRI_SHAPE_4D, _make_cifti, _make_gifti, _make_nifti
from .test_study import FakeData2025


def test_extract_events(tmp_path: Path) -> None:
    study = FakeData2025(path=tmp_path, query="subject_index < 1")
    out = study.run()
    # extract from various input types: DataFrame, segments, single event, dict, list
    all_events = utils.extract_events(out)
    actions = utils.extract_events(out, types="Action")
    assert len(all_events) == len(actions) + len(utils.extract_events(out, types="Image"))
    assert len(utils.extract_events(all_events[0])) == 1
    assert len(utils.extract_events(all_events[0].to_dict())) == 1
    assert len(utils.extract_events(all_events)) == len(all_events)
    # from segments (includes trigger + neighboring events)
    segs = segments.list_segments(out, out.type == "Action")
    assert len(utils.extract_events(segs)) == len(all_events)
    # type filtering: missing type returns empty, EventTypesHelper equivalent
    assert not utils.extract_events(out, types="Stimulus")
    assert len(etypes.EventTypesHelper("Action").extract(out)) == len(actions)
    # from a single segment
    seg0 = segs[0]
    seg0_events = utils.extract_events(seg0)
    assert len(seg0_events) >= 1


def test_special_loader_kwargs(tmp_path: Path) -> None:
    params: tp.Any = dict(path=tmp_path / "data", infra={"folder": tmp_path})
    study = FakeData2025(**params)
    study._add_offset = 1
    df = study.run()
    # filepath: serialized SpecialLoader call, kwargs included
    image = etypes.Image.from_dict(next(iter(df.loc[df.type == "Image"].itertuples())))
    s = '{"cls":"FakeData2025","kwargs":{"offset":1},"method":"_get_img","timeline":{"run":0,"subject":12,"task":"motor"}}'
    assert image.filepath == s
    assert image.read()[0, 0] == 1


def test_expand_bids_fmri(tmp_path: Path) -> None:
    base = "sub-01_ses-01_task-rest_run-1_"
    _make_nifti(tmp_path, base + "space-T1w_desc-preproc_bold.nii.gz")
    _make_nifti(tmp_path, base + "space-T1w_desc-brain_mask.nii.gz", FMRI_SHAPE_4D[:-1])
    _make_gifti(tmp_path, base + "hemi-L_space-fsaverage_bold.func.gii")
    _make_gifti(tmp_path, base + "hemi-R_space-fsaverage_bold.func.gii")
    _make_cifti(tmp_path, base + "space-fsLR_den-91k_bold.dtseries.nii")

    result = utils.expand_bids_fmri(
        str(tmp_path / (base + "*")), preproc="deepprep", start=0, frequency=0.5
    )
    spaces = {r["space"] for r in result}
    assert spaces == {"T1w", "fsaverage", "fsLR"}
    vol = next(r for r in result if r["space"] == "T1w")
    assert "preproc_bold" in vol["filepath"]
    assert vol.get("mask_filepath") is not None
    surf = next(r for r in result if r["space"] == "fsaverage")
    assert "hemi-L" in surf["filepath"]
    cifti = next(r for r in result if r["space"] == "fsLR")
    assert cifti["filepath"].endswith("_bold.dtseries.nii")
    assert "mask_filepath" not in cifti
    assert cifti["spec"] == {"den": "91k"}
    assert all(r["preproc"] == "deepprep" for r in result)


@pytest.mark.parametrize(
    "gap,durations",
    [(0.05, [16, 17, 17, 16]), (0.2, [1, 1, 1, 1])],
    ids=["milliseconds", "samples"],
)
def test_standardize_warns_on_overlapping_durations(
    gap: float, durations: list[int]
) -> None:
    events = pd.DataFrame(
        dict(type="Stimulus", timeline="t1", start=np.arange(len(durations)) * gap)
    ).assign(duration=durations)
    with pytest.warns(UserWarning, match="greatly exceed inter-event gaps: Stimulus"):
        standardized = utils.standardize_events(events.iloc[::-1])
    assert standardized.duration.tolist() == durations

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        utils.standardize_events(standardized)
    assert not caught


@pytest.mark.parametrize(
    "gap,duration",
    [(3, 3), (8, 6), (0, 1)],
    ids=["contiguous-segments", "block-design", "identical-onsets"],
)
def test_standardize_accepts_plausible_stimulus_durations(
    gap: float, duration: float
) -> None:
    events = pd.DataFrame(
        dict(type="Stimulus", timeline="t1", start=[0, gap, 2 * gap], duration=duration)
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        utils.standardize_events(events)
    assert not caught


def test_standardize_checks_overlap_only_within_type_and_timeline() -> None:
    events = pd.DataFrame(
        [
            dict(type="Audio", start=0, duration=3600, filepath="long.wav", frequency=1),
            dict(type="Word", start=1, duration=0.8, text="hi"),
            dict(type="Phoneme", start=1.1, duration=0.2, text="h"),
            dict(type="Phoneme", start=1.3, duration=0.2, text="i"),
        ]
    )
    events = pd.concat(
        [
            events.assign(timeline="t1"),
            events.assign(timeline="t2", start=events.start + 0.01),
        ],
        ignore_index=True,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        utils.standardize_events(events)
    assert not caught


def test_validated_parquet_no_nullable_dtypes(tmp_path: Path) -> None:
    events = pd.DataFrame(
        [
            dict(type="Word", start=0.0, duration=0.5, timeline="t1"),
            dict(type="Word", start=1.0, duration=0.5, timeline="t1"),
        ]
    )
    fp = tmp_path / "events.parquet"
    events.to_parquet(fp)
    ctx = cachedict.DumpContext(folder=tmp_path)
    loaded = utils.ValidatedParquet.__load_from_info__(ctx, "events.parquet")
    assert np.isnan(loaded.start.diff().iloc[0]), (
        "numpy_nullable Float64: diff() gives pd.NA, and any(diff < 0) raises"
    )


def test_mixed_type_column_parquet(tmp_path: Path) -> None:
    events = pd.DataFrame(
        [
            {
                "type": "Word",
                "text": "a",
                "start": 0,
                "duration": 1,
                "timeline": "a",
                "foo": 1,
            },
            {
                "type": "Word",
                "text": "b",
                "start": 0,
                "duration": 1,
                "timeline": "b",
                "foo": "x",
            },
        ]
    )
    cd: tp.Any = cachedict.CacheDict(folder=tmp_path)
    with cd.write() as writer:
        writer["test"] = events
    loaded = cd["test"]
    assert set(loaded["foo"].astype(str)) == {"1", "x"}
