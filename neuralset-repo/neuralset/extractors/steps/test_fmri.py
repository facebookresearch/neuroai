# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import exca
import nibabel as nib
import numpy as np
import pytest
import torch

import neuralset as ns
from neuralset.events import test_etypes
from neuralset.extractors import neuro

from . import fmri


class _FlattenRecording(ns.Step):
    def _run(self, value: ns.base.TimedArray) -> ns.base.TimedArray:
        data = np.asarray(value.data)
        return value.copy(data=data.reshape(-1, data.shape[-1]))


class _AddArray(ns.Step):
    gain: float = 1.0

    def _run(self, value: ns.base.TimedArray) -> ns.base.TimedArray:
        return value.copy(data=np.asarray(value.data) + self.gain)


@pytest.fixture(scope="module")
def fmri_events(test_data_path: Path) -> tp.Any:
    return ns.Study(
        name="Test2023Fmri",
        path=test_data_path,
        query="timeline_index<1",
        timelines={"infra": None},  # type: ignore[arg-type]
    ).run()


@pytest.mark.parametrize(
    "patch,reference",
    [
        ({}, {}),
        ({"crop.offset": 5.0}, {"offset": 5.0}),
        (
            {"clean.cleaning": None, "resample.frequency": 1.0},
            {"cleaning": None, "frequency": 1.0},
        ),
        (
            {"clean.cleaning": None, "resample.frequency": 0.5},
            {"cleaning": None, "frequency": 0.5},
        ),
    ],
)
def test_fmri_pipeline_matches_extractor(
    fmri_events: tp.Any, patch: dict[str, tp.Any], reference: dict[str, tp.Any]
) -> None:
    events = fmri_events.query('type=="Fmri"').iloc[:1]
    expected = ns.extractors.FmriExtractor(**reference)
    pipeline = fmri.FmriPipeline(pipeline=patch)
    for start in (0.0, 1.036, 5.0):
        got = pipeline(events, start=start, duration=3.0)
        ref = expected(events, start=start, duration=3.0)
        assert ref.any(), f"all-zero reference at {start=}"
        msg = f"{start=}: off-grid crop must keep the edge sample"
        assert torch.allclose(got, ref, rtol=1e-4, atol=0), msg


@pytest.mark.parametrize(
    "name,fields",
    [
        ("FmriSurface", {"mesh": "fsaverage5", "radius": 5.0}),
        ("FmriMask", {"mask": "mni152_wm", "resolution": 1}),
        ("FmriAtlas", {"atlas": "schaefer_2018", "resampling_target": "labels"}),
        ("FmriAtlas", {"atlas": "brainnetome246", "keep_all_labels": True}),
        ("FmriGlasser", {"selected_rois": ["V1"], "mode": "zero"}),
        ("FmriCifti", {"selected_rois": ["V1"]}),
        ("FmriCiftiParcelAverage", {"atlas": "schaefer400_tians3"}),
    ],
)
def test_projection_steps_forward_their_fields(
    name: str, fields: dict[str, tp.Any]
) -> None:
    step: tp.Any = ns.Step.model_validate({"name": name, **fields})
    dropped = set(type(step._projector).model_fields) - set(type(step).model_fields)
    assert not dropped, f"{name} must declare the projector fields {sorted(dropped)}"
    for field in fields:
        assert getattr(step._projector, field) == getattr(step, field), field


def test_auto_padding_runs_segment_chain(fmri_events: tp.Any) -> None:
    patch: dict[str, tp.Any] = {
        "flatten": {exca.ConfDict.ops.AFTER: "read", "name": "_FlattenRecording"},
        "pad.padding": "auto",
        "after_pad": {
            exca.ConfDict.ops.AFTER: "pad",
            "name": "_AddArray",
            "gain": 1.0,
        },
    }
    pipeline = fmri.FmriPipeline(pipeline=patch)
    events = fmri_events.query('type=="Fmri"').iloc[:1]
    with pytest.raises(RuntimeError, match="prepare"):
        pipeline(events, start=0.0, duration=10.0)
    pipeline.prepare(events)
    assert pipeline(events, start=0.0, duration=10.0).shape[0] == 20**3


def test_query_selects_space(tmp_path: Path) -> None:
    mni = test_etypes.make_fmri_event(tmp_path, space="MNI")
    fsaverage = test_etypes.make_fmri_event(tmp_path, space="fsaverage")
    patch: dict[str, tp.Any] = {"clean.cleaning": None}
    select: tp.Any = {"query": 'space == "MNI"'}
    selected = fmri.FmriPipeline(select=select, pipeline=patch)(
        [mni, fsaverage], start=0.0, duration=1.0
    )
    expected = fmri.FmriPipeline(pipeline=patch)([mni], start=0.0, duration=1.0)
    assert torch.equal(selected, expected)
    with pytest.raises(ValueError, match="multiple fMRI spaces"):
        fmri.FmriPipeline(pipeline=patch)([mni, fsaverage], start=0.0, duration=1.0)


def test_volume_pipeline_rebuilds_the_volume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    is_masked = np.zeros((4, 5, 6), dtype=bool)
    is_masked[1:-1, 1:-1, 1:-1] = True
    mask = nib.Nifti1Image(is_masked.astype(np.uint8), np.diag([2.0, 2.0, 2.0, 1.0]))
    monkeypatch.setattr(neuro.MaskProjector, "get_mask", lambda self: mask)
    event = test_etypes.make_fmri_event(tmp_path, space="toy", shape=(8, 10, 12, 20))
    patch: dict[str, tp.Any] = {
        exca.ConfDict.ops.REPLACE: True,
        "read": {"name": "FmriRead"},
        "mask": {"name": "FmriMask", "mask": "MNI152NLin6Asym"},
        "crop": {"name": "Crop"},
        "unmask": {"name": "FmriUnmask"},
    }

    volume = fmri.FmriPipeline(pipeline=patch)([event], start=0.0, duration=4.0)

    assert volume.shape == (4, 5, 6, 4)
    assert not volume[0].any(), "voxels outside the mask must be zeros"


def test_resample_antialias() -> None:
    times = np.arange(400) * 0.72
    slow, fast = (np.sin(2 * np.pi * f * times) for f in (0.05, 0.6))  # cut-off 0.4 Hz
    value = neuro.FmriTimedArray(
        data=np.stack([slow, fast]), frequency=1 / 0.72, start=0.0, header={}
    )
    plain = fmri.FmriResample(frequency=1.0)
    antialias = fmri.FmriResample(frequency=1.0, antialias=True)
    edges = slice(20, -20)  # filter transients
    out, ref = (step._run(value).data[:, edges] for step in (antialias, plain))
    np.testing.assert_allclose(out[0], ref[0], atol=0.02)
    assert np.abs(out[1]).max() < 0.01 < np.abs(ref[1]).max()
    up = value.copy(frequency=0.5, duration=None)  # upsampling: no filter
    np.testing.assert_array_equal(antialias._run(up).data, plain._run(up).data)


def test_flip_and_crop_or_pad() -> None:
    data = np.arange(4 * 5 * 6 * 2, dtype=np.float32).reshape(4, 5, 6, 2) + 1
    value = neuro.FmriTimedArray(data=data, frequency=1.0, start=0.0, header={})
    flipped = fmri.FmriFlip(axis=0)._run(value)
    widths = [(1, 1), (0, 0), (-1, 0)]
    out = fmri.FmriCropOrPad(widths=widths)._run(flipped).data
    assert out.shape == (6, 5, 5, 2)
    assert not out[0].any() and not out[-1].any(), "padding must be zeros"
    np.testing.assert_array_equal(out[1:-1], data[::-1, :, 1:])


def test_frame_standardize() -> None:
    data = np.array([[1.0, 4.0], [3.0, 4.0], [8.0, 10.0]])
    value = neuro.FmriTimedArray(data=data, frequency=1.0, start=0.0, header={})
    out = fmri.FrameStandardize(ddof=1, clip=1.0)._run(value)
    expected = [[-0.8321, -0.5774], [-0.2774, -0.5774], [1.0, 1.0]]
    np.testing.assert_allclose(out.data, expected, atol=1e-4)
