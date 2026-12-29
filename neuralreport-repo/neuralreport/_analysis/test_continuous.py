# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path
from types import SimpleNamespace

import exca
import nibabel
import numpy as np
import pandas as pd
import pytest
import soundfile  # type: ignore[import-untyped]
import torch

import neuralset as ns
from neuralreport import builders, config, router, verdict
from neuralreport._analysis import Analysis, continuous
from neuralreport._analysis.estimators import Mapper, StepwiseMapper, Trf
from neuralset.events import etypes


class SyntheticAudioFmri(ns.Study):
    def _load_timeline_events(self, timeline):
        raise AssertionError("Synthetic events only; no study I/O")


@pytest.fixture
def continuous_audio(monkeypatch):
    source = np.random.default_rng(441).normal(size=(3, 32)).astype(np.float32)
    neural = np.concatenate([np.zeros((3, 3), dtype=np.float32), source[:, :-3]], axis=1)
    rows = []
    for run in range(3):
        shared = dict(timeline=f"r{run}", subject="synthetic", start=3.0, duration=48.0)
        rows.extend(
            [
                dict(
                    **shared,
                    type="Fmri",
                    frequency=2 / 3,
                    filepath=f"/synthetic/r{run}.nii",
                    space="MNI152NLin2009cAsym",
                    preproc="fmriprep",
                ),
                dict(
                    **shared,
                    type="Audio",
                    frequency=44100.0,
                    filepath=f"/synthetic/r{run}.wav",
                    modality="heard",
                ),
            ]
        )

    def index(event):
        return int(Path(event.filepath).stem[1:])

    monkeypatch.setattr(
        etypes.Fmri,
        "read",
        lambda event: nibabel.Nifti1Image(neural[index(event)][None, :], np.eye(4)),
    )

    def audio_read(event):
        first = round(event.offset * 2 / 3)
        last = first + round(event.duration * 2 / 3)
        return torch.from_numpy(np.repeat(source[index(event), first:last], 12))[:, None]

    monkeypatch.setattr(etypes.Audio, "read", audio_read)
    monkeypatch.setattr(
        ns.extractors.MelSpectrum, "_resample_wav", lambda self, wav, *args: wav
    )
    monkeypatch.setattr(
        ns.extractors.MelSpectrum,
        "_process_windows",
        lambda self, wav: wav[None, :],
    )
    monkeypatch.setattr(
        ns.extractors.AtlasProjector,
        "apply",
        lambda self, image: image.get_fdata(dtype=np.float32),
    )
    monkeypatch.setattr(
        soundfile,
        "info",
        lambda path: SimpleNamespace(frames=48 * 44100, samplerate=44100),
    )
    monkeypatch.setattr(
        nibabel, "load", lambda path, **kwargs: SimpleNamespace(shape=(1, 32))
    )
    return ns.events.standardize_events(pd.DataFrame(rows))


def build(events, direction, **updates):
    validation = router.select(events, "SyntheticAudioFmri")
    data = validation.model_dump(exclude_unset=True)
    neuro = updates.pop("neuro", {})
    data["neuro"].update(neuro)
    data["neuro"]["cleaning"] = None
    data["extractor"]["norm_audio"] = False
    data[direction].update(updates)
    validation = config.StudyValidation.model_validate(data)
    chain = getattr(builders, f"_build_{direction}")(
        "SyntheticAudioFmri", validation, study_folder=Path("/tmp")
    )
    frame = events
    for transform in chain.steps[1:-3]:
        frame = transform.run(frame)
    return chain.steps[-3].apply(frame), chain.steps[-1].body


@pytest.mark.parametrize("direction", ["encoding", "decoding"])
def test_continuous_fmri_audio_latency(continuous_audio, direction):
    tiny, tiny_analysis = build(continuous_audio.iloc[:2], direction)
    tiny_analysis.estimator.load(tiny)
    dset, analysis = build(continuous_audio, direction)
    neuro_key = "y" if direction == "encoding" else "x"
    assert dset.extractors[neuro_key].frequency == "native"
    assert dset.extractors["x" if neuro_key == "y" else "y"].frequency == 2 / 3
    assert analysis.splitter.group == "nr_recording"
    scores = analysis.run(dset)
    curve = scores.mean(["split", "dim", "test_query"])
    assert list(curve.lag.values) == list(np.arange(0, 12.1, 1.5))
    assert float(curve.lag[curve.argmax()]) == 4.5
    assert float(curve.max()) > 0.999
    sign = 1 if direction == "encoding" else -1
    np.testing.assert_array_equal(curve.design_shift, sign * curve.lag)
    block = verdict._verdict_for_analysis(
        scores.expand_dims(subject=["synthetic"]), "corr", "fmri"
    )
    assert block["grand_peak_time"] == 4.5
    assert block["peak_in_expected_window"]
    raw_lags = [sign * 4.5, sign * 4.6, 0.0]
    explicit_dset, explicit = build(continuous_audio, direction, lags=raw_lags)
    assert explicit.estimator.lags == raw_lags
    explicit_scores = explicit.run(explicit_dset)
    assert list(explicit_scores.lag.values) == [0.0, 4.5]
    interior = continuous_audio.copy()
    mask = interior.type == "Audio"
    interior.loc[mask, "start"] += 1.5
    interior.loc[mask, "offset"] = 1.5
    interior.loc[mask, "duration"] = 45.0
    offset_dset, offset_analysis = build(interior, direction, neuro={"offset": 1.5})
    offset_curve = offset_analysis.run(offset_dset).mean(["split", "dim", "test_query"])
    assert float(offset_curve.lag[offset_curve.argmax()]) == 4.5
    assert float(offset_curve.design_shift[offset_curve.argmax()]) == sign * 3.0


def test_continuous_fmri_selected_rates_and_grids(continuous_audio, monkeypatch):
    extra = continuous_audio.query('type == "Fmri"').copy()
    extra["space"] = "other"
    extra["frequency"] = 0.5
    events = pd.concat([continuous_audio, extra], ignore_index=True)
    dset, analysis = build(events, "encoding")
    drift = continuous_audio.copy()
    drift.loc[drift.type == "Audio", "frequency"] = 44078.8
    drift_dset, drift_analysis = build(drift, "encoding")
    drift_analysis.estimator.load(drift_dset)
    generic = ns.Segmenter(
        trigger_query='type == "Audio"',
        duration=None,
        extractors={
            "x": {"name": "Pulse", "event_types": "Audio", "frequency": 2 / 3},
            "y": {"name": "Pulse", "event_types": "Audio", "frequency": 2 / 3},
            "sample_times": {"name": "SampleTimes", "frequency": 2 / 3},
        },
    ).apply(continuous_audio)
    StepwiseMapper(lags=[0]).load(generic)
    single_sample = ns.Segmenter(
        trigger_query='type == "Audio"', duration=1.5, extractors=generic.extractors
    ).apply(continuous_audio)
    for estimator in (Mapper(), Trf(tmin=0, tmax=0), StepwiseMapper(lags=[0])):
        estimator.load(single_sample)
        assert all(len(segment) == 1 for segment in estimator._loaded["segs"]["x"])
    repeated = continuous_audio.iloc[:2].copy()
    repeated.loc[repeated.type == "Fmri", "filepath"] = "synthetic-special-loader"
    with monkeypatch.context() as patch:
        reads = []

        def read_native(event):
            reads.append(event)
            return nibabel.Nifti1Image(np.zeros((1, 32), dtype=np.float32), np.eye(4))

        patch.setattr(etypes.Fmri, "read", read_native)
        continuous._FmriAudioSegmenter(
            neuro_key="y",
            trigger_query='type == "Audio"',
            duration=6,
            stride=6,
            extractors=dset.extractors,
        ).apply(repeated)
        assert len(reads) == 1
    assert dset.extractors["y"].frequency == "native"
    assert dset.extractors["x"].frequency == 2 / 3
    est = analysis.estimator
    with monkeypatch.context() as patch:
        patch.setattr(
            soundfile,
            "info",
            lambda path: SimpleNamespace(frames=47 * 44100, samplerate=44100),
        )
        with pytest.raises(ValueError, match="source sample coverage"):
            est.load(dset)
    query_events = continuous_audio.copy()
    query_events["modality"] = "heard"
    replacement = query_events.query('type == "Audio"').iloc[[0]].copy()
    replacement["start"] += 1.5
    replacement["duration"] = 3.0
    replacement["modality"] = "spoken"
    query_events = pd.concat([query_events, replacement], ignore_index=True)
    with pytest.raises(ValueError, match="selected audio trigger"):
        build(
            query_events,
            "encoding",
            extractor={"name": "MelSpectrum", "query": 'modality == "spoken"'},
        )
    original_read = etypes.Fmri.read
    with monkeypatch.context() as patch:
        patch.setattr(
            etypes.Fmri,
            "read",
            lambda event: nibabel.Nifti1Image(
                original_read(event).get_fdata(dtype=np.float32)[..., :-1], np.eye(4)
            ),
        )
        with pytest.raises(ValueError, match="sample support"):
            est.load(dset)
    for source_path in ("/synthetic/hemi-L.func.gii", "synthetic-special-loader"):
        backend = continuous_audio.copy()
        backend.loc[backend.type == "Fmri", "filepath"] = source_path
        with monkeypatch.context() as patch:
            patch.setattr(
                etypes.Fmri,
                "read",
                lambda event: nibabel.Nifti1Image(
                    np.zeros((1, 32), dtype=np.float32), np.eye(4)
                ),
            )
            backend_dset, backend_analysis = build(backend, "encoding")
            backend_analysis.estimator.load(backend_dset)
            patch.setattr(
                etypes.Fmri,
                "read",
                lambda event: nibabel.Nifti1Image(
                    np.zeros((1, 31), dtype=np.float32), np.eye(4)
                ),
            )
            with pytest.raises(ValueError, match="Native fMRI source support"):
                build(backend, "encoding")
    off_grid = continuous_audio.copy()
    off_grid.loc[off_grid.type == "Audio", "start"] += 0.2
    off_grid.loc[off_grid.type == "Audio", "duration"] -= 0.2
    shifted, _ = build(off_grid, "encoding")
    with pytest.raises(ValueError, match="sample origins"):
        est.load(shifted)
    mixed = continuous_audio.copy()
    mixed.loc[0, "frequency"] = 1.0
    # Direct native config, independent of the router's explicit mixed-rate policy
    segmenter = builders._build_encoding(
        "SyntheticAudioFmri",
        config.StudyValidation(
            event_type="Audio",
            neuro={"name": "FmriExtractor", "cleaning": None},
            extractor={"name": "MelSpectrum"},
            scoring={"name": "corr"},
            encoding=config.EncodingConfig(method="stepwise_mapper"),
        ),
        study_folder=Path("/tmp"),
    ).steps[-3]
    with pytest.raises(ValueError, match="Mixed native"):
        segmenter.apply(mixed)
    shortened = continuous_audio.copy()
    shortened.loc[shortened.type == "Audio", "duration"] = 45.0
    explicit, explicit_analysis = build(shortened, "encoding", neuro={"frequency": 1 / 3})
    explicit_analysis.estimator.load(explicit)
    assert explicit_analysis.estimator._loaded["frequency"] == 1 / 3
    assert all(len(x) == 15 for x in explicit_analysis.estimator._loaded["segs"]["x"])
    with monkeypatch.context() as patch:
        patch.setattr(
            nibabel, "load", lambda path, **kwargs: SimpleNamespace(shape=(1, 31))
        )
        with pytest.raises(ValueError, match="Native fMRI source support"):
            build(shortened, "encoding", neuro={"frequency": 1 / 3})
    with pytest.raises(ValueError, match="Audio frequency"):
        build(
            continuous_audio,
            "encoding",
            extractor={"name": "MelSpectrum", "frequency": 1.0},
        )
    for invalid in (0.0, -1.0, float("nan"), float("inf")):
        malformed = continuous_audio.copy()
        malformed.loc[0, "frequency"] = invalid
        with pytest.raises(ValueError):
            segmenter.apply(malformed)
    native_rate, samples = 1.6393, 4096
    long_events = continuous_audio.copy()
    long_events["duration"] = samples / native_rate
    long_events.loc[long_events.type == "Fmri", "frequency"] = native_rate
    with monkeypatch.context() as patch:
        patch.setattr(
            nibabel, "load", lambda path, **kwargs: SimpleNamespace(shape=(1, samples))
        )
        patch.setattr(
            etypes.Fmri,
            "read",
            lambda event: nibabel.Nifti1Image(
                np.zeros((1, samples), dtype=np.float32), np.eye(4)
            ),
        )
        patch.setattr(
            soundfile,
            "info",
            lambda path: SimpleNamespace(
                frames=round(samples / native_rate * 44100), samplerate=44100
            ),
        )
        long_dset, long_analysis = build(long_events, "encoding")
        long_analysis.estimator.load(long_dset)
        assert all(
            len(x) == samples for x in long_analysis.estimator._loaded["segs"]["x"]
        )
        long_events.loc[long_events.type == "Audio", "start"] += 0.1
        long_events.loc[long_events.type == "Audio", "duration"] -= 0.1
        misaligned, _ = build(long_events, "encoding")
        with pytest.raises(ValueError, match="sample origins"):
            long_analysis.estimator.load(misaligned)


def test_continuous_fmri_pairs_and_holdout(continuous_audio):
    dset, analysis = build(continuous_audio, "encoding", lags=[-4.5, 0.0, 4.5])
    est = analysis.estimator
    est.load(dset)
    events = dset.triggers
    train = np.array([0, 1])
    test = np.array([2])
    est.fit(train, events)
    est.score(test, events)
    aliases = events.copy()
    aliases.iloc[2, aliases.columns.get_loc("filepath")] = "/synthetic/./r0.wav"
    with pytest.raises(ValueError, match="share filepath"):
        est.score(test, aliases)
    selected_events = events.assign(keep=[True, False, True])
    selected_events.iloc[1, selected_events.columns.get_loc("nr_recording")] = (
        selected_events.iloc[2]["nr_recording"]
    )
    selected_events.iloc[1, selected_events.columns.get_loc("filepath")] = (
        selected_events.iloc[2]["filepath"]
    )
    selected = StepwiseMapper(
        response_direction=1, lags=[0], train_query="keep", test_query="keep"
    )
    selected._loaded = est._loaded
    selected.fit(train, selected_events)
    selected.score(test, selected_events)
    for key in ("nr_recording", "filepath"):
        overlap = events.copy()
        overlap.iloc[2, overlap.columns.get_loc(key)] = overlap.iloc[0][key]
        with pytest.raises(ValueError, match=f"share {key}"):
            est.score(test, overlap)
    a = np.array([1, 2, 3, 4])[:, None]
    b = np.array([10, 20, 30, 40])[:, None]
    for shift, expected in (
        (1, [1, 2, 3, 10, 20, 30]),
        (-1, [2, 3, 4, 20, 30, 40]),
        (0, [1, 2, 3, 4, 10, 20, 30, 40]),
    ):
        x, y = est._segment_pairs({"x": [a, b], "y": [a, b]}, train, shift)
        assert x[:, 0].tolist() == expected
        assert len(x) == len(y)
    with pytest.raises(ValueError, match="two paired"):
        est._segment_pairs({"x": [a], "y": [a]}, np.array([0]), 3)
    with pytest.raises(ValueError, match="no segments"):
        est._segment_pairs({"x": [a], "y": [a]}, np.array([], dtype=int), 0)


def test_continuous_fast_identity_and_fnirs_boundary():
    native = ns.Segmenter(
        trigger_query='type == "Audio"',
        duration=None,
        extractors={
            "x": {"name": "FnirsExtractor", "frequency": "native"},
            "y": {"name": "MelSpectrum", "frequency": "native"},
        },
    )
    with pytest.raises(ValueError, match="numeric sample frequencies"):
        StepwiseMapper().load(
            type("NativeDataset", (), {"extractors": native.extractors})()
        )
    fast = StepwiseMapper(
        lags=[-0.05, 0.0, 0.1],
        scoring={"name": "corr", "mean": False},
        model={"estimator": {"name": "RidgeCV", "backend": "sklearn"}},
    )
    uid = exca.ConfDict.from_model(
        Analysis(estimator=fast, splitter={"name": "Cv", "n_splits": 3}),
        uid=True,
        exclude_defaults=True,
    ).to_uid()
    assert (
        uid
        == "name=Analysis,splitter={name=Cv,n_splits=3},estimator={score_validity=1,lags=(-0.05,0,0.10),name=StepwiseMapper,segment_boundari...34-03c3b12f"
    )
    assert fast._sample_lags(100) == [(-0.05, -5), (0.0, 0), (0.1, 10)]
    slow = StepwiseMapper(response_direction=-1, lag_window=(0, 12))
    assert (
        exca.ConfDict.from_model(slow, uid=True, exclude_defaults=True).to_uid()
        != exca.ConfDict.from_model(fast, uid=True, exclude_defaults=True).to_uid()
    )
