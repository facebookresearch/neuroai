# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import pickle
import threading
import time
import typing as tp
from pathlib import Path
from types import SimpleNamespace

import mne
import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import requests
import sklearn
import sklearn.preprocessing
import torch
import yaml
from exca import ConfDict

import neuralset as ns
from neuralset import quantize
from neuralset.base import TimedArray
from neuralset.events import etypes, test_etypes
from neuralset.events.utils import extract_events
from neuralset.extractors import neuro
from neuralset.extractors.neuro import (
    BaselineMode,
    FmriTimedArray,
    MneTimedArray,
    Whitening,
    _overlap,
)


@pytest.mark.parametrize("cls", (ns.extractors.MegExtractor, ns.extractors.FmriExtractor))
def test_neuro_pkl(cls: type[ns.extractors.BaseExtractor]) -> None:
    inst = cls()
    string = pickle.dumps(inst)
    _ = pickle.loads(string)


@pytest.mark.parametrize("name", ("MegExtractor", "SpikesExtractor", "FmriExtractor"))
def test_store_dtype_uid(name: str) -> None:
    cls = getattr(ns.extractors, name)
    uid32, uid16 = cls().infra.uid(), cls(store_dtype="float16").infra.uid()
    assert "store_dtype" not in uid32, "float32 default must reuse pre-existing caches"
    assert "store_dtype" in uid16, "float16 must fork its own cache namespace"


@pytest.mark.parametrize(
    "name,study", [("MegExtractor", "Test2023Meg"), ("FmriExtractor", "Test2023Fmri")]
)
def test_store_dtype_cached_read(
    test_data_path: Path, tmp_path: Path, name: str, study: str
) -> None:
    events = ns.Study(name=study, path=test_data_path, query="timeline_index<1").run()
    cls = getattr(ns.extractors, name)
    event = extract_events(events, types=cls().event_types)[0]
    out = []
    for dtype in ("float32", "float16"):
        infra: tp.Any = {"folder": tmp_path / dtype, "cluster": None}
        extractor = cls(store_dtype=dtype, infra=infra)
        # whole recording: the float16 error is bounded relative to each channel's peak
        out.append(extractor(event, start=event.start, duration=event.duration).numpy())
        stored = next(iter(extractor.infra.cache_dict.values())).data
        cached16 = isinstance(stored, quantize.Float16StoredArray)
        assert cached16 == (dtype == "float16"), f"{dtype} cached as {stored!r}"
    assert out[1].dtype == np.float32, "float16 must be invisible downstream"
    peak = np.abs(out[0]).max()
    assert peak > 0, "test signal is empty"
    np.testing.assert_allclose(out[1], out[0], atol=peak * 1e-3)


def make_meg_event(filepath, start=0.0):
    timeline = "foo"
    if start == 0:
        timeline = 'Test2023Meg:{"subject":"0"}'
        filepath = '{"cls":"Test2023Meg","method":"_load_raw","timeline":{"subject":"0"}}'
    return dict(
        start=start,
        duration=99.99,
        timeline=timeline,
        filepath=filepath,
        type="Meg",
        subject="janedoe",
    )


def test_fmri(test_data_path: Path, tmp_path: Path) -> None:
    # load study to create nii.gz files
    infra: tp.Any = {"folder": tmp_path / "cache", "cluster": None}
    fmri_data = test_data_path / "Test2023Fmri"
    study = ns.Study(
        name="Test2023Fmri",
        path=test_data_path,
        query="timeline_index<1",
    ).run()

    timeline = 'Test2023Fmri:{"subject":"0"}'
    fp = '{"cls":"Test2023Fmri","method":"_load_raw","timeline":{"subject":"0"}}'
    event_manual = dict(
        start=0,
        duration=20.0,
        timeline=timeline,
        filepath=fp,
        type="Fmri",
        space="custom",
        subject="janedoe",
        frequency=0.5,
    )
    extractor = ns.extractors.FmriExtractor()

    event_auto = study.query('type=="Fmri"').iloc[:1]
    event: tp.Any
    for event in (event_manual, event_auto):
        data = extractor(event, start=0.0, duration=2.0).numpy()
        assert extractor.frequency == "native", "Should be unmodified"
        assert np.array_equal(data.shape, [20, 20, 20, 1])
        assert data.max() > 0

    # fsaverage
    projection: tp.Any = {
        "name": "SurfaceProjector",
        "mesh": "fsaverage5",
        "kind": "ball",
    }
    feature2 = ns.extractors.FmriExtractor(
        projection=projection,
        infra=infra,
    )
    data = feature2(event, start=0.0, duration=20).numpy()
    assert np.array_equal(data.shape, [20484, 10])
    # stds should be 0 (no data) or close to 1 (reduced):
    stds = np.unique(np.std(data, axis=1))
    np.testing.assert_array_almost_equal(stds, [0] + [0.948] * (len(stds) - 1), decimal=3)
    # check that cached value is an FmriTimedArray with projected space:
    val = next(iter(feature2.infra.cache_dict._ram_data.values()))
    assert isinstance(val, FmriTimedArray)
    assert val.header["space"] == "fsaverage5"
    assert val.header["preproc"] == "custom"
    assert "affine" not in val.header
    with pytest.raises(ValueError, match="No affine"):
        val.to_native()
    # padding
    feature3 = feature2.infra.clone_obj(padding=20500)
    t = feature3(event, start=0.0, duration=20)
    assert np.array_equal(t.shape, [20500, 10])
    feature3 = feature2.infra.clone_obj(padding="auto", allow_missing=True)
    feature3.prepare(study)
    t = feature3([], start=0.0, duration=20)
    assert np.array_equal(t.shape, [20484, 10])

    # atlas
    try:
        for name, kwargs in [
            ("difumo", {"dimension": 64}),
            ("schaefer_2018", {"n_rois": 100}),
        ]:
            projection = {
                "name": "AtlasProjector",
                "atlas": name,
                "atlas_kwargs": kwargs,
            }
            feature3 = ns.extractors.FmriExtractor(
                projection=projection,
                infra=infra,
            )
            data = feature3(event, start=0.0, duration=20).numpy()
            np.array_equal(data.shape, [64 if name == "difumo" else 100, 10])
    except (requests.exceptions.HTTPError, requests.exceptions.ConnectTimeout, OSError):
        pass  # unstable (got internal server errors)

    # MNI space
    projection = {"name": "MaskProjector", "mask": "mni152_gm", "resolution": 2}
    feature3 = ns.extractors.FmriExtractor(
        projection=projection,
    )
    data = feature3(event, start=0.0, duration=20).numpy()
    assert np.array_equal(data.shape, [204492, 10])
    # test from file
    nii = fmri_data / "sub-0.nii.gz"
    assert nii.exists()
    event["timeline"] = "foo"
    event["filepath"] = nii
    cached_extractor = ns.extractors.FmriExtractor(infra=infra)  # type: ignore
    tdata = cached_extractor(event, start=0.0, duration=2.0)
    assert tdata.shape == torch.Size([20, 20, 20, 1])
    assert tdata.max() > 0
    # cache UID must be study-relative, not an absolute path
    assert list(cached_extractor.infra.cache_dict) == [
        "Test2023Fmri/sub-0.nii.gz_0.000_20.000"
    ]
    # no-projection volumetric: header has affine, to_native works
    cached_val = next(iter(cached_extractor.infra.cache_dict._ram_data.values()))
    assert isinstance(cached_val, FmriTimedArray)
    assert "affine" in cached_val.header
    nifti = cached_val.to_native()
    assert nifti.shape == cached_val.data.shape


def test_nilearn_download_lock(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(neuro, "_nilearn_data_dir", lambda: tmp_path)
    inside = max_inside = 0
    counter = threading.Lock()
    barrier = threading.Barrier(5)

    def fetch() -> None:
        nonlocal inside, max_inside
        barrier.wait()
        with neuro._nilearn_download_lock():
            with counter:
                inside += 1
                max_inside = max(max_inside, inside)
            time.sleep(0.05)  # emulate a download
            with counter:
                inside -= 1

    threads = [threading.Thread(target=fetch) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert max_inside == 1
    lock = tmp_path / ".neuralset_fetch.lock"
    assert not lock.exists(), "lock not released"

    monkeypatch.setattr(neuro, "_DOWNLOAD_LOCK_STALE_S", 0.0)
    lock.write_bytes(b"crashed holder")
    start = time.monotonic()
    with neuro._nilearn_download_lock():
        pass
    assert time.monotonic() - start < 5.0, "stale lock waited on"

    blocker = tmp_path / "file"
    blocker.touch()
    monkeypatch.setattr(neuro, "_nilearn_data_dir", lambda: blocker / "nilearn")
    with neuro._nilearn_download_lock():  # no data dir: no lock, no error
        pass


def test_mask_projector_unmask(monkeypatch: pytest.MonkeyPatch) -> None:
    is_masked = np.zeros((4, 5, 6), dtype=bool)
    is_masked[1:-1, 1:-1, 1:-1] = True
    mask = nib.Nifti1Image(is_masked.astype(np.uint8), np.diag([2.0, 2.0, 2.0, 1.0]))
    monkeypatch.setattr(ns.extractors.MaskProjector, "get_mask", lambda self: mask)
    data = np.random.default_rng(0).random((*is_masked.shape, 3), dtype=np.float32)
    projector = ns.extractors.MaskProjector()

    volume = projector.unmask(
        projector.apply(nib.Nifti1Image(data, mask.affine)), fill=-1.0
    )

    np.testing.assert_allclose(
        volume, np.where(is_masked[..., None], data, -1.0), atol=1e-5
    )


@pytest.mark.parametrize("kind", ["Fmri", "Meg"])
def test_extractor_cached_start(test_data_path: Path, tmp_path: Path, kind: str) -> None:
    infra: tp.Any = {"folder": tmp_path / "cache", "cluster": None}
    study = ns.Study(
        name=f"Test2023{kind}",
        path=test_data_path,
        query="timeline_index<1",
    ).run()
    event = study.query(f'type=="{kind}"').iloc[:1]
    start, duration = event["start"].item(), event["duration"].item()
    extractor = getattr(ns.extractors, f"{kind}Extractor")(infra=infra)
    # same path/offset/duration => shared cache uid; only the timeline start differs
    first = extractor(event, start=start, duration=duration).numpy()
    moved = event.assign(start=start + 100)
    shifted = extractor(moved, start=start + 100, duration=duration).numpy()
    assert shifted.max() > 0, "second event inherited the first's cached start"
    np.testing.assert_array_equal(first, shifted)


@pytest.mark.parametrize("frequency", [0.25, 0.33, 0.5, 1.0, 1.33, 10.01])
def test_fmri_resample(test_data_path: Path, frequency: float) -> None:
    study = ns.Study(
        name="Test2023Fmri",
        path=test_data_path,
        query="timeline_index<1",
    ).run()
    event = study.query('type=="Fmri"').iloc[:1]
    orig_frequency = event.frequency.item()

    duration = 20.0

    # No resampling
    extractor = ns.extractors.FmriExtractor(frequency="native")
    data = extractor(event, start=0.0, duration=duration).numpy()
    assert extractor.frequency == "native"
    assert data.shape[3] == int(duration * orig_frequency)

    # With resampling
    resamp_extractor = ns.extractors.FmriExtractor(frequency=frequency)
    resamp_data = resamp_extractor(event, start=0.0, duration=duration).numpy()
    assert resamp_extractor.frequency == frequency
    assert resamp_data.shape[:3] == data.shape[:3]
    assert resamp_data.shape[3] == np.round(duration * frequency)

    # Check no NaN values appear (test for right=np.nan bug)
    assert not np.isnan(resamp_data).any(), f"Found NaN values with frequency={frequency}"


def test_meg(test_data_path: Path, tmp_path: Path) -> None:
    cache_path = tmp_path / "cache"
    meg_data = test_data_path / "Test2023Meg"
    # test from study
    extractor = ns.extractors.MegExtractor(filter=(100, None))
    v = extractor.infra.version
    assert v == "1"
    uid = f"neuralset.extractors.neuro.MegExtractor._get_data,{v}/"
    uid += "filter=(100,None),name=MegExtractor-cea250f4"
    assert extractor.infra.uid() == uid
    assert extractor.frequency == "native"
    study = ns.Study(
        name="Test2023Meg",
        path=test_data_path,
        query="timeline_index<1",
    ).run()

    # check caching infra
    infra: tp.Any = {"folder": cache_path}
    extractor = ns.extractors.MegExtractor(frequency=100, infra=infra)  # type: ignore
    meg_event = study.query('type=="Meg"').iloc[:1]
    extractor.prepare(meg_event)
    infra["mode"] = "read-only"
    post_param: tp.Any
    for post_param in [{"baseline": (0, 0.2), "scale_factor": 2}]:
        ext = ns.extractors.MegExtractor(frequency=100, **post_param, infra=infra)
        out = ext(meg_event, start=0.0, duration=1.0)  # should be loaded from cache
        assert out.shape == (19, 100)
    # check missing
    infra.pop("mode")
    extractor = ns.extractors.MegExtractor(allow_missing=True, frequency=100, infra=infra)
    extractor.prepare(study)
    assert extractor._missing_default is not None
    assert extractor._missing_default.shape == (19,)
    empty = extractor([], start=0.0, duration=1.0)
    assert empty.shape == out.shape
    extractor = ns.extractors.MegExtractor(infra=infra, frequency=50.0)  # type: ignore
    extractor.prepare(study)

    # test from file (.fif generated by Test2023Meg)
    fif = meg_data / "sub-0-raw.fif"

    extractor = ns.extractors.MegExtractor()
    event = make_meg_event(fif, 0.0)
    data = extractor(event, start=0.0, duration=1.0)
    assert extractor._effective_frequency is not None
    assert extractor._effective_frequency == 100.0
    assert extractor.frequency == "native"
    assert np.array_equal(data.shape, [19, 100])
    assert data.max() > 0.0

    # meg start > 0
    data = extractor(make_meg_event(fif, start=0.5), start=0.0, duration=1.0)
    assert not any(data[:, 0])
    assert data[:, -1].max() > 0

    # meg start < 0
    data = extractor(events=make_meg_event(fif, start=-1.0), start=0.0, duration=1.0)
    assert data.min() == 1

    # meg start < segment start
    data = extractor(events=make_meg_event(fif, start=0.0), start=0.5, duration=1.0)
    assert data.min() == 0.5
    assert data.max() == 1.49

    # meg ends before end of segment
    event = make_meg_event(fif)
    data = extractor(events=event, start=event["duration"] - 0.5, duration=1.0)
    assert not any(data[:, -1])
    assert data[:, 0].max() > 0

    # decim
    extractor = ns.extractors.MegExtractor(frequency=50.0)  # raw dependent
    data = extractor(make_meg_event(fif, start=0.5), start=0.0, duration=1.0)
    assert np.array_equal(data.shape, [19, 50])
    assert not any(data[:, 0])
    assert data[:, -1].max() > 0

    # meg channels vary
    extractor = ns.extractors.MegExtractor(frequency=100.0)
    study = ns.Study(
        name="Test2023Meg",
        path=test_data_path,
        query="timeline_index<2",
    ).run()
    extractor.prepare(study)
    images = study.query('type=="Image"')
    # select the first image of 2 different recordings
    sel = [d.index[0] for tl, d in images.groupby("timeline")]
    dset = ns.segments.list_segments(
        study, triggers=pd.Series(study.index.isin(sel)), start=0.0, duration=1.0
    )
    data_list = [extractor(**seg._to_extractor()) for seg in dset]
    assert np.shape(data_list) == (2, len(extractor._channels), 100)

    # test from file (.fif generated by Test2023Meg)
    assert fif.exists()
    events = pd.DataFrame(
        [
            dict(
                type="Meg",
                start=0.0,
                duration=100,
                filepath=fif,
                timeline="fo",
                subject="someonelse",
            ),
        ]
    )
    extractor = ns.extractors.neuro.MegExtractor(frequency=100.0)
    data = extractor(events, start=10.0, duration=1.0)
    assert data.shape == torch.Size([19, 100])
    assert data.max() > 0


@pytest.mark.parametrize(
    "l_freq,h_freq",
    [
        (None, None),
        (0.1, None),
        (None, 20.0),
        (0.1, 20.0),
        (1.0, 101.0),
    ],
)
def test_meg_filter(
    caplog, test_data_path: Path, l_freq: float | None, h_freq: float | None
) -> None:
    ns.Study(
        name="Test2023Meg",
        path=test_data_path,
        query="timeline_index<1",
    ).run()
    fif = test_data_path / "Test2023Meg" / "sub-0-raw.fif"

    event = etypes.Meg.from_dict(make_meg_event(fif, 0.0))
    frequency = 100.0
    extractor = ns.extractors.MegExtractor(frequency=frequency, filter=(l_freq, h_freq))
    with caplog.at_level("WARNING"):
        ta = next(iter(extractor._get_data([event])))

    assert isinstance(ta, TimedArray)
    assert ta.frequency == frequency
    assert ta.header is not None
    assert ta.header["highpass"] == (0.0 if l_freq is None else l_freq)
    if h_freq is None:
        assert ta.header["lowpass"] == frequency / 2
    elif h_freq >= frequency / 2:
        assert (
            "Lowpass filter cutoff frequency is higher than or equal to the Nyquist frequency."
            in caplog.text
        )
        assert ta.header["lowpass"] == frequency / 2
    else:
        assert ta.header["lowpass"] == h_freq


@pytest.mark.parametrize(
    "notch_filter,expected",
    [
        [10.0, "[10.0, 20.0, 30.0, 40.0]"],
        [40.0, "[40.0]"],
        [[40.0, 45.0], "[40.0, 45.0]"],
        [100.0, "Not applying notch filter as no valid frequencies were found."],
        [None, None],
    ],
)
def test_meg_notch_filter(
    caplog,
    test_data_path: Path,
    notch_filter: float | list[float] | None,
    expected: str | None,
) -> None:
    ns.Study(
        name="Test2023Meg",
        path=test_data_path,
        query="timeline_index<1",
    ).run()
    fif = test_data_path / "Test2023Meg" / "sub-0-raw.fif"

    event = etypes.Meg.from_dict(make_meg_event(fif, 0.0))
    extractor = ns.extractors.MegExtractor(notch_filter=notch_filter)
    with caplog.at_level("INFO"):
        next(iter(extractor._get_data([event])))

    if expected is not None:
        assert expected in caplog.text


def test_ecg_extractor_reads_and_filters_lead_in_eeg_recording(tmp_path: Path) -> None:
    sfreq = 200.0
    times = np.arange(0, 10, 1 / sfreq)
    drift = 1e-3 * np.sin(2 * np.pi * 0.1 * times)  # 0.1 Hz, killed by a 0.5 Hz highpass
    info = mne.create_info(
        ["Fz", "Cz", "Erbs"], sfreq=sfreq, ch_types=["eeg", "eeg", "ecg"]
    )
    fif = tmp_path / "mixed-raw.fif"
    eeg = np.full_like(drift, 1e-4)
    mne.io.RawArray(np.vstack([eeg, eeg, drift]), info).save(fif)

    event = etypes.Eeg.from_dict(
        dict(
            start=0.0,
            duration=9.0,
            timeline="foo",
            filepath=str(fif),
            type="Eeg",
            subject="janedoe",
        )
    )

    def extract(filter_: tuple[float, float] | None) -> MneTimedArray:
        extractor = ns.extractors.EcgExtractor(filter=filter_, scaler=None)
        return next(iter(extractor._get_data([event])))

    unfiltered = extract(None)
    filtered = extract((0.5, 40.0))

    assert filtered.ch_names == ["Erbs"], (
        "must keep the ecg lead and drop the eeg channels"
    )
    assert filtered.data.std() < 0.1 * unfiltered.data.std(), (
        "ecg is outside MNE's 'data' picks, so an implicit pick leaves the drift in"
    )


def test_emg_extractor_takes_the_envelope_of_emg_channels(tmp_path: Path) -> None:
    sfreq = 1000.0
    times = np.arange(0, 4, 1 / sfreq)
    burst = (times >= 2.0) * 1e-3 * np.sin(2 * np.pi * 100.0 * times)
    info = mne.create_info(["deltoid"], sfreq=sfreq, ch_types="emg")
    fif = tmp_path / "emg-raw.fif"
    mne.io.RawArray(burst[None], info).save(fif)
    event = etypes.Emg.from_dict(
        dict(
            start=0.0,
            duration=4.0,
            timeline="foo",
            filepath=str(fif),
            type="Emg",
            subject="janedoe",
        )
    )
    extractor = ns.extractors.EmgExtractor(apply_hilbert=True, scaler=None)
    envelope = next(iter(extractor._get_data([event]))).data[0]
    # emg is outside MNE's 'data' picks, which apply_hilbert defaults to
    assert envelope.min() >= 0.0
    assert envelope[2500:3500].mean() == pytest.approx(1e-3, rel=0.05)
    assert envelope[500:1500].max() < 1e-5


@pytest.mark.parametrize(
    "filtr,culprits,expected",
    [
        ((0.1, 40.0), "highpass", (0.0, 40.0)),
        ((10.0, 99.8), "lowpass", (10.0, 100.0)),
        ((0.1, 99.8), "highpass.*, lowpass", (0.0, 100.0)),
    ],
)
def test_eeg_filter_longer_than_recording(
    tmp_path: Path,
    filtr: tuple[float, float],
    culprits: str,
    expected: tuple[float, float],
) -> None:
    sfreq = 200.0
    info = mne.create_info(["Fz", "Cz"], sfreq=sfreq, ch_types="eeg")
    fif = tmp_path / "short-raw.fif"
    raws = [mne.io.RawArray(np.zeros((2, int(d * sfreq))), info) for d in (5, 1)]
    mne.concatenate_raws(raws).save(fif)  # EDGE annotation: 5 s + 1 s segments

    event = etypes.Eeg.from_dict(
        dict(
            start=0.0,
            duration=6.0,
            timeline="foo",
            filepath=str(fif),
            type="Eeg",
            subject="janedoe",
        )
    )

    extractor = ns.extractors.EegExtractor(filter=filtr)
    with pytest.raises(ValueError, match=f"{culprits} .*longer than the 5.0 s"):
        next(iter(extractor._get_data([event])))

    extractor = ns.extractors.EegExtractor(filter=filtr, on_filter_too_long="drop")
    ta = next(iter(extractor._get_data([event])))
    assert (ta.header["highpass"], ta.header["lowpass"]) == expected


@pytest.mark.parametrize(
    "start,tmin,tmax",
    [
        [1.0, -0.2, -0.1],
        [2.0, 0.0, 0.3],
        [3.0, -0.1, 0.1],
        [4.0, -0.5, 2.0],
        [5.0, 0.1, 3.0],
        [6.0, 0.0, 4.0],
    ],
)
def test_meg_baseline(
    start: float, tmin: float, tmax: float, test_data_path: Path
) -> None:
    ns.Study(
        name="Test2023Meg",
        path=test_data_path,
        query="timeline_index<1",
    ).run()
    fif = test_data_path / "Test2023Meg" / "sub-0-raw.fif"

    sfreq = 100.0
    event_start = 0.0
    duration = 1.0
    event = make_meg_event(fif, start=event_start)

    # Extract window without baseline normalization
    extractor = ns.extractors.MegExtractor(frequency=sfreq, baseline=None)
    no_bl_data = extractor(event, start=start, duration=duration)

    # Extract baseline only
    extractor = ns.extractors.MegExtractor(frequency=sfreq, baseline=None)
    bl_data = extractor(event, start=start + tmin, duration=tmax - tmin)

    # Extract window with baseline normalization
    extractor = ns.extractors.MegExtractor(frequency=sfreq, baseline=(tmin, tmax))
    bl_norm_data = extractor(event, start=start, duration=duration)

    # Extract larger window without baseline normalization
    extractor = ns.extractors.MegExtractor(frequency=sfreq, baseline=None)
    no_bl_full_data = extractor(
        event, start=start + tmin, duration=max(duration, tmax) - tmin
    )

    # Ensure everything matches
    assert no_bl_data.shape == bl_norm_data.shape
    bl_len = int(sfreq * (tmax - tmin))
    assert bl_data.shape[1] == bl_len
    assert torch.allclose(bl_data, no_bl_full_data[:, :bl_len])
    bl_norm_data2 = no_bl_data - bl_data.mean(dim=1, keepdim=True)
    np.testing.assert_almost_equal(bl_norm_data.numpy(), bl_norm_data2.numpy(), decimal=6)


@pytest.mark.parametrize(
    "mode",
    ["mean", "ratio", "logratio", "percent", "zscore", "zlogratio"],
)
def test_ieeg_baseline_mode_matches_mne(mode: BaselineMode, test_data_path: Path) -> None:
    events = ns.Study(name="Test2025Ieeg", path=test_data_path).run()
    event = ns.events.Event.from_dict(events.loc[events.type == "Ieeg"].iloc[0])

    sfreq = 100.0
    start = 2.0
    duration = 1.0
    baseline = (-0.2, 0.0)
    high_gamma: dict[str, tp.Any] = dict(
        frequency=sfreq, filter=(70.0, 150.0), apply_hilbert=True
    )

    # Extract extended window (includes baseline period) without normalization
    full_start = start + baseline[0]
    full_duration = duration - baseline[0]
    extractor = ns.extractors.IeegExtractor(**high_gamma)
    full_data = extractor(event, start=full_start, duration=full_duration).numpy()

    # Compute expected using MNE rescale, then crop to the target window
    n_full = full_data.shape[-1]
    times = baseline[0] + (np.arange(n_full, dtype=float) + 0.5) / sfreq
    rescaled = mne.baseline.rescale(
        full_data, times, baseline, mode=mode, copy=True, verbose=False
    )
    n_bl_samples = round(-baseline[0] * sfreq)
    expected = rescaled[:, n_bl_samples:]

    # Extract with baseline normalization
    extractor = ns.extractors.IeegExtractor(
        **high_gamma, baseline=baseline, baseline_mode=mode
    )
    actual = extractor(event, start=start, duration=duration).numpy()

    atol = 1e-6 * np.nanmax(np.abs(expected))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=atol)


def test_ieeg_baseline_mode_repeatable(test_data_path: Path) -> None:
    events = ns.Study(name="Test2025Ieeg", path=test_data_path).run()
    event = ns.events.Event.from_dict(events.loc[events.type == "Ieeg"].iloc[0])
    extractor = ns.extractors.IeegExtractor(
        frequency=100.0, baseline=(-0.2, 0.0), baseline_mode="percent"
    )
    first = extractor(event, start=2.0, duration=1.0)
    second = extractor(event, start=2.0, duration=1.0)
    assert torch.equal(first, second), "rescaling must not modify the RAM cache"


def test_ieeg_baseline_single_sample(test_data_path: Path) -> None:
    events = ns.Study(name="Test2025Ieeg", path=test_data_path).run()
    event = ns.events.Event.from_dict(events.loc[events.type == "Ieeg"].iloc[0])
    raw = ns.extractors.IeegExtractor(frequency=100.0)(event, start=2.0, duration=1.0)
    extractor = ns.extractors.IeegExtractor(frequency=100.0, baseline=(0.0, 0.001))
    out = extractor(event, start=2.0, duration=1.0)
    torch.testing.assert_close(out, raw - raw[:, :1])


def test_ieeg_baseline_mode_invalid() -> None:
    with pytest.raises(ValueError, match="baseline_mode"):
        ns.extractors.IeegExtractor(baseline_mode="median")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "offset,minmax",
    [
        (0, (0.5, 1.49)),
        (0.2, (0.7, 1.69)),
    ],
)
def test_meg_offset(
    offset: float, minmax: tuple[float, float], test_data_path: Path
) -> None:
    ns.Study(
        name="Test2023Meg",
        path=test_data_path,
        query="timeline_index<1",
    ).run()
    fif = test_data_path / "Test2023Meg" / "sub-0-raw.fif"
    event = make_meg_event(fif, start=0)
    # Extract window without baseline normalization
    extractor = ns.extractors.MegExtractor(frequency=100, baseline=None, offset=offset)
    data = extractor(event, start=0.5, duration=1.0).numpy()
    drange = [float(f(data[:])) for f in [np.min, np.max]]
    np.testing.assert_almost_equal(drange, minmax)


def test_fnirs(test_data_path: Path) -> None:
    ns.Study(
        name="Test2024Fnirs",
        path=test_data_path,
        query="timeline_index<1",
    ).run()

    sfreq = 10.0
    start = 0.0
    duration = 5.0

    timeline = 'Test2024Fnirs:{"subject":"0"}'
    filepath = '{"cls":"Test2024Fnirs","method":"_load_raw","timeline":{"subject":"0"}}'
    event = dict(
        start=start,
        duration=99.99,
        timeline=timeline,
        filepath=filepath,
        type="Fnirs",
        subject="janedoe",
    )

    # Extract window without baseline normalization
    extractor = ns.extractors.FnirsExtractor(frequency=sfreq, baseline=None)
    data = extractor(event, start=start, duration=duration)
    assert data.shape == (32, sfreq * duration)

    # Extract window with different preprocessing steps
    # XXX Uncomment preprocessing steps that require montage information (would need to update the
    # Test2024Fnirs class to also contain montage information)
    tmin, tmax = 0.0, 1.0
    extractor = ns.extractors.FnirsExtractor(
        frequency=sfreq,
        baseline=(tmin, tmax),
        # distance_threshold=10,
        # compute_optical_density=True,
        # scalp_coupling_index_threshold=0.0,
        # apply_tddr=True,
        # compute_heamo_response=True,
        # partial_pathlength_factor=0.1,
        # enhance_negative_correlation=True,
        filter=(0.05, 2.5),  # 0.01 Hz highpass: 330 s FIR > the 100 s recording
    )
    preproc_data = extractor(event, start=start, duration=duration)
    assert preproc_data.shape == (32, sfreq * duration)


def test_cache(test_data_path: Path, tmp_path: Path) -> None:
    # FIXME the CACHE logic will fails if there are multiple recordings
    # (meg, fmri) within the same timeline.

    fmri: dict[str, tp.Any] = dict(
        device="Fmri",
        study="Test2023Fmri",
        stim="Word",
        extractor=ns.extractors.FmriExtractor,
        duration=2.0,
        shape=(20, 20, 20, 1),
        file=test_data_path / "Test2023Fmri" / "sub-0.nii.gz",
        subject="someone",
    )

    meg: dict[str, tp.Any] = dict(
        device="Meg",
        study="Test2023Meg",
        stim="Image",
        extractor=ns.extractors.MegExtractor,
        duration=0.5,
        shape=(19, 50),
        file=test_data_path / "Test2023Meg" / "sub-0-raw.fif",
        subject="someone",
    )

    for cond in (meg, fmri):
        study = str(cond["study"])
        events = ns.Study(name=study, path=test_data_path).run()
        sel = events.type == cond["stim"]
        dset = ns.segments.list_segments(
            events, triggers=sel, start=0.0, duration=cond["duration"]
        )
        segment = dset[0]

        for cache in (None, tmp_path / "cache"):
            # 30 Hz, not 20: at 100 Hz a 20 Hz lowpass needs 67 samples > the 50 cached
            for filtr in (None, (None, 30.0)):
                kwargs: tp.Any = dict(cache=cache, filter=filtr)
                # TODO, clean up when FMRI is dealt with
                kwargs.pop("cache")  # for now, now cache in FMRI
                if "Fmri" in study:
                    kwargs.pop("filter")
                if cond is meg:
                    kwargs["infra"] = {"folder": cache}

                extractor = cond["extractor"](**kwargs)
                data = extractor(segment.events, segment.start, segment.duration)
                assert np.array_equal(data.shape, cond["shape"])
                assert data.max() > 0

        # no cache, no reader needed
        file = cond["file"]
        assert file.exists()
        event = dict(
            type=cond["device"],
            start=0.0,
            duration=cond["duration"],
            filepath=file,
            timeline="fo",
            subject="someone",
        )
        if cond["device"] == "Fmri":
            event.update(duration=20, frequency=0.5, space="custom")
        events = pd.DataFrame(
            [
                dict(type="Word", start=10.0, duration=0.5, text="Hello", timeline="fo"),
                event,
            ]
        )
        extractor = ns.extractors.base.Pulse(
            aggregation="sum", event_types=cond["device"]
        )
        data = extractor(events, start=10.0, duration=cond["duration"])
        assert np.array_equal(data.shape, [1])

        # no cache, but reader
        for cache in (None, tmp_path / "cache"):
            for filtr in (None, (None, 30.0)):
                kwargs = dict(cache=cache, filter=filtr)
                kwargs.pop("cache")  # TODO add fmri cache?
                if "Fmri" in cond["study"]:
                    kwargs.pop("filter")
                if cond is meg:
                    kwargs["infra"] = {"folder": cache}

                extractor = cond["extractor"](**kwargs)
                data = extractor(events, start=0.0, duration=cond["duration"])
                assert np.array_equal(data.shape, cond["shape"])
                assert data.max() > 0


def test_meg_feature_cache(test_data_path: Path, tmp_path: Path) -> None:
    events = ns.Study(name="Test2023Meg", path=test_data_path).run()
    cache = tmp_path / "cache"
    extractor = ns.extractors.MegExtractor(
        frequency=100.0,
        filter=(None, 20.0),
        infra={"folder": cache},  # type: ignore
    )
    dset = ns.segments.list_segments(
        events, triggers=events.type == "Image", start=0.0, duration=5
    )
    _ = extractor(dset[0].events, start=dset[0].start, duration=dset[0].duration)
    v = extractor.infra.version
    assert v == "1"
    path = cache / f"neuralset.extractors.neuro.MegExtractor._get_data,{v}"
    path = path / "frequency=100,filter=(None,20),name=MegExtractor-9a73a136"
    assert path.exists(), f"Path does not exist, got: {list(path.parent.iterdir())}"
    ta = next(extractor.infra.cache_dict.values())  # type: ignore
    assert isinstance(ta, TimedArray)
    assert ta.header is not None
    assert "ch_names" in ta.header


def test_eeg_feature_cache(test_data_path: Path, tmp_path: Path) -> None:
    events = ns.Study(name="Test2024Eeg", path=test_data_path).run()
    cache = tmp_path / "cache"
    extractor = ns.extractors.EegExtractor(
        frequency=100.0,
        filter=(None, 20.0),
        infra={"folder": cache},  # type: ignore
    )
    events_ = extract_events(events, types=extractor.event_types)
    ta = next(iter(extractor._get_data(events_)))  # type: ignore
    assert isinstance(ta, TimedArray)
    assert ta.header is not None
    assert "ch_names" in ta.header


def test_base_meg(tmp_path: Path) -> None:
    extractor = ns.extractors.MegExtractor(
        frequency=100.0,
        filter=(None, 20.0),
        infra={"folder": tmp_path},  # type: ignore
    )
    assert isinstance(extractor, ns.extractors.MegExtractor)
    # check uids
    extractor_keys = set(ConfDict.from_model(extractor, uid=True).keys())

    assert extractor_keys == {
        "name",
        "allow_missing",
        "filter",
        "drop_bads",
        "picks",
        "baseline",
        "baseline_mode",
        "frequency",
        "apply_proj",
        "offset",
        "scaler",
        "aggregation",
        "batch_transform",
        "clamp",
        "channel_order",
        "apply_hilbert",
        "notch_filter",
        "on_filter_too_long",
        "event_types",
        "scale_factor",
        "reference",
        "infra",  # for version
        "fill_non_finite",
        "store_dtype",
        "apply_sss",
        "compensation_grade",
        "whitening",
    }


@pytest.mark.parametrize("apply_proj", (True, False))
def test_epoch_correct(apply_proj: bool) -> None:
    # download the first time
    events = ns.Study(name="Mne2013Sample", path=ns.CACHE_FOLDER).run()
    NUM = 12

    # Define segments
    segments = ns.segments.list_segments(
        events, triggers=events.type == "Stimulus", start=0.0, duration=1.0
    )
    segments = segments[:NUM]
    dset = ns.SegmentDataset(
        {"Meg": ns.extractors.MegExtractor(apply_proj=apply_proj)},
        segments,
    )

    start = time.time()
    dloader = torch.utils.data.DataLoader(
        dset,
        collate_fn=dset.collate_fn,
        batch_size=len(dset),
    )
    batch = next(iter(dloader))
    timing = {"dataloader": time.time() - start}

    # Fast Mne reader
    start = time.time()
    meg_event = events.loc[events.type == "Meg"].iloc[0]
    stims = events.loc[events.type == "Stimulus"]
    stims = stims.iloc[:NUM, :]
    raw = etypes.Meg.from_dict(meg_event).read()
    mne_events = np.ones((len(stims), 3), dtype=int)
    # print([s["start"] * raw.info["sfreq"] for s in segments])
    mne_events[:, 0] = stims.start * raw.info["sfreq"]
    raw = raw.pick(("meg",))
    epochs = mne.Epochs(
        raw, mne_events, tmin=0.0, tmax=1.0, baseline=None, proj=apply_proj
    )
    data = epochs.get_data()
    timing["epochs"] = time.time() - start

    # check for speed and correctness
    ratio = timing["dataloader"] / timing["epochs"]
    assert ratio < 15, f"dataloader is too slow {timing}"
    meg = batch.data["Meg"].cpu().numpy()
    # np.testing.assert_almost_equal(meg * 10**12, data[:, :, :-1] * 10**12, decimal=3)
    np.testing.assert_almost_equal(meg / data[:, :, :-1], np.ones(meg.shape), decimal=3)


@pytest.mark.parametrize("duration,stop", ((0.001, 0), (0.01, 1)))
def test_meg_whitening_short_duration(duration: float, stop: int) -> None:
    raw = mne.io.RawArray(
        np.ones((2, 10)), mne.create_info(["MEG 0111", "MEG 0121"], 100.0, "mag")
    )
    event = tp.cast(etypes.MneRaw, SimpleNamespace(frequency=100.0))
    extractor = ns.extractors.MegExtractor(whitening=Whitening(duration=duration))
    with pytest.raises(
        ValueError,
        match=f"whitening.duration={duration}s gives {stop} samples at 100.0 Hz; need at least 2",
    ):
        extractor._preprocess_raw(raw, event)


@pytest.mark.parametrize("duration,stop", (("all", 1000), (5.0, 500)))
def test_meg_whitening(duration: tp.Literal["all"] | float, stop: int) -> None:
    rng = np.random.default_rng(0)
    data = rng.normal(size=(4, 1000)) + 3 * rng.normal(size=(1, 1000))  # a shared field
    names = [f"MEG 01{k}1" for k in range(1, 5)]
    raw = mne.io.RawArray(data, mne.create_info(names, 100.0, "mag"))
    event = tp.cast(etypes.MneRaw, SimpleNamespace(frequency=100.0))
    whitening = Whitening(shrinkage=1e-6, duration=duration)
    extractor = ns.extractors.MegExtractor(whitening=whitening)
    out = extractor._preprocess_raw(raw, event).data
    np.testing.assert_allclose(np.cov(out[:, :stop]), np.eye(4), atol=1e-4)


def test_proj_before_scaling() -> None:
    names = ["MEG 0111", "MEG 0121"]
    # sensors of different sizes, so that scaling before projecting changes the result
    data = np.random.default_rng(0).normal(size=(2, 100)) * [[1.0], [5.0]]
    raw = mne.io.RawArray(data, mne.create_info(names, sfreq=100.0, ch_types="mag"))
    proj = dict(nrow=1, ncol=2, row_names=None, col_names=names, data=np.ones((1, 2)))
    raw.add_proj(mne.Projection(data=proj))  # removes the signal common to both sensors
    projected = raw.copy().apply_proj().get_data()
    expected = sklearn.preprocessing.StandardScaler().fit_transform(projected.T).T
    extractor = ns.extractors.MegExtractor(apply_proj=True, scaler="StandardScaler")
    fake_event = SimpleNamespace(frequency=100.0)
    out = extractor._preprocess_raw(raw, fake_event).data  # type: ignore[arg-type]
    np.testing.assert_allclose(out, expected, atol=1e-6)


@pytest.mark.parametrize("n_spatial_dims", [3])
@pytest.mark.parametrize("normalize", ["min_max", "center_and_scale", None])
@pytest.mark.parametrize(
    "factor",
    [
        1.0,
        10.0,
    ],
)
def test_channel_positions_meg(
    test_data_path: Path, n_spatial_dims, normalize: tp.Any, factor: float
) -> None:
    # Create and prepare Meg extractors
    meg = ns.extractors.MegExtractor(offset=1, picks="all")
    events = ns.Study(
        name="Test2023Meg",
        path=test_data_path,
        query="timeline_index<1",
    ).run()
    meg.prepare(events)

    # Define and prepare channel positions extractor
    invalid_value = ns.extractors.ChannelPositions.INVALID_VALUE
    ch_pos = ns.extractors.ChannelPositions(
        neuro=meg,
        layout_or_montage_name=None,
        n_spatial_dims=n_spatial_dims,
        normalize=normalize,
    )
    ch_pos.prepare(events)

    event = ns.events.Event.from_dict(events[events.type == "Meg"].iloc[0])
    assert isinstance(event, etypes.Meg)
    ta = next(meg._get_data([event]))
    assert ta.header is not None
    ch_names = ta.header["ch_names"].split(",")
    positions = ch_pos(event, start=0.0, duration=1.0)
    assert positions.shape == (len(ch_names), n_spatial_dims)
    assert (positions[ch_names.index("INVALID_CHANNEL")] == invalid_value).all()


@pytest.mark.parametrize("n_spatial_dims", [2, 3])
@pytest.mark.parametrize("normalize", ["min_max", "center_and_scale", None])
def test_channel_positions_eeg(test_data_path: Path, n_spatial_dims, normalize) -> None:
    eeg = ns.extractors.EegExtractor()
    events = ns.Study(
        name="Test2024Eeg",
        path=test_data_path,
        query="timeline_index<1",
    ).run()
    eeg.prepare(events)

    # Define and prepare channel positions extractor
    invalid_value = ns.extractors.ChannelPositions.INVALID_VALUE
    ch_pos = ns.extractors.ChannelPositions(
        neuro=eeg,
        event_types="Eeg",
        layout_or_montage_name="EEG1005" if n_spatial_dims == 2 else None,
        n_spatial_dims=n_spatial_dims,
        normalize=normalize,
    )
    ch_pos.prepare(events)

    event = ns.events.Event.from_dict(events[events.type == "Eeg"].iloc[0])
    assert isinstance(event, etypes.Eeg)
    ta = next(eeg._get_data([event]))
    assert ta.header is not None
    ch_names = ta.header["ch_names"].split(",")
    positions = ch_pos(event, start=0.0, duration=1.0)
    assert positions.shape == (len(ch_names), n_spatial_dims)
    assert (positions[ch_names.index("INVALID_CHANNEL")] == invalid_value).all()


def test_channel_positions_wrong_event_type(test_data_path: Path) -> None:
    eeg = ns.extractors.EegExtractor()
    events = ns.Study(
        name="Test2024Eeg",
        path=test_data_path,
        query="timeline_index<1",
    ).run()
    eeg.prepare(events)

    with pytest.raises(
        ValueError, match="event_types=Meg must match neuro.event_types=Eeg"
    ):
        ns.extractors.ChannelPositions(neuro=eeg, event_types="Meg")


def test_channel_positions_build() -> None:
    eeg = ns.extractors.EegExtractor()
    original_ch_pos = ns.extractors.ChannelPositions(
        neuro=eeg,
        layout_or_montage_name="EEG1005",
    )
    ch_pos_config = ns.extractors.ChannelPositions(
        layout_or_montage_name="EEG1005",
    )
    ch_pos = ch_pos_config.build(eeg)
    assert ch_pos.model_dump() == original_ch_pos.model_dump()


def test_channel_positions_original_order_across_channel_sets() -> None:
    first_ch_names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4"]
    second_ch_names = ["P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8"]
    eeg = ns.extractors.EegExtractor(channel_order="original")
    eeg._update_channels(first_ch_names)
    eeg._update_channels(second_ch_names)

    info = mne.create_info(second_ch_names, sfreq=100.0, ch_types="eeg")
    raw = mne.io.RawArray(np.zeros((len(second_ch_names), 10)), info, verbose=False)
    ch_pos = {name: np.array([i, i + 1, i + 2]) for i, name in enumerate(second_ch_names)}
    raw.set_montage(mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head"))
    ta = MneTimedArray.from_native(raw)
    positions_extractor = ns.extractors.ChannelPositions(
        neuro=eeg,
        layout_or_montage_name=None,
        n_spatial_dims=3,
        normalize=None,
    )

    positions = positions_extractor._compute_positions(ta)
    assert positions.shape == (len(second_ch_names), 3)


@pytest.mark.parametrize("channel_order", ["unique", "original"])
def test_unique_channels_ieeg(
    channel_order: tp.Literal["unique", "original"], test_data_path: Path
) -> None:
    events = ns.Study(
        name="Test2025Ieeg",
        path=test_data_path,
        query="subject_index<2",
    ).run()

    if channel_order == "unique":
        max_idx = 100
    else:
        max_idx = 50

    ieeg = ns.extractors.IeegExtractor(channel_order=channel_order)
    ieeg.prepare(events)

    assert max(ieeg._channels.values()) == max_idx


@pytest.mark.parametrize("channel_order", ["unique", "original"])
def test_batch_size_unique_channels_ieeg(
    channel_order: tp.Literal["unique", "original"], test_data_path: Path
) -> None:
    events = ns.Study(
        name="Test2025Ieeg",
        path=test_data_path,
        query="subject_index<2",
    ).run()

    ieeg = ns.extractors.IeegExtractor(channel_order=channel_order)
    ieeg.prepare(events)

    segmenter = ns.dataloader.Segmenter(
        start=0.0,
        duration=1.0,
        trigger_query="type=='Word'",
        extractors=dict(ieeg=ieeg),
        drop_incomplete=True,
        stride=1.0,
        stride_drop_incomplete=False,
    )

    dset = segmenter.apply(events)
    dset.prepare()

    batch = dset[0].data["ieeg"]

    output_shape = 101 if channel_order == "unique" else 51
    assert batch.shape[1] == output_shape


def test_channel_positions_ieeg(test_data_path: Path) -> None:
    ieeg = ns.extractors.IeegExtractor()
    events = ns.Study(
        name="Test2025Ieeg",
        path=test_data_path,
        query="timeline_index<1",
    ).run()
    ieeg.prepare(events)

    # Define and prepare channel positions extractor
    invalid_value = ns.extractors.ChannelPositions.INVALID_VALUE
    ch_pos = ns.extractors.ChannelPositions(
        neuro=ieeg,
        event_types="Ieeg",
        layout_or_montage_name=None,
        n_spatial_dims=3,
        normalize=None,
    )
    ch_pos.prepare(events)

    event = ns.events.Event.from_dict(events[events.type == "Ieeg"].iloc[0])
    assert isinstance(event, etypes.Ieeg)
    ta = next(ieeg._get_data([event]))
    assert ta.header is not None
    ch_names = ta.header["ch_names"].split(",")
    positions = ch_pos(event, start=0.0, duration=1.0)
    assert positions.shape == (len(ch_names), 3)
    assert (positions[ch_names.index("INVALID_CHANNEL")] == invalid_value).all()


@pytest.fixture
def fake_bipolar_eeg() -> mne.io.Raw:
    ch_names = ["Fp1-Fp2", "Fp2-T8", "This is not a channel name", "Oz"]
    ch_types = ["eeg"] * len(ch_names)
    sfreq = 120.0
    data = np.random.rand(len(ch_names), int(sfreq * 30))
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types=ch_types)
    return mne.io.RawArray(data, info)


def _assert_raw_equal(raw_out: mne.io.Raw, raw_in: mne.io.Raw) -> None:
    """Check that two Raw objects match on all fields preserved by MneTimedArray."""
    for key in ("ch_names", "sfreq", "highpass", "lowpass"):
        assert raw_out.info[key] == raw_in.info[key], key
    assert raw_out.first_samp == raw_in.first_samp
    np.testing.assert_array_equal(raw_out.get_data(), raw_in.get_data())
    locs = lambda r: np.array([ch["loc"] for ch in r.info["chs"]])
    np.testing.assert_array_equal(locs(raw_out), locs(raw_in))
    coils = lambda r: [ch["coil_type"] for ch in r.info["chs"]]
    assert coils(raw_out) == coils(raw_in)


def test_mne_timed_array_roundtrip() -> None:
    ch_names = ["EEG 001", "EEG 002", "EEG 003"]
    sfreq = 256.0
    data = (
        np.random.RandomState(42).randn(len(ch_names), int(sfreq * 2)).astype(np.float32)
    )
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types="eeg")
    raw_in = mne.io.RawArray(data, info, first_samp=512, verbose=False)

    ta = MneTimedArray.from_native(raw_in)
    _assert_raw_equal(ta.to_native(), raw_in)

    opm = mne.io.constants.FIFF.FIFFV_COIL_QUSPIN_ZFOPM_MAG2
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types="mag")
    with info._unlock():
        for ch in info["chs"]:
            ch["coil_type"] = opm
    raw_in = mne.io.RawArray(data, info, first_samp=512, verbose=False)
    ta = MneTimedArray.from_native(raw_in)
    _assert_raw_equal(ta.to_native(), raw_in)
    del ta.header["ch_coil_types"]  # as in an older cache
    default = mne.create_info(["X1"], sfreq=sfreq, ch_types="mag")["chs"][0]["coil_type"]
    assert [ch["coil_type"] for ch in ta.to_info()["chs"]] == [default] * 3


def test_mne_timed_array_cache_roundtrip(tmp_path: Path) -> None:
    """MneTimedArray must survive DumpContext serialization as MneTimedArray,
    not be downgraded to a plain TimedArray (which lacks ch_names etc.).
    Also enforces the on-disk jsonl structure so format changes are caught.
    """
    from exca.cachedict import DumpContext

    ch_names = ["EEG 001", "EEG 002"]
    sfreq = 128.0
    data = np.random.RandomState(0).randn(len(ch_names), int(sfreq)).astype(np.float32)
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    ta = MneTimedArray.from_native(raw)

    ctx = DumpContext(tmp_path)
    with ctx:
        dumped = ctx.dump_entry("mne_ta", ta)

    # -- verify on-disk structure --
    jsonl_files = list(tmp_path.glob("*-info.jsonl"))
    assert len(jsonl_files) == 1
    entry = json.loads(jsonl_files[0].read_text("utf8").strip())
    # strip dynamic fields (filenames, offsets) for comparison
    for blob in [entry["data"], entry["header"]["content"]["ch_locs"]]:
        del blob["filename"], blob["offset"]
    expected = yaml.safe_load(
        """
        "#type": MneTimedArray
        "#key": mne_ta
        frequency: 128.0
        start: 0.0
        duration: 1.0
        data:
            shape: [128, 2]
            dtype: float32
            "#type": MemmapArray
        header:
            "#type": Auto
            content:
                ch_names: "EEG 001,EEG 002"
                ch_types: "eeg,eeg"
                ch_coil_types: "1,1"
                highpass: 0.0
                lowpass: 64.0
                ch_locs:
                    shape: [2, 12]
                    dtype: float64
                    "#type": MemmapArray
                dev_head_t: null
    """
    )
    assert entry == expected, f"Structure mismatch:\n{json.dumps(entry, indent=2)}"

    # -- verify round-trip --
    loaded = ctx.load(dumped["content"])
    assert isinstance(loaded, MneTimedArray)
    assert loaded.ch_names == ch_names
    assert loaded.ch_types == ["eeg", "eeg"]
    _assert_raw_equal(loaded.to_native(), raw)


def test_channel_positions_include_ref(fake_bipolar_eeg) -> None:
    from neuralset.extractors.neuro import MneTimedArray

    eeg = ns.extractors.EegExtractor()
    ch_pos = ns.extractors.ChannelPositions(
        neuro=eeg,
        layout_or_montage_name="EEG1005",
        include_ref_eeg=True,
    )

    ta = MneTimedArray.from_native(fake_bipolar_eeg)
    positions = ch_pos._compute_positions(ta)
    assert positions.shape == (len(fake_bipolar_eeg.ch_names), 4)
    assert (
        positions[-1, -2:] == ch_pos.INVALID_VALUE
    ).all()  # No explicit anode for last channel


def test_channel_positions_no_valid_layout(fake_bipolar_eeg) -> None:
    from neuralset.extractors.neuro import MneTimedArray

    eeg = ns.extractors.EegExtractor()
    ch_pos = ns.extractors.ChannelPositions(
        neuro=eeg,
        layout_or_montage_name=None,
        include_ref_eeg=True,
    )
    ta = MneTimedArray.from_native(fake_bipolar_eeg)
    with pytest.raises(ValueError, match="No valid layout found."):
        ch_pos._compute_positions(ta)


@pytest.fixture
def fake_invalid_eeg() -> mne.io.Raw:
    ch_names = ["Cz-Fz", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
    ch_types = ["eeg"] * len(ch_names)
    sfreq = 120.0
    data = np.random.rand(len(ch_names), int(sfreq * 30))
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types=ch_types)
    return mne.io.RawArray(data, info)


def test_channel_positions_too_many_invalid(fake_invalid_eeg, caplog) -> None:
    from neuralset.extractors.neuro import MneTimedArray

    eeg = ns.extractors.EegExtractor()
    ch_pos = ns.extractors.ChannelPositions(
        neuro=eeg,
        layout_or_montage_name="EEG1005",
        include_ref_eeg=False,
    )
    ta = MneTimedArray.from_native(fake_invalid_eeg)
    ch_pos._compute_positions(ta)
    assert "Fewer than 10% of the channels have valid positions" in caplog.text


def test_channel_positions_zero_unknown(fake_invalid_eeg) -> None:
    from neuralset.extractors.neuro import MneTimedArray

    eeg = ns.extractors.EegExtractor()
    ch_pos = ns.extractors.ChannelPositions(
        neuro=eeg, layout_or_montage_name="EEG1005", normalize=None, zero_unknown=True
    )
    ta = MneTimedArray.from_native(fake_invalid_eeg)
    eeg._update_channels(ta.ch_names + ["padding"])
    positions = ch_pos._compute_positions(ta)
    assert (positions[0] != 0).any()  # Cz
    assert (positions[1:-1] == 0).all()
    assert (positions[-1] == ch_pos.INVALID_VALUE).all()


def test_channel_positions_require_eeg() -> None:
    meg = ns.extractors.MegExtractor()
    with pytest.raises(ValueError):
        ns.extractors.ChannelPositions(
            neuro=meg,
            layout_or_montage_name=None,
            include_ref_eeg=True,
        )


@pytest.fixture
def fake_eeg_on_a_line() -> mne.io.Raw:
    ch_names = ["Fpz", "Cz", "Pz"]
    ch_types = ["eeg"] * len(ch_names)
    sfreq = 120.0
    data = np.random.rand(len(ch_names), int(sfreq * 30))
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types=ch_types)

    return mne.io.RawArray(data, info)


def test_channel_positions_on_a_line(fake_eeg_on_a_line) -> None:
    from neuralset.extractors.neuro import MneTimedArray

    eeg = ns.extractors.EegExtractor()
    ch_pos = ns.extractors.ChannelPositions(
        neuro=eeg,
        layout_or_montage_name="EEG1005",
    )
    ta = MneTimedArray.from_native(fake_eeg_on_a_line)
    pos = ch_pos._compute_positions(ta)
    assert (pos[:, 0] == 0.0).all()


@pytest.mark.parametrize("montage_name", ["standard_1020", "standard_1005", "biosemi128"])
def test_channel_positions_head_frame(montage_name: str) -> None:
    """Both the named-montage and ch_locs paths must return head-frame coordinates."""
    from neuralset.extractors.neuro import MneTimedArray

    montage = mne.channels.make_standard_montage(montage_name)
    ch_names = list(montage.get_positions()["ch_pos"].keys())[:8]
    sfreq = 128.0
    data = np.zeros((len(ch_names), int(sfreq)))
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_montage(montage_name, verbose=False)

    ta = MneTimedArray.from_native(raw)

    eeg = ns.extractors.EegExtractor()

    named = ns.extractors.ChannelPositions(
        neuro=eeg,
        layout_or_montage_name=montage_name,
        n_spatial_dims=3,
        normalize=None,
    )
    pos_named = named._get_montage_positions(ta)

    fallback = ns.extractors.ChannelPositions(
        neuro=eeg,
        layout_or_montage_name=None,
        n_spatial_dims=3,
        normalize=None,
    )
    pos_fallback = fallback._get_montage_positions(ta)

    common = sorted(set(pos_named) & set(pos_fallback))
    assert len(common) == len(ch_names)
    for name in common:
        np.testing.assert_allclose(
            pos_named[name],
            pos_fallback[name],
            atol=1e-10,
            err_msg=f"Head-frame mismatch for {name} with montage {montage_name}",
        )


def _meg_timed_array(dev_head_t: np.ndarray | None) -> tuple[MneTimedArray, np.ndarray]:
    """Two MEG sensors with a full loc, and a misc channel of unknown position."""
    ch_types = ["mag", "grad", "misc"]
    info = mne.create_info(["MEG 0111", "MEG 0112", "MISC 001"], 100.0, ch_types)
    locs = np.random.RandomState(0).randn(3, 12) * 0.05
    locs[2] = 0.0
    for ch, loc in zip(info["chs"], locs):
        ch["loc"][:] = loc
    if dev_head_t is not None:
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", dev_head_t)
    raw = mne.io.RawArray(np.zeros((3, 10)), info, verbose=False)
    return MneTimedArray.from_native(raw), locs


def test_meg_channel_positions(tmp_path: Path) -> None:
    """Sensor features follow dev_head_t in the head frame, and dev_head_t survives caching."""
    from exca.cachedict import DumpContext

    trans = mne.transforms.rotation(x=0.3, y=-0.2, z=0.4) @ mne.transforms.translation(
        x=0.004, y=0.017, z=0.051
    )
    ta, locs = _meg_timed_array(trans)
    ctx = DumpContext(tmp_path)
    with ctx:
        dumped = ctx.dump_entry("meg", ta)
    ta = ctx.load(dumped["content"])
    np.testing.assert_allclose(ta.to_info()["dev_head_t"]["trans"], trans)

    from mne._fiff.tag import (  # type: ignore[import-untyped]
        _coil_trans_to_loc,
        _loc_to_coil_trans,
    )

    head_locs = locs.copy()
    for i in range(2):
        head_locs[i] = _coil_trans_to_loc(trans @ _loc_to_coil_trans(locs[i]))
    frames: dict[tp.Literal["device", "head"], np.ndarray] = {
        "device": locs,
        "head": head_locs,
    }
    for coord_frame, expected in frames.items():
        kwargs: dict[str, tp.Any] = dict(
            neuro=ns.extractors.MegExtractor(), normalize=None, coord_frame=coord_frame
        )
        positions = ns.extractors.ChannelPositions(n_spatial_dims=3, **kwargs)
        np.testing.assert_allclose(
            positions._compute_positions(ta)[:2], expected[:2, :3], rtol=1e-6
        )


def test_channel_positions_without_dev_head_t(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without dev_head_t, sensors stay in the device frame; caches predating it raise."""
    monkeypatch.setattr("neuralset.utils.ISSUED_WARNINGS", set())
    ta, _ = _meg_timed_array(None)
    neuro = ns.extractors.MegExtractor()
    device = ns.extractors.ChannelPositions(
        neuro=neuro, n_spatial_dims=3, coord_frame="device"
    )
    head = ns.extractors.ChannelPositions(neuro=neuro, n_spatial_dims=3)
    expected = device._compute_positions(ta)
    with pytest.warns(UserWarning, match="without dev_head_t"):
        torch.testing.assert_close(head._compute_positions(ta), expected)

    del ta.header["dev_head_t"]
    torch.testing.assert_close(device._compute_positions(ta), expected)
    with pytest.raises(ValueError, match="no dev_head_t"):
        head._compute_positions(ta)


def test_meg_borders(test_data_path: Path, tmp_path: Path) -> None:
    cache_path = tmp_path / "cache"
    # test from study
    extractor = ns.extractors.MegExtractor(frequency=100, filter=(100, None))
    loader = ns.Study(
        name="Test2023Meg",
        path=test_data_path,
        query="timeline_index<1",
    )
    events = loader.run()
    extractor = ns.extractors.MegExtractor(infra=dict(folder=cache_path))  # type: ignore
    meg_event = etypes.Meg.from_dict(events.query('type=="Meg"').iloc[0])
    out = extractor(meg_event, start=meg_event.start - 0.5, duration=1.0)
    # overlap with the beginning
    assert out[0, 0] == 0.0
    assert out[0, -1] != 0.0
    # overlap with the end
    out = extractor(
        meg_event, start=meg_event.start + meg_event.duration - 0.5, duration=1.0
    )
    assert out[0, 0] != 0.0
    assert out[0, -1] == 0.0


@pytest.mark.parametrize("scaler", ["RobustScaler", "StandardScaler"])
@pytest.mark.parametrize("clamp", [None, 0.01, 0.1])
def test_scaled_meg(
    scaler: tp.Literal["RobustScaler", "StandardScaler"],
    test_data_path: Path,
    clamp: float | None,
) -> None:
    sfreq = 100.0
    start = 0.0
    duration = 1.0

    loader = ns.Study(
        name="Test2023Meg",
        path=test_data_path,
        query="timeline_index<1",
    )
    events = loader.run()
    event = etypes.Meg.from_dict(events.query('type=="Meg"').iloc[0])

    extractor = ns.extractors.MegExtractor(frequency=sfreq)
    X = extractor(event, start=start, duration=duration)

    ta = next(extractor._get_data([event]))
    data = ta.data

    _scaler = getattr(sklearn.preprocessing, scaler)().fit(data.T)

    scaled_extractor = ns.extractors.MegExtractor(
        frequency=sfreq,
        scaler=scaler,
        clamp=clamp,
    )
    scaled_X1 = scaled_extractor(event, start=start, duration=duration)

    scaled_X2 = torch.Tensor(_scaler.transform(X.T).T)
    if clamp is not None:
        scaled_X2 = torch.clamp(scaled_X2, min=-clamp, max=clamp)

    assert torch.allclose(scaled_X1, scaled_X2, atol=1e-12)


def test_scaler_stats_in_header(test_data_path: Path, tmp_path: Path) -> None:
    events = ns.Study(name="Test2023Meg", path=test_data_path, query="timeline_index<1")
    event = etypes.Meg.from_dict(events.run().query('type=="Meg"').iloc[0])
    tas = {}
    for scaler in (None, "RobustScaler"):
        infra: tp.Any = {"folder": tmp_path / str(scaler), "cluster": None}
        extractor = ns.extractors.MegExtractor(
            frequency=100.0, scaler=scaler, infra=infra
        )
        next(extractor._get_data([event]))  # writes the cache
        tas[scaler] = next(extractor._get_data([event]))  # reads it back
    assert tas[None].header["scaler_scale"] is None
    assert tas[None].header["scaler_center"] is None
    header = tas["RobustScaler"].header
    scale = np.asarray(header["scaler_scale"])[:, None]
    center = np.asarray(header["scaler_center"])[:, None]
    unscaled = np.asarray(tas["RobustScaler"].data) * scale + center
    expected = np.asarray(tas[None].data)
    np.testing.assert_allclose(
        unscaled, expected, rtol=1e-4, atol=np.abs(expected).max() * 1e-5
    )


def test_first_samp() -> None:
    events = ns.Study(name="Mne2013Sample", path=ns.CACHE_FOLDER).run()
    meg_event = ns.events.Event.from_dict(events.loc[events.type == "Meg"].iloc[0])
    assert meg_event.start > 0
    # first samp is ~6k at 150Hz, so start is at about 42s
    extractor = ns.extractors.MegExtractor(frequency=150)
    assert not extractor(meg_event, 41, 1).norm()
    assert extractor(meg_event, 43, 1).norm()


def test_meg_apply_sss() -> None:
    assert "apply_sss" not in ns.extractors.MegExtractor().infra.uid()
    events = ns.Study(name="Mne2013Sample", path=ns.CACHE_FOLDER).run()
    meg_event = etypes.Meg.from_dict(events.loc[events.type == "Meg"].iloc[0])
    extractor = ns.extractors.MegExtractor(apply_sss=True, picks=("mag", "grad"))
    raw = meg_event.read().crop(0, 20).load_data()
    assert extractor._needs_sss(raw)
    data = extractor._preprocess_raw(raw, meg_event).data
    sv = np.linalg.svd(data - data.mean(1, keepdims=True), compute_uv=False)
    assert (sv > sv[0] * 1e-6).sum() < 100 < data.shape[0]
    filtered = mne.io.RawArray(data, raw.copy().pick(("mag", "grad")).info)
    assert not extractor._needs_sss(filtered)


def test_meg_compensation_grade(tmp_path: Path) -> None:
    # CTF-like recording stored at grade 0, with a grade-3 compensation matrix
    rng = np.random.default_rng(0)
    n_meg, n_ref, sfreq = 4, 2, 100.0
    names = [f"M{i}" for i in range(n_meg)] + [f"R{i}" for i in range(n_ref)]
    info = mne.create_info(names, sfreq, ["mag"] * n_meg + ["ref_meg"] * n_ref)
    weights = rng.normal(size=(n_meg, n_ref))
    with info._unlock():
        for ch in info["chs"]:
            ch["coil_type"] = (
                mne.io.constants.FIFF.FIFFV_COIL_CTF_GRAD
                if ch["kind"] == mne.io.constants.FIFF.FIFFV_MEG_CH
                else mne.io.constants.FIFF.FIFFV_COIL_CTF_REF_GRAD
            )
        comp_data = dict(nrow=n_meg, ncol=n_ref, data=weights)
        comp_data.update(row_names=names[:n_meg], col_names=names[n_meg:])
        info["comps"] = [
            dict(
                ctfkind=3,
                kind=3,
                save_calibrated=False,
                rowcals=np.ones(n_meg),
                colcals=np.ones(n_ref),
                data=comp_data,
            )
        ]
    data = rng.normal(size=(n_meg + n_ref, 1000))
    fname = tmp_path / "ctf_raw.fif"
    mne.io.RawArray(data, info).save(fname)
    event = tp.cast(etypes.MneRaw, SimpleNamespace(frequency=sfreq))

    def preprocess(**kwargs: tp.Any) -> np.ndarray:
        extractor = ns.extractors.MegExtractor(picks=("mag", "grad"), **kwargs)
        # not preloaded: picks would drop a lazily applied compensation
        raw = mne.io.read_raw_fif(fname, verbose=False)
        return extractor._preprocess_raw(raw, event).data

    compensated = data[:n_meg] - weights @ data[n_meg:]
    np.testing.assert_allclose(preprocess(compensation_grade=3), compensated, rtol=1e-4)
    np.testing.assert_allclose(preprocess(), data[:n_meg], rtol=1e-4)


def test_fast_event() -> None:
    events = ns.Study(name="Mne2013Sample", path=ns.CACHE_FOLDER).run()
    meg_event = ns.events.Event.from_dict(events.loc[events.type == "Meg"].iloc[0])
    assert meg_event.start > 0
    extractor = ns.extractors.MegExtractor(frequency=150)
    duration = 0.001
    assert extractor(meg_event, start=meg_event.start + 1, duration=duration).norm()


def test_border_baseline(test_data_path: Path) -> None:
    events = ns.Study(name="Test2023Meg", path=test_data_path).run()
    meg_event = ns.events.Event.from_dict(events.loc[events.type == "Meg"].iloc[0])
    extractor = ns.extractors.MegExtractor(frequency=150, baseline=(0, 0.6))
    _ = extractor(meg_event, meg_event.stop - 0.5, 1)  # baseline should not bug


all_meg_channels = {
    "MEG 0111",
    "MEG 0121",
    "MEG 0131",
    "MEG 0141",
    "MEG 0211",
    "MEG 0221",
    "MEG 0231",
    "MEG 0241",
    "MEG 0311",
    "MEG 0321",
    "MEG 0331",
    "MEG 0341",
    "MEG 0411",
    "MEG 0421",
    "MEG 0431",
    "MEG 0441",
    "MEG 0511",
    "MEG 0521",
    "MEG 0531",
    "INVALID_CHANNEL",
}


@pytest.mark.parametrize(
    "picks,expected",
    [
        ("all", all_meg_channels),
        ("data", all_meg_channels - {"INVALID_CHANNEL"}),
        ("meg", all_meg_channels - {"INVALID_CHANNEL"}),
        ("mag", all_meg_channels - {"MEG 0531", "INVALID_CHANNEL"}),
        (("mag",), all_meg_channels - {"MEG 0531", "INVALID_CHANNEL"}),
        ("grad", {"MEG 0531"}),
        (["MEG 0111", "MEG 0121", "MEG 0131"], {"MEG 0111", "MEG 0121", "MEG 0131"}),
        ("^MEG 05", {"MEG 0511", "MEG 0521", "MEG 0531"}),
    ],
)
def test_meg_picks(test_data_path: Path, picks, expected: set[str]) -> None:
    events = ns.Study(name="Test2023Meg", path=test_data_path).run()
    meg_event = ns.events.Event.from_dict(events.loc[events.type == "Meg"].iloc[0])
    extractor = ns.extractors.MegExtractor(frequency=150, picks=picks)
    ta = next(iter(extractor._get_data([meg_event])))  # type: ignore
    assert ta.header is not None
    assert set(ta.header["ch_names"].split(",")) == expected


def test_meg_method_on_infra(test_data_path: Path, tmp_path: Path) -> None:
    events = ns.Study(
        name="Test2023Meg",
        path=test_data_path,
        query="timeline_index<1",
    ).run()
    infra: tp.Any = {"cluster": "local", "folder": tmp_path}
    extractor = ns.extractors.MegExtractor(frequency=150, baseline=(0, 0.6), infra=infra)
    extractor.prepare(events)


def test_fmri_cluster_local(test_data_path: Path, tmp_path: Path) -> None:
    study = ns.Study(
        name="Test2023Fmri",
        path=test_data_path,
        query="timeline_index<1",
        timelines={"infra": {"backend": "Cached", "folder": tmp_path}},  # type: ignore
    ).run()
    fmri_event = extract_events(study, types=etypes.Fmri)[0]
    assert isinstance(fmri_event, etypes.Fmri)
    assert fmri_event.space == "custom"
    projection: tp.Any = {"name": "SurfaceProjector", "mesh": "fsaverage5"}
    infra: tp.Any = {"cluster": "local", "folder": tmp_path, "mode": "force"}
    extractor = ns.extractors.FmriExtractor(projection=projection, infra=infra)  # type: ignore
    extractor.prepare(study)


class _PseudoNifti:  # hack used in nastase
    def __init__(self, data: np.ndarray) -> None:
        self.data = data
        self.shape = self.data.shape

    def get_fdata(self):
        return self.data


def test_glasser_projector(monkeypatch: pytest.MonkeyPatch) -> None:
    GP = ns.extractors.neuro.GlasserProjector
    n = ns.extractors.neuro.FSAVERAGE_SIZES["fsaverage7"]
    labels = [
        SimpleNamespace(name="L_V1_ROI-lh", vertices=np.array([2, 3]), hemi="lh"),
        SimpleNamespace(name="R_V1_ROI-rh", vertices=np.array([6, 7]), hemi="rh"),
        SimpleNamespace(name="R_A1_ROI-rh", vertices=np.array([8, 9]), hemi="rh"),
    ]
    monkeypatch.setattr(GP, "_read_mne_hcp_labels", staticmethod(lambda: labels))
    data = np.arange(2 * n * 2).reshape(2 * n, 2)

    # right-hemisphere vertices are offset by n; a bare name selects both hemispheres
    np.testing.assert_array_equal(
        GP(selected_rois={"V1_left"}).apply_after_cache(data), data[[2, 3], :]
    )
    np.testing.assert_array_equal(
        GP(selected_rois={"V1_right"}).apply_after_cache(data),
        data[[n + 6, n + 7], :],
    )
    np.testing.assert_array_equal(
        GP(selected_rois={"V1"}).apply_after_cache(data),
        data[[2, 3, n + 6, n + 7], :],
    )

    # mode="zero" keeps the input shape and zeroes unselected rows
    expected = np.zeros_like(data)
    expected[[n + 8, n + 9], :] = data[[n + 8, n + 9], :]
    np.testing.assert_array_equal(
        GP(selected_rois={"A1"}, mode="zero").apply_after_cache(data), expected
    )

    # mode="mean"
    v1_rows = [2, 3, n + 6, n + 7]
    np.testing.assert_array_equal(
        GP(selected_rois={"V1"}, mode="mean").apply_after_cache(data),
        data[v1_rows, :].mean(axis=0)[None, :],
    )
    # row order
    proj = GP(selected_rois={"V1", "A1"}, mode="mean")
    assert proj.ordered_rois == ["A1", "V1"]
    out = proj.apply_after_cache(data)
    assert out.shape == (2, data.shape[1])
    np.testing.assert_array_equal(out[0], data[[n + 8, n + 9], :].mean(axis=0))
    np.testing.assert_array_equal(out[1], data[v1_rows, :].mean(axis=0))

    # subset
    drop = GP(selected_rois={"V1"}, subset_size=2, subset_seed=0).apply_after_cache(data)
    assert drop.shape == (2, data.shape[1])
    assert set(drop[:, 0] // 2) <= set(v1_rows)
    v1_only = GP(selected_rois={"V1"}, mode="mean", subset_size=2, subset_seed=42)
    with_a1 = GP(selected_rois={"A1", "V1"}, mode="mean", subset_size=2, subset_seed=42)
    np.testing.assert_array_equal(
        v1_only.apply_after_cache(data)[0],
        with_a1.apply_after_cache(data)[1],
    )
    with pytest.raises(ValueError, match="subset_size=3"):
        GP(selected_rois={"A1"}, subset_size=3).apply_after_cache(data)


@pytest.mark.parametrize("target", ["data", "labels"])
def test_atlas_projector_resampling_target(
    monkeypatch: pytest.MonkeyPatch, target: tp.Literal["data", "labels"]
) -> None:
    # "labels" (default: "data") snaps to the atlas grid: stable parcels to stack subjects
    AP = ns.extractors.neuro.AtlasProjector
    labels = np.zeros((4, 4, 4), dtype=np.int16)
    labels[0], labels[1], labels[2] = 1, 2, 3  # 3 parcels; row 3 is background
    atlas_img = nib.Nifti1Image(labels, np.eye(4))
    proj = AP(atlas="schaefer_2018", resampling_target=target)
    monkeypatch.setattr(AP, "get_atlas", lambda self: SimpleNamespace(maps=atlas_img))

    assert proj._get_masker().resampling_target == target, "reaches the nilearn masker"
    bold = nib.Nifti1Image(np.random.randn(4, 4, 4, 5).astype("float32"), np.eye(4))
    out = proj.apply(bold)
    assert out.shape == (3, 5)  # (n_parcels, time)


def test_cifti_roi_projector(monkeypatch: pytest.MonkeyPatch) -> None:
    CRP = ns.extractors.neuro.CiftiRoiProjector
    n_nodes = ns.extractors.neuro.HCP_CIFTI_91K_SIZE
    # Synthetic merged cortical + subcortical index map (avoids needing hcp_utils).
    monkeypatch.setattr(
        CRP,
        "_cifti_nodes",
        classmethod(
            lambda cls: {
                "V1": np.array([0, 1, 2]),
                "thalamus": np.array([100, 101, 102, 103]),
                "thalamus_left": np.array([100, 101]),
                "thalamus_right": np.array([102, 103]),
            }
        ),
    )
    data = np.arange(n_nodes * 2).reshape(n_nodes, 2)

    # 1) cortical + subcortical mix (boolean mask returns rows in ascending order)
    np.testing.assert_array_equal(
        CRP(selected_rois={"V1", "thalamus_left"}).apply_after_cache(data),
        data[[0, 1, 2, 100, 101], :],
    )
    # 2) bare name selects both hemispheres
    np.testing.assert_array_equal(
        CRP(selected_rois={"thalamus"}).apply_after_cache(data),
        data[[100, 101, 102, 103], :],
    )
    # 3) mode="mean"
    proj = CRP(selected_rois={"thalamus", "thalamus_left"}, mode="mean")
    assert proj.ordered_rois == ["thalamus", "thalamus_left"]
    out = proj.apply_after_cache(data)
    assert out.shape == (2, data.shape[1])
    np.testing.assert_array_equal(out[0], data[[100, 101, 102, 103], :].mean(axis=0))
    np.testing.assert_array_equal(out[1], data[[100, 101], :].mean(axis=0))
    # 4) subset
    out = CRP(selected_rois={"thalamus"}, mode="mean", subset_size=2).apply_after_cache(
        data
    )
    assert out.shape == (1, data.shape[1])


def test_fmri_mesh_from_2d() -> None:
    n_voxels = 40962 * 2  # fsaverage6
    n_times = 10
    nii = _PseudoNifti(np.random.rand(n_voxels, n_times))
    event = etypes.Fmri(
        start=0,
        duration=n_times,
        frequency=1,
        timeline="foo",
        space="custom",
        subject="blublu",
        filepath="blublu",
    )
    object.__setattr__(event, "read", lambda: nii)  # fake it
    projection: tp.Any = {"name": "SurfaceProjector", "mesh": "fsaverage5"}
    feat = ns.extractors.FmriExtractor(
        projection=projection,
    )  # type: ignore
    out = feat(event, 0, 5)
    assert out.shape == (10242 * 2, 5)  # fsaverage5 size


def test_cell_average() -> None:
    target = np.eye(3)
    source = np.vstack([target, [[0.9, 0.1, 0.0], [0.0, 0.2, 0.9]]])
    source /= np.linalg.norm(source, axis=1, keepdims=True)
    averaged = ns.extractors.neuro._cell_average(source, target) @ [1.0, 2, 3, 5, 7]
    np.testing.assert_allclose(averaged, [3.0, 2.0, 5.0])  # (1 + 5) / 2, 2, (3 + 7) / 2


def test_surface_projector_mean(monkeypatch: pytest.MonkeyPatch) -> None:
    from scipy import sparse

    neuro = ns.extractors.neuro
    n6, n5 = neuro.FSAVERAGE_SIZES["fsaverage6"], neuro.FSAVERAGE_SIZES["fsaverage5"]
    fake_average = sparse.eye(n5, n6, format="csr")
    monkeypatch.setattr(neuro, "_voronoi_matrix", lambda *_: fake_average)
    data = np.random.default_rng(0).normal(size=(2 * n6, 3))
    projector = neuro.SurfaceProjector(mesh="fsaverage5", spatial_downsampling="mean")
    expected = np.vstack([data[:n5], data[n6 : n6 + n5]])
    np.testing.assert_allclose(projector.apply(_PseudoNifti(data)), expected)


def test_ieeg(test_data_path: Path) -> None:
    ns.Study(
        name="Test2025Ieeg",
        path=test_data_path,
        query="timeline_index<1",
    ).run()

    sfreq = 2048.0
    start = 0.0
    duration = 5.0

    timeline = 'Test2025Ieeg:{"subject":"0"}'
    filepath = '{"cls":"Test2025Ieeg","method":"_load_raw","timeline":{"subject":"0"}}'

    event = dict(
        start=start,
        duration=99.99,
        timeline=timeline,
        filepath=filepath,
        type="Ieeg",
        subject="janedoe",
        drop_bads=False,
    )

    # Extract window without baseline normalization
    extractor = ns.extractors.IeegExtractor(frequency=sfreq, baseline=None)
    data = extractor(event, start=start, duration=duration)
    assert data.shape == (51, sfreq * duration)

    # Extract window with different preprocessing steps
    tmin, tmax = 0.0, 1.0
    extractor = ns.extractors.IeegExtractor(
        frequency=sfreq,
        baseline=(tmin, tmax),
        filter=(0.05, 20.0),
        reference=ns.extractors.BipolarReference(),
        picks=("seeg",),  # auto bipolar is only valid for seeg
        notch_filter=50.0,
        drop_bads=True,
    )
    preproc_data = extractor(event, start=start, duration=duration)
    # n_chans -1 due to bipolar filter:
    assert preproc_data.shape == (24, sfreq * duration)


def test_ieeg_default_picks_dbs(tmp_path: Path) -> None:
    info = mne.create_info(["L1-L2", "R1-R2", "ACC"], 100.0, ["dbs", "dbs", "misc"])
    fif = tmp_path / "dbs_raw.fif"
    mne.io.RawArray(np.zeros((3, 500)), info).save(fif)
    event = dict(
        type="Ieeg", start=0.0, duration=5.0, timeline="t", filepath=str(fif), subject="s"
    )
    data = ns.extractors.IeegExtractor(frequency=100.0, baseline=None)(event, 0.0, 5.0)
    assert data.shape == (2, 500), "DBS-lead LFP must be picked by default"


def test_ecg_from_ieeg_event(tmp_path: Path) -> None:
    info = mne.create_info(["A1", "A2", "EKG"], 100.0, ["seeg", "seeg", "ecg"])
    fif = tmp_path / "ieeg_raw.fif"
    mne.io.RawArray(np.zeros((3, 500)), info).save(fif)
    event = dict(
        type="Ieeg", start=0.0, duration=5.0, timeline="t", filepath=str(fif), subject="s"
    )
    ecg = ns.extractors.EcgExtractor(event_types="Ieeg", frequency=100.0, baseline=None)
    assert ecg(event, 0.0, 5.0).shape == (1, 500), "ECG lead of an iEEG recording"


@pytest.mark.parametrize("picks", [("ecog",), ("seeg", "ecog")])
def test_bipolar_ref_auto_requires_seeg_only_picks(picks: tuple[str, ...]) -> None:
    """BipolarReference() auto-derive raises at construction unless picks are
    seeg-only."""
    with pytest.raises(ValueError, match="requires seeg-only picks"):
        ns.extractors.IeegExtractor(
            picks=picks, reference=ns.extractors.BipolarReference()
        )


def test_bipolar_ref_auto_rejects_default_picks() -> None:
    """The ("seeg", "ecog") default is not seeg-only, so auto-derive must refuse it."""
    with pytest.raises(ValueError, match="requires seeg-only picks"):
        ns.extractors.IeegExtractor(reference=ns.extractors.BipolarReference())


def test_bipolar_ref_auto_rejects_mixed_channel_types() -> None:
    """BipolarReference() auto-derive raises at apply time on a raw mixing channel
    types."""
    ch_names = ["A1", "A2", "A3"]
    sfreq = 200.0
    data = np.random.RandomState(0).randn(len(ch_names), int(sfreq * 2))
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types=["seeg", "seeg", "ecog"])
    raw = mne.io.RawArray(data, info)

    with pytest.raises(ValueError, match="requires seeg-only channels"):
        ns.extractors.BipolarReference().apply(raw)


def test_bipolar_ref_auto_skips_probes_differing_by_digit() -> None:
    names = ["RT2c1", "RT2c2", "RT1c1", "RT1c2"]
    raw = mne.io.RawArray(np.zeros((4, 200)), mne.create_info(names, 100.0, "seeg"))
    assert ns.extractors.BipolarReference().apply(raw).ch_names == [
        "RT2c1-RT2c2",
        "RT1c1-RT1c2",
    ]


def test_bipolar_ref_auto_no_pairs() -> None:
    info = mne.create_info(["A1", "B1", "C1"], sfreq=200.0, ch_types="seeg")
    raw = mne.io.RawArray(np.zeros((3, 400)), info)
    with pytest.raises(ValueError, match="No same-probe adjacent contact pairs"):
        ns.extractors.BipolarReference().apply(raw)


def test_bipolar_ref_explicit() -> None:
    """BipolarReference with explicit anodes/cathodes produces the expected bipolar
    channels."""
    ch_names = ["Fp1", "F7", "T7", "P7"]
    sfreq = 200.0
    data = np.random.RandomState(0).randn(len(ch_names), int(sfreq * 2))
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info)

    anodes = ["Fp1", "F7", "T7"]
    cathodes = ["F7", "T7", "P7"]
    extractor = ns.extractors.EegExtractor(
        picks=tuple(ch_names),
        reference=ns.extractors.BipolarReference(anodes=anodes, cathodes=cathodes),
    )

    result = extractor._preprocess_raw(
        raw.copy(), tp.cast(etypes.MneRaw, SimpleNamespace(frequency=sfreq))
    )

    expected_ch = {"Fp1-F7", "F7-T7", "T7-P7"}
    assert set(result.ch_names) == expected_ch

    fp1_f7_idx = result.ch_names.index("Fp1-F7")
    np.testing.assert_array_almost_equal(result.data[fp1_f7_idx], data[0] - data[1])


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"anodes": ["Fp1", "F7"], "cathodes": ["F7"]}, "equal length"),
        ({"anodes": ["Fp1"]}, "both be provided or both be None"),
        ({"anodes": ["A1"], "cathodes": ["A2"], "ch_types": ("seeg",)}, "only applies"),
    ],
)
def test_bipolar_ref_construction_errors(kwargs: dict, match: str) -> None:
    """BipolarReference raises at construction for invalid anode/cathode
    configurations."""
    with pytest.raises(ValueError, match=match):
        ns.extractors.BipolarReference(**kwargs)


def test_reference_list_bipolar_seeg_car_ecog() -> None:
    seeg_names, ecog_names = ["A1", "A2", "A3"], ["G1", "G2", "G3", "G4"]
    ch_types = ["seeg"] * len(seeg_names) + ["ecog"] * len(ecog_names)
    sfreq = 100.0
    data = np.random.RandomState(0).randn(len(ch_types), int(sfreq * 2))
    raw = mne.io.RawArray(data, mne.create_info(seeg_names + ecog_names, sfreq, ch_types))
    extractor = ns.extractors.IeegExtractor(
        picks=("seeg", "ecog"),
        reference=[
            ns.extractors.BipolarReference(ch_types=("seeg",)),
            ns.extractors.CommonAverageReference(ch_types=("ecog",)),
        ],
    )
    result = extractor._preprocess_raw(
        raw, tp.cast(etypes.MneRaw, SimpleNamespace(frequency=sfreq))
    )
    assert sorted(result.ch_names) == ["A1-A2", "A2-A3", *ecog_names]
    bipolar = [result.ch_names.index(n) for n in ["A1-A2", "A2-A3"]]
    np.testing.assert_array_almost_equal(result.data[bipolar], data[:2] - data[1:3])
    ecog = data[3:] - data[3:].mean(axis=0, keepdims=True)
    car = [result.ch_names.index(n) for n in ecog_names]
    np.testing.assert_array_almost_equal(result.data[car], ecog, decimal=5)


@pytest.mark.parametrize("ch_type", ["seeg", "ecog"])
def test_reference_list_skips_absent_ch_types(ch_type: str) -> None:
    """A study mixing sEEG-only and ECoG-only recordings uses one reference list."""
    raw = mne.io.RawArray(
        np.random.RandomState(0).randn(3, 200),
        mne.create_info(["A1", "A2", "A3"], 100.0, ch_type),
    )
    refs = [
        ns.extractors.BipolarReference(ch_types=("seeg",)),
        ns.extractors.CommonAverageReference(ch_types=("ecog",)),
    ]
    for ref in refs:
        raw = ref.apply(raw)
    expected = {"seeg": ["A1-A2", "A2-A3"], "ecog": ["A1", "A2", "A3"]}[ch_type]
    assert raw.ch_names == expected


@pytest.mark.parametrize(
    "car_types,bipolar_types,match",
    [
        (None, ("seeg",), "must set ch_types"),
        (("seeg", "ecog"), ("seeg",), "overlap on \\['seeg'\\]"),
        (("ecog",), ("seeg", "dbs"), "requires seeg-only picks or ch_types"),
    ],
)
def test_reference_list_errors(
    car_types: tuple[str, ...] | None, bipolar_types: tuple[str, ...], match: str
) -> None:
    reference: list[
        ns.extractors.BipolarReference | ns.extractors.CommonAverageReference
    ] = [
        ns.extractors.BipolarReference(ch_types=bipolar_types),
        ns.extractors.CommonAverageReference(ch_types=car_types),
    ]
    with pytest.raises(ValueError, match=match):
        ns.extractors.IeegExtractor(picks=("seeg", "ecog"), reference=reference)


def test_car_ref_rejects_ineligible_ch_types() -> None:
    with pytest.raises(ValueError, match="ch_types must be among"):
        ns.extractors.CommonAverageReference(ch_types=("meg",))


def test_car_ref() -> None:
    """CommonAverageReference references each channel type to its own per-type
    average independently.

    Groups are offset in opposite directions so a global CAR would produce wrong
    values, ensuring the per-type isolation is verified by the value check.
    """
    seeg_names = ["A1", "A2", "A3"]
    ecog_names = ["G1", "G2", "G3", "G4"]
    ch_names = seeg_names + ecog_names
    ch_types = ["seeg"] * len(seeg_names) + ["ecog"] * len(ecog_names)
    sfreq = 100.0
    rng = np.random.RandomState(0)
    data = rng.randn(len(ch_names), int(sfreq * 2))
    data[: len(seeg_names)] += 5.0
    data[len(seeg_names) :] -= 5.0
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types=ch_types)
    raw = mne.io.RawArray(data, info)

    extractor = ns.extractors.IeegExtractor(
        picks=("seeg", "ecog"),
        reference=ns.extractors.CommonAverageReference(),
    )
    result = extractor._preprocess_raw(
        raw.copy(), tp.cast(etypes.MneRaw, SimpleNamespace(frequency=sfreq))
    )

    seeg_data = data[: len(seeg_names)]
    ecog_data = data[len(seeg_names) :]
    expected_seeg = seeg_data - seeg_data.mean(axis=0, keepdims=True)
    expected_ecog = ecog_data - ecog_data.mean(axis=0, keepdims=True)

    seeg_idx = [result.ch_names.index(n) for n in seeg_names]
    ecog_idx = [result.ch_names.index(n) for n in ecog_names]
    np.testing.assert_array_almost_equal(result.data[seeg_idx], expected_seeg, decimal=5)
    np.testing.assert_array_almost_equal(result.data[ecog_idx], expected_ecog, decimal=5)


@pytest.mark.parametrize(
    "extractor_cls,match",
    [
        (ns.extractors.MegExtractor, "CommonAverageReference is not supported for MEG"),
        (ns.extractors.EmgExtractor, "CommonAverageReference is not supported for EMG"),
    ],
)
@pytest.mark.parametrize("as_list", [False, True])
def test_car_ref_not_supported(extractor_cls: type, match: str, as_list: bool) -> None:
    """CommonAverageReference raises at instantiation for channel types that don't
    support it."""
    with pytest.raises(ValueError, match=match):
        if as_list:
            extractor_cls(
                reference=[ns.extractors.CommonAverageReference(ch_types=("eeg",))]
            )
        else:
            extractor_cls(reference=ns.extractors.CommonAverageReference())


def test_overlap() -> None:
    event_start = 10.0
    event_duration = 6.0
    segment_start = 8.0
    segment_duration = 7.0
    # Test case: overlap exists
    expected_overlap_start = 10.0
    expected_overlap_duration = 5.0
    assert _overlap(event_start, event_duration, segment_start, segment_duration) == (
        expected_overlap_start,
        expected_overlap_duration,
    )
    # Test case: no overlap
    assert _overlap(event_start, event_duration, 20.0, 3.0) == (20.0, 0.0)


def test_drop_bad_channels(test_data_path: Path, tmp_path: Path) -> None:
    events = ns.Study(name="Test2024Eeg", path=test_data_path).run()
    cache = tmp_path / "cache"
    # Check bad channels present
    extractor = ns.extractors.EegExtractor(
        frequency=100.0,
        filter=(None, 20.0),
        drop_bads=False,
        infra={"folder": cache},  # type: ignore
    )
    events_ = extract_events(events, types=extractor.event_types)
    ta = next(iter(extractor._get_data(events_)))  # type: ignore
    assert ta.header is not None
    ch_names = set(ta.header["ch_names"].split(","))
    assert {"Fp1", "Fpz"} < ch_names
    # Check bad channels dropped
    extractor = ns.extractors.EegExtractor(
        frequency=100.0,
        filter=(None, 20.0),
        drop_bads=True,
        infra={"folder": cache},  # type: ignore
    )
    events_ = extract_events(events, types=extractor.event_types)
    ta = next(iter(extractor._get_data(events_)))  # type: ignore
    assert ta.header is not None
    ch_names = set(ta.header["ch_names"].split(","))
    assert {"Fp1", "Fpz"} & ch_names == set()


def test_pick_channel_names(test_data_path: Path, tmp_path: Path) -> None:
    events = ns.Study(name="Test2024Eeg", path=test_data_path).run()
    cache = tmp_path / "cache"
    # Check that picks allows list of channel names
    extractor = ns.extractors.EegExtractor(
        frequency=100.0,
        filter=(None, 20.0),
        picks=("Fp1", "Fpz", "Fp2"),
        infra={"folder": cache},  # type: ignore
    )
    events_ = extract_events(events, types=extractor.event_types)
    ta = next(iter(extractor._get_data(events_)))  # type: ignore
    assert ta.header is not None
    assert {"Fp1", "Fpz", "Fp2"} == set(ta.header["ch_names"].split(","))
    # Check that it works with drop_bads
    extractor = ns.extractors.EegExtractor(
        frequency=100.0,
        filter=(None, 20.0),
        picks=("Fp1", "Fpz", "Fp2"),
        drop_bads=True,  # bads = ["Fp1", "Fpz"]
        infra={"folder": cache},  # type: ignore
    )
    events_ = extract_events(events, types=extractor.event_types)
    ta = next(iter(extractor._get_data(events_)))  # type: ignore
    assert ta.header is not None
    assert {"Fp2"} == set(ta.header["ch_names"].split(","))


def test_fake_meg_study() -> None:
    # TODO: replace this test with the standard info test when PR is merged
    loader = ns.Study(
        name="Fake2025Meg",
        path=ns.CACHE_FOLDER,
        query="subject_index < 1",
    )
    events = loader.run()
    assert set(events.type) == {
        "Meg",
        "Stimulus",
        "Text",
        "Word",
        "Audio",
        "Image",
        "Sentence",
    }


def test_fake_fmri_study() -> None:
    # TODO: replace this test with the standard info test when PR is merged
    loader = ns.Study(
        name="Fake2025Fmri",
        path=ns.CACHE_FOLDER,
        query="timeline_index < 1",
    )
    events = loader.run()
    try:
        nii = etypes.Fmri.from_dict(events.loc[0]).read()
    except (requests.exceptions.HTTPError, requests.exceptions.ConnectTimeout, OSError):
        pytest.skip("Atlas unreachable")
    assert nii.shape == (91, 109, 91, 80)
    assert set(events.type) == {"Fmri", "Text", "Word", "Audio", "Image"}


def test_hrf() -> None:
    sentence = "This is a sentence for the unit tests"
    events_list = []
    for timeline in ("foo", "bar"):
        for i in range(len(sentence)):
            events_list.append(
                dict(
                    type="Word",
                    text=sentence[i],
                    start=i,
                    duration=i + 1,
                    timeline=timeline,
                )
            )
    events = pd.DataFrame(events_list)

    # Working example
    extractor: tp.Any = dict(name="WordLength", frequency=100.0, aggregation="sum")
    hrf = ns.extractors.neuro.HrfConvolve(
        extractor=extractor,
        frequency=0.5,
    )

    # Prepare is compulsory
    with pytest.raises(ValueError):
        hrf(events.query('timeline=="foo"'), start=5, duration=5.0)

    hrf.prepare(events)
    hrf(events.query('timeline=="foo"'), start=5, duration=5.0)
    # TODO add numerical test to compare against manual implementation?

    # TODO add error if no prepare

    # raise if events from heterogeneous timelines
    # FIXME should be an error at BaseExtractor level
    # with pytest.raises(ValueError):
    #     hrf(events, start=5, duration=5.)

    # Cannot make apply to static extractors
    with pytest.raises(ValueError):
        feature_: tp.Any = dict(name="WordLength")
        ns.extractors.neuro.HrfConvolve(
            extractor=feature_,
            frequency=0.5,
        )

    # raises if no cache
    with pytest.raises(ValueError):
        infra: tp.Any = dict(keep_in_ram=None, folder=None)
        ns.extractors.neuro.HrfConvolve(
            extractor=extractor,
            frequency=0.5,
            infra=infra,
        )


def test_fmri_space_selection(tmp_path: Path) -> None:
    """Verify query-based space/preproc selection (no auto selection).

    Query *semantics* are covered in test_eventquery; here we only check that
    FmriExtractor wires the query in, guards ambiguity, and reports no matches.
    """
    _mk = test_etypes.make_fmri_event
    mni = "MNI152NLin2009cAsym"
    t1w, mni_ev, fsavg = (
        _mk(tmp_path, space="T1w"),
        _mk(tmp_path, space=mni),
        _mk(tmp_path, space="fsaverage"),
    )
    events = [t1w, mni_ev, fsavg]
    window: tp.Any = dict(start=0.0, duration=1.0)  # dummy -- we test space filtering

    feat = ns.extractors.FmriExtractor(query=f'space == "{mni}"')
    assert feat._get_relevant_events(events, trigger=None, **window) == [mni_ev]

    feat = ns.extractors.FmriExtractor()
    single = [_mk(tmp_path, space="T1w")]
    assert feat._get_relevant_events(single, trigger=None, **window) == single

    feat = ns.extractors.FmriExtractor()
    with pytest.raises(ValueError, match="Multiple spaces"):
        feat._get_relevant_events(events, trigger=None, **window)

    _surf5: tp.Any = {"name": "SurfaceProjector", "mesh": "fsaverage5"}
    feat = ns.extractors.FmriExtractor(projection=_surf5)
    with pytest.raises(ValueError, match="Multiple spaces"):
        feat._get_relevant_events(events, trigger=None, **window)

    feat = ns.extractors.FmriExtractor(query='space == "nonexistent"')
    with pytest.raises(ValueError, match="Available spaces:.*available preprocs:"):
        feat.prepare(events)


@pytest.mark.parametrize(
    "start,duration",
    [(26.0037, 7.0), (25.9978, 7.0), (28.717, 7.0), (7.0, 6.0), (9.0, 6.0)],
)
def test_fmri_window_keeps_last_volume(
    tmp_path: Path, start: float, duration: float
) -> None:
    """Windows must not zero-fill their last slot: half-integer number of volumes
    (7 s at TR 2 s, onsets from BOLD5000), and starts on a half-TR tie (which an
    end-only crop margin would still truncate)."""
    tr, n_vols = 2.0, 60
    data = np.broadcast_to(
        np.arange(n_vols, dtype=np.float32) * tr + 1000.0, (2, 2, 2, n_vols)
    ).copy()
    fp = tmp_path / "bold.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), fp)
    fmri = etypes.Fmri(
        start=0.0, timeline="tl", filepath=str(fp), frequency=1 / tr, subject="s1"
    )
    feat = ns.extractors.FmriExtractor(cleaning=None)
    feat.prepare([fmri])
    out = feat([fmri], start=start, duration=duration).numpy()[0, 0, 0]
    assert out.shape == (round(duration / tr),)
    assert (out > 0).all(), out
    np.testing.assert_array_equal(np.diff(out), tr)


def test_mask_projector_subcortical_excludes_ventricles(monkeypatch: tp.Any) -> None:
    from nilearn import datasets

    labels = [
        "Background",
        "Left Cerebral White Matter",
        "Left Cerebral Cortex ",
        "Left Lateral Ventricle",
        "Left Thalamus",
        "Brain-Stem",
        "Right Lateral Ventricle",
        "Right Putamen",
    ]
    maps = nib.Nifti1Image(np.arange(8, dtype=float).reshape(2, 2, 2), np.eye(4))
    atlas = SimpleNamespace(labels=labels, maps=maps)
    monkeypatch.setattr(datasets, "fetch_atlas_harvard_oxford", lambda *_: atlas)
    mask = ns.extractors.neuro.MaskProjector(mask="subcortical").get_mask().get_fdata()
    kept = sorted(labels[int(v)] for v in np.unique(mask) if v)
    assert kept == ["Left Thalamus", "Right Putamen"]


def test_fmri_smoothing(test_data_path: Path) -> None:
    study = ns.Study(
        name="Test2023Fmri",
        path=test_data_path,
        query="timeline_index<1",
    ).run()
    event = study.query('type=="Fmri"').iloc[:1]

    raw = ns.extractors.FmriExtractor(cleaning=None)
    smoothed = ns.extractors.FmriExtractor(fwhm=6.0, cleaning=None)

    data_raw = raw(event, start=0.0, duration=20.0).numpy()
    data_smooth = smoothed(event, start=0.0, duration=20.0).numpy()

    assert data_raw.shape == data_smooth.shape
    assert not np.allclose(data_raw, data_smooth), "Smoothing should change the data"
    assert np.std(data_smooth) < np.std(data_raw), "Smoothing should reduce variance"


def test_spikes_extractor(tmp_path: Path) -> None:
    import h5py  # type: ignore[import-untyped]

    n_units = 5
    sfreq = 50.0
    duration = 10.0
    fp = tmp_path / "spikes.nwb"
    rng = np.random.RandomState(42)
    all_spike_times: list[np.ndarray] = []
    spike_times_index: list[int] = []
    cumulative = 0
    for _ in range(n_units):
        n_spikes = rng.randint(20, 100)
        times = np.sort(rng.uniform(0, duration, size=n_spikes))
        all_spike_times.append(times)
        cumulative += n_spikes
        spike_times_index.append(cumulative)

    with h5py.File(fp, "w") as f:
        units = f.create_group("units")
        units.create_dataset("id", data=np.arange(n_units))
        units.create_dataset("spike_times", data=np.concatenate(all_spike_times))
        units.create_dataset("spike_times_index", data=np.array(spike_times_index))
        units.create_dataset("electrodes", data=np.arange(n_units))
        electrodes = f.create_group("general/extracellular_ephys/electrodes")
        electrodes.create_dataset("id", data=np.arange(n_units))

    event = dict(
        type="Spikes",
        start=0.0,
        duration=duration,
        frequency=sfreq,
        timeline="spikes_tl",
        filepath=str(fp),
        subject="sub-01",
    )

    extractor = ns.extractors.SpikesExtractor()
    data = extractor(event, start=0.0, duration=5.0)
    assert data.shape[0] == n_units
    assert data.shape[1] == int(5.0 * sfreq)
    assert data.max() > 0

    extractor = ns.extractors.SpikesExtractor(frequency=25.0)
    data = extractor(event, start=0.0, duration=5.0)
    assert data.shape[0] == n_units
    assert data.shape[1] == int(5.0 * 25.0)
    assert data.max() > 0

    extractor = ns.extractors.SpikesExtractor(baseline=(0.0, 1.0))
    data_bl = extractor(event, start=1.0, duration=3.0)
    assert data_bl.shape == (n_units, int(3.0 * sfreq))

    extractor = ns.extractors.SpikesExtractor(clamp=0.5)
    data_cl = extractor(event, start=0.0, duration=5.0)
    assert data_cl.abs().max() <= 0.5


# ---------------------------------------------------------------------------
# NaN/inf replacement in MneRaw
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fill_non_finite", [None, 0.0, -999.0])
def test_fill_non_finite(tmp_path: Path, fill_non_finite: float | None) -> None:
    sfreq = 100.0
    n_times = 200
    data = np.random.randn(3, n_times).astype(np.float32)
    data[0, 50] = np.nan
    data[1, 100] = np.inf
    data[2, 150] = -np.inf
    info = mne.create_info([f"CH{i}" for i in range(3)], sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    fp = tmp_path / "nan_test_raw.fif"
    raw.save(str(fp), overwrite=True, verbose=False)

    event = ns.events.Event.from_dict(
        dict(
            type="Eeg",
            start=0.0,
            duration=n_times / sfreq,
            frequency=sfreq,
            timeline="t",
            filepath=str(fp),
            subject="sub-01",
        )
    )
    extractor = ns.extractors.EegExtractor(
        frequency=sfreq, fill_non_finite=fill_non_finite
    )
    tensor = torch.as_tensor(extractor(event, start=0.0, duration=n_times / sfreq).data)
    if fill_non_finite is None:
        assert not torch.all(torch.isfinite(tensor))
    else:
        assert torch.all(torch.isfinite(tensor))
        if fill_non_finite != 0.0:
            assert (tensor == fill_non_finite).any()


# ---------------------------------------------------------------------------
# ChannelPositions.build include_ref_eeg override for non-EEG
# ---------------------------------------------------------------------------


def test_channel_positions_build_include_ref_override() -> None:
    """build() overrides include_ref_eeg to False for MEG extractors."""
    meg = ns.extractors.MegExtractor()
    ch_pos = ns.extractors.ChannelPositions(
        neuro=meg,
        include_ref_eeg=False,
        n_spatial_dims=3,
    )
    built = ch_pos.build(meg)
    assert built.include_ref_eeg is False


# ---------------------------------------------------------------------------
# MEG + n_spatial_dims=2 is rejected
# ---------------------------------------------------------------------------


def test_channel_positions_meg_2d_rejected() -> None:
    """ChannelPositions rejects n_spatial_dims=2 for MegExtractor."""
    meg = ns.extractors.MegExtractor()
    with pytest.raises(
        NotImplementedError, match="n_spatial_dims=2 is not supported for MEG"
    ):
        ns.extractors.ChannelPositions(neuro=meg, n_spatial_dims=2)


# ---------------------------------------------------------------------------
# FmriCleaner.ensure_finite is honored when other cleaning is disabled
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ensure_finite", [True, False])
def test_fmri_cleaner_ensure_finite(ensure_finite: bool) -> None:
    """ensure_finite must apply even with detrend/standardize/filters all off."""
    data = np.random.randn(3, 50).astype(np.float32)
    data[0, 10] = np.nan
    data[1, 20] = np.inf
    data[2, 30] = -np.inf

    cleaner = ns.extractors.FmriCleaner(
        detrend=False, standardize=False, ensure_finite=ensure_finite
    )
    cleaned = cleaner.clean(data, t_r=1.0)

    assert cleaned.shape == data.shape
    assert cleaned.dtype == data.dtype
    if ensure_finite:
        assert np.isfinite(cleaned).all()
    else:
        assert not np.isfinite(cleaned).all()


def test_fmri_cleaner_no_filter_runs_without_bandpass() -> None:
    """Default ``filter=None`` must disable bandpass, not crash nilearn.

    nilearn's ``signal.clean`` accepts ``filter`` in {"butterworth", "cosine",
    False}; ``None`` raises "Filter method None not implemented". The default
    cleaner (detrend/standardize on, no filter) must still run -- it maps
    ``None`` to ``False`` (no bandpass; detrend/standardize still apply).
    """
    data = np.random.randn(4, 60).astype(np.float32)
    cleaner = ns.extractors.FmriCleaner()  # detrend+standardize on, filter=None
    assert cleaner.filter is None
    cleaned = cleaner.clean(data, t_r=2.0)
    assert cleaned.shape == data.shape
    assert np.isfinite(cleaned).all()


def test_fmri_cleaner_bandpass_without_filter_raises() -> None:
    """A high_pass/low_pass cutoff with ``filter=None`` must fail loudly.

    ``filter=None`` maps to nilearn ``filter=False`` (no filtering), so a cutoff
    without an explicit filter would be silently dropped -- reject it instead.
    """
    import pydantic

    with pytest.raises(pydantic.ValidationError):
        ns.extractors.FmriCleaner(high_pass=0.01)
    with pytest.raises(pydantic.ValidationError):
        ns.extractors.FmriCleaner(low_pass=0.1)
    # With an explicit filter the bandpass is honoured (no error).
    assert ns.extractors.FmriCleaner(high_pass=0.01, filter="butterworth").filter == (
        "butterworth"
    )
