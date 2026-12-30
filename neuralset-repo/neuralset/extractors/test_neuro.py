# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import json
import operator
import pickle
import sys
import threading
import time
import typing as tp
from pathlib import Path
from types import SimpleNamespace

import h5py  # type: ignore[import-untyped]
import mne
import nibabel as nib
import numpy as np
import pandas as pd
import pydantic
import pytest
import requests
import sklearn
import sklearn.preprocessing
import torch
import yaml
from exca import ConfDict
from exca.cachedict import DumpContext
from scipy import sparse

import neuralset as ns
from neuralset import quantize
from neuralset.base import TimedArray
from neuralset.events import etypes, test_etypes
from neuralset.events.utils import extract_events
from neuralset.extractors import batch_transforms as bt
from neuralset.extractors import neuro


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
    stds = np.unique(np.std(data, axis=1))
    expected = [0] + [0.948] * (len(stds) - 1)
    msg = "stds: 0 (no data) or close to 1 (reduced)"
    np.testing.assert_array_almost_equal(stds, expected, decimal=3, err_msg=msg)
    val = next(iter(feature2.infra.cache_dict._ram_data.values()))
    assert isinstance(val, neuro.FmriTimedArray)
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
                "resampling_target": "labels",  # atlas grid: every parcel has a row
            }
            feature3 = ns.extractors.FmriExtractor(
                projection=projection,
                infra=infra,
            )
            data = feature3(event, start=0.0, duration=20).numpy()
            assert data.shape == (64 if name == "difumo" else 100, 10)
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
    assert list(cached_extractor.infra.cache_dict) == [
        "Test2023Fmri/sub-0.nii.gz_0.000_20.000"
    ], "cache uid must be study-relative, not an absolute path"
    # no-projection volumetric: header has affine, to_native works
    cached_val = next(iter(cached_extractor.infra.cache_dict._ram_data.values()))
    assert isinstance(cached_val, neuro.FmriTimedArray)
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


def test_meg(test_data_path: Path, tmp_path: Path) -> None:
    cache_path = tmp_path / "cache"
    meg_data = test_data_path / "Test2023Meg"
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
    assert extractor._missing_default[""][0].shape == (19,)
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
        (60.0, None),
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
    if l_freq is not None and l_freq >= frequency / 2:
        assert (
            "Highpass filter cutoff frequency is higher than or equal to the Nyquist frequency."
            in caplog.text
        )
        assert ta.header["highpass"] == 0.0
    else:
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


def test_notch_filter_skips_harmonics_at_nyquist(caplog) -> None:
    # 200 Hz stored with float noise (as in some EDFs): no 100 Hz notch
    info = mne.create_info(["a"], sfreq=200.00000000000003, ch_types="seeg")
    raw = mne.io.RawArray(np.random.default_rng(0).normal(size=(1, 2000)), info)
    with caplog.at_level("INFO"):
        ns.extractors.neuro.MneRaw._notch_filter(raw, [50.0, 60.0], 1)
    assert "notch_freqs=[50.0, 60.0]" in caplog.text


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

    def extract(filter_: tuple[float, float] | None) -> neuro.MneTimedArray:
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
    assert envelope.min() >= 0.0
    assert envelope[2500:3500].mean() == pytest.approx(1e-3, rel=0.05), (
        "emg channels must be enveloped, outside apply_hilbert's default 'data' picks"
    )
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


def _scale_raw(raw: mne.io.Raw, factor: float) -> mne.io.Raw:
    raw._data *= factor
    return raw


def test_raw_preprocessing(tmp_path: Path) -> None:
    info = mne.create_info(["Fz", "Cz"], sfreq=100.0, ch_types="eeg")
    fif = tmp_path / "x-raw.fif"
    mne.io.RawArray(np.random.default_rng(0).normal(size=(2, 300)), info).save(fif)
    event = etypes.Eeg.from_dict(
        dict(
            start=0.0,
            duration=3.0,
            timeline="t",
            filepath=str(fif),
            type="Eeg",
            subject="s",
        )
    )
    step: tp.Any = {"name": f"{__name__}._scale_raw", "params": {"factor": 3.0}}
    plain = ns.extractors.EegExtractor()
    scaled = ns.extractors.EegExtractor(raw_preprocessing=[step])
    ref = next(iter(plain._get_data([event]))).data
    np.testing.assert_allclose(next(iter(scaled._get_data([event]))).data, 3 * ref)
    # the function's source is in the cache uid, and a dumped config (which
    # carries code_hash) validates back: exca clones extractors through dumps
    assert scaled.raw_preprocessing[0].code_hash in scaled.infra.uid()
    assert (
        ns.extractors.EegExtractor(**scaled.model_dump()).infra.uid()
        == scaled.infra.uid()
    )
    with pytest.raises(pydantic.ValidationError):
        ns.extractors.EegExtractor(
            raw_preprocessing=[tp.cast(tp.Any, {"name": "no.such.fn"})]
        )
    with pytest.raises(TypeError, match="returned None"):
        bad = ns.extractors.EegExtractor(
            raw_preprocessing=[tp.cast(tp.Any, {"name": "builtins.print"})]
        )
        next(iter(bad._get_data([event])))


def _eeg_event(tmp_path: Path, montage: str | None = None) -> etypes.Eeg:
    names = ["Fz", "Cz", "Pz", "C3", "C4", "Oz"]
    info = mne.create_info(names, sfreq=100.0, ch_types="eeg")
    raw = mne.io.RawArray(np.random.default_rng(0).normal(size=(6, 300)), info)
    if montage is not None:
        raw.set_montage(montage)
    fif = tmp_path / "x-raw.fif"
    raw.save(fif)
    fields = dict(start=0.0, duration=3.0, timeline="t", type="Eeg", subject="s")
    return etypes.Eeg.from_dict({**fields, "filepath": str(fif)})


def test_raw_preprocessing_applies_to_spectrograms(tmp_path: Path) -> None:
    event = _eeg_event(tmp_path)
    step: tp.Any = {"name": f"{__name__}._scale_raw", "params": {"factor": 3.0}}
    kwargs: tp.Any = dict(frequency=10.0, raw_frequency=100.0, log=False)
    plain = ns.extractors.EegSpectrogram(**kwargs)
    scaled = ns.extractors.EegSpectrogram(raw_preprocessing=[step], **kwargs)
    ref = next(iter(plain._get_data([event]))).data
    out = next(iter(scaled._get_data([event]))).data
    np.testing.assert_allclose(out, 9 * ref, rtol=1e-4)  # power of the scaled signal


def test_raw_preprocessing_documented_csd_example(tmp_path: Path) -> None:
    # CSD changes the channels' type, which the default picks would leave out
    event = _eeg_event(tmp_path, montage="standard_1020")
    csd: tp.Any = {"name": "mne.preprocessing.compute_current_source_density"}
    assert "picks" in (ns.extractors.MneRaw.__doc__ or "").split(csd["name"])[1][:200]
    extractor = ns.extractors.EegExtractor(picks=("csd",), raw_preprocessing=[csd])
    assert next(iter(extractor._get_data([event]))).data.shape[0] == 6


def test_iir_filter_has_no_minimum_length(tmp_path: Path) -> None:
    # a 0.1 Hz FIR highpass needs 33 s, longer than both segments; an IIR has no minimum
    sfreq = 200.0
    info = mne.create_info(["Fz", "Cz"], sfreq=sfreq, ch_types="eeg")
    fif = tmp_path / "short-raw.fif"
    rng = np.random.default_rng(0)
    raws = [
        mne.io.RawArray(rng.standard_normal((2, int(d * sfreq))) + 1.0, info)
        for d in (5, 1)
    ]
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
    iir = {"order": 3, "ftype": "butter", "output": "sos"}
    extractor = ns.extractors.EegExtractor(
        filter=(0.1, 40.0), filter_method="iir", iir_params=iir
    )
    ta = next(iter(extractor._get_data([event])))
    cutoffs = (ta.header["highpass"], ta.header["lowpass"])
    assert cutoffs == (0.1, 40.0), "same cutoffs for every recording"
    data = np.asarray(ta.data)
    assert np.isfinite(data).all()
    assert abs(data.mean()) < 0.1, (
        "the highpass must remove the 1.0 offset of every segment"
    )
    raw = mne.io.read_raw_fif(fif, preload=True, verbose=False)
    seg = raw.get_data()[:, : int(5 * sfreq)]
    kw = {"method": "iir", "iir_params": dict(iir), "phase": "zero", "verbose": False}
    expected = mne.filter.filter_data(seg, sfreq, 0.1, 40.0, **kw)
    msg = "expected MNE's zero-phase (forward-backward) Butterworth, on each segment"
    np.testing.assert_allclose(data[:, : seg.shape[1]], expected, atol=1e-5, err_msg=msg)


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

    # window, no baseline correction
    extractor = ns.extractors.MegExtractor(frequency=sfreq, baseline=None)
    no_bl_data = extractor(event, start=start, duration=duration)

    # baseline only
    extractor = ns.extractors.MegExtractor(frequency=sfreq, baseline=None)
    bl_data = extractor(event, start=start + tmin, duration=tmax - tmin)

    # window, baseline-corrected
    extractor = ns.extractors.MegExtractor(frequency=sfreq, baseline=(tmin, tmax))
    bl_norm_data = extractor(event, start=start, duration=duration)

    # larger window, no baseline correction
    extractor = ns.extractors.MegExtractor(frequency=sfreq, baseline=None)
    no_bl_full_data = extractor(
        event, start=start + tmin, duration=max(duration, tmax) - tmin
    )

    # all of them must match
    assert no_bl_data.shape == bl_norm_data.shape
    bl_len = int(sfreq * (tmax - tmin))
    assert bl_data.shape[1] == bl_len
    assert torch.allclose(bl_data, no_bl_full_data[:, :bl_len])
    bl_norm_data2 = no_bl_data - bl_data.mean(dim=1, keepdim=True)
    np.testing.assert_almost_equal(bl_norm_data.numpy(), bl_norm_data2.numpy(), decimal=6)


_IEEG_SFREQ = 100.0
_IEEG_START = 2.0
_IEEG_DURATION = 1.0
_IEEG_BASELINE = (-0.2, 0.0)
_IEEG_HIGH_GAMMA: dict[str, tp.Any] = dict(
    frequency=_IEEG_SFREQ, filter=(70.0, 150.0), apply_hilbert=True
)


@functools.cache
def _ieeg_baseline_case(test_data_path: Path) -> tuple[tp.Any, np.ndarray]:
    """An Ieeg event and its unnormalized window, baseline included."""
    events = ns.Study(name="Test2025Ieeg", path=test_data_path).run()
    event = ns.events.Event.from_dict(events.loc[events.type == "Ieeg"].iloc[0])
    extractor = ns.extractors.IeegExtractor(**_IEEG_HIGH_GAMMA)
    full_data = extractor(
        event,
        start=_IEEG_START + _IEEG_BASELINE[0],
        duration=_IEEG_DURATION - _IEEG_BASELINE[0],
    ).numpy()
    full_data.flags.writeable = False
    return event, full_data


@pytest.mark.parametrize(
    "mode",
    ["mean", "ratio", "logratio", "percent", "zscore", "zlogratio"],
)
def test_ieeg_baseline_mode_matches_mne(
    mode: neuro.BaselineMode, test_data_path: Path
) -> None:
    event, full_data = _ieeg_baseline_case(test_data_path)
    baseline = _IEEG_BASELINE
    times = (
        baseline[0] + (np.arange(full_data.shape[-1], dtype=float) + 0.5) / _IEEG_SFREQ
    )
    rescaled = mne.baseline.rescale(
        full_data, times, baseline, mode=mode, copy=True, verbose=False
    )
    expected = rescaled[:, round(-baseline[0] * _IEEG_SFREQ) :]  # cropped to the window
    extractor = ns.extractors.IeegExtractor(
        **_IEEG_HIGH_GAMMA, baseline=baseline, baseline_mode=mode
    )
    actual = extractor(event, start=_IEEG_START, duration=_IEEG_DURATION).numpy()
    atol = 1e-6 * np.nanmax(np.abs(expected))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=atol, err_msg="vs MNE")


def test_ieeg_baseline(test_data_path: Path) -> None:
    event, _ = _ieeg_baseline_case(test_data_path)
    extractor = ns.extractors.IeegExtractor(
        frequency=100.0, baseline=(-0.2, 0.0), baseline_mode="percent"
    )
    first = extractor(event, start=2.0, duration=1.0)
    second = extractor(event, start=2.0, duration=1.0)
    assert torch.equal(first, second), "rescaling must not modify the RAM cache"
    raw = ns.extractors.IeegExtractor(frequency=100.0)(event, start=2.0, duration=1.0)
    extractor = ns.extractors.IeegExtractor(frequency=100.0, baseline=(0.0, 0.001))
    out = extractor(event, start=2.0, duration=1.0)
    torch.testing.assert_close(out, raw - raw[:, :1], msg="a one-sample baseline")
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

    # no preprocessing
    extractor = ns.extractors.FnirsExtractor(frequency=sfreq, baseline=None)
    data = extractor(event, start=start, duration=duration)
    assert data.shape == (32, sfreq * duration)

    # with preprocessing (the montage-dependent steps need a montage in Test2024Fnirs)
    extractor = ns.extractors.FnirsExtractor(
        frequency=sfreq,
        baseline=(0.0, 1.0),
        filter=(0.05, 2.5),  # 0.01 Hz highpass: 330 s FIR > the 100 s recording
    )
    preproc_data = extractor(event, start=start, duration=duration)
    assert preproc_data.shape == (32, sfreq * duration)
    with pytest.raises(ValueError, match="does not apply"):
        ns.extractors.FnirsExtractor(notch_filter=50.0)


def test_cache(test_data_path: Path, tmp_path: Path) -> None:
    # FIXME: the cache fails with several recordings (meg, fmri) in one timeline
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
                kwargs.pop("cache")  # TODO: fmri runs uncached (meg uses infra below)
                if "Fmri" in study:
                    kwargs.pop("filter")
                if cond is meg:
                    kwargs["infra"] = {"folder": cache}

                extractor = cond["extractor"](**kwargs)
                data = extractor(segment.events, segment.start, segment.duration)
                assert np.array_equal(data.shape, cond["shape"])
                assert data.max() > 0

        # Pulse: no reader needed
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
        data = extractor(events, start=0.0, duration=cond["duration"])
        assert np.array_equal(data.shape, [1])

        # extractor: reader needed
        for cache in (None, tmp_path / "cache"):
            for filtr in (None, (None, 30.0)):
                kwargs = dict(cache=cache, filter=filtr)
                kwargs.pop("cache")  # TODO: fmri runs uncached (meg uses infra below)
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
        "filter_method",
        "iir_params",
        "event_types",
        "scale_factor",
        "reference",
        "infra",  # for version
        "fill_non_finite",
        "store_dtype",
        "apply_sss",
        "compensation_grade",
        "whitening",
        "raw_preprocessing",
    }


@pytest.mark.parametrize("apply_proj", (True, False))
def test_epoch_correct(apply_proj: bool) -> None:
    # download the first time
    events = ns.Study(name="Mne2013Sample", path=ns.CACHE_FOLDER).run()
    NUM = 12

    # segments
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

    # reference: mne.Epochs
    start = time.time()
    meg_event = events.loc[events.type == "Meg"].iloc[0]
    stims = events.loc[events.type == "Stimulus"]
    stims = stims.iloc[:NUM, :]
    raw = etypes.Meg.from_dict(meg_event).read()
    mne_events = np.ones((len(stims), 3), dtype=int)
    mne_events[:, 0] = stims.start * raw.info["sfreq"]
    raw = raw.pick(("meg",))
    epochs = mne.Epochs(
        raw, mne_events, tmin=0.0, tmax=1.0, baseline=None, proj=apply_proj
    )
    data = epochs.get_data()
    timing["epochs"] = time.time() - start

    # speed and correctness
    ratio = timing["dataloader"] / timing["epochs"]
    assert ratio < 15, f"dataloader is too slow {timing}"
    meg = batch.data["Meg"].cpu().numpy()
    np.testing.assert_almost_equal(meg / data[:, :, :-1], np.ones(meg.shape), decimal=3)


def test_meg_whitening() -> None:
    rng = np.random.default_rng(0)
    data = rng.normal(size=(4, 1000)) + 3 * rng.normal(size=(1, 1000))  # a shared field
    names = [f"MEG 01{k}1" for k in range(1, 5)]
    raw = mne.io.RawArray(data, mne.create_info(names, 100.0, "mag"))
    event = tp.cast(etypes.MneRaw, SimpleNamespace(frequency=100.0))
    cases: list[tuple[tp.Literal["all"] | float, int]] = [("all", 1000), (5.0, 500)]
    for duration, stop in cases:
        whitening = neuro.Whitening(shrinkage=1e-6, duration=duration)
        extractor = ns.extractors.MegExtractor(whitening=whitening)
        out = extractor._preprocess_raw(raw.copy(), event).data
        msg = f"not whitened over duration={duration}"
        np.testing.assert_allclose(
            np.cov(out[:, :stop]), np.eye(4), atol=1e-4, err_msg=msg
        )
    for duration, stop in ((0.001, 0), (0.01, 1)):
        extractor = ns.extractors.MegExtractor(
            whitening=neuro.Whitening(duration=duration)
        )
        match = f"whitening.duration={duration}s gives {stop} samples at 100.0 Hz"
        with pytest.raises(ValueError, match=match + "; need at least 2"):
            extractor._preprocess_raw(raw.copy(), event)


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


@pytest.mark.parametrize("channel_order", ["unique", "per_recording"])
def test_unique_channels_ieeg(
    channel_order: neuro.ChannelOrder,
    test_data_path: Path,
) -> None:
    events = ns.Study(
        name="Test2025Ieeg",
        path=test_data_path,
        query="subject_index<2",
    ).run()

    ieeg = ns.extractors.IeegExtractor(channel_order=channel_order)
    ieeg.prepare(events)

    assert len(ieeg._channels) == 61
    assert ieeg._max_channel_slots() == (61 if channel_order == "unique" else 51)


@pytest.mark.parametrize("channel_order", ["unique", "per_recording"])
def test_batch_size_unique_channels_ieeg(
    channel_order: neuro.ChannelOrder,
    test_data_path: Path,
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

    output_shape = 61 if channel_order == "unique" else 51
    assert batch.shape[1] == output_shape


def test_channel_order_per_recording(test_data_path: Path) -> None:
    events = ns.Study(
        name="Test2025Ieeg",
        path=test_data_path,
        query="subject_index<2",
    ).run()
    ieeg = ns.extractors.IeegExtractor(
        channel_order="per_recording", batch_transform=bt.BatchNormalization()
    )
    ch_pos = ns.extractors.ChannelPositions(
        neuro=ieeg, event_types="Ieeg", n_spatial_dims=3, normalize=None
    )
    segmenter = ns.dataloader.Segmenter(
        start=0.0,
        duration=1.0,
        trigger_query="type=='Ieeg'",
        extractors=dict(ieeg=ieeg, pos=ch_pos),
    )
    dset = segmenter.apply(events)
    dset.prepare()

    assert [dset[i].data["ieeg"].shape[1] for i in range(len(dset))] == [51, 11]
    batch = dset.load_all()
    assert batch.data["ieeg"].shape[1] == 51
    assert batch.data["ieeg"][1, :11].any(dim=-1).all()
    assert not batch.data["ieeg"][1, 11:].any()
    std = batch.data["ieeg"][:, :11].std(dim=-1, unbiased=False)
    torch.testing.assert_close(std, torch.ones_like(std), msg="batch_transform skipped")
    assert (batch.data["pos"][1, 11:] == ch_pos.INVALID_VALUE).all()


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

    ta = neuro.MneTimedArray.from_native(raw_in)
    _assert_raw_equal(ta.to_native(), raw_in)

    opm = mne.io.constants.FIFF.FIFFV_COIL_QUSPIN_ZFOPM_MAG2
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types="mag")
    with info._unlock():
        for ch in info["chs"]:
            ch["coil_type"] = opm
    raw_in = mne.io.RawArray(data, info, first_samp=512, verbose=False)
    ta = neuro.MneTimedArray.from_native(raw_in)
    _assert_raw_equal(ta.to_native(), raw_in)
    del ta.header["ch_coil_types"]  # as in an older cache
    default = mne.create_info(["X1"], sfreq=sfreq, ch_types="mag")["chs"][0]["coil_type"]
    assert [ch["coil_type"] for ch in ta.to_info()["chs"]] == [default] * 3


def test_mne_timed_array_cache_roundtrip(tmp_path: Path) -> None:
    ch_names = ["EEG 001", "EEG 002"]
    sfreq = 128.0
    data = np.random.RandomState(0).randn(len(ch_names), int(sfreq)).astype(np.float32)
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    ta = neuro.MneTimedArray.from_native(raw)

    ctx = DumpContext(tmp_path)
    with ctx:
        dumped = ctx.dump_entry("mne_ta", ta)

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

    loaded = ctx.load(dumped["content"])
    assert isinstance(loaded, neuro.MneTimedArray), "downgraded to a plain TimedArray"
    assert loaded.ch_names == ch_names
    assert loaded.ch_types == ["eeg", "eeg"]
    _assert_raw_equal(loaded.to_native(), raw)


def test_meg_borders(test_data_path: Path, tmp_path: Path) -> None:
    cache_path = tmp_path / "cache"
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


def test_split_recording_extracts_as_whole(tmp_path: Path) -> None:
    fif = tmp_path / "ramp-raw.fif"
    info = mne.create_info(["Cz"], 100.0, "eeg")
    mne.io.RawArray(1.0 + np.arange(2000.0)[None], info).save(fif)
    whole = etypes.Eeg(start=3.3, filepath=str(fif), timeline="t", subject="s")
    pieces = whole._split([1.02, 10.01])
    at = pieces[2].start
    assert pieces[1].stop > at, "test needs a float overshoot"
    for agg in ("first", "single", "mean"):
        eeg = ns.extractors.EegExtractor(aggregation=agg)
        for start in [at] if agg == "first" else [at, at - 0.5]:  # picker: one piece
            torch.testing.assert_close(eeg(pieces, start, 1.0), eeg(whole, start, 1.0))
    with pytest.raises(ValueError, match="too high"):
        ns.extractors.Pulse(event_types="Eeg", frequency=1e6)(pieces, at, 1e-3)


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
    freq = 150
    extractor = ns.extractors.MegExtractor(frequency=freq)
    out = extractor(meg_event, meg_event.start - 0.5, 1)
    before = int(0.5 * freq)
    assert not out[:, : before - 5].norm() and out[:, before + 5 :].norm(), (
        "zeros before the start"
    )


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
    _ = extractor(meg_event, meg_event.stop - 0.5, 1)  # must not raise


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


class _PseudoNifti:  # stand-in for a nibabel image: shape and get_fdata only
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
    assert out.shape == (3, 5), "(n_parcels, time)"


def test_atlas_projector_keep_all_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    # a parcel out of the scan's field of view vanishes from the "data" grid
    AP = ns.extractors.neuro.AtlasProjector
    labels = np.zeros((4, 4, 4), dtype=np.int16)
    labels[0], labels[1], labels[2] = 1, 2, 3
    atlas_img = nib.Nifti1Image(labels, np.eye(4))
    monkeypatch.setattr(AP, "get_atlas", lambda self: SimpleNamespace(maps=atlas_img))
    shifted = np.eye(4)
    shifted[0, 3] = 1.0  # the scan starts at x=1: parcel 1 is out of view
    bold = nib.Nifti1Image(np.random.randn(3, 4, 4, 5).astype("float32"), shifted)

    dropped = AP(atlas="schaefer_2018").apply(bold)
    assert dropped.shape == (2, 5)
    kept = AP(atlas="schaefer_2018", keep_all_labels=True).apply(bold)
    assert kept.shape == (3, 5)
    assert not kept[0].any(), "keep_all_labels must keep an all-zero row"
    np.testing.assert_array_equal(
        kept[1:], dropped, err_msg="rows must stay in label order"
    )
    # nothing to fill when every parcel is in view
    full = nib.Nifti1Image(np.random.randn(4, 4, 4, 5).astype("float32"), np.eye(4))
    np.testing.assert_array_equal(
        AP(atlas="schaefer_2018", keep_all_labels=True).apply(full),
        AP(atlas="schaefer_2018").apply(full),
    )


def test_cifti_projector(monkeypatch: pytest.MonkeyPatch) -> None:
    CP = neuro.CiftiProjector
    n_nodes = neuro.HCP_CIFTI_91K_SIZE
    data = np.arange(n_nodes * 2).reshape(n_nodes, 2)
    thalamus, thalamus_left = np.arange(88746, n_nodes), np.arange(88746, 90034)
    monkeypatch.setitem(sys.modules, "hcp_utils", None)

    # 1) structure names need no hcp_utils; bare names select both hemispheres
    for rois, rows in [
        ({"cortex"}, np.arange(59412)),
        ({"cortex_right"}, np.arange(29696, 59412)),
        ({"subcortical"}, np.arange(59412, n_nodes)),
        ({"thalamus"}, thalamus),
    ]:
        out = CP(selected_rois=rois).apply_after_cache(data)
        np.testing.assert_array_equal(out, data[rows], err_msg=str(rois))
    # 2) mode="mean"
    proj = CP(selected_rois={"thalamus", "thalamus_left"}, mode="mean")
    assert proj.ordered_rois == ["thalamus", "thalamus_left"]
    out = proj.apply_after_cache(data)
    assert out.shape == (2, data.shape[1])
    np.testing.assert_array_equal(out[0], data[thalamus].mean(axis=0))
    np.testing.assert_array_equal(out[1], data[thalamus_left].mean(axis=0))
    # 3) subset
    out = CP(selected_rois={"thalamus"}, mode="mean", subset_size=2).apply_after_cache(
        data
    )
    assert out.shape == (1, data.shape[1])
    # 4) cortical Glasser + subcortical mix (boolean mask returns rows in ascending order)
    monkeypatch.setattr(
        neuro.GlasserProjector,
        "_cifti_roi_nodes",
        classmethod(lambda cls: {"V1": np.array([0, 1, 2])}),
    )
    np.testing.assert_array_equal(
        CP(selected_rois={"V1", "thalamus_left"}).apply_after_cache(data),
        data[np.r_[0:3, thalamus_left], :],
    )


def test_cifti_projector_standard_order(tmp_path: Path) -> None:
    # fMRIPrep 20.2 sorts each subcortical structure's voxels by i, j, k
    names = {"brainstem": "brain_stem", "diencephalon_left": "diencephalon_ventral_left"}
    names["diencephalon_right"] = "diencephalon_ventral_right"
    axes: list[nib.cifti2.BrainModelAxis] = []
    start = 0
    for name, structure in neuro._CIFTI_91K_STRUCTURES.items():
        size = structure.stop - structure.start
        label = f"CIFTI_STRUCTURE_{names.get(name, name).upper()}"
        if name.startswith("cortex"):
            axes.append(
                nib.cifti2.BrainModelAxis.from_surface(np.arange(size), 32492, label)
            )
        elif name != "subcortical":
            mask = np.zeros(91 * 109 * 91, dtype=bool)
            mask[start : start + size] = True
            start += size
            mask_3d = mask.reshape(91, 109, 91)
            axes.append(nib.cifti2.BrainModelAxis.from_mask(mask_3d, label, np.eye(4)))
    brain = functools.reduce(operator.add, axes)
    values = np.arange(neuro.HCP_CIFTI_91K_SIZE, dtype=np.float32)
    path = tmp_path / "sub-01_space-fsLR_den-91k_bold.dtseries.nii"
    series = nib.cifti2.SeriesAxis(start=0, step=1, size=2)
    nib.save(nib.Cifti2Image(np.stack([values, values]), header=(series, brain)), path)
    event = etypes.Fmri(
        start=0,
        duration=2,
        frequency=1,
        timeline="t",
        subject="s",
        space="fsLR",
        filepath=path,
    )
    projection: tp.Any = {
        "name": "CiftiProjector",
        "selected_rois": ["cortex", "subcortical"],
        "standard_order": True,
    }
    extractor = ns.extractors.FmriExtractor(projection=projection, cleaning=None)
    read = extractor(event, 0, 2)[:, 0].numpy().astype(int)
    for _, structure, _ in brain.iter_structures():
        if structure.start >= 59412:
            voxels = brain.voxel[read[structure]]
            order = np.lexsort((voxels[:, 0], voxels[:, 1], voxels[:, 2]))
            np.testing.assert_array_equal(
                order, np.arange(len(voxels)), err_msg="k, j, i"
            )


def test_cifti_parcel_average_projector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projector_cls = ns.extractors.CiftiParcelAverageProjector
    # parcels span several nodes, interleaved
    nodes = [500, 3, 90_000, 12, 7, 42, 80_000]
    parcels = [2, 1, 3, 1, 2, 3, 2]
    values = np.array([20.0, 2.0, 200.0, 4.0, 10.0, 100.0, 60.0], dtype=np.float32)
    labels = np.zeros(neuro.HCP_CIFTI_91K_SIZE, dtype=np.int32)
    labels[nodes] = parcels
    nib.save(nib.Nifti2Image(labels[None], np.eye(4)), tmp_path / "toy.dlabel.nii")
    monkeypatch.setattr(neuro, "_PARCELLATION_CACHE", tmp_path)
    monkeypatch.setitem(
        projector_cls._DLABEL_ATLASES,
        "toy",
        {"url": "unused", "filename": "toy.dlabel.nii", "label_ranges": ((2, 4), (1, 2))},
    )
    data = np.zeros((neuro.HCP_CIFTI_91K_SIZE, 2), dtype=np.float32)
    data[nodes] = np.column_stack((values, -values))

    output = projector_cls(atlas="toy").apply(_PseudoNifti(data))

    expected = [[30.0, -30.0], [150.0, -150.0], [3.0, -3.0]]  # parcels 2, 3, then 1
    np.testing.assert_allclose(output, expected, rtol=1e-6)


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
    assert out.shape == (10242 * 2, 5), "the fsaverage5 size"


def test_cell_average() -> None:
    target = np.eye(3)
    source = np.vstack([target, [[0.9, 0.1, 0.0], [0.0, 0.2, 0.9]]])
    source /= np.linalg.norm(source, axis=1, keepdims=True)
    averaged = ns.extractors.neuro._cell_average(source, target) @ [1.0, 2, 3, 5, 7]
    np.testing.assert_allclose(averaged, [3.0, 2.0, 5.0])  # (1 + 5) / 2, 2, (3 + 7) / 2


def test_surface_projector_mean(monkeypatch: pytest.MonkeyPatch) -> None:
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

    # no preprocessing
    extractor = ns.extractors.IeegExtractor(frequency=sfreq, baseline=None)
    data = extractor(event, start=start, duration=duration)
    assert data.shape == (51, sfreq * duration)

    # with preprocessing steps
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
    msg = "bipolar pairs: seeg channels - 1"
    assert preproc_data.shape == (24, sfreq * duration), msg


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


@pytest.mark.parametrize("picks", [("ecog",), ("seeg", "ecog"), None])
def test_bipolar_ref_auto_requires_seeg_only_picks(picks: tuple[str, ...] | None) -> None:
    kwargs: dict[str, tp.Any] = {} if picks is None else {"picks": picks}  # None: default
    with pytest.raises(ValueError, match="requires seeg-only picks"):
        ns.extractors.IeegExtractor(reference=ns.extractors.BipolarReference(), **kwargs)


@pytest.mark.parametrize(
    "ch_names, ch_types, match",
    [
        (["A1", "A2", "A3"], ["seeg", "seeg", "ecog"], "requires seeg-only channels"),
        (["A1", "B1", "C1"], "seeg", "No same-probe adjacent contact pairs"),
    ],
)
def test_bipolar_ref_auto_apply_errors(
    ch_names: list[str], ch_types: tp.Any, match: str
) -> None:
    info = mne.create_info(ch_names, sfreq=200.0, ch_types=ch_types)
    raw = mne.io.RawArray(np.zeros((3, 400)), info)
    with pytest.raises(ValueError, match=match):
        ns.extractors.BipolarReference().apply(raw)


def test_bipolar_ref_auto_skips_probes_differing_by_digit() -> None:
    names = ["RT2c1", "RT2c2", "RT1c1", "RT1c2"]
    raw = mne.io.RawArray(np.zeros((4, 200)), mne.create_info(names, 100.0, "seeg"))
    assert ns.extractors.BipolarReference().apply(raw).ch_names == [
        "RT2c1-RT2c2",
        "RT1c1-RT1c2",
    ]


def test_bipolar_ref_explicit() -> None:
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
    "reference,kwargs,match",
    [
        ("Bipolar", {"anodes": ["Fp1", "F7"], "cathodes": ["F7"]}, "equal length"),
        ("Bipolar", {"anodes": ["Fp1"]}, "both be provided or both be None"),
        (
            "Bipolar",
            {"anodes": ["A1"], "cathodes": ["A2"], "ch_types": ("seeg",)},
            "only applies",
        ),
        ("CommonAverage", {"ch_types": ("meg",)}, "ch_types must be among"),
    ],
)
def test_reference_construction_errors(reference: str, kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        getattr(ns.extractors, f"{reference}Reference")(**kwargs)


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


def test_car_ref() -> None:
    seeg_names = ["A1", "A2", "A3"]
    ecog_names = ["G1", "G2", "G3", "G4"]
    ch_names = seeg_names + ecog_names
    ch_types = ["seeg"] * len(seeg_names) + ["ecog"] * len(ecog_names)
    sfreq = 100.0
    rng = np.random.RandomState(0)
    data = rng.randn(len(ch_names), int(sfreq * 2))
    # opposite offsets: a global average would fail the per-type check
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
    expected_overlap_start = 10.0
    expected_overlap_duration = 5.0
    assert neuro._overlap(
        event_start, event_duration, segment_start, segment_duration
    ) == (
        expected_overlap_start,
        expected_overlap_duration,
    ), "overlap"
    assert neuro._overlap(event_start, event_duration, 20.0, 3.0) == (20.0, 0.0), (
        "no overlap"
    )


def test_drop_bad_channels(test_data_path: Path, tmp_path: Path) -> None:
    events = ns.Study(name="Test2024Eeg", path=test_data_path).run()
    cache = tmp_path / "cache"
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
    assert {"Fp1", "Fpz"} < ch_names, "drop_bads=False must keep the bad channels"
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
    assert {"Fp1", "Fpz"} & ch_names == set(), "drop_bads=True must drop them"


def test_pick_channel_names(test_data_path: Path, tmp_path: Path) -> None:
    events = ns.Study(name="Test2024Eeg", path=test_data_path).run()
    cache = tmp_path / "cache"
    extractor = ns.extractors.EegExtractor(
        frequency=100.0,
        filter=(None, 20.0),
        picks=("Fp1", "Fpz", "Fp2"),
        infra={"folder": cache},  # type: ignore
    )
    events_ = extract_events(events, types=extractor.event_types)
    ta = next(iter(extractor._get_data(events_)))  # type: ignore
    assert ta.header is not None
    assert {"Fp1", "Fpz", "Fp2"} == set(ta.header["ch_names"].split(",")), (
        "picks must accept channel names"
    )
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
    assert {"Fp2"} == set(ta.header["ch_names"].split(",")), (
        "drop_bads must apply to picked channels"
    )


def test_fake_meg_study() -> None:
    # TODO: replace with the shared study info test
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
    # TODO: replace with the shared study info test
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
                    start=i + 1,
                    duration=i + 1,
                    timeline=timeline,
                )
            )
    events = pd.DataFrame(events_list)

    # working example
    extractor: tp.Any = dict(name="WordLength", frequency=100.0, aggregation="sum")
    hrf = ns.extractors.neuro.HrfConvolve(
        extractor=extractor,
        frequency=0.5,
    )

    # prepare is required
    with pytest.raises(ValueError):
        hrf(events.query('timeline=="foo"'), start=5, duration=5.0)

    hrf.prepare(events)
    hrf(events.query('timeline=="foo"'), start=5, duration=5.0)
    # TODO add numerical test to compare against manual implementation?

    # FIXME: events of several timelines should raise, at BaseExtractor level

    # static extractors are rejected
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
    _mk = test_etypes.make_fmri_event
    mni = "MNI152NLin2009cAsym"
    t1w, mni_ev, fsavg = (
        _mk(tmp_path, space="T1w"),
        _mk(tmp_path, space=mni),
        _mk(tmp_path, space="fsaverage"),
    )
    events = [t1w, mni_ev, fsavg]
    window: tp.Any = dict(start=0.0, duration=1.0)  # unused by the space filter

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


@pytest.mark.parametrize("frequency", ["native", 0.33, 1.33, 10.01])
@pytest.mark.parametrize(
    "start,duration",
    # 7 s at TR 2 s (BOLD5000 onsets), then starts on a half-TR tie, then the whole run
    [(26.0037, 7.0), (25.9978, 7.0), (28.717, 7.0), (7.0, 6.0), (9.0, 6.0), (0.0, 120.0)],
)
def test_fmri_window_holds_bin_centers(
    tmp_path: Path, start: float, duration: float, frequency: tp.Literal["native"] | float
) -> None:
    tr, n_vols = 2.0, 60
    centers = (np.arange(n_vols, dtype=np.float32) + 0.5) * tr
    fp = tmp_path / "bold.nii.gz"
    nib.save(
        nib.Nifti1Image(np.broadcast_to(centers, (2, 2, 2, n_vols)).copy(), np.eye(4)), fp
    )
    fmri = etypes.Fmri(
        start=0.0, timeline="tl", filepath=str(fp), frequency=1 / tr, subject="s1"
    )
    feat = ns.extractors.FmriExtractor(cleaning=None, frequency=frequency)
    times = ns.extractors.SampleTimes().build(feat)(
        [fmri], start=start, duration=duration
    )
    out = feat([fmri], start=start, duration=duration).numpy()[0, 0, 0]
    rate = 1 / tr if frequency == "native" else frequency
    assert out.shape == (round(duration * rate),)
    expected = np.clip(start + times[:, 0].numpy(), centers[0], centers[-1])
    msg = "a sample off its bin center (edge volumes held), or a zero-filled slot"
    np.testing.assert_allclose(out, expected, rtol=1e-5, err_msg=msg)


def _fake_fmri(folder: Path, tr: float, timeline: str) -> etypes.Fmri:
    filepath = folder / f"{timeline}_bold.nii.gz"
    filepath.touch()  # never read: the event gives its frequency and duration
    return etypes.Fmri(
        start=0,
        timeline=timeline,
        filepath=str(filepath),
        subject="s1",
        frequency=1 / tr,
        duration=30.0,
        space="fsaverage",
    )


@pytest.mark.parametrize(
    "frequency, lebel_times, lebel_valid",
    [
        # resampled to one grid: every 5 s window holds 5 samples, at (k + 0.5) / rate
        (1.0, [0.5, 1.5, 2.5, 3.5, 4.5], [1.0] * 5),
        # native: 2 samples at a 2 s TR (half-sample tie goes right -> bins [-1, 3) s)
        ("native", [0.0, 2.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0, 0.0]),
    ],
)
def test_sample_times_of_pooled_rates(
    tmp_path: Path,
    frequency: tp.Any,
    lebel_times: list[float],
    lebel_valid: list[float],
) -> None:
    hcp, lebel = _fake_fmri(tmp_path, 1.0, "hcp"), _fake_fmri(tmp_path, 2.0, "lebel")
    fmri = ns.extractors.FmriExtractor(frequency=frequency, offset=5.0)
    extractor = ns.extractors.SampleTimes().build(fmri)
    extractor.prepare([hcp, lebel])
    samples = [extractor([event], start=10.0, duration=5.0) for event in (hcp, lebel)]
    batch = extractor.collate({"": samples})[""]

    assert batch[1].T.tolist() == [lebel_times, lebel_valid]


def test_sample_times_without_neuro_cover_each_segment() -> None:
    extractor = ns.extractors.SampleTimes(frequency=2.0)
    samples = [extractor([], start=3.0, duration=duration) for duration in (1.0, 2.0)]
    batch = extractor.collate({"": samples})[""]

    assert batch[0].T.tolist() == [[0.25, 0.75, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]
    assert batch[1].T.tolist() == [[0.25, 0.75, 1.25, 1.75], [1.0] * 4]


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


def test_spikes_extractor_rebins_pre_binned_data() -> None:
    counts = np.array([[0.0, 1.0, 2.0, 0.0, 3.0, 1.0, 0.0, 0.0, 4.0, 1.0]])
    rate = np.sin(np.linspace(0.0, 3.0, 10))[None]  # not counts: resampled
    raw = mne.io.RawArray(np.vstack([counts, rate]), mne.create_info(2, 200.0, "misc"))
    rebin = ns.extractors.SpikesExtractor._rebin
    np.testing.assert_array_equal(rebin(raw, 200.0), raw.get_data())
    out = rebin(raw, 50.0)  # 4 bins a bin; the last 2, half a bin, are cut
    assert out.shape == (2, 2)  # mne's length, round(10 / 4) = 2
    np.testing.assert_array_equal(out[0], [3.0, 4.0])
    expected = raw.copy().pick([1]).resample(50.0, verbose=False).get_data()[0]
    np.testing.assert_allclose(out[1], expected)
    counts_only = mne.io.RawArray(counts, mne.create_info(1, 200.0, "misc"))
    np.testing.assert_array_equal(rebin(counts_only, 100.0), [[1.0, 2.0, 4.0, 0.0, 5.0]])
    with pytest.raises(ValueError, match="do not tile"):
        rebin(counts_only, 75.0)
    # finer bins: each count in the new bin holding its bin's middle, the total kept
    coarse = np.array([[1.0, 2.0, 0.0, 3.0, 4.0, 5.0]])  # 30 ms bins
    raw_30ms = mne.io.RawArray(coarse, mne.create_info(1, 1 / 0.03, "misc"))
    with pytest.warns(UserWarning, match="its middle"):
        out = rebin(raw_30ms, 50.0)
    # middles at 15, 45, 75, 105, 135 and 165 ms: 20 ms bins 0, 2, 3, 5, 6 and 8
    np.testing.assert_array_equal(out, [[1.0, 0.0, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 5.0]])
    with pytest.warns(UserWarning, match="its middle"):
        out = rebin(counts_only, 400.0)
    # a middle on a new bin's start falls in that bin: the second of each pair
    np.testing.assert_array_equal(out[:, 1::2], counts)
    assert not out[:, ::2].any()


def test_spikes_extractor(tmp_path: Path) -> None:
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

    with h5py.File(fp, "a") as f:
        f["units/heldout"] = np.arange(n_units) % 2 == 1
        f["units/location"] = np.array([b"M1", b"PMd"])[np.arange(n_units) % 2]
    every = ns.extractors.SpikesExtractor()(event, start=0.0, duration=5.0)
    for picks, kept in [("~heldout", 0), ("heldout", 1), ("location == 'PMd'", 1)]:
        extractor = ns.extractors.SpikesExtractor(picks=picks)
        data = extractor(event, start=0.0, duration=5.0)
        assert torch.equal(data, every[kept::2]), picks

    # no electrode position: 0 with zero_unknown, INVALID_VALUE otherwise
    invalid = ns.extractors.ChannelPositions.INVALID_VALUE
    for zero_unknown, value in [(True, 0.0), (False, invalid)]:
        positions = ns.extractors.ChannelPositions(
            n_spatial_dims=3, zero_unknown=zero_unknown
        ).build(ns.extractors.SpikesExtractor())
        positions.prepare(pd.DataFrame([event]))
        out = positions(event, start=0.0, duration=5.0)
        assert out.shape == (n_units, 3) and bool((out == value).all())
    # units at their electrodes' positions; the last one unknown
    xyz = rng.uniform(-0.05, 0.05, size=(n_units, 3))
    xyz[-1] = np.nan
    with h5py.File(fp, "a") as f:
        for k, column in zip("xyz", xyz.T):
            f[f"general/extracellular_ephys/electrodes/{k}"] = column
    positions = ns.extractors.ChannelPositions(
        n_spatial_dims=3, normalize=None, zero_unknown=True
    ).build(ns.extractors.SpikesExtractor(picks="~heldout"))
    positions.prepare(pd.DataFrame([event]))
    out = positions(event, start=0.0, duration=5.0)
    expected = np.nan_to_num(xyz[::2], nan=0.0)  # held-in: the even units
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-5)
    # regions: each unit's electrode location, as DKT codes; unlabeled units invalid
    labels = ["ctx-lh-precentral", "ctx-lh-postcentral", "", "ctx-precentral", ""]
    with h5py.File(fp, "a") as f:
        f["general/extracellular_ephys/electrodes/location"] = np.array(
            labels, dtype=h5py.string_dtype()
        )
    regions = ns.extractors.ChannelRegions().build(ns.extractors.SpikesExtractor())
    regions.prepare(pd.DataFrame([event]))
    codes = regions(event, start=0.0, duration=5.0)
    atlas = list(ns.extractors.channels.DKT_ATLAS)
    lh, rh = atlas.index("ctx-lh-precentral"), atlas.index("ctx-rh-precentral")
    assert codes[0].tolist() == [lh, -1]
    assert codes[1].tolist() == [atlas.index("ctx-lh-postcentral"), -1]
    assert codes[3].tolist() == [lh, rh]  # no hemisphere: both
    assert codes[2].tolist() == codes[4].tolist() == [-1, -1]
    # units naming no electrode take the location all electrodes share
    with h5py.File(fp, "a") as f:
        del f["units/electrodes"]
        del f["general/extracellular_ephys/electrodes/location"]
        f["general/extracellular_ephys/electrodes/location"] = np.array(
            ["ctx-lh-precentral"] * n_units, dtype=h5py.string_dtype()
        )
    regions = ns.extractors.ChannelRegions().build(ns.extractors.SpikesExtractor())
    regions.prepare(pd.DataFrame([event]))
    codes = regions(event, start=0.0, duration=5.0)
    assert codes[:, 0].tolist() == [lh] * n_units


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


def test_fill_non_finite_before_filtering() -> None:
    sfreq = 500.0
    data = np.random.default_rng(0).normal(size=(2, int(120 * sfreq))) * 1e-6
    data[0, 30000] = np.nan
    raw = mne.io.RawArray(data, mne.create_info(["E1", "E2"], sfreq, "eeg"))
    extractor = ns.extractors.EegExtractor(
        filter=(0.1, 40.0), frequency=100.0, fill_non_finite=0.0, mne_cpus=1
    )
    ta = extractor._preprocess_raw(raw, SimpleNamespace(frequency=sfreq))  # type: ignore
    assert np.isfinite(ta.data).all()
    assert (ta.data[0] == 0).mean() < 0.01, "the NaN was spread before being filled"


def test_fnirs_fill_non_finite() -> None:
    sfreq = 10.0
    ch_names = [f"S{i}_D1 {chromo}" for i in (1, 2) for chromo in ("hbo", "hbr")]
    info = mne.create_info(ch_names, sfreq, ["hbo", "hbr"] * 2)
    data = np.random.default_rng(0).normal(size=(4, int(60 * sfreq))) * 1e-6
    data[0] = np.nan  # a channel the montage does not use
    raw = mne.io.RawArray(data, info, verbose=False)
    for fill, finite in ((None, False), (0.0, True)):
        extractor = ns.extractors.FnirsExtractor(
            frequency=sfreq, baseline=None, scaler="RobustScaler", fill_non_finite=fill
        )
        ta = extractor._preprocess_raw(raw.copy(), SimpleNamespace(frequency=sfreq))  # type: ignore
        assert np.isfinite(ta.data).all() == finite
    assert (ta.data[0] == 0).all() and np.isfinite(ta.data[1:]).all()


def test_fnirs_distance_band() -> None:
    sfreq = 10.0
    distances = (0.01, 0.028, 0.045)  # m: a short, a long and a longer channel
    ch_names = [f"S{i}_D{i} {wl}" for i in (1, 2, 3) for wl in (760, 850)]
    info = mne.create_info(ch_names, sfreq, "fnirs_cw_amplitude")
    for ch in info["chs"]:
        ch["loc"][3:6] = 0.0  # source
        ch["loc"][6:9] = (distances[int(ch["ch_name"][1]) - 1], 0.0, 0.0)  # detector
        ch["loc"][9] = float(ch["ch_name"].split()[1])
    raw = mne.io.RawArray(np.ones((6, int(30 * sfreq))), info, verbose=False)
    for low, high, kept in ((0.02, None, 4), (None, 0.03, 4), (0.02, 0.03, 2)):
        extractor = ns.extractors.FnirsExtractor(
            frequency=sfreq, baseline=None, distance_threshold=low, max_distance=high
        )
        ta = extractor._preprocess_raw(raw.copy(), SimpleNamespace(frequency=sfreq))  # type: ignore
        assert ta.data.shape[0] == kept, (low, high)


def test_fmri_cleaner() -> None:
    data = np.random.randn(3, 50).astype(np.float32)
    data[0, 10], data[1, 20], data[2, 30] = np.nan, np.inf, -np.inf
    for ensure_finite in (True, False):
        cleaner = ns.extractors.FmriCleaner(
            detrend=False, standardize=False, ensure_finite=ensure_finite
        )
        cleaned = cleaner.clean(data, t_r=1.0)
        assert cleaned.shape == data.shape
        assert cleaned.dtype == data.dtype
        assert np.isfinite(cleaned).all() == ensure_finite
    data = np.random.randn(4, 60).astype(np.float32)
    cleaned = ns.extractors.FmriCleaner().clean(data, t_r=2.0)  # filter=None: no bandpass
    assert cleaned.shape == data.shape and np.isfinite(cleaned).all()
    cutoffs: list[dict[str, tp.Any]] = [{"high_pass": 0.01}, {"low_pass": 0.1}]
    for cutoff in cutoffs:
        with pytest.raises(pydantic.ValidationError):  # no filter: silently dropped
            ns.extractors.FmriCleaner(**cutoff)
    cleaner = ns.extractors.FmriCleaner(high_pass=0.01, filter="butterworth")
    assert cleaner.filter == "butterworth"


def test_fmri_cleaner_confounds(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    t = np.arange(300)
    cos1, cos5 = (np.cos(np.pi * (t + 0.5) * k / 300) for k in (1, 5))  # DCT terms
    motion = rng.normal(size=(300, 6))
    motion[:, 0] = cos1  # like a cosine term of the high-pass: both must still apply
    table = pd.DataFrame(motion, columns=neuro._MOTION_COLUMNS)
    table.to_csv(tmp_path / "sub-01_desc-confounds_timeseries.tsv", sep="\t")
    bold = tmp_path / "sub-01_space-MNI152NLin6Asym_desc-preproc_bold.nii.gz"
    bold.touch()
    event = etypes.Fmri(
        start=0, timeline="t", subject="s", filepath=bold, frequency=1, duration=300
    )
    signal = np.sin(t / 2)
    data = signal + motion @ rng.normal(size=6) + 2 * cos5  # + motion + slow drift
    cleaner = ns.extractors.FmriCleaner(
        confounds="friston24", filter="cosine", high_pass=0.01
    )
    cleaned = cleaner.clean(data[None], 1, event)
    assert np.corrcoef(cleaned[0], signal)[0, 1] > 0.9


# NeuralBench-fNIRS preprocessing
_FNIRS_PREPROCESSING: dict[str, tp.Any] = {
    "picks": ("fnirs",),
    "compute_optical_density": True,
    "apply_tddr": True,
    "compute_heamo_response": True,
    "filter": (0.01, 0.5),
    "on_filter_too_long": "drop",
    "frequency": 5.0,
    "baseline": None,
    "scaler": "RobustScaler",
    "clamp": 5.0,
    "fill_non_finite": 0.0,
}


def _fnirs_raw(pairs: list[tuple[int, int]]) -> mne.io.RawArray:
    """Raw intensities of ``pairs``, every pair at one wavelength then at the other,
    as most deposits list them."""
    names = [f"S{s}_D{d} {w}" for w in (760, 850) for s, d in pairs]
    info = mne.create_info(names, 10.0, "fnirs_cw_amplitude")
    for ch, name in zip(info["chs"], names):
        s, d, wavelength = int(name[1]), int(name[4]), int(name.split()[1])
        source, detector = np.array([s, 0, 0]) * 0.03, np.array([0, d, 0]) * 0.03
        ch["loc"][:3] = (source + detector) / 2
        ch["loc"][3:6], ch["loc"][6:9], ch["loc"][9] = source, detector, wavelength
    data = 1 + 0.01 * np.random.default_rng(0).standard_normal((len(names), 600))
    return mne.io.RawArray(data, info, verbose=False)


def test_paired_fnirs_puts_each_pair_hbo_before_its_hbr() -> None:
    pairs = [(1, 1), (1, 2), (2, 1)]
    raw = _fnirs_raw(pairs)
    extractor = ns.extractors.PairedFnirsExtractor(
        compute_optical_density=True, compute_heamo_response=True
    )

    event = SimpleNamespace(frequency=10.0)
    ta = extractor._preprocess_raw(raw, event)  # type: ignore[arg-type]

    assert ta.ch_names == [f"S{s}_D{d} {c}" for s, d in pairs for c in ("hbo", "hbr")]


def test_paired_fnirs_max_pairs_are_drawn_within_the_distance_band() -> None:
    # separations: (1, 1) 42 mm, (1, 2) and (2, 1) 67 mm, (2, 2) 85 mm, (3, 1) 95 mm
    raw = _fnirs_raw([(1, 1), (1, 2), (2, 1), (2, 2), (3, 1)])
    extractor = ns.extractors.PairedFnirsExtractor(
        compute_optical_density=True,
        compute_heamo_response=True,
        distance_threshold=0.04,
        max_distance=0.07,
        max_pairs=2,
    )
    event = SimpleNamespace(frequency=10.0)

    ta = extractor._preprocess_raw(raw, event)  # type: ignore[arg-type]

    pairs = {name.split()[0] for name in ta.ch_names}
    assert len(pairs) == 2 and pairs <= {"S1_D1", "S1_D2", "S2_D1"}


@pytest.mark.parametrize("by_name", [False, True])
def test_paired_fnirs_short_separations_go_and_unmeasured_pairs_stay(
    by_name: bool,
) -> None:
    # separations (mm): S1_D1 42, S1_D2 8 once moved, S2_D1 NaN, S3_D1 0
    raw = _fnirs_raw([(1, 1), (1, 2), (2, 1), (3, 1)])
    for ch in raw.info["chs"]:
        pair = ch["ch_name"].split()[0]
        if pair == "S1_D2":
            ch["loc"][6:9] = ch["loc"][3:6] + [0.0, 0.008, 0.0]
        elif pair == "S2_D1":
            ch["loc"][:9] = np.nan
        elif pair == "S3_D1":
            ch["loc"][6:9] = ch["loc"][3:6]
    picks: dict[str, tp.Any] = {"picks": tuple(raw.ch_names)} if by_name else {}
    extractor = ns.extractors.PairedFnirsExtractor(
        compute_optical_density=True,
        compute_heamo_response=True,
        distance_threshold=0.015,
        **picks,
    )
    event = SimpleNamespace(frequency=10.0)

    ta = extractor._preprocess_raw(raw, event)  # type: ignore[arg-type]

    assert {name.split()[0] for name in ta.ch_names} == {"S1_D1", "S2_D1", "S3_D1"}
    # neuralset's FnirsExtractor raises on the NaN separation
    with pytest.raises(ValueError, match="NaN"):
        ns.extractors.FnirsExtractor(
            compute_optical_density=True,
            compute_heamo_response=True,
            distance_threshold=0.015,
        )._preprocess_raw(raw.copy(), event)  # type: ignore[arg-type]


def test_paired_fnirs_takes_haemoglobin_recordings_as_they_are() -> None:
    # a deposit of HbO / HbR, not intensities (e.g. Shin2018SimultaneousFnirs)
    pairs = [(1, 1), (2, 1)]
    names = [f"S{s}_D{d} {c}" for c in ("hbr", "hbo") for s, d in pairs]
    info = mne.create_info(names, 10.0, [n.split()[1] for n in names])
    for ch, name in zip(info["chs"], names):
        ch["loc"][:3] = [int(name[1]) * 0.03, 0.03, 0.0]
    data = 1e-6 * np.random.default_rng(0).standard_normal((len(names), 600))
    raw = mne.io.RawArray(data, info, verbose=False)
    extractor = ns.extractors.PairedFnirsExtractor(**_FNIRS_PREPROCESSING)

    event = SimpleNamespace(frequency=10.0)
    ta = extractor._preprocess_raw(raw, event)  # type: ignore[arg-type]

    assert ta.ch_names == [f"S{s}_D{d} {c}" for s, d in pairs for c in ("hbo", "hbr")]
    assert np.isfinite(np.asarray(ta.data)).all()


def test_paired_fnirs_keeps_max_pairs_spread_over_the_montage() -> None:
    # pairs (s, 1) along a line: the two ends are the farthest apart
    raw = _fnirs_raw([(s, 1) for s in range(1, 8)])
    raw = raw.reorder_channels(sorted(raw.ch_names))

    kept = ns.extractors.PairedFnirsExtractor._spread_pairs(raw, 2).ch_names

    assert kept == ["S1_D1 760", "S1_D1 850", "S7_D1 760", "S7_D1 850"]
    assert (
        ns.extractors.PairedFnirsExtractor._spread_pairs(raw, 7).ch_names == raw.ch_names
    )


@pytest.mark.parametrize(
    "name, kind", [("EegSpectrogram", "eeg"), ("IeegSpectrogram", "seeg")]
)
def test_spectrogram_frames_hold_the_power_of_their_own_time(
    name: str, kind: str
) -> None:
    # 10 Hz on A1 in the first 2 s, 30 Hz on A2 in the last 2 s
    times = np.arange(400) / 100
    data = np.sin(2 * np.pi * np.array([[10.0], [30.0]]) * times)
    data *= [times < 2, times >= 2]
    raw = mne.io.RawArray(data, mne.create_info(["A1", "A2"], 100.0, kind), verbose=False)
    extractor = getattr(ns.extractors, name)(
        frequency=10.0,
        raw_frequency=100.0,
        hop_to_window_duration_ratio=0.2,
        bands=[(8.0, 13.0), (13.0, 26.0), (26.0, 35.0)],
        log=False,
    )
    event = SimpleNamespace(offset=0.0, duration=4.0, start=0.0, frequency=100.0)

    ta = extractor._preprocess_raw(raw, event)  # type: ignore[arg-type]

    power = np.asarray(ta.data)  # shape: (channels, bands, frames)
    assert power.shape == (2, 3, 40) and ta.frequency == 10
    on, off = slice(3, 17), slice(23, 37)  # half a window away from the change
    for channel, band, frames, silent in ((0, 0, on, off), (1, 2, off, on)):
        assert (power[channel, :, frames].argmax(0) == band).all()
        assert power[channel, :, silent].max() < 1e-3 * power[channel, band, frames].min()
    # the change falls midway between frames 19 and 20
    totals = power.sum((0, 1))
    assert 0.4 < totals[19] / totals[20] < 2.5
