# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import shutil
import subprocess
import sys
import types
import typing as tp
from pathlib import Path
from unittest.mock import patch

import h5py
import mne
import numpy as np
import pandas as pd
import pytest

import neuralset as ns
from neuralfetch import download
from neuralfetch.studies import openneuro_nemar_fnirs as generic
from neuralset.events.testing.examplemultimodal import _make_fnirs


def test_one_class_per_dataset() -> None:
    assert set(generic.STUDIES) == set(generic.DATASETS)
    for name in generic.STUDIES:
        cls: type[generic._OpenNeuroNemarFnirs] = getattr(generic, name)
        meta = generic.DATASETS[name]
        assert ns.Study.catalog()[name] is cls
        assert cls.__module__ == generic.__name__
        assert cls.dataset_name == name.lower() and not cls.PRIVATE
        assert cls.url.endswith(cls.dataset_name)
        assert cls.licence and cls.description.startswith("fNIRS recordings")
        if meta.get("doi"):
            assert f"doi={{{meta['doi']}}}" in cls.bibtex


def test_download_selects_nirs_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, tp.Any]] = []

    class Fake:
        def __init__(self, **kwargs: tp.Any) -> None:
            calls.append(kwargs)

        def download(self, overwrite: bool = False) -> None:
            pass

    monkeypatch.setattr(download, "Openneuro", Fake)
    generic.Ds005777(path=tmp_path)._download()  # type: ignore[attr-defined]
    assert calls[0]["study"] == "ds005777"
    msg = "only the nirs folders: EEG+fNIRS datasets would pull their EEG too"
    assert calls[0]["include"] == list(generic.INCLUDE), msg


def test_private_copies_download_with_the_nemar_cli(tmp_path: Path) -> None:
    meta = {"title": "t", "licence": "CC0-1.0", "download": "nemar-cli"}
    cls = generic._make_class("_Nm999996", meta)
    assert getattr(cls, "PRIVATE")
    with patch.object(download.NemarCli, "download") as cli:
        cls(path=tmp_path)._download()  # type: ignore[call-arg]
    cli.assert_called_once()


def test_classes_resolve_by_name_in_a_fresh_process(tmp_path: Path) -> None:
    # study discovery greps the study modules for the class name
    code = "import sys, neuralset as ns\nns.Study(name=sys.argv[2], path=sys.argv[1])"
    name = next(iter(generic.DATASETS))
    subprocess.run([sys.executable, "-c", code, str(tmp_path), name], check=True)


def _make_dataset(root: Path, trial_types: tp.Sequence[tp.Any] = ("left",)) -> Path:
    """One SNIRF recording whose channels.tsv renames and retypes its channels,
    as the Homer exports of several OpenNeuro datasets do; return its folder."""
    bids = root / "Ds005777" / "download"
    folder = bids / "sub-06" / "nirs"
    folder.mkdir(parents=True)
    (bids / "dataset_description.json").write_text(
        json.dumps({"Name": "x"}), encoding="utf8"
    )
    stem = "sub-06_task-tapping"
    _make_fnirs(folder, f"{stem}_nirs.snirf", 4, 10.0, np.random.RandomState(0))
    channels = pd.DataFrame(
        {"name": [f"S1-D{i}-760.0" for i in range(4)], "type": "MISC"}
    )
    channels.to_csv(folder / f"{stem}_channels.tsv", sep="\t", index=False)
    onsets = 2.0 + 10.0 * np.arange(len(trial_types))
    events = pd.DataFrame({"onset": onsets, "duration": 5.0, "trial_type": trial_types})
    events.to_csv(folder / f"{stem}_events.tsv", sep="\t", index=False, na_rep="n/a")
    return folder


def _add_snirf_stimuli(folder: Path, name: str, data: list[list[float]]) -> None:
    with h5py.File(folder / "sub-06_task-tapping_nirs.snirf", "a") as snirf:
        stim = snirf["nirs"].create_group("stim1")
        stim.create_dataset("name", data=np.bytes_(name))
        stim.create_dataset("data", data=np.array(data))


@pytest.mark.parametrize(
    "trial_types, labels",
    [([11, 3], ["11", "3"]), ([1.5, 2.0], ["1.5", "2"]), (["a", 2], ["a", "2"])],
    ids=["int", "float", "mixed"],
)
def test_numeric_trial_types_are_labels(
    tmp_path: Path, trial_types: list[tp.Any], labels: list[str]
) -> None:
    _make_dataset(tmp_path, trial_types)
    msg = "an int trial_type turned float by the concat with the Fnirs row: '11.0'"
    study = ns.Study(name="Ds005777", path=tmp_path, timelines={"infra": None})
    events = study.run()  # validates the events
    assert events.query("type == 'Stimulus'").description.tolist() == labels, msg


def test_load_raw_keeps_snirf_channels(tmp_path: Path) -> None:
    _make_dataset(tmp_path)
    study = generic.Ds005777(path=tmp_path)  # type: ignore[attr-defined]
    timeline = next(study.iter_timelines())
    raw = study._load_raw(timeline)
    assert generic._n_fnirs(raw) == 4, "sidecar types (MISC) must not drop fNIRS"
    events = ns.Study(name="Ds005777", path=tmp_path, timelines={"infra": None}).run()
    assert set(events.type) == {"Fnirs", "Stimulus"}


def test_kernel_channels_named_after_optodes(tmp_path: Path) -> None:
    """Kernel exports list only the optodes that pass its quality checks, so one
    optode has different file indices in two recordings: it gets one name."""
    _make_dataset(tmp_path)
    bids = tmp_path / "Ds005777" / "download"
    (bids / "sub-07" / "nirs").mkdir(parents=True)
    for fpath in (bids / "sub-06" / "nirs").iterdir():
        name = fpath.name.replace("sub-06", "sub-07")
        shutil.copy(fpath, bids / "sub-07" / "nirs" / name)
    optodes = {  # sub-07 misses M000S00 and M000D01: M001S02 is its first source
        "06": (["M000S00", "M001S02"], ["M000D01", "M001D05"]),
        "07": (["M001S02", "M002S00"], ["M001D05", "M002D00"]),
    }
    for subject, (sources, detectors) in optodes.items():
        fpath = (
            bids / f"sub-{subject}" / "nirs" / f"sub-{subject}_task-tapping_nirs.snirf"
        )
        with h5py.File(fpath, "a") as snirf:
            snirf["nirs/probe/sourceLabels"] = np.array(sources, dtype="S")
            snirf["nirs/probe/detectorLabels"] = np.array(detectors, dtype="S")
    study = generic.Ds005777(path=tmp_path)  # type: ignore[attr-defined]
    names = {
        tl["subject"]: set(study._load_raw(tl).ch_names) for tl in study.iter_timelines()
    }
    # M001S02-M001D05 (S2_D2 in sub-06's file, S1_D1 in sub-07's) is S6_D12:
    # 1 * 3 + 2 + 1 and 1 * 6 + 5 + 1
    pairs = {"06": ("S1_D2", "S6_D12"), "07": ("S6_D12", "S7_D13")}
    for subject, expected in pairs.items():
        assert names[subject] == {f"{p} {wl}" for p in expected for wl in (760, 850)}
    # a fourth source per module would alias the next module's first: left as is
    fpath = bids / "sub-07" / "nirs" / "sub-07_task-tapping_nirs.snirf"
    with h5py.File(fpath, "a") as snirf:
        snirf["nirs/probe/sourceLabels"][0] = b"M001S03"
    timeline = next(tl for tl in study.iter_timelines() if tl["subject"] == "07")
    assert set(study._load_raw(timeline).ch_names) == {
        f"{p} {wl}" for p in ("S1_D1", "S2_D2") for wl in (760, 850)
    }


def test_skipped_recordings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _make_dataset(tmp_path)
    study = generic.Ds005777(path=tmp_path)  # type: ignore[attr-defined]
    assert len(list(study.iter_timelines())) == 1
    monkeypatch.setattr(type(study), "SKIPPED_RECORDINGS", frozenset({"sub-06"}))
    assert not list(study.iter_timelines())


@pytest.mark.parametrize("snirf_stimuli, start", [(True, 0.5), (False, 2.0)])
def test_events_on_recording_axis(
    tmp_path: Path, snirf_stimuli: bool, start: float
) -> None:
    folder = _make_dataset(tmp_path)
    with h5py.File(folder / "sub-06_task-tapping_nirs.snirf", "a") as snirf:
        snirf["nirs/data1/time"][...] += 1.5  # the SNIRF clock starts at 1.5 s
    if snirf_stimuli:  # the events.tsv copies them: it is on the SNIRF clock
        _add_snirf_stimuli(folder, "left", [[2.0, 5.0, 1.0]])
    events = ns.Study(name="Ds005777", path=tmp_path, timelines={"infra": None}).run()
    assert events.query("type == 'Stimulus'").start.tolist() == [start]


def test_snirf_overlay_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _make_dataset(tmp_path)
    fpath = folder / "sub-06_task-tapping_nirs.snirf"
    with h5py.File(fpath, "a") as snirf:
        meta = snirf["nirs/metaDataTags"]
        del meta["TimeUnit"], meta["SubjectID"], meta["LengthUnit"]
        meta["LengthUnit"] = np.bytes_("millimeter")
        snirf["nirs/data1/measurementList1/dataUnit"] = np.bytes_("dimensionless")
        snirf["nirs/probe/landmarkLabels"] = np.array([[b"Nz", b"LPA", b"RPA"]])
        snirf["nirs/probe/landmarkPos3D"] = np.eye(3) * 80.0
    (folder / "sub-06_task-tapping_nirs.json").write_text(
        json.dumps({"SamplingFrequency": 10.0}), encoding="utf8"
    )
    before = fpath.read_bytes()
    with pytest.raises((AttributeError, RuntimeError)):
        mne.io.read_raw_snirf(fpath, verbose="ERROR")
    monkeypatch.setattr(generic, "_LINK_BYTES", 1024)  # link the time series
    study = generic.Ds005777(path=tmp_path)  # type: ignore[attr-defined]
    timeline = next(study.iter_timelines())
    raw = study._load_raw(timeline)
    overlay = study._snirf_file(timeline)
    assert overlay == study.path / "prepare" / "snirf" / fpath.relative_to(
        study.path / "download"
    )
    assert fpath.read_bytes() == before, "the download stays untouched"
    with h5py.File(overlay, "r") as snirf:
        link = snirf["nirs/data1"].get("dataTimeSeries", getlink=True)
        assert isinstance(link, h5py.ExternalLink)
    with h5py.File(fpath, "r") as snirf:
        expected = snirf["nirs/data1/dataTimeSeries"][()].T
    assert raw.info["sfreq"] == pytest.approx(10.0)
    np.testing.assert_allclose(raw.get_data(), expected)
    assert study._snirf_file(timeline) == overlay  # reused, not rewritten


@pytest.mark.parametrize("snirf_stimuli", [True, False])
def test_events_in_samples(tmp_path: Path, snirf_stimuli: bool) -> None:
    folder = _make_dataset(tmp_path)
    events = pd.DataFrame({"onset": [21, 301], "duration": [50, 200], "trial_type": "a"})
    events.to_csv(folder / "sub-06_task-tapping_events.tsv", sep="\t", index=False)
    if snirf_stimuli:  # the same events, in seconds on the SNIRF clock (60 s, 10 Hz)
        _add_snirf_stimuli(folder, "a", [[2.0, 5.0, 1], [30.0, 20.0, 1]])
    events = ns.Study(name="Ds005777", path=tmp_path, timelines={"infra": None}).run()
    stimuli = events.query("type == 'Stimulus'")
    msg = "1-based sample onsets, converted only when the SNIRF stimuli confirm the unit"
    expected = ([2.0, 30.0], [5.0, 20.0]) if snirf_stimuli else ([21, 301], [50, 200])
    np.testing.assert_allclose(stimuli.start, expected[0], err_msg=msg)
    np.testing.assert_allclose(stimuli.duration, expected[1], err_msg=msg)


def test_heuristic_positions_from_the_nemar_montage(tmp_path: Path) -> None:
    meta = {"title": "t", "licence": "CC0-1.0", "download": "nemar-cli"}
    cls = tp.cast(
        type[generic._OpenNeuroNemarFnirs],
        generic._make_class("_Nm999999", meta | {"positions": "nemar-heuristic:T6"}),
    )
    assert cls.positions_source == "nemar-heuristic:T6"
    assert "estimated" in (cls.__doc__ or "")
    default = generic._make_class("_Nm999998", meta)
    assert getattr(default, "positions_source") == "recording"
    none = generic._make_class("_Nm999997", meta | {"positions": "none"})
    assert getattr(none, "positions_source") == "none"
    assert "Positions: none" in (none.__doc__ or "")
    root = tmp_path / "bids"
    nirs = root / "sub-01" / "nirs"
    nirs.mkdir(parents=True)
    (nirs / "sub-01_optodes.tsv").write_text("name\ttype\tx\ty\tz\n", encoding="utf8")
    table = root / generic.MONTAGE_DERIVATIVE / "sub-01" / "nirs"
    table.mkdir(parents=True)
    table = table / "sub-01_space-fsaverage_optodes.tsv"

    def place(detector_x: float, positions: float = np.nan) -> mne.io.RawArray:
        table.write_text(
            f"name\ttype\tx\ty\tz\nS1\tsource\t0\t0\t0\nD1\tdetector\t{detector_x}\t0\t0\n",
            encoding="utf8",
        )
        info = mne.create_info(["S1_D1 760", "S1_D1 850"], 10.0, "fnirs_cw_amplitude")
        for channel, wavelength in zip(info["chs"], (760.0, 850.0), strict=True):
            channel["loc"][:9] = np.nan
            channel["loc"][6] = positions  # detector x: a recorded position
            channel["loc"][3:6] = 0.0 if np.isfinite(positions) else np.nan
            channel["loc"][7:9] = 0.0 if np.isfinite(positions) else np.nan
            channel["loc"][9] = wavelength
        raw = mne.io.RawArray(np.ones((2, 10)), info, verbose="ERROR")
        bids_path = types.SimpleNamespace(fpath=nirs / "sub-01_task-x_nirs.snirf")
        with (
            patch.object(cls, "_get_bids_path", return_value=bids_path),
            patch.object(cls, "_timeline_bids_root", return_value=root),
        ):
            cls(path=tmp_path)._set_heuristic_positions(raw, {})
        return raw

    distances = mne.preprocessing.nirs.source_detector_distances(place(30.0).info)
    np.testing.assert_allclose(distances, 0.03)  # mm in the table, m in MNE
    with pytest.raises(ValueError, match="implausible"):
        place(5.0)
    # the source probe's separation, when the derivative measured it, is kept
    derivative = root / generic.MONTAGE_DERIVATIVE
    (derivative / "montages").mkdir()
    (derivative / "montage_recordings.tsv").write_text(
        "recording\tmontage_id\nsub-01/nirs/sub-01_task-x_nirs.snirf\tm1\n",
        encoding="utf8",
    )
    (derivative / "montages" / "m1_channels.tsv").write_text(
        "name\tsd_distance_mm\tsd_distance_kind\nS1_D1 760\t26\tsource-file-3D\nS1_D1 850\t26\tsource-file-3D\n",
        encoding="utf8",
    )
    raw = place(30.0)
    distances = mne.preprocessing.nirs.source_detector_distances(raw.info)
    np.testing.assert_allclose(distances, 0.026)
    np.testing.assert_allclose(raw.info["chs"][0]["loc"][:3], [0.015, 0, 0], atol=1e-12)
    recorded = mne.preprocessing.nirs.source_detector_distances(place(30.0, 0.025).info)
    np.testing.assert_allclose(recorded, 0.025)  # recorded positions are kept


def test_coordsystem_fiducials_replace_the_fsaverage_ones(tmp_path: Path) -> None:
    cls = tp.cast(
        type[generic._OpenNeuroNemarFnirs],
        generic._make_class("_Ds999999", {"title": "t", "licence": "CC0-1.0"}),
    )
    nirs = tmp_path / "sub-01" / "nirs"
    nirs.mkdir(parents=True)
    landmarks = {"Nz": [0, 200, 0], "LPA": [-75, 110, -20], "RPA": [75, 110, -20]}
    sidecar = {"NIRSCoordinateUnits": "mm", "AnatomicalLandmarkCoordinates": landmarks}
    (nirs / "sub-01_coordsystem.json").write_text(json.dumps(sidecar), encoding="utf8")
    bids_path = types.SimpleNamespace(fpath=nirs / "sub-01_task-x_nirs.snirf")

    def fiducials(dig: list) -> dict[int, np.ndarray]:
        info = mne.create_info(["S1_D1 760"], 10.0, "fnirs_cw_amplitude")
        with info._unlock():
            info["dig"] = dig
        raw = mne.io.RawArray(np.ones((1, 10)), info, verbose="ERROR")
        with patch.object(cls, "_get_bids_path", return_value=bids_path):
            cls(path=tmp_path)._set_coordsystem_fiducials(raw, {})
        return {int(d["ident"]): d["r"] for d in raw.info["dig"] if int(d["kind"]) == 1}

    # what MNE gives a SNIRF file without landmarks: the sidecar's (m)
    filled = mne.coreg.get_mni_fiducials("fsaverage", verbose=False)
    out = fiducials(filled)
    np.testing.assert_allclose(out[2], [0.0, 0.2, 0.0])  # nasion
    np.testing.assert_allclose(out[1], [-0.075, 0.11, -0.02])  # LPA
    # the recording's own fiducials stay
    own = mne.channels.make_dig_montage(
        nasion=[0, 0.1, 0], lpa=[-0.08, 0, 0], rpa=[0.08, 0, 0], coord_frame="head"
    ).dig
    np.testing.assert_allclose(fiducials(own)[2], [0.0, 0.1, 0.0])


@pytest.mark.parametrize(
    "separation,factor", [(0.003, 10.0), (0.0018, 10.0), (0.0003, 100.0), (0.03, 1.0)]
)
def test_positions_in_a_wrong_unit_are_scaled(separation: float, factor: float) -> None:
    names = [f"S1_D{d} {w}" for d in (1, 2) for w in (760, 850)]
    info = mne.create_info(names, 10.0, "fnirs_cw_amplitude")
    for ch in info["chs"]:
        detector = int(ch["ch_name"][4])
        source = np.array([0.0, 0.0, 0.0])
        ch["loc"][3:6], ch["loc"][6:9] = (
            source,
            source + [0.0, separation * detector, 0.0],
        )
        ch["loc"][:3] = (ch["loc"][3:6] + ch["loc"][6:9]) / 2
        ch["loc"][9] = int(ch["ch_name"].split()[1])
    raw = mne.io.RawArray(np.ones((len(names), 10)), info, verbose=False)

    generic._fix_position_unit(raw)

    dists = mne.preprocessing.nirs.source_detector_distances(raw.info)
    np.testing.assert_allclose(dists, np.repeat([1.0, 2.0], 2) * separation * factor)
