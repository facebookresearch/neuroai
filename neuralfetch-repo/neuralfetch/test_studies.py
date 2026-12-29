# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import sys
import typing as tp
from pathlib import Path

import mne
import numpy as np
import pytest
import requests

import neuralset as ns
from neuralfetch import utils
from neuralfetch.studies import (
    albrecht2019increased,
    hollenstein2018zuco,
    moabb2025,
)
from neuralfetch.studies.gifford2026large import Gifford2026Large
from neuralfetch.studies.grootswagers2022human import Grootswagers2022Human
from neuralfetch.studies.hinss2023open import Hinss2023Open
from neuralfetch.studies.kueper2024eeg import Kueper2024Eeg
from neuralfetch.studies.liu2024eeg2video import Liu2024Eeg2video
from neuralfetch.studies.miltiadous2023dice import Miltiadous2023Dice
from neuralfetch.studies.shirazi2024hbn import Shirazi2024Hbn
from neuralfetch.studies.singh2021timing import Singh2021Timing
from neuralfetch.utils.montage import set_template_montage
from neuralset.events import study as _study_mod

INFO_STUDIES = [n for n, c in ns.Study.catalog().items() if c._info is not None]


def test_neuralfetch_discovery() -> None:
    fetch_studies = {
        name: cls
        for name, cls in ns.Study.catalog().items()
        if cls.__module__.startswith("neuralfetch.")
    }
    assert fetch_studies, (
        "neuralfetch is installed but no studies were discovered. "
        "Check the neuralset.studies entry point in pyproject.toml."
    )


#: Studies of this repository and its plugins with Word, Sentence or Phoneme events.
LANGUAGE_STUDIES = [
    name
    for name in INFO_STUDIES
    if not _study_mod.STUDIES[name].__module__.startswith("neuralset.")
    and {"Word", "Sentence", "Phoneme"}
    & set(_study_mod.STUDIES[name]._info.event_types_in_query)  # type: ignore[union-attr]
]


@pytest.mark.parametrize("name", LANGUAGE_STUDIES)
def test_language_study_documents_its_stimulus_language(name: str) -> None:
    # the line can sit in a parent's docstring, or in its module's
    docs = [
        doc
        for cls in _study_mod.STUDIES[name].__mro__
        for doc in (cls.__dict__.get("__doc__"), sys.modules[cls.__module__].__doc__)
    ]
    assert any("Stimulus language:" in (doc or "") for doc in docs), (
        f"{name} has text events but no 'Stimulus language:' line in its docstring"
    )


_EEGMAT_SCALP = "Fp1 Fp2 F3 F4 F7 F8 T3 T4 C3 C4 T5 T6 P3 P4 O1 O2 Fz Cz Pz".split()


@pytest.mark.parametrize(
    "name,timeline,edf,labels,types",
    [
        (
            "Alvarez2022Haaglanden",
            {"subject": "SN001"},
            "download/hmc-sleep-staging/1.1/recordings/SN001.edf",
            ["EEG F4-M1", "EEG C4-M1", "EEG O2-M1", "EEG C3-M2", "EMG chin"]
            + ["EOG E1-M2", "EOG E2-M2", "ECG"],
            4 * ["eeg"] + ["emg", "eog", "eog", "ecg"],
        ),
        (
            "Zyma2019Electroencephalograms",
            {"subject": "Subject00", "run": "1"},
            "download/eegmat/1.0.0/Subject00_1.edf",
            [f"EEG {ch}" for ch in _EEGMAT_SCALP] + ["EEG A2-A1", "ECG ECG"],
            19 * ["eeg"] + ["misc", "ecg"],
        ),
    ],
)
def test_physionet_edf_channel_types(
    name: str,
    timeline: dict[str, tp.Any],
    edf: str,
    labels: list[str],
    types: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The EDF is read where download.Physionet writes it, and only scalp
    channels are typed EEG (MNE reads every EDF channel as EEG)."""
    study: tp.Any = ns.Study.catalog()[name](path=tmp_path)
    read: list[Path] = []

    def read_raw_edf(fname: Path, **kwargs: tp.Any) -> mne.io.RawArray:
        read.append(Path(fname))
        info = mne.create_info(labels, 256.0, "eeg")
        return mne.io.RawArray(np.zeros((len(labels), 10)), info)

    monkeypatch.setattr(mne.io, "read_raw_edf", read_raw_edf)
    raw = study._load_eeg(timeline)  # noqa: SLF001
    assert read == [study.path / edf]
    assert raw.get_channel_types() == types


@pytest.mark.parametrize("name", INFO_STUDIES)
def test_study_info(name: str, tmp_path: Path) -> None:
    try:
        folder = utils.root_study_folder(name, test_folder=tmp_path)
    except RuntimeError as e:
        pytest.skip(str(e))
    if not folder.exists():
        pytest.skip(f"Missing folder {folder} for study {name}")
    study = _study_mod.STUDIES[name](path=folder)
    if not study.path.exists():
        pytest.skip(f"Study data not found for {name} in {study.path}")
    assert study._info is not None
    try:
        actual = utils.compute_study_info(name, folder)
    except requests.exceptions.ConnectionError:
        pytest.skip(f"Network error loading {name}")
    except ModuleNotFoundError as e:
        pytest.skip(f"Missing optional dependency for {name}: {e}")
    except FileNotFoundError as e:
        pytest.skip(f"Data not available locally for {name}: {e}")
    except RuntimeError as e:
        # e.g. MOABB, until a license is accepted
        if "licence" in str(e).lower() or "license" in str(e).lower():
            pytest.skip(f"License not accepted for {name}: {e}")
        raise
    mismatches: list[str] = []
    for key, val in actual.items():
        exp = getattr(study._info, key)
        if isinstance(val, set):  # compute_study_info's types are the reference
            exp = set(exp)
        if isinstance(val, float):
            if val != pytest.approx(exp, rel=0.01):  # type: ignore
                mismatches.append(key)
        elif val != exp:
            mismatches.append(key)
    if mismatches:
        expected_info = {k: getattr(study._info, k) for k in actual}
        expected_str = utils.format_study_info(expected_info)
        actual_str = utils.format_study_info(actual)
        msg = (
            f"For {name}\nExpected:\n{expected_str}\n"
            f"Mismatched keys: {mismatches}\n"
            f"Actual:\n{actual_str}\n"
            f'Auto-fix: python -c "from neuralfetch.utils import update_source_info;'
            f" update_source_info('{name}')\""
        )
        raise AssertionError(msg)


_FAKE_STUDY_SOURCE = """\
import typing as tp
import pandas as pd
from neuralset.events import study

class DummyUpdateTest2099(study.Study):
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo()
    def iter_timelines(self):
        yield from ({"subject": f"s{i}"} for i in range(2))
    def _load_timeline_events(self, timeline):
        return pd.DataFrame([{"type": "Stimulus", "start": 0, "duration": 1, "code": 1}])
"""


def test_update_source_info(tmp_path: Path) -> None:
    study_file = tmp_path / "dummy_study.py"
    study_file.write_text(_FAKE_STUDY_SOURCE, encoding="utf8")
    spec = importlib.util.spec_from_file_location("dummy_study", study_file)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore
    sys.modules["dummy_study"] = mod
    try:
        actual = utils.update_source_info("DummyUpdateTest2099", folder=tmp_path)
        assert actual["num_timelines"] == 2
        new_source = study_file.read_text("utf8")
        for key in actual:
            assert f"{key}=" in new_source, f"{key} missing from rewritten source"
    finally:
        _study_mod.STUDIES.pop("DummyUpdateTest2099", None)
        sys.modules.pop("dummy_study", None)


def _write_brainvision(vhdr: Path, names: list[str]) -> None:
    """A BrainVision recording with an idealized cap layout (no fiducials)."""
    vhdr.parent.mkdir(parents=True)
    stem = vhdr.stem
    channels = "".join(f"Ch{i}={n},,0.1,µV\n" for i, n in enumerate(names, 1))
    coords = "".join(f"Ch{i}=1,{20 * i},{-10 * i}\n" for i in range(1, len(names) + 1))
    vhdr.write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n"
        f"[Common Infos]\nCodepage=UTF-8\nDataFile={stem}.eeg\n"
        f"MarkerFile={stem}.vmrk\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\n"
        f"NumberOfChannels={len(names)}\nSamplingInterval=1000\n"
        "[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n"
        f"[Channel Infos]\n{channels}[Coordinates]\n{coords}",
        encoding="utf8",
    )
    vhdr.with_suffix(".vmrk").write_text(
        "Brain Vision Data Exchange Marker File, Version 1.0\n"
        f"[Common Infos]\nCodepage=UTF-8\nDataFile={stem}.eeg\n"
        "[Marker Infos]\nMk1=New Segment,,1,1,0\n",
        encoding="utf8",
    )
    np.zeros((10, len(names)), np.float32).tofile(vhdr.with_suffix(".eeg"))


def _write_seed_dv(folder: Path, names: list[str]) -> None:
    """SEED-DV's EEGLAB .locs cap layout (no fiducials) and one participant's blocks."""
    (folder / "EEG").mkdir(parents=True)
    locs = "".join(f"{i}\t{20 * i}\t0.4\t{n}\n" for i, n in enumerate(names, 1))
    (folder / "channel_62_pos.locs").write_text(locs, encoding="utf8")
    np.save(folder / "EEG" / "sub1.npy", np.zeros((7, len(names), 10)))


@pytest.mark.parametrize(
    "study_cls,timeline,vhdr",
    [
        (
            Grootswagers2022Human,
            {"subject": "1"},
            "download/sub-01/eeg/sub-01_task-rsvp_eeg.vhdr",
        ),
        (
            Gifford2026Large,
            {
                "subject": "01",
                "session": "01",
                "task": "video",
                "run": "01",
                "acquisition": None,
                "file_split": None,
                "extension": ".vhdr",
            },
            "download/sub-01/ses-01/eeg/sub-01_ses-01_task-video_run-01_eeg.vhdr",
        ),
        (Liu2024Eeg2video, {"subject": "sub1", "session": None, "block": 0}, None),
        (
            Singh2021Timing,
            {"subject": "PD1005", "session": 1, "diagnosis": "PD"},
            "download/data/PD1005.vhdr",
        ),
        (
            Kueper2024Eeg,
            {"subject": "AA56D", "run": "1", "task": "orthosisError"},
            "download/EEG/AA56D/data/20230427_AA56D_orthosisErrorIjcai_multi_set1.vhdr",
        ),
    ],
)
def test_cap_layout_eeg_positions_come_from_template(
    study_cls: tp.Any, timeline: dict[str, tp.Any], vhdr: str | None, tmp_path: Path
) -> None:
    study = study_cls(path=tmp_path)
    names = ["Fp1", "Cz", "Oz", "O9"]  # O9: not in the template
    if vhdr is None:
        _write_seed_dv(study.path / "SEED-DV", names)
    else:
        _write_brainvision(study.path / vhdr, names)
    raw = study._load_raw(timeline)  # noqa: SLF001
    expected = mne.io.RawArray(
        np.zeros((len(names), 1)), mne.create_info(names, 1000.0, "eeg"), verbose=False
    )
    set_template_montage(expected)
    np.testing.assert_allclose(
        [ch["loc"][:3] for ch in raw.info["chs"]],
        [ch["loc"][:3] for ch in expected.info["chs"]],
        err_msg="positions from the file's cap layout, not the 10-05 template",
    )


def _layout_raw(names: list[str], types: str | list[str] = "eeg") -> mne.io.RawArray:
    """A recording whose EEG positions are a sphere read as the head frame."""
    info = mne.create_info(names, 100.0, types)
    raw = mne.io.RawArray(np.zeros((len(names), 10)), info, verbose=False)
    eeg = [n for n, t in zip(names, raw.get_channel_types()) if t == "eeg"]
    sphere = {n: 0.095 * np.eye(3)[i % 3] for i, n in enumerate(eeg)}
    raw.set_montage(mne.channels.make_dig_montage(ch_pos=sphere, coord_frame="head"))
    return raw


def _assert_template_positions(
    raw: mne.io.BaseRaw,
    electrodes: tp.Mapping[str, str | None],
    montage: str = "colin27_1005",
) -> None:
    """Channel -> its template electrode in the head frame (None: no position)."""
    template = mne.channels.make_standard_montage(montage)
    to_head = mne.channels.compute_native_head_t(template)
    positions = template.get_positions()["ch_pos"]
    locs = {ch["ch_name"]: ch["loc"][:3] for ch in raw.info["chs"]}
    for name, electrode in electrodes.items():
        if electrode is None:
            assert np.isnan(locs[name]).all(), f"{name} is not in the template"
        else:
            head = mne.transforms.apply_trans(to_head, positions[electrode])
            np.testing.assert_allclose(locs[name], head, atol=1e-9, err_msg=name)


@pytest.mark.parametrize(
    "study_cls,ffc5",
    [
        (moabb2025.Barachant2012Robust, "FFC5"),
        (moabb2025.Dornhege2004Boosting, "FFC5h"),  # Berlin label
        (moabb2025.Hoffmann2008Efficient, "FFC5"),
        (moabb2025.Jao2023Eeg, "FFC5"),
        (moabb2025.Kalunga2016Online, "FFC5"),
        (moabb2025.Liu2024Eeg, "FFC5"),
        (moabb2025.Thielen2015Broad, "FFC5"),
        (moabb2025.Thielen2021From, "FFC5"),
        (moabb2025.Oikonomou2016ComparativeA, None),  # EGI names: MOABB's positions
    ],
)
def test_moabb_eeg_positions_come_from_template(
    study_cls: tp.Any, ffc5: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _layout_raw(["Fp1", "cz", "FFC5", "O9"])
    layout = np.array([ch["loc"][:3] for ch in raw.info["chs"]])
    data = {1: {"0": {"0": raw}}}
    monkeypatch.setattr(moabb2025, "_get_cached_moabb_data", lambda *_: data)
    study = study_cls(path=tmp_path)
    (study.path / "download").mkdir(parents=True)
    loaded = study._load_raw({"subject": 1, "session": "0", "run": "0"})  # noqa: SLF001
    if ffc5 is None:
        locs = [ch["loc"][:3] for ch in loaded.info["chs"]]
        np.testing.assert_allclose(locs, layout, err_msg="MOABB's positions replaced")
    else:
        electrodes = {"Fp1": "Fp1", "cz": "Cz", "FFC5": ffc5, "O9": None}
        _assert_template_positions(loaded, electrodes)


def test_grossewentrup2009_digitization_moves_to_fsaverage_head_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a whole-scalp digitization without fiducials, 3 cm above a head-frame layout
    template = mne.channels.make_standard_montage("colin27_1020")
    to_head = mne.channels.compute_native_head_t(template)
    positions = template.get_positions()["ch_pos"]
    names = list(positions)
    head = mne.transforms.apply_trans(to_head, np.array(list(positions.values())))
    raw = mne.io.RawArray(
        np.zeros((len(names), 10)), mne.create_info(names, 100.0, "eeg"), verbose=False
    )
    shifted = dict(zip(names, head + [0.0, 0.0, 0.03]))
    raw.set_montage(mne.channels.make_dig_montage(ch_pos=shifted, coord_frame="head"))
    data = {1: {"0": {"0": raw}}}
    monkeypatch.setattr(moabb2025, "_get_cached_moabb_data", lambda *_: data)
    study = moabb2025.GrosseWentrup2009Beamforming(path=tmp_path)
    (study.path / "download").mkdir(parents=True)
    loaded = study._load_raw({"subject": 1, "session": "0", "run": "0"})  # noqa: SLF001
    locs = np.array([ch["loc"][:3] for ch in loaded.info["chs"]])
    # translated only, back to within a few mm of the head-frame layout
    shift = locs - np.array(list(shifted.values()))
    np.testing.assert_allclose(shift, np.broadcast_to(shift[0], shift.shape), atol=1e-9)
    assert np.abs(shift[0] - [0.0, 0.0, -0.03]).max() < 0.008, shift[0]
    fiducials = {d["ident"]: d["r"] for d in loaded.info["dig"] if d["kind"] == 1}
    np.testing.assert_allclose(fiducials[2][[0, 2]], 0.0, atol=1e-6)  # nasion on +y
    assert fiducials[2][1] > 0.1


@pytest.mark.parametrize(
    "study_cls,timeline",
    [
        (Hinss2023Open, {"subject": "sub-01", "session": "ses-S1", "task": "PVT"}),
        (Miltiadous2023Dice, {"subject": "001", "task": "eyesclosed"}),
    ],
)
def test_eeglab_eeg_positions_come_from_template(
    study_cls: tp.Any,
    timeline: dict[str, tp.Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = ["FP1", "Cz", "T5", "O9", "ECG1"]
    raw = _layout_raw(names, ["eeg"] * 4 + ["ecg"])
    monkeypatch.setattr(mne.io, "read_raw_eeglab", lambda *_, **__: raw)
    loaded = study_cls(path=tmp_path)._load_raw(timeline)  # noqa: SLF001
    _assert_template_positions(loaded, {"FP1": "Fp1", "Cz": "Cz", "T5": "T5", "O9": None})


def test_shirazi2024hbn_eeg_positions_come_from_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    template = mne.channels.make_standard_montage("GSN-HydroCel-129")
    native = template.get_positions()["ch_pos"]
    info = mne.create_info(list(native), 500.0, "eeg")
    # what read_raw_eeglab makes of HBN's chanlocs: native coordinates as head ones
    raw = mne.io.RawArray(np.zeros((len(native), 10)), info.copy())
    raw.set_montage(mne.channels.make_dig_montage(ch_pos=native, coord_frame="head"))
    monkeypatch.setattr(mne.io, "read_raw_eeglab", lambda *args, **kwargs: raw)
    study = Shirazi2024Hbn(path=tmp_path)
    download = study.path / "R5" / "download"
    download.mkdir(parents=True)
    task = "task-contrastChangeDetection"
    (download / f"{task}_eeg.json").write_text('{"EEGReference": "Cz"}', encoding="utf8")

    timeline = {"subject": "sub-NDARAA000AAA", "task": task, "run": None, "release": "R5"}
    loaded = study._load_raw(timeline)  # noqa: SLF001
    head = info.set_montage(template)
    np.testing.assert_allclose(
        [ch["loc"][:3] for ch in loaded.info["chs"]],
        [ch["loc"][:3] for ch in head["chs"]],
        atol=1e-9,
    )


@pytest.mark.parametrize("module", [albrecht2019increased, hollenstein2018zuco])
def test_eeglab_mat_microvolts_load_as_volts(
    module: tp.Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # EEGLAB stores microvolts; MNE's RawArray takes volts
    names = ["E1", "E2"] if module is hollenstein2018zuco else ["Fz", "Cz"]
    data = np.array([[10.0, -20.0, 30.0], [-5.0, 0.0, 5.0]])
    eeg = {"data": data.copy(), "srate": 100, "chanlocs": [{"labels": n} for n in names]}
    loadmat = lambda *args, **kwargs: {"EEG": eeg}  # noqa: E731
    if module is albrecht2019increased:
        monkeypatch.setattr(module, "loadmat", loadmat)
        loader = module.Albrecht2019Increased(path=tmp_path)
        ced = loader.path / "download" / "MMN_ElectrodeCoords_MA2.ced"
        ced.parent.mkdir(parents=True)
        ced.write_text("labels\n" + "\n".join(names) + "\n", encoding="utf8")
        timeline = {"subject": "CC_EEG_s101_P"}
    else:
        monkeypatch.setattr(module.sio, "loadmat", loadmat)
        loader = module.Hollenstein2018Zuco(path=tmp_path)
        timeline = {"subject": "ZAB", "task": "task2-NR", "run": "NR1"}
    raw = loader._load_eeg(timeline)
    np.testing.assert_allclose(raw.get_data(), data * 1e-6)


def test_emd_videos_are_a_manual_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from neuralfetch import download

    calls: list[str] = []

    class _Openneuro:
        def __init__(self, study: str, **kwargs: tp.Any) -> None:
            calls.append(study)

        def download(self, overwrite: bool = False) -> None:
            pass

    monkeypatch.setattr(download, "Openneuro", _Openneuro)
    study = Gifford2026Large(path=tmp_path)
    with pytest.raises(RuntimeError, match="stimulus_set.zip") as err:
        study._download()
    assert f"{study._stimuli_dir()}/train/<stim_id:04d>.mp4" in str(err.value)
    assert calls == ["ds008257"], "the EEG still downloads"
    (study._stimuli_dir() / "train").mkdir(parents=True)  # videos unzipped by hand
    study._download()
    assert calls == ["ds008257"] * 2


@pytest.mark.parametrize(
    "name,edf",
    [
        ("Lopez2017Tuab", "train/normal/01_tcp_ar/aaaaaaav_s001_t000.edf"),
        ("Harati2015Tuev", "train/aaaaaaar/aaaaaaar_00000001.edf"),
        ("VonWeltin2017Tusl", "aaaaaaju/s005_2010/01_tcp_ar/aaaaaaju_s005_t000.edf"),
        ("Shah2018Tusz", "train/aaaaaaac/s001_2002/02_tcp_le/aaaaaaac_s001_t000.edf"),
    ],
)
def test_tuh_skips_files_in_edf_folder(name: str, edf: str, tmp_path: Path) -> None:
    """A file next to the TUH split/subject folders (e.g. an rsync'd .htaccess)."""
    study = ns.Study.catalog()[name](path=tmp_path)
    (study.path / "edf" / edf).parent.mkdir(parents=True)
    (study.path / "edf" / edf).touch()
    (study.path / "edf" / ".htaccess").touch()
    assert len(list(study.iter_timelines())) == 1
