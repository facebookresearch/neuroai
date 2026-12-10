# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import typing as tp
from pathlib import Path

import h5py
import mne
import numpy as np
import pandas as pd
import pytest

from neuralset.events import fmri_derivatives
from neuralset.events.testing.examplemultimodal import _make_fnirs

from . import study as bids


def _write_tree(root: Path, files: dict[str, tp.Any]) -> None:
    """Write files: .json as JSON, .tsv as a table, callables call(path), others empty."""
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if callable(content):
            content(path)
        elif path.suffix == ".json":
            path.write_text(json.dumps(content), encoding="utf8")
        elif path.suffix == ".tsv":
            pd.DataFrame(content).to_csv(path, sep="\t", index=False, na_rep="n/a")
        else:
            path.write_bytes(b"")


def _inst(cls: type[tp.Any], path: Path) -> tp.Any:
    obj = object.__new__(cls)
    object.__setattr__(obj, "path", path)
    return obj


def _write_snirf(path: Path) -> None:
    """A 4-channel SNIRF recording with 'left' stimuli at 2 s and 12 s."""
    _make_fnirs(path.parent, path.name, 4, 10.0, np.random.RandomState(0))
    with h5py.File(path, "a") as f:
        stim = f["nirs"].create_group("stim1")
        stim.create_dataset("name", data=np.bytes_("left"))
        stim.create_dataset("data", data=np.array([[2.0, 5.0, 1.0], [12.0, 5.0, 1.0]]))


def _annex_symlink(path: Path) -> None:
    """Locked-annex placeholder of an unfetched file: a broken link into .git/annex."""
    path.symlink_to(path.parent / ".git" / "annex" / "missing")


def _annex_pointer(path: Path) -> None:
    """Unlocked/adjusted-annex placeholder of an unfetched file: a pointer file."""
    path.write_text("/annex/objects/MD5E-s123--abc.nii.gz\n", encoding="utf8")


_RECORDINGS: dict[str, dict[str, tp.Any]] = {
    "meg": {
        "sub-01/ses-rest/meg/sub-01_ses-rest_task-rest_run-01_meg.fif": None,
        "sub-01/ses-rest/meg/sub-01_ses-rest_task-rest_run-01_events.tsv": [
            {"onset": 1.0, "duration": 0.5, "trial_type": "audio", "stim_file": "a.wav"},
            {"onset": 3.0, "duration": 1.0, "trial_type": "visual"},
        ],
    },
    "eeg": {
        "sub-02/eeg/sub-02_task-oddball_run-01_eeg.edf": None,
        "sub-02/eeg/sub-02_task-oddball_run-01_events.tsv": [
            {"onset": 0.5, "duration": 0.1, "trial_type": "target"}
        ],
    },
    "ieeg": {
        "sub-04/ieeg/sub-04_task-motor_run-01_ieeg.edf": None,
        "sub-04/ieeg/sub-04_task-motor_run-01_events.tsv": [
            {"onset": 2.0, "duration": 0.3, "trial_type": "hand"}
        ],
    },
    "fmri": {
        "sub-03/ses-01/func/sub-03_ses-01_task-vis_run-01_bold.nii.gz": None,
        "sub-03/ses-01/func/sub-03_ses-01_task-vis_run-01_events.tsv": [
            {"onset": 10.0, "duration": 2.0, "trial_type": "face", "stim_file": "f.jpg"}
        ],
        "sub-03/ses-01/func/sub-03_ses-01_task-vis_run-01_bold.json": {
            "RepetitionTime": 1.5
        },
    },
    "fnirs": {
        "sub-06/nirs/sub-06_task-tapping_nirs.snirf": _write_snirf,
        "sub-06/nirs/sub-06_task-tapping_events.tsv": [
            {"onset": 2.0, "duration": 5.0, "trial_type": "left"}
        ],
    },
}
_BOLD = "sub-01/func/sub-01_task-rest_bold.nii.gz"


@pytest.mark.parametrize(
    "rows, checks",
    [
        (
            [
                {
                    "onset": 1.0,
                    "duration": 0.5,
                    "trial_type": "audio",
                    "stim_file": "a.wav",
                }
            ],
            {
                "start": 1.0,
                "type": "Stimulus",
                "description": "audio",
                "filepath": "a.wav",
            },
        ),
        ([{"onset": 2.0, "duration": 1.0}], {"type": "Stimulus"}),
        (
            [
                {
                    "onset": 0.0,
                    "duration": 0.1,
                    "trial_type": "go",
                    "response_time": 0.4,
                }
            ],
            {"type": "Stimulus", "description": "go", "response_time": 0.4},
        ),
    ],
    ids=["renames", "default_type", "extra_cols"],
)
def test_column_mapping(tmp_path: Path, rows: list[dict], checks: dict) -> None:
    _write_tree(tmp_path, {"events.tsv": rows})
    df = _inst(bids.BidsMeg, tmp_path)._parse_bids_events(tmp_path / "events.tsv")
    for col, val in checks.items():
        assert df.iloc[0][col] == val
    assert "onset" not in df.columns


@pytest.mark.parametrize("modality", ["meg", "eeg", "ieeg", "fmri"])
def test_sidecar_found(tmp_path: Path, modality: str) -> None:
    files = _RECORDINGS[modality]
    _write_tree(tmp_path, files)
    (recording,) = (rel for rel in files if rel.endswith((".fif", ".edf", ".nii.gz")))
    result = _inst(bids.BidsMeg, tmp_path)._find_events_tsv(tmp_path / recording)
    assert result is not None and result.name.endswith("_events.tsv")


def test_missing_sidecar(tmp_path: Path) -> None:
    fake = "sub-01/meg/sub-01_task-x_meg.fif"
    _write_tree(tmp_path, {fake: None})
    assert _inst(bids.BidsMeg, tmp_path)._find_events_tsv(tmp_path / fake) is None


@pytest.mark.parametrize(
    "modality, cls, expected",
    [
        (
            "meg",
            bids.BidsMeg,
            {"subject": "01", "session": "rest", "task": "rest", "run": "01"},
        ),
        ("eeg", bids.BidsEeg, {"subject": "02", "task": "oddball", "run": "01"}),
        ("ieeg", bids.BidsIeeg, {"subject": "04", "task": "motor", "run": "01"}),
        (
            "fmri",
            bids.BidsFmri,
            {"subject": "03", "session": "01", "task": "vis", "run": "01"},
        ),
        (
            "fnirs",
            bids.BidsFnirs,
            {"subject": "06", "task": "tapping", "extension": ".snirf"},
        ),
    ],
    ids=["meg", "eeg", "ieeg", "fmri", "fnirs"],
)
def test_discovers_file(
    tmp_path: Path, modality: str, cls: type, expected: dict[str, tp.Any]
) -> None:
    _write_tree(tmp_path, _RECORDINGS[modality])
    timelines = list(_inst(cls, tmp_path).iter_timelines())
    assert len(timelines) == 1
    for key, val in expected.items():
        assert timelines[0][key] == val


@pytest.mark.parametrize(
    "cls, relpath, count",
    [
        (bids.BidsMeg, "derivatives/sub-01/meg/sub-01_task-rest_meg.fif", 0),
        (bids.BidsMeg, "sub-emptyroom/meg/sub-emptyroom_task-noise_meg.fif", 0),
        (bids.BidsEeg, "sub-emptyroom/eeg/sub-emptyroom_task-test_eeg.edf", 1),
        (
            bids.BidsFmri,
            "derivatives/sub-01/func/sub-01_task-x_run-01_bold.nii.gz",
            0,
        ),
    ],
    ids=[
        "meg-derivatives",
        "meg-emptyroom",
        "eeg-keeps-emptyroom",
        "fmri-derivatives",
    ],
)
def test_ignore_filtering(tmp_path: Path, cls: type, relpath: str, count: int) -> None:
    _write_tree(tmp_path, {relpath: None})
    assert len(list(_inst(cls, tmp_path).iter_timelines())) == count


def test_brainvision_triplet_deduplicated(tmp_path: Path) -> None:
    stem = "sub-05/ieeg/sub-05_task-motor_run-01_ieeg"
    _write_tree(tmp_path, {f"{stem}{ext}": None for ext in (".vhdr", ".eeg", ".vmrk")})
    timelines = list(_inst(bids.BidsIeeg, tmp_path).iter_timelines())
    msg = (
        "a .vhdr/.eeg/.vmrk triplet must yield one timeline: without an extensions "
        "filter each sidecar surfaces as its own match"
    )
    assert len(timelines) == 1, msg
    msg = ".eeg and .vmrk are no read_raw_bids / mne.io.read_raw entry points"
    assert timelines[0]["extension"] == ".vhdr", msg


@pytest.mark.parametrize(
    "modality, cls, device, event_types, ext, special",
    [
        ("meg", bids.BidsMeg, "Meg", {"Meg", "Stimulus"}, ".fif", True),
        ("eeg", bids.BidsEeg, "Eeg", {"Eeg", "Stimulus"}, ".edf", True),
        ("fmri", bids.BidsFmri, "Fmri", {"Fmri", "Stimulus"}, ".nii.gz", False),
        ("fnirs", bids.BidsFnirs, "Fnirs", {"Fnirs", "Stimulus"}, ".snirf", True),
    ],
    ids=["meg", "eeg", "fmri", "fnirs"],
)
def test_load_timeline_events(
    tmp_path: Path,
    modality: str,
    cls: type,
    device: str,
    event_types: set,
    ext: str,
    special: bool,
) -> None:
    _write_tree(tmp_path, _RECORDINGS[modality])
    inst = _inst(cls, tmp_path)
    tl = list(inst.iter_timelines())[0]
    events = inst._load_timeline_events(tl)
    device_row = events[events.type == device].iloc[0]
    filepath = device_row["filepath"]
    if special:
        msg = "MNE modalities read through read_raw_bids: a SpecialLoader JSON spec"
        assert filepath.startswith("{"), msg
        assert "_load_raw" in filepath
        assert tl["extension"] == ext
    else:
        assert filepath.endswith(ext)
        assert not filepath.startswith("{")
    assert set(events.type) == event_types


@pytest.mark.parametrize(
    "files, starts",
    [
        (_RECORDINGS["fnirs"], [2.0]),
        ({"sub-06/nirs/sub-06_task-tapping_nirs.snirf": _write_snirf}, [2.0, 12.0]),
    ],
    ids=["events_tsv", "annotations"],
)
def test_fnirs_stimuli_source(
    tmp_path: Path, files: dict[str, tp.Any], starts: list[float]
) -> None:
    _write_tree(tmp_path, files)
    inst = _inst(bids.BidsFnirs, tmp_path)
    stimuli = inst._load_timeline_events(next(inst.iter_timelines())).query(
        "type == 'Stimulus'"
    )
    assert list(stimuli.start) == starts
    assert set(stimuli.description) == {"left"}


def test_fnirs_td_moments_as_cw() -> None:
    # moments 0-2 of two wavelengths, as MNE reads SNIRF dataType 301
    names, types = [], []
    for wavelength in (690, 905):
        for order, kind in enumerate(("intensity", "mean", "variance")):
            names.append(f"S1_D1 {wavelength} moment{order}")
            types.append(f"fnirs_td_moments_{kind}")
    info = mne.create_info(names, 5.0, types)
    for channel, name in zip(info["chs"], names):
        channel["loc"][3:9] = [0.0, 0.0, 0.0, 0.03, 0.0, 0.0]  # 3 cm apart
        channel["loc"][9] = float(name.split()[1])
    rng = np.random.RandomState(0)
    raw = mne.io.RawArray(1e4 + rng.rand(len(names), 500), info, verbose="ERROR")
    assert bids._td_moments_as_cw(raw.copy().pick("fnirs_td_moments_mean")).ch_names
    cw = bids._td_moments_as_cw(raw)
    assert cw.ch_names == ["S1_D1 690", "S1_D1 905"]
    assert set(cw.get_channel_types()) == {"fnirs_cw_amplitude"}
    np.testing.assert_array_equal(cw.get_data(), raw.get_data(picks=[0, 3]))
    od = mne.preprocessing.nirs.optical_density(cw, verbose="ERROR")
    hb = mne.preprocessing.nirs.beer_lambert_law(od, ppf=0.1)
    assert set(hb.get_channel_types()) == {"hbo", "hbr"}
    assert np.isfinite(hb.get_data()).all()


def test_reads_file_split_not_split(tmp_path: Path) -> None:
    inst = _inst(bids.BidsEeg, tmp_path)
    tl = {
        "subject": "01",
        "task": "rest",
        "run": "01",
        "file_split": "01",
        "split": "train",  # dataset split — must NOT reach the path
        "extension": ".edf",
    }
    bp = inst._get_bids_path(tl)
    msg = "the BIDS split entity is file_split, never the dataset split"
    assert bp.split == "01", msg


def test_modality_overrides(tmp_path: Path) -> None:
    # defaults: the class datatype and suffix
    inst = _inst(bids.BidsEeg, tmp_path)
    tl = {"subject": "01", "task": "rest", "extension": ".wav"}
    bp = inst._get_bids_path(tl, datatype="beh", suffix="beh", recording="vocal")
    msg = "datatype/suffix/recording target a co-recorded modality (e.g. beh audio)"
    assert (bp.datatype, bp.suffix, bp.recording) == ("beh", "beh", "vocal"), msg

    bp_default = inst._get_bids_path({"subject": "01", "task": "rest"})
    assert (bp_default.datatype, bp_default.suffix, bp_default.recording) == (
        "eeg",
        "eeg",
        None,
    )


def test_single_root_honours_override(tmp_path: Path) -> None:
    _write_tree(tmp_path, {"ds001234/dataset_description.json": {"Name": "raw"}})

    class _Overridden(bids.BidsMeg):
        def _bids_root(self) -> Path:
            return self.path / "elsewhere"

    msg = "four studies override _bids_root(): discovery must follow it"
    assert _inst(_Overridden, tmp_path)._bids_roots() == [tmp_path / "elsewhere"], msg


@pytest.mark.parametrize(
    "raw, derivative, path, roots, msg",
    [
        ((".",), (), ".", ["."], ""),
        (("ds001234",), (), ".", ["ds001234"], ""),
        ((), (), ".", ["."], "no dataset_description.json: fall back to path"),
        ((), (), "does_not_exist", ["does_not_exist"], "missing path: as-is, no error"),
        (
            ("download/NYU", "download/Yale"),
            (),
            ".",
            ["download/NYU", "download/Yale"],
            "one BIDS dataset per site: ABIDE-I (24 roots), ABIDE-II (19), ADHD-200 (10)",
        ),
        (
            ("download",),
            ("fmriprep", "fmriprep-mni6cifti"),
            ".",
            ["download"],
            "as the Pinho study: download/ and fMRIPrep trees with their own descriptions",
        ),
        (
            ("download",),
            ("bids-derivatives",),
            ".",
            ["download"],
            "a derivative tree sorting ahead of the raw root must not win",
        ),
    ],
    ids=[
        "root",
        "accession-subfolder",
        "no-description",
        "missing-path",
        "sibling-sites",
        "derivative-siblings",
        "derivative-sorting-first",
    ],
)
def test_bids_roots(
    tmp_path: Path,
    raw: tuple[str, ...],
    derivative: tuple[str, ...],
    path: str,
    roots: list[str],
    msg: str,
) -> None:
    _write_tree(
        tmp_path,
        {f"{name}/dataset_description.json": {"Name": "raw"} for name in raw}
        | {
            f"{name}/dataset_description.json": {
                "Name": "derivative",
                "DatasetType": "derivative",
            }
            for name in derivative
        },
    )
    expected = [tmp_path / root for root in roots]
    for cls in (bids._BidsMixin, bids.BidsMeg, bids.BidsEeg, bids.BidsIeeg):
        inst = _inst(cls, tmp_path / path)
        assert inst._bids_roots() == expected, f"{cls.__name__}: {msg}"
        if len(expected) > 1:
            with pytest.raises(ValueError, match="no single _bids_root"):
                inst._bids_root()  # picking the first would analyze one site of many
        else:
            assert inst._bids_root() == expected[0], f"{cls.__name__}: {msg}"


@pytest.mark.parametrize(
    "sidecar, tr, expected, reason",
    [
        ("sub-03/ses-01/func/sub-03_ses-01_task-vis_run-01_bold.json", 1.5, 1.5, ""),
        (
            "sub-03/sub-03_task-vis_bold.json",
            2.5,
            2.5,
            "keeps sub, drops ses and run: a strip-sub-first chain never generates it",
        ),
        (
            "task-vis_bold.json",
            3.0,
            3.0,
            "one task-<label>_bold.json for the collection, as many OpenNeuro datasets",
        ),
        # A run-02 sidecar carries an entity that contradicts run-01.
        ("sub-03/ses-01/func/sub-03_ses-01_task-vis_run-02_bold.json", 9.0, None, ""),
        (None, None, None, ""),
    ],
    ids=["own", "subject", "dataset", "other-run", "missing"],
)
def test_tr_from_sidecars(
    tmp_path: Path,
    sidecar: str | None,
    tr: float | None,
    expected: float | None,
    reason: str,
) -> None:
    fmri_without_tr = {
        k: v for k, v in _RECORDINGS["fmri"].items() if not k.endswith(".json")
    }
    _write_tree(
        tmp_path, {**fmri_without_tr, "dataset_description.json": {"Name": "raw"}}
    )
    if sidecar is not None:
        _write_tree(tmp_path, {sidecar: {"RepetitionTime": tr}})
    inst = _inst(bids.BidsFmri, tmp_path)
    timeline = list(inst.iter_timelines())[0]
    if expected is None:
        with pytest.raises(ValueError, match="Cannot determine TR"):
            inst._get_tr(timeline)
    else:
        assert inst._get_tr(timeline) == expected, reason


def test_class_tr_without_sidecar(tmp_path: Path) -> None:
    fmri_without_tr = {
        k: v for k, v in _RECORDINGS["fmri"].items() if not k.endswith(".json")
    }
    _write_tree(tmp_path, fmri_without_tr)

    class _CustomTr(bids.BidsFmri):
        TR: tp.ClassVar[float | None] = 2.0

    inst = _inst(_CustomTr, tmp_path)
    assert inst._get_tr(list(inst.iter_timelines())[0]) == 2.0


def test_raw_fmri_row(tmp_path: Path) -> None:
    _write_tree(tmp_path, _RECORDINGS["fmri"])
    inst = _inst(bids.BidsFmri, tmp_path)
    events = inst._load_timeline_events(list(inst.iter_timelines())[0])
    row = events[events.type == "Fmri"].iloc[0]
    assert row["frequency"] == pytest.approx(1.0 / 1.5)
    msg = "raw BOLD is unregistered and unprocessed: fMRIPrep outputs can claim T1w"
    assert (row["space"], row["preproc"]) == ("custom", "custom"), msg


# BidsFmri scans filenames: BIDSPath models no MRI entities (dir, echo, part...)


def test_phase_encoding_pair_keeps_own_events(tmp_path: Path) -> None:
    for direction, onset in (("ap", 11.0), ("pa", 11.117)):
        stem = f"sub-01/ses-03/func/sub-01_ses-03_task-emotion_dir-{direction}"
        _write_tree(
            tmp_path,
            {
                f"{stem}_bold.nii.gz": None,
                f"{stem}_events.tsv": [
                    {"onset": onset, "duration": 3.0, "trial_type": "shape"}
                ],
                f"{stem}_bold.json": {"RepetitionTime": 2.0},
            },
        )

    inst = _inst(bids.BidsFmri, tmp_path)
    timelines = sorted(inst.iter_timelines(), key=lambda tl: tl["direction"])
    assert [tl["direction"] for tl in timelines] == ["ap", "pa"]
    onsets = []
    for tl in timelines:
        stimuli = inst._load_timeline_events(tl).query("type == 'Stimulus'")
        assert len(stimuli) == 1
        onsets.append(stimuli.iloc[0]["start"])
    msg = "dir-ap and dir-pa have their own timing: 83 of 117 ds002685 pairs differ"
    assert onsets == [11.0, 11.117], msg


@pytest.mark.parametrize(
    "func_dir, names, expected, msg",
    [
        (
            "sub-01/func",
            (
                "sub-01_task-rest_echo-1_bold.nii.gz",
                "sub-01_task-rest_echo-2_bold.nii.gz",
            ),
            {"echo": ("1", "2")},
            "",
        ),
        ("sub-01/func", ("sub-01_task-rest_bold.nii",), {}, ""),
        (
            "sub-01/ses-02/func",
            ("sub-01_ses-02_task-rest_bold.nii.gz",),
            {"subject": ("01",), "session": ("02",)},
            "",
        ),
        (
            "sub-01/func",
            ("sub-01_task-rest_acq-mb4_ce-gad_rec-mag_dir-ap_run-1_chunk-2_bold.nii.gz",),
            {
                "ceagent": ("gad",),
                "reconstruction": ("mag",),
                "direction": ("ap",),
                "chunk": ("2",),
            },
            "ce and rec sit between acq and dir: a fixed pattern without them rejects all",
        ),
        (
            "sub-01/func",
            ("sub-01_task-rest_bold.nii.gz", "sub-01_task-rest_sbref.nii.gz"),
            {},
            "_sbref single-band references calibrate a run, they are not recordings",
        ),
    ],
    ids=["multi-echo", "uncompressed-nifti", "session", "every-entity", "sbref-skipped"],
)
def test_bold_discovered(
    tmp_path: Path,
    func_dir: str,
    names: tuple[str, ...],
    expected: dict[str, tuple[str, ...]],
    msg: str,
) -> None:
    _write_tree(tmp_path / func_dir, dict.fromkeys(names))
    inst = _inst(bids.BidsFmri, tmp_path)
    timelines = sorted(inst.iter_timelines(), key=lambda tl: tl["bold_path"])
    bolds = sorted(name for name in names if "_bold." in name)
    assert [Path(tl["bold_path"]).name for tl in timelines] == bolds, msg
    for key, values in expected.items():
        assert tuple(tl[key] for tl in timelines) == values, msg


@pytest.mark.parametrize(
    "stem",
    ["sub-01_task-rest_foo", "sub-01_task-rest_space-MNI"],
    ids=["no-hyphen", "non-raw-entity"],
)
def test_malformed_name_warns_and_skips(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, stem: str
) -> None:
    _write_tree(tmp_path, {f"sub-01/func/{stem}_bold.nii.gz": None})
    with caplog.at_level("WARNING"):
        timelines = list(_inst(bids.BidsFmri, tmp_path).iter_timelines())
    assert timelines == []
    assert "not a BIDS BOLD filename" in caplog.text


def test_ignore_matched_below_root_only(tmp_path: Path) -> None:
    # A study stored under a folder named like an IGNORE entry still loads.
    root = tmp_path / "derivatives-cache" / "study"
    _write_tree(root, {_BOLD: None})
    assert len(list(_inst(bids.BidsFmri, root).iter_timelines())) == 1


@pytest.mark.parametrize(
    "relative_dir",
    [
        "sourcedata/sub-01/func",
        "sub-01/anat",
        "sub-02/func",
        "sub-01/ses-02/func",
        "sub-01/func/extra",
    ],
    ids=["sourcedata", "wrong-datatype", "wrong-subject", "wrong-session", "nested"],
)
def test_bold_outside_raw_func_dir_skipped(tmp_path: Path, relative_dir: str) -> None:
    _write_tree(tmp_path / relative_dir, {"sub-01_task-rest_bold.nii.gz": None})
    assert list(_inst(bids.BidsFmri, tmp_path).iter_timelines()) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_non_raw_trees_not_traversed(tmp_path: Path) -> None:
    _write_tree(tmp_path, {_BOLD: None})
    locked = tmp_path / "derivatives" / "fmriprep"
    locked.mkdir(parents=True)
    locked.chmod(0)
    try:
        timelines = list(_inst(bids.BidsFmri, tmp_path).iter_timelines())
    finally:
        locked.chmod(0o755)
    assert len(timelines) == 1


def test_broken_symlink_skipped(tmp_path: Path) -> None:
    _write_tree(tmp_path, {_BOLD: _annex_symlink})
    msg = "datalad/git-annex placeholder symlinks of unfetched files"
    assert list(_inst(bids.BidsFmri, tmp_path).iter_timelines()) == [], msg


def test_inherited_json_is_merged(tmp_path: Path) -> None:
    stem = "sub-01/func/sub-01_task-rest"
    _write_tree(
        tmp_path,
        {
            "dataset_description.json": {"Name": "raw"},
            "task-rest_bold.json": {"RepetitionTime": 3.0},
            f"{stem}_run-1_bold.nii.gz": None,
            f"{stem}_run-2_bold.nii.gz": None,
            f"{stem}_run-1_bold.json": {"SliceTiming": [0.0, 0.5]},
            f"{stem}_run-2_bold.json": {"RepetitionTime": 1.5},
        },
    )
    inst = _inst(bids.BidsFmri, tmp_path)
    trs = {tl["run"]: inst._get_tr(tl) for tl in inst.iter_timelines()}
    msg = "inheritance is additive; a nearer RepetitionTime overrides a farther one"
    assert trs == {"1": 3.0, "2": 1.5}, msg


def test_same_directory_sidecars_are_merged(tmp_path: Path) -> None:
    bold = "sub-01/func/sub-01_task-rest_run-1_bold.nii.gz"
    _write_tree(
        tmp_path,
        {
            "dataset_description.json": {"Name": "raw"},
            bold: None,
            "sub-01/func/sub-01_task-rest_bold.json": {
                "RepetitionTime": 2.0,
                "EchoTime": 0.03,
            },
            "sub-01/func/sub-01_task-rest_run-1_bold.json": {
                "SliceTiming": [0.0, 0.5],
                "EchoTime": 0.02,
            },
        },
    )
    assert [
        p.name for p in bids._inherited_sidecars(tmp_path / bold, "bold", "json")
    ] == [
        "sub-01_task-rest_run-1_bold.json",
        "sub-01_task-rest_bold.json",
    ]
    inst = _inst(bids.BidsFmri, tmp_path)
    msg = "both apply to run-1: the more specific one alone lacks RepetitionTime"
    assert inst._get_tr(list(inst.iter_timelines())[0]) == 2.0, msg


def test_echoes_share_run_level_events(tmp_path: Path) -> None:
    # Multi-echo runs ship one events table without `echo`.
    run = "sub-01/func/sub-01_task-rest_run-1"
    _write_tree(
        tmp_path,
        {
            f"{run}_echo-1_bold.nii.gz": None,
            f"{run}_echo-2_bold.nii.gz": None,
            f"{run}_bold.json": {"RepetitionTime": 2.0},
            f"{run}_events.tsv": [{"onset": 5.0, "duration": 1.0, "trial_type": "cue"}],
        },
    )
    inst = _inst(bids.BidsFmri, tmp_path)
    for tl in inst.iter_timelines():
        events = inst._load_timeline_events(tl)
        assert set(events.type) == {"Fmri", "Stimulus"}, tl["echo"]


def test_inherited_events_tsv_attaches_for_fmri(tmp_path: Path) -> None:
    _write_tree(
        tmp_path,
        {
            _BOLD: None,
            "sub-01/func/sub-01_task-rest_bold.json": {"RepetitionTime": 2.0},
            "dataset_description.json": {"Name": "raw"},
            "task-rest_events.tsv": [
                {"onset": 5.0, "duration": 1.0, "trial_type": "cue"}
            ],
        },
    )
    inst = _inst(bids.BidsFmri, tmp_path)
    events = inst._load_timeline_events(list(inst.iter_timelines())[0])
    assert set(events.type) == {"Fmri", "Stimulus"}


def test_inherited_events_tsv_ignored_for_mne_modalities(tmp_path: Path) -> None:
    recording = "sub-01/eeg/sub-01_task-rest_eeg.edf"
    _write_tree(
        tmp_path,
        {
            recording: None,
            "dataset_description.json": {"Name": "raw"},
            "task-rest_events.tsv": [{"onset": 5.0, "duration": 1.0}],
        },
    )
    msg = "fMRI-scoped: else MEG/EEG/iEEG get events, moving 17 studies' _info counts"
    events_tsv = _inst(bids.BidsEeg, tmp_path)._find_events_tsv(tmp_path / recording)
    assert events_tsv is None, msg


def test_fmri_same_label_across_sites_stays_distinct(tmp_path: Path) -> None:
    for site in ("CMU_a", "Yale"):
        _write_tree(
            tmp_path / "download" / site,
            {"dataset_description.json": {"Name": "raw"}, _BOLD: None},
        )
    inst = _inst(bids.BidsFmri, tmp_path)
    timelines = sorted(inst.iter_timelines(), key=lambda tl: tl["subject"])
    msg = "labels are unique within a dataset only: two sites' sub-01 must not merge"
    assert [(tl["subject"], tl["site"]) for tl in timelines] == [
        ("CMU_a_01", "CMU_a"),
        ("Yale_01", "Yale"),
    ], msg
    assert [tl["bids_root"] for tl in timelines] == ["download/CMU_a", "download/Yale"]
    assert [inst._bids_subject(tl) for tl in timelines] == ["01", "01"]
    assert [inst._bold_path(tl).parts[-4] for tl in timelines] == ["CMU_a", "Yale"]


def test_mne_same_label_across_sites_resolves_own_file(tmp_path: Path) -> None:
    for site in ("CMU_a", "Yale"):
        _write_tree(
            tmp_path / "download" / site,
            {"dataset_description.json": {"Name": "raw"}, **_RECORDINGS["eeg"]},
        )
    inst = _inst(bids.BidsEeg, tmp_path)
    timelines = sorted(inst.iter_timelines(), key=lambda tl: tl["subject"])
    assert [tl["subject"] for tl in timelines] == ["CMU_a_02", "Yale_02"]
    for tl in timelines:
        bp = inst._get_bids_path(tl)
        assert bp.subject == "02"
        assert bp.fpath.exists()
        assert tl["site"] in bp.fpath.parts


def test_single_root_subject_unprefixed(tmp_path: Path) -> None:
    _write_tree(tmp_path, _RECORDINGS["eeg"])
    (tl,) = _inst(bids.BidsEeg, tmp_path).iter_timelines()
    assert tl["subject"] == "02"
    assert "site" not in tl


def test_numeric_entities_keep_zero_padding() -> None:
    # pybids types `run` as `PaddedInt`; timeline identity needs the on-disk label.
    name = "sub-01_task-rest_run-01_echo-02_chunk-03_bold.nii.gz"
    entities, _, _ = bids._bids_entities(name) or ({}, "", "")
    assert (entities["run"], entities["echo"], entities["chunk"]) == ("01", "02", "03")


def test_modality_requirements() -> None:
    assert bids.BidsFmri.requirements == ("pybids",), "fMRI needs pybids, not mne-bids"
    assert not hasattr(bids._BidsMixin, "requirements")
    for cls in (bids.BidsMeg, bids.BidsEeg, bids.BidsIeeg):
        assert "mne-bids>=0.19" in cls.requirements, cls.__name__


def _fmri_rows(inst: tp.Any) -> list[pd.DataFrame]:
    out = []
    for tl in sorted(inst.iter_timelines(), key=lambda tl: tl["bold_path"]):
        events = inst._add_fmri_derivatives(tl, inst._load_timeline_events(tl))
        out.append(events[events.type == "Fmri"].reset_index(drop=True))
    return out


_MNI = "sub-01_task-rest_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz"
_MNI_MASK = "sub-01_task-rest_space-MNI152NLin2009cAsym_desc-brain_mask.nii.gz"
_T1W = "sub-01_task-rest_space-T1w_desc-preproc_bold.nii.gz"
_FMRIPREP_DESCRIPTION: dict[str, tp.Any] = {
    "Name": "fmriprep",
    "DatasetType": "derivative",
    "GeneratedBy": [{"Name": "fMRIPrep"}],
}
_RAW_ROOT: dict[str, tp.Any] = {
    "dataset_description.json": {"Name": "raw"},
    "task-rest_bold.json": {"RepetitionTime": 2.0},
}


@pytest.fixture
def fmriprep_func(tmp_path: Path) -> Path:
    """A raw root (TR 2 s) with an fMRIPrep tree; returns the tree's sub-01/func."""
    _write_tree(
        tmp_path,
        {
            **_RAW_ROOT,
            "derivatives/fmriprep/dataset_description.json": _FMRIPREP_DESCRIPTION,
        },
    )
    return tmp_path / "derivatives/fmriprep/sub-01/func"


@pytest.mark.parametrize(
    "stem, outputs, unfetched, spaces, filepath, mask, msg",
    [
        (
            "sub-01_task-rest",
            (_MNI, _MNI_MASK),
            {},
            ["MNI152NLin2009cAsym"],
            _MNI,
            _MNI_MASK,
            "",
        ),
        (
            "sub-01_task-rest",
            (
                "sub-01_task-rest_space-MNI152NLin2009cAsym_res-1_desc-preproc_bold.nii.gz",
                "sub-01_task-rest_space-MNI152NLin2009cAsym_res-2_desc-brain_mask.nii.gz",
            ),
            {},
            ["MNI152NLin2009cAsym"],
            "sub-01_task-rest_space-MNI152NLin2009cAsym_res-1_desc-preproc_bold.nii.gz",
            None,
            "",
        ),
        ("sub-01_task-rest", (_T1W,), {}, ["T1w"], _T1W, None, ""),
        (
            "sub-01_task-rest_part-mag",
            (
                _MNI,
                _MNI_MASK,
                "sub-01_task-rest_part-phase_space-T1w_desc-preproc_bold.nii.gz",
            ),
            {},
            ["MNI152NLin2009cAsym"],
            _MNI,
            _MNI_MASK,
            "a part-mag run takes outputs without part, never a part-phase one",
        ),
        (
            "sub-01_task-rest_part-mag",
            (
                "sub-01_task-rest_part-mag_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz",
            ),
            {},
            ["MNI152NLin2009cAsym"],
            "sub-01_task-rest_part-mag_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz",
            None,
            "",
        ),
        (
            "sub-01_task-rest_part-phase",
            (
                "sub-01_task-rest_part-phase_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz",
                _MNI,
            ),
            {},
            [],
            None,
            None,
            "fMRIPrep processes magnitude only: a phase run stays raw-only",
        ),
        (
            "sub-01_task-rest",
            (_MNI,),
            {_MNI_MASK: _annex_symlink},
            ["MNI152NLin2009cAsym"],
            _MNI,
            None,
            "",
        ),
        ("sub-01_task-rest", (), {_MNI: _annex_pointer}, [], None, None, ""),
        ("sub-01_task-rest", (), {}, [], None, None, ""),
    ],
    ids=[
        "mni-with-mask",
        "mask-other-resolution",
        "t1w-distinct-from-raw",
        "part-mag-takes-partless",
        "part-mag-in-name",
        "part-phase-raw-only",
        "unfetched-mask",
        "unfetched-pointer",
        "no-outputs",
    ],
)
def test_fmriprep_outputs_matched(
    tmp_path: Path,
    fmriprep_func: Path,
    stem: str,
    outputs: tuple[str, ...],
    unfetched: dict[str, tp.Callable[[Path], None]],
    spaces: list[str],
    filepath: str | None,
    mask: str | None,
    msg: str,
) -> None:
    _write_tree(tmp_path, {f"sub-01/func/{stem}_bold.nii.gz": None})
    _write_tree(fmriprep_func, dict.fromkeys(outputs) | unfetched)
    (rows,) = _fmri_rows(_inst(bids.BidsFmri, tmp_path))
    assert rows.space.tolist() == ["custom", *spaces], msg
    assert rows.preproc.tolist() == ["custom"] + ["fmriprep"] * len(spaces)
    assert rows.frequency.tolist() == [0.5] * len(rows)
    if filepath is not None:
        assert rows.filepath[1].endswith(filepath)
    if mask is None:
        assert "mask_filepath" not in rows or rows.mask_filepath[1:].isna().all()
    else:
        assert rows.mask_filepath[1].endswith(mask)


def test_discovered_under_bids_root_derivatives(tmp_path: Path) -> None:
    _write_tree(
        tmp_path / "download",
        {
            **_RAW_ROOT,
            _BOLD: None,
            "derivatives/fmriprep/dataset_description.json": _FMRIPREP_DESCRIPTION,
            f"derivatives/fmriprep/sub-01/func/{_MNI}": None,
        },
    )
    (rows,) = _fmri_rows(_inst(bids.BidsFmri, tmp_path))
    msg = "fMRIPrep's conventional output, inside the download/ BIDS root"
    assert rows.preproc.tolist() == ["custom", "fmriprep"], msg


@pytest.mark.parametrize(
    "tree, description, expected",
    [
        ("derivatives", _FMRIPREP_DESCRIPTION, ["custom", "fmriprep"]),
        (
            "derivatives/deepprep",
            {**_FMRIPREP_DESCRIPTION, "GeneratedBy": [{"Name": "DeepPrep"}]},
            ["custom", "deepprep"],
        ),
        ("derivatives/fmriprep-rerun", None, ["custom", "fmriprep"]),
        ("fmriprep", _FMRIPREP_DESCRIPTION, ["custom"]),
    ],
    ids=["flat", "other-pipeline", "no-description", "outside-derivatives"],
)
def test_derivative_tree_attached(
    tmp_path: Path, tree: str, description: dict | None, expected: list[str]
) -> None:
    _write_tree(
        tmp_path,
        {
            **_RAW_ROOT,
            _BOLD: None,
            f"{tree}/sub-01/func/{_MNI}": None,
        },
    )
    if description is not None:
        _write_tree(tmp_path, {f"{tree}/dataset_description.json": description})
    (rows,) = _fmri_rows(_inst(bids.BidsFmri, tmp_path))
    assert rows.preproc.tolist() == expected


@pytest.mark.parametrize(
    "meta", [[], "fMRIPrep", {"DatasetType": "derivative", "GeneratedBy": 1}]
)
def test_malformed_description_tolerated(tmp_path: Path, meta: tp.Any) -> None:
    tree = "derivatives/odd"
    _write_tree(
        tmp_path,
        {
            **_RAW_ROOT,
            _BOLD: None,
            f"{tree}/dataset_description.json": meta,
            f"{tree}/sub-01/func/{_MNI}": None,
        },
    )
    (rows,) = _fmri_rows(_inst(bids.BidsFmri, tmp_path))
    msg = "an odd description is no load error: found by structure, named by folder"
    assert rows.preproc.tolist() == ["custom", "odd"], msg


def test_unreadable_derivatives_ignored(tmp_path: Path) -> None:
    _write_tree(tmp_path, {**_RAW_ROOT, _BOLD: None})
    derivatives = tmp_path / "derivatives"
    derivatives.mkdir()
    derivatives.chmod(0o000)
    try:
        fmri_derivatives.find_derivatives.cache_clear()
        (rows,) = _fmri_rows(_inst(bids.BidsFmri, tmp_path))
    finally:
        derivatives.chmod(0o755)
    msg = "an unlistable derivatives/ must not stop the raw study from loading"
    assert rows.preproc.tolist() == ["custom"], msg


def test_study_reading_its_derivatives_left_alone(
    tmp_path: Path, fmriprep_func: Path
) -> None:
    _write_tree(tmp_path, {_BOLD: None})
    _write_tree(fmriprep_func, {_MNI: None, _T1W: None})

    class _Own(bids.BidsFmri):
        def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
            events = super()._load_timeline_events(timeline)
            own = dict(type="Fmri", start=0.0, filepath=str(fmriprep_func / _MNI))
            return pd.concat([events, pd.DataFrame([own])], ignore_index=True)

    (rows,) = _fmri_rows(_inst(_Own, tmp_path))
    assert len(rows) == 2 and rows.filepath[1].endswith(_MNI)


def test_echoes_share_combined_output(tmp_path: Path, fmriprep_func: Path) -> None:
    # fMRIPrep combines a multi-echo run into one echo-less output.
    _write_tree(fmriprep_func, {_MNI: None})
    for e in ("1", "2"):
        stem = f"sub-01_task-rest_echo-{e}"
        _write_tree(tmp_path, {f"sub-01/func/{stem}_bold.nii.gz": None})
        _write_tree(
            fmriprep_func,
            {f"{stem}_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz": None},
        )
    for rows in _fmri_rows(_inst(bids.BidsFmri, tmp_path)):
        assert len(rows) == 2
        assert rows.filepath[1].endswith(_MNI)


def test_unfetched_outputs_skipped(tmp_path: Path, fmriprep_func: Path) -> None:
    second = "derivatives/fmriprep-rerun"
    _write_tree(fmriprep_func, {_MNI: _annex_symlink})
    _write_tree(
        tmp_path,
        {
            _BOLD: None,
            f"{second}/dataset_description.json": _FMRIPREP_DESCRIPTION,
            f"{second}/sub-01/func/{_MNI}": None,
        },
    )
    (rows,) = _fmri_rows(_inst(bids.BidsFmri, tmp_path))
    assert rows.space.tolist() == ["custom", "MNI152NLin2009cAsym"]
    msg = "the unfetched output does not claim the space, the next tree does"
    assert rows.filepath[1].startswith(str(tmp_path / second / "sub-01/func")), msg


def test_gifti_needs_right_hemisphere(tmp_path: Path, fmriprep_func: Path) -> None:
    left = "sub-01_task-rest_hemi-L_space-fsaverage5_bold.func.gii"
    right = left.replace("hemi-L", "hemi-R")
    _write_tree(tmp_path, {_BOLD: None})
    _write_tree(fmriprep_func, {left: None})
    (rows,) = _fmri_rows(_inst(bids.BidsFmri, tmp_path))
    msg = "Fmri reads the hemi-R partner: a missing one would fail at read time"
    assert rows.space.tolist() == ["custom"], msg
    _write_tree(fmriprep_func, {right: _annex_pointer})
    (rows,) = _fmri_rows(_inst(bids.BidsFmri, tmp_path))
    assert rows.space.tolist() == ["custom"], "an unfetched hemi-R partner"
    (fmriprep_func / right).write_bytes(b"\0" * 512)
    (rows,) = _fmri_rows(_inst(bids.BidsFmri, tmp_path))
    assert rows.space.tolist() == ["custom", "fsaverage5"]


def test_surface_and_cifti_outputs(tmp_path: Path, fmriprep_func: Path) -> None:
    outputs = (
        "sub-01_task-rest_hemi-L_space-fsaverage_bold.func.gii",
        "sub-01_task-rest_hemi-R_space-fsaverage_bold.func.gii",
        "sub-01_task-rest_space-fsLR_den-91k_bold.dtseries.nii",
    )
    _write_tree(tmp_path, {_BOLD: None})
    _write_tree(fmriprep_func, dict.fromkeys(outputs))
    (rows,) = _fmri_rows(_inst(bids.BidsFmri, tmp_path))
    derived = rows[rows.preproc == "fmriprep"].set_index("space")
    assert sorted(derived.index) == ["fsLR", "fsaverage"]
    assert "hemi-L" in derived.filepath["fsaverage"]
    assert derived.spec["fsLR"] == {"den": "91k"}


def test_outputs_matched_by_entities(tmp_path: Path, fmriprep_func: Path) -> None:
    # `run-1` must not pick up `run-10`, nor `dir-ap` the `dir-pa` output.
    stems = ("sub-01_task-rest_dir-ap_run-1", "sub-01_task-rest_dir-pa_run-10")
    for stem in stems:
        _write_tree(tmp_path, {f"sub-01/func/{stem}_bold.nii.gz": None})
        _write_tree(
            fmriprep_func,
            {f"{stem}_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz": None},
        )
    for stem, rows in zip(stems, _fmri_rows(_inst(bids.BidsFmri, tmp_path)), strict=True):
        assert len(rows) == 2
        assert Path(rows.filepath[1]).name.startswith(f"{stem}_space-")


def test_acquisitions_keep_own_outputs(tmp_path: Path, fmriprep_func: Path) -> None:
    stems = ("sub-01_task-rest_acq-mb4_run-1", "sub-01_task-rest_acq-mb6_run-1")
    acq_less = "sub-01_task-rest_run-1_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz"
    _write_tree(fmriprep_func, {acq_less: None})
    for stem in stems:
        _write_tree(tmp_path, {f"sub-01/func/{stem}_bold.nii.gz": None})
        for desc in ("desc-preproc_bold", "desc-brain_mask"):
            _write_tree(
                fmriprep_func, {f"{stem}_space-MNI152NLin2009cAsym_{desc}.nii.gz": None}
            )
    for stem, rows in zip(stems, _fmri_rows(_inst(bids.BidsFmri, tmp_path)), strict=True):
        msg = "fMRIPrep keeps acq: acquisitions apart, an acq-less output fits neither"
        assert rows.preproc.tolist() == ["custom", "fmriprep"], msg
        prefix = f"{stem}_space-MNI152NLin2009cAsym_"
        assert Path(rows.filepath[1]).name.startswith(prefix)
        assert Path(rows.mask_filepath[1]).name.startswith(prefix)


def test_every_tree_kept_per_space(tmp_path: Path) -> None:
    # Select one with `derivatives_folder` in the events query.
    _write_tree(
        tmp_path,
        {
            **_RAW_ROOT,
            _BOLD: None,
            **{f"derivatives/{name}/sub-01/func/{_MNI}": None for name in "ab"},
        },
    )
    (rows,) = _fmri_rows(_inst(bids.BidsFmri, tmp_path))
    assert rows.derivatives_folder.tolist()[1:] == ["derivatives/a", "derivatives/b"]


def test_multi_root_skips_lookup(tmp_path: Path) -> None:
    # Sites can share subject labels, which one shared tree can't tell apart.
    for site in ("NYU", "Yale"):
        _write_tree(tmp_path / "download" / site, {**_RAW_ROOT, _BOLD: None})
    _write_tree(
        tmp_path / "derivatives/fmriprep",
        {"dataset_description.json": _FMRIPREP_DESCRIPTION, f"sub-01/func/{_MNI}": None},
    )
    for rows in _fmri_rows(_inst(bids.BidsFmri, tmp_path)):
        assert rows.preproc.tolist() == ["custom"]
