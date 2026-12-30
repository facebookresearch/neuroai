# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import re
from pathlib import Path

import h5py
import mne
import nibabel as nib
import numpy as np
import pytest

from neuralfetch.utils import anatomy, dkt_crosswalk
from neuralset.extractors.channels import (
    _nwb_unit_locations,
    _parse_ch_regions,
    _unit_positions,
)


def test_surface_ras_to_mni152_inverts_the_registration() -> None:
    # LIA like a conformed brain.mgz, so surface RAS differs from scanner RAS by c_ras
    data = np.zeros((6, 8, 10), dtype=np.float32)
    c_ras = np.array([9.0, -2.0, 4.0])
    affine = nib.MGHImage(data, np.eye(4)).header.get_vox2ras_tkr()
    affine[:3, 3] += c_ras
    brain = nib.MGHImage(data, affine)

    # reg_affine maps template -> subject, so the shift must come back out.
    shift = np.array([7.0, -3.0, 5.0])
    reg_affine = np.eye(4)
    reg_affine[:3, 3] = shift
    tkr = np.array([[0.0, 0.0, 0.0], [10.0, -20.0, 30.0]])

    out = anatomy.surface_ras_to_mni152(tkr, brain, reg_affine)
    np.testing.assert_allclose(out, tkr + c_ras - shift, atol=1e-6)

    with pytest.raises(ValueError, match=r"coords_mm must be \(N, 3\)"):
        anatomy.surface_ras_to_mni152(np.zeros(3), brain, reg_affine)
    with pytest.raises(ValueError, match=r"reg_affine must be \(4, 4\)"):
        anatomy.scanner_ras_to_mni152(np.zeros((4, 3)), np.eye(3))


def test_scanner_ras_to_mni152_follows_the_warp() -> None:
    # the SDR morph is inverted: an affine-only case cannot detect it
    pytest.importorskip("dipy")

    def blob(center: np.ndarray, n: int = 40, spacing: float = 2.0) -> nib.Nifti1Image:
        affine = np.diag([spacing] * 3 + [1.0])
        affine[:3, 3] = -spacing * n / 2
        xyz = np.indices((n, n, n)).reshape(3, -1).T * spacing + affine[:3, 3]
        density = np.exp(-((np.linalg.norm(xyz - center, axis=1) / 8.0) ** 2))
        return nib.Nifti1Image(density.reshape(n, n, n).astype(np.float32), affine)

    shift = np.array([4.0, 0.0, 0.0])
    _, sdr_morph = mne.transforms.compute_volume_registration(
        blob(shift), blob(np.zeros(3)), pipeline=("sdr",), verbose=False
    )
    out = anatomy.scanner_ras_to_mni152(shift[None], np.eye(4), sdr_morph)[0]
    assert np.linalg.norm(out) < 1.5, f"{out} should come back to the template blob"


def test_talairach_to_mni_inverts_mni2tal() -> None:
    mni = np.array([[0.0, 0.0, 0.0], [40.0, -20.0, 30.0], [-30.0, 10.0, -25.0]])
    above = np.array([[0.99, 0, 0], [0, 0.9688, 0.0460], [0, -0.0485, 0.9189]])
    below = np.array([[0.99, 0, 0], [0, 0.9688, 0.0420], [0, -0.0485, 0.8390]])
    tal = np.where(mni[:, 2:] < 0, mni @ below.T, mni @ above.T)
    np.testing.assert_allclose(anatomy.talairach_to_mni(tal), mni, atol=1e-9)
    with pytest.raises(ValueError, match=r"coords_mm must be \(N, 3\)"):
        anatomy.talairach_to_mni(np.zeros(3))


def test_cvs_avg35_to_mni152() -> None:
    np.testing.assert_allclose(
        anatomy.cvs_avg35_to_mni152(np.zeros((1, 3))), [[-1, -17, 19]]
    )
    with pytest.raises(ValueError, match=r"coords_mm must be \(N, 3\)"):
        anatomy.cvs_avg35_to_mni152(np.zeros(3))


def test_contact_midpoints() -> None:
    contacts = {"A1": np.array([0.0, 0, 0]), "A2": np.array([2.0, 4, 6])}
    channels = {"A1-A2": ["A1", "A2"], "A2-AV": ["A2"], "A2-A3": ["A2", "A3"]}
    positions = anatomy.contact_midpoints(channels, contacts)
    assert positions.keys() == {"A1-A2", "A2-AV"}, "A3 has no position"
    np.testing.assert_allclose(positions["A1-A2"], [1, 2, 3])
    np.testing.assert_allclose(positions["A2-AV"], [2, 4, 6])


def test_dkt_labels_take_the_nearest_voxel_dkt_names(tmp_path: Path) -> None:
    lut, _ = mne.read_freesurfer_lut()
    volume = np.zeros((12, 12, 12), dtype=np.int32)
    volume[2, 2, 2] = lut["ctx-lh-bankssts"]  # Desikan only
    volume[5, 5, 5] = lut["ctx-lh-superiortemporal"]
    volume[9, 9, 9] = lut["wm-lh-insula"]
    volume[9, 2, 9] = lut["wm-lh-precentral"]  # 2nd code of the same label
    path = tmp_path / "wmparc.mgz"
    nib.save(nib.MGHImage(volume, np.eye(4)), path)
    coords = np.array(
        [[2, 2, 2], [9, 9, 9], [9, 2, 9], [60, 60, 60], [np.nan, 0, 0]], dtype=float
    )

    labels = anatomy.dkt_labels(coords, path)

    assert labels == [
        "ctx-lh-superiortemporal",
        "Left-Cerebral-White-Matter",
        "Left-Cerebral-White-Matter",
        None,
        None,
    ]


def test_fsaverage_parcellation_reads_only_the_downloaded_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fsaverage = tmp_path / "mne_data" / "fsaverage"
    (fsaverage / "mri").mkdir(parents=True)
    (fsaverage / "mri" / "aparc+aseg.mgz").write_bytes(b"volume")
    monkeypatch.setattr(mne.datasets, "fetch_fsaverage", lambda **kwargs: fsaverage)
    study_path = tmp_path / "study"

    with pytest.raises(FileNotFoundError, match=r"download\(\)"):
        anatomy.dkt_parcels(anatomy.fsaverage_parcellation(study_path), surface_ras=False)
    anatomy.download_fsaverage_parcellation(study_path)

    assert anatomy.fsaverage_parcellation(study_path).read_bytes() == b"volume"


def test_set_channel_regions_is_what_channel_regions_reads() -> None:
    raw = mne.io.RawArray(np.zeros((2, 10)), mne.create_info(["A1", "A2"], 100.0))
    anatomy.set_channel_regions(raw, {"A1": "Left-Hippocampus"})

    assert _parse_ch_regions(raw.info["description"]) == {"A1": "Left-Hippocampus"}
    with pytest.raises(ValueError, match="absent from the recording"):
        anatomy.set_channel_regions(raw, {"B1": "Left-Hippocampus"})


def test_nwb_units_carry_their_electrodes_montage_and_regions(tmp_path: Path) -> None:
    path = tmp_path / "units.nwb"
    with h5py.File(path, "w") as nwb:
        nwb["units/id"] = [0, 1, 2]
        nwb["units/spike_times"] = [0.1, 0.2, 0.3, 0.4]
        nwb["units/spike_times_index"] = [1, 3, 4]
        nwb["units/electrodes"] = [0, 1, 2]
        nwb["units/electrodes_index"] = [1, 2, 3]
        nwb["units/waveform_mean"] = np.zeros((3, 40))
        table = nwb.create_group("general/extracellular_ephys/electrodes")
        table["id"] = [0, 1, 2]
        for axis in "xyz":  # millimetres, as some deposits store them
            table[axis] = [10.0, 20.0, 30.0]
        table["location"] = np.array(["hippocampus_left"] * 3, dtype=h5py.string_dtype())
        # object references, as a deposit's electrode groups and units' table region
        group = nwb.create_group("general/extracellular_ephys/shank")
        table.create_dataset("group", data=[group.ref] * 3, dtype=h5py.ref_dtype)
        nwb["units/electrodes"].attrs["table"] = table.ref

    def set_anatomy(wires: mne.io.BaseRaw) -> mne.io.BaseRaw:
        # electrode 1 placed and labelled, 0 labelled only, 2 neither
        montage = mne.channels.make_dig_montage(
            ch_pos={"e1": np.array([0.01, -0.02, 0.03])}, coord_frame="mni_tal"
        )
        wires.set_montage(montage, on_missing="ignore", verbose="ERROR")
        regions = {"e0": "Left-Amygdala", "e1": "Left-Hippocampus"}
        return anatomy.set_channel_regions(wires, regions)

    units = anatomy.nwb_units(path, set_anatomy)
    names = [f"unit_{i}_{i}" for i in range(3)]
    np.testing.assert_allclose(
        _unit_positions(units, names), [[np.nan] * 3, [0.01, -0.02, 0.03], [np.nan] * 3]
    )
    units = anatomy.nwb_units(path, set_anatomy)
    assert _nwb_unit_locations(units, names) == ["Left-Amygdala", "Left-Hippocampus", ""]
    units = anatomy.nwb_units(path, set_anatomy)
    np.testing.assert_array_equal(units["units/spike_times"], [0.1, 0.2, 0.3, 0.4])
    assert "waveform_mean" not in units["units"]
    with pytest.raises(ValueError, match="must keep the 3 channels"):
        anatomy.nwb_units(path, lambda wires: wires.drop_channels(["e0"]))


def test_channel_regions(tmp_path: Path) -> None:
    # MNE's lookup-table name of the thalamus
    assert anatomy._dkt_name("Left-Thalamus-Proper") == "Left-Thalamus"
    # shipped labels -> crosswalk key and hemisphere
    assert dkt_crosswalk.split_label("Precentral_L") == ("Precentral", "L")
    assert dkt_crosswalk.split_label("ctx_rh_G_front_sup") == ("G_front_sup", "R")
    assert dkt_crosswalk.split_label("11138") == ("G_temporal_middle", "L")
    assert dkt_crosswalk.split_label("MTG, Left Middle Temporal Gyrus A21r") == (
        "MTG",
        "L",
    )
    tables = [
        dkt_crosswalk.DKT_CANDIDATES,
        dkt_crosswalk.AAL3_DKT,
        dkt_crosswalk.DESTRIEUX_DKT,
        dkt_crosswalk.BRAINNETOME_DKT,
        dkt_crosswalk.GYRUS_DKT,
        dkt_crosswalk.COARSE_DKT,
        dkt_crosswalk.TARGET_DKT,
        dkt_crosswalk.ASEG_DKT,
        dkt_crosswalk.NEUROMORPHOMETRICS_DKT,
        dkt_crosswalk.MTL_DKT,
        dkt_crosswalk.VEP_DKT,
        dkt_crosswalk.HCP_MMP1_DKT,
        dkt_crosswalk.MARSATLAS_DKT,
        *dkt_crosswalk.STUDY_DKT.values(),
    ]
    for table in tables:
        for name, parcels in table.items():
            assert parcels and set(parcels) <= dkt_crosswalk.DKT_PARCELS, name
    info = mne.create_info(
        ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9", "EKG"],
        100.0,
        ["seeg"] * 9 + ["ecg"],
    )
    raw = mne.io.RawArray(np.zeros((10, 10)), info, verbose="ERROR")
    labels = {
        "A1": "Precentral_L",  # AAL3, crosswalked
        "A2": "precentral",  # no hemisphere: the side of the MNI x, else none
        "A3": "Left-choroid-plexus",  # lowercase aseg structure
        "A4": "outside-brain",  # no region, not even from the position
        "A5": float("nan"),  # no label
        "A6": "right sfg",  # Starkweather's RSFG, its R prefix read as the side
        "A7": "Frontal_Mid_2_R",  # candidates, no position: the first (main) one
        "A8": "ofc",  # Starkweather candidates, no position nor hemisphere: the first
        "A9": "Brain-Stem",  # midline structure: no side
        "EKG": "Precentral_L",  # not an iEEG channel
    }
    candidates = {
        **dkt_crosswalk.AAL3_DKT,
        # Starkweather et al.'s abbreviations, as a study table crosswalks them
        "ofc": ("lateralorbitofrontal", "medialorbitofrontal"),
        "sfg": ("superiorfrontal",),
    }
    # labels only: no parcellation needed
    assert anatomy.channel_regions(raw, None, labels, candidates) == {
        "A1": "ctx-lh-precentral",
        "A2": "ctx-precentral",
        "A3": "Left-choroid-plexus",
        "A6": "ctx-rh-superiorfrontal",
        "A7": "ctx-rh-rostralmiddlefrontal",
        "A8": "ctx-lateralorbitofrontal",
        "A9": "Brain-Stem",
    }
    xyz = {ch: [0.03, 0.0, 0.05] for ch in ("A2", "A4")}
    raw.set_montage(
        mne.channels.make_dig_montage(ch_pos=xyz, coord_frame="mni_tal"),
        on_missing="ignore",
        verbose="ERROR",
    )
    # a missing parcellation is only read for an MNI position needing a lookup
    missing = anatomy.fsaverage_parcellation(tmp_path)
    assert anatomy.channel_regions(raw, missing, labels, candidates)["A2"] == (
        "ctx-rh-precentral"
    )
    raw.set_montage(
        mne.channels.make_dig_montage(
            ch_pos={**xyz, "A5": [0.03, 0.0, 0.05]}, coord_frame="mni_tal"
        ),
        on_missing="ignore",
        verbose="ERROR",
    )
    with pytest.raises(FileNotFoundError, match=r"download\(\)"):
        anatomy.channel_regions(raw, missing, labels, candidates)


def test_ieeg_org_contact_drops_the_decoration_and_the_padding() -> None:
    names = ("EEG LF 01-Ref", "LF01", "LF1")
    assert {anatomy.ieeg_org_contact(n) for n in names} == {"LF1"}
    assert anatomy.ieeg_org_contact("RA10") == "RA10"


def test_every_study_table_a_study_reads_exists() -> None:
    studies = Path(dkt_crosswalk.__file__).parents[1] / "studies"
    used = {
        key
        for path in studies.glob("*.py")
        for key in re.findall(r'STUDY_DKT\["(\w+)"\]', path.read_text(encoding="utf8"))
    }
    assert used and used <= set(dkt_crosswalk.STUDY_DKT), sorted(
        used - set(dkt_crosswalk.STUDY_DKT)
    )
