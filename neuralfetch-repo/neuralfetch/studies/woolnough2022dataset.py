# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import re
import tarfile
import typing as tp
from pathlib import Path

import mne
import nibabel as nib
import numpy as np
import pandas as pd

from neuralfetch import download
from neuralfetch.utils import anatomy, dkt_crosswalk
from neuralfetch.utils.hdf5 import H5Raw
from neuralset.events import study

_GROUP_TYPES = {
    "sEEG": "seeg",
    "SDE": "ecog",
    "Common Average": "misc",
    "TTL Pulses": "misc",
}

_COUNT_TO_VOLT = 0.25e-6  # scripts/plot_NWB_places.m: sf = 0.25 (counts -> uV)
_SCAN_SAMPLES = 1 << 18  # samples per read of the all-zero contact scan

_TT_N27_URL = "https://afni.nimh.nih.gov/pub/dist/tgz/suma_TT_N27.tgz"
_TT_N27_HASH = "sha256:97c723eba90e9422348fe9e66bae32c4f57f4828172fafed60cfdf133e32162f"


def _strings(column: tp.Any) -> np.ndarray:
    """NWB string column as stripped Python strings."""
    return np.char.strip(column.asstr()[:].astype(str))


def _outward_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit surface normal per vertex, pointing out of the closed mesh."""
    corners = vertices[faces]
    weighted = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], weighted)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    radial = np.einsum("ij,ij->", normals, vertices - vertices.mean(0))
    return normals if radial > 0 else -normals


class Woolnough2022Dataset(study.Study):
    """Houston Intracranial Landmark Identification: iEEG responses to landmark photos.

    Participants implanted for pharmaco-resistant epilepsy monitoring named the
    location of famous landmarks shown as color photos, or answered
    "scrambled" for spatially scrambled versions of the same photos.

    Experimental Design:
        - iEEG recordings (6756 of 9495 contacts retained, 2000 Hz, Blackrock
          NeuroPort, 0.3-500 Hz acquisition filter; subdural grids in 10
          participants, 8-16 contact sEEG depth probes in 42)
        - 50 participants (52 implantations)
        - 1 session per implantation, 84-152 stimulus trials (6668 in total)
        - Paradigm: famous landmark identification
            * 161 color photos (500x500 px), each shown once per session for
              2000 ms, coherent and scrambled versions pseudorandomly interleaved
            * Stimulus language: English (verbal responses, not released)

    Data Format:
        - One NWB 2.2.5 file per implantation, holding the recording, the
          electrode table, the trial table and the standard cortical surfaces,
          alongside the presented JPEGs.
        - The only spatial fields are the Colin 27 pial vertex each contact was
          projected onto and `pial_dist`, so positions are rebuilt by stepping in
          along the inward normal, cutting co-located contacts from 130 to 70.
        - That bearing is unverifiable: contacts sharing an entry vertex come out
          collinear at `diff(pial_dist)` spacing whichever way the step points,
          matching the 3.5-5 mm contact pitch but constraining the length only.
        - Positions stay anatomical rather than geometric, a straight shaft
          sitting a median 4.3 mm off its best-fit line; 537 contacts have no
          vertex (`hemi == "NA"`) hence no position, and the x/y/z are inflated.
        - The standard surfaces are AFNI's Colin 27 in Talairach space, not MNI:
          `std_pial` sits a median 0.7 mm from `suma_TT_N27`'s pial against
          1.9 mm from `suma_MNI_N27`'s. Positions reach MNI152NLin2009aSym
          by registering the `TT_N27` brain onto that template, affine then
          SDR, placing 55.5% of labeled gray-matter contacts in their own
          HCP-MMP1 parcel on fsaverage, against 39% untransformed, 50% under
          Lancaster's tal2icbm and 54% under the affine alone.
        - Channel regions (``info["description"]`` ``ch_regions``) are
          :data:`~neuralset.extractors.channels.DKT_ATLAS` labels from the
          electrode table, sided by `hemi`: white matter where `zone == "white"`,
          else the :data:`~neuralfetch.utils.dkt_crosswalk.HCP_MMP1_DKT`
          candidate of the HCP-MMP1 `location` nearest the position. The 214
          other contacts at a `???` vertex take the fsaverage ``aparc+aseg``
          voxel nearest their position (moved to MNI305), within 10 mm; 6219 of
          the 6756 recorded iEEG channels get a region.
        - Recordings keep the clinical white-matter reference; the virtual `CAR`
          channel and the `MARKER` TTL line ship as unit-less `misc`, in raw
          counts rather than volts, carrying signal in all 52 sessions.

    Download Requirements:
        - DABI account and a signed data usage agreement; no programmatic
          download. Unpack so `<path>/download/DABI/participants.tsv` exists.
        - `Study.download()` then indexes every session's nonzero data columns
          in `prepare/live_columns.tsv`, fetches AFNI's `suma_TT_N27.tgz`
          (183 MB, of which only the brain volume is kept), registers it onto
          the MNI template and writes every contact's position to
          `prepare/mni_positions.tsv`, a one-off ~19 minutes. It also copies
          fsaverage's `aparc+aseg` to `download/`, for the channel regions.

    Notes:
        - sub-TA632/TA632C and sub-TS060B/TS060C are one participant implanted
          twice (same sex and handedness, 2-3 years apart): `subject` drops the
          released ID's implantation letter, `session` keeps the full ID.
        - `CSF` and subdural (`SDE`) contacts keep their vertex's HCP-MMP1 parcel
          as `gray` ones do: they sit a median 0.9 and 1.6 mm off the pial
          surface (`pial_dist`), over that cortex.
        - Excluded contacts are zeroed, but in 13 of 52 sessions the `good` flag
          is permuted against that zeroing, so contacts are kept on their
          samples: that matches the `_ieeg.json` count in 50 sessions against 37.
        - 9 sessions ship more data columns than electrode-table rows (258
          against 186 at the extreme). `MARKER` and `CAR` sit in the last two
          columns, not at their rows; the unlabelled columns between are dropped.
        - The coherent/scrambled condition comes from the `sscr_` filename
          prefix, not the trials `scrambled` column, which disagrees on one
          trial (sub-TS080, `sscr_London_Bridge.jpg`, `scrambled = 0`).
        - Onsets sit 7-14 ms from the nearest `MARKER` TTL rising edge with
          under 1 ms of jitter in 51 of the 52 sessions (sub-TA406C 90 ms).
        - Onset-to-onset interval is ~5.1 s in 23 sessions and ~6.0-6.4 s in the
          other 29, against the 2000 ms display plus 6000 ms inter-stimulus
          interval the paper reports.
        - Articulation follows a median 1.32 s after onset on correct trials only
          (4499 of 4535), so a window past ~1 s overlaps speech. Participants
          named the location, and the withheld audio leaves no transcript.
        - `clean/<id>_clean.csv` is one per-trial flag with 3-9 more rows than
          the released trial table and no trial index, so it cannot be aligned;
          the trials `good` column is the aligned equivalent.
        - The paper reports 6775 electrodes and 6541 trials; the NWB files
          release 6756 non-empty contacts and 6668 stimulus trials.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    bibtex: tp.ClassVar[str] = """
    @article{woolnough2022dataset,
        title={Dataset of human intracranial recordings during famous landmark identification},
        author={Woolnough, Oscar and Kadipasaoglu, Cihan M and Conner, Christopher R and Forseth, Kiefer J and Rollo, Patrick S and Rollo, Matthew J and Baboyan, Vatche G and Tandon, Nitin},
        journal={Scientific Data},
        volume={9},
        number={1},
        pages={28},
        year={2022},
        doi={10.1038/s41597-022-01125-8},
        url={https://www.nature.com/articles/s41597-022-01125-8}
    }

    @misc{tandon2021unified,
        title={A unified cognitive network model of language},
        author={Tandon, Nitin and Crone, Nathan E},
        year={2021},
        publisher={DABI},
        doi={10.18120/vn47-d626},
        url={https://dabi.loni.usc.edu}
    }
    """
    url: tp.ClassVar[str] = "https://doi.org/10.18120/vn47-d626"
    licence: tp.ClassVar[str] = "Custom"
    description: tp.ClassVar[str] = (
        "iEEG recordings from 50 participants (52 implantations) identifying photos "
        "of famous landmarks"
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("dipy", "h5py", "nilearn")
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=52,
        num_subjects=50,
        num_events_in_query=200,
        event_types_in_query={"Action", "Ieeg", "Image"},
        data_shape=(121, 2018674),
        frequency=2000.0,
    )

    TASK: tp.ClassVar[str] = "task-places"

    def _download(self, overwrite: bool = False) -> None:
        participants = self._bids_root() / "participants.tsv"
        if not participants.exists():
            raise NotImplementedError(
                "Woolnough2022Dataset is distributed through DABI "
                "(doi:10.18120/vn47-d626) and needs a DABI account plus a signed "
                "data usage agreement, so it cannot be fetched programmatically. "
                f"Unpack the DABI archive so that {participants} exists."
            )
        self._prepare(overwrite)
        anatomy.download_fsaverage_parcellation(self.path, overwrite=overwrite)

    def _prepare(self, overwrite: bool = False) -> None:
        """Save every session's live data columns and MNI152NLin2009aSym positions."""
        live_path = self._live_columns_path()
        if not live_path.exists() or overwrite:
            rows = [
                dict(session=timeline["session"], column=column)
                for timeline in self.iter_timelines()
                for column in np.flatnonzero(self._scan_live_columns(timeline))
            ]
            live_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(live_path, sep="\t", index=False)
        target = self._positions_path()
        if target.exists() and not overwrite:
            return
        brain_path = self.path / "download" / "TT_N27_brain.nii.gz"
        if not brain_path.exists() or overwrite:
            archive = self.path / "download" / "suma_TT_N27.tgz"
            download.download_file(_TT_N27_URL, archive, file_hash=_TT_N27_HASH)
            with tarfile.open(archive) as tar:
                member = tar.extractfile("suma_TT_N27/brain.nii.gz")
                if member is None:
                    raise FileNotFoundError(
                        f"{archive}: no suma_TT_N27/brain.nii.gz; the pinned hash "
                        "should have rejected a different archive"
                    )
                brain_path.write_bytes(member.read())
            archive.unlink()
        reg_affine, sdr_morph = mne.transforms.compute_volume_registration(
            nib.load(brain_path), anatomy.mni152_brain()
        )
        sessions = []
        for timeline in self.iter_timelines():
            talairach = self._talairach_positions(timeline)
            xyz = anatomy.scanner_ras_to_mni152(
                talairach[["x", "y", "z"]].to_numpy(), reg_affine, sdr_morph
            )
            sessions.append(
                talairach.assign(
                    session=timeline["session"], x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2]
                )
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        positions = pd.concat(sessions, ignore_index=True)
        positions[["session", "name", "x", "y", "z"]].to_csv(
            target, sep="\t", index=False
        )

    def _positions_path(self) -> Path:
        return self.path / "prepare" / "mni_positions.tsv"

    def _live_columns_path(self) -> Path:
        return self.path / "prepare" / "live_columns.tsv"

    def _scan_live_columns(self, timeline: dict[str, tp.Any]) -> np.ndarray:
        """Whether each data column carries any nonzero sample."""
        import h5py

        with h5py.File(self._nwb_path(timeline), "r") as nwb:
            signal = nwb["acquisition/multielectrode_recording/data"]
            live = np.zeros(signal.shape[1], dtype=bool)
            for lo in range(0, signal.shape[0], _SCAN_SAMPLES):
                live |= np.any(signal[lo : lo + _SCAN_SAMPLES] != 0, axis=0)
        return live

    def _talairach_positions(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Name and Talairach (x, y, z) in mm of every contact with a surface vertex."""
        import h5py

        path = self._nwb_path(timeline)
        with h5py.File(path, "r") as nwb:
            electrodes = nwb["general/extracellular_ephys/electrodes"]
            names = _strings(electrodes["label"])
            hemi = _strings(electrodes["hemi"])
            vertex = electrodes["vertex"][:]
            if not np.array_equal(hemi == "NA", ~np.isfinite(vertex)):
                raise ValueError(
                    f"{path}: hemi == 'NA' must mark exactly the contacts without a "
                    f"surface vertex, got {(hemi == 'NA').sum()} against "
                    f"{(~np.isfinite(vertex)).sum()}"
                )
            pial_dist = np.nan_to_num(electrodes["pial_dist"][:])
            cortex = nwb["general/subject/cortical_surfaces"]
            surfaces = {}
            for side in ("LH", "RH"):
                vertices = cortex[f"std_pial_{side}/vertices"][:]
                faces = cortex[f"std_pial_{side}/faces"][:].astype(np.int64) - 1
                surfaces[side] = (vertices, _outward_normals(vertices, faces))
        placed = np.flatnonzero(hemi != "NA")
        xyz = np.empty((len(placed), 3))
        for row, i in enumerate(placed):
            vertices, normals = surfaces[hemi[i]]
            at = int(vertex[i]) - 1  # vertex: 1-based
            xyz[row] = vertices[at] - normals[at] * pial_dist[i]
        return pd.DataFrame(
            dict(name=names[placed], x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2])
        )

    def _bids_root(self) -> Path:
        return self.path / "download" / "DABI"

    def _nwb_path(self, timeline: dict[str, tp.Any]) -> Path:
        session = timeline["session"]
        path = self._bids_root() / session / "ieeg" / f"{session}_{self.TASK}_ieeg.nwb"
        if not path.exists():
            raise FileNotFoundError(
                f"missing recording {path}; re-unpack the DABI archive "
                "(see `Study.download()`)"
            )
        return path

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        participants = self._bids_root() / "participants.tsv"
        if not participants.exists():
            raise FileNotFoundError(
                f"missing participants file {participants}; see `Study.download()` "
                "for the DABI instructions"
            )
        for session in pd.read_csv(participants, sep="\t")["participant_id"]:
            match = re.fullmatch(r"(sub-T[AS]\d+)[A-Z]?", session)
            if match is None:
                raise ValueError(
                    f"{participants}: participant_id {session!r} is not "
                    "sub-TA/TS<digits> plus an optional implantation letter"
                )
            yield dict(subject=match[1], session=session)

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        """Read lazily, drop all-zero contacts, and attach the MNI montage."""
        import h5py

        path = self._nwb_path(timeline)
        with h5py.File(path, "r") as nwb:
            series = nwb["acquisition/multielectrode_recording"]
            electrodes = nwb["general/extracellular_ephys/electrodes"]
            n_contacts = electrodes["id"].shape[0]
            groups = np.array(
                [
                    str(nwb[ref].attrs["description"]).strip()
                    for ref in electrodes["group"]
                ]
            )
            unknown = sorted(set(groups) - set(_GROUP_TYPES))
            if unknown:
                raise ValueError(
                    f"{path}: unknown electrode group description(s) {unknown}; "
                    f"expected any of {sorted(_GROUP_TYPES)}"
                )
            if groups[-2:].tolist() != ["TTL Pulses", "Common Average"]:
                raise ValueError(
                    f"{path}: last two electrode rows are {groups[-2:].tolist()}; "
                    "expected ['TTL Pulses', 'Common Average'], which the recorder "
                    "writes to the last two data columns"
                )
            types = np.array([_GROUP_TYPES[group] for group in groups])
            names = _strings(electrodes["label"])
            areas = _strings(electrodes["location"])
            hemis = _strings(electrodes["hemi"])
            zones = _strings(electrodes["zone"])
            sfreq = float(series["starting_time"].attrs["rate"])
            n_columns = series["data"].shape[1]  # n_columns >= n_contacts

        live_path = self._live_columns_path()
        if not live_path.exists():
            raise FileNotFoundError(
                f"missing live-column index {live_path}; run `Study.download()`, "
                "which scans every recording for all-zero columns once"
            )
        live_columns = pd.read_csv(live_path, sep="\t", dtype={"session": str})
        mine = live_columns["session"] == timeline["session"]
        if not mine.any():
            raise ValueError(
                f"{live_path} lists no column for {timeline['session']}; rebuild it "
                "with `Study.download(overwrite=True)`"
            )
        live = np.zeros(n_columns, dtype=bool)
        live[live_columns.loc[mine, "column"]] = True
        column = np.arange(n_contacts)  # data column of each electrode row
        column[-2:] = [n_columns - 2, n_columns - 1]
        keep = live[column]
        if not np.isin(types[keep], ("seeg", "ecog")).any():
            raise ValueError(
                f"{path}: every contact is all-zero, leaving no seeg/ecog channel "
                "to extract"
            )
        on_disk = np.array([f"unlabelled{i}" for i in range(n_columns)], dtype=object)
        on_disk_types = np.full(n_columns, "misc", dtype=object)
        on_disk[column], on_disk_types[column] = names, types
        info = mne.create_info(on_disk.tolist(), sfreq, on_disk_types.tolist())
        raw = H5Raw(
            path,
            info,
            "acquisition/multielectrode_recording/data",
            cal=_COUNT_TO_VOLT,
            orig_format="short",
            verbose="ERROR",
        ).pick(column[keep])

        positions_path = self._positions_path()
        if not positions_path.exists():
            raise FileNotFoundError(
                f"missing contact positions {positions_path}; run `Study.download()`, "
                "which registers AFNI's TT_N27 brain onto MNI once"
            )
        positions = pd.read_csv(
            positions_path, sep="\t", dtype={"session": str, "name": str}
        )
        placed = positions[positions["session"] == timeline["session"]].set_index("name")
        placed = placed.loc[placed.index.isin(raw.ch_names), ["x", "y", "z"]]
        ch_pos = dict(zip(placed.index, placed.to_numpy() * 1e-3))
        montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="mni_tal")
        raw.set_montage(montage, on_missing="ignore", verbose="ERROR")
        sides = {"LH": "L", "RH": "R"}
        labels = {
            name: f"{'Cerebral-White-Matter' if zone == 'white' else area}_{sides[hemi]}"
            for name, area, hemi, zone in zip(names, areas, hemis, zones)
            if hemi in sides and (zone == "white" or area != "???")
        }
        regions = anatomy.channel_regions(
            raw,
            anatomy.fsaverage_parcellation(self.path),
            labels=labels,
            candidates={
                **dkt_crosswalk.HCP_MMP1_DKT,
                **dkt_crosswalk.STUDY_DKT.get("Woolnough2022Dataset", {}),
            },
        )
        return anatomy.set_channel_regions(raw, regions)

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """One recording, the landmark photos it showed, and the verbal responses.

        Field provenance:
            Ieeg.start                # constant: 0.0 (`starting_time` is 0 in every NWB)
            Ieeg.filepath             # file: <sub>_task-places_ieeg.nwb, via _load_raw
            Ieeg.duration|frequency   # file: `data` row count and `starting_time` rate;
                                      #   set here, not autoloaded, which would decode
                                      #   every recording in full
            Image.start|duration      # file: trials `start_time`, `stop_time` - `start_time`
            Image.filepath            # file: stimuli/<trials `stimulus`>
            Image.caption             # INFERRED: landmark name from the stimulus filename,
                                      #   dropping the `_2` second-exemplar suffix and
                                      #   rendering the `sscr_` prefix as "scrambled"
            Image.correct|clean       # file: trials `correct`, `good`
            Image.scrambled           # INFERRED: `sscr_` stimulus filename prefix, not the
                                      #   trials `scrambled` column (see Notes)
            Action.start              # file: trials `start_time` where `articulation` == 1,
                                      #   left a point event: the row's `stop_time` is a
                                      #   constant 2 s stimulus epoch, not a speech offset
            Action.code               # INFERRED: `sscr_` prefix, as Image.scrambled
            Action.description        # INFERRED: the prompting Image.caption, not a
                                      #   transcript (see Notes)
            Action.modality           # constant: "articulation"
            Action.correct            # file: trials `correct`, 1 on every such row
        """
        import h5py

        with h5py.File(self._nwb_path(timeline), "r") as nwb:
            series = nwb["acquisition/multielectrode_recording"]
            frequency = float(series["starting_time"].attrs["rate"])
            duration = series["data"].shape[0] / frequency
            trials = nwb["intervals/trials"]
            table = pd.DataFrame(
                dict(
                    articulation=trials["articulation"][:],
                    start=trials["start_time"][:],
                    stop=trials["stop_time"][:],
                    correct=trials["correct"][:].astype(int),
                    clean=trials["good"][:].astype(int),
                    stimulus=_strings(trials["stimulus"]),
                )
            )
        stimuli = self._bids_root() / "stimuli"
        missing = sorted({s for s in table["stimulus"] if not (stimuli / s).exists()})
        if missing:
            raise FileNotFoundError(
                f"{stimuli}: no image for {missing[:5]}; re-unpack the DABI archive "
                "(see `Study.download()`)"
            )
        table["scrambled"] = table["stimulus"].str.startswith("sscr_")
        landmark = (
            table["stimulus"]
            .str.removeprefix("sscr_")
            .str.removesuffix(".jpg")
            .str.removesuffix("_2")
            .str.replace("_", " ")
        )
        table["caption"] = np.where(table["scrambled"], "scrambled " + landmark, landmark)
        shown = table[table["articulation"] == 0]
        spoken = table[table["articulation"] == 1]

        return pd.concat(
            [
                pd.DataFrame(
                    [
                        dict(
                            type="Ieeg",
                            start=0.0,
                            duration=duration,
                            frequency=frequency,
                            filepath=study.SpecialLoader(
                                method=self._load_raw, timeline=timeline
                            ).to_json(),
                        )
                    ]
                ),
                pd.DataFrame(
                    dict(
                        type="Image",
                        start=shown["start"].to_numpy(),
                        duration=(shown["stop"] - shown["start"]).to_numpy(),
                        filepath=[str(stimuli / s) for s in shown["stimulus"]],
                        caption=shown["caption"].to_numpy(),
                        correct=shown["correct"].to_numpy(),
                        clean=shown["clean"].to_numpy(),
                        scrambled=shown["scrambled"].to_numpy(),
                    )
                ),
                pd.DataFrame(
                    dict(
                        type="Action",
                        start=spoken["start"].to_numpy(),
                        code=spoken["scrambled"].astype(int).to_numpy(),
                        description=spoken["caption"].to_numpy(),
                        modality="articulation",
                        correct=spoken["correct"].to_numpy(),
                    )
                ),
            ],
            ignore_index=True,
        )
