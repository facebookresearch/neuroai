# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import typing as tp
from pathlib import Path

import h5py
import mne
import numpy as np
import pandas as pd

from neuralfetch import download
from neuralfetch.utils import anatomy, dkt_crosswalk
from neuralfetch.utils.hdf5 import H5Raw
from neuralset.events import study

# seconds from trial start; constant across the deposit (NWB intervals/ttl_stage)
_STAGE_ONSETS: dict[str, float] = {
    "fixation": 0.0,
    "encoding": 1.0,
    "maintenance": 3.0,
    "probe": 6.0,
}

# NWB acquisition group -> (event type, MNE channel type)
_ACQUISITIONS: dict[str, tuple[str, str]] = {
    "ieeg": ("Ieeg", "seeg"),
    "eeg": ("Eeg", "eeg"),
}

# (subject, session) with all-zero iEEG on every contact and trial (0.250815.1108)
_FLAT_IEEG_SESSIONS: frozenset[tuple[str, str]] = frozenset({("08", "05")})


class Boran2020Dataset(study.Study):
    """Human MTL verbal working memory: iEEG, scalp EEG and single neurons in a Sternberg task.

    Simultaneous depth-electrode iEEG, 10-20 scalp EEG and microwire single-neuron
    activity from participants with drug-resistant focal epilepsy undergoing
    presurgical monitoring. Each trial separates encoding, maintenance and recall in
    time, so working-memory load can be read out from a delay period free of stimulus
    and response activity.

    Experimental Design:
        - 9 participants with drug-resistant focal epilepsy
        - 37 sessions, 46-50 trials each
        - Paradigm: modified Sternberg verbal working memory task
            * Eight consonants shown for 2 s; the middle 4, 6 or 8 are the memory
              items (set size), outer positions padded with "X"
            * Stages within each 8 s trial: fixation 0-1 s, encoding 1-3 s,
              maintenance 3-6 s, probe from 6 s
            * Stimulus language: English (consonants)

    Data Format:
        - iEEG: 32-64 depth-electrode contacts at 2000 Hz (Neuralynx ATLAS)
        - Scalp EEG: 8-20 channels at 200 Hz (Natus NicoletOne), referenced to the
          mastoids A1/A2; placement is adapted around the depth-electrode bolts, so
          the channel set varies by participant and uses legacy T3/T4/T5/T6 labels
        - Spikes: 1-139 units per session, sorted with Combinato from the 32 kHz
          microwire signal; a unit is either single- or multi-unit activity
        - One timeline per session, on the session clock. The deposit publishes only
          the 8 s trial segments, but `intervals/trials` timestamps each one, so each
          is emitted as its own recording event at its true onset; the 0.02-123 s the
          experimenters did not release between trials (18-40% of a session) carries
          no event at all. Every stimulus falls inside a trial window.
        - iEEG contact coordinates are MNI152 mm, stored on NWB's legacy axes
          (+x posterior, +y inferior, +z right) and rotated to RAS for the montage
        - Regions: the electrodes table's Brainnetome ``location`` crosswalked to
          DKT, else (``unspecific``) the fsaverage voxel nearest the position
        - Spikes: each unit, typed ``seeg``, takes the position and region of its
          wire's shaft's tip contact (``AHL1`` for wire ``AHL3``: the wires carry
          their shaft's macro-contact labels and leave it at the tip, as
          Boran2022Persistent describes), as that contact's iEEG
          (``_set_anatomy``)

    Notes:
        - Letter identities are not usable: `set_letters` reads "not available"
          throughout and `probe_letter` is the placeholder "X" outside sub-01.
        - Spikes are only observed inside the trial windows (`units/obs_intervals`),
          so they are emitted per trial like the recordings, and the 8 sessions whose NWB carries no `units` group (all of sub-06 from
          ses-03 on, sub-01 ses-03/04, sub-07 ses-01) yield iEEG and scalp EEG alone.
        - The 32 kHz microwire signal (`acquisition/ecephys.lfp`, 32-64 channels) is
          the source of the sorted units and is not emitted.
        - `intervals/ttl_stage` is absent from 7 sessions; the stage onsets it
          encodes are constant, so it is not read.
        - The iEEG of sub-08 ses-05 is zero on every contact throughout, so that
          session yields scalp EEG and spikes only.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    bibtex: tp.ClassVar[str] = """
    @article{boran2020dataset,
        title={Dataset of human medial temporal lobe neurons, scalp and intracranial {EEG} during a verbal working memory task},
        author={Boran, Ece and Fedele, Tommaso and Steiner, Adrian and Hilfiker, Peter and Stieglitz, Lennart and Grunwald, Thomas and Sarnthein, Johannes},
        journal={Scientific Data},
        volume={7},
        pages={30},
        year={2020},
        doi={10.1038/s41597-020-0364-3},
        url={https://www.nature.com/articles/s41597-020-0364-3}
    }

    @misc{boran2020dataseta,
        title={Dataset of human medial temporal lobe neurons, scalp and intracranial EEG during a verbal working memory task},
        author={Boran, Ece and Fedele, Tommaso and Hilfiker, Peter and Stieglitz, Lennart and Grunwald, Thomas and Hohenheim, Jan and Costa, Filippo and Sarnthein, Johannes},
        year={2025},
        publisher={DANDI Archive},
        doi={10.48324/dandi.000574/0.250815.1108},
        url={https://dandiarchive.org/dandiset/000574}
    }
    """
    url: tp.ClassVar[str] = "https://dandiarchive.org/dandiset/000574"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "Simultaneous iEEG, scalp EEG and medial temporal lobe single-neuron "
        "recordings from 9 participants with drug-resistant focal epilepsy "
        "performing a modified Sternberg verbal working memory task."
    )
    species: tp.ClassVar[study.Species] = "human"
    requirements: tp.ClassVar[tuple[str, ...]] = ("dandi",)
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=37,
        num_subjects=9,
        # sub-01 ses-01: 50 trials of iEEG, scalp EEG, spikes and a label
        num_events_in_query=200,
        event_types_in_query={"Ieeg", "Eeg", "Spikes", "Stimulus"},
        data_shape=(48, 16000),
        frequency=2000.0,
    )

    DANDISET_ID: tp.ClassVar[str] = "000574"
    DANDISET_VERSION: tp.ClassVar[str] = "0.250815.1108"
    SPIKE_BIN_FREQUENCY: tp.ClassVar[float] = 1000.0

    def _download(self, overwrite: bool = False) -> None:
        download.Dandi(
            study=self.DANDISET_ID,
            version=self.DANDISET_VERSION,
            dset_dir=self.path,
        ).download(overwrite=overwrite)
        anatomy.download_fsaverage_parcellation(self.path)

    def _nwb_path(self, timeline: dict[str, tp.Any]) -> Path:
        sub, ses = timeline["subject"], timeline["session"]
        path = (
            self.path
            / "download"
            / self.DANDISET_ID
            / f"sub-{sub}"
            / f"sub-{sub}_ses-{ses}.nwb"
        )
        if not path.exists():
            raise FileNotFoundError(
                f"{path}: session recording absent; run Study.download() to fetch "
                f"dandiset {self.DANDISET_ID}@{self.DANDISET_VERSION}"
            )
        return path

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        root = self.path / "download" / self.DANDISET_ID
        sub_dirs = sorted(root.glob("sub-*"))
        if not sub_dirs:
            raise FileNotFoundError(
                f"{root}: no sub-* directories; run Study.download() first"
            )
        for sub_dir in sub_dirs:
            sub = sub_dir.name.removeprefix("sub-")
            for nwb_file in sorted(sub_dir.glob(f"sub-{sub}_ses-*.nwb")):
                yield dict(subject=sub, session=nwb_file.stem.split("_ses-")[1])

    @staticmethod
    def _extent(group: tp.Any, n_trials: int) -> tuple[float, int]:
        """Return the acquisition's (frequency, samples per trial)."""
        frequency = 1.0 / float(np.diff(group["timestamps"][:2])[0])
        n_samples = group["data"].shape[0]
        if n_samples % n_trials:
            raise ValueError(
                f"{group.file.filename}: {n_samples} {group.name} samples for "
                f"{n_trials} trials; the deposit concatenates one equal-length "
                f"segment per trial, so this must divide evenly"
            )
        return frequency, n_samples // n_trials

    def _load_raw(
        self, timeline: dict[str, tp.Any], acquisition: str, trial: int
    ) -> mne.io.BaseRaw:
        """Return one trial's segment of a session acquisition."""
        path = self._nwb_path(timeline)
        with h5py.File(path, "r") as nwb:
            group = nwb[f"acquisition/ecephys.{acquisition}"]
            frequency, per_trial = self._extent(group, len(nwb["intervals/trials/id"]))
            electrodes = nwb["general/extracellular_ephys/electrodes"]
            channels = group["electrodes"][:]
            names = [electrodes["label"][i].decode() for i in channels]
            locations = [electrodes["location"][i].decode() for i in channels]
            xyz = np.stack([electrodes[a][:][channels] for a in ("x", "y", "z")], axis=1)

        channel_type = _ACQUISITIONS[acquisition][1]
        raw = H5Raw(
            path,
            mne.create_info(names, frequency, [channel_type] * len(names)),
            f"acquisition/ecephys.{acquisition}/data",
            window=(trial * per_trial, per_trial),
            # the NWB `unit` attribute claims volts, the stored values are microvolts
            cal=1e-6,
            orig_format="double",
        )
        return self._set_anatomy(raw, acquisition, xyz, locations)

    def _set_anatomy(
        self,
        raw: mne.io.BaseRaw,
        acquisition: str,
        xyz: np.ndarray,
        locations: tp.Sequence[str],
    ) -> mne.io.BaseRaw:
        """The montage and regions of *raw*'s channels, at *xyz* in *locations*."""
        raw.set_montage(
            self._montage(acquisition, raw.ch_names, xyz),
            match_case=False,
            on_missing="ignore",
        )
        regions = anatomy.channel_regions(  # Brainnetome locations ("unspecific": none)
            raw,
            anatomy.fsaverage_parcellation(self.path),
            labels=dict(zip(raw.ch_names, locations)),
            candidates=dkt_crosswalk.BRAINNETOME_DKT,
        )
        return anatomy.set_channel_regions(raw, regions)

    def _montage(
        self, acquisition: str, names: list[str], xyz: np.ndarray
    ) -> mne.channels.DigMontage:
        if acquisition == "eeg":
            return mne.channels.make_standard_montage("standard_1020")
        # NWB legacy electrode axes (+x posterior, +y inferior, +z right) -> MNI RAS
        ras = np.stack([xyz[:, 2], -xyz[:, 0], -xyz[:, 1]], axis=1) * 1e-3
        return mne.channels.make_dig_montage(
            ch_pos=dict(zip(names, ras)), coord_frame="mni_tal"
        )

    def _load_units(self, timeline: dict[str, tp.Any], trial: int) -> mne.io.RawArray:
        """Return one trial's sorted units as spike counts binned on the trial clock,
        each on its wire's shaft's tip contact."""
        with h5py.File(self._nwb_path(timeline), "r") as nwb:
            start = float(nwb["intervals/trials/start_time"][trial])
            stop = float(nwb["intervals/trials/stop_time"][trial])
            units = nwb["units"]
            ids = units["id"][:]
            spike_times = units["spike_times"][:]
            bounds = units["spike_times_index"][:]
            wires = units["electrodes"][:][np.r_[0, units["electrodes_index"][:-1]]]
            electrodes = nwb["general/extracellular_ephys/electrodes"]
            labels = electrodes["label"][:]
            locations = electrodes["location"].asstr()[:]
            xyz = np.stack([electrodes[a][:] for a in ("x", "y", "z")], axis=1)

        n_samples = round((stop - start) * self.SPIKE_BIN_FREQUENCY)
        counts = np.zeros((len(ids), n_samples))
        for row, unit_times in enumerate(np.split(spike_times, bounds[:-1])):
            bins = np.floor((unit_times - start) * self.SPIKE_BIN_FREQUENCY).astype(int)
            np.add.at(counts[row], bins[(bins >= 0) & (bins < n_samples)], 1.0)
        # ids restart per session: bare names map 1487 units onto 982
        session = f"sub-{timeline['subject']}_ses-{timeline['session']}"
        names = [
            f"{session}_unit_{uid}_{labels[wire].decode()}"
            for uid, wire in zip(ids, wires)
        ]
        info = mne.create_info(names, self.SPIKE_BIN_FREQUENCY, "seeg")
        raw = mne.io.RawArray(counts, info, verbose=False)
        names_ = [label.decode() for label in labels]
        tips = tip_contacts(names_, [names_[wire] for wire in wires])
        tip_xyz = np.array([xyz[t] if t is not None else [np.nan] * 3 for t in tips])
        tip_locations = [locations[t] if t is not None else "" for t in tips]
        return self._set_anatomy(raw, "ieeg", tip_xyz, tip_locations)

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Return an iEEG, a scalp EEG, the spikes and a workload label per trial.

        Field provenance:
            Ieeg|Eeg.start          # file: intervals/trials/start_time (one recording
                                    #   event per trial, on the session clock)
            Ieeg|Eeg.filepath       # SpecialLoader -> _load_raw (NWB has no mne reader)
            Ieeg|Eeg.frequency      # file: 1 / diff(acquisition timestamps)
            Ieeg|Eeg.duration       # file: one trial of samples. Declared rather than
                                    #   autoloaded so build() opens no recording.
            Spikes.start            # file: intervals/trials/start_time (one event per
                                    #   trial == per units/obs_intervals span)
            Spikes.filepath         # SpecialLoader -> _load_units (units/spike_times
                                    #   binned onto the trial window)
            Spikes.duration         # file: intervals/trials stop_time - start_time
            Spikes.frequency        # constant: SPIKE_BIN_FREQUENCY (binning rate)
            Stimulus.start          # file: intervals/trials/start_time + 1.0 s
                                    #   (encoding onset, _STAGE_ONSETS)
            Stimulus.duration       # constant: 2.0 (encoding period)
            Stimulus.code           # file: intervals/trials/set_size (4 | 6 | 8)
            Stimulus.description    # file: set_size as the class label
            Stimulus.modality       # constant: "visual" (letters on screen)
            Stimulus.probe_in_set   # file: intervals/trials/solution
            Stimulus.correct        # file: intervals/trials/correct
            Stimulus.response_time  # INFERRED: file response_time re-anchored to the
                                    #   probe onset. Verified positive (0.6-10.0 s)
                                    #   across every staged session; the deposit stores
                                    #   it on the session clock.
            Stimulus.artifact       # file: intervals/trials/artifact

        No Ieeg event for _FLAT_IEEG_SESSIONS, whose deposited iEEG is all zero.
        """
        path = self._nwb_path(timeline)
        rows: list[dict[str, tp.Any]] = []
        with h5py.File(path, "r") as nwb:
            trials = nwb["intervals/trials"]
            starts = trials["start_time"][:]
            set_sizes = trials["set_size"][:]
            solutions = trials["solution"][:]
            corrects = trials["correct"][:]
            response_times = trials["response_time"][:]
            artifacts = trials["artifact"][:]
            for index, start in enumerate(starts.tolist()):
                set_size = int(set_sizes[index])
                rows.append(
                    dict(
                        type="Stimulus",
                        start=start + _STAGE_ONSETS["encoding"],
                        duration=(
                            _STAGE_ONSETS["maintenance"] - _STAGE_ONSETS["encoding"]
                        ),
                        code=set_size,
                        # an alphabetic label would route this to semantic
                        # word-embedding decoding instead of the workload level
                        description=str(set_size),
                        modality="visual",
                        probe_in_set=bool(solutions[index]),
                        correct=float(corrects[index]),
                        response_time=(
                            float(response_times[index]) - start - _STAGE_ONSETS["probe"]
                        ),
                        artifact=bool(artifacts[index]),
                    )
                )
            if "units" in nwb:
                stops = trials["stop_time"][:]
                rows += [
                    dict(
                        type="Spikes",
                        start=start,
                        duration=stop - start,
                        frequency=self.SPIKE_BIN_FREQUENCY,
                        filepath=study.SpecialLoader(
                            method=self._load_units, timeline=timeline, trial=index
                        ).to_json(),
                    )
                    for index, (start, stop) in enumerate(
                        zip(starts.tolist(), stops.tolist())
                    )
                ]
            flat_ieeg = (timeline["subject"], timeline["session"]) in _FLAT_IEEG_SESSIONS
            for acquisition, (event_type, _) in _ACQUISITIONS.items():
                if acquisition == "ieeg" and flat_ieeg:
                    continue
                frequency, per_trial = self._extent(
                    nwb[f"acquisition/ecephys.{acquisition}"], len(starts)
                )
                rows += [
                    dict(
                        type=event_type,
                        start=float(start),
                        duration=per_trial / frequency,
                        frequency=frequency,
                        filepath=study.SpecialLoader(
                            method=self._load_raw,
                            timeline=timeline,
                            acquisition=acquisition,
                            trial=index,
                        ).to_json(),
                    )
                    for index, start in enumerate(starts)
                ]
        return pd.DataFrame(rows)


def tip_contacts(labels: tp.Sequence[str], wires: tp.Sequence[str]) -> list[int | None]:
    """Row in *labels* (the electrodes table's) of each wire's shaft's tip contact,
    ``AHL1`` for wire ``AHL3``: the microwires carry their shaft's macro-contact labels
    and leave the shaft at its tip. None where the shaft has no tip contact."""
    rows = {label: i for i, label in enumerate(labels)}
    return [rows.get(wire.rstrip("0123456789") + "1") for wire in wires]
