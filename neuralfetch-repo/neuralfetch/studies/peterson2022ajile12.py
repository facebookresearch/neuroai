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
from neuralfetch.utils import anatomy
from neuralfetch.utils.hdf5 import H5Raw
from neuralset.events import etypes, study


class Behavior(etypes.CategoricalEvent):
    """Annotated behavioral state, e.g. ``Sleep/rest``, ``Talk``, ``TV``."""

    description: str = ""


_REACH_CODES: dict[int, str] = {0: "unimanual_reach", 1: "bimanual_reach"}
_GAP_MARGIN_S: float = 2.0
_KEYPOINTS: tuple[str, ...] = (
    "Nose",
    "L_Ear",
    "R_Ear",
    "L_Shoulder",
    "R_Shoulder",
    "L_Elbow",
    "R_Elbow",
    "L_Wrist",
    "R_Wrist",
)
_POSE_HZ: float = 30.0


def _usable_reaches(onsets: np.ndarray, gap: np.ndarray, rate: float) -> np.ndarray:
    """Mask of reach onsets whose +/-:data:`_GAP_MARGIN_S` window has signal.

    Drops onsets past the end of a truncated ``ElectricalSeries`` as well as
    those straddling a recording gap.
    """
    margin = int(_GAP_MARGIN_S * rate)
    lo = np.clip((onsets * rate).astype(int) - margin, 0, gap.size)
    hi = np.clip((onsets * rate).astype(int) + margin, 0, gap.size)
    blanks = np.concatenate([[0], np.cumsum(gap)])
    return (onsets * rate + margin < gap.size) & (blanks[hi] == blanks[lo])


class Peterson2022Ajile12(study.Study):
    """AJILE12: ECoG responses during unconstrained naturalistic movement.

    Experimental Design:
        - iEEG recordings (64-126 electrodes, 500 Hz)
        - 12 participants with epilepsy (8 male, 4 female; 29.4 +/- 7.6 years)
        - 55 sessions, 3-5 per participant, one 24-hour file each, restricted
          to days 3-7 after implantation
        - Paradigm: passive clinical monitoring, no task -- everyday
          hospital-room behavior, eating, sleeping, watching television, talking
            * 8088 contralateral wrist movement initiations, pose-detected and
              visually validated, each annotated with reach magnitude, angle,
              onset speed, speech presence and bimanual class (``Action.code``)
            * Coarse behavioral state labels every ~3 minutes (sleep/rest,
              inactive, talk, TV, computer/phone, eat, plus blocklist intervals
              such as data breaks and private time)

    Data Format:
        - One NWB file per participant and recording day; ECoG under
          ``acquisition/ElectricalSeries`` in microvolts, pose under
          ``processing/behavior/Position``
        - MNI electrode positions; the ``good`` column, flagging electrodes that
          survive the deposit's noise screening (61-124 of 64-126 per session),
          becomes ``raw.info["bads"]``
        - Channel regions: the fsaverage aparc+aseg voxel at the MNI position
          (``anatomy.channel_regions``); the ``location`` column is ``unknown``
        - Electrodes are typed from their clinician-assigned group description:
          depth electrodes become ``seeg``, grids and strips ``ecog``

    Notes:
        - Only preprocessed neural data is released: the emitted ``Ieeg`` is the
          deposit's 500 Hz DC-removed, discontinuity-zeroed, 1-200 Hz bandpassed,
          60 Hz notched, per-group common-median re-referenced product.
        - The paper reports 6931 validated reaches against the deposit's 8088,
          with no per-event flag to reconcile them. 325 are dropped for want of
          signal (three sessions truncate near 15.5 h, 87 straddle a gap): 7763.
        - Recording gaps (0.13-4.9% of samples per session, all-channel NaN runs
          of a few seconds) are zero-filled on read and located in the signal;
          the deposit's ``Blocklist (Data break)`` labels do not track them.
        - Move-versus-rest decoding needs rest epochs the deposit does not ship,
          only movement initiations. Draw them from the ``Behavior`` description
          rather than the event type, since 9929 intervals are unlabelled.
        - Pose rides along as a ``Kinematics`` event: 9 upper-body keypoints at
          30 Hz, each ``(time, xy)`` in video pixels, spanning the full 24 hours.
          Unresolved frames stay NaN (3.3% median, up to 80%): 0 is a valid pixel.
        - sub-01 alone ships four non-neural 500 Hz channels
          (``acquisition/{EOGL,EOGR,ECGL,ECGR}``) outside ``ElectricalSeries``;
          they are not emitted.
        - Recording dates are stripped to de-identify participants, so session
          start times carry no real date.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("AJILE12", "nm000358")
    bibtex: tp.ClassVar[str] = """
    @article{peterson2022ajile12,
        title={AJILE12: Long-term naturalistic human intracranial neural recordings and pose},
        author={Peterson, Steven M. and Singh, Satpreet H. and Dichter, Benjamin and Scheid, Michael and Rao, Rajesh P. N. and Brunton, Bingni W.},
        journal={Scientific Data},
        volume={9},
        number={1},
        pages={184},
        year={2022},
        doi={10.1038/s41597-022-01280-y},
        url={https://www.nature.com/articles/s41597-022-01280-y}
    }

    @misc{peterson2022data,
        author={Peterson, Steven M. and Singh, Satpreet H. and Dichter, Benjamin and Scheid, Michael and Rao, Rajesh P. N. and Brunton, Bingni W.},
        title={AJILE12: Long-term naturalistic human intracranial neural recordings and pose},
        year={2022},
        doi={10.48324/dandi.000055/0.220127.0436},
        publisher={DANDI Archive},
        url={https://dandiarchive.org/dandiset/000055/0.220127.0436}
    }
    """
    url: tp.ClassVar[str] = "https://dandiarchive.org/dandiset/000055/0.220127.0436"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "iEEG recordings from 12 participants with epilepsy during 55 days of "
        "naturalistic clinical monitoring, with annotated wrist movement events"
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("dandi", "h5py")
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=55,
        num_subjects=12,
        num_events_in_query=1584,
        event_types_in_query={"Ieeg", "Kinematics", "Action", "Behavior"},
        data_shape=(94, 43200000),
        frequency=500.0,
    )

    DANDISET_ID: tp.ClassVar[str] = "000055"
    DANDISET_VERSION: tp.ClassVar[str] = "0.220127.0436"
    # the dandiset's whole asset list; absent days were excluded upstream (paper Table 2)
    _SUBJECT_SESSIONS: tp.ClassVar[dict[str, tuple[str, ...]]] = {
        "01": ("3", "4", "5", "7"),
        "02": ("3", "4", "5", "6"),
        "03": ("3", "4", "5", "6"),
        "04": ("3", "4", "5", "6", "7"),
        "05": ("3", "4", "7"),
        "06": ("3", "4", "5", "6", "7"),
        "07": ("3", "4", "5", "6", "7"),
        "08": ("3", "4", "5", "6", "7"),
        "09": ("3", "4", "5", "6", "7"),
        "10": ("3", "4", "5", "6", "7"),
        "11": ("3", "4", "5", "6", "7"),
        "12": ("3", "4", "5", "6", "7"),
    }

    def _download(self, overwrite: bool = False) -> None:
        download.Dandi(
            study=self.DANDISET_ID,
            version=self.DANDISET_VERSION,
            dset_dir=self.path,
        ).download(overwrite=overwrite)
        anatomy.download_fsaverage_parcellation(self.path, overwrite=overwrite)

    def _nwb_path(self, timeline: dict[str, tp.Any]) -> Path:
        sub, ses = timeline["subject"], timeline["session"]
        path = (
            self.path
            / "download"
            / self.DANDISET_ID
            / f"sub-{sub}"
            / f"sub-{sub}_ses-{ses}_behavior+ecephys.nwb"
        )
        if not path.exists():
            raise FileNotFoundError(
                f"{path}: missing NWB file for sub-{sub} ses-{ses}; the dandiset "
                f"ships all {sum(len(s) for s in self._SUBJECT_SESSIONS.values())} "
                f"sessions, so re-run `Study.download()` (~845 GB total)"
            )
        return path

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for subject, sessions in self._SUBJECT_SESSIONS.items():
            for session in sessions:
                yield dict(subject=subject, session=session)

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        """Lazy reader over one session's ``ElectricalSeries``, 8-20 GB per file."""
        nwb_path = self._nwb_path(timeline)
        with h5py.File(nwb_path, "r") as nwb:
            series = nwb["acquisition/ElectricalSeries"]
            table = nwb["general/extracellular_ephys/electrodes"]
            # DynamicTableRegion: every per-channel column is indexed by rows
            rows = series["electrodes"][:]
            groups = [name.decode() for name in table["group_name"][:][rows]]
            names = [f"{group}-{eid}" for group, eid in zip(groups, table["id"][:][rows])]
            xyz = np.stack([table[axis][:][rows] for axis in "xyz"], axis=1)
            good = table["good"][:][rows]
            depth = {
                group: "depth"
                in str(
                    nwb[f"general/extracellular_ephys/{group}"].attrs["description"]
                ).lower()
                for group in set(groups)
            }
            info = mne.create_info(
                ch_names=names,
                sfreq=float(series["starting_time"].attrs["rate"]),
                ch_types=["seeg" if depth[group] else "ecog" for group in groups],
            )
            conversion = float(series["data"].attrs["conversion"])  # uV -> V
        info["bads"] = [name for name, ok in zip(names, good) if not ok]
        raw = H5Raw(
            nwb_path,
            info,
            "acquisition/ElectricalSeries/data",
            cal=conversion,
            fill_nan=True,
        )
        located = np.isfinite(xyz).all(axis=1)
        if located.any():
            raw.set_montage(
                mne.channels.make_dig_montage(
                    ch_pos={
                        name: pos * 1e-3  # mm (MNI) -> m
                        for name, pos in zip(np.asarray(names)[located], xyz[located])
                    },
                    coord_frame="mni_tal",
                ),
                on_missing="ignore",
            )
        regions = anatomy.channel_regions(raw, anatomy.fsaverage_parcellation(self.path))
        return anatomy.set_channel_regions(raw, regions)

    def _load_kinematics(self, timeline: dict[str, tp.Any]) -> dict[str, np.ndarray]:
        with h5py.File(self._nwb_path(timeline), "r") as nwb:
            position = nwb["processing/behavior/Position"]
            return {
                keypoint: position[f"{keypoint}/data"][:]  # shape: (time, xy)
                for keypoint in _KEYPOINTS
            }

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """One 24-hour recording plus its movement and behavior annotations.

        Field provenance:
            Ieeg.start                # constant: 0.0 (one file == one timeline)
            Ieeg.filepath             # SpecialLoader -> _load_raw
            Ieeg.duration|frequency   # autoload: neuralset reads the Raw
            Kinematics.start          # constant: 0.0 (shares the session clock)
            Kinematics.duration       # file: pose sample count / _POSE_HZ
            Kinematics.frequency      # constant: _POSE_HZ
            Kinematics.filepath       # SpecialLoader -> _load_kinematics
            Action.start              # file: intervals/reaches/start_time
            Action.duration           # file: stop_time - start_time
            Action.code               # file: intervals/reaches/Bimanual_class
            Action.description        # constant: _REACH_CODES lookup
            Action.wrist              # file: processing/behavior/ReachEvents description
            Action.<reach feature>    # file: the remaining intervals/reaches columns
            Behavior.start            # file: intervals/epochs/start_time
            Behavior.duration         # file: stop_time - start_time
            Behavior.description      # file: intervals/epochs/labels

        Reaches whose peri-onset window has no signal, and epochs starting past
        the end of the stream, are dropped; a straddling epoch is clipped.
        """
        with h5py.File(self._nwb_path(timeline), "r") as nwb:
            series = nwb["acquisition/ElectricalSeries"]
            rate = float(series["starting_time"].attrs["rate"])
            n_samples = series["data"].shape[0]
            # gaps blank all channels at once, and storage is (n_samples, 1)-chunked
            gap = np.isnan(series["data"][:, 0])
            reaches = {
                name: column[:] for name, column in nwb["intervals/reaches"].items()
            }
            epochs = nwb["intervals/epochs"]
            labels = np.array([label.decode() for label in epochs["labels"][:]])
            epoch_start, epoch_stop = epochs["start_time"][:], epochs["stop_time"][:]
            wrist = str(nwb["processing/behavior/ReachEvents"].attrs["description"])
            n_pose = nwb[f"processing/behavior/Position/{_KEYPOINTS[0]}/data"].shape[0]

        duration = n_samples / rate
        keep = _usable_reaches(reaches["start_time"], gap, rate)
        reaches = {name: column[keep] for name, column in reaches.items()}
        in_stream = epoch_start < duration
        labels, epoch_start = labels[in_stream], epoch_start[in_stream]
        epoch_stop = np.minimum(epoch_stop[in_stream], duration)

        actions = pd.DataFrame(
            dict(
                type="Action",
                start=reaches["start_time"],
                duration=reaches["stop_time"] - reaches["start_time"],
                code=reaches["Bimanual_class"].astype(int),
                description=[
                    _REACH_CODES[c] for c in reaches["Bimanual_class"].astype(int)
                ],
                wrist=wrist,
                reach_magnitude_px=reaches["Reach_magnitude_px"],
                reach_angle_degrees=reaches["Reach_angle_degrees"],
                onset_speed_px_per_sec=reaches["Onset_speed_px_per_sec"],
                bimanual_ratio=reaches["Bimanual_ratio"],
                bimanual_overlap=reaches["Bimanual_overlap"],
                speech_ratio=reaches["Speech_ratio"],
            )
        )
        behavior = pd.DataFrame(
            dict(
                type="Behavior",
                start=epoch_start,
                duration=epoch_stop - epoch_start,
                description=labels,
            )
        )
        neural = pd.DataFrame(
            [
                dict(
                    type="Ieeg",
                    start=0.0,
                    filepath=study.SpecialLoader(
                        method=self._load_raw, timeline=timeline
                    ).to_json(),
                )
            ]
        )
        pose = pd.DataFrame(
            [
                dict(
                    type="Kinematics",
                    start=0.0,
                    duration=n_pose / _POSE_HZ,
                    frequency=_POSE_HZ,
                    filepath=study.SpecialLoader(
                        method=self._load_kinematics, timeline=timeline
                    ).to_json(),
                )
            ]
        )
        return pd.concat([neural, pose, actions, behavior]).reset_index(drop=True)
