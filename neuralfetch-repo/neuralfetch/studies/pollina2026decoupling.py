# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pickle
import typing as tp
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from neuralfetch import download
from neuralfetch.utils import anatomy
from neuralset.events import study

_SUBJECT = "01"
# Global_parameters.py of the authors' code (zenodo.18317718)
_ECOG_FREQUENCY = 585.137507314219
_EMG_FREQUENCY = 2000.0

# ``trial_type`` codes are ``<manner>-<movement>``; dual tasks join two with " + "
_MANNER_BY_CODE: dict[str, str] = {
    "RE": "reaching",
    "WE": "extension",
    "GR": "grasping",
    "WL": "walking",
}
_MOVEMENT_BY_SUFFIX: dict[str, str] = {
    "E": "executed",
    "I": "imagined",
    "S": "stimulated",
}
# the paper's execution-vs-imagination contrast: movements both executed and imagined
_CODE_BY_LABEL: dict[str, int] = {"RE-I": 0, "WE-I": 0, "RE-E": 1, "WE-E": 1}
_EYES_BY_CODE: dict[str, str] = {"eo": "open", "ec": "closed"}
# the authors' M1 channels (Global_parameters.py Channels_location) besides grid rows 0-1;
# the rest is S1
_M1 = ("L21", "L23", "L30", "L32", "L34", "L41", "L43", "L50")


def _entities(name: str) -> dict[str, str]:
    """BIDS entities of a name such as ``sub-01_ses-004_task-mappingre_run-01_``."""
    return dict(part.split("-", 1) for part in name.strip("_").split("_"))


def _run_file(prepare_dir: Path, timeline: dict[str, tp.Any], suffix: str) -> Path:
    """``prepare/sub-<sub>/ses-<ses>/<stem>_<suffix>``, e.g. ``suffix="ieeg.fif"``."""
    sub, ses = f"sub-{timeline['subject']}", f"ses-{timeline['session']}"
    stem = f"{sub}_{ses}_task-{timeline['task']}_run-{timeline['run']:02d}"
    return prepare_dir / sub / ses / f"{stem}_{suffix}"


def _save_ieeg(data: tp.Any, info: mne.Info, path: Path) -> float:
    """Save one run's ECoG (microvolts) in volts; return its duration in seconds."""
    raw = mne.io.RawArray(np.asarray(data, dtype=np.float64) * 1e-6, info, verbose=False)
    labels = {  # left M1 / S1, see Notes
        ch: "left precentral" if ch[1] in "01" or ch in _M1 else "left postcentral"
        for ch in raw.ch_names
    }
    anatomy.set_channel_regions(raw, anatomy.channel_regions(raw, None, labels))
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.save(path, overwrite=True, verbose=False)
    return float(raw.times[-1])


def _save_events(
    path: Path, events: pd.DataFrame, emg: tuple[float, float] | None = None
) -> None:
    """Save one run's events; ``emg`` ``(offset, duration)`` adds an ``emg`` row."""
    if emg is not None:
        offset, duration = emg
        row = dict(onset=[0.0], duration=[duration], trial_type=["emg"], offset=[offset])
        events = pd.concat([events, pd.DataFrame(row)], ignore_index=True)
    events.to_csv(path, sep="\t", index=False)


def _save_emg(content: dict[str, tp.Any], block: int, path: Path) -> tuple[float, float]:
    """Save one run's EMG; return its ``(offset, duration)`` on the ECoG clock."""
    emg = content["EMG"]
    stream = emg["EMG_data"][block]
    triggers = np.atleast_1d(stream["Triggers"])
    if triggers.size == 0:
        raise ValueError(
            f"{path.name}: EMG stream has no Trials_triggers sample, so its run "
            f"start cannot be placed on the ECoG clock"
        )
    offset = (triggers[0] - stream["Time_stamps"][0]) - (
        content["Start_triggers"][block] / _ECOG_FREQUENCY
    )
    data = np.asarray(stream["Data"], dtype=np.float64) * 1e-3
    if not 0 <= offset < data.shape[1] / _EMG_FREQUENCY:
        raise ValueError(
            f"{path.name}: ECoG start falls {offset:.2f} s into a "
            f"{data.shape[1] / _EMG_FREQUENCY:.2f} s EMG stream; expected inside it"
        )
    info = mne.create_info(emg["Muscles_labels"], sfreq=_EMG_FREQUENCY, ch_types="emg")
    mne.io.RawArray(data, info, verbose=False).save(path, overwrite=True, verbose=False)
    return float(offset), data.shape[1] / _EMG_FREQUENCY - float(offset)


def _trial_rows(trials: pd.DataFrame) -> pd.DataFrame:
    movements, manners = [], []
    for label in trials["trial_type"]:
        parts = [code.rpartition("-") for code in label.split(" + ")]
        movements.append("+".join(_MOVEMENT_BY_SUFFIX[suffix] for _, _, suffix in parts))
        manners.append("+".join(_MANNER_BY_CODE[manner] for manner, _, _ in parts))
    return pd.DataFrame(
        dict(
            type="Action",
            start=trials["onset"],
            duration=trials["duration"],
            description=trials["trial_type"],
            code=trials["trial_type"].map(_CODE_BY_LABEL).fillna(-100).astype(int),
            movement=movements,
            manner=manners,
            repetition=trials["repetition"].astype(int),
            artifact=trials["artifact"].astype(bool),
        )
    )


class Pollina2026Decoupling(study.Study):
    """Decoupling Execution/Imagination (WIMAGINE): ECoG and EMG during executed and imagined movements.

    Epidural electrocorticography (ECoG) recordings from a single participant with
    incomplete tetraplegia (C6 spinal cord injury) implanted with the chronic
    wireless WIMAGINE device over the left primary motor (M1) and sensory (S1)
    cortices. The participant performed and imagined right-arm movements while
    neural activity was recorded, used to identify orthogonal execution- and
    imagination-specific neural subspaces. Surface EMG of the arm monitored task
    compliance: muscle activity during executed trials, none during imagined ones.

    Experimental Design:
        - ECoG recordings (32 left-hemisphere electrodes, checkerboard subset of the
          64-electrode WIMAGINE implant over M1/S1, ~585 Hz)
        - EMG recordings in sessions 4-8 (57 task runs; 6 bipolar right-arm
          muscles: extensor digitorum, flexor digitorum, biceps, triceps, lateral
          deltoid, trapezius; 2 kHz; Noraxon / Delsys amplifier sampled by a
          LabJack over Lab Streaming Layer)
        - 1 participant (34-year-old male, incomplete C6 tetraplegia)
        - 8 sessions over 18 months; one timeline per run: 92 task runs
          (2579 trials) and 18 resting baselines (eyes open / closed, sessions 1-6)
        - Paradigm: cue (2 s, gray pictogram) then Go (4 s movement) then 4 s
          intertrial interval, paced by an on-screen progression bar
            * Single-task runs: one executed or imagined movement (20 or 30 trials)
            * Dual-task runs: one executed + one imagined movement (24 or 36 trials)
            * Executed movements: reaching (RE-E), wrist extension (WE-E)
            * Imagined movements: reaching (RE-I), wrist extension (WE-I), and from
              later sessions grasping (GR-I) and walking (WL-I); dual-task labels
              combine an executed and an imagined movement (e.g. "RE-E + WL-I")
            * Stimulated movements (RE-S, WE-S): 60 trials in session 3

    Data Format:
        - Zenodo ``Data.zip``: ``All_data_BP.pickle`` (task ECoG bandpass-filtered
          in [1, 250] Hz, unfiltered baselines, trial tables, EMG) and
          ``All_data_preprocessed.pickle`` (band envelopes, used here only for its
          artifact-trial indices). ``_prepare`` writes per run under
          ``prepare/sub-<sub>/ses-<ses>/`` one ECoG FIF, one EMG FIF when recorded,
          and one events table (trials, plus an ``emg`` row placing the EMG). ECoG is in
          microvolts and EMG in mV of amplifier output (gain undocumented); both
          are converted to volts.
        - Task runs keep the authors' BIDS names (``task-mapping{re,we,wlgr,dtre,
          dtwe}_run-<N>``); baselines are named ``task-baseline{eo,ec}_run-<N>``.

    Notes:
        - The raw EDF recordings are not public; task runs are the authors'
          bandpass-filtered product, baselines the unfiltered signal.
        - The published analyses used 7 of the 8 sessions (one excluded for
          recording issues, not identified in the deposit); all 8 are exposed.
        - Channels ``L<row><col>`` index the implant's 8x8 grid (4-4.5 mm pitch).
          The authors assign rows 0-1 and L21, L23, L30, L32, L34, L41, L43, L50
          to M1 and the rest to S1. No coordinates ship, so no montage is attached.
        - Channel regions, written into the prepared FIFs: M1 -> ``ctx-lh-precentral``,
          S1 -> ``ctx-lh-postcentral`` (left-hemisphere implant).
        - The timeline clock is the ECoG one. EMG runs on its own clock and starts
          10-88 s earlier; its `offset` skips to the ECoG start (see
          `_load_timeline_events`). Reaching onsets on the deltoid then follow Go
          by 0-0.9 s in every session; the extensor often fires during the cue of
          wrist-extension runs.
        - `Action` rows span the 4 s Go period. `description` is the raw
          ``trial_type``; `movement` / `manner` parse it, joining dual-task parts
          with ``"+"``. `code` is imagined (0) / executed (1) for single-task reaching
          and wrist-extension trials and -100 otherwise (grasping and walking
          were only imagined). `repetition` counts trials of a condition within the
          run; `artifact` marks the 133 trials the authors rejected.
        - `EyeState` rows span each baseline recording.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("WIMAGINE", "nm000408")
    description: tp.ClassVar[str] = (
        "ECoG and arm EMG recordings from one participant with tetraplegia performing"
        " and imagining right-arm movements (WIMAGINE epidural implant over M1/S1)."
    )
    bibtex: tp.ClassVar[str] = """
    @article{pollina2026decoupling,
        title={Decoupling simultaneous motor imagination and execution via orthogonal ECoG neural representations},
        author={Pollina, Leonardo and Struber, Lucas and de Seta, Valeria and Russo, Eleonora and Karakas, Serpil and Chabardes, Stephan and Aksenova, Tetiana and Charvet, Guillaume and Shokur, Solaiman and Micera, Silvestro},
        journal={Nature Communications},
        year={2026},
        doi={10.1038/s41467-026-71234-0},
        url={https://www.nature.com/articles/s41467-026-71234-0}
    }

    @dataset{pollina2026data,
        title={Decoupling simultaneous motor imagination and execution via orthogonal ECoG neural representations (data)},
        author={Pollina, Leonardo and Struber, Lucas and de Seta, Valeria and Russo, Eleonora and Karakas, Serpil and Chabardes, Stephan and Aksenova, Tetiana and Charvet, Guillaume and Shokur, Solaiman and Micera, Silvestro},
        year={2026},
        publisher={Zenodo},
        doi={10.5281/zenodo.18703801},
        url={https://doi.org/10.5281/zenodo.18703801}
    }
    """
    url: tp.ClassVar[str] = "https://zenodo.org/records/18703801"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=110,
        num_subjects=1,
        num_events_in_query=2,
        event_types_in_query={"Ieeg", "EyeState"},
        data_shape=(32, 18005),
        frequency=585.1375,
    )

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        prepare_dir = self.path / "prepare"
        if not (prepare_dir / "success.txt").exists():
            raise FileNotFoundError(
                f"{prepare_dir} is incomplete; it is written by _prepare(), so run "
                f"Study.download()"
            )
        for ieeg_fif in sorted(prepare_dir.glob("sub-*/ses-*/*_ieeg.fif")):
            entities = _entities(ieeg_fif.name.removesuffix("ieeg.fif"))
            yield dict(
                subject=entities["sub"],
                session=entities["ses"],
                task=entities["task"],
                run=int(entities["run"]),
            )

    def _download(self, overwrite: bool = False) -> None:
        download.Zenodo(
            study="pollina2026",
            record_id="18703801",
            dset_dir=self.path,
        ).download(overwrite=overwrite)
        self._prepare(overwrite=overwrite)

    def _prepare(self, overwrite: bool = False) -> None:
        """Split the pickled sessions into per-run ECoG / EMG FIFs and trial tables."""
        prepare_dir = self.path / "prepare"
        marker = prepare_dir / "success.txt"
        if marker.exists():
            if not overwrite:
                return
            marker.unlink()
        deposit = self.path / "download" / "Data" / "Data"
        with (deposit / "All_data_preprocessed.pickle").open("rb") as f:
            preprocessed = pickle.load(f)[f"sub-{_SUBJECT}"]
        artifacts = set(preprocessed["Idx_artifacts"].tolist())
        n_clean = len(preprocessed["Trials_type"])
        del preprocessed
        with (deposit / "All_data_BP.pickle").open("rb") as f:
            sessions = pickle.load(f)[f"sub-{_SUBJECT}"]
        trial_index = 0  # Idx_artifacts: trial order of the pickle's (unsorted) sessions
        for session, content in sessions.items():
            session = session.removeprefix("ses-")
            ch_names = [str(c) for c in np.asarray(content["Channel_labels"][0]).ravel()]
            info = mne.create_info(ch_names, sfreq=_ECOG_FREQUENCY, ch_types="ecog")
            for block, filename in enumerate(content["Filenames"][0]):
                entities = _entities(filename)
                timeline = dict(
                    subject=_SUBJECT,
                    session=session,
                    task=entities["task"],
                    run=int(entities["run"]),
                )
                _save_ieeg(
                    content["BP_data"][block],
                    info,
                    _run_file(prepare_dir, timeline, "ieeg.fif"),
                )
                trials = content["Trials_info"][block]
                n_trials = len(trials["trial_type"])
                indices = range(trial_index, trial_index + n_trials)
                trial_index += n_trials
                emg = None
                if "EMG" in content:
                    emg = _save_emg(
                        content, block, _run_file(prepare_dir, timeline, "emg_raw.fif")
                    )
                events = pd.DataFrame(
                    dict(
                        onset=trials["onset"].astype(float),
                        duration=trials["duration"].astype(float),
                        trial_type=list(trials["trial_type"]),
                        repetition=trials["value"].astype(int),
                        artifact=[i in artifacts for i in indices],
                    )
                )
                _save_events(_run_file(prepare_dir, timeline, "events.tsv"), events, emg)
            baseline = content["Baseline"]
            for data, eyes, run in zip(
                baseline["Data"], baseline["Type"], baseline["Runs"], strict=True
            ):
                timeline = dict(
                    subject=_SUBJECT,
                    session=session,
                    task=f"baseline{eyes}",
                    run=int(run),
                )
                duration = _save_ieeg(
                    data, info, _run_file(prepare_dir, timeline, "ieeg.fif")
                )
                events = pd.DataFrame(
                    dict(onset=[0.0], duration=[duration], trial_type=[str(eyes)])
                )
                _save_events(_run_file(prepare_dir, timeline, "events.tsv"), events)
        if trial_index != n_clean + len(artifacts):
            raise ValueError(
                f"{deposit}: All_data_BP.pickle has {trial_index} trials, expected "
                f"{n_clean} clean + {len(artifacts)} artifacts from "
                f"All_data_preprocessed.pickle; the two pickles no longer pair up"
            )
        marker.write_text("done\n", encoding="utf8")

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Field provenance:
        Ieeg.filepath          # file: prepare/sub-*/ses-*/<stem>_ieeg.fif (pickle -> rule 8 case C)
        Emg.filepath           # file: prepare/sub-*/ses-*/<stem>_emg_raw.fif (pickle -> rule 8 case C)
        Emg.offset|duration    # INFERRED: events.tsv emg row, from the EMG
                               #   Trials_triggers stream and beh.json startTrig
                               #   (read as ECoG samples); undocumented by the authors
        Action.start|duration|description|repetition  # file: pickle Trials_info
        Action.artifact        # file: All_data_preprocessed.pickle Idx_artifacts
        Action.movement|manner|code  # INFERRED: parsed from description
        EyeState.state         # file: pickle Baseline Type (eo/ec)
        """
        prepare_dir = self.path / "prepare"
        ieeg_fif = _run_file(prepare_dir, timeline, "ieeg.fif")
        neuro = [dict(type="Ieeg", start=0.0, filepath=str(ieeg_fif))]
        events = pd.read_csv(_run_file(prepare_dir, timeline, "events.tsv"), sep="\t")
        is_emg = events["trial_type"] == "emg"
        for emg in events[is_emg].itertuples():
            neuro.append(
                dict(
                    type="Emg",
                    start=0.0,
                    offset=emg.offset,
                    duration=emg.duration,
                    frequency=_EMG_FREQUENCY,
                    filepath=str(_run_file(prepare_dir, timeline, "emg_raw.fif")),
                )
            )
        events = events[~is_emg]
        if timeline["task"].startswith("baseline"):
            eyes = pd.DataFrame(
                dict(
                    type="EyeState",
                    start=events["onset"],
                    duration=events["duration"],
                    state=events["trial_type"].map(_EYES_BY_CODE),
                )
            )
            return pd.concat([pd.DataFrame(neuro), eyes], ignore_index=True)
        return pd.concat([pd.DataFrame(neuro), _trial_rows(events)], ignore_index=True)
