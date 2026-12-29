# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import logging
import re
import typing as tp
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsMeg
from neuralfetch.utils import data
from neuralset.events import study

logger = logging.getLogger(__name__)


class McNabb2025Wand(BidsMeg):
    """WAND (Welsh Advanced Neuroimaging Database): MEG responses recorded
    alongside multi-modal MRI, MRS, and TMS data from healthy adults.

    Only the MEG session (ses-01) of WAND is exposed here; the dataset also
    carries multi-modal MRI, MRS, TMS, and questionnaire data for the same
    participants. MEG was always acquired before any MRI scan to avoid
    residual magnetisation effects.

    Experimental Design:
        - MEG recordings (CTF 275-channel radial gradiometer system, 1200 Hz,
          third-order synthetic gradiometer reference, with additional
          horizontal/vertical EOG, bilateral wrist ECG, and right index
          finger EMG; head digitization via Polhemus)
        - Paradigm: up to six tasks recorded in fixed order, each a single
          BIDS task in ``sub-XXX/ses-01/meg/sub-XXX_ses-01_task-<name>.ds``
            * ``task-resting``: 10-minute resting state, white fixation dot
            * ``task-visual``: visual gamma, 100 trials of contracting
              sinusoidal grating with random-interval speed-change
              detection; right index button press
            * ``task-simon``: 8 practice + 400 experimental Simon
              choice-reaction trials with blue/green circles presented
              left or right of fixation (50% congruent, 50% incongruent);
              1000 ms stimulus, 1500-2000 ms ITI
            * ``task-auditorymotor``: 60 trials of a 4 s, 40 Hz click
              train; participants signal stimulus offset via right index
              finger abduction; 4-4.5 s ITI
            * ``task-mmn``: Naatanen Optimum-1 mismatch negativity
              paradigm, 500 / 1000 / 1500 Hz harmonic standard tones with
              frequency, duration, intensity, location, and gap deviants;
              ~1845 stimuli across three 5-minute sequences at 500 ms
              SOA, 75 dB
            * ``task-sternberg``: verbal working memory, 108 probes per
              run over set sizes 2 / 4 / 6, two runs; recorded for 14
              participants only and undocumented in the WAND paper

    Data Format:
        - CTF ``.ds`` filesets under ``sub-XXX/ses-01/meg/``
        - **Non-standard BIDS naming**: filenames omit the mandatory
          ``_meg`` suffix (e.g. ``sub-00395_ses-01_task-resting.ds``
          instead of ``..._task-resting_meg.ds``).
        - No external BIDS ``_events.tsv`` sidecars; CTF markers
          (``MarkerFile.mrk``) are the canonical event source. The
          ``UPPT001`` trigger channel inside the ``.meg4`` duplicates them
          one-for-one and is left unread, so no event needs a numeric
          ``code``.

    Download Requirements:
        - ``datalad`` and ``git-annex`` must be installed and on PATH.
        - Anonymous; no credentials are required.
        - Hosted on GIN (G-Node) and backed by git-annex. The full
          repository is multi-modal and very large, so the download is
          scoped to ``sub-*/ses-01/meg`` only.

    Notes:
        - 178 participants were enrolled and carry age / sex in
          ``participants.tsv``; 169 have MEG, for 829 recordings.
          Not every subject has every task, and the two unreadable ones
          below are skipped: resting 169, visual 167, auditorymotor 163,
          mmn 156, simon 144, sternberg 28 (14 subjects x 2 runs).
        - ``age`` and ``sex`` from ``participants.tsv`` are attached to
          each recording's device row, and are null for the two of the
          169 subjects with MEG that the file omits. Ages run 18.3-63.7
          (median 26) and the split is 101 female / 66 male.
        - ``sub-14445`` visual and ``sub-87732`` simon are aborted
          acquisitions: no ``MarkerFile.mrk``, and ``read_raw_ctf``
          rejects them with "HPI information not available". They are
          the only two of the 829 that do not open, and are skipped via
          ``_SKIP_RECORDINGS``, leaving 827 timelines.
        - Sample rate is 1200 Hz except ``task-simon``, which is 600 Hz.
          One ``task-auditorymotor`` recording (``sub-35814``) is 600 Hz
          where the rest of that task is 1200 Hz.
        - The sensor set is not identical across recordings: 271-274 of
          the CTF-275 are present, with no channel marked bad, so the
          difference is which sensors were live at acquisition. Over the
          156 mmn recordings only ``MLO24`` / ``MLO51`` / ``MLT37`` vary,
          leaving a common set of 271.
        - A few marker files disagree with their task: two
          ``task-auditorymotor`` recordings (``sub-35814``, ``sub-54979``)
          carry Simon marker names, and ``sub-76884`` visual uses
          ``Onset`` / ``Accelerate`` / ``NegativeTarget`` where every other
          visual recording uses ``stim_on`` / ``accelerate`` / ``stim_off``.
          They are loaded as named rather than remapped.
        - Markers become ``Stimulus`` events, except the participant's own
          responses (``Action``) and the trial-structure markers
          (``Event``); a ``stim_on`` / ``stim_off`` pair collapses into one
          ``Stimulus`` whose duration is the gap. ``description`` carries
          the marker name verbatim, so an Optimum-1 deviant keeps both its
          feature and its direction (e.g. ``FreqHi``).
        - ``task-simon`` stimuli carry ``reaction_time`` (s) and ``response``,
          from the first ``left_response`` / ``right_response`` before the
          next stimulus; both are null when there is none. That response
          carries the stimulus's marker name as ``stimulus``.
        - Because the filenames omit ``_meg``, no ``_channels.tsv`` is
          read and the four EOG / ECG / EMG channels are typed ``eeg``
          from the CTF header alone. ``picks`` of ``mag`` / ``grad``
          exclude them, but ``data`` would feed a model the right index
          finger EMG -- the response effector in three of the tasks.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("WAND",)

    bibtex: tp.ClassVar[str] = """
    @article{mcnabb2025wand,
        title={WAND: A multi-modal dataset integrating advanced MRI, MEG, and TMS for multi-scale brain analysis},
        author={McNabb, Carolyn B. and Driver, Ian D. and Hyde, Vanessa and Hughes, Garin and Chandler, Hannah L. and Thomas, Hannah and Allen, Christopher and Messaritaki, Eirini and Hodgetts, Carl J. and Hedge, Craig and Engel, Maria and Standen, Sophie F. and Morgan, Emma L. and Stylianopoulou, Elena and Manolova, Svetla and Reed, Lucie and Ploszajski, Matthew and Drakesmith, Mark and Germuska, Michael and Shaw, Alexander D. and Mueller, Lars and Rossiter, Holly and Davies-Jenkins, Christopher W. and Lancaster, Tom and Evans, C. John and Owen, David and Perry, Gavin and Kusmia, Slawomir and Lambe, Emily and Partridge, Adam M. and Cooper, Allison and Hobden, Peter and Lu, Hanzhang and Graham, Kim S. and Lawrence, Andrew D. and Wise, Richard G. and Walters, James T. R. and Sumner, Petroc and Singh, Krish D. and Jones, Derek K.},
        journal={Scientific Data},
        volume={12},
        number={1},
        pages={220},
        year={2025},
        doi={10.1038/s41597-024-04154-7},
        url={https://www.nature.com/articles/s41597-024-04154-7}
    }

    @misc{mcnabb2024data,
        author={McNabb, Carolyn B. and Driver, Ian D. and Singh, Krish D. and Jones, Derek K.},
        title={The Welsh Advanced Neuroimaging Database (WAND)},
        year={2024},
        publisher={G-Node},
        doi={10.12751/g-node.5mv3bf},
        url={https://gin.g-node.org/CUBRIC/WAND}
    }
    """
    url: tp.ClassVar[str] = "https://gin.g-node.org/CUBRIC/WAND"
    # dataset_description.json says "CC-BY-SA" with no version
    licence: tp.ClassVar[str] = "CC-BY-SA-4.0"
    description: tp.ClassVar[str] = (
        "MEG recordings from 170 healthy adults during resting state, "
        "visual gamma, Simon, auditory / finger abduction, and mismatch "
        "negativity tasks (CTF 275-channel, 1200 Hz)."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("datalad-installer",)

    # (subject, task) aborted upstream; see Notes
    _SKIP_RECORDINGS: tp.ClassVar[frozenset[tuple[str, str]]] = frozenset(
        {("14445", "visual"), ("87732", "simon")}
    )

    # data_shape: first timeline (sub-00395 auditorymotor); 302 = 273 head + 29 CTF refs
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=827,
        num_subjects=169,
        num_events_in_query=61,
        event_types_in_query={"Stimulus", "Meg"},
        data_shape=(302, 614208),
        frequency=1200.0,
    )

    IGNORE: tp.ClassVar[tuple[str, ...]] = (
        *BidsMeg.IGNORE,
        "derivatives",
    )

    # participant-produced markers; every other marker is apparatus-driven
    _ACTION_MARKERS: tp.ClassVar[tuple[str, ...]] = (
        "left_response",
        "right_response",
        "CorrectST",
        "IncorrectST",
    )

    # trial structure, not stimuli: the ISI gap and Sternberg block / phase bounds
    _APPARATUS_MARKERS: tp.ClassVar[tuple[str, ...]] = (
        "ISI",
        "Block2",
        "Block4",
        "Block6",
        "Trial2",
        "Trial4",
        "Trial6",
        "Sequence",
        "Maintenance",
        "Rest",
    )

    # non-spec CTF names, e.g. sub-00395_ses-01_task-resting.ds (no _meg suffix)
    _DS_NAME_RE: tp.ClassVar[tp.Pattern[str]] = re.compile(
        r"^sub-(?P<subject>[A-Za-z0-9]+)"
        r"_ses-(?P<session>[A-Za-z0-9]+)"
        r"_task-(?P<task>[A-Za-z0-9]+)"
        r"(?:_run-(?P<run>[A-Za-z0-9]+))?"
        r"\.ds$"
    )

    def _download(self, overwrite: bool = False) -> None:
        download.Gin(
            study="mcnabb2025wand",
            dset_dir=self.path,
            repo_url="https://gin.g-node.org/CUBRIC/WAND.git",
            threads=4,
            include=["sub-*/ses-01/meg"],
        ).download(overwrite=overwrite)

    def _bids_root(self) -> Path:
        return self.path / "download" / "WAND"

    @functools.cached_property
    def _participants(self) -> dict[str, dict[str, tp.Any]]:
        """Per-subject metadata from ``participants.tsv`` keyed by subject id."""
        tsv = self._bids_root() / "participants.tsv"
        if not tsv.exists():
            return {}
        df = pd.read_csv(tsv, sep="\t", na_values="n/a")
        df["subject"] = df["participant_id"].str.replace("sub-", "", regex=False)
        # only age / sex of the 13 columns: the rest would largely re-decode these
        return {
            row["subject"]: dict(age=row.get("age"), sex=row.get("sex"))
            for _, row in df.iterrows()
        }

    @staticmethod
    def _add_simon_reaction_times(events: pd.DataFrame) -> pd.DataFrame:
        """Pair each Simon stimulus with the first response before the next stimulus."""
        stim = events.index[events["type"] == "Stimulus"]
        resp = events[events["description"].isin(("left_response", "right_response"))]
        stim_on = events.loc[stim, "start"].to_numpy(float)
        resp_on = resp["start"].to_numpy(float)
        next_stim_on = np.append(stim_on[1:], np.inf)
        first = data.first_event_in_windows(stim_on, next_stim_on, resp_on)
        paired = first >= 0
        hit = first[paired]
        events["reaction_time"] = np.nan
        events["response"] = None
        events.loc[stim[paired], "reaction_time"] = resp_on[hit] - stim_on[paired]
        events.loc[stim[paired], "response"] = resp["description"].to_numpy()[hit]
        # and each such response the stimulus it answers
        events["stimulus"] = None
        events.loc[resp.index[hit], "stimulus"] = events.loc[
            stim[paired], "description"
        ].to_numpy()
        return events

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        root = self._bids_root()
        if not root.exists():
            return
        for ds_path in sorted(root.glob("sub-*/ses-01/meg/*.ds")):
            if any(ignored in str(ds_path) for ignored in self.IGNORE):
                continue
            match = self._DS_NAME_RE.match(ds_path.name)
            if not match:
                logger.warning(
                    "Ignoring %s: does not match WAND BIDS-like CTF naming.",
                    ds_path,
                )
                continue
            subject, task = match.group("subject"), match.group("task")
            if (subject, task) in self._SKIP_RECORDINGS:
                logger.warning("Skipping aborted recording sub-%s task-%s", subject, task)
                continue
            yield dict(
                subject=subject,
                session=match.group("session"),
                task=task,
                run=match.group("run"),
                extension=".ds",
            )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        tl = timeline
        fname = f"sub-{tl['subject']}_ses-{tl['session']}_task-{tl['task']}"
        if tl.get("run") is not None:
            fname += f"_run-{tl['run']}"
        fname += ".ds"
        fpath = (
            self._bids_root()
            / f"sub-{tl['subject']}"
            / f"ses-{tl['session']}"
            / "meg"
            / fname
        )
        if not fpath.exists():
            raise FileNotFoundError(f"File {fpath} not found.")
        # on the device row, not the timeline dict: Study._load_one stringifies those
        meta = self._participants.get(tl["subject"], {})
        rows: list[dict[str, tp.Any]] = [
            dict(
                type=self.device,
                start="auto",  # CTF continuous head localization gives first_samp > 0
                filepath=str(fpath),  # bare path: WAND names omit _meg, so no BIDSPath
                age=meta.get("age"),
                sex=meta.get("sex"),
            )
        ]

        # Header-only read: the markers live in MarkerFile.mrk, not the .meg4.
        raw = mne.io.read_raw_ctf(
            str(fpath), preload=False, clean_names=True, verbose="ERROR"
        )
        onsets = raw.annotations.onset
        names = raw.annotations.description
        for i, (name, onset) in enumerate(zip(names, onsets)):
            if name == "stim_off":
                # consumed as the duration of the preceding stim_on
                continue
            row: dict[str, tp.Any] = dict(
                start=float(onset), duration=0.0, description=str(name)
            )
            if name == "stim_on":
                off = next(
                    (
                        onsets[j]
                        for j in range(i + 1, len(names))
                        if names[j] == "stim_off"
                    ),
                    None,
                )
                # a run aborted mid-trial leaves the last onset unclosed
                row["duration"] = 0.0 if off is None else float(off - onset)
            if name in self._ACTION_MARKERS:
                row["type"] = "Action"
            elif name in self._APPARATUS_MARKERS:
                row["type"] = "Event"
            else:
                row["type"] = "Stimulus"
            rows.append(row)

        events = pd.DataFrame(rows)
        if tl["task"] == "simon":
            events = self._add_simon_reaction_times(events)
        return events
