# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import itertools
import re
import typing as tp

import mne
import numpy as np
import pandas as pd

from neuralfetch import bids, download
from neuralset import utils as neuralset_utils
from neuralset.events import study


class Goodrick2026Multimodal(bids.BidsFnirs):
    """Multimodal 30-Day Yoga Intervention: prefrontal fNIRS on three tasks.

    Prefrontal fNIRS from a yoga-intervention cohort and a passive control
    cohort, each recorded before and after a 30-day period on three tasks:
    affective image viewing, breath-holding and eyes-open rest. The deposit
    ships one BIDS tree per (time point, arm, task) combination.

    Experimental Design:
        - fNIRS (48 channels from 10 sources / 8 detectors at 757 / 843 nm,
          acquired at 25 or 75 Hz depending on the recording, prefrontal)
        - 52 participants, 18-26 per recorded subset
        - 2 time points (pre, post) x 3 tasks
        - Paradigm: affective image viewing, breath-holding and rest
            * images: 90 IAPS photographs, 2 s each, ~6 s mean onset interval,
              30 positive / 30 neutral / 30 negative in a pseudo-randomized order
              counterbalanced over two presentation groups
            * breathhold: five 20 s breath holds separated by 25-30 s of normal
              breathing, guided by a slide deck (~250 s)
            * rest: 360 s of eyes-open rest, no stimuli

    Notes:
        - The recording device is not named anywhere in the deposit; only the
          optode counts and wavelengths above are documented.
        - Stimulus codes 1-3 are the IAPS valence categories. The breath-hold and
          rest markers are timing-only and carry no class code, so they stay out of
          the valence contrast.
        - Rest recordings also carry ``sham`` markers at the breath-hold onsets of
          the same participant and time point. Nothing happens at those times: they
          give the breath-hold response a timing-matched control.
        - The IAPS photographs are licensed and not redistributable, so no ``Image``
          events are emitted; each ``Stimulus`` row instead carries the IAPS id,
          caption and normative valence / arousal ratings.
        - The SNIRF probe geometry is a schematic planar grid
          (``NIRSCoordinateSystem: "unknown"``). ``_load_raw`` replaces it with a
          montage fitted to ``optodes_MNI_coordinates.csv``, which gives per-channel
          MNI coordinates for 22 of the 24 source-detector pairs. The fit is
          approximate: ~5 mm mean and ~11 mm maximum channel displacement.
        - Positions: MNI coordinates (an ``mni_tal`` montage without
          fiducials), which MNE keeps as they are (identity transform), not
          MNE's head frame.
        - Sampling rates are mixed within every subset, so ``_load_raw`` decimates
          the 75 Hz recordings to the 25 Hz rate the rest of the deposit uses.
        - ``channels.tsv`` names channels ``S1-D1_757`` where the SNIRF uses
          ``S1_D1 757``, so ``mne_bids.read_raw_bids`` refuses these trees and
          ``_load_raw`` reads the SNIRF directly.
        - Most recordings duplicate every SNIRF stimulus group (``stim1`` and
          ``stim01``), which doubles the annotations. The marker widths also
          disagree with the protocol on a third of the recordings (breath holds
          marked 5 s or 2 s rather than 20 s), so stimulus durations come from the
          protocol rather than the file.
        - Participant numbering differs per subset, so timelines come from each
          subset's ``participants.tsv`` and the ``subject`` key is the trailing
          number of ``original_id``. Two subsets additionally hold a
          ``sub-unknown`` recording that no manifest lists.
        - Only 10 of the 18 control participants were recorded at both time points,
          and every subset's README claims more recordings (26-31) than its tree
          holds. Four of the 74 image recordings miss or mislabel an onset, which
          costs one or two trials each.
        - One image recording (control participant 22, pre) marks two different
          images at the same onset; both trials are dropped, since the file cannot
          tell which was shown.
        - Zenodo records CC-BY-4.0; the BIDS ``dataset_description.json`` files state
          no license.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    bibtex: tp.ClassVar[str] = """
    @misc{goodrick2026multimodal,
        title={Multimodal Dataset of a 30-Day Yoga Intervention: fNIRS, Biochemical, Postural, and Subjective Outcomes},
        author={Goodrick, Michelle and {Lim\'on Cano}, Daniel Eduardo and Guevara, Edgar},
        year={2026},
        publisher={Zenodo},
        doi={10.5281/zenodo.20560768},
        url={https://doi.org/10.5281/zenodo.20560768}
    }
    """
    url: tp.ClassVar[str] = "https://zenodo.org/records/20560768"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "fNIRS recordings from 52 participants viewing affective images, "
        "breath-holding and resting before and after a 30-day yoga intervention."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("mne-nirs>=0.6.0",)
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=232,
        num_subjects=52,
        num_events_in_query=91,
        event_types_in_query={"Fnirs", "Stimulus"},
        data_shape=(48, 13745),
        frequency=25.0,
    )

    # One zip per (time point, arm, task); the value is the BIDS task entity, which
    # the deposit renames in the two post-session image subsets.
    _SUBSETS: tp.ClassVar[dict[str, str]] = {
        "Pre_Ctrl_Images": "images",
        "Pre_Ctrl_Breath": "breathhold",
        "Pre_Ctrl_RestingState": "rest",
        "Pre_Interv_Images": "images",
        "Pre_Interv_Breath": "breathhold",
        "Pre_Interv_RestingState": "rest",
        "Post_Ctrl_Images": "affectiveimages",
        "Post_Ctrl_Breath": "breathhold",
        "Post_Ctrl_RestingState": "rest",
        "Post_Interv_Images": "postinterventionimages",
        "Post_Interv_Breath": "breathhold",
        "Post_Interv_RestingState": "rest",
    }
    _TASKS: tp.ClassVar[dict[str, str]] = {
        "images": "Images",
        "breathhold": "Breath",
        "rest": "RestingState",
    }
    _GROUPS: tp.ClassVar[dict[str, str]] = {
        "control": "Ctrl",
        "intervention": "Interv",
    }
    # SNIRF annotation letter -> (code, label); from each subset's README.md
    _STIMULUS_CODES: tp.ClassVar[dict[str, tuple[int, str]]] = {
        "P": (1, "positive"),
        "K": (2, "neutral"),
        "N": (3, "negative"),
    }
    # Column offsets inside one presentation-group block of the IAPS order table
    _IAPS_COLUMNS: tp.ClassVar[dict[str, int]] = {
        "category": 3,
        "iaps_id": 4,
        "caption": 5,
        "valence": 6,
        "arousal": 8,
        "letter": 13,
    }

    def _download(self, overwrite: bool = False) -> None:
        download.Zenodo(
            study=type(self).__name__,
            record_id="20560768",
            dset_dir=self.path,
        ).download(overwrite=overwrite)

    def _iaps_group(self, subject: str) -> str:
        """Which of the two IAPS presentation orders this participant received."""
        dl = self.path / "download"
        arms = pd.concat(
            [
                pd.read_csv(dl / f"participants_{arm}.tsv", sep="\t", dtype=str)
                for arm in ("control", "intervention")
            ]
        )
        row = arms[arms["participant_id"] == str(int(subject))]
        assert len(row) == 1, f"participant {subject} not in participants_*.tsv"
        return str(row["IAPS_Presentation_Group"].iloc[0])

    def _subset(self, timeline: dict[str, tp.Any]) -> str:
        """The deposit zip holding this timeline's recording."""
        time, group, task = timeline["time"], timeline["group"], timeline["task"]
        return f"{time.title()}_{self._GROUPS[group]}_{self._TASKS[task]}"

    def _bids_labels(self, subset: str) -> dict[str, str]:
        """``subject`` key -> BIDS ``sub-`` label, per the subset's manifest."""
        bids_root = self.path / "download" / subset / "bids_compatible"
        assert bids_root.is_dir(), f"missing subset {subset}: run download()"
        manifest = pd.read_csv(bids_root / "participants.tsv", sep="\t", dtype=str)
        subjects = [
            f"{int(re.findall(r'[0-9]+', original_id)[-1]):02d}"
            for original_id in manifest["original_id"]
        ]
        labels = dict(zip(subjects, manifest["participant_id"].str.removeprefix("sub-")))
        assert len(labels) == len(manifest), f"{subset} repeats a participant number"
        return labels

    def _get_bids_path(
        self, timeline: dict[str, tp.Any], *args: tp.Any, **kwargs: tp.Any
    ) -> tp.Any:
        subset = self._subset(timeline)
        return super()._get_bids_path(
            dict(
                subject=self._bids_labels(subset)[timeline["subject"]],
                task=self._SUBSETS[subset],
                extension=".snirf",
                bids_root=f"download/{subset}/bids_compatible",
            ),
            *args,
            **kwargs,
        )

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for time, group, task in itertools.product(
            ("pre", "post"), self._GROUPS, self._TASKS
        ):
            subset = self._subset(dict(time=time, group=group, task=task))
            for subject in self._bids_labels(subset):
                timeline = dict(subject=subject, group=group, time=time, task=task)
                fpath = self._get_bids_path(timeline).fpath
                assert fpath.exists(), f"missing recording: {fpath}"
                yield timeline

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        raw = mne.io.read_raw_snirf(
            self._get_bids_path(timeline).fpath, preload=False, verbose="ERROR"
        )
        schematic = {}
        for name, chan in zip(raw.ch_names, raw.info["chs"]):
            source, detector = name.split()[0].split("_")
            schematic[source] = chan["loc"][3:6]
            schematic[detector] = chan["loc"][6:9]

        mni = pd.read_csv(
            self.path / "download" / "optodes_MNI_coordinates.csv", skiprows=1
        ).dropna(subset=["X"])

        # The shipped coordinates are channel midpoints, so recover optode positions
        # by warping the schematic grid (planar, hence x/y only) onto them.
        def quadratic(xy: np.ndarray) -> np.ndarray:
            x, y = xy[:, 0], xy[:, 1]
            return np.c_[np.ones_like(x), x, y, x * x, x * y, y * y]

        midpoints = np.array(
            [
                (schematic[f"S{s}"][:2] + schematic[f"D{d}"][:2]) / 2
                for s, d in zip(
                    mni["Source"].to_numpy(int), mni["Detector"].to_numpy(int)
                )
            ]
        )
        target = mni[["X", "Y", "Z"]].to_numpy(float)
        warp, *_ = np.linalg.lstsq(quadratic(midpoints), target, rcond=None)
        residual = np.linalg.norm(quadratic(midpoints) @ warp - target, axis=1)
        assert residual.max() < 15.0, f"optode fit off by {residual.max():.1f} mm"

        names = sorted(schematic)
        positions = quadratic(np.array([schematic[n][:2] for n in names])) @ warp
        raw.set_montage(
            mne.channels.make_dig_montage(
                ch_pos=dict(zip(names, positions * 1e-3)), coord_frame="mni_tal"
            )
        )
        # The deposit mixes 25 Hz and 75 Hz recordings, which cannot share a segment
        # grid; 25 Hz is the lower native rate, far above the hemodynamic band.
        return raw.load_data(verbose="ERROR").resample(25.0, verbose="ERROR")

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Return the fNIRS recording plus its stimulus markers.

        Field provenance:
            Fnirs.start              # constant: 0.0 (SNIRF time starts at 0 s)
            Fnirs.filepath           # file: download/<subset>/bids_compatible/sub-*/nirs/*.snirf
                                     #   via SpecialLoader -> _load_raw (rule 8 case B)
            Fnirs.duration|frequency # autoload: neuralset reads the SNIRF (rule 9)
            Stimulus.start           # file: deduplicated SNIRF annotation onsets, via the
                                     #   BidsFnirs fallback (no _events.tsv; rest: 0.0;
                                     #   sham: the matching breathhold recording's onsets)
            Stimulus.duration        # constant: the protocol's 2 s image presentation and
                                     #   20 s breath hold (README.md); rest is a point marker
            Stimulus.code            # file: SNIRF annotation letter via _STIMULUS_CODES;
                                     #   absent on breathhold / rest, which have no classes
            Stimulus.description     # file: as above (breathhold / rest: the task name;
                                     #   constant "sham" on the rest recordings' controls)
            Stimulus.iaps_id|caption|valence|arousal
                                     # file: IAPS_Presentation_Order_Categories_Grp1_2.csv,
                                     #   the participant's presentation-group block, paired
                                     #   with the onsets by match_list on the letter sequence
        """
        events = super()._load_timeline_events(timeline)
        is_marker = events["type"] == "Stimulus"
        rows = events[~is_marker].to_dict("records")
        task = timeline["task"]
        if task == "rest":
            rows.append(
                dict(type="Stimulus", start=0.0, duration=0.0, description="rest")
            )
            hold = dict(timeline, task="breathhold")
            if timeline["subject"] in self._bids_labels(self._subset(hold)):
                hold_events = self._load_timeline_events(hold)
                holds = hold_events[hold_events["description"] == "breath_hold"]
                rows += [
                    dict(
                        type="Stimulus",
                        start=start,
                        duration=duration,
                        description="sham",
                    )
                    for start, duration in zip(holds["start"], holds["duration"])
                ]
            return pd.DataFrame(rows)

        onsets = (
            events[is_marker]
            .drop_duplicates(["description", "start"])
            .sort_values("start")
            .reset_index(drop=True)
        )

        if task == "breathhold":
            assert len(onsets) == 5, f"expected 5 breath holds, got {len(onsets)}"
            rows += [
                dict(
                    type="Stimulus",
                    start=float(onset),
                    duration=20.0,
                    description="breath_hold",
                )
                for onset in onsets["start"]
            ]
            return pd.DataFrame(rows)

        order = pd.read_csv(
            self.path / "download" / "IAPS_Presentation_Order_Categories_Grp1_2.csv",
            encoding="latin-1",
            nrows=90,
        )
        # The two presentation groups sit side by side, separated by a blank column.
        block = order.iloc[:, 16 * (int(self._iaps_group(timeline["subject"])) - 1) :]
        letters = block.iloc[:, self._IAPS_COLUMNS["letter"]]
        onset_idx, order_idx = neuralset_utils.match_list(
            list(onsets["description"]), list(letters)
        )
        # Four of the 74 image recordings miss an onset or mislabel one or two of
        # them; match_list drops those trials rather than mis-joining them.
        assert len(onset_idx) >= 88, (
            f"only {len(onset_idx)} of 90 image onsets align with the IAPS order"
        )
        clashes = onsets["start"].duplicated(keep=False)
        for i, j in zip(onset_idx, order_idx):
            if clashes[i]:
                continue
            trial = block.iloc[j]
            code, label = self._STIMULUS_CODES[onsets["description"][i]]
            assert str(trial.iloc[self._IAPS_COLUMNS["category"]]).lower() == label
            rows.append(
                dict(
                    type="Stimulus",
                    start=float(onsets["start"][i]),
                    duration=2.0,
                    code=code,
                    description=label,
                    iaps_id=int(trial.iloc[self._IAPS_COLUMNS["iaps_id"]]),
                    caption=str(trial.iloc[self._IAPS_COLUMNS["caption"]]),
                    valence=float(trial.iloc[self._IAPS_COLUMNS["valence"]]),
                    arousal=float(trial.iloc[self._IAPS_COLUMNS["arousal"]]),
                )
            )
        return pd.DataFrame(rows)
