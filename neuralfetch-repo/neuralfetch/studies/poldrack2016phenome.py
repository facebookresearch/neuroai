# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import logging
import typing as tp
from pathlib import Path

import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsFmri
from neuralset.events import study

logger = logging.getLogger(__name__)


class Poldrack2016Phenome(download.OpenneuroMixin, BidsFmri):
    """UCLA Consortium for Neuropsychiatric Phenomics LA5c (CNP): 3T fMRI at rest and
    in cognitive tasks from healthy adults and adults with schizophrenia, bipolar
    disorder or ADHD.

    Healthy adults from the Los Angeles community and adults diagnosed with
    schizophrenia, bipolar disorder or ADHD, aged 21-50, completed extensive
    neuropsychological testing and one fMRI session of resting state and cognitive
    tasks.

    Experimental Design:
        - 3T fMRI recordings (TR = 2 seconds, Siemens Trio, two scanners)
        - 272 participants: 130 healthy controls, 50 with schizophrenia, 49 with
          bipolar disorder and 43 with ADHD
        - Runs: one resting-state run (152 volumes) and up to seven task runs per
          participant
        - Paradigm: resting state and cognitive tasks
            * Spatial working memory capacity (SCAP): 48 trials, 1, 3, 5 or 7
              locations to remember (12 trials each), probed after 1.5, 3 or 4.5 s
            * Stop signal: 96 go and 32 stop trials (left or right arrows)
            * Balloon analog risk task (BART), task switching, breath holding,
              paired-associate memory encoding and retrieval (PAMenc, PAMret)

    Data Format:
        - Raw BOLD under ``download/``, one timeline per run, with one ``Stimulus``
          event per row of the run's ``_events.tsv`` (``trial_type`` as
          ``description``, the other columns kept); rest runs have none.
        - One ``Action`` event per button press of the stop-signal, task-switching,
          SCAP and BART runs, at the press (trial onset plus reaction time), with
          the button's code (5 or 28: the two right-hand buttons, rarely 10 or 21)
          and its trial's columns; on BART, ``final_press`` marks each balloon's
          last press (its cash-out, or the pump that made it explode).
        - fMRIPrep 24.1.1 outputs, one extra ``Fmri`` event per space and tree,
          found by derivative discovery: ``derivatives/fmriprep-24.1.1``
          (MNI152NLin6Asym res-2, fsaverage, fsLR 91k CIFTI; 1,969 runs of 265
          participants) and ``download/derivatives`` (MNI152NLin2009cAsym res-2; 808
          runs of 115 participants).
        - ``Fmri`` events carry ``diagnosis`` (CONTROL, SCHZ, BIPOLAR, ADHD),
          ``age``, ``sex`` and ``scanner`` (serial number) from participants.tsv,
          ``mr_totalraw`` and ``voc_totalraw`` (WAIS matrix reasoning and
          vocabulary raw scores, phenotype/wais.tsv) and ``testing_language``
          (phenotype/language.tsv); opt-in, ``phenotype`` adds other columns of
          the phenotype tables (``"<table>.<column>"``, e.g.
          ``"ant.ant_conflict_rt_effect"``).

    Notes:
        - The dataset description lists 138 controls, 58 participants with
          schizophrenia, 49 with bipolar disorder and 45 with ADHD; participants.tsv
          lists the 272 above.
        - Controls were scanned mostly on one of the two scanners (106 of 130 on
          serial 35343), the other groups about evenly on both.
        - 11 participants were tested in Spanish.
        - Dropped rows of ``_events.tsv``: those without a trial type (the stop
          signal task's blank screens between trials, whose onset column is 0, and
          6 PAMenc rows), and 157 BART rows without an onset or with a negative
          duration.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("UCLA CNP", "CNP", "LA5c")

    bibtex: tp.ClassVar[str] = """
    @article{poldrack2016phenome,
        title={A phenome-wide examination of neural and cognitive function},
        author={Poldrack, Russell A and Congdon, Eliza and Triplett, William and
                Gorgolewski, Krzysztof J and Karlsgodt, Katherine H and
                Mumford, Jeanette A and Sabb, Fred W and Freimer, Nelson B and
                London, Edythe D and Cannon, Tyrone D and Bilder, Robert M},
        journal={Scientific Data},
        volume={3},
        number={1},
        pages={160110},
        year={2016},
        publisher={Nature Publishing Group},
        doi={10.1038/sdata.2016.110},
        url={https://www.nature.com/articles/sdata2016110}
    }

    @misc{bilder2020ucla,
        author={Bilder, R and Poldrack, R and Cannon, T and London, E and
                Freimer, N and Congdon, E and Karlsgodt, K and Sabb, F},
        title={UCLA Consortium for Neuropsychiatric Phenomics LA5c Study},
        year={2020},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds000030.v1.0.0},
        url={https://openneuro.org/datasets/ds000030}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds000030"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "3T fMRI at rest and in cognitive tasks from 272 participants: healthy "
        "controls and participants with schizophrenia, bipolar disorder or ADHD"
    )

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=2004,
        num_subjects=272,
        num_events_in_query=293,
        event_types_in_query={"Action", "Fmri", "Stimulus"},
        data_shape=(64, 64, 34, 267),
        frequency=0.5,
        fmri_spaces={
            "MNI152NLin2009cAsym",
            "MNI152NLin6Asym",
            "custom",
            "fsLR",
            "fsaverage",
        },
    )

    dataset_name: tp.ClassVar[str] = "ds000030"
    TR: tp.ClassVar[float | None] = 2.0

    # opt-in: more participant columns on the Fmri events, from phenotype/<table>.tsv, as
    # "<table>.<column>"; at its default the uid, so the cached events, stay as they were
    phenotype: tuple[str, ...] = ()

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        self.version = "v1"  # Action events at the button presses

    def _cls_kwargs(self) -> dict[str, tp.Any]:
        if not self.phenotype:
            return super()._cls_kwargs()
        # columns, not a selection of timelines: the timeline names stay the same
        unset = self.model_copy(update={"phenotype": ()})
        return super(Poldrack2016Phenome, unset)._cls_kwargs()

    def _parse_bids_events(self, events_path: Path) -> pd.DataFrame:
        events = super()._parse_bids_events(events_path)
        if "description" in events.columns:
            events = events[events.description.notna()]
        events = events[events.start.notna() & (events.duration >= 0)]
        if "Load" in events.columns:  # SCAP: trial_type codes the load and delay
            events = events.assign(
                code=events.description.astype(int),
                description="load" + events.Load.astype(int).astype(str),
            )
        events = pd.concat([events, _presses(events)], ignore_index=True)
        return events.sort_values("start", kind="stable").reset_index(drop=True)

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        events = super()._load_timeline_events(timeline)
        # copied by derivative discovery to the run's derivative events
        fields = _participants(self.path / "download", self.phenotype).get(
            str(timeline["subject"]), {}
        )
        fmri = events.type == "Fmri"
        for key, value in fields.items():
            events.loc[fmri, key] = value
        return events


def _presses(events: pd.DataFrame) -> pd.DataFrame:
    """One ``Action`` event per button press of a stop-signal, task-switching, SCAP or
    BART run, at the press (``code``: the button, ``description``: ``button<code>``),
    with the columns of its trial (whose ``description`` becomes ``trial_type``)."""
    if "SubjectResponseButtonCode" in events.columns:  # stop signal: from the arrow
        code, delay = events.SubjectResponseButtonCode, events.ReactionTime
    elif "ProbeOnset" in events.columns:  # task switching: RT from the probe
        code = events.ButtonPressCode
        delay = events.ProbeOnset - events.CueOnset + events.ReactionTime
    elif "Load" in events.columns:  # SCAP: the probe follows the targets and the delay
        code = events.ButtonPressCode
        delay = events.PresentationInterval + events.Delay + events.ReactionTime
    elif "button_pressed" in events.columns:  # BART: pumps and cash-outs
        code, delay = events.button_pressed, events.reaction_time
    else:
        return events.iloc[:0]
    code = pd.to_numeric(code, errors="coerce")
    pressed = code > 0
    presses = events[pressed].rename(columns={"description": "trial_type"})
    presses = presses.assign(
        type="Action",
        start=presses.start + delay[pressed],
        duration=0.0,
        code=code[pressed].astype(int),
    )
    presses["description"] = "button" + presses.code.astype(str)
    if "trial_number" in presses.columns:  # BART: the balloon's last pump or its cash-out
        presses["final_press"] = ~presses.trial_number.duplicated(keep="last")
    return presses


@functools.cache
def _participants(
    root: Path, extra: tuple[str, ...] = ()
) -> dict[str, dict[str, tp.Any]]:
    """Participant fields by subject label (without ``sub-``), with the ``extra``
    columns (``"<table>.<column>"``) of phenotype/<table>.tsv."""
    table = pd.read_csv(root / "participants.tsv", sep="\t", na_values="n/a")
    table = table.rename(columns={"ScannerSerialNumber": "scanner"})
    table["sex"] = table.pop("gender").map({"F": "female", "M": "male"})
    table["scanner"] = table.scanner.map(lambda x: f"{x:.0f}", na_action="ignore")
    phenotype = root / "phenotype"
    wais = pd.read_csv(phenotype / "wais.tsv", sep="\t", na_values="n/a")
    language = pd.read_csv(phenotype / "language.tsv", sep="\t", na_values="n/a")
    language = language.rename(columns={"languagespeaking": "testing_language"})
    table = table.merge(
        wais[["participant_id", "mr_totalraw", "voc_totalraw"]], how="left"
    ).merge(language[["participant_id", "testing_language"]], how="left")
    columns = ["diagnosis", "age", "sex", "scanner"]
    columns += ["mr_totalraw", "voc_totalraw", "testing_language"]
    for item in extra:
        name, column = item.split(".", 1)
        more = pd.read_csv(phenotype / f"{name}.tsv", sep="\t", na_values="n/a")
        table = table.merge(more[["participant_id", column]], how="left")
        columns.append(column)
    return {
        row.participant_id.removeprefix("sub-"): {
            key: row[key] for key in columns if not pd.isna(row[key])
        }
        for _, row in table.iterrows()
    }
