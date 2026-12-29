# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import logging
import typing as tp

import mne
import numpy as np
import pandas as pd
from mne.io.bti.bti import _get_bti_dev_t
from scipy import io as sio

from neuralfetch.studies import vanessen2012human as hcp
from neuralset.events import study

logger = logging.getLogger(__name__)

# S1200 Reference Manual (MEG hardware); tmegpreproc trial samples are
# 1-based raw indices
_SFREQ = 2034.5101


class _LarsonPrior2013AddingBase(study.Study):
    """Raw 4D HCP-MEG scans of one paradigm, one timeline per (participant, run)."""

    bibtex: tp.ClassVar[str] = """
    @article{larsonprior2013adding,
        title={Adding dynamics to the Human Connectome Project with MEG},
        author={Larson-Prior, L. J. and Oostenveld, R. and {Della Penna}, S.
                and Michalareas, G. and Prior, F. and Babajani-Feremi, A.
                and Schoffelen, J.-M. and Marzetti, L. and {de Pasquale}, F.
                and {Di Pompeo}, F. and Stout, J. and Woolrich, M. and Luo, Q.
                and Bucholz, R. and Fries, P. and Pizzella, V. and Romani, G. L.
                and Corbetta, M. and Snyder, A. Z.},
        journal={NeuroImage},
        volume={80},
        pages={190--201},
        year={2013},
        doi={10.1016/j.neuroimage.2013.05.056},
        url={https://doi.org/10.1016/j.neuroimage.2013.05.056}
    }

    @article{van2012human,
        title={The WU-Minn human connectome project: an overview},
        author={Van Essen, David C and Smith, Stephen M and Barch, Deanna M
                and Behrens, Timothy EJ and Yacoub, Essa and Ugurbil, Kamil
                and WU-Minn HCP Consortium},
        journal={NeuroImage},
        volume={80},
        pages={62--79},
        year={2013},
        publisher={Elsevier},
        doi={10.1016/j.neuroimage.2013.05.041},
        url={https://pmc.ncbi.nlm.nih.gov/articles/PMC3724347/}
    }
    """
    url: tp.ClassVar[str] = "https://www.humanconnectome.org/study/hcp-young-adult"
    licence: tp.ClassVar[str] = "WU-Minn HCP Open Access Data Use Terms"
    _info: tp.ClassVar[study.StudyInfo | None] = None

    _KIND: tp.ClassVar[str]  # HCP-MEG scan mnemonic
    _RUNS: tp.ClassVar[tuple[int, ...]]  # HCP-MEG scan numbers of this paradigm
    _LOCK: tp.ClassVar[str | None] = None  # tmegpreproc trial group emitted as Stimulus

    def _download(self, overwrite: bool = False, **kwargs: tp.Any) -> None:
        # open-source release: no automated download of data behind a data use agreement
        raise RuntimeError(self._manual_download_message())

    def _manual_download_message(self) -> str:
        """Steps to get the HCP-MEG files by hand, and the layout the loader reads."""
        keys = ("pdf", "config") + (("trialinfo",) if self._LOCK else ())
        paths = [self._paths("<subject>", run)[k] for run in self._RUNS for k in keys]
        return "\n".join(
            [
                f"{type(self).__name__} does not download HCP data automatically.",
                "1. Create a ConnectomeDB account (https://db.humanconnectome.org) and "
                "accept the WU-Minn HCP Open Access Data Use Terms.",
                "2. Download the HCP 1200 Subjects Release MEG files yourself "
                f"(ConnectomeDB, or HCP's {hcp.S3_PREFIX} S3 bucket with the AWS keys "
                "ConnectomeDB gives you), keeping HCP's own relative paths, so that "
                "each participant has:",
                *(f"   {self.path}/download/{rel}" for rel in paths),
                "   <subject>: 6-digit HCP ID (participants without MEG have no folder)",
                "3. Optional: export 'All non-restricted columns' from BALSA "
                f"(https://balsa.wustl.edu/) to {self.path}/metadata/HCP_YA_subjects_<date>.csv",
            ]
        )

    def _paths(self, subject: str, run: int) -> dict[str, str]:
        """Bucket-relative paths, mirrored under ``download/``."""
        scan = f"{run}-{self._KIND}"
        return {
            "pdf": f"{subject}/unprocessed/MEG/{scan}/4D/c,rfDC",
            "config": f"{subject}/unprocessed/MEG/{scan}/4D/config",
            "trialinfo": f"{subject}/MEG/{self._KIND}/tmegpreproc/"
            f"{subject}_MEG_{scan}_tmegpreproc_trialinfo.mat",
        }

    def _trials(self, timeline: dict[str, tp.Any]) -> np.ndarray:
        """``trlInfo.lockTrl`` matrix of the ``_LOCK`` group, shape (n_trials, n_cols)."""
        rel = self._paths(timeline["subject"], timeline["run"])["trialinfo"]
        fname = self.path / "download" / rel
        assert fname.exists(), f"missing tmegpreproc trial info {fname}; run download()"
        info = sio.loadmat(fname, simplify_cells=True)["trlInfo"]
        groups = dict(zip(info["lockNames"], info["lockTrl"], strict=True))
        assert self._LOCK in groups, f"no {self._LOCK} group in {fname}: {list(groups)}"
        return np.atleast_2d(np.asarray(groups[self._LOCK], dtype=float))

    def _stimuli(self, trl: np.ndarray) -> pd.DataFrame:
        raise NotImplementedError

    @functools.cached_property
    def _demographics(self) -> dict[str, dict[str, tp.Any]]:
        """Open-access sex and age bin per participant (BALSA export, optional)."""
        df = hcp._load_behavioral_csv(self.path)
        if df is None:
            return {}
        return {
            str(sub): dict(sex=row["Gender"], age=row["Age"])
            for sub, row in df.iterrows()
        }

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        dl_dir = self.path / "download"
        found = dl_dir.iterdir() if dl_dir.exists() else ()
        subjects = sorted(p.name for p in found if p.name.isdigit())
        assert subjects, f"no HCP participant folders under {dl_dir}; run download()"
        for subject in subjects:
            for run in self._RUNS:
                # HCP releases only complete scans: some participants miss runs
                if (dl_dir / self._paths(subject, run)["pdf"]).exists():
                    yield dict(subject=subject, run=run, task=self._KIND)

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        """4D scan, with ``dev_head_t`` from the run's coil localization (``dev_ctf_t``,
        device to 4D head frame) in place of the head shape HCP does not release: exact
        up to the asymmetry of the fiducials, which sets the two frames' origins apart."""
        paths = self._paths(timeline["subject"], timeline["run"])
        # 4D labels (A1, ECG+, EMG_LH, ...) type the channels and match HCP baddata files
        raw = mne.io.read_raw_bti(
            self.path / "download" / paths["pdf"],
            config_fname=self.path / "download" / paths["config"],
            head_shape_fname=None,  # not released
            rename_channels=False,
            sort_by_ch_name=False,
            ecg_ch=None,
            eog_ch=(),
            preload=False,
            verbose=False,
        )
        meg_ctf_t = np.linalg.inv(_get_bti_dev_t())  # MNE -> 4D device frame
        ras_trans = mne.transforms.als_ras_trans  # 4D head axes -> MNE's
        dev_head_t = ras_trans @ raw.info["dev_ctf_t"]["trans"] @ meg_ctf_t
        raw.info["dev_head_t"] = mne.transforms.Transform("meg", "head", dev_head_t)
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Meg row, plus one Stimulus row per ``_LOCK`` trial for task paradigms.

        Field provenance:
            Meg.start           # constant: 0.0 (BTi raws have first_samp == 0)
            Meg.filepath        # file: SpecialLoader -> _load_raw (4D c,rfDC + config)
            Meg.duration|freq   # autoload
            Meg.sex|age         # metadata/HCP_YA_subjects*.csv (Gender, Age), optional
            Stimulus.*          # see the subclass ``_stimuli``
        """
        loader = study.SpecialLoader(method=self._load_raw, timeline=timeline)
        # on the device row, not the timeline dict: Study._load_one stringifies those
        demo = self._demographics.get(timeline["subject"], {})
        meg = pd.DataFrame(
            [dict(type="Meg", start=0.0, filepath=loader.to_json(), **demo)]
        )
        if self._LOCK is None:
            return meg
        stim = self._stimuli(self._trials(timeline))
        assert len(stim), f"no {self._LOCK} trials for {timeline}"
        return pd.concat([meg, stim.assign(type="Stimulus")], ignore_index=True)


class LarsonPrior2013AddingWorkingMemory(_LarsonPrior2013AddingBase):
    """HCP-MEG Working Memory: MEG responses to face and tool images in an N-back task.

    Task MEG from the WU-Minn Human Connectome Project Young Adult cohort.
    Blocks of face or tool pictures are shown under a 0-back (match a cued
    target) or 2-back load; participants answer each picture with a right
    index (match) or middle (non-match) finger button press.

    Experimental Design:
        - MEG recordings (4D Neuroimaging MAGNES 3600, 248 magnetometers and
          23 reference channels, 2034.51 Hz), with ECG, EOG and EMG
        - Up to 95 participants (HCP S1200 MEG release)
        - 1 session, 2 runs (scans 6-7) of ~10 min, recorded first among tasks
        - Paradigm: blocked N-back
            * 160 image trials per run (80 faces / 80 tools, 80 0-back /
              80 2-back), 2 s each, interleaved with 15 s fixation blocks
            * Some non-targets are flagged as lures (similar to the target)

    Download Requirements:
        - Manual: accept the WU-Minn HCP Open Access Data Use Terms on
          ConnectomeDB and download the files yourself; ``download()`` raises an
          error that lists the files and the folder layout under ``download/``

    Notes:
        - Stimulus rows are span events (image on to off) from the HCP
          ``tmegpreproc`` trial info (group ``TIM``), which keeps only trials
          clear of HCP-marked bad segments, so runs may hold fewer than 160.
        - Unprocessed 4D data; HCP bad channels / segments and ICA are not
          applied. No head-shape digitization is released.
        - Response-locked trials (``TRESP``) are not emitted; reaction time
          and accuracy ride on the image rows.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("HCP-MEG Working Memory",)
    description: tp.ClassVar[str] = (
        "MEG recordings from HCP Young Adult participants performing a 0-back / "
        "2-back working-memory task on face and tool images."
    )

    _KIND: tp.ClassVar[str] = "Wrkmem"
    _RUNS: tp.ClassVar[tuple[int, ...]] = (6, 7)
    _LOCK: tp.ClassVar[str | None] = "TIM"
    # Appendix VII, TIM col 4 (imgType); 0 marks fixation pseudo-trials
    _CODES: tp.ClassVar[dict[int, str]] = {1: "face", 2: "tool"}

    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=166,
        num_subjects=83,
        num_events_in_query=139,
        event_types_in_query={"Meg", "Stimulus"},
        data_shape=(248, 1357664),
        frequency=2034.5101318359375,
    )

    def _stimuli(self, trl: np.ndarray) -> pd.DataFrame:
        """One row per image.

        Field provenance:
            start          # file: (col 7 trigger onset sample - 1) / _SFREQ
            duration       # file: (col 8 offset - col 7 onset) / _SFREQ
            code           # file: col 4 imgType, see _CODES
            modality       # constant: "visual"
            memory_load    # file: col 5 (1: 0-back, 2: 2-back)
            target_type    # file: col 6 (1: target, 2: nontarget, 3: lure)
            block          # file: col 2
            is_correct     # file: col 14 (NaN: no or double response)
            response_time  # file: col 16, seconds from image onset
        """
        trl = trl[trl[:, 3] != 0]
        codes = trl[:, 3].astype(int)
        assert set(codes) <= set(self._CODES), f"unexpected imgType {set(codes)}"
        return pd.DataFrame(
            dict(
                start=(trl[:, 6] - 1) / _SFREQ,
                duration=(trl[:, 7] - trl[:, 6]) / _SFREQ,
                code=codes,
                description=[self._CODES[c] for c in codes],
                modality="visual",
                memory_load=pd.Series(trl[:, 4]).map({1: "0-back", 2: "2-back"}),
                target_type=pd.Series(trl[:, 5]).map(
                    {1: "target", 2: "nontarget", 3: "lure"}
                ),
                block=trl[:, 1].astype(int),
                is_correct=trl[:, 13],
                response_time=trl[:, 15],
            )
        )


class LarsonPrior2013AddingStoryMath(_LarsonPrior2013AddingBase):
    """HCP-MEG Story-Math: MEG responses to spoken stories and arithmetic problems.

    Task MEG from the WU-Minn Human Connectome Project Young Adult cohort,
    using the Binder et al. (2011) language localizer. Participants listen to
    short Aesop's fables or to spoken addition / subtraction problems, each
    followed by a two-alternative forced-choice question answered by button
    press.

    Experimental Design:
        - MEG recordings (4D Neuroimaging MAGNES 3600, 248 magnetometers and
          23 reference channels, 2034.51 Hz), with ECG, EOG and EMG
        - Up to 95 participants (HCP S1200 MEG release)
        - 1 session, 2 runs (scans 8-9) of ~7 min: 4 story and 4 math blocks
          in run 1, 5 and 5 in run 2
        - Paradigm: interleaved story and math blocks of ~30 s, each block
          preceded by a header trigger sequence
            * Stories of 5-9 sentences, then "That story was about ..." and
              two options spoken one after the other, then a response period
            * Math problems of 3-5 additions / subtractions, chained to fill
              a block, each followed by "equals", two spoken options and a
              response period; the number of operations adapts between blocks
            * Responses: right index (first option) or middle finger (second)
            * Stimulus language: English

    Download Requirements:
        - Manual: accept the WU-Minn HCP Open Access Data Use Terms on
          ConnectomeDB and download the files yourself; ``download()`` raises an
          error that lists the files and the folder layout under ``download/``

    Notes:
        - Stimulus rows are span events, one per narrated sentence (a story
          sentence or a whole math problem, options excluded), from the HCP
          ``tmegpreproc`` trial info group ``BSENT``, which keeps every trial.
        - No transcripts or audio ship; per-word onsets of math numbers,
          operands and answer options (group ``TEV``, no text) are not emitted.
        - Unprocessed 4D data; HCP bad channels / segments and ICA are not
          applied. No head-shape digitization is released.
        - The MEG1 reference manual's task table lists "7 story, 15 math"
          blocks per run, against 4 + 4 and 5 + 5 in its task description; the
          events match the latter (~15 math problems per run).
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("HCP-MEG Story-Math",)
    description: tp.ClassVar[str] = (
        "MEG recordings from HCP Young Adult participants listening to short "
        "stories and spoken arithmetic problems."
    )

    _KIND: tp.ClassVar[str] = "StoryM"
    _RUNS: tp.ClassVar[tuple[int, ...]] = (8, 9)
    _LOCK: tp.ClassVar[str | None] = "BSENT"
    # Appendix VII, BSENT col 2 (unit type)
    _CODES: tp.ClassVar[dict[int, str]] = {1: "story", 2: "math"}

    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=164,
        num_subjects=82,
        num_events_in_query=55,
        event_types_in_query={"Meg", "Stimulus"},
        data_shape=(248, 967904),
        frequency=2034.5101318359375,
    )

    def _stimuli(self, trl: np.ndarray) -> pd.DataFrame:
        """One row per narrated sentence.

        Field provenance:
            start          # file: (col 12 sentence start sample - 1) / _SFREQ
            duration       # file: (col 13 end - col 12 start) / _SFREQ
            code           # file: col 2 unit type, see _CODES
            modality       # constant: "audio"
            story_number   # file: col 7 for stories
            math_level     # file: col 7 for math (difficulty level)
            sentence       # file: col 11, sentence index within the narration
            block          # file: col 1
            is_correct     # file: col 9, answer to the unit's question
        """
        codes = trl[:, 1].astype(int)
        assert set(codes) <= set(self._CODES), f"unexpected unit type {set(codes)}"
        return pd.DataFrame(
            dict(
                start=(trl[:, 11] - 1) / _SFREQ,
                duration=(trl[:, 12] - trl[:, 11]) / _SFREQ,
                code=codes,
                description=[self._CODES[c] for c in codes],
                modality="audio",
                story_number=np.where(codes == 1, trl[:, 6], np.nan),
                math_level=np.where(codes == 2, trl[:, 6], np.nan),
                sentence=trl[:, 10].astype(int),
                block=trl[:, 0].astype(int),
                is_correct=trl[:, 8],
            )
        )


class LarsonPrior2013AddingMotor(_LarsonPrior2013AddingBase):
    """HCP-MEG Motor: MEG responses to visually paced hand and foot movements.

    Task MEG from the WU-Minn Human Connectome Project Young Adult cohort.
    A cue announces the effector of each 12 s block (left / right finger
    tapping or toe squeezing), then 10 arrows pace one brisk movement each;
    EMG is recorded from all four limbs.

    Experimental Design:
        - MEG recordings (4D Neuroimaging MAGNES 3600, 248 magnetometers and
          23 reference channels, 2034.51 Hz), with ECG, EOG and EMG
        - Up to 95 participants (HCP S1200 MEG release)
        - 1 session, 2 runs (scans 10-11) of ~14 min
        - Paradigm: blocked paced movements
            * 8 blocks per effector per run, 10 movements per block
            * Pacing arrow every 1.2 s, shown for 150 ms; 15 s rest blocks

    Download Requirements:
        - Manual: accept the WU-Minn HCP Open Access Data Use Terms on
          ConnectomeDB and download the files yourself; ``download()`` raises an
          error that lists the files and the folder layout under ``download/``

    Notes:
        - Stimulus rows mark pacing-arrow onsets from the HCP ``tmegpreproc``
          trial info (group ``TFLA``), which keeps only trials clear of
          HCP-marked bad segments. EMG-locked movement onsets (``TEMG``) are
          not emitted.
        - Unprocessed 4D data; HCP bad channels / segments and ICA are not
          applied. No head-shape digitization is released.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("HCP-MEG Motor",)
    description: tp.ClassVar[str] = (
        "MEG recordings from HCP Young Adult participants making visually paced "
        "left / right hand and foot movements."
    )

    _KIND: tp.ClassVar[str] = "Motort"
    _RUNS: tp.ClassVar[tuple[int, ...]] = (10, 11)
    _LOCK: tp.ClassVar[str | None] = "TFLA"
    # Appendix VII, TFLA col 2 (block stim code); 6 marks fixation pseudo-trials
    _CODES: tp.ClassVar[dict[int, str]] = {
        1: "left_hand",
        2: "left_foot",
        4: "right_hand",
        5: "right_foot",
    }

    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=122,
        num_subjects=61,
        num_events_in_query=317,
        event_types_in_query={"Meg", "Stimulus"},
        data_shape=(248, 1512350),
        frequency=2034.5101318359375,
    )

    def _stimuli(self, trl: np.ndarray) -> pd.DataFrame:
        """One row per pacing arrow.

        Field provenance:
            start           # file: (col 4 trial onset sample - 1) / _SFREQ
            duration        # constant: 0.15 s arrow display (S1200 manual)
            code            # file: col 2 block stim code, see _CODES
            modality        # constant: "visual"
            block           # file: col 1
            trial_in_block  # file: col 3
        """
        trl = trl[trl[:, 1] != 6]
        codes = trl[:, 1].astype(int)
        assert set(codes) <= set(self._CODES), f"unexpected stim code {set(codes)}"
        return pd.DataFrame(
            dict(
                start=(trl[:, 3] - 1) / _SFREQ,
                duration=0.15,
                code=codes,
                description=[self._CODES[c] for c in codes],
                modality="visual",
                block=trl[:, 0].astype(int),
                trial_in_block=trl[:, 2].astype(int),
            )
        )
