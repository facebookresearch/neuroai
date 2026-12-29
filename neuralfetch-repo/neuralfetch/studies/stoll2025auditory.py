# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import re
import typing as tp
from pathlib import Path

import mne
import pandas as pd

from neuralfetch import download
from neuralfetch.utils import asr
from neuralfetch.utils.montage import set_template_montage
from neuralset.events import study

logger = logging.getLogger(__name__)

# Key order is the story code of events.tsv `attend`/`att_story` (0 = female),
# per the deposit's code/dichotic_analysis.ipynb.
_NARRATORS: dict[str, str] = {"wrinkle": "female", "alchemyst": "male"}
_N_CHAPTERS = 60

_STIMULI_DIR = "annotated_stimuli"

# Cohort -> its 32-channel scalp-EEG task; the exp3Passive cohort has none (bipolar only).
_TASKS: dict[str, str] = {
    "diotic": "exp1DioticCortex",
    "dichotic": "exp2DichoticCortex",
}

# events.tsv `value`: 1 = trial start, 2 = exp1 drift check at +63.98 s, 4/8 = trigger-word bits.
_TRIAL_START = 1


class Stoll2025Auditory(study.Study):
    """Selective attention to natural speech (ds006434): EEG responses to two concurrent English audiobooks.

    Participants heard a female narrator reading *A Wrinkle in Time* and a male narrator
    reading *The Alchemyst* at the same time, and were cued before each 64 s trial which
    narrator to attend. Two experiments share one stimulus set and differ only in spatial
    presentation: diotic (both stories in both ears) and dichotic (one story per ear, with
    the attended side also cued).

    Experimental Design:
        - EEG recordings (32-channel, 1000 Hz for exp1Diotic and 500 Hz for exp2Dichotic,
          Brain Products actiChamp)
        - 52 participants (28 exp1Diotic, 24 exp2Dichotic)
        - One continuous recording per participant
        - Paradigm: cued selective attention to one of two concurrent audiobooks
            * exp1Diotic: 120 trials of 64 s, both stories summed and presented diotically
            * exp2Dichotic: 60 trials of 64 s, one story per ear
            * Each trial pairs the same chapter of both stories, heard once per attended
              narrator; exp1Diotic covers all 60 chapters, exp2Dichotic the first 30
            * Stimulus language: English

    Data Format:
        - Per-story 48 kHz chapter audio is unpacked from
          ``stimuli/exp1Diotic/stim+pulses+silences.hdf5`` into ``annotated_stimuli/``,
          then transcribed and force-aligned there to give ``Word`` onsets.

    Notes:
        - Word onsets are derived (faster-whisper plus torchaudio ``MMS_FA``, GPU): the
          audiobooks are commercial recordings and the deposit ships no transcript.
        - ``Audio`` and ``Word`` events cover both talkers; ``attended`` marks the cued one.
        - EEG is in the amplifier reference and carries several mV of DC offset.
          ``_eeg.json`` declares TP9/TP10 as the intended reference but the deposit does not
          apply it, so downstream extraction should high-pass or re-reference.
        - The ``*Subcortex*`` recordings simultaneous with exp1/exp2 (2-channel bipolar,
          10 kHz) and all of exp3Passive (14 participants, bipolar only) are not onboarded.
        - Trigger onsets already account for the insert-earphone tubing delay. Per-trial
          stimulus-clock drift is left uncorrected; exp1Diotic's drift trigger measures it
          at under 2 ms by the end of a 64 s trial.
        - sub-diotic15 and sub-dichotic01 are absent from the deposit. The README's "25
          subjects" for exp2Dichotic is the highest subject number, not the count (24).
        - sub-dichotic02 stops 13 s into its 47th of 60 trials and sub-dichotic12 repeats
          its 13th trial; both are emitted as recorded.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    bibtex: tp.ClassVar[str] = """
    @article{stoll2025auditory,
        title={The auditory brainstem response to natural speech is not affected by selective attention},
        author={Stoll, Thomas J. and Vandjelovic, Nathan D. and Polonenko, Melissa J. and Li, Nadja R. S. and Lee, Adrian K. C. and Maddox, Ross K.},
        journal={PLOS Biology},
        volume={23},
        number={10},
        pages={e3003407},
        year={2025},
        doi={10.1371/journal.pbio.3003407},
        url={https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3003407}
    }

    @misc{stoll2025data,
        author={Stoll, Thomas J. and Vandjelovic, Nathan D. and Polonenko, Melissa J. and Li, Nadja R. S. and Lee, Adrian K. C. and Maddox, Ross K.},
        title={The auditory brainstem response to natural speech is not affected by selective attention},
        year={2025},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds006434.v1.2.0},
        url={https://openneuro.org/datasets/ds006434}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds006434"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "EEG recordings from 52 participants listening to two simultaneous English "
        "audiobooks with one narrator cued as attended"
    )
    requirements: tp.ClassVar[tuple[str, ...]] = (
        "openneuro-py>=2026.4.0",
        "faster-whisper>=1.2.1",
        # faster-whisper <=1.2.1's decode_audio passes av.open(metadata_errors=...),
        # which av 19 removed; its master already guards this. Once a fixed
        # faster-whisper is released, raise its minimum and drop the av cap.
        "av>=11,<19",
        "h5py",
    )
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=52,
        num_subjects=52,
        num_events_in_query=17406,
        event_types_in_query={"Audio", "Eeg", "Word"},
        data_shape=(32, 2315725),
        frequency=500.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        download.Openneuro(
            study="ds006434",
            dset_dir=self.path,
            include=[
                "participants.tsv",
                "dataset_description.json",
                "stimuli/exp1Diotic/stim+pulses+silences.hdf5",
                "sub-diotic*/eeg/*exp1DioticCortex*",
                "sub-dichotic*/eeg/*exp2DichoticCortex*",
            ],
        ).download(overwrite=overwrite)
        with download.success_writer(self.path / _STIMULI_DIR) as already_done:
            if overwrite or not already_done:
                self._annotate_stimuli()

    def _annotate_stimuli(self) -> None:
        """Unpack each story's chapter audio from the deposit HDF5 and force-align its words."""
        import h5py
        import numpy as np
        import soundfile as sf

        container = (
            self.path
            / "download"
            / "stimuli"
            / "exp1Diotic"
            / "stim+pulses+silences.hdf5"
        )
        assert container.exists(), (
            f"missing stimulus container, re-run download: {container}"
        )
        (self.path / _STIMULI_DIR).mkdir(parents=True, exist_ok=True)

        with h5py.File(container) as h5:
            frequency = int(h5["expyfun/key_fs"][0])
            for story, key in zip(_NARRATORS, ("wri", "alc"), strict=True):
                # shape: (60 chapters, 1 channel, 64 s @ 48 kHz)
                chapters = h5[f"expyfun/key_{key}_aud_all"]
                for chapter in range(_N_CHAPTERS):
                    wav = self._story_path(story, chapter, ".wav")
                    if wav.exists():
                        continue
                    sf.write(
                        wav,
                        np.asarray(chapters[chapter, 0], dtype="float32"),
                        frequency,
                        subtype="FLOAT",
                    )

        aligner: asr.WhisperAligner | None = None
        for story in _NARRATORS:
            for chapter in range(_N_CHAPTERS):
                tsv = self._story_path(story, chapter, ".tsv")
                if tsv.exists():
                    continue
                if aligner is None:
                    aligner = asr.WhisperAligner(model_name="large-v3", device="cuda")
                clip = asr.load_audio_16k(str(self._story_path(story, chapter, ".wav")))
                _, words = aligner.transcribe(clip, "en")
                assert words, f"no words aligned for {story} chapter {chapter}"
                frame = pd.DataFrame(words, columns=["text", "start", "stop"])
                frame.to_csv(tsv, sep="\t", index=False)
                logger.info("Aligned %d words in %s", len(frame), tsv.name)

    def _story_path(self, story: str, chapter: int, suffix: str) -> Path:
        return self.path / _STIMULI_DIR / f"{story}_chapter{chapter:02d}{suffix}"

    def _eeg_path(self, timeline: dict[str, tp.Any], suffix: str) -> Path:
        subject = timeline["subject"]
        return (
            self.path
            / "download"
            / f"sub-{subject}"
            / "eeg"
            / f"sub-{subject}_task-{timeline['task']}_{suffix}"
        )

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        participants = pd.read_csv(self.path / "download" / "participants.tsv", sep="\t")
        for participant_id in participants["participant_id"]:
            subject = str(participant_id).removeprefix("sub-")
            task = _TASKS.get(re.sub(r"\d+$", "", subject))
            if task is None:  # exp3Passive cohort
                continue
            timeline = dict(subject=subject, task=task)
            recording = self._eeg_path(timeline, "eeg.vhdr")
            assert recording.exists(), f"missing recording: {recording}"
            yield timeline

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        raw = mne.io.read_raw_brainvision(
            self._eeg_path(timeline, "eeg.vhdr"), verbose=False
        )
        set_template_montage(raw)  # BrainVision ships no channel positions
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """One Eeg event, plus one Audio and its Word events per talker per trial.

        Field provenance:
            Eeg.start                 # constant: 0.0
            Eeg.filepath              # file: download/sub-*/eeg/*_eeg.vhdr, via SpecialLoader (rule 8 case B)
            Eeg.duration|frequency    # autoload: neuralset reads the BrainVision header (rule 9)
            Audio.start               # file: events.tsv onset of the trial-start trigger
            Audio.filepath            # file: annotated_stimuli/<story>_chapter<NN>.wav
            Audio.duration|frequency  # autoload: soundfile.info (rule 9)
            Audio.chapter             # file: events.tsv `chapter` (exp1) / `chapter_ind` (exp2)
            Audio|Word.attended       # file: events.tsv `attend` (exp1) / `att_story` (exp2)
            Audio.side_code           # file: events.tsv `att_side`, complemented for the unattended
                                      #   story (exp2 only; the deposit does not say which code is
                                      #   the left ear)
            Word.start                # INFERRED: trial onset + the word's onset within its chapter.
                                      #   ASSUMES the stimulus and EEG clocks agree, so late-trial
                                      #   onsets are the least precise (drift bound in Notes:).
            Word.text|duration        # INFERRED: faster-whisper transcript force-aligned with MMS_FA
            Word.language             # constant: "en"
            Word.modality             # constant: "heard"
        """
        events_tsv = self._eeg_path(timeline, "events.tsv")
        events = pd.read_csv(events_tsv, sep="\t")
        trials = events[events["value"] == _TRIAL_START]
        assert not trials.empty, f"no trial-start triggers in {events_tsv}"

        stories = tuple(_NARRATORS)
        if timeline["task"].startswith("exp1"):
            chapters = trials["chapter"].astype(int)
            attended = trials["attend"].map(
                {sex.capitalize(): story for story, sex in _NARRATORS.items()}
            )
            sides = pd.Series(pd.NA, index=trials.index)
        else:
            chapters = trials["chapter_ind"].astype(int)
            attended = trials["att_story"].astype(int).map(dict(enumerate(stories)))
            sides = trials["att_side"].astype(int)
            assert sides.isin((0, 1)).all(), (
                f"att_side must be 0/1 to complement it, got {set(sides)} in {events_tsv}"
            )
        assert attended.notna().all(), f"unmapped attended narrator in {events_tsv}"

        rows: list[dict[str, tp.Any]] = [
            dict(
                type="Eeg",
                start=0.0,
                filepath=study.SpecialLoader(
                    method=self._load_raw, timeline=timeline
                ).to_json(),
            )
        ]
        word_frames: list[pd.DataFrame] = []
        transcripts: dict[tuple[str, int], pd.DataFrame] = {}
        for onset, chapter, cued, side in zip(
            trials["onset"], chapters, attended, sides, strict=True
        ):
            for story in stories:
                is_attended = story == cued
                rows.append(
                    dict(
                        type="Audio",
                        start=float(onset),
                        filepath=str(self._story_path(story, chapter, ".wav")),
                        story=story,
                        narrator=_NARRATORS[story],
                        attended=is_attended,
                        chapter=int(chapter),
                        side_code=pd.NA
                        if pd.isna(side)
                        else int(side if is_attended else 1 - side),
                    )
                )
                if (story, chapter) not in transcripts:
                    frame = pd.read_csv(
                        self._story_path(story, chapter, ".tsv"),
                        sep="\t",
                        dtype={"text": str},
                    )
                    transcripts[story, chapter] = frame[frame["text"].notna()]
                words = transcripts[story, chapter]
                word_frames.append(
                    pd.DataFrame(
                        dict(
                            type="Word",
                            start=words["start"] + float(onset),
                            duration=words["stop"] - words["start"],
                            text=words["text"],
                            language="en",
                            modality="heard",
                            story=story,
                            attended=is_attended,
                            chapter=int(chapter),
                        )
                    )
                )
        return pd.concat([pd.DataFrame(rows), *word_frames], ignore_index=True)
