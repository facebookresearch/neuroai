# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import soundfile

from neuralfetch import download
from neuralfetch.utils.montage import set_template_montage
from neuralset.events import study

_NO_EEG = {31}  # MRI only
_TRUNCATED_FDT = {19, 23, 30, 42, 44, 45}  # .fdt shorter than its .set header
_SUBJECTS: tuple[str, ...] = tuple(
    f"HK{i:03d}" for i in range(1, 53) if i not in _NO_EEG | _TRUNCATED_FDT
)
# at most this many annotations separate two consecutive presentation triggers
_LOOKAHEAD = 6


class Momenian2024PetitEeg(study.Study):
    """Le Petit Prince Hong Kong (LPPHK): EEG responses to a Cantonese audiobook.

    Participants listen to roughly 20 minutes of "The Little Prince" in
    Cantonese, presented sentence by sentence over four sections. All
    participants are right-handed native Cantonese speakers over 65. The same
    cohort was also scanned with fMRI; only the EEG session is onboarded here.

    Experimental Design:
        - EEG recordings (64-channel, 1000 Hz, Neuroscan)
        - 45 participants (paper cohort: 52, 40 female, mean age 69.1 years)
        - 1 session recorded continuously across 4 sections of ~5 min
        - Paradigm: passive naturalistic listening, one trigger per sentence
            * 535 sentences, 4473 words, 5 yes/no comprehension questions per section
            * Stimulus language: Cantonese

    Data Format:
        - EEGLAB .set/.fdt, 64 EEG channels (incl. M1/M2) plus VEO/HEO and
          TRIGGER; sub-HK015, sub-HK040 and sub-HK041 add EKG (and EMG)
        - Per-sentence stimulus wavs and word timings under sourcedata/

    Notes:
        - The paper reports 52 EEG participants but ds004718 ships an EEG
          recording for 51: sub-HK031 has anat/ and func/ only, with no README
          note explaining the omission.
        - 6 more recordings are excluded because their .fdt on OpenNeuro is
          cut off mid-sample at 38-95% of the length the .set header declares
          (sub-HK019, HK023, HK030, HK042, HK044, HK045), which MNE refuses
          to read.
        - Sentence onsets live only in the recording's annotations. Trigger
          values restart at every section and each recording carries ~30 extra
          response markers that reuse sentence trigger values, so the shipped
          presentation order is walked in sequence over a short lookahead.
          Every recording but sub-HK005 yields all 555 triggers; sub-HK005
          drops 4, whose sentences and words are skipped.
        - Word onsets are re-anchored on their sentence trigger. The
          spreadsheet's `onset_in_sentence` column is unusable: for 22% of the
          words it runs past the end of the sentence's own wav, and it resets
          mid-sentence. `onset_all` is consistent with the concatenated
          stimulus audio (1169.5 s of 1170.0 s) and is used instead.
        - 5 of 4473 word rows have `offset_all` before `onset_all` and are
          dropped; another 17 carry a section label that contradicts their
          time, and are assigned by time.
        - The .set files carry the same spherical positions (85 mm radius) in
          every recording, without fiducials, so electrodes are placed on MNE's
          realistic 10-05 template by name instead. CB1 and CB2 sit at their
          10-05 aliases POO7 and POO8; F11, F12, FT11 and FT12 have none and
          get no position.
        - Recordings are unfiltered and carry per-channel DC offsets of several
          mV (the eeg.json sidecar claims an average reference, but the channel
          mean is far from zero), so decoding needs a high-pass.
        - Each Word carries the deposit's PyCantonese/HKCancor `log_freq` and
          `pos`; `log_freq` is a better Cantonese estimate than the Mandarin
          table `wordfreq` reaches for `language="zh"`.
        - No phoneme alignment ships and no Cantonese forced aligner is
          available, so no Phoneme events are emitted.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("LPPHK",)
    bibtex: tp.ClassVar[str] = """
    @article{momenian2024petit,
        title={Le Petit Prince Hong Kong (LPPHK): Naturalistic fMRI and EEG data from older Cantonese speakers},
        author={Momenian, Mohammad and Ma, Zhengwu and Wu, Shuyi and Wang, Chengcheng and Brennan, Jonathan and Hale, John and Meyer, Lars and Li, Jixing},
        journal={Scientific Data},
        volume={11},
        number={1},
        pages={992},
        year={2024},
        doi={10.1038/s41597-024-03745-8}
    }

    @misc{momenian2024petitdata,
        author={Momenian, Mohammad and Ma, Zhengwu and Wu, Shuyi and Wang, Chengcheng and Li, Jixing},
        title={Le Petit Prince Hong Kong: Naturalistic fMRI and EEG dataset from older Cantonese speakers},
        year={2024},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds004718.v1.1.2},
        url={https://openneuro.org/datasets/ds004718}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds004718"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "EEG recordings from 45 Cantonese-speaking participants over 65 "
        "listening to a 20-minute audiobook of The Little Prince."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("boto3", "openpyxl")
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=45,
        num_subjects=45,
        num_events_in_query=5005,
        event_types_in_query={"Audio", "Eeg", "Text", "Word"},
        data_shape=(64, 1461700),
        frequency=1000.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        keys = [
            f"ds004718/sub-{sub}/eeg/sub-{sub}_task-lppHK_eeg{ext}"
            for sub in _SUBJECTS
            for ext in (".set", ".fdt", ".json")
        ] + [
            f"ds004718/{name}"
            for name in ("dataset_description.json", "README", "participants.tsv")
        ]
        download.S3(
            study="ds004718",
            bucket="openneuro.org",
            dset_dir=self.path,
            files_with_destinations=[
                (key, key.removeprefix("ds004718/")) for key in keys
            ],
        ).download(overwrite=overwrite)
        # Own success marker: the 215 MB of annotations + stimulus wavs must be
        # fetchable without re-walking the 20 GB of recordings.
        download.S3(
            study="ds004718-sourcedata",
            bucket="openneuro.org",
            prefix="ds004718/sourcedata/",
            dset_dir=self.path,
            output_dir=self.path / "download" / "sourcedata",
        ).download(overwrite=overwrite)

    def _recording(self, subject: str) -> Path:
        return (
            self.path
            / "download"
            / f"sub-{subject}"
            / "eeg"
            / f"sub-{subject}_task-lppHK_eeg.set"
        )

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for subject in _SUBJECTS:
            rec = self._recording(subject)
            assert rec.exists(), f"missing recording, re-run download(): {rec}"
            yield dict(subject=subject)

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        raw = mne.io.read_raw_eeglab(
            self._recording(timeline["subject"]), preload=False, verbose="error"
        )
        types = {
            "VEO": "eog",
            "HEO": "eog",
            "TRIGGER": "stim",
            "EKG": "ecg",
            "EMG": "emg",
        }
        raw.set_channel_types({ch: t for ch, t in types.items() if ch in raw.ch_names})
        set_template_montage(raw)
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Emit the continuous recording plus per-sentence audio and per-word text.

        Word times are rebuilt sentence by sentence: `onset_all` is a position
        in the concatenation of the 535 stimulus wavs, so subtracting the
        sentence's offset in that concatenation and adding its EEG trigger
        drops the presentation delays the README warns about.

        Field provenance:
            Eeg.start                # constant: 0.0 (one continuous recording per participant)
            Eeg.filepath             # SpecialLoader over _load_raw (channel types, template positions)
            Eeg.duration|frequency   # autoload: neuralset reads the .set (skill 05 rule 9)
            Audio.start              # file: sentence trigger onset in raw.annotations
            Audio.filepath           # file: sourcedata/stimuli/.../Part <1-4>/<sentence_id>.wav
            Audio.duration|frequency # autoload: soundfile.info (skill 05 rule 9)
            Audio|Word.sequence_id   # INFERRED: sentence index in presentation order (0-534)
            Audio|Word.block         # INFERRED: presentation block (0-3), delimited by the
                                     #   comprehension-question rows of the trigger sheet; blocks
                                     #   are ~1 min of silence apart. The wav name prefixes
                                     #   (1.x-4.x) do not match these blocks.
            Word.start               # INFERRED: trigger onset + onset_all - sentence offset in the
                                     #   concatenated audio. The sentence comes from onset_all, not
                                     #   from the spreadsheet's sentence_id column, which mislabels
                                     #   17 words around t=385 s; the two agree on the other 99.6%
                                     #   and every word then lands inside its sentence's wav.
            Word.duration            # file: offset_all - onset_all
            Word.text|pos|log_freq   # file: lppHK_timing_word_information.xlsx (PyCantonese, HKCancor)
            Word.sentence            # INFERRED: the words of the assigned sentence, glued (Cantonese
                                     #   is not whitespace-delimited)
            Word.language            # constant: "zh"
            Word.modality            # constant: "heard"
            Text.text                # INFERRED: every Word of the timeline, glued in onset order
            Text.start|duration      # INFERRED: span from the first word onset to the last word offset
        """
        annotation = self.path / "download" / "sourcedata" / "annotation"
        triggers = pd.read_excel(annotation / "EEG_trigger_and_sentence_number.xlsx")
        triggers.columns = ["stimulus", "trigger"]

        raw = self._load_raw(timeline)  # sentence onsets exist only as annotations
        codes = [int(code) for code in raw.annotations.description]
        starts = np.full(len(triggers), np.nan)
        cursor = 0
        for i, expected in enumerate(triggers["trigger"]):
            window = range(cursor, min(cursor + _LOOKAHEAD, len(codes)))
            hit = next((j for j in window if codes[j] == expected), None)
            if hit is not None:
                starts[i] = raw.annotations.onset[hit]
                cursor = hit + 1
        assert np.isfinite(starts).mean() > 0.98, (
            f"sub-{timeline['subject']}: only {np.isfinite(starts).sum()} of "
            f"{len(starts)} presentation triggers found in the annotations"
        )
        triggers["start"] = starts
        question = ~triggers["stimulus"].str.endswith(".wav")
        triggers["block"] = (question & ~question.shift(fill_value=False)).cumsum()

        sentences = triggers[~question]
        stimuli = (
            self.path
            / "download"
            / "sourcedata"
            / "stimuli"
            / "audio_files_segmented_by_sentence"
        )
        # the four Part folders do not partition the sentences by section id
        parts = [stimuli / f"Part {p}" for p in (1, 2, 3, 4)]
        wavs = []
        for stim in sentences["stimulus"]:
            found = [part / stim for part in parts if (part / stim).exists()]
            assert len(found) == 1, f"expected one wav for {stim}, found {found}"
            wavs.append(found[0])
        sentence_starts = sentences["start"].to_numpy()
        blocks = sentences["block"].to_numpy()
        audio = pd.DataFrame(
            dict(
                type="Audio",
                start=sentence_starts,
                filepath=[str(wav) for wav in wavs],
                sequence_id=np.arange(len(wavs)),
                block=blocks,
            )
        ).dropna(subset="start")
        # placing the words needs the wav lengths, not the Audio duration column
        offsets = np.cumsum([0.0] + [soundfile.info(wav).duration for wav in wavs[:-1]])

        words = pd.read_excel(
            annotation / "lppHK_timing_word_information.xlsx", usecols="A:I"
        )
        timed = (words["offset_all"] > words["onset_all"]).to_numpy()
        assert timed.mean() > 0.99, (
            f"{(~timed).sum()}/{len(words)} word rows have a non-positive span"
        )
        words = words[timed]
        onsets = words["onset_all"].to_numpy()
        sentence_index = np.searchsorted(offsets, onsets, side="right") - 1
        # words of a sentence whose trigger is missing have nothing to anchor on
        heard = np.isfinite(sentence_starts[sentence_index])
        words, onsets, sentence_index = words[heard], onsets[heard], sentence_index[heard]

        word_events = pd.DataFrame(
            dict(
                type="Word",
                start=sentence_starts[sentence_index] + onsets - offsets[sentence_index],
                duration=words["offset_all"].to_numpy() - onsets,
                text=words["word"].str.strip().to_numpy(),  # 6 carry a trailing \xa0
                pos=words["POS"].to_numpy(),
                log_freq=words["log_freq"].to_numpy(),
                sequence_id=sentence_index,
                block=blocks[sentence_index],
                language="zh",
                modality="heard",
            )
        )
        word_events["sentence"] = word_events.groupby(sentence_index)["text"].transform(
            "".join
        )
        word_events = word_events.sort_values("start", ignore_index=True)
        text_start = float(word_events["start"].iloc[0])
        text_stop = float((word_events["start"] + word_events["duration"]).max())
        anchors = pd.DataFrame(
            [
                dict(
                    type="Eeg",
                    start=0.0,
                    filepath=study.SpecialLoader(
                        method=self._load_raw,
                        timeline=timeline,
                    ).to_json(),
                ),
                dict(
                    type="Text",
                    start=text_start,
                    duration=text_stop - text_start,
                    text="".join(word_events["text"]),
                    language="zh",
                    modality="heard",
                ),
            ]
        )
        return pd.concat([anchors, audio, word_events], ignore_index=True)
