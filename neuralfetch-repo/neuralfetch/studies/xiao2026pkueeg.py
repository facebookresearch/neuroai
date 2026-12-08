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

from neuralfetch import download
from neuralfetch.utils import textgrid
from neuralset import utils as ns_utils
from neuralset.events import study

_SESSIONS: tuple[str, ...] = ("day1", "day2", "day3")
_CHANNEL_TYPES: dict[str, str] = {"EEG": "eeg", "EOG": "eog", "ECG": "ecg"}


class Xiao2026Pkueeg(study.Study):
    """PKUEEG: EEG responses to synthesized Mandarin audiobook stories.

    Twenty-five native Mandarin speakers each listened to 50 text-to-speech
    audiobook stories spread over three recording days, preceded by one
    eyes-open rest interval per day. A day is a single continuous recording in
    which stories are marked as intervals rather than as separate runs.

    Experimental Design:
        - EEG recordings (62-channel + 2 EOG, 1000 Hz, NeuroScan SynAmps2) on
          days 1-2; EEG recordings (59-channel + 4 EOG + 1 ECG, 1000 Hz,
          Neuracle NeuSen Wireless) on day 3
        - 25 participants
        - 3 sessions, one continuous recording per session
        - Paradigm: passive story listening, after a ~300 s eyes-open rest
            * 50 stories of ~300 s, allocated 17/16/17 over days 1/2/3
            * Guagua Audiobook synthesis: stories 1-25 use a female voice
              preset, stories 26-50 a male one
            * Stimulus language: Mandarin Chinese

    Notes:
        - Recording system, session order and story set are confounded across
          days and are not independent experimental factors.
        - `Word` timings come from the shipped MFA syllable alignment, not from
          `derivatives/stimulus_annotations/word_boundaries/legacy`, whose
          onsets trail the audio by 0.33 s on average (sd 0.17 s) and whose
          character stream is 3-9 characters short in 21 of the 50 stories.
          The legacy files are still the source of the word segmentation.
        - Comprehension accuracy is withheld from this release, so no
          behavioral event is emitted.
        - Acquisition reference, ground and hardware filter settings are
          undocumented in the deposit.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("PKUEEG",)
    bibtex: tp.ClassVar[str] = """
    @misc{xiao2026pkueeg,
        author={Xiao, Boda and Xu, Xiran and Yan, Yujie and Li, Songyi and Zhang, Zifeng and Zheng, Linze and Liang, Jinghua and Wu, Xihong and Cheng, Heping and Chen, Jing},
        title={PKUEEG},
        year={2026},
        doi={10.18112/openneuro.ds008834.v1.0.3},
        publisher={OpenNeuro},
        url={https://openneuro.org/datasets/ds008834}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds008834"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "EEG recordings from 25 participants while listening to 50 synthesized "
        "Mandarin audiobook stories."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("openneuro-py", "praatio")
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=75,
        num_subjects=25,
        num_events_in_query=12527,
        event_types_in_query={"Audio", "Eeg", "Stimulus", "Text", "Word"},
        data_shape=(62, 6995880),
        frequency=1000.0,
    )
    exclude_events: str | tuple[str, ...] | None = ("Phoneme",)

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        self.version = "v1"  # v1: day-3 channels renamed to their 10-05 names

    def _download(self, overwrite: bool = False) -> None:
        download.Openneuro(study="ds008834", dset_dir=self.path).download(
            overwrite=overwrite
        )

    def _session_stem(self, timeline: dict[str, tp.Any]) -> Path:
        """BIDS path prefix shared by one session's recording and sidecars."""
        sub, ses = f"sub-{timeline['subject']}", f"ses-{timeline['session']}"
        stem = self.path / "download" / sub / ses / "eeg" / f"{sub}_{ses}_task-audio"
        assert stem.with_name(f"{stem.name}_eeg.vhdr").exists(), (
            f"missing recording for {sub} {ses}: {stem}_eeg.vhdr"
        )
        return stem

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        sub_dirs = sorted((self.path / "download").glob("sub-*"))
        assert sub_dirs, f"no participants under {self.path / 'download'}"
        for sub_dir in sub_dirs:
            for session in _SESSIONS:
                yield dict(subject=sub_dir.name.removeprefix("sub-"), session=session)

    def _load_eeg(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        stem = self._session_stem(timeline)
        raw = mne.io.read_raw_brainvision(
            f"{stem}_eeg.vhdr", preload=False, verbose="ERROR"
        )
        channels = pd.read_csv(f"{stem}_channels.tsv", sep="\t").set_index("name")
        raw.set_channel_types({c: _CHANNEL_TYPES[channels.type[c]] for c in raw.ch_names})
        raw.info["bads"] = channels.index[channels.status == "bad"].tolist()
        # day-3 labels are uppercase (FP1, CZ), days 1-2 mixed case: the 10-05 names
        names = {
            n.upper(): n
            for n in mne.channels.make_standard_montage("standard_1005").ch_names
        }
        raw.rename_channels(
            {c: names[c.upper()] for c in raw.ch_names if names.get(c.upper(), c) != c}
        )
        raw.set_montage("standard_1005")
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """One continuous recording plus the story intervals it contains.

        Field provenance:
            Eeg.start                 # constant: 0.0 (one recording per session)
            Eeg.filepath              # SpecialLoader -> _load_eeg (rule 8 case B)
            Audio.start               # file: events.tsv onset of the story interval
            Audio.filepath            # file: events.tsv stim_file
            Audio.duration|frequency  # autoload: soundfile.info (rule 9)
            Word.text                 # file: word_boundaries/legacy segmentation
            Word.start|duration       # INFERRED: legacy tokens re-timed onto the MFA
                                      #   syllable grid, pairing the two hanzi character
                                      #   streams with match_list. Tokens whose characters
                                      #   are all unmatched are dropped (<=9 characters
                                      #   per story, in 21 of the 50 stories).
            Phoneme.start|duration|text  # file: MFA TextGrid "phones" tier
            Text.start|duration       # file: events.tsv story interval
            Text.text                 # file: stimuli/transcripts/story-NN.txt
            Stimulus.code|description # constant: 0 / "rest" for the eyes-open interval
            *.story                   # file: events.tsv story_id (Audio/Text/Word/Phoneme)
            *.language|*.modality     # constant: "zh" / "heard"
        """
        stem = self._session_stem(timeline)
        stimuli = self.path / "download" / "stimuli"
        annot = self.path / "download" / "derivatives" / "stimulus_annotations"
        # _load_eeg, not _load_raw: neuro caches key on this JSON (v0: day 3 uppercase)
        loader = study.SpecialLoader(method=self._load_eeg, timeline=timeline)
        rows: list[dict[str, tp.Any]] = [
            dict(type="Eeg", start=0.0, filepath=loader.to_json())
        ]

        intervals = pd.read_csv(f"{stem}_events.tsv", sep="\t").to_dict("records")
        for event in intervals:
            start, duration = float(event["onset"]), float(event["duration"])
            if event["trial_type"] == "rest":
                rows.append(
                    dict(
                        type="Stimulus",
                        start=start,
                        duration=duration,
                        code=0,
                        description="rest",
                    )
                )
                continue
            assert event["trial_type"] == "speech", (
                f"unknown trial_type {event['trial_type']!r} in {stem}_events.tsv"
            )
            story_id = int(event["story_id"])
            story = f"story-{story_id:02d}"
            transcript = (stimuli / "transcripts" / f"{story}.txt").read_text("utf-8")
            rows += [
                dict(
                    type="Audio",
                    start=start,
                    filepath=str(stimuli / event["stim_file"]),
                    story=story_id,
                ),
                dict(
                    type="Text",
                    start=start,
                    duration=duration,
                    text=transcript.strip(),
                    language="zh",
                    modality="heard",
                    story=story_id,
                ),
            ]

            syllables = pd.read_csv(
                annot / "pinyin" / "boundaries" / f"{story}_pinyin.tsv", sep="\t"
            )
            tokens = pd.read_csv(
                annot / "word_boundaries" / "legacy" / f"{story}_words.tsv", sep="\t"
            )["word"].astype(str)
            hanzi = syllables["hanzi"].astype(str)
            onsets = syllables["onset"].to_numpy(float)
            offsets = syllables["offset"].to_numpy(float)
            # a few syllables spell out a multi-digit number, so rows != characters
            syl_of_char = np.repeat(np.arange(len(hanzi)), hanzi.str.len().to_numpy())
            char_ends = np.cumsum(tokens.str.len().to_numpy())
            char_idx, syl_char_idx = ns_utils.match_list("".join(tokens), "".join(hanzi))
            char_to_syl = np.full(char_ends[-1], -1)
            char_to_syl[char_idx] = syl_of_char[syl_char_idx]
            for token, end in zip(tokens, char_ends):
                matched = char_to_syl[end - len(token) : end]
                matched = matched[matched >= 0]
                if not matched.size:
                    continue
                onset = onsets[matched[0]]
                rows.append(
                    dict(
                        type="Word",
                        start=start + onset,
                        duration=offsets[matched[-1]] - onset,
                        text=token,
                        language="zh",
                        modality="heard",
                        story=story_id,
                    )
                )

            tiers = dict(
                textgrid.read_tiers_lenient(
                    annot / "textgrid" / f"{story}_alignment.TextGrid"
                )
            )
            assert "phones" in tiers, (
                f"no phones tier in {story}_alignment.TextGrid: {list(tiers)}"
            )
            for ph_start, ph_end, phone in tiers["phones"]:
                rows.append(
                    dict(
                        type="Phoneme",
                        start=start + ph_start,
                        duration=ph_end - ph_start,
                        text=phone,
                        language="zh",
                        modality="heard",
                        story=story_id,
                    )
                )

        return pd.DataFrame(rows)
