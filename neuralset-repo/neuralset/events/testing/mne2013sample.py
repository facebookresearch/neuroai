# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import exca.utils
import mne
import numpy as np
import pandas as pd

import neuralset as ns
from neuralset.events import etypes, study
from neuralset.events.utils import extract_events


class Mne2013Sample(study.Study):
    """MNE sample dataset: MEG responses to left and right auditory and visual
    stimuli.

    One participant sees checkerboards in the left or right visual field,
    interspersed with tones in the left or right ear, and presses a key with the
    right index finger when a smiley face appears at fixation. MNE-Python
    provides the data to learn its software, not to evaluate MEG or MRI systems.

    Experimental Design:
        - MEG recordings (Neuromag Vectorview, 306-channel, 150.15 Hz: the
          0.1-40 Hz ``sample_audvis_filt-0-40_raw.fif``), with 60-channel EEG
          recorded simultaneously (:class:`Mne2013SampleEeg`)
        - 1 participant, 1 run
        - Paradigm: auditory and visual stimuli, 750 ms apart
            * ``Stimulus`` events: left ear, right ear, left visual field, right
              visual field (triggers 1-4, ``code`` 0-3); the smiley and the
              button presses are dropped
    """

    # Study level
    url: tp.ClassVar[str] = "https://mne.tools/stable/documentation/datasets.html#sample"
    bibtex: tp.ClassVar[str] = """
    @article{gramfort2013meg,
        title = {{{MEG}} and {{EEG}} Data Analysis with {{MNE-Python}}},
        author = {Gramfort, Alexandre and Luessi, Martin and Larson, Eric and Engemann, Denis A. and Strohmeier, Daniel and Brodbeck, Christian and Goj, Roman and Jas, Mainak and Brooks, Teon and Parkkonen, Lauri and H{\"a}m{\"a}l{\"a}inen, Matti},
        year = 2013,
        month = dec,
        journal = {Frontiers in Neuroscience},
        volume = {7},
        publisher = {Frontiers},
        issn = {1662-453X},
        doi = {10.3389/fnins.2013.00267},
        langid = {english}
    }
    """
    licence: tp.ClassVar[str] = "UNKNOWN"
    description: tp.ClassVar[str] = """MNE-Python sample MEG/EEG dataset"""
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=1,
        num_subjects=1,
        num_events_in_query=289,
        event_types_in_query={"Meg", "Stimulus"},
        data_shape=(306, 41700),
        frequency=150.15,
    )

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        self.version = "v3"  # cache-busting, overriding any version given

    def _download_root(self) -> Path:
        # <path>/download (package convention); absolute: data_path nests relative paths
        return (self.path / "download").absolute()

    def _mne_data_path(self) -> Path:
        """The MNE sample-data directory, downloaded if missing.

        Shared by ``download()`` and ``run()`` so they never disagree on where the
        data lives. ``verbose=True`` so the progress bar shows which of them
        triggers the fetch.
        """
        root = self._download_root()
        root.mkdir(parents=True, exist_ok=True)
        return mne.datasets.sample.data_path(root, verbose=True)

    def _download(self, overwrite: bool = False) -> None:
        """Download the MNE sample dataset through MNE-Python, unless present."""
        self._mne_data_path()

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        yield {"subject": "sample"}

    def _get_data_path(self) -> Path:
        return self._mne_data_path() / "MEG" / "sample"

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        data_path = self._get_data_path()
        raw_fname = data_path / "sample_audvis_filt-0-40_raw.fif"
        raw = mne.io.read_raw_fif(raw_fname, verbose=False)
        freq = raw.info["sfreq"]

        # Find stimulus events
        events = mne.find_events(raw)
        df = pd.DataFrame(events, columns=["start_idx", "duration_idx", "trigger"])
        df["start"] = df.start_idx / freq
        df["duration"] = 1.0 / freq
        df["type"] = "Stimulus"
        df["code"] = df.trigger.map(lambda x: x - 1)

        # Add extra info
        df["modality"] = None
        df = df.loc[df.trigger <= 4].reset_index(drop=True)
        df.loc[df.trigger <= 2, "modality"] = "audio"
        df.loc[(df.trigger == 3) | (df.trigger == 4), "modality"] = "visual"
        df.loc[df.trigger.isin([1, 3]), "side"] = "left"
        df.loc[df.trigger.isin([2, 4]), "side"] = "right"
        df["description"] = df.side + "_" + df.modality  # type: ignore

        # Meg event (Eeg in Mne2013SampleEeg); start="auto": from raw.first_samp
        meg = {"type": "Meg", "filepath": raw_fname, "start": "auto"}
        df = pd.concat([pd.DataFrame([meg]), df])
        return df


class Mne2013SampleEeg(Mne2013Sample):
    """MNE sample dataset, EEG: the 60-channel EEG recorded with the MEG of
    :class:`Mne2013Sample`, with the same events."""

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=1,
        num_subjects=1,
        num_events_in_query=289,
        event_types_in_query={"Eeg", "Stimulus"},
        data_shape=(60, 41700),
        frequency=150.15,
    )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        events = super()._load_timeline_events(timeline)
        events["type"] = events["type"].replace("Meg", "Eeg")
        return events


class Fake2025Meg(Mne2013Sample):
    """Builds on the Mne2013Sample events and adds:

    - Image events during visual stimuli (an image with red right side
      for right side events, an image with blue left side for left side events)
    - Word events for each stimulus (visual-right = "right", visual-left = "left",
      audio-left = "top" and audio-right = "bottom")
    - Text event concatenating all words in sentences of 4 words.
    - Sentence events: one per group of 4 words (matching the Text sentence boundaries).
    - Audio event with a 400 Hz tone on the left channel for left-audio stimuli, and
      800 Hz on the right for right-audio stimuli.

    Note
    ----
    - in the initial study, Stimuli events have duration=0.006 with around 0.6 stride
    - new events have duration=0.2 for Word and Image, and the total duration
      of the stimuli period for Text and Audio events.
    """

    description: tp.ClassVar[str] = (
        """mne sample MEG dataset with additional fake events"""
    )

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=2,
        num_subjects=2,
        num_events_in_query=794,
        event_types_in_query={
            "Meg",
            "Stimulus",
            "Image",
            "Audio",
            "Text",
            "Word",
            "Sentence",
        },
        data_shape=(306, 41700),
        frequency=150.15,
    )

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        # download before concurrent timeline processing:
        self._mne_data_path()
        for k in range(2):
            yield {"subject": f"sample{k}"}

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        df = super()._load_timeline_events(timeline)
        # Make fake word audio and image
        generated: list[ns.events.Event] = []
        df["timeline"] = "tmp"
        stims = extract_events(df, "Stimulus")
        first_start = min(e.start for e in stims)
        tot_duration = max(e.start + e.duration for e in stims) - first_start
        # Generate fake images
        data_path = self._mne_data_path() / "fake-data"
        data_path.mkdir(exist_ok=True)
        for side in ["right", "left"]:
            fp = data_path / f"fake-{side}-image.png"
            if not fp.exists():
                import PIL.Image

                array = np.zeros((128, 128, 3))
                if side == "right":  # right side is red
                    array[:, -32:, 0] = 255
                else:  # left side is blue
                    array[:, :32, 2] = 255
                im = PIL.Image.fromarray(array.astype(np.uint8))
                im.save(fp)
        # generate events
        fps = 8_000
        rng = np.random.RandomState(seed=12)
        audio = 0.002 * rng.randn(int(tot_duration * fps), 2)
        duration = 0.2
        for e in stims:
            kwargs: tp.Any = {"timeline": "x", "start": e.start, "duration": duration}
            side = e.extra["side"]
            if e.modality == "visual":  # type: ignore
                fp = data_path / f"fake-{side}-image.png"
                generated.append(etypes.Word(**kwargs, text=side, language="en"))
                generated.append(etypes.Image(**kwargs, filepath=fp))
            else:  # audio
                # differs from visual words
                text = "top" if side == "left" else "bottom"
                generated.append(etypes.Word(**kwargs, text=text, language="en"))
                freq = 400 if side == "left" else 800
                tone = 0.5 * np.sin(
                    2 * np.pi * freq * np.linspace(0, duration, int(fps * duration))
                )
                ind = int((e.start - first_start) * fps)
                audio[ind : ind + len(tone), int(side == "right")] = tone
        # save audio
        fp = data_path / "fake-audio.wav"
        if not fp.exists():
            import scipy

            # atomic write: concurrent timeline workers race on shared path
            with exca.utils.temporary_save_path(fp) as tmp:
                scipy.io.wavfile.write(tmp, fps, audio)
        generated.append(
            etypes.Audio(
                filepath=fp,
                start=first_start,
                duration=tot_duration,
                timeline="x",
            )
        )
        # full text
        parts: list[str] = []
        for k, w in enumerate(e for e in generated if isinstance(e, etypes.Word)):
            text = w.text
            if not parts or parts[-1].endswith("."):
                text = text.capitalize()
            if k % 4 == 3:
                text += "."
            parts.append(text)
        generated.append(
            etypes.Text(
                text=" ".join(parts),
                language="en",
                start=first_start,
                duration=tot_duration,
                timeline="x",
            )
        )
        # sentence events: one per group of 4 words, matching the Text sentences
        words_list = [e for e in generated if isinstance(e, etypes.Word)]
        for i in range(0, len(words_list), 4):
            group = words_list[i : i + 4]
            sentence_parts = []
            for j, w in enumerate(group):
                text = w.text
                if j == 0:
                    text = text.capitalize()
                if j == len(group) - 1:
                    text += "."
                sentence_parts.append(text)
            generated.append(
                etypes.Sentence(
                    text=" ".join(sentence_parts),
                    language="en",
                    start=group[0].start,
                    duration=group[-1].start + group[-1].duration - group[0].start,
                    timeline="x",
                )
            )
        # make a dataframe
        new = pd.DataFrame([e.to_dict() for e in generated])
        return pd.concat([df, new]).drop(columns="timeline")
