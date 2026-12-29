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
import scipy.io

from neuralfetch import download
from neuralset.events import study


class Angrick2025Real(study.Study):
    """CortiCom speech detection: chronic ECoG of an ALS participant reading words aloud.

    Chronic subdural ECoG from one man with ALS and dysarthria (CortiCom trial,
    NCT03567213, Johns Hopkins), used to detect speech segments from the neural
    signal alone and run a real-time voice activity detector. He read aloud
    single words prompted on screen and repeated heard syllables.

    Experimental Design:
        - ECoG recordings (two 8x8 grids over left sensorimotor speech and
          upper-limb cortex; Blackrock NeuroPort, 1000 Hz; online run 1: 2000 Hz)
        - 1 participant, Nov 2022 - Jan 2023 plus 2 online runs (Jun 2024);
          40 runs
        - Paradigm (``50words``): read aloud a word on screen, 50-word vocabulary
          plus silence trials, 2 trials per word per run; 20 offline runs over 10
          days, 2 online runs with real-time detection (session ``online``)
        - Paradigm (``NGSLSWordReading``): read aloud words from the New General
          Service List, ~100 per block, 7 blocks on one day
        - Paradigm (``SyllableRepetition``): repeat aloud 12 heard consonant-vowel
          syllables, 5 repetitions each; one run per day, 11 days
        - Stimulus language: English

    Data Format:
        - One BCI2000-like MATLAB ``.mat`` per run (int16 ``signal``, per-channel
          gain and offset, ``StimulusCode`` state), converted once to FIF (V)
          under ``prepare/`` with a trial table derived from ``StimulusCode``
        - Offline ``50words`` runs also ship the microphone as a time-aligned 16 kHz
          ``.wav`` and acoustic voice-activity segments as ``.vad``

    Notes:
        - Same participant and implant as Angrick et al. (2024, osf.io/49rt7),
          different recording days and tasks.
        - ``Word`` events span the on-screen prompt; ``Action`` (``speech``)
          events are the ``.vad`` segments; ``Audio`` is the participant's speech.
        - Silence and syllable trials are ``Stimulus`` (``description``: the
          syllable or ``SILENCE``); the syllable audio files are not shipped.
        - ``ainp1-3`` are NeuroPort analog inputs, typed ``misc``.
        - Per-run bad channels are set from the ``.mat``.
        - No electrode coordinates are shipped.
        - NEMAR mirror nm000518 (BrainVision) is not used; this class reads OSF.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("nm000518",)
    bibtex: tp.ClassVar[str] = """
    @article{angrick2025real,
        title={Real-time detection of spoken speech from unlabeled ECoG signals: a pilot study with an ALS participant},
        author={Angrick, Miguel and Luo, Shiyu and Rabbani, Qinwan and Joshi, Shreya and Candrea, Daniel N and Milsap, Griffin W and Gordon, Chad R and Rosenblatt, Kathryn and Clawson, Lora and Maragakis, Nicholas and Tenore, Francesco V and Fifer, Matthew S and Ramsey, Nick F and Crone, Nathan E},
        journal={Journal of Neural Engineering},
        volume={22},
        number={5},
        pages={056023},
        year={2025},
        doi={10.1088/1741-2552/ae0965},
        url={https://doi.org/10.1088/1741-2552/ae0965}
    }
    """
    url: tp.ClassVar[str] = "https://osf.io/s9juc/"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "ECoG from one participant with ALS reading words aloud and repeating "
        "syllables, with speech audio and voice-activity segments."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("osfclient>=0.0.5", "scipy")
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=40,
        num_subjects=1,
        num_events_in_query=204,
        event_types_in_query={"Action", "Audio", "Ieeg", "Stimulus", "Word"},
        data_shape=(128, 544950),
        frequency=1000.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        # ~5.7 GB
        download.Osf(study="s9juc", dset_dir=self.path).download(overwrite=overwrite)
        self._prepare()

    def _prepare(self) -> None:
        marker = self.path / "prepare" / "success.txt"
        if marker.exists():
            return
        for timeline in self.iter_timelines():
            fif, trials = self._prepared(timeline)
            if fif.exists() and trials.exists():
                continue
            mat = self.path / "download" / f"{self._stem(timeline)}.mat"
            m = scipy.io.loadmat(mat, squeeze_me=True, struct_as_record=False)
            params = m["parameters"]
            names = [str(name) for name in params.ChannelNames.Value]
            unexpected = [n for n in names if not n.startswith(("chan", "ainp"))]
            assert not unexpected, f"{mat}: unexpected channels {unexpected}"
            types = ["misc" if n.startswith("ainp") else "ecog" for n in names]
            offset = params.SourceChOffset.NumericValue.astype(float)[:, None]
            gain = params.SourceChGain.NumericValue.astype(float)[:, None]
            data = (m["signal"].T - offset) * gain * 1e-6  # uV per count -> V
            sfreq = float(params.SamplingRate.NumericValue)
            info = mne.create_info(names, sfreq, types)
            raw = mne.io.RawArray(data, info, verbose="ERROR")
            raw.info["bads"] = [str(c) for c in np.atleast_1d(m.get("bad_channels", []))]
            fif.parent.mkdir(parents=True, exist_ok=True)
            raw.save(fif, overwrite=True, verbose="ERROR")
            code = m["states"].StimulusCode.astype(int)
            # offline: (rows, n_stimuli) with labels in row 0; online: (n_stimuli,)
            labels = [str(label) for label in np.atleast_2d(params.Stimuli.Value)[0]]
            change = np.flatnonzero(np.diff(np.r_[0, code, 0]))
            starts, stops = change[:-1], change[1:]
            keep = code[starts] > 0
            starts, stops = starts[keep], stops[keep]
            pd.DataFrame(
                dict(
                    onset=starts / sfreq,
                    duration=(stops - starts) / sfreq,
                    code=code[starts],
                    label=[labels[c - 1] for c in code[starts]],
                )
            ).to_csv(trials, sep="\t", index=False)
        marker.write_text("done\n", encoding="utf8")

    @staticmethod
    def _stem(timeline: dict[str, tp.Any]) -> str:
        if timeline["session"] == "online":
            return f"online/{timeline['run']}"
        return f"{timeline['task']}/{timeline['session']}/{timeline['run']}"

    def _prepared(self, timeline: dict[str, tp.Any]) -> tuple[Path, Path]:
        stem = self.path / "prepare" / self._stem(timeline)
        return stem.with_name(f"{stem.name}_ieeg.fif"), stem.with_name(
            f"{stem.name}_trials.tsv"
        )

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        download_dir = self.path / "download"
        mats = sorted(download_dir.glob("**/*.mat"))
        if not mats:
            raise FileNotFoundError(f"no .mat under {download_dir}: run study.download()")
        for mat in mats:
            parts = mat.relative_to(download_dir).parts
            if parts[0] == "online":
                task, session = "50words", "online"
            else:
                task, session = parts[0], parts[1]
            yield dict(subject="01", task=task, session=session, run=mat.stem)

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fif, trials_tsv = self._prepared(timeline)
        if not fif.exists():
            raise FileNotFoundError(f"missing {fif}: run study.download() to convert")
        task = timeline["task"]
        known = {"50words", "NGSLSWordReading", "SyllableRepetition"}
        if task not in known:
            raise ValueError(f"{timeline}: unexpected task folder, expected {known}")
        rows: list[dict[str, tp.Any]] = [dict(type="Ieeg", start=0.0, filepath=str(fif))]
        stem = self.path / "download" / self._stem(timeline)
        wav, vad = stem.with_suffix(".wav"), stem.with_suffix(".vad")
        if wav.exists():
            rows.append(dict(type="Audio", start=0.0, filepath=str(wav)))
        if vad.exists():
            segments = pd.read_csv(vad, sep="\t", names=["start", "stop", "speech"])
            for seg in segments[segments.speech == 1].to_dict("records"):
                rows.append(
                    dict(
                        type="Action",
                        start=seg["start"],
                        duration=seg["stop"] - seg["start"],
                        description="speech",
                    )
                )
        is_syllable = task == "SyllableRepetition"
        for trial in pd.read_csv(trials_tsv, sep="\t").to_dict("records"):
            span = dict(start=trial["onset"], duration=trial["duration"])
            is_silence = trial["label"].upper() == "SILENCE"
            if not is_syllable and not is_silence:
                rows.append(
                    dict(
                        type="Word",
                        text=trial["label"],
                        language="en",
                        modality="read",
                        **span,
                    )
                )
                continue
            rows.append(
                dict(
                    type="Stimulus",
                    code=trial["code"],
                    description=trial["label"].upper(),
                    modality="audio" if is_syllable and not is_silence else None,
                    **span,
                )
            )
        return pd.DataFrame(rows)
