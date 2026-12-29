# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import h5py
import mne
import numpy as np
import pandas as pd

from neuralfetch import download
from neuralfetch.utils import anatomy
from neuralfetch.utils.hdf5 import H5Raw
from neuralset.events import study

# spelling of the read-aloud syllable list -> IPA
_CONSONANTS: dict[str, str] = {
    "b": "b",
    "ch": "tʃ",
    "d": "d",
    "dh": "ð",
    "f": "f",
    "g": "ɡ",
    "h": "h",
    "j": "dʒ",
    "k": "k",
    "l": "l",
    "m": "m",
    "n": "n",
    "p": "p",
    "r": "ɹ",
    "s": "s",
    "sh": "ʃ",
    "t": "t",
    "th": "θ",
    "v": "v",
    "w": "w",
    "y": "j",
    "z": "z",
}
_VOWELS: dict[str, str] = {"aa": "ɑ", "ee": "i", "oo": "u"}
# off-design spellings -> (consonant, vowel) IPA, as read aloud in English
_OFF_DESIGN: dict[str, tuple[str, str]] = {
    "ha": ("h", "ɑ"),
    "ya": ("j", "ɑ"),
    "she": ("ʃ", "i"),
    "kay": ("k", "eɪ"),
    "skee": ("sk", "i"),
}


class Bouchard2013Functional(study.Study):
    """Human ECoG speaking consonant-vowel syllables: vSMC during speech articulation.

    Participants read consonant-vowel syllables aloud while a high-density
    subdural grid recorded ventral sensorimotor cortex. Each syllable is
    hand-marked with its start, consonant-to-vowel transition and end.

    Experimental Design:
        - iEEG recordings (256-electrode subdural ECoG grid, 3051.76 Hz)
        - 4 participants with epilepsy (EC2, EC9, GP31, GP33), 31 blocks
        - Paradigm: reading aloud 64 syllables, 22 consonants x /ɑ/, /i/, /u/
          (the paper reports 19 consonants over the 3 participants it analyses)
            * Stimulus language: English (consonant-vowel syllables)
        - 11024 trials, 11007 of them a cleanly spelled, produced syllable

    Notes:
        - The deposit ships 4 participants against the paper's 3, with no
          mapping between identifiers. The microphone was removed for HIPAA,
          so no ``Audio`` is emitted.
        - ``ElectricalSeries`` is already in volts (30-90 uV per-channel SD);
          its ``conversion`` of 1e-3 is wrong and not applied.
        - Coordinates ship for EC2 and GP31 only, with no declared frame, and
          cannot be told apart between native space and MNI305, hence the
          ``head`` montage. GP31's disagree with its own Desikan-Killiany
          labels (13% agreement vs EC2's 73%). Use positions for
          within-participant topography only. Regions are the shipped
          Desikan-Killiany labels (none for EC9's 177 blank ones), on the left for
          EC2 and GP31 (electrode group ``L256Grid``), hemisphere-less otherwise.
        - Artifact spans become ``BAD_artifact`` annotations; the per-electrode
          ``bad`` flag becomes ``raw.info["bads"]``.
        - 6 blank-condition EC9 trials name no syllable and are dropped; 2
          unproduced trials carry ``spoken`` False. The 9 off-design spellings
          -- shortened ``ha``, ``ya``, ``she``, diphthong ``kay``, cluster
          ``skee`` -- take their English reading from ``_OFF_DESIGN``; ``kay``'s
          /eɪ/ is the one vowel outside /ɑ/, /i/, /u/.
        - ``Syllable`` is invisible to the router, so this study routes to the
          no-event passthrough.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("nm000350",)
    bibtex: tp.ClassVar[str] = """
    @article{bouchard2013functional,
        title={Functional organization of human sensorimotor cortex for speech articulation},
        author={Bouchard, Kristofer E. and Mesgarani, Nima and Johnson, Keith and Chang, Edward F.},
        journal={Nature},
        volume={495},
        number={7441},
        pages={327--332},
        year={2013},
        doi={10.1038/nature11911},
        url={https://www.nature.com/articles/nature11911}
    }

    @misc{bouchard2022data,
        author={Bouchard, Kristofer E. and Chang, Edward F.},
        title={Human ECoG speaking consonant-vowel syllables},
        year={2022},
        doi={10.48324/dandi.000019/0.220126.2148},
        publisher={DANDI Archive},
        url={https://dandiarchive.org/dandiset/000019/0.220126.2148}
    }
    """
    url: tp.ClassVar[str] = "https://dandiarchive.org/dandiset/000019/0.220126.2148"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "iEEG recordings from 4 participants with epilepsy reading consonant-vowel "
        "syllables aloud, hand-marked with syllable and consonant-vowel-transition times"
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("dandi", "h5py")
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=31,
        num_subjects=4,
        num_events_in_query=1162,
        event_types_in_query={"Ieeg", "Syllable", "Phoneme"},
        data_shape=(256, 1974488),
        frequency=3051.7578,
    )

    DANDISET_ID: tp.ClassVar[str] = "000019"
    DANDISET_VERSION: tp.ClassVar[str] = "0.220126.2148"
    _SUBJECT_BLOCKS: tp.ClassVar[dict[str, tuple[str, ...]]] = {
        "EC2": ("B1", "B8", "B9", "B15", "B76", "B89", "B105"),
        "EC9": ("B15", "B39", "B46", "B49", "B53", "B60", "B63"),
        "GP31": (
            "B1",
            "B2",
            "B4",
            "B6",
            "B9",
            "B21",
            "B63",
            "B65",
            "B67",
            "B69",
            "B71",
            "B78",
            "B82",
            "B83",
        ),
        "GP33": ("B1", "B5", "B30"),
    }

    def _download(self, overwrite: bool = False) -> None:
        download.Dandi(
            study=self.DANDISET_ID,
            version=self.DANDISET_VERSION,
            dset_dir=self.path,
        ).download(overwrite=overwrite)

    def _nwb_path(self, timeline: dict[str, tp.Any]) -> Path:
        subject, block = timeline["subject"], timeline["block"]
        path = (
            self.path
            / "download"
            / self.DANDISET_ID
            / f"sub-{subject}"
            / f"sub-{subject}_ses-{subject}-{block}.nwb"
        )
        if not path.exists():
            raise FileNotFoundError(
                f"{path}: missing NWB file for {subject} {block}; the dandiset ships "
                f"all {sum(len(b) for b in self._SUBJECT_BLOCKS.values())} blocks, so "
                "re-run `Study.download()` (~52 GB total)"
            )
        return path

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for subject, blocks in self._SUBJECT_BLOCKS.items():
            for block in blocks:
                yield dict(subject=subject, block=block)

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        """Lazy reader over one block's ``ElectricalSeries``, 0.5-2.8 GB per file."""
        nwb_path = self._nwb_path(timeline)
        with h5py.File(nwb_path, "r") as nwb:
            series = nwb["acquisition/ElectricalSeries"]
            table = nwb["general/extracellular_ephys/electrodes"]
            # DynamicTableRegion: every per-channel column is indexed by rows
            rows = series["electrodes"][:]
            names = [f"G{eid}" for eid in table["id"][:][rows]]
            xyz = np.stack([table[axis][:][rows] for axis in "xyz"], axis=1)
            locations = [label.decode() for label in table["location"][:][rows]]
            # EC2 and GP31 record from the left 256-channel grid ("L256Grid")
            groups = [str(g.decode()) for g in table["group_name"][:][rows]]
            locations = [
                f"left {loc}" if group.startswith("L256Grid") and loc else loc
                for loc, group in zip(locations, groups)
            ]
            bad = table["bad"][:][rows]
            info = mne.create_info(
                ch_names=names,
                sfreq=float(series["starting_time"].attrs["rate"]),
                ch_types="ecog",
            )
            artifacts = nwb.get("intervals/invalid_times")
            onset = np.empty(0) if artifacts is None else artifacts["start_time"][:]
            offset = np.empty(0) if artifacts is None else artifacts["stop_time"][:]
        info["bads"] = [name for name, flag in zip(names, bad) if flag]
        raw = H5Raw(nwb_path, info, "acquisition/ElectricalSeries/data")
        raw.set_annotations(mne.Annotations(onset, offset - onset, "BAD_artifact"))
        located = np.isfinite(xyz).all(axis=1)
        if located.any():
            raw.set_montage(
                mne.channels.make_dig_montage(
                    ch_pos={
                        name: position * 1e-3  # mm -> m
                        for name, position in zip(
                            np.asarray(names)[located], xyz[located]
                        )
                    },
                    coord_frame="head",
                ),
                on_missing="ignore",
            )
        regions = anatomy.channel_regions(raw, None, labels=dict(zip(names, locations)))
        return anatomy.set_channel_regions(raw, regions)

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """One block's recording and the syllables spoken over it.

        Field provenance:
            Ieeg.start               # constant: 0.0 (one block == one timeline)
            Ieeg.filepath            # SpecialLoader -> _load_raw
            Ieeg.duration|frequency  # autoload: neuralset reads the Raw
            Syllable.start           # file: intervals/trials/start_time
            Syllable.duration        # file: stop_time - start_time
            Syllable.text            # file: intervals/trials/condition
            Syllable.cv_transition   # file: intervals/trials/cv_transition_time
            Syllable.spoken          # file: intervals/trials/speak
            Syllable.language        # constant: "en"
            Syllable.consonant|vowel # INFERRED: the condition spelling split on its
                                     #   two-letter vowel suffix or read from
                                     #   _OFF_DESIGN, both "" unless both halves are known
            Phoneme.start            # file: start_time / cv_transition_time
            Phoneme.duration         # file: the trial split at cv_transition_time
            Phoneme.text             # INFERRED: as Syllable.consonant|vowel
            Phoneme.spoken           # file: as Syllable.spoken
            Phoneme.language         # constant: "en"
        """
        nwb_path = self._nwb_path(timeline)
        with h5py.File(nwb_path, "r") as nwb:
            trials = nwb["intervals/trials"]
            condition = trials["condition"][:]
            spoken = trials["speak"][:].astype(bool)
            start, stop = trials["start_time"][:], trials["stop_time"][:]
            transition = trials["cv_transition_time"][:]
        syllable = np.array([label.decode() for label in condition])
        consonant, vowel = np.array(
            [
                _OFF_DESIGN.get(
                    label, (_CONSONANTS.get(label[:-2], ""), _VOWELS.get(label[-2:], ""))
                )
                for label in syllable
            ]
        ).T
        parsed = (consonant != "") & (vowel != "")
        consonant, vowel = np.where(parsed, consonant, ""), np.where(parsed, vowel, "")
        cued = syllable != ""

        neural = pd.DataFrame(
            [
                dict(
                    type="Ieeg",
                    start=0.0,
                    filepath=study.SpecialLoader(
                        method=self._load_raw, timeline=timeline
                    ).to_json(),
                )
            ]
        )
        syllables = pd.DataFrame(
            dict(
                type="Syllable",
                start=start[cued],
                duration=(stop - start)[cued],
                text=syllable[cued],
                language="en",
                consonant=consonant[cued],
                vowel=vowel[cued],
                cv_transition=transition[cued],
                spoken=spoken[cued],
            )
        )
        phonemes = pd.DataFrame(
            dict(
                type="Phoneme",
                start=np.concatenate([start[parsed], transition[parsed]]),
                duration=np.concatenate(
                    [(transition - start)[parsed], (stop - transition)[parsed]]
                ),
                text=np.concatenate([consonant[parsed], vowel[parsed]]),
                spoken=np.concatenate([spoken[parsed], spoken[parsed]]),
                language="en",
            )
        )
        return pd.concat([neural, syllables, phonemes]).reset_index(drop=True)
