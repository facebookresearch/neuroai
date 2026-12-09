# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import re
import typing as tp
from pathlib import Path

import mne
import mne_bids
import pandas as pd

from neuralfetch import download
from neuralset import utils as nutils
from neuralset.events import study

# BIDS recording -> (its .fdt under derivatives/fdt_files, basename its .set header expects);
# paired by size: nbchan * pnts * 4 bytes
_FDT_FILES: dict[str, tuple[str, str]] = {
    "sub-03/ses-03": ("sub03_sess-03/sub03_sess03.fdt", "sub3_sess3.fdt"),
    "sub-08/ses-03": ("sub08_sess-03/sub08_sess03.fdt", "sub8_sess3.fdt"),
    "sub-010/ses-01": ("sub10_sess-01/sub10_sess01.fdt", "sub10_sess1.fdt"),
    "sub-011/ses-01": ("sub11_sess-01/sub11_sess01.fdt", "sub11_sess1.fdt"),
    "sub-012/ses-01": ("sub12_sess-01/sub12_sess01.fdt", "sub12_sess1.fdt"),
    "sub-012/ses-02": ("sub12_sess-02/sub12_sess02.fdt", "sub12_sess2.fdt"),
    "sub-013/ses-01": ("sub13_sess-01/sub12_sess01.fdt", "sub13_sess1.fdt"),
    "sub-014/ses-01": ("sub14_sess-01/sub14_sess1.fdt", "sub14_sess1.fdt"),
    "sub-014/ses-02": ("sub14_sess-02/sub14_sess02.fdt", "sub14_sess2.fdt"),
    "sub-015/ses-01": ("sub15_sess-01/sub15_sess01.fdt", "sub15_sess1.fdt"),
    "sub-015/ses-02": ("sub15_sess-02/sub15_sess02.fdt", "sub15_sess2.fdt"),
    "sub-016/ses-01": ("sub16_sess-01/sub16_sess01.fdt", "sub16_sess1.fdt"),
    "sub-017/ses-01": ("sub17_sess-01/sub17_sess01.fdt", "sub17_sess1.fdt"),
    "sub-018/ses-01": ("sub18_sess-01/sub18_sess01.fdt", "sub18_sess1.fdt"),
    "sub-019/ses-01": ("sub19_sess-01/sub19_sess01.fdt", "sub19_sess1.fdt"),
}

# events.tsv trial_type core, e.g. "Perceptiona_flower_high_5", "Imagination_image_penguin_s"
_TRIAL_RE = re.compile(
    r"^(?P<phase>Perception|Imagination)_?(?P<submodality>audio_a|a|image|t)_"
    r"(?P<category>flower|guitar|penguin)_(?P<exemplar>\w+)$"
)
_NON_TRIALS = ("Impedance", "start_baseline", "end_baseline")
_SUBMODALITIES = {
    "a": "auditory",
    "audio_a": "auditory",
    "image": "pictorial",
    "t": "orthographic",
}
# perceived / imagined stimulus modality, from the trial_type marker; point events
_STIMULUS_CODES: dict[int, str] = {0: "visual", 1: "audio"}
_WORD_MODALITIES = {"perception": "read", "imagination": "imagined"}


class Wilson2023Eeg(study.Study):
    """EEG Semantic Imagination and Perception Dataset: EEG responses to
    perceived and imagined semantic concepts across three sensory modalities.

    Participants perceived and then imagined three semantic concepts (flower,
    guitar, penguin) presented as spoken words (auditory), written words
    (visual orthographic) or pictures (visual pictorial). Each perception trial
    is immediately followed by an imagination trial of the same stimulus.

    Experimental Design:
        - EEG recordings (124-channel + 4 EOG, 1024 Hz, ANT Neuro eego; 5%
          electrode system, CPz reference)
        - 12 participants: nine with one session, three with two (15 recordings)
        - One continuous ~80 min recording per session, up to ten blocks each
          cycling through the three modalities
        - Paradigm: perceive-then-imagine, blocked by modality
            * Auditory: 2 s spoken-word clips (normal / low / high voice), then
              a 1 s white-noise mask before imagination
            * Orthographic: written word; pictorial: varied picture of the concept
            * Stimulus language: English

    Data Format:
        - The raw EEGLAB ``.set`` headers ship under ``sub-*/ses-*/eeg`` while
          their ``.fdt`` binaries sit in ``derivatives/fdt_files`` under names
          matching neither the BIDS file nor the header (the ``sub13_sess-01``
          folder holds ``sub12_sess01.fdt``). ``_download`` places each binary
          next to its header under the expected name (``_FDT_FILES``), so the
          pair reads as shipped. The ICA-cleaned ``derivatives/preprocessed``
          product is not downloaded.

    Notes:
        - License is CC0 (``dataset_description.json``). The README states 13
          participants; 12 ship, matching the paper.
        - ``participants.tsv`` labels ``sub-10``..``sub-19`` while the BIDS
          folders are ``sub-010``..``sub-019``.
        - The ``.set`` channel locations are all zero; ``_load_raw`` applies the
          ``standard_1005`` template (every EEG label matches it).
        - ``Stimulus.code`` is the stimulus modality (``_STIMULUS_CODES``) for
          both perception and imagination trials; modality is blocked, so the
          codes do not alternate. Perception vs imagination (the paper's
          validation contrast) strictly alternates and is carried in ``phase``.
        - ``stimuli/`` cannot be mapped onto trials (no guitar recordings, an
          unused ``hammer`` folder, two recordings per word against voice ids up
          to 22, pictorial ``_s``/``_c``/``_m`` variants matching no file), so no
          ``Audio`` / ``Image`` events are emitted. Written-word trials also emit
          a ``Word`` whose text is the concept itself.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    bibtex: tp.ClassVar[str] = """
    @article{wilson2023eeg,
        title={EEG-based BCI Dataset of Semantic Concepts for Imagination and Perception Tasks},
        author={Wilson, Holly and Golbabaee, Mohammad and Proulx, Michael J. and Charles, Stephen and O'Neill, Eamonn},
        journal={Scientific Data},
        volume={10},
        number={1},
        pages={386},
        year={2023},
        doi={10.1038/s41597-023-02287-9}
    }

    @misc{wilson2023data,
        author={Wilson, Holly and Golbabaee, Mohammad and Proulx, Michael and O'Neill, Eamonn},
        title={EEG Semantic Imagination and Perception Dataset},
        year={2023},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds004306.v1.0.2}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds004306"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "EEG recordings from 12 participants perceiving and imagining semantic "
        "concepts across auditory, orthographic, and pictorial modalities."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("boto3",)
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=15,
        num_subjects=12,
        num_events_in_query=1201,
        event_types_in_query={"Eeg", "Stimulus", "Word"},
        data_shape=(124, 4958828),
        frequency=1024.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        download.S3(
            study="ds004306",
            bucket="openneuro.org",
            prefix="ds004306/",
            exclude=["derivatives", ".datalad"],
            dset_dir=self.path,
        ).download(overwrite=overwrite)
        download.S3(
            study="ds004306-fdt",
            bucket="openneuro.org",
            files_with_destinations=[
                (f"ds004306/derivatives/fdt_files/{fdt}", f"{rec}/eeg/{expected}")
                for rec, (fdt, expected) in _FDT_FILES.items()
            ],
            dset_dir=self.path,
        ).download(overwrite=overwrite)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for bp in mne_bids.find_matching_paths(
            root=self.path / "download",
            datatypes="eeg",
            suffixes="eeg",
            extensions=".set",
            ignore_json=True,
            ignore_nosub=True,
        ):
            yield {
                "subject": str(bp.subject),
                "session": bp.session,
                "task": bp.task,
                "run": bp.run,
                "acquisition": bp.acquisition,
                "file_split": bp.split,  # "split" is the train/test split
                "extension": bp.extension,
            }

    def _bids_path(self, timeline: dict[str, tp.Any]) -> mne_bids.BIDSPath:
        return mne_bids.BIDSPath(
            subject=timeline["subject"],
            session=timeline["session"],
            task=timeline["task"],
            run=timeline["run"],
            acquisition=timeline["acquisition"],
            split=timeline["file_split"],
            root=self.path / "download",
            datatype="eeg",
            suffix="eeg",
            extension=timeline["extension"],
            check=False,
        )

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        with nutils.ignore_all():
            raw = mne_bids.read_raw_bids(self._bids_path(timeline), verbose="ERROR")
        raw.set_montage("standard_1005", match_case=False)
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """One Eeg row, then the perception and imagination trials coded by
        stimulus modality, plus a Word per written-word trial.

        Field provenance:
            Eeg.start              # constant: 0.0
            Eeg.filepath           # SpecialLoader -> _load_raw (read_raw_bids +
                                   #   standard_1005)
            Eeg.duration|frequency # autoload: neuralset reads the .set
            Stimulus.start         # file: events.tsv `onset` (= `sample` / 1024)
            Stimulus.code          # INFERRED: _STIMULUS_CODES from the trial_type
                                   #   modality marker (`a` / `audio_a` -> audio,
                                   #   `image` / `t` -> visual); unknown markers raise
            Stimulus.description   # INFERRED: _STIMULUS_CODES[code]
            Stimulus.modality      # INFERRED: same as description
            Stimulus.phase         # file: trial_type prefix (perception / imagination)
            Stimulus.submodality   # INFERRED: auditory / orthographic / pictorial
            Stimulus.category      # file: trial_type concept (flower / guitar / penguin)
            Stimulus.exemplar      # file: trial_type suffix after the concept (voice
                                   #   pitch + id, picture complexity, or rendering id)
            Stimulus.trial_type    # file: trial_type without the index / LSL-stream affixes
            Stimulus.value         # file: events.tsv `value` (trigger code)
            Word.start             # file: same onset as the written-word Stimulus
            Word.text              # file: trial_type concept (the word shown)
            Word.language          # paper: English stimuli
            Word.modality          # INFERRED: phase (perception -> read,
                                   #   imagination -> imagined)
            Word.<other columns>   # same as the written-word Stimulus
        """
        eeg = dict(
            type="Eeg",
            start=0.0,
            filepath=study.SpecialLoader(
                method=self._load_raw, timeline=timeline
            ).to_json(),
        )
        bp = self._bids_path(timeline)
        events_path = bp.copy().update(suffix="events", extension=".tsv").fpath
        trials = self._parse_bids_events(events_path)
        return pd.concat([pd.DataFrame([eeg]), trials], ignore_index=True)

    def _parse_bids_events(self, events_path: Path) -> pd.DataFrame:
        """Stimulus and Word rows of one ``_events.tsv``."""
        events = nutils.read_bids_events(events_path)
        events = events.rename(columns={"onset": "start", "trial_type": "description"})
        events["type"] = "Stimulus"
        # "0, Perceptiona_flower_high_5###my_stream_name" -> "Perceptiona_flower_high_5"
        label = events["description"].str.split("###").str[0].str.split(", ").str[-1]
        label = label.str.strip()
        trials = label.str.extract(_TRIAL_RE)
        is_trial = trials["phase"].notna()
        unknown = set(label[~is_trial & ~label.isin(_NON_TRIALS)])
        assert not unknown, f"unrecognized trial_type in {events_path}: {unknown}"

        events = pd.concat([events, trials], axis=1)[is_trial]
        events["phase"] = events["phase"].str.lower()
        events["submodality"] = events["submodality"].map(_SUBMODALITIES)
        events["code"] = (events["submodality"] == "auditory").astype(int)
        events["description"] = events["code"].map(_STIMULUS_CODES)
        events["modality"] = events["description"]
        events["trial_type"] = label[is_trial]

        words = events[events["submodality"] == "orthographic"].copy()
        words["type"] = "Word"
        words["text"] = words["category"]
        words["language"] = "english"
        words["modality"] = words["phase"].map(_WORD_MODALITIES)
        return pd.concat([events, words], ignore_index=True)
