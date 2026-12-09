# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import typing as tp
import zipfile
from pathlib import Path

import mne
import nibabel as nib
import numpy as np
import pandas as pd
import scipy.io
from tqdm import tqdm

from neuralfetch import download
from neuralfetch.utils import anatomy, dkt_crosswalk
from neuralset.events import study

logger = logging.getLogger(__name__)

_STACKS_URL = "https://stacks.stanford.edu/file/druid:zk881ps0522"
# file: README "scale factor: 1 amplifier unit = .0298 microvolts"
_UNIT_TO_VOLT = 0.0298e-6
# INFERRED: the LOC package's "standard MNI atlas brain" (paper, Methods), as shipped in ctmr.zip
_ATLAS_T1 = "ctmr/spm12/canonical/avg152T1.nii"
_FEEDBACK_LOCS = {"al": 40, "fp": 40, "hh": 48, "jc": 48}
_FACES = ("faces_basic", "faces_noise")
# the authors' per-channel anatomical codes (README; fhpred_master.m area_lbls), with
# the ones naming a DKT parcel or two: rolandic codes of fingerflex elec_regions /
# fixation_PAC el_codes (lobe-level 6-9, 0 undetermined, 2, 5 left out) and the gyri
# of faces_* elcode (20 non-included)
_ROLANDIC_CODES = {1: "dorsal m1", 3: "dorsal s1", 4: "ventral sensorimotor"}
_FACES_CODES = {
    1: "temporal pole",
    2: "parahippocampal gyrus",
    3: "inferior temporal gyrus",
    4: "middle temporal gyrus",
    5: "fusiform gyrus",
    6: "lingual gyrus",
    7: "inferior occipital gyrus",
    8: "cuneus",
    9: "post-ventral cingulate gyrus",
    10: "middle occipital gyrus",
    11: "occipital pole",
    12: "precuneus",
    13: "superior occipital gyrus",
    14: "post-dorsal cingulate gyrus",
}

# experiment -> task -> participant codes; byte-identical copies omitted (class Notes)
_RECORDINGS: dict[str, dict[str, tuple[str, ...]]] = {
    "faces_basic": {
        "faceshouses": (
            "aa",
            "ap",
            "ca",
            "de",
            "fp",
            "ha",
            "ja",
            "jm",
            "jt",
            "mv",
            "rn",
            "rr",
            "wc",
            "zt",
        ),
    },
    "faces_noise": {"fhnoisy": ("ap", "ca", "ha", "ja", "mv", "wc", "zt")},
    "fingerflex": {
        "fingerflex": ("bp", "cc", "ht", "jc", "jp", "mv", "wc", "wm", "zt"),
    },
    "fixation_PAC": {
        "base": ("bp", "cc", "hl", "jc", "jm", "jp", "ug", "wc", "wm", "zt"),
    },
    "fixation_highfreq": {"10kbase": ("s1", "s2", "s3", "s4")},
    "fixation_pwrlaw": {
        "base": (
            "al",
            "ca",
            "cc",
            "de",
            "fp",
            "gc",
            "gf",
            "gw",
            "hh",
            "jm",
            "jp",
            "mv",
            "rh",
            "rr",
            "ug",
            "wc",
            "wm",
            "zt",
        ),
    },
    "gestures": {
        "base": ("bp", "ca", "cc", "de", "wm"),
        "fingerflex": ("bp", "ca", "wm"),
        "freeform": ("bp", "ca", "cc", "de", "wm"),
        "pinch": ("bp", "ca", "cc", "wm"),
        "rh_lh": ("bp",),
        "mot_TH": ("ca",),
        "thumbfore": ("cc", "wm"),
        "glovefingersgrasp": ("de",),
    },
    "imagery_basic": {
        "mot_t_h": ("bp", "fp", "hh", "jm", "rh", "rr"),
        "im_t_h": ("bp", "fp", "hh", "jc", "jm", "rh", "rr"),
    },
    "imagery_feedback": {
        "mot_ih_shrug": ("al",),
        "im_ih_shrug": ("al",),
        "fb_shrug": ("al",),
        "mot_t_h": ("fp",),
        "im_t_h": ("fp",),
        "fbLR_hand": ("fp",),
        "fbUD_tongue": ("fp",),
        "mot_t": ("hh",),
        "im_t": ("hh",),
        "fb_tongue": ("hh",),
        "mot_l_mov": ("jc",),
        "fb_mov": ("jc",),
    },
    "joystick_track": {"joystick": ("fp", "gf", "rh", "rr")},
    "memory_nback": {"nback": ("al", "ca", "cc", "ug")},
    "motor_basic": {
        "mot_t_h": (
            "bp",
            "ca",
            "cc",
            "de",
            "fp",
            "gc",
            "gf",
            "hh",
            "hl",
            "jc",
            "jf",
            "jm",
            "jp",
            "jt",
            "rh",
            "rr",
            "ug",
            "wc",
            "zt",
        ),
    },
    "mouse_track": {"mouse": ("fp", "gf", "rh", "rr")},
    "speech_basic": {
        "verbs": ("bp", "hl", "in", "zt"),
        "nouns": ("ww", "zt"),
    },
    "speech_lists": {
        "base": ("jc", "wc"),
        **{
            f"{kind}_L{lst}_R{run}": ("jc", "wc", "ww")
            for kind in ("nouns", "verbs")
            for lst in (1, 2)
            for run in (1, 2, 3)
        },
    },
    "visual_search": {"vissearch": ("jm", "jt", "rn", "rr", "wc")},
}
_SUBJECT_FOLDERS = frozenset(
    {
        "faces_basic",
        "faces_noise",
        "fingerflex",
        "fixation_PAC",
        "gestures",
        "imagery_feedback",
        "speech_lists",
        "visual_search",
    }
)
_BEHAVIOUR_VARS = (
    "flex",
    "dg",
    "response",
    "key",
    "Cursor",
    "CursorPosX",
    "CursorPosY",
    "TargetPosX",
    "TargetPosY",
)

# Kinematics measurement -> the misc channels it reads, one alternative per device
_KINEMATICS: dict[str, tuple[tuple[str, ...], ...]] = {
    "finger_flexion": (
        tuple(f"flex{i}" for i in range(1, 6)),
        tuple(f"dg{i}" for i in range(1, 6)),
    ),
    "cursor": (("CursorPosX", "CursorPosY"),),
    "target": (("TargetPosX", "TargetPosY"),),
}

_FINGERS = {1: "thumb", 2: "index", 3: "middle", 4: "ring", 5: "little"}
# file: BCI2000 cue table, gestures/bp_rh_lh.mat stimtext[code - 1]
_MOVEMENTS = {
    11: "tongue",
    12: "hand",
    13: "shoulder",
    15: "move",
    16: "leg",
    19: "shrug",
}
_GESTURES: dict[str, dict[int, str]] = {
    "base": {1: "fixation"},
    "fingerflex": _FINGERS,
    "thumbfore": {1: "thumb", 2: "index"},
    "pinch": {1: "pinch"},
    "freeform": {1: "free_gesture"},
    "rh_lh": {5: "right_fist", 6: "left_fist", 7: "both_fists"},
    "mot_TH": {1: "tongue", 2: "hand"},
    "glovefingersgrasp": {**_FINGERS, 6: "pinch", 7: "fist", 8: "pinch", 9: "fist"},
}
_ARROWS = ("arrow_right", "arrow_left", "arrow_down", "arrow_up")
_CONDITIONS = (
    "fixation",
    "tracking",
    "house",
    "face",
    *_FINGERS.values(),
    "pinch",
    "fist",
    "free_gesture",
    "right_fist",
    "left_fist",
    "both_fists",
    *_MOVEMENTS.values(),
    "target_a",
    "target_b",
    "nback_nontarget",
    "nback_target",
    "read_noun",
    "generate_verb",
    *_ARROWS,
)
_CODES = {name: i for i, name in enumerate(_CONDITIONS, start=1)}


def _load_var(path: Path, var: str) -> np.ndarray:
    return np.asarray(
        scipy.io.loadmat(path, squeeze_me=True, variable_names=[var])[var], float
    )


def _n_channels(path: Path) -> int:
    shapes = {name: shape for name, shape, _ in scipy.io.whosmat(path)}
    return shapes["signal" if "signal" in shapes else "data"][1]


def _blocks(codes: np.ndarray, sfreq: float) -> list[tuple[int, float, float]]:
    """Runs of constant non-zero value, as ``(value, start_s, duration_s)``."""
    codes = np.asarray(codes).astype(np.int64).ravel()
    edges = np.flatnonzero(np.diff(codes)) + 1
    starts = np.concatenate([[0], edges])
    stops = np.concatenate([edges, [codes.size]])
    return [
        (int(codes[a]), a / sfreq, (b - a) / sfreq)
        for a, b in zip(starts, stops)
        if codes[a] != 0
    ]


def _labelled(
    codes: np.ndarray, sfreq: float, labels: dict[int, str], path: Path
) -> list[dict[str, tp.Any]]:
    rows = []
    for value, start, duration in _blocks(codes, sfreq):
        if value not in labels:
            raise ValueError(
                f"{path}: cue value {value} at {start:.2f}s not in {sorted(labels)}"
            )
        rows.append(dict(start=start, duration=duration, description=labels[value]))
    return rows


def _mat_events(
    experiment: str,
    task: str,
    mat: dict[str, tp.Any],
    sfreq: float,
    n_times: int,
    path: Path,
    word_lists: dict[str, np.ndarray],
) -> list[dict[str, tp.Any]]:
    """Stimulus (and Word) rows recovered from the cue vectors of one recording."""
    whole_run = [dict(start=0.0, duration=n_times / sfreq)]
    if experiment.startswith("fixation") or (task == "base" and "stim" not in mat):
        rows: list[dict[str, tp.Any]] = [{**whole_run[0], "description": "fixation"}]
    elif experiment in ("joystick_track", "mouse_track"):
        rows = [{**whole_run[0], "description": "tracking"}]
    elif experiment == "faces_basic":
        # file: 1-50 house, 51-100 face, 101 ISI
        rows = [
            dict(
                start=start,
                duration=duration,
                description="house" if value <= 50 else "face",
                image_index=value,
            )
            for value, start, duration in _blocks(mat["stim"], sfreq)
            if value != 101
        ]
    elif experiment == "faces_noise":
        rows = [
            dict(
                start=start,
                duration=duration,
                description={1: "house", 2: "face"}[int(mat["tr_fh"][trial - 1])],
                trial_index=trial,
                noise_level=int(mat["tr_coh"][trial - 1]),
            )
            for trial, start, duration in _blocks(mat["stim"], sfreq)
        ]
    elif experiment == "fingerflex":
        rows = _labelled(mat["cue"], sfreq, _FINGERS, path)
    elif experiment == "gestures":
        rows = _labelled(mat["stim"], sfreq, _GESTURES[task], path)
    elif experiment in ("imagery_basic", "motor_basic"):
        rows = _labelled(mat["stim"], sfreq, _MOVEMENTS, path)
    elif experiment == "imagery_feedback" and "StimulusCode" in mat:
        rows = _labelled(mat["StimulusCode"], sfreq, _MOVEMENTS, path)
    elif experiment == "imagery_feedback":
        result = np.asarray(mat["Result"]).ravel()
        rows = []
        for value, start, duration in _blocks(mat["TargetCode"], sfreq):
            a = round(start * sfreq)
            hit = int(result[a : a + round(duration * sfreq)].max())
            rows.append(
                dict(
                    start=start,
                    duration=duration,
                    description={1: "target_a", 2: "target_b"}[value],
                    correct=hit == value,
                )
            )
    elif experiment == "memory_nback":
        target = np.asarray(mat["target"]).ravel()
        nback = np.asarray(mat["task"]).astype(np.int64).ravel()
        rows = [
            dict(start=start, duration=duration, description="fixation")
            for _, start, duration in _blocks(nback == -1, sfreq)
        ]
        for value, start, duration in _blocks(mat["stim"], sfreq):
            a = round(start * sfreq)
            rows.append(
                dict(
                    start=start,
                    duration=duration,
                    description={1: "nback_nontarget", 2: "nback_target"}[int(target[a])],
                    image_index=value,
                    nback=int(nback[a]),
                )
            )
    elif experiment == "speech_basic":
        label = "read_noun" if task == "nouns" else "generate_verb"
        rows = _labelled(mat["cues"], sfreq, {1: label}, path)
    elif experiment == "speech_lists":
        kind, lst, _ = task.split("_")
        words = word_lists[lst]
        rows = []
        for value, start, duration in _blocks(mat["stim"], sfreq):
            timing = dict(start=start, duration=duration, word_index=value)
            rows.append(
                {
                    **timing,
                    "description": "read_noun" if kind == "nouns" else "generate_verb",
                }
            )
            # file: cue shows the noun in both tasks; the spoken reply is not recorded
            rows.append(
                {
                    **timing,
                    "type": "Word",
                    "text": str(words[value - 1]),
                    "language": "en",
                    "modality": "read",
                }
            )
    elif experiment == "visual_search":
        # file: 1-10 right, 11-20 left, 21-30 down, 31-40 up, 41 ISI
        rows = [
            dict(
                start=start,
                duration=duration,
                description=_ARROWS[(value - 1) // 10],
                stimulus_index=value,
            )
            for value, start, duration in _blocks(mat["stim"], sfreq)
            if value != 41
        ]
    else:
        raise ValueError(f"No event recovery for experiment {experiment!r}")
    for row in rows:
        if row.setdefault("type", "Stimulus") == "Stimulus":
            row["code"] = _CODES[row["description"]]
    return rows


class Miller2019Library(study.Study):
    """ECoG library: 16 behavioral experiments with electrocorticography in
    participants with epilepsy (Miller 2019).

    Subdural ECoG (platinum grids/strips) from 34 participants with intractable epilepsy,
    recorded during clinical seizure localization at Harborview Hospital (Seattle).
    Participants share a two-letter code across experiments (e.g. ``wc`` is in 8).

    Experimental Design:
        - ECoG (Ad-Tech, 4 mm pads, 2.3 mm exposed, 1 cm spacing), 7-86 channels per
          recording, Synamps2 amplifiers via BCI2000
        - 1000 Hz (``fixation_highfreq``: 10 kHz), 1-pole instrument band-pass 0.15-200 Hz
        - 1 timeline per recording file, keyed by ``(subject, experiment, task)``
        - Paradigms (``experiment`` column):
            * ``faces_basic`` / ``faces_noise``: house/face pictures, 400 ms each;
              ``faces_noise`` adds 0-100% phase noise (``noise_level``), key press on face
            * ``fingerflex`` / ``gestures``: cued finger flexions, pinch, fist, free
              gestures; dataglove as misc channels
            * ``motor_basic`` / ``imagery_basic`` / ``imagery_feedback``: cued tongue,
              hand, shoulder, leg movement or kinaesthetic imagery; imagery-driven 1D
              cursor feedback (``target_a/b``, ``correct``)
            * ``joystick_track`` / ``mouse_track``: continuous 2D target tracking;
              cursor and target positions as misc channels
            * ``memory_nback``: 0/1/2-back on 40 house pictures (``nback``)
            * ``speech_basic`` / ``speech_lists``: noun reading and verb generation to
              written nouns; ``speech_lists`` adds ``Word`` rows from two 40-noun lists
            * Stimulus language: English (``speech_basic`` / ``speech_lists``)
            * ``visual_search``: arrow-direction search array, 2 s on / 2 s off
            * ``fixation_*``: eyes-open fixation rest

    Data Format:
        - Each ``.mat`` converted to FIF (ECoG in volts, behavior as raw-unit ``misc``),
          events recovered from the per-sample cue vectors into an ``_events.tsv``
        - ``Stimulus.code``: library-wide condition index, ``description`` its name
        - ``Kinematics``: one recording-long event, dataglove (``finger_flexion``: thumb
          to little) or 2D tracking (``cursor``, ``target``: x, y in BCI2000 screen units)
        - ECoG positions in MNI152NLin2009aSym (``mni_tal``): LOC atlas coordinates
          warped from SPM ``avg152T1``, ``faces_*`` from each participant's ``_mri.nii``;
          other recordings reuse the participant's atlas layout of equal channel count
        - ``fingerflex`` ht and ``visual_search`` rn (no atlas layout): rendered-brain
          ``locs`` as an unregistered ``head`` montage
        - ``faces_*`` ``xslocs`` rows at (0, 0, 0) mark unlocalized contacts: no
          position
        - Regions (saved in the FIF, positioned or not): the authors' per-channel
          anatomical code where it names a DKT parcel or two (fingerflex
          ``elec_regions`` / fixation_PAC ``el_codes`` dorsal M1, dorsal S1, ventral
          sensorimotor; faces ``elcode`` gyri), crosswalked by
          ``dkt_crosswalk.STUDY_DKT``, else the fsaverage ``aparc+aseg`` parcel
          nearest the MNI position. The FIF round trip reads
          the montage back in the ``head`` frame, positions unchanged.

    Notes:
        - 35 participant codes: the paper's 34 plus ``gw`` (``fixation_pwrlaw`` only,
          absent from the paper's patient table).
        - Byte-identical copies yielded once: ``faces_noise/*_faceshouses``,
          ``imagery_basic/jc_mot_t_h``, ``fixation_pwrlaw`` h0/jc (= ``fixation_PAC``
          hl/jc), ``speech_basic`` jc, wc and ``ww_verbs`` (= ``speech_lists`` runs).
        - Channel-subset variants of one session remain separate timelines (e.g.
          ``fixation_pwrlaw`` vs ``fixation_PAC``, ``speech_basic/ww_nouns``).
        - The shared 0.0298 uV scale factor is applied everywhere, including
          ``faces_basic`` aa/ha (~250x larger than every other recording) and
          ``fixation_highfreq`` (no unit in its README).
        - Referencing: scalp/mastoid, except ``visual_search`` (common average, occipital
          channels only). Bad channels are kept in ``gestures``, ``imagery_basic`` and
          ``imagery_feedback``.
        - ``gestures/*_rh_lh`` cue values are 5/6/7 (right/left/both fists), not the
          README's 1/2/3; ``stimtext`` confirms 5/6/7.
        - Reused atlas layouts assume the same channel order across experiments; other
          rendered-brain ``locs`` are ignored (several are native-space meshes, no MRI).
        - 40 of 189 recordings carry no positions, including all of ``fixation_highfreq``.
        - The ``BCI_Competion4_dataset4`` archive (``fingerflex`` re-release with held-out
          labels) and the analysis-code zips are not downloaded.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("ECoG library", "Miller ECoG library")

    bibtex: tp.ClassVar[str] = """
    @article{miller2019library,
        title={A library of human electrocorticographic data and analyses},
        author={Miller, Kai J.},
        journal={Nature Human Behaviour},
        volume={3},
        number={11},
        pages={1225--1235},
        year={2019},
        doi={10.1038/s41562-019-0678-3}
    }

    @misc{miller2016library_data,
        title={A library of human electrocorticographic data and analyses},
        author={Miller, Kai J.},
        year={2016},
        publisher={Stanford Digital Repository},
        url={https://purl.stanford.edu/zk881ps0522}
    }
    """
    url: tp.ClassVar[str] = "https://searchworks.stanford.edu/view/zk881ps0522"
    licence: tp.ClassVar[str] = "CC-BY-SA-4.0"
    description: tp.ClassVar[str] = (
        "ECoG from 34 participants with epilepsy across 16 experiments: "
        "face/house viewing, finger and gesture movements, motor imagery and "
        "feedback, cursor tracking, n-back memory, noun reading and verb "
        "generation, visual search and fixation rest."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("dipy", "nilearn")
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=189,
        num_subjects=35,
        num_events_in_query=301,  # faces_basic aa: 300 stimuli and the ECoG
        event_types_in_query={"Ieeg", "Stimulus"},
        data_shape=(46, 271400),
        frequency=1000.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        root = self.path / "download"
        for experiment in _RECORDINGS:
            if (root / experiment).exists() and not overwrite:
                continue
            archive = root / f"{experiment}.zip"
            download.download_file(f"{_STACKS_URL}/{experiment}.zip", archive)
            download.extract_zip(archive, root)
        atlas_t1 = root / _ATLAS_T1
        if not atlas_t1.exists() or overwrite:
            archive = root / "ctmr.zip"
            download.download_file(f"{_STACKS_URL}/ctmr.zip", archive)
            atlas_t1.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive) as zf:
                atlas_t1.write_bytes(zf.read(_ATLAS_T1))
            archive.unlink()
        anatomy.download_fsaverage_parcellation(self.path, overwrite=overwrite)
        self._prepare(overwrite)

    def _prepare(self, overwrite: bool = False) -> None:
        prepare = self.path / "prepare"
        if overwrite:
            (prepare / "success.txt").unlink(missing_ok=True)
            for timeline in self.iter_timelines():
                self._prepared_paths(timeline)[1].unlink(missing_ok=True)
        if (prepare / "success.txt").exists():
            return
        timelines = [
            timeline
            for timeline in self.iter_timelines()
            if not self._prepared_paths(timeline)[1].exists()
        ]
        lists_dir = self.path / "download" / "speech_lists"
        word_lists = {
            f"L{i}": scipy.io.loadmat(lists_dir / f"list{i}.mat", squeeze_me=True)[
                f"list{i}"
            ]
            for i in (1, 2)
        }
        positions = self._positions({self._key(timeline) for timeline in timelines})
        for timeline in tqdm(timelines, desc="mat -> fif"):
            fif, tsv = self._prepared_paths(timeline)
            fif.parent.mkdir(parents=True, exist_ok=True)
            raw, events = self._convert(timeline, word_lists)
            ecog = raw.copy().pick("ecog").ch_names
            if self._key(timeline) in positions:
                xyz, frame = positions[self._key(timeline)]
                montage = mne.channels.make_dig_montage(
                    ch_pos=dict(zip(ecog, xyz * 1e-3)),  # mm -> m
                    coord_frame=frame,
                )
                raw.set_montage(montage, on_missing="ignore", verbose=False)
            regions = anatomy.channel_regions(
                raw,
                anatomy.fsaverage_parcellation(self.path),
                labels=self._region_labels(timeline, ecog),
                candidates=dkt_crosswalk.STUDY_DKT["Miller2019Library"],
            )
            anatomy.set_channel_regions(raw, regions)
            raw.save(fif, fmt="single", overwrite=True)
            # TSV last and atomic: marks the timeline done
            partial = tsv.with_name(tsv.name + ".partial")
            pd.DataFrame(events).to_csv(partial, sep="\t", index=False)
            partial.replace(tsv)
        (prepare / "success.txt").write_text("done", encoding="utf8")

    def _region_labels(
        self, timeline: dict[str, tp.Any], ecog: list[str]
    ) -> dict[str, str]:
        """Each ECoG channel's anatomical code, as a ``STUDY_DKT`` label, where it
        names a parcel (``_ROLANDIC_CODES``, ``_FACES_CODES``)."""
        experiment, subject, _ = self._key(timeline)
        if experiment in ("fingerflex", "fixation_PAC"):
            var = "elec_regions" if experiment == "fingerflex" else "el_codes"
            codes = _load_var(self._mat_path(timeline), var)
            codes, table = (codes if codes.ndim == 1 else codes[:, 1]), _ROLANDIC_CODES
        elif experiment in _FACES:
            locs = self.path / "download" / experiment / "locs" / f"{subject}_xslocs.mat"
            codes, table = _load_var(locs, "elcode"), _FACES_CODES
        else:
            return {}
        if len(codes) != len(ecog):
            raise ValueError(f"{timeline}: {len(codes)} codes for {len(ecog)} channels")
        return {ch: table[int(c)] for ch, c in zip(ecog, codes) if int(c) in table}

    @staticmethod
    def _key(timeline: dict[str, tp.Any]) -> tuple[str, str, str]:
        return timeline["experiment"], timeline["subject"], timeline["task"]

    def _atlas_source(self, timeline: dict[str, tp.Any]) -> tuple[Path, str] | None:
        """LOC atlas coordinates shipped for this recording, as ``(file, variable)``."""
        experiment, subject = timeline["experiment"], timeline["subject"]
        locs = self.path / "download" / experiment / "locs"
        if experiment in ("motor_basic", "imagery_basic", "memory_nback"):
            return locs / f"{subject}_electrodes.mat", "electrodes"
        if experiment == "imagery_feedback":
            return locs / f"{subject}_locs_{_FEEDBACK_LOCS[subject]}.mat", "electrodes"
        if experiment in ("joystick_track", "mouse_track"):
            return self._mat_path(timeline), "electrodes"
        if experiment == "fixation_pwrlaw":
            return self._mat_path(timeline), "locs"
        if experiment == "gestures" and subject in ("bp", "ca", "de"):
            return locs / f"{subject}_locs.mat", "locs"
        return None

    def _positions(
        self, pending: set[tuple[str, str, str]]
    ) -> dict[tuple[str, str, str], tuple[np.ndarray, str]]:
        """``(xyz_mm, coord_frame)`` per ``pending`` recording, where recoverable."""
        root = self.path / "download"
        atlas_reg = None
        if any(key[0] not in _FACES for key in pending):
            atlas_reg = anatomy.register_head_to_mni152(
                nib.Nifti1Image.from_filename(root / _ATLAS_T1)
            )
        positions: dict[tuple[str, str, str], np.ndarray] = {}
        rendered: dict[tuple[str, str, str], np.ndarray] = {}
        atlas: dict[str, list[np.ndarray]] = {}
        timelines = list(self.iter_timelines())
        for timeline in tqdm(timelines, desc="positions -> MNI152"):
            experiment, subject, _ = key = self._key(timeline)
            if experiment in _FACES:
                if key not in pending:
                    continue
                folder = root / experiment
                mri = folder / "brains" / subject / f"{subject}_mri.nii"
                # file: scanner-RAS mm of {subject}_mri.nii
                xyz = _load_var(folder / "locs" / f"{subject}_xslocs.mat", "locs")
                placed = xyz.any(axis=1)  # (0, 0, 0): contact not localized
                positions[key] = np.full_like(xyz, np.nan)
                positions[key][placed] = anatomy.scanner_ras_to_mni152(
                    xyz[placed],
                    *anatomy.register_head_to_mni152(nib.Nifti1Image.from_filename(mri)),
                )
                continue
            source = self._atlas_source(timeline)
            if source is not None and atlas_reg is not None:
                xyz = anatomy.scanner_ras_to_mni152(_load_var(*source), *atlas_reg)
                positions[key] = xyz
                atlas.setdefault(subject, []).append(xyz)
        for timeline in timelines:
            key = self._key(timeline)
            if key in positions or key not in pending:
                continue
            path = self._mat_path(timeline)
            n_channels = _n_channels(path)
            matches: list[np.ndarray] = []
            for xyz in atlas.get(timeline["subject"], []):
                if len(xyz) == n_channels and not any(
                    np.allclose(xyz, m) for m in matches
                ):
                    matches.append(xyz)
            if len(matches) > 1:
                raise ValueError(
                    f"{path}: {len(matches)} distinct {n_channels}-channel atlas "
                    f"layouts for {timeline['subject']!r}; expected at most one to "
                    f"reuse"
                )
            if matches:
                positions[key] = matches[0]
            elif timeline["subject"] not in atlas and "locs" in {
                name for name, *_ in scipy.io.whosmat(path)
            }:
                rendered[key] = _load_var(path, "locs")
        for key, xyz in (positions | rendered).items():
            path = self._mat_path(dict(zip(("experiment", "subject", "task"), key)))
            if len(xyz) != _n_channels(path):
                raise ValueError(
                    f"{path}: {len(xyz)} positions for {_n_channels(path)} ECoG channels"
                )
        return {k: (xyz, "mni_tal") for k, xyz in positions.items()} | {
            k: (xyz, "head") for k, xyz in rendered.items()
        }

    def _mat_path(self, timeline: dict[str, tp.Any]) -> Path:
        experiment, subject = timeline["experiment"], timeline["subject"]
        folder = self.path / "download" / experiment / "data"
        if experiment in _SUBJECT_FOLDERS:
            folder = folder / subject
        return folder / f"{subject}_{timeline['task']}.mat"

    def _prepared_paths(self, timeline: dict[str, tp.Any]) -> tuple[Path, Path]:
        stem = (
            self.path
            / "prepare"
            / timeline["experiment"]
            / f"{timeline['subject']}_{timeline['task']}"
        )
        return stem.with_name(stem.name + "_ieeg.fif"), stem.with_name(
            stem.name + "_events.tsv"
        )

    def _convert(
        self, timeline: dict[str, tp.Any], word_lists: dict[str, np.ndarray]
    ) -> tuple[mne.io.RawArray, list[dict[str, tp.Any]]]:
        path = self._mat_path(timeline)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; re-run _download(overwrite=True)")
        mat = scipy.io.loadmat(path, squeeze_me=True)
        experiment = timeline["experiment"]
        sfreq = 10_000.0 if experiment == "fixation_highfreq" else 1000.0
        if "srate" in mat and float(mat["srate"]) != sfreq:
            raise ValueError(f"{path}: srate={mat['srate']}, expected {sfreq}")
        ecog = np.asarray(mat["signal" if "signal" in mat else "data"], dtype=float)
        n_times = ecog.shape[0]
        names = [f"ECoG{i + 1}" for i in range(ecog.shape[1])]
        columns = [ecog.T * _UNIT_TO_VOLT]
        types = ["ecog"] * len(names)
        for var in _BEHAVIOUR_VARS:
            if var not in mat:
                continue
            trace = np.asarray(mat[var], dtype=float).reshape(n_times, -1)
            if trace.shape[1] == 1:
                names.append(var)
            else:
                names.extend(f"{var}{i + 1}" for i in range(trace.shape[1]))
            columns.append(trace.T)
            types.extend(["misc"] * trace.shape[1])
        info = mne.create_info(names, sfreq, types)
        raw = mne.io.RawArray(np.concatenate(columns), info, verbose=False)
        events = _mat_events(
            experiment, timeline["task"], mat, sfreq, n_times, path, word_lists
        )
        return raw, events

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for experiment, tasks in _RECORDINGS.items():
            for task, subjects in tasks.items():
                for subject in subjects:
                    yield dict(subject=subject, experiment=experiment, task=task)

    @staticmethod
    def _kinematic_channels(ch_names: list[str]) -> dict[str, list[str]]:
        """Misc channels of each ``_KINEMATICS`` measurement the recording carries."""
        present = set(ch_names)
        return {
            measurement: list(channels)
            for measurement, options in _KINEMATICS.items()
            for channels in options
            if present.issuperset(channels)
        }

    def _load_kinematics(self, timeline: dict[str, tp.Any]) -> dict[str, np.ndarray]:
        raw = mne.io.read_raw_fif(self._prepared_paths(timeline)[0], verbose=False)
        return {
            measurement: raw.get_data(picks=channels).T  # shape: (time, n_channels)
            for measurement, channels in self._kinematic_channels(raw.ch_names).items()
        }

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """One recording, its cues and, where tracked, its kinematics.

        Field provenance:
            Ieeg.start                # constant: 0.0 (one file == one timeline)
            Kinematics.start          # constant: 0.0 (shares the recording clock)
            Kinematics.duration       # file: FIF sample count / sfreq
            Kinematics.frequency      # file: FIF sfreq
            Kinematics.filepath       # SpecialLoader -> _load_kinematics
        """
        fif, tsv = self._prepared_paths(timeline)
        if not tsv.exists():
            raise FileNotFoundError(f"{tsv} missing; run _prepare()")
        events = pd.read_csv(tsv, sep="\t", keep_default_na=False, na_values=[""])
        if "code" in events:
            events["code"] = events["code"].astype("Int64")
        rows = [dict(type="Ieeg", filepath=str(fif), start=0.0)]
        info = mne.io.read_info(fif, verbose=False)
        if self._kinematic_channels(info.ch_names):
            n_times = mne.io.read_raw_fif(fif, verbose=False).n_times
            rows.append(
                dict(
                    type="Kinematics",
                    start=0.0,
                    duration=n_times / info["sfreq"],
                    frequency=info["sfreq"],
                    filepath=study.SpecialLoader(
                        method=self._load_kinematics, timeline=timeline
                    ).to_json(),
                )
            )
        return pd.concat([pd.DataFrame(rows), events], ignore_index=True)
