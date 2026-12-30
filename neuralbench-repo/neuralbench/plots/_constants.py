# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared constants of the plots: display names, metric metadata, model groups
(from :data:`neuralbench.plots._models.MODELS`), adaptation-strategy tags and task
categories."""

from __future__ import annotations

import re
import typing as tp

from neuralbench.plots._models import MODELS, load_param_counts

# ---------------------------------------------------------------------------
# Display names: config_name -> name of every MODELS entry, plus the models below
# ---------------------------------------------------------------------------

_NON_REGISTRY_DISPLAY_NAMES: dict[str, str] = {
    "DummyPredictor": "Dummy",
    "Chance": "Chance",
    "SimpleConv": "SimpleConv",
    "NtLuna": "LUNA (base)",
    # the task's own sklearn / pyriemann pipeline (tables.build_results_df)
    "feature_based": "Handcrafted",
    "xdawn_ts_lr": "Xdawn+TS+LR",
    "cov_ts_lr": "TS+LR",
    "cov_ts_ridge": "TS+Ridge",
    "mean_slope_lr": "Mean/slope+LR",
    "channel_mean_lr": "Mean+LR",
    "channel_mean_ridge": "Mean+Ridge",
    "spectrogram_mean_lr": "STFT+LR",
    "spectrogram_mean_ridge": "STFT+Ridge",
}

MODEL_DISPLAY_NAMES: dict[str, str] = {
    **{m.config_name: m.name for m in MODELS if m.config_name is not None},
    **_NON_REGISTRY_DISPLAY_NAMES,
}

METRIC_DISPLAY_NAMES: dict[str, str] = {
    "test/bal_acc": "Balanced accuracy",
    "test/auroc": "AUROC",
    "test/f1_score_macro": "F1 score (macro)",
    "test/pearsonr": "Pearson R",
    "test/full/bal_acc": "Balanced accuracy (per recording)",
    "test/full/pearsonr": "Pearson R (per recording)",
    "test/rmse": "RMSE",
    "test/mae": "MAE",
    "test/bmae": "Binned MAE (s)",
    "test/CER": "Character error rate (%)",
    "test/full_retrieval/inv_norm_rank_median": "Inv. norm. rank",
    "test/full_retrieval/inv_norm_rank_mean": "Retrieval AUC",
    "test/full_retrieval/inv_norm_rank_median_subject-agg": "Inv. norm. rank (per-subject)",
    "test/full_retrieval/inv_norm_rank_mean_subject-agg": "Retrieval AUC (per-subject)",
    "test/full_retrieval/inv_norm_rank_mean_instance-agg": "Retrieval AUC (per-item)",
    "test/full_retrieval/top5_acc_subject-agg": "Top-5 accuracy (per-subject)",
}

METRIC_HIGHER_IS_BETTER: dict[str, bool] = {
    "test/bal_acc": True,
    "test/auroc": True,
    "test/f1_score_macro": True,
    "test/pearsonr": True,
    "test/full/bal_acc": True,
    "test/full/pearsonr": True,
    "test/rmse": False,
    "test/mae": False,
    "test/bmae": False,
    "test/CER": False,
    "test/bits_per_spike": True,
    "test/full_retrieval/inv_norm_rank_median": True,
    "test/full_retrieval/inv_norm_rank_mean": True,
    "test/full_retrieval/inv_norm_rank_median_subject-agg": True,
    "test/full_retrieval/inv_norm_rank_mean_subject-agg": True,
    "test/full_retrieval/inv_norm_rank_mean_instance-agg": True,
    "test/full_retrieval/top5_acc_subject-agg": True,
}

METRIC_PERFECT_SCORE: dict[str, float] = {
    "test/bal_acc": 100.0,
    "test/auroc": 1.0,
    "test/f1_score_macro": 1.0,
    "test/pearsonr": 1.0,
    "test/full/bal_acc": 100.0,
    "test/full/pearsonr": 1.0,
    "test/rmse": 0.0,
    "test/mae": 0.0,
    "test/bmae": 0.0,
    "test/CER": 0.0,
    # unbounded above; NLB'21's baselines score 0.12-0.37 (5 ms bins)
    "test/bits_per_spike": 1.0,
    # inv_norm_rank: [0, 1], 1.0 = true item always first
    "test/full_retrieval/inv_norm_rank_median": 1.0,
    "test/full_retrieval/inv_norm_rank_mean": 1.0,
    "test/full_retrieval/inv_norm_rank_median_subject-agg": 1.0,
    "test/full_retrieval/inv_norm_rank_mean_subject-agg": 1.0,
    "test/full_retrieval/inv_norm_rank_mean_instance-agg": 1.0,
    "test/full_retrieval/top5_acc_subject-agg": 100.0,
}

# Tasks whose headline metric is not their loss's (``loss_to_metric_mapping``):
# device -> {task: metric}.
DEVICE_TASK_METRICS: dict[str, dict[str, str]] = {
    # per window, an item tiled by many windows (a frequent word, a long sentence)
    # counts many times, and a constant prediction scores away from chance (word:
    # above every model); averaging each item's predictions first scores each item
    # once, the dummy at exactly 0.5
    device: dict.fromkeys(
        ("sentence", "word"), "test/full_retrieval/inv_norm_rank_mean_instance-agg"
    )
    for device in ("eeg", "meg")
}
# ieeg: per item, as above (per window, a constant prediction scores 0.46-0.58 on
# word and sentence); on produced_word per word type, read by 4-10 participants
DEVICE_TASK_METRICS["ieeg"] = dict.fromkeys(
    ("produced_word", "sentence", "word"),
    "test/full_retrieval/inv_norm_rank_mean_instance-agg",
)
# fnirs: averaged per test moment over its ~60 viewings: per window it sits near chance
DEVICE_TASK_METRICS["fnirs"] = {
    "video": "test/full_retrieval/inv_norm_rank_mean_instance-agg"
}
# fmri: a participant's diagnosis or trait, one prediction per recording (vote or mean
# over its windows), as the literature's whole-scan predictions: 5-21 s of rest per
# window leave most of the signal out
DEVICE_TASK_METRICS["fmri"] = {
    **dict.fromkeys(
        ("adhd_diagnosis", "asd_diagnosis", "dementia_diagnosis")
        + ("sex", "age_group", "_sleep_quality"),
        "test/full/bal_acc",
    ),
    **dict.fromkeys(
        ("fluid_reasoning", "crystallized_intelligence", "inhibitory_control")
        + ("neuroticism", "openness"),
        "test/full/pearsonr",
    ),
}

# eeg, meg, ieeg: participant labels (diagnoses, sex), one vote per recording, as on fmri
DEVICE_TASK_METRICS["eeg"] |= dict.fromkeys(
    (
        "dementia_diagnosis",
        "_parkinsons_diagnosis",
        "pathology",
        "_schizophrenia_diagnosis",
        "sex",
    ),
    "test/full/bal_acc",
)
DEVICE_TASK_METRICS["meg"] |= dict.fromkeys(
    ("_asd_diagnosis", "depression_diagnosis", "sex"), "test/full/bal_acc"
)
DEVICE_TASK_METRICS["ieeg"] |= {
    "_sex": "test/full/bal_acc",
    "_recall_rate": "test/full/pearsonr",
}

TASK_DISPLAY_NAMES: dict[str, str] = {
    "motor_imagery": "Imagined movement",
    "_motor_imagery_stream": "Imagined movement (stream)",
    "motor_execution": "Movement type",
    "_response_finger": "Response finger",
    "_motor_execution_hcp": "Movement type (HCP-YA)",
    "movement": "Move vs. keep still",
    "cursor_position": "Cursor position",
    "arm_emg": "Arm muscle activity",
    "p3": "Target detection (P300)",
    "cvep": "Flicker code (c-VEP)",
    "ssvep": "Flicker frequency (SSVEP)",
    "ern": "Error vs. correct (ERN)",
    "lrp": "Response hand (LRP)",
    "n170": "Face vs. no face",
    "face_perception": "Face vs. no face",
    "n2pc": "Target side (N2pc)",
    "n400": "Word relatedness (N400)",
    "mismatch_negativity": "Deviant tone (MMN)",
    "acoustic_change": "Acoustic change",
    "_stimulus_congruency": "Congruency",
    "sustained_processing_negativity": "Vowel vs. non-vowel (SPN)",
    "audiovisual_stimulus": "Audiovisual stimulus",
    "auditory_stimulus": "Auditory stimulus",
    "_action_recognition": "Action recog.",
    "cognitive_state": "Mental task",
    "_cognitive_state": "Mental task",
    "feedback_valence": "Win vs. loss feedback",
    "go_nogo": "Go vs. no-go",
    "risk_feedback": "Balloon explodes vs. cash-out",
    "_feedback_valence": "Win vs. loss feedback (HCP-YA)",
    "_cognitive_state_hcp": "Mental task (HCP-YA)",
    "_mental_arithmetic_hcp": "Mental arithmetic (HCP-YA)",
    "_mental_workload_hcp": "Mental workload (HCP-YA)",
    "_color_perception": "Color perception",
    "_face_judgement": "Face judgment",
    "_mental_imagery": "Mental imagery",
    "_image_identity": "Image identity",
    "music": "Music",
    "_music_identity": "Music identity",
    "object_position": "Object position",
    "linguistic_structure": "Sentence structure",
    "adhd_diagnosis": "ADHD",
    "asd_diagnosis": "Autism",
    "dementia_diagnosis": "Dementia",
    "depression_diagnosis": "Depression",
    "_depression_diagnosis": "Depression",
    "_parkinsons_diagnosis": "Parkinson's",
    "_schizophrenia_diagnosis": "Schizophrenia",
    "clinical_event": "Clinical event",
    "high_freq_oscillation": "Fast-oscillation type (HFO)",
    "seizure_onset_zone": "Seizure onset zone",
    "pathology": "Abnormal EEG",
    "intonation": "Intonation",
    "attention_direction": "Attention direction",
    "anatomical_region": "Brain lobe",
    "mental_arithmetic": "Mental arithmetic",
    "mental_imagery": "Mental imagery",
    "mental_workload": "Mental workload",
    "word_generation": "Word generation vs. rest",
    "_memory": "Old vs. new object",
    "memory": "Probe in memory set",
    "_recall_rate": "Recall rate",
    "_memory_load": "Memory load",
    "sleep_stage": "Sleep stage",
    "sleep_arousal": "Sleep arousal",
    "sleep_onset": "Sleep onset",
    "_sleep_onset_stream": "Sleep onset (stream)",
    "reaction_time": "Reaction time",
    "action_observation": "Execute vs. observe",
    "breath_hold": "Breath hold vs. rest",
    "task_rest": "Task vs. rest",
    "perception_imagination": "Perceive vs. imagine",
    "visual_hemifield": "Left vs. right visual field",
    "_long_covid_diagnosis": "Long COVID",
    "migraine_diagnosis": "Migraine",
    "stroke_diagnosis": "Stroke",
    "_asd_diagnosis": "Autism",
    "touch_agent": "Self vs. other touch",
    "pain": "Pain vs. rest",
    "artifact": "Artifact type",
    "scalp_eeg": "Simultaneous scalp EEG",
    "meg_sensors": "Simultaneous MEG",
    "spikes": "Neuron firing",
    "visual_category": "Image category",
    "age_group": "Age",
    "_visual_category_within_subject": "Visual category (within subject)",
    "video": "Video",
    "typing": "Typed key",
    "syllable": "Spoken syllable",
    "produced_speech": "Spoken audio",
    "produced_word": "Spoken word",
    "pose": "Finger pose",
    "crystallized_intelligence": "Crystallized intelligence",
    "fluid_reasoning": "Fluid reasoning",
    "inhibitory_control": "Inhibitory control",
    "_sleep_quality": "Sleep quality",
}


def task_display_name(task: str) -> str:
    """*task*'s :data:`TASK_DISPLAY_NAMES` entry, else its title-cased name."""
    return TASK_DISPLAY_NAMES.get(task, task.replace("_", " ").title())


# the study classes each model was pretrained on (ModelEntry.pretraining_overlap)
PRETRAINING_OVERLAP: dict[str, set[str]] = {
    m.name: set(m.pretraining_overlap)
    for m in MODELS
    if m.pretraining_overlap is not None
}

# ---------------------------------------------------------------------------
# Model groups, in release order (ModelEntry.release, else the year), for colors,
# legends and bar order
# ---------------------------------------------------------------------------
_RELEASE = {m.name: m.release or str(m.year or "") for m in MODELS}


def _by_release(names: tp.Iterable[str]) -> list[str]:
    """*names*, each once, oldest release first (ties keep registry order)."""
    return sorted(dict.fromkeys(names), key=_RELEASE.__getitem__)


def _display(family: str, *devices: str) -> list[str]:
    """The *family* models of *devices*, in release order (a model registered for
    several devices once)."""
    return _by_release(
        m.name for d in devices for m in MODELS if m.family == family and m.device == d
    )


EEG_CLASSIC_DISPLAY: list[str] = _display("classic", "eeg")
CLASSIC_DISPLAY: list[str] = _display(
    "classic", "eeg", "meg", "ieeg", "fmri", "emg", "fnirs"
)
EEG_FM_DISPLAY: list[str] = _display("foundation", "eeg")
FM_DISPLAY: list[str] = _display("foundation", "eeg", "meg", "fmri", "ieeg", "fnirs")
# the constant predictors and the Handcrafted bar (each task's sklearn pipeline)
DUMMY_DISPLAY = [
    "Chance",
    "Dummy",
    "Handcrafted",
]
FEATURE_BASED_COLOR = "#4ea64e"  # Handcrafted, apart from the gray constant predictors

MODEL_YEAR: dict[str, int] = {m.name: m.year for m in MODELS if m.year is not None}

# Coarse model group per display name, used to tag rows in the tidy results CSV
# and to pick which models define the ``task_max`` ceiling.  "baseline" covers
# the constant predictors (Chance/Dummy) and the collapsed Handcrafted bar.
MODEL_GROUP: dict[str, str] = {
    **dict.fromkeys(FM_DISPLAY, "foundation"),
    **dict.fromkeys(CLASSIC_DISPLAY, "classic"),
    **dict.fromkeys(DUMMY_DISPLAY, "baseline"),
}


# The adaptation-strategy suffix ``tables.eval_mode_suffix`` appends to
# foundation-model names (``"REVE (AP-LoRA r8)"``, ``"LaBraM (FT mean)"``).
# also strips pre-rename names ("X (LP-FT attentive)")
_EVAL_MODE_SUFFIX_RE = re.compile(
    r" \((?:(?:LP|AP|MLP|NP)-FT|(?:(?:LP|AP|MLP|NP)-)?LoRA r\d+|LP|FT|AP|MLP|NP)"
    r"(?: [\w-]+)*\)$"
)


def strip_eval_mode_suffix(name: str) -> str:
    """Display name without its adaptation-strategy suffix, if it has one."""
    return _EVAL_MODE_SUFFIX_RE.sub("", name)


def model_group(name: str) -> str:
    """Coarse group ("foundation" / "classic" / "baseline" / "other") for a
    model display name.  Unknown names (e.g. disambiguated variants like
    ``"LUNA (base) [cfg=...]"`` or strategy-suffixed ones like
    ``"REVE (LP flatten)"``) fall back to their base name, then to
    ``"other"``."""
    if name in MODEL_GROUP:
        return MODEL_GROUP[name]
    base = strip_eval_mode_suffix(name.split(" [", 1)[0])
    return MODEL_GROUP.get(base, "other")


# ---------------------------------------------------------------------------
# Adaptation ``eval_mode`` tags: the aggregator renders them, the plots parse them
# ---------------------------------------------------------------------------

# by trainable-parameter budget; unknown approaches sort last
_APPROACH_ORDER: dict[str, int] = {
    "frozen": 0,
    "lora": 1,
    "lplora": 2,
    "ft": 3,
    "lpft": 4,
}
_UNKNOWN_ORDER = len(_APPROACH_ORDER)
# approaches whose token carries the adapter rank, ``{approach}-r{rank}``
_RANKED_APPROACHES = ("lora", "lplora")
_PROBE_ORDER: dict[str, int] = {"linear": 0, "mlp": 1, "attentive": 2, "no-probe": 3}
NO_AGG = "no-agg"  # the probe reads the raw tokens (``aggregation=None``)

# (label, abbreviation); a frozen backbone is named after its probe instead
_APPROACH_NAMES: dict[str, tuple[str, str]] = {
    "lora": ("LoRA", "LoRA"),
    "ft": ("Full FT", "FT"),
}
# two-phase approaches, named after the probe fitted first: LP-FT (Kumar et al. 2022), AP-FT
_PROBE_FIRST_APPROACHES: dict[str, str] = {"lplora": "LoRA", "lpft": "FT"}
_FROZEN_PROBE_NAMES: dict[str, tuple[str, str]] = {
    "linear": ("Linear Probe", "LP"),
    "mlp": ("MLP Probe", "MLP"),
    "attentive": ("Attentive Probe", "AP"),
    "no-probe": ("No Probe", "NP"),
}


# no -w preset: each foundation model runs with its own default wrapper
DEFAULT_EVAL_MODE = "default"


class AdaptationMode(tp.NamedTuple):
    """An adaptation strategy, as tagged on a result row.

    Renders as ``{approach}_{aggregation}_{probe}`` (``lpft_no-agg_attentive``,
    ``frozen_mean_linear``), the LoRA approaches carrying the adapter rank in
    their token (``lplora-r8_mean_linear``). Every field is part of the tag
    because presets differing by any of them would otherwise merge everywhere
    downstream. A model without a downstream wrapper is tagged by its approach
    alone (``ft``).
    """

    approach: str
    aggregation: str = ""
    probe: str = ""
    lora_rank: int | None = None

    @classmethod
    def parse(cls, tag: str) -> AdaptationMode:
        """Read a tag back. Unrecognized tags become an approach of their own."""
        approach, *head = tag.split("_")
        rank: int | None = None
        stem, sep, digits = approach.partition("-r")
        if sep and digits.isdigit():
            approach, rank = stem, int(digits)
        aggregation, probe = head if len(head) == 2 else ("", "")
        known = (
            approach in _APPROACH_ORDER
            and (approach in _RANKED_APPROACHES) == (rank is not None)
            and (not head or (len(head) == 2 and probe in _PROBE_ORDER))
        )
        return cls(approach, aggregation, probe, rank) if known else cls(tag)

    @property
    def tag(self) -> str:
        token = (
            self.approach
            if self.lora_rank is None
            else f"{self.approach}-r{self.lora_rank}"
        )
        return "_".join(t for t in (token, self.aggregation, self.probe) if t)

    @property
    def _aggregation_words(self) -> str:
        # no-agg goes without saying for the attentive probe, which requires it
        implied = self.aggregation == NO_AGG and self.probe == "attentive"
        return "" if implied else self.aggregation

    @property
    def head(self) -> str:
        """The read-out in words: ``"mean"``, ``"attentive"``, ``"mean MLP"``.

        Only the default probe (linear) and the aggregation an attentive probe
        implies are left out, so distinct modes keep distinct words."""
        probe = {"linear": "", "mlp": "MLP"}.get(self.probe, self.probe)
        return " ".join(w for w in (self._aggregation_words, probe) if w)

    def display_parts(self, abbreviated: bool = False) -> tuple[str, str] | None:
        """``(name, detail)``, e.g. ``("AP-FT", "")``, ``("LP-FT", "mean")``; None if unknown."""
        if self.approach == "frozen":
            names = _FROZEN_PROBE_NAMES.get(self.probe)
            detail = self._aggregation_words
        elif self.approach in _PROBE_FIRST_APPROACHES:
            # the probe is in the name, so only the aggregation is left as detail
            probe = _FROZEN_PROBE_NAMES.get(self.probe, ("", "LP"))[1]
            name = f"{probe}-{_PROBE_FIRST_APPROACHES[self.approach]}"
            names = (name, name)
            detail = self._aggregation_words
        else:
            names = _APPROACH_NAMES.get(self.approach)
            detail = self.head
        if names is None:
            return None
        name = names[abbreviated]
        if self.lora_rank is not None:
            name += f" r{self.lora_rank}"
        return name, detail

    @property
    def sort_key(self) -> tuple[int, int, int, str]:
        """Canonical order, by trainable budget: probes -> LoRA -> finetune -> probe-then-FT."""
        return (
            _APPROACH_ORDER.get(self.approach, _UNKNOWN_ORDER),
            self.lora_rank or 0,
            _PROBE_ORDER.get(self.probe, len(_PROBE_ORDER)),
            self.aggregation,
        )


def eval_mode_label(tag: str) -> str:
    """Human-readable label for an ``eval_mode`` tag
    (``"lpft_no-agg_attentive"`` -> ``"AP-FT"``, ``"lpft_mean_linear"`` -> ``"LP-FT (mean)"``)."""
    parts = AdaptationMode.parse(tag).display_parts()
    if parts is None:
        return tag
    name, detail = parts
    return f"{name} ({detail})" if detail else name


# ---------------------------------------------------------------------------
# Task categories and ordering (used for category-grouped layouts)
# ---------------------------------------------------------------------------

# One taxonomy for every device: a task has the same category on every device, and
# every device benchmark is scored over these categories (Signal is reported, not
# scored).  Within a category, the tasks most devices share come first, and an
# unvalidated variant follows its task.
TASK_CATEGORIES: dict[str, list[str]] = {
    # what is seen
    "Vision": [
        "video",
        "image",
        "n170",
        # fMRI's counterpart of n170
        "face_perception",
        "object_position",
        "visual_category",
        "visual_hemifield",
        "ssvep",
        "cvep",
        "_color_perception",
    ],
    # language heard, read, said or typed, and other sounds
    "Audition & language": [
        "speech",
        "word",
        "audiovisual_stimulus",
        "sentence",
        "music",
        "_music_identity",
        "mismatch_negativity",
        "typing",
        "phoneme",
        "intonation",
        # read word sequences, as eeg/word and eeg/sentence
        "linguistic_structure",
        "n400",
        "sustained_processing_negativity",
        "acoustic_change",
        "auditory_stimulus",
        "word_generation",
        # read aloud: speech production
        "syllable",
        "produced_speech",
        "produced_word",
    ],
    # movement (executed, imagined or observed) and its preparation
    "Motor": [
        "motor_execution",
        "motor_imagery",
        "_motor_imagery_stream",
        "lrp",
        # which finger presses the button
        "_response_finger",
        # the window holds the button press, read like lrp
        "reaction_time",
        "movement",
        "cursor_position",
        "pose",
        "arm_emg",
        "action_observation",
        "touch_agent",
    ],
    # attention, inhibition, conflict/error/feedback monitoring, memory, executive tests
    "Executive function": [
        "mental_arithmetic",
        "_mental_arithmetic_hcp",
        "p3",
        "attention_direction",
        "go_nogo",
        "feedback_valence",
        "_feedback_valence",
        # the outcome of a risky choice (loss vs gain)
        "risk_feedback",
        "n2pc",
        "ern",
        "_memory",
        # whether a Sternberg probe is among the pictures just held in memory
        "memory",
        # a session's free-recall performance: the fraction of its words recalled
        "_recall_rate",
        # how many items are held in working memory (Sternberg set size)
        "_memory_load",
        "_stimulus_congruency",
    ],
    # the mental task or mode, workload, affect, pain, breathing and sleep
    "States": [
        "mental_workload",
        "_mental_workload_hcp",
        "cognitive_state",
        "_cognitive_state_hcp",
        "mental_imagery",
        "_mental_imagery",
        "emotion",
        "sleep_stage",
        "task_rest",
        "perception_imagination",
        "pain",
        "breath_hold",
        "sleep_arousal",
        "sleep_onset",
        "_sleep_onset_stream",
        "_face_judgement",
    ],
    "Clinical": [
        "seizure",
        "clinical_event",
        "dementia_diagnosis",
        "asd_diagnosis",
        "_asd_diagnosis",
        "high_freq_oscillation",
        "seizure_onset_zone",
        "pathology",
        "_parkinsons_diagnosis",
        "_schizophrenia_diagnosis",
        "depression_diagnosis",
        "_depression_diagnosis",
        "adhd_diagnosis",
        "migraine_diagnosis",
        "stroke_diagnosis",
        "_long_covid_diagnosis",
    ],
    # stable properties of the participant
    "Traits": [
        "age",
        # age's fMRI and fNIRS counterpart
        "age_group",
        "sex",
        "crystallized_intelligence",
        "fluid_reasoning",
        "inhibitory_control",
        "neuroticism",
        "openness",
        # a dimensional score (externalizing), not a diagnosis
        "psychopathology",
        "_sleep_quality",
    ],
    # not scored: artifacts, anatomy, and another modality's simultaneous signal
    "Signal": [
        "artifact",
        "anatomical_region",
        "scalp_eeg",
        "meg_sensors",
        "spikes",
        # saturated, and the HCP-YA block timing gives its label
        "_motor_execution_hcp",
    ],
}

CATEGORY_ORDER: list[str] = list(TASK_CATEGORIES)

CATEGORY_COLORS: dict[str, str] = {
    "Vision": "#0072B2",
    "Audition & language": "#003F6B",  # darker sibling of the Vision blue
    "Motor": "#E69F00",
    "Executive function": "#009E73",
    "States": "#CC79A7",
    "Clinical": "#D55E00",
    "Traits": "#56B4E9",
    "Signal": "#999999",
}

# one color per device, for every figure comparing devices; color-blind safe (#4474)
DEVICE_COLORS: dict[str, str] = {
    "eeg": "#437ED8",
    "meg": "#03B779",
    "ieeg": "#6D3D92",
    "fmri": "#BA4039",
    "fnirs": "#E8C13B",
}
# text and thin lines on white: fNIRS's yellow is too light to read there
DEVICE_INK: dict[str, str] = {**DEVICE_COLORS, "fnirs": "#9A7600"}


def task_to_category() -> dict[str, str]:
    """Each task's category in :data:`TASK_CATEGORIES`, the same on every device."""
    return {t: c for c, ts in TASK_CATEGORIES.items() for t in ts}


def ordered_categories(categories: tp.Iterable[str]) -> list[str]:
    """*categories* in :data:`CATEGORY_ORDER`, anything else last."""

    def rank(category: str) -> int:
        if category in CATEGORY_ORDER:
            return CATEGORY_ORDER.index(category)
        return len(CATEGORY_ORDER)

    return sorted(set(categories), key=lambda c: (rank(c), c))


# Backbone parameter counts (no output head): model_params.json, refreshed by
# scripts/count_model_params.py, plus each entry's ModelEntry.param_count.
MODEL_PARAMS: dict[str, int] = load_param_counts()
