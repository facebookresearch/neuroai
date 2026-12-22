# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import itertools
import logging
import re
import typing as tp
import zlib

import mne
import numpy as np
import pandas as pd
import pydantic
import torch
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

import neuralset as ns
from neuralset.events import etypes as _etypes
from neuralset.events import transforms as _transf
from neuralset.events.utils import extract_events
from neuralset.extractors import batch_transforms as bt

LOGGER = logging.getLogger(__name__)


def _selected(
    events: pd.DataFrame,
    event_types: str | tp.Sequence[str],
    what: str,
    columns: tp.Iterable[str] = (),
) -> pd.Series:
    """Mask of the *event_types* rows, subclasses included; raises, saying it cannot
    *what*, when there are none or one of *columns* is absent."""
    selected = events.type.isin(_etypes.EventTypesHelper(event_types).names)
    problems = []
    if missing := set(columns) - set(events):
        problems.append(f"columns {sorted(missing)} absent")
    if not selected.any():
        problems.append(f"no such event among {sorted(events.type.unique())}")
    if problems:
        raise ValueError(f"cannot {what}: {' and '.join(problems)}")
    return selected


class SleepOnsetMarker(_etypes.Event):
    """Pre-N2 region of a timeline (:class:`AddSleepOnsetTargets`), whose
    ``n2_onset`` is the absolute time of its first scored N2 epoch."""

    n2_onset: float = 0.0


class SpeechSegment(_etypes.Event):
    """Labeled window for a speech-timing classification task.

    Emitted by :class:`AddSpeechSegments`, whose ``code`` field names the class
    a :class:`~neuralset.extractors.LabelEncoder` target reads.
    """

    code: str = ""


class AddSpeechSegments(_transf.EventsTransform):
    """Emit windows labeled by what the transcript says happens in them.

    Specific to ``ieeg/_neuroprobe``.

    Positives are centered on the onset of a word satisfying ``query``;
    negatives tile the stretches holding no speech at all, so a class is
    decided by the whole window rather than its middle.  Only the span between
    the first and last word is tiled, leaving out the silence around the film.

    Negatives overlapping a positive are dropped: a positive reaches 1.5 s back
    from its word, into the pause a negative would otherwise be tiled from.

    Parameters
    ----------
    duration : float
        Window length, shared by both classes.
    query : str | None
        ``pandas.DataFrame.query`` selecting the positive words, e.g.
        ``"is_onset == 1"`` for the words that open a sentence.  Unset takes
        every word, for a task asking only whether anyone is speaking.
    align : {"center", "onset"}
        Where a positive window sits on its word: centered on the onset, or
        opening at it.
    guard : float
        Silence held clear either side of a negative, so that a window said to
        hold no speech does not open on the response to the word that just
        ended.  Neuroprobe keeps 2 s.
    codes : tuple of str
        Class names written to ``code``, negative first.
    neuro_event_type : str
        Event spanning the recording, which no window may leave.
    """

    duration: float = 3.0
    query: str | None = "is_onset == 1"
    align: tp.Literal["center", "onset"] = "center"
    guard: float = pydantic.Field(0.0, strict=True, ge=0.0)
    codes: tuple[str, str] = ("no_speech", "speech")
    neuro_event_type: str = "Ieeg"

    @staticmethod
    def _merge(spans: np.ndarray) -> list[tuple[float, float]]:
        """Union of the ``(start, stop)`` rows, which words may overlap in."""
        merged: list[tuple[float, float]] = []
        for start, stop in spans[np.argsort(spans[:, 0])]:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
            else:
                merged.append((float(start), float(stop)))
        return merged

    def _emit_for_timeline(self, events: pd.DataFrame) -> pd.DataFrame:
        words = events[events.type == "Word"].dropna(subset=["start", "stop"])
        recording = events[events.type == self.neuro_event_type]
        if words.empty or recording.empty:
            return pd.DataFrame()
        speech = self._merge(words[["start", "stop"]].to_numpy(float))

        selected = words if self.query is None else words.query(self.query)
        positives = selected["start"].to_numpy(float)
        if self.align == "center":
            positives = positives - self.duration / 2
        tiled: list[float] = []
        for (_, gap_start), (gap_stop, _) in itertools.pairwise(speech):
            first = gap_start + self.guard
            n_windows = int((gap_stop - self.guard - first) // self.duration)
            tiled += [first + k * self.duration for k in range(n_windows)]
        negatives = np.array(tiled, dtype=float)
        if negatives.size and positives.size:
            starts_before_end = negatives[:, None] < positives[None, :] + self.duration
            ends_after_start = positives[None, :] < negatives[:, None] + self.duration
            negatives = negatives[~(starts_before_end & ends_after_start).any(axis=1)]

        starts = np.concatenate([positives, negatives])
        codes = np.array(
            [self.codes[1]] * len(positives) + [self.codes[0]] * len(negatives)
        )
        inside = (starts >= recording.start.min()) & (
            starts + self.duration <= recording.stop.max()
        )
        return pd.DataFrame(
            {
                "type": "SpeechSegment",
                "start": starts[inside],
                "duration": self.duration,
                "stop": starts[inside] + self.duration,
                "code": codes[inside],
            }
        )

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        emitted = []
        for timeline, group in events.groupby("timeline", sort=False):
            rows = self._emit_for_timeline(group)
            if rows.empty:
                continue
            rows["timeline"] = timeline
            emitted.append(rows)
        found = set() if not emitted else set(pd.concat(emitted)["code"])
        if set(self.codes) - found:
            raise ValueError(
                f"{sorted(set(self.codes) - found)} left without a {self.duration}s "
                f"window anywhere: no Word matched {self.query!r}, or no pause "
                f"between words ran that long"
            )
        return pd.concat([events, *emitted], ignore_index=True)


class TextPreprocessor(_transf.EventsTransform):
    """Clean and filter text-related events.

    The following operations are applied to the events:

    - Keep only events with duration >= 0
    - Keep only neuro events, Audio, or valid Word events (with text as string)
    - Clean 'text' column by removing special characters and lowercasing
    - Drop empty or blank text entries
    - For Nieuwland2018, group similar sentences together to avoid leakage
      (each sentence has two very similar versions)
    """

    neuro_event_type: str = "Eeg"

    @staticmethod
    def clean_text(x: str) -> str:
        """Remove special characters and lowercase the text."""
        return "".join(e for e in x if e.isalnum() or e in [" ", "-", "'"]).lower()

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        # Keep only valid events based on type and text validity
        is_valid_word = events.text.apply(lambda x: isinstance(x, str))
        keep_event = (events.duration >= 0) & (
            events.type.isin([self.neuro_event_type, "Audio"]) | is_valid_word
        )
        events = events.loc[keep_event].copy()

        # Clean the 'text' column for Word events
        word_mask = events.type == "Word"
        events.loc[word_mask, "text"] = events.loc[word_mask, "text"].apply(
            self.clean_text
        )

        # Drop blank or empty text entries
        events = events.loc[~events.text.isin(["", " "])].copy()

        if str(events.study.iloc[0]).startswith("Nieuwland2018"):
            events["sequence_id"] = events.groupby("sentence").ngroup() // 2

        return events


SklearnSplit = _transf.SklearnSplit
DeterministicSplit = _transf.DeterministicSplit


class NormalizeEventField(_transf.EventsTransform):
    """Z-score a numeric event column within each group, on training rows alone.

    For a regression target measured in units the recording sets rather than
    the subject: Peterson2022Ajile12 sizes its reaches in video pixels, which a
    camera's placement and zoom scale, so predicting each recording's mean
    already correlates 0.53 with the raw column.  That is the recording's
    identity, which a montage gives away, and not the reach.

    Runs after the split, and reads the statistics off ``train`` so the held-out
    events do not set the scale they are scored on.

    Parameters
    ----------
    event_field : str
        Numeric column to normalize.
    output_field : str | None
        Column the result is written to, leaving *event_field* as it was.
        Defaults to ``f"{event_field}_z"``.
    event_types : str | tuple of str
        Event types carrying the column, subclasses included.
    group_by : str
        Column whose every value is centered and scaled on its own.
    split_field : str
        Split column, whose ``train`` rows the statistics come from.
    """

    event_field: str
    output_field: str | None = None
    event_types: str | tuple[str, ...] = "Action"
    group_by: str = "timeline"
    split_field: str = "split"

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        selected = _selected(
            events,
            self.event_types,
            f"normalize {self.event_field!r} over {self.event_types} (after the split)",
            (self.event_field, self.group_by, self.split_field),
        )
        values = pd.to_numeric(events.loc[selected, self.event_field])
        groups = events.loc[selected, self.group_by]
        train = events.loc[selected, self.split_field] == "train"
        stats = values[train].groupby(groups[train]).agg(["mean", "std", "size"])

        unseen = set(groups) - set(stats.index[stats["size"] > 1])
        if unseen:
            raise ValueError(
                f"{sorted(unseen)[:3]}: fewer than two training events, so "
                f"{self.event_field!r} has no scale to be centered on there; split "
                f"within each {self.group_by} rather than across them"
            )
        centred = (values - groups.map(stats["mean"])) / groups.map(stats["std"])

        events = events.copy()
        events[self.output_field or f"{self.event_field}_z"] = centred
        return events


class AddInterWordGap(_transf.EventsTransform):
    """Add the silence between each word and the one before it in its sentence.

    Specific to ``ieeg/_neuroprobe``.

    A word that opens a sentence gets NaN, having no predecessor to measure
    from, so a consumer ranking the column leaves it out.

    Parameters
    ----------
    event_types : str | tuple of str
        Event types to measure, subclasses included.  Other rows pass through.
    group_by : tuple of str
        Columns whose every combination holds one sentence, so no gap spans a
        sentence boundary or a cut between recordings.
    output_field : str
        Column the gap is written to.
    """

    event_types: str | tuple[str, ...] = "Word"
    group_by: tuple[str, ...] = ("timeline", "sentence_idx")
    output_field: str = "word_gap"

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        selected = _selected(
            events,
            self.event_types,
            f"measure the gap between {self.event_types} events",
            self.group_by,
        )
        rows = events.loc[selected].sort_values("start")
        preceding = rows.groupby(list(self.group_by))["stop"].shift(1)
        events = events.copy()
        events[self.output_field] = rows["start"] - preceding
        return events


class BinarizeEventField(_transf.EventsTransform):
    """Label a numeric column's extreme quantiles, drop everything between.

    Made for ``ieeg/_neuroprobe``, also ``ieeg/memory``'s Herrema2024Yc1.

    How Neuroprobe turns a continuous stimulus feature into a binary task: an
    event falls in the class its value's rank within the recording puts it in,
    and the middle is left out, so the classes are parted by a gap rather than
    by a threshold that noise straddles.  Tied values share a rank and so land
    in one class, which is what leaves a coarsely quantized column unbalanced.

    Parameters
    ----------
    event_field : str
        Numeric column to rank.  An event with no value there is dropped along
        with the middle, having no rank.
    quantile : float
        Fraction of each group taken from either end.
    event_types : str | tuple of str
        Event types carrying the column, subclasses included.  Other rows pass
        through.
    group_by : str
        Column ranked on its own, so a feature that the recording rather than
        the stimulus scales cannot decide the class.
    codes : tuple of str
        Class names written to *output_field*, bottom of the range first.
    output_field : str
        Column the class names are written to.
    symmetric : bool
        Rank the upper tail by the fraction strictly above, as the lower one is by
        the fraction strictly below, so ``quantile=0.5`` cuts at the median and
        drops only an odd group's median.  ``False`` is Neuroprobe's rule, which
        ranks both tails by the fraction below and so leaves the upper one an
        event short.
    """

    event_field: str
    quantile: float = pydantic.Field(0.25, strict=True, gt=0.0, le=0.5)
    event_types: str | tuple[str, ...] = "Word"
    group_by: str = "timeline"
    codes: tuple[str, str] = ("low", "high")
    output_field: str = "code"
    symmetric: bool = False

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        selected = _selected(
            events,
            self.event_types,
            f"rank {self.event_field!r} over {self.event_types}",
            (self.event_field, self.group_by),
        )
        values = pd.to_numeric(events.loc[selected, self.event_field], errors="coerce")
        ranked = values.groupby(events.loc[selected, self.group_by])
        count = ranked.transform("count")
        # fraction of the group ranking strictly below, as Neuroprobe scores it
        below = (ranked.rank(method="min") - 1) / count
        low = below < self.quantile
        if self.symmetric:
            high = (count - ranked.rank(method="max")) / count < self.quantile
        else:
            high = below > 1.0 - self.quantile
        code = pd.Series(pd.NA, index=values.index, dtype=object)
        code[low & ~high] = self.codes[0]
        code[high & ~low] = self.codes[1]

        unfilled = set(self.codes) - set(code.dropna())
        if unfilled:
            raise ValueError(
                f"{sorted(unfilled)} left without a single event: {self.event_field!r} "
                f"holds {values.nunique()} distinct values over {len(values)} events, "
                f"too few to cut a {self.quantile:.0%} tail off either end"
            )
        events = events.copy()
        events[self.output_field] = code
        dropped = selected & code.isna().reindex(events.index, fill_value=False)
        return events[~dropped].reset_index(drop=True)


class SimilaritySplit(_transf.EventsTransform):
    """Perform train/val/test split based on similarity of sentence events.

    Keystroke events take the split of their ``sentence``; Sentence or Word events
    are split directly.

    Parameters
    ----------
    use_sklearn_split :
        If True, use sklearn's `train_test_split` after computing clusters, rather than using
        `SimilaritySplitter`'s deterministic cluster assignment.
        NOTE: `valid_random_state` and `test_random_state` are ignored unless `use_sklearn_split`
        is True.
    cluster_cache :
        Folder under which the clusters are stored on their first computation and read
        afterwards (``SimilaritySplitter.cache_folder``, in a ``SimilaritySplit``
        subfolder): every node then gets the clusters, hence the split, that the first
        computation found, whatever its CPU.
    """

    stim_event_type: tp.Literal["Sentence", "Word", "Keystroke"]
    valid_split_ratio: float = pydantic.Field(
        0.2, strict=True, ge=0.0, le=1.0, allow_inf_nan=False
    )
    test_split_ratio: float = pydantic.Field(
        0.2, strict=True, ge=0.0, le=1.0, allow_inf_nan=False
    )
    valid_random_state: int = 33
    test_random_state: int = 33
    threshold: float = 0.2
    use_sklearn_split: bool = False
    cluster_cache: str | None = None

    @classmethod
    def _exclude_from_cls_uid(cls) -> list[str]:
        # where the clusters are read from, not how they are computed: uids stay
        return super()._exclude_from_cls_uid() + ["cluster_cache"]

    @property
    def split_by(self) -> str:
        """The column whose values are held out together, as ``SklearnSplit.split_by``:
        the Keystrokes' ``sentence``, else the ``text`` of the clustered events."""
        return "sentence" if self.stim_event_type == "Keystroke" else "text"

    def _split(self, events: pd.DataFrame, splitter: _transf.SimilaritySplitter):
        if self.use_sklearn_split:
            splitted_events = splitter.compute_clusters(events)
            sklearn_splitter = _transf.SklearnSplit(
                split_by="cluster_id",
                valid_split_ratio=self.valid_split_ratio,
                test_split_ratio=self.test_split_ratio,
                valid_random_state=self.valid_random_state,
                test_random_state=self.test_random_state,
            )
            splitted_events = sklearn_splitter(splitted_events)
            events.loc[splitted_events.index, "split"] = splitted_events["split"]
        else:  # SimilaritySplitter's deterministic cluster assignment
            events = splitter(events)
        return events

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        ratios = {
            "train": 1.0 - (self.valid_split_ratio + self.test_split_ratio),
            "val": self.valid_split_ratio,
            "test": self.test_split_ratio,
        }
        splitter = _transf.SimilaritySplitter(
            extractor=ns.extractors.text.TfidfEmbedding(),  # TODO: parametrize
            ratios=ratios,
            threshold=self.threshold,
            cache_folder=(
                None
                if self.cluster_cache is None
                else f"{self.cluster_cache}/SimilaritySplit"
            ),
        )

        if self.stim_event_type != "Keystroke":
            return self._split(events, splitter)
        # Levy2026Noninvasive: each keystroke takes the split of its sentence
        if "sentence" not in events.columns:
            raise ValueError(
                "Expected 'sentence' column in Keystroke events for similarity-based splitting."
            )
        keystrokes = events.type == "Keystroke"
        sentences = pd.DataFrame(
            {
                "text": events.loc[keystrokes, "sentence"].dropna().unique(),
                "type": "Sentence",
                "start": 0.0,
                "duration": 1.0,  # extractors read only the events overlapping their window
                "timeline": "dummy_tl",
            }
        )
        split = self._split(sentences, splitter).set_index("text")["split"].to_dict()
        events.loc[keystrokes, "split"] = events.loc[keystrokes, "sentence"].map(split)
        return events


class PredefinedSplit(_transf.EventsTransform):
    """Assign train/test labels based on a predefined split, and optionally split train into
    validation as well.

    Parameters
    ----------
    event_type : str | None
        If provided, only split events of this type.
    test_split_query : str | None
        If provided, query used to create a test split.
    col_name : str
        Column name to use for the created split.
    valid_split_query : str | None
        If provided, query selecting the training events moved to validation,
        in place of the random ``valid_split_by`` draw.
    valid_split_ratio : float
        Ratio of the **training set** to use for validation. CAUTION: This is unlike the other
        splitter (e.g. SklearnSplit) where the validation split is a ratio of the entire dataset.
    valid_from_test : bool
        Carve the validation split out of the **test** split instead: its
        ``valid_split_by`` groups whose seeded hash score (``valid_random_state``) is
        below ``valid_split_ratio``, a ratio of the test groups. A group's split depends
        on its own value only, so the tasks of one dataset agree on the groups they
        share, and val + test stay the size of the test split.
    valid_remove_regex : str | None
        With ``valid_from_test``, matches removed from each group value before it is
        hashed (e.g. ``"^[^/]+/"``, the ``<study>/`` prefix of subject IDs, so that one
        participant in two studies of a dataset gets the same split).
    test_random_state : int | None
        Unused - for compatibility with SklearnSplit.
    """

    event_type: str | None = None
    test_split_query: str | None
    col_name: str = "split"

    valid_split_query: str | None = None
    valid_split_by: str | None = "timeline"
    valid_split_ratio: float = 0.2
    valid_random_state: int = 33
    valid_from_test: bool = False
    valid_remove_regex: str | None = None
    test_random_state: int | None = None

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        if self.valid_from_test and (
            self.valid_split_query is not None or self.valid_split_by in (None, "_index")
        ):
            raise ValueError(
                "valid_from_test draws valid_split_by groups: no valid_split_query, "
                f"and a group column (got valid_split_by={self.valid_split_by!r})"
            )

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        events = events.copy()
        if self.event_type is not None:
            unused_events = events[events.type != self.event_type]
            events = events[events.type == self.event_type]

        if self.test_split_query is not None:
            test_inds = events.query(self.test_split_query).index
            events[self.col_name] = "train"
            events.loc[test_inds, self.col_name] = "test"

        if self.col_name not in events or "test" not in events[self.col_name].values:
            raise ValueError("Predefined train/test split required.")

        if self.valid_from_test:
            test_events = events[events[self.col_name] == "test"]
            groups = test_events[self.valid_split_by].dropna().unique()
            regex = self.valid_remove_regex
            keys = {
                g: str(g) if regex is None else re.sub(regex, "", str(g)) for g in groups
            }
            valid_groups = {
                group
                for group, key in keys.items()
                if _transf.utils.hash_score(key, self.valid_random_state, "val")
                < self.valid_split_ratio
            }
            if not valid_groups:
                raise ValueError(
                    "Empty validation set, try increasing `valid_split_ratio`."
                )
            in_valid = test_events[self.valid_split_by].isin(valid_groups).to_numpy()
            events.loc[test_events.index[in_valid], self.col_name] = "val"
        elif self.valid_split_query is not None:
            train_events = events[events[self.col_name] == "train"]
            valid_inds = train_events.query(self.valid_split_query).index
            if valid_inds.empty:
                raise ValueError(
                    f"valid_split_query={self.valid_split_query!r} selects no training "
                    f"events; the test query already took "
                    f"{(events[self.col_name] == 'test').sum()} of {len(events)}"
                )
            events.loc[valid_inds, self.col_name] = "val"
        # Optionally assign random samples of train to validation split
        elif self.valid_split_by is not None:
            train_events = events[events[self.col_name] == "train"]
            if self.valid_split_by == "_index":
                if "_index" not in train_events.columns:
                    train_events = train_events.copy()
                    train_events["_index"] = range(len(train_events))
                    events.loc[train_events.index, "_index"] = train_events["_index"]
            # sorted (by string, then type): the split must not depend on the order
            # of the events; indexing keeps mixed-type values as objects
            groups = np.asarray(train_events[self.valid_split_by].dropna().unique())
            order = sorted(
                range(len(groups)),
                key=lambda i: (str(groups[i]), type(groups[i]).__name__),
            )
            train_groups = groups[order]
            train, valid = train_test_split(
                train_groups,
                test_size=self.valid_split_ratio,
                random_state=self.valid_random_state,
            )
            if len(valid) == 0:
                raise ValueError(
                    "Empty validation set, try increasing `valid_split_ratio`."
                )
            split_mapping = {
                **dict.fromkeys(train, "train"),
                **dict.fromkeys(valid, "val"),
            }
            train_events.loc[:, self.col_name] = train_events[
                self.valid_split_by
            ].replace(split_mapping)
            events.loc[train_events.index, self.col_name] = train_events[self.col_name]

        if self.event_type is not None:
            events = pd.concat([unused_events, events], ignore_index=True, axis=0)

        return events


class ChronologicalSplit(_transf.EventsTransform):
    """Assign train/val/test by onset order, independently within each group.

    Cuts each group's events into contiguous stretches: a held-out window
    holding test between two halves of val, and train over whatever lies
    either side of it.  Train therefore never abuts test, so segments that
    overlap in time cannot straddle the two.  Ratios apply to event counts,
    not to elapsed seconds.

    Parameters
    ----------
    event_type : str
        Event type to split, subclasses included.  Other rows are left
        untouched; only the trigger events' split is read downstream.
    group_by : str | list[str]
        Column(s) cut independently, one contiguous timeline per value
        (e.g. ``[timeline, code]`` cuts every label block of recordings
        whose labels come in blocks).
    query : str | None
        Only the ``event_type`` events this query selects are cut; the
        others keep their labels (e.g. ``split == 'train'`` after a
        ``PredefinedSplit`` that held out test).
    valid_split_ratio : float
        Fraction of each group's events, halved either side of test.
    test_split_ratio : float
        Fraction of each group's events, taken from the middle of the
        held-out window; ``0`` holds out val alone.
    fold : int
        How many held-out windows back from the end of the recording to cut,
        so ``0`` holds out the latest events and the windows of successive
        folds are disjoint.  80/10/10 therefore offers five folds.
    stratify_by : str | None
        Column every value of which val and test must each hold, else the
        split raises.
    col_name : str
        Column the split labels are written to.
    """

    event_type: str = "Word"
    group_by: str | list[str] = "timeline"
    query: str | None = None
    valid_split_ratio: float = pydantic.Field(
        0.1, strict=True, gt=0.0, le=1.0, allow_inf_nan=False
    )
    test_split_ratio: float = pydantic.Field(
        0.1, strict=True, ge=0.0, le=1.0, allow_inf_nan=False
    )
    fold: int = pydantic.Field(0, strict=True, ge=0)
    stratify_by: str | None = None
    col_name: str = "split"

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        total = self._held
        if total >= 1.0:
            raise ValueError(
                f"valid_split_ratio + test_split_ratio must be < 1.0 to leave a "
                f"non-empty train split, got {total}"
            )
        if (self.fold + 1) * total > 1.0 + 1e-9:
            raise ValueError(
                f"fold={self.fold} slides the held-out {total:.0%} off the start of "
                f"the recording; that window fits {int(1.0 / total)} times, so fold "
                f"must be at most {int(1.0 / total) - 1}"
            )

    @property
    def _held(self) -> float:
        return self.valid_split_ratio + self.test_split_ratio

    def _cuts(self, n: int, start: float) -> tuple[int, int, int, int]:
        half = self.valid_split_ratio / 2
        bounds = np.cumsum([start, half, self.test_split_ratio, half])
        val_start, test_start, test_end, val_end = (round(n * b) for b in bounds)
        return val_start, test_start, test_end, val_end

    def _locate(self, group: tp.Any, ordered: pd.DataFrame) -> tuple[int, int, int, int]:
        """Cut points of the window this group's fold holds out."""
        start = max(1.0 - (self.fold + 1) * self._held, 0.0)
        cuts = self._cuts(len(ordered), start)
        val_start, test_start, test_end, val_end = cuts
        if (
            test_start == val_start
            or (self.test_split_ratio > 0 and test_end == test_start)
            or val_end == test_end
            or (val_start == 0 and val_end == len(ordered))
        ):
            raise ValueError(
                f"{self.group_by}={group!r} has {len(ordered)} {self.event_type} "
                f"events, too few to cut into {1.0 - self._held:.0%} train and a "
                f"held-out {self.valid_split_ratio / 2:.1%}/"
                f"{self.test_split_ratio:.0%}/{self.valid_split_ratio / 2:.1%} "
                f"val/test/val window without an empty split"
            )
        if self.stratify_by is not None:
            column = ordered[self.stratify_by]
            val = set(column.iloc[val_start:test_start]) | set(
                column.iloc[test_end:val_end]
            )
            test = set(column.iloc[test_start:test_end])
            held = val & test if self.test_split_ratio > 0 else val
            missing = set(column.dropna()) - held
            if missing:
                raise ValueError(
                    f"{self.group_by}={group!r}: fold {self.fold}'s held-out window "
                    f"lacks {self.stratify_by} {sorted(missing)} in val or test, too "
                    f"rare or too clustered in time there; pick another fold or "
                    f"leave stratify_by unset"
                )
        return cuts

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        group_by = [self.group_by] if isinstance(self.group_by, str) else self.group_by
        for column in (*group_by, self.stratify_by):
            if column is not None and column not in events.columns:
                raise KeyError(
                    f"no {column!r} column to split on; got {sorted(events.columns)}"
                )
        events = events.copy()
        names = _etypes.EventTypesHelper(self.event_type).names
        selected = events[events.type.isin(names)]
        if self.query is not None:
            selected = selected.query(self.query)
        if selected.empty:
            raise ValueError(
                f"no {self.event_type} events to split (query={self.query!r}); got "
                f"types {sorted(events.type.unique())}"
            )
        if self.col_name not in events.columns:
            events[self.col_name] = None
        # an all-NaN column from an earlier step is float64, which rejects labels
        events[self.col_name] = events[self.col_name].astype(object)

        for group, rows in selected.groupby(self.group_by):
            ordered = rows.sort_values("start")
            val_start, test_start, test_end, val_end = self._locate(group, ordered)
            index = ordered.index
            events.loc[index, self.col_name] = "train"
            events.loc[index[val_start:val_end], self.col_name] = "val"
            events.loc[index[test_start:test_end], self.col_name] = "test"

        return events


class BalanceClassesWithinGroups(_transf.EventsTransform):
    """Keep the same number of recordings per class in every group (e.g. site x split),
    so that the group carries no information on the label.

    In each group, the class with the fewest recordings (timelines) sets the count; the
    other classes drop their surplus: first the later recordings of participants with
    several, one per participant per pass, then whole participants, participants taken
    in a seeded order. A group lacking a class is dropped. Every event of a dropped
    recording is dropped.

    Parameters
    ----------
    event_type : str
        Event type that carries the label, one per recording.
    group_by : list[str]
        Columns whose combinations are balanced (e.g. ``[site, split]``).
    label_field : str
        Column of the label.
    participant_field : str
        Column of the participant.
    seed : int
        Seed of the participants' order.
    """

    event_type: str = "Fmri"
    group_by: list[str] = ["site", "split"]
    label_field: str
    participant_field: str = "subject"
    seed: int = 33

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        names = _etypes.EventTypesHelper(self.event_type).names
        columns = [*self.group_by, self.label_field, self.participant_field, "timeline"]
        recordings = (
            events.loc[events.type.isin(names), columns]
            .drop_duplicates("timeline")
            .sort_values([self.participant_field, "timeline"])
            .reset_index(drop=True)
        )
        classes = sorted(recordings[self.label_field].dropna().unique())
        kept: list[str] = []
        for _, group in recordings.groupby(self.group_by, sort=True):
            per_class = {c: group[group[self.label_field] == c] for c in classes}
            count = min(len(rows) for rows in per_class.values())
            if count == 0:
                continue
            for rows in per_class.values():
                participants = sorted(rows[self.participant_field].unique())
                order = np.random.RandomState(self.seed).permutation(len(participants))
                timelines = {
                    participants[i]: list(
                        rows.timeline[rows[self.participant_field] == participants[i]]
                    )
                    for i in order
                }
                total = len(rows)
                trimmed = True
                while total > count and trimmed:
                    trimmed = False
                    for participant in timelines:
                        if total > count and len(timelines[participant]) > 1:
                            timelines[participant].pop()
                            total -= 1
                            trimmed = True
                for participant in list(timelines):
                    if total > count:
                        total -= len(timelines.pop(participant))
                kept.extend(t for ts in timelines.values() for t in ts)
        dropped = set(recordings.timeline) - set(kept)
        return events[~events.timeline.isin(dropped)].reset_index(drop=True)


class CropSleepRecordings(_transf.EventsTransform):
    """Keep up to max_wake_duration_min mins of wake (W) time before and after the first and last
    sleep events.
    """

    max_wake_duration_min: float = 30.0

    def crop_first_last_wake(self, evs: pd.DataFrame) -> pd.DataFrame:
        non_wake_inds = evs[evs.stage != "W"].index
        if len(non_wake_inds) == 0:
            return evs
        if non_wake_inds[0] > evs.index[0]:
            ind = np.where(evs.index == non_wake_inds[0])[0][0] - 1
            ind = evs.index[ind]
            start, duration = evs.loc[ind, ["start", "duration"]]
            assert isinstance(start, float)
            assert isinstance(duration, float)

            new_duration = min(self.max_wake_duration_min * 60.0, duration)
            evs.loc[ind, "duration"] = new_duration
            evs.loc[ind, "start"] = start + duration - new_duration

        if non_wake_inds[-1] < evs.index[-1]:
            ind = np.where(evs.index == non_wake_inds[-1])[0][0] + 1
            ind = evs.index[ind]
            start, duration = evs.loc[ind, ["start", "duration"]]
            assert isinstance(start, float)
            assert isinstance(duration, float)

            new_duration = min(self.max_wake_duration_min * 60.0, duration)
            evs.loc[ind, "duration"] = new_duration
            evs.loc[ind, "stop"] = start + new_duration

        return evs

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        sleep_events = (
            events[events.type == "SleepStage"]
            .groupby("timeline")
            .apply(self.crop_first_last_wake, include_groups=False)  # type: ignore
            .droplevel(1)
            .reset_index()
        )
        events = pd.concat(
            [
                events[events.type != "SleepStage"],
                sleep_events,
            ],
            ignore_index=True,
            axis=0,
        ).sort_values(by=["timeline", "start"])

        return events


class AddSleepOnsetTargets(_transf.EventsTransform):
    """Emit a single ``SleepOnsetMarker`` event per timeline spanning the pre-onset region.

    The marker spans ``[max(rec_start, t_onset - max_pre_n2_s), min(t_onset,
    rec_stop)]``, ``t_onset`` being the first scored N2 epoch; the segmenter tiles
    it, and :class:`~neuralbench.extractors.SleepOnsetTargetExtractor` computes
    each segment's target from its ``n2_onset``.  A timeline without N2 gets no
    marker, hence no segment.

    Markers take the ``split`` of their timeline, so this transform can run
    after the split step; it must, when ``random_start_splits`` is set.

    Parameters
    ----------
    max_pre_n2_s : float | None
        If set, the marker spans at most this many seconds before N2 onset,
        limiting how much of the target distribution sits at the cap; the
        whole pre-N2 recording when None.
    n2_stage : str
        Stage label used to identify N2 sleep in ``SleepStage.stage``.
    random_start_splits : tuple of str
        Splits whose marker starts at a uniformly random time in that span,
        leaving at least ``min_pre_n2_s`` before its end. For evaluation one
        window at a time: with a fixed start, a stateful model can read the
        target off the time elapsed since the recording began.
    min_pre_n2_s : float
        Shortest marker a random start may leave, so each recording keeps a
        segment.
    seed : int
        Combined with the timeline name, so random starts do not depend on
        row order.
    """

    max_pre_n2_s: float | None = None
    n2_stage: str = "N2"
    random_start_splits: tuple[str, ...] = ()
    min_pre_n2_s: float = 5.0
    seed: int = 0

    def _emit_for_timeline(self, evs: pd.DataFrame, timeline: str) -> pd.DataFrame:
        n2 = evs[(evs.type == "SleepStage") & (evs.stage == self.n2_stage)]
        if n2.empty:
            return pd.DataFrame()
        t_onset = float(n2["start"].min())
        eeg = evs[evs.type == "Eeg"]
        if eeg.empty:
            return pd.DataFrame()
        rec_start = float(eeg["start"].min())
        rec_stop = float(eeg["stop"].max())
        t0 = max(rec_start, 0.0)
        if self.max_pre_n2_s is not None:
            t0 = max(t0, t_onset - self.max_pre_n2_s)
        t_stop = min(t_onset, rec_stop)
        if t_stop <= t0:
            return pd.DataFrame()
        marker = dict(type="SleepOnsetMarker", n2_onset=t_onset)
        if "split" in evs.columns:
            splits = evs.split.dropna().unique()
            if len(splits) != 1:
                raise ValueError(
                    f"Timeline {timeline!r} has splits {list(splits)}; markers need "
                    "one split per timeline (split by subject or timeline)."
                )
            marker["split"] = splits[0]
            if splits[0] in self.random_start_splits and t_stop - self.min_pre_n2_s > t0:
                rng = np.random.default_rng([self.seed, zlib.crc32(timeline.encode())])
                t0 = rng.uniform(t0, t_stop - self.min_pre_n2_s)
        return pd.DataFrame([dict(marker, start=t0, duration=t_stop - t0, stop=t_stop)])

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        if self.random_start_splits and "split" not in events.columns:
            raise ValueError(
                "random_start_splits needs a 'split' column; place "
                f"{type(self).__name__} after the split step of the study chain."
            )
        new_rows_per_tl: list[pd.DataFrame] = []
        for timeline, group in events.groupby("timeline", sort=False):
            emitted = self._emit_for_timeline(group, str(timeline))
            if emitted.empty:
                continue
            emitted["timeline"] = timeline
            new_rows_per_tl.append(emitted)
        if not new_rows_per_tl:
            return events
        new_rows = pd.concat(new_rows_per_tl, ignore_index=True)
        return pd.concat([events, new_rows], ignore_index=True, axis=0)


class CropTimelines(_transf.EventsTransform):
    """Crop neuro timelines.

    Moves the selected events' ``start`` (their place on the timeline) and
    shortens their ``duration``.  It does not change ``offset``, where a
    file-backed event (``Eeg``, ``Meg``, ``Ieeg``, ...) starts reading its file,
    so ``start_offset_s`` skips no data at the beginning of the file: with
    ``start_offset_s=60`` and ``max_duration_s=120``, the data read is the
    file's first 120 s, placed at 60-180 s on the timeline.  Unselected events
    keep their times: with ``event_type=None`` every event moves together (they
    stay aligned with the data) and every duration shrinks by
    ``start_offset_s``.

    Parameters
    ----------
    event_type : str | None
        If provided, only crop events of this type.
    start_offset_s : float | None
        If provided, added to the events' ``start`` and subtracted from their
        ``duration`` (``offset`` unchanged, see above).
    max_duration_s : float | None
        If provided, cap the event at this duration.
    """

    event_type: str | None = None
    start_offset_s: float | None = None
    max_duration_s: float | None = None

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        events = events.copy()
        if self.event_type is not None:
            sel_events = events[events.type == self.event_type]
        else:
            sel_events = events

        if self.start_offset_s is not None:
            sel_events.loc[:, "start"] += self.start_offset_s
            sel_events.loc[:, "duration"] -= self.start_offset_s
        if self.max_duration_s is not None:
            sel_events.loc[:, "duration"] = np.minimum(
                sel_events.duration.to_numpy(), self.max_duration_s
            )
        events.update(sel_events)

        if (sel_events["duration"] <= 0).any():
            raise ValueError(
                "Cropping timelines resulted in non-positive duration for some events. "
                "Check that `start_offset_s` is not larger than the shortest event duration."
            )

        return events


class AddOnsetEvents(_transf.EventsTransform):
    """Add one ``Event`` per distinct onset of ``event_types``, copied from its longest event.

    Triggering on ``Event`` instead of on ``event_types`` yields one segment per onset
    when several events share it, while extractors still see every event.

    Parameters
    ----------
    event_types : list of str
        Event types whose onsets are marked.
    """

    event_types: list[str]

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        selected = events[events.type.isin(self.event_types)]
        longest_first = selected.sort_values("duration", ascending=False, kind="stable")
        onsets = longest_first.drop_duplicates(["timeline", "start"]).assign(type="Event")
        return pd.concat([events, onsets], ignore_index=True)


class OffsetEvents(_transf.EventsTransform):
    """Offset selected events by specified amounts.

    Parameters
    ----------
    query: str
        Query to select events to offset.
    start_offset: float | None = None
        Offset to apply starting from the start of the event.
    end_offset: float | None = None
        Offset to apply starting from the end of the event.
    start_offset_from_end: float | None = None
        Offset to apply starting from the end of the event.
    end_offset_from_start: float | None = None
        Offset to apply starting from the start of the event.
    """

    query: str
    start_offset: float | None = None
    end_offset: float | None = None
    start_offset_from_end: float | None = None
    end_offset_from_start: float | None = None

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)

        if self.start_offset is not None and self.start_offset_from_end is not None:
            raise ValueError("Cannot specify both start_offset and start_offset_from_end")
        if self.end_offset is not None and self.end_offset_from_start is not None:
            raise ValueError("Cannot specify both end_offset and end_offset_from_start")

        if (
            self.start_offset is None
            and self.start_offset_from_end is None
            and self.end_offset is None
            and self.end_offset_from_start is None
        ):
            msg = "At least one of start_offset, start_offset_from_end, end_offset, or "
            msg += "end_offset_from_start must be specified"
            raise ValueError(msg)

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        for _, group in events.groupby("timeline"):
            min_tl_start, max_tl_stop = group.start.min(), group.stop.max()
            sel_events = group.query(self.query)

            if self.start_offset is not None:
                new_start = sel_events.start + self.start_offset
            elif self.start_offset_from_end is not None:
                new_start = sel_events.stop + self.start_offset_from_end
            else:
                new_start = sel_events.start
            events.loc[sel_events.index, "start"] = np.maximum(min_tl_start, new_start)

            if self.end_offset is not None:
                new_stop = sel_events.stop + self.end_offset
            elif self.end_offset_from_start is not None:
                new_stop = sel_events.start + self.end_offset_from_start
            else:
                new_stop = sel_events.stop
            events.loc[sel_events.index, "stop"] = np.minimum(max_tl_stop, new_stop)

            events.loc[sel_events.index, "duration"] = (
                events.loc[sel_events.index, "stop"]
                - events.loc[sel_events.index, "start"]
            )

        if any(events.duration <= 0):
            msg = (
                "Offsetting events resulted in negative or zero duration for some events."
            )
            raise ValueError(msg)

        return events


class CenterWindows(_transf.EventsTransform):
    """Replace each selected event by a fixed-length window on its midpoint.

    A window that would leave its timeline's ``within`` event slides back
    inside it, so an event at a recording's edge keeps its sample.

    Parameters
    ----------
    event_types : str | tuple of str
        Event types to recentre, subclasses included.
    duration : float
        Window length, in seconds.
    within : str
        Event type bounding each timeline, typically the neural recording.
    """

    event_types: str | tuple[str, ...] = "Hfo"
    duration: float = pydantic.Field(gt=0)
    within: str = "Ieeg"

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        selected = _selected(events, self.event_types, f"recentre {self.event_types}")
        bound = events[events.type == self.within]
        rows = events[selected]
        lo = bound.groupby("timeline").start.min().reindex(rows.timeline).to_numpy()
        stop = bound.start + bound.duration
        hi = stop.groupby(bound.timeline).max().reindex(rows.timeline).to_numpy()
        too_short = ~(hi - lo >= self.duration)
        if too_short.any():
            raise ValueError(
                f"{too_short.sum()} {self.event_types} events sit on timelines whose "
                f"{self.within} is missing or shorter than the {self.duration} s "
                f"window, e.g. {rows.timeline[too_short].iloc[0]!r}"
            )
        mid = (rows.start + rows.duration / 2).to_numpy()
        events = events.copy()
        events.loc[selected, "start"] = np.clip(
            mid - self.duration / 2, lo, hi - self.duration
        )
        events.loc[selected, "duration"] = self.duration
        if "stop" in events:
            events["stop"] = events.start + events.duration
        return events


class DropWindowsBeyondRecording(_transf.EventsTransform):
    """Drop trigger events whose window ends after the end of their recording.

    Neuro extractors zero-pad the part of a window that runs past the end of the
    recording; this removes those windows instead. The window of an ``event_type``
    event spans ``[start + window_start, start + window_start + window_duration]``,
    i.e. the task's ``start`` and ``duration`` (plus the neuro extractor's ``offset``,
    if any). Events of timelines without a ``recording_type`` event are kept.

    Parameters
    ----------
    event_type : str
        Type of the trigger events to filter.
    window_start : float
        Start of the window relative to each trigger, in seconds.
    window_duration : float
        Duration of the window, in seconds.
    recording_type : str
        Type of the recording events that bound each timeline.
    """

    event_type: str
    window_start: float
    window_duration: float
    recording_type: str = "Fmri"

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        recordings = events[events.type == self.recording_type]
        recording_end = (
            (recordings.start + recordings.duration).groupby(recordings.timeline).min()
        )
        window_end = events.start + self.window_start + self.window_duration
        beyond = (events.type == self.event_type) & (
            window_end > events.timeline.map(recording_end) + 1e-6
        )
        return events[~beyond]


class SplitTimelinesByEvent(_transf.EventsTransform):
    """Give each selected event a timeline of its own, with a copy of its timeline's other events.

    The segmenter refuses two triggers of one type starting together on a
    timeline. A timeline holding no selected event is dropped.

    Parameters
    ----------
    event_types : str | tuple of str
        Event types to isolate, subclasses included.
    """

    event_types: str | tuple[str, ...] = "Hfo"

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        selected = _selected(events, self.event_types, f"isolate {self.event_types}")
        origin = events.timeline[selected].astype(str)
        new = origin + ":" + origin.groupby(origin).cumcount().astype(str)
        isolated = events[selected].assign(timeline=new.to_numpy())
        pairs = pd.DataFrame({"timeline": origin.to_numpy(), "_isolated": new.to_numpy()})
        copies = (
            events[~selected]
            .astype({"timeline": str})
            .merge(pairs, on="timeline")
            .drop(columns="timeline")
            .rename(columns={"_isolated": "timeline"})
        )
        return pd.concat([copies, isolated], ignore_index=True)


class SubsampleTrainVal(_transf.EventsTransform):
    """Keep a fraction of the train and validation splits, relabelling the rest
    ``"unused"``; test is untouched.

    Drives the ``train_qty`` sweep, as a step appended to ``data.study`` after
    its split. Units are drawn along ``split_by``, the grouping the split used:
    individual rows for ``"_index"``, drawn per event type so that the task
    triggers lose the same fraction whatever their type (stratified on
    ``stratify_by`` when it is set and feasible), whole groups otherwise.
    Rows that are not triggers carry no split downstream, so relabelling some
    of them is harmless.

    Parameters
    ----------
    fraction : float
        Fraction of train and validation units to keep, in ``(0, 1]``.
    split_by : str
        Column whose unique values are the units, or ``"_index"`` for rows.
    event_types : str or list of str or None
        Event types to subsample; ``None`` for every type.
    stratify_by : str or None
        Column whose class balance a row-wise draw keeps.
    random_state : int
        Seed of the draw.
    min_val_units : int
        Fewest validation units kept (per event type for row-wise draws), so
        that early stopping and checkpoint selection never run on a handful of
        examples. A validation split under it is kept whole.
    """

    fraction: float = pydantic.Field(..., gt=0.0, le=1.0)
    split_by: str = "_index"
    event_types: str | list[str] | None = None
    stratify_by: str | None = None
    random_state: int = 33
    min_val_units: int = pydantic.Field(50, ge=1)

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        if "split" not in events.columns:
            raise ValueError("SubsampleTrainVal requires a 'split' column.")
        if self.stratify_by is not None and self.stratify_by not in events.columns:
            raise ValueError(
                f"stratify_by {self.stratify_by!r} not found in events columns."
            )
        # draw on positions, as the index may hold duplicates (e.g. after a concat);
        # the output is re-indexed by the events standardization anyway
        events = events.reset_index(drop=True)
        drawn = pd.Series(True, index=events.index)
        if self.event_types is not None:
            types = (
                [self.event_types]
                if isinstance(self.event_types, str)
                else self.event_types
            )
            drawn = events["type"].isin(types)
        for split, floor in {"train": 1, "val": self.min_val_units}.items():
            selected = drawn & (events["split"] == split)
            if self.split_by != "_index":
                groups = events[self.split_by]
                units = np.asarray(groups[selected].dropna().unique())
                keep = self._draw(units, None, floor)
                events.loc[selected & ~groups.isin(keep), "split"] = "unused"
                continue
            kept: list[tp.Any] = []
            for _, rows in events[selected].groupby("type", observed=True):
                labels = None
                if self.stratify_by is not None:
                    labels = rows[self.stratify_by].to_numpy()
                    # the label can sit on other events (e.g. windowed artifact
                    # triggers), and never sits on the recording rows
                    if pd.isna(labels).any():
                        labels = None
                kept.extend(self._draw(np.asarray(rows.index), labels, floor))
            events.loc[selected & ~events.index.isin(kept), "split"] = "unused"
        return events

    def _draw(
        self, units: np.ndarray, labels: np.ndarray | None, floor: int
    ) -> np.ndarray:
        # round half up, so that the same fraction rounds alike whatever the count
        n_keep = max(floor, int(np.floor(self.fraction * len(units) + 0.5)))
        if n_keep >= len(units):
            return units
        try:
            keep, _ = train_test_split(
                units, train_size=n_keep, random_state=self.random_state, stratify=labels
            )
        except ValueError:  # too few rows per class for a stratified draw
            if labels is None:
                raise
            LOGGER.warning(
                "SubsampleTrainVal: too few rows per %r class for a stratified "
                "draw of %d/%d, drawing unstratified.",
                self.stratify_by,
                n_keep,
                len(units),
            )
            keep, _ = train_test_split(
                units, train_size=n_keep, random_state=self.random_state
            )
        return keep


class NoiseInjection(ns.Step):
    """Batch transform adding white Gaussian noise at ``target_snr_db`` to each sample
    of the main output.

    Drives the ``snr`` sweep, as ``data.neuro.batch_transform``. Unlike an
    augmentation it degrades the data, so :class:`~neuralbench.data.Data` keeps
    it on the validation and test splits too.

    The noise of a sample is drawn from ``seed`` and a hash of the sample, so a
    segment gets the same noise in every epoch and run, on every split (overlapping
    segments get independent noise on the samples they share). The noise level is
    set from the RMS over the channels of the sample that carry signal; a channel
    that is zero throughout the sample (the zero padding of iEEG's per-recording
    batches, a flat reference) gets no noise. ``seed=None`` draws fresh noise at
    every call instead, which also makes it act as a noise augmentation on the
    train split.

    The hash is taken on the tensor this step receives, so in a chain it must come
    before any stochastic transform (e.g. augmentations, which also only run on
    the train split): after one, the train noise changes at every epoch and differs
    from that of the same segment on validation and test.

    With ``band`` (Hz) and ``frequency``, the sampling rate of the input (its last
    axis), the SNR is that of the signal's ``[0, band]`` part, and the noise has
    the same spectral density at any sampling rate: white up to the Nyquist
    frequency, with ``band / Nyquist`` of its power in ``[0, band]``. Models that
    read the same recordings at different rates then get the same noise in the
    band they share, rather than the same total noise spread over their own
    bandwidth. A ``band`` at or above the Nyquist frequency is the whole signal.
    :data:`BANDS` holds each device's band, which
    :func:`~neuralbench.sweep.resolve_task_levels` sets with the model's rate.

    With ``rescale``, each noisy sample is scaled back to the RMS of the clean one,
    as the scaling of a noisy recording would: the model sees inputs of their usual
    amplitude in which the signal is weaker, instead of inputs many times larger
    than any it was trained on (about 8 times at -18 dB), which a frozen encoder
    never saw. The ``snr`` sweep sets it; it is not the default, so that the cache
    uids of runs made without it, which leave defaults out, keep naming them.
    """

    #: the band of each device, which every model of the device samples: the lower
    #: of its default low-pass cutoff and its models' lowest Nyquist frequency
    #: (MEG-XL's 25 Hz on MEG, Brant's 125 Hz on iEEG)
    BANDS: tp.ClassVar[dict[str, float]] = {
        "eeg": 60.0,
        "meg": 25.0,
        "ieeg": 125.0,
        "fmri": 0.5,
        "fnirs": 0.5,
    }

    target_snr_db: float
    seed: int | None = pydantic.Field(33, ge=0)
    band: float | None = pydantic.Field(None, gt=0)
    frequency: float | None = pydantic.Field(None, gt=0)
    rescale: bool = False

    def _run(self, outputs: bt.Outputs) -> bt.Outputs:
        x = bt.stack(outputs[""])
        # non-finite values (e.g. NaN outside the cortex of a flat map) stay as they are
        finite = torch.isfinite(x)
        signal = torch.where(finite, x, torch.zeros_like(x))
        within = tuple(range(2, x.ndim))  # the axes of one channel
        live = (signal != 0).any(dim=within, keepdim=True) if within else signal != 0
        sample = tuple(range(1, x.ndim))
        n_values = (live & finite).sum(dim=sample, keepdim=True)
        reference, gain = signal, 1.0
        if self.band is not None and self.frequency is not None:
            nyquist = self.frequency / 2
            if self.band < nyquist:
                n_times = x.shape[-1]
                spectrum = torch.fft.rfft(signal.float(), dim=-1)
                freqs = torch.fft.rfftfreq(n_times, d=1 / self.frequency, device=x.device)
                kept = spectrum * (freqs <= self.band)
                reference = torch.fft.irfft(kept, n=n_times, dim=-1)
                gain = (nyquist / self.band) ** 0.5
        power = reference.pow(2).sum(dim=sample, keepdim=True)
        rms = (power / n_values.clamp(min=1)).sqrt().to(x.dtype)
        if self.seed is None:
            noise = torch.randn_like(x)
        else:
            noise = torch.stack([_frozen_noise(s, self.seed) for s in x])
        noisy = x + noise * live * rms * gain * 10 ** (-self.target_snr_db / 20)
        if self.rescale:
            clean, dirty = (
                (t.pow(2).sum(dim=sample, keepdim=True) / n_values.clamp(min=1)).sqrt()
                for t in (signal, torch.where(finite, noisy, torch.zeros_like(x)))
            )
            noisy = noisy * (clean / dirty.clamp(min=torch.finfo(dirty.dtype).tiny))
        return outputs | {"": torch.where(finite, noisy, x)}


def _frozen_noise(sample: torch.Tensor, seed: int) -> torch.Tensor:
    """Standard normal noise shaped like ``sample``, drawn from ``seed`` and its values."""
    values = sample.detach().cpu().numpy()
    rng = np.random.default_rng([seed, zlib.crc32(values.tobytes())])
    noise = rng.standard_normal(values.shape, dtype=np.float32)
    return torch.from_numpy(noise).to(device=sample.device, dtype=sample.dtype)


class ChannelSubset(ns.Step):
    """Keep ``n`` spatially uniform sensor sites of each recording, as
    ``data.channel_positions.batch_transform``: models then get those channels only.

    The sites of each recording are picked once, by :func:`with_channel_subset` in
    :meth:`~neuralbench.data.Data.prepare`, on the 3D head-frame positions of its
    channels, unnormalized, whatever the rest of the ``data.channel_positions``
    config of the model (``layout_or_montage_name``, ``normalize``, ``factor``,
    ``n_spatial_dims``, ``MegChannelPositions``...): at a given ``n``, every model
    gets the same channels. The dataset it returns drops the other channels from
    ``neuro`` and every per-channel field, in all the loaders built on it, the
    fit-once baselines' included.

    Sensors at one position form a site (e.g. the magnetometer and two gradiometers
    of a Neuromag triplet), and a site keeps all its sensors. The sites are split
    into ``n`` k-means clusters and the site nearest each center is kept; every
    site is kept when ``n`` covers them all. Sensors without a position are never
    kept.

    Parameters
    ----------
    n : int
        Number of sensor sites kept.
    projection : "azimuthal" or "3d"
        Space of the k-means. ``"azimuthal"`` clusters the azimuthal equidistant
        projection of the positions about the center of the sphere fitting them
        best, as in MNE layouts, for sensors around the head (EEG, MEG): on raw 3D
        positions a "top" cluster leaves the back of the head empty. ``"3d"``
        clusters the positions, e.g. for sEEG contacts.
    """

    n: int = pydantic.Field(..., ge=1)
    projection: tp.Literal["azimuthal", "3d"] = "azimuthal"

    def _run(self, outputs: bt.Outputs) -> bt.Outputs:
        raise RuntimeError(
            "ChannelSubset is applied by the dataset of Data.prepare "
            "(with_channel_subset), not by the channel_positions extractor"
        )

    def pick(self, positions: torch.Tensor) -> list[int]:
        """Rows of the kept channels, given their ``(n_channels, 3)`` positions,
        ``ChannelPositions.INVALID_VALUE`` where unknown."""
        invalid = ns.extractors.ChannelPositions.INVALID_VALUE
        locs = positions.double().numpy().copy()
        locs[(positions == invalid).all(dim=1).numpy()] = np.nan
        return list(_uniform_sites(locs.tobytes(), 3, self.n, self.projection))


@functools.lru_cache(maxsize=256)  # recordings sharing a montage share their sites
def _uniform_sites(
    locs_bytes: bytes, n_dims: int, n: int, projection: str
) -> tuple[int, ...]:
    """Rows of the channels of the ``n`` sites nearest the k-means centers, given
    the ``(n_channels, n_dims)`` float64 positions, NaN where unknown."""
    locs = np.frombuffer(locs_bytes).reshape(-1, n_dims)
    known = np.flatnonzero(np.isfinite(locs).all(axis=1))
    if not len(known):
        raise ValueError("No channel position to pick sensor sites from")
    sites, site_of = np.unique(locs[known].round(4), axis=0, return_inverse=True)
    if n >= len(sites):
        return tuple(int(i) for i in known)
    points = sites
    if projection == "azimuthal" and n_dims == 3:
        design = np.column_stack([2 * sites, np.ones(len(sites))])
        centre = np.linalg.lstsq(design, (sites**2).sum(axis=1), rcond=None)[0][:3]
        rel = sites - centre
        norm = np.linalg.norm(rel, axis=1).clip(min=1e-12)
        polar = np.arccos(np.clip(rel[:, 2] / norm, -1, 1))
        azimuth = np.arctan2(rel[:, 1], rel[:, 0])
        points = np.stack([polar * np.cos(azimuth), polar * np.sin(azimuth)], axis=1)
    kmeans = KMeans(n_clusters=n, n_init=10, random_state=0).fit(points)
    kept = set()
    for cluster, centroid in enumerate(kmeans.cluster_centers_):
        members = np.flatnonzero(kmeans.labels_ == cluster)
        kept.add(members[np.argmin(((points[members] - centroid) ** 2).sum(axis=1))])
    return tuple(int(i) for i, site in zip(known, site_of.ravel()) if site in kept)


def _steps(transform: ns.Step | None) -> list[ns.Step]:
    """The steps of a batch transform: those of a chain, or the step itself."""
    if isinstance(transform, ns.Chain):
        return list(transform._step_sequence())  # type: ignore[arg-type]
    return [] if transform is None else [transform]


def _chained(steps: list[ns.Step]) -> ns.Step | None:
    """The batch transform running *steps*: None, the step, or their chain."""
    if len(steps) > 1:
        return ns.Chain(steps=steps)
    return steps[0] if steps else None


#: Batch fields of one row per channel, which keep the channels :class:`ChannelSubset`
#: keeps, and the value filling the others
CHANNEL_FIELDS: dict[str, float] = {
    "neuro": 0.0,
    "channel_positions": ns.extractors.ChannelPositions.INVALID_VALUE,
    "channel_types": ns.extractors.ChannelType.INVALID_VALUE,
    "channel_regions": ns.extractors.ChannelRegions.INVALID_VALUE,
    "channel_spectra": ns.extractors.ChannelSpectra.INVALID_VALUE,
}


def with_channel_subset(dataset: ns.SegmentDataset) -> ns.SegmentDataset:
    """``dataset`` as a :class:`ChannelSubsetDataset` when its ``channel_positions``
    carries a :class:`ChannelSubset`, unchanged otherwise.

    The model's montage (``layout_or_montage_name``) only stands in for recordings
    without positions. With ``channel_order="unique"``, every recording keeps the
    same channels, picked among those all recordings have, on their mean
    positions; with ``"per_recording"`` (e.g. iEEG implants), each keeps sites of
    its own. Channels flat over the first seconds of the recordings, e.g. the
    reference electrode of an EGI net, are never kept, unless all are.
    """
    positions = dataset.extractors.get("channel_positions")
    steps = _steps(getattr(positions, "batch_transform", None))
    subsets = [step for step in steps if isinstance(step, ChannelSubset)]
    if not subsets:
        return dataset
    if len(subsets) > 1:
        raise ValueError(f"data.channel_positions has several ChannelSubset: {subsets}")
    (subset,) = subsets
    positions = tp.cast(ns.extractors.ChannelPositions, positions)
    neuro = tp.cast(ns.extractors.MneRaw, dataset.extractors["neuro"])
    from .extractors import TriggerChannelIeeg  # which uses events defined here

    if isinstance(neuro, TriggerChannelIeeg):
        raise ValueError(
            "ChannelSubset keeps channels of each recording, but TriggerChannelIeeg "
            "emits one channel per segment: leave this task out of the channels sweep"
        )
    own = ns.extractors.ChannelPositions(n_spatial_dims=3, normalize=None).build(neuro)
    montage = None
    name = positions.layout_or_montage_name
    try:
        mne.channels.make_standard_montage(name)
    except (TypeError, ValueError):  # None or a 2D layout
        name = None
    if name is not None:
        montage = ns.extractors.ChannelPositions(
            n_spatial_dims=3, normalize=None, layout_or_montage_name=name
        ).build(neuro)
    events = tp.cast(
        list[_etypes.MneRaw], extract_events(dataset.segments, types=neuro.event_types)
    )
    recordings = {e.study_relative_path(): e for e in events}
    invalid = ns.extractors.ChannelPositions.INVALID_VALUE
    kept: list[int] | dict[str, list[int]]
    if neuro.channel_order == "per_recording":
        kept = {}
        for key, event in recordings.items():
            rows = _head_positions(own, montage, event).clone()
            valid = (rows != invalid).any(dim=-1)
            rows[~_without_flat(valid, _flat_channels(neuro, event))] = invalid
            kept[key] = subset.pick(rows)
    else:
        rows = torch.stack(
            [_head_positions(own, montage, e) for e in recordings.values()]
        )
        # a reference electrode recorded as zeros is flat in every recording
        sample = list(recordings.values())[:: max(1, len(recordings) // 8)][:8]
        flat = torch.stack([_flat_channels(neuro, e) for e in sample]).all(dim=0)
        shared = _without_flat((rows != invalid).any(dim=-1).all(dim=0), flat)
        if not shared.any():
            raise ValueError(
                "ChannelSubset: no channel has a position in every recording; with "
                "recordings of their own channels, set channel_order='per_recording'"
            )
        kept = subset.pick(torch.where(shared[:, None], rows.mean(dim=0), invalid))
    # the dataset applies the subset: the extractor keeps its other batch transforms
    rest = _chained([step for step in steps if step is not subset])
    extractors = dict(dataset.extractors)
    extractors["channel_positions"] = positions.model_copy(
        update={"batch_transform": rest}
    )
    ch_names = None
    if isinstance(kept, list):
        names = {slot: name for name, slot in neuro._channels.items()}
        ch_names = [names[slot] for slot in kept]
    out = ChannelSubsetDataset(
        extractors,
        dataset.segments,
        kept=kept,
        event_types=neuro.event_types,
        ch_names=ch_names,
        remove_incomplete_segments=dataset.remove_incomplete_segments,
    )
    LOGGER.info(
        "ChannelSubset(n=%d) keeps up to %d channels of %d recordings: %s",
        subset.n,
        out.width,
        len(recordings),
        out.ch_names,
    )
    return out


def _head_positions(
    own: ns.extractors.ChannelPositions,
    montage: ns.extractors.ChannelPositions | None,
    event: _etypes.MneRaw,
) -> torch.Tensor:
    """Positions of the channel slots of ``event``: its own, or those of the standard
    montage when it has none."""
    try:
        rows = own.get_static(event)
    except (RuntimeError, ValueError):  # no channel position in the recording
        if montage is None:
            raise
        return montage.get_static(event)
    if montage is not None and (rows == own.INVALID_VALUE).all():
        return montage.get_static(event)
    return rows


def _flat_channels(neuro: ns.extractors.MneRaw, event: _etypes.MneRaw) -> torch.Tensor:
    """Channel rows of ``neuro`` that are flat over the first 10 s of ``event``: their
    standard deviation, before the scaler, is below 1e-6 of the median over the
    channels. A constant channel is then flat whatever the model's preprocessing,
    though a high-pass leaves rounding errors of it, which a scaler blows up."""
    duration = min(10.0, float(event.duration))
    x = neuro([event], start=event.start, duration=duration, trigger=event)
    std = x.double().std(-1).nan_to_num(nan=0.0)
    ta = next(neuro._get_data([event]))
    scale = ta.header.get("scaler_scale")
    if scale is not None:  # x = x_scaled * scale + center
        slots = neuro._get_channels(ta.ch_names)
        std[slots] *= torch.as_tensor(scale, dtype=std.dtype)
    signal = std[std > 0]
    if not len(signal):
        return torch.ones_like(std, dtype=torch.bool)
    return std <= 1e-6 * signal.median()


def _without_flat(valid: torch.Tensor, flat: torch.Tensor) -> torch.Tensor:
    """The ``valid`` channels that are not ``flat``, or all of them when they all are,
    e.g. in a recording starting with a silent stretch."""
    kept = valid & ~flat
    return kept if kept.any() else valid


class ChannelSubsetDataset(ns.SegmentDataset):
    """:class:`~neuralset.SegmentDataset` whose batches keep only the ``kept``
    channels (:func:`with_channel_subset`), in ``neuro`` and every per-channel
    field (:data:`CHANNEL_FIELDS`), for every loader built on it.

    ``kept`` lists the channel slots every recording keeps (``channel_order=
    "unique"``), which ``ch_names`` names; or, by recording (``"per_recording"``),
    the channels of each, which then come first in slot order, padded to ``width``,
    the most a recording keeps, and ``ch_names`` is None.
    """

    def __init__(
        self,
        extractors: tp.Mapping[str, tp.Any],
        segments: ns.segments.SegmentList,
        *,
        kept: list[int] | dict[str, list[int]],
        event_types: str,
        ch_names: list[str] | None = None,
        remove_incomplete_segments: bool = False,
    ) -> None:
        super().__init__(
            extractors, segments, remove_incomplete_segments=remove_incomplete_segments
        )
        self.kept = kept
        self.event_types = event_types  # of the neuro events
        self.ch_names = ch_names
        if isinstance(kept, dict):
            self.width = max(len(rows) for rows in kept.values())
        else:
            self.width = len(kept)

    def collate_fn(self, batches: list[ns.dataloader.Batch]) -> ns.dataloader.Batch:
        batch = super().collate_fn(batches)
        if not batch.segments or "neuro" not in batch.data:
            return batch  # e.g. the targets of a fit-once baseline
        data = dict(batch.data)
        for key, fill in CHANNEL_FIELDS.items():
            if key in data:
                data[key] = self._subset(data[key], batch.segments, fill)
        return ns.dataloader.Batch(data=data, segments=batch.segments)

    def _subset(
        self, x: torch.Tensor, segments: tp.Sequence[ns.segments.Segment], fill: float
    ) -> torch.Tensor:
        if not isinstance(self.kept, dict):
            return x[:, self.kept]
        out = x.new_full((x.shape[0], self.width, *x.shape[2:]), fill)
        for row, sample, segment in zip(out, x, segments):
            (event,) = extract_events(segment.ns_events, types=self.event_types)
            rows = self.kept[tp.cast(_etypes.MneRaw, event).study_relative_path()]
            row[: len(rows)] = sample[rows]
        return out

    def _subselect(self, idx: np.ndarray) -> "ChannelSubsetDataset":
        return ChannelSubsetDataset(
            self.extractors,
            self.segments[idx],
            kept=self.kept,
            event_types=self.event_types,
            ch_names=self.ch_names,
            remove_incomplete_segments=self.remove_incomplete_segments,
        )


class SpatialSubset(ns.Step):
    """Batch transform of an fMRI ``data.neuro`` keeping a ``fraction`` of its spatial
    units (surface vertices, regions or voxels), spread over the brain, and zeroing
    the others.

    Drives the ``spatial`` sweep, the fMRI counterpart of ``channels``. Units are
    zeroed rather than dropped because surface and region models expect their whole
    layout (SiT's icosphere patches, the parcellations of the foundation models);
    for a model whose first layer is linear, a zeroed unit is a dropped one. Every
    recording of a space has the same units, so every sample keeps the same ones:

    - fsaverage surfaces (both hemispheres stacked): the vertices of the icosphere
      level nearest the fraction, on each hemisphere. fsaverage meshes are nested
      icosphere subdivisions: the first ``10 * 4**k + 2`` vertices of a hemisphere
      are its k-th icosphere, whatever ``SurfaceProjector.spatial_downsampling``.
    - regions of an ``AtlasProjector`` or a ``CiftiParcelAverageProjector``: those
      whose centers (in MNI space) are nearest the k-means centers of all region
      centers.
    - anything else (volumes, the fs_LR 32k cortex of a ``CiftiProjector``, other
      projections): a random subset drawn from ``seed``.

    Parameters
    ----------
    fraction : float
        Fraction of the units kept.
    projection : BaseFmriProjector or None
        The projection of ``data.neuro``, whose regions are picked on their centers;
        :func:`~neuralbench.sweep.resolve_task_levels` copies it from
        ``data.neuro.projection``.
    seed : int
        Seed of the random subset.
    """

    fraction: float = pydantic.Field(..., gt=0, le=1)
    projection: ns.extractors.BaseFmriProjector | None = None
    seed: int = 0

    _masks: dict[tuple[int, ...], torch.Tensor] = pydantic.PrivateAttr(
        default_factory=dict
    )

    def _run(self, outputs: bt.Outputs) -> bt.Outputs:
        x = bt.stack(outputs[""])
        shape = tuple(x.shape[1:-1])  # spatial axes, between the batch and time
        if shape not in self._masks:
            self._masks[shape] = torch.from_numpy(self._kept(shape))
        mask = self._masks[shape].to(device=x.device, dtype=x.dtype)
        return outputs | {"": x * mask[None, ..., None]}

    def _kept(self, shape: tuple[int, ...]) -> np.ndarray:
        """Boolean mask of the kept units, of the given spatial shape."""
        n_units = int(np.prod(shape))
        n_kept = max(1, round(self.fraction * n_units))
        keep = np.zeros(n_units, dtype=bool)
        if len(shape) == 1:
            n_hemi = n_units // 2
            sizes = ns.extractors.neuro.FSAVERAGE_SIZES.values()
            if n_units % 2 == 0 and n_hemi in sizes:
                levels = [10 * 4**k + 2 for k in range(9) if 10 * 4**k + 2 <= n_hemi]
                log_fraction = np.log(self.fraction)
                n = min(levels, key=lambda m: abs(np.log(m / n_hemi) - log_fraction))
                keep[:n] = keep[n_hemi : n_hemi + n] = True
                return keep
            centres = _region_centres(self.projection, n_units)
            if centres is not None:
                locs = np.ascontiguousarray(centres, dtype=np.float64)
                keep[list(_uniform_sites(locs.tobytes(), 3, n_kept, "3d"))] = True
                return keep
        if self.projection is not None:
            LOGGER.warning(
                "SpatialSubset: no region centers of %s for %s units; keeping a "
                "random subset",
                type(self.projection).__name__,
                shape,
            )
        rng = np.random.default_rng(self.seed)
        keep[rng.choice(n_units, n_kept, replace=False)] = True
        return keep.reshape(shape)


def _region_centres(
    projection: ns.extractors.BaseFmriProjector | None, n_regions: int
) -> np.ndarray | None:
    """``(n_regions, 3)`` MNI centers of the regions ``projection`` returns, in its
    order; None when they are not known."""
    if isinstance(projection, ns.extractors.AtlasProjector):
        centres = _atlas_centres(projection)
    elif isinstance(projection, ns.extractors.CiftiParcelAverageProjector):
        centres = projection.project(_grayordinate_positions(projection))
    else:
        return None
    return centres if len(centres) == n_regions else None


def _atlas_centres(projection: ns.extractors.AtlasProjector) -> np.ndarray:
    """Centers of the regions of a volumetric atlas: of the voxels of each label, in
    ascending label order as ``NiftiLabelsMasker`` returns them, or weighted by each
    map of a probabilistic atlas."""
    import nibabel as nib

    maps = projection.get_atlas().maps
    img: tp.Any = maps if hasattr(maps, "affine") else nib.load(maps)
    data = np.asarray(img.dataobj)
    ijk = np.indices(data.shape[:3]).reshape(3, -1).T
    xyz = nib.affines.apply_affine(img.affine, ijk)
    if data.ndim == 4:
        weights = np.clip(data.reshape(-1, data.shape[3]), 0, None)
        return (weights.T @ xyz) / weights.sum(axis=0)[:, None]
    labels = np.rint(data.reshape(-1)).astype(int)
    values, index = np.unique(labels, return_inverse=True)
    counts = np.bincount(index)
    sums = np.stack([np.bincount(index, weights=xyz[:, d]) for d in range(3)], axis=1)
    return (sums / counts[:, None])[values != 0]


#: fsLR 32k midthickness surfaces of the HCP CIFTI cortical structures
_FSLR_MIDTHICKNESS = {
    "CIFTI_STRUCTURE_CORTEX_LEFT": "tpl-fsLR_den-32k_hemi-L_midthickness.surf.gii",
    "CIFTI_STRUCTURE_CORTEX_RIGHT": "tpl-fsLR_den-32k_hemi-R_midthickness.surf.gii",
}


def _grayordinate_positions(
    projection: ns.extractors.CiftiParcelAverageProjector,
) -> np.ndarray:
    """``(91282, 3)`` MNI positions of the HCP grayordinates of ``projection``'s
    dlabel: its voxels, and its cortical vertices on the templateflow fsLR 32k
    midthickness surfaces."""
    import nibabel as nib

    from neuralset.extractors.neuro import _fetch_atlas_file

    spec = projection._DLABEL_ATLASES[projection.atlas]
    dlabel: tp.Any = nib.load(_fetch_atlas_file(spec["url"], spec["filename"]))
    axis = dlabel.header.get_axis(1)
    xyz = nib.affines.apply_affine(axis.affine, axis.voxel).astype(np.float64)
    for name, rows, model in axis.iter_structures():
        if name in _FSLR_MIDTHICKNESS:
            fname = _FSLR_MIDTHICKNESS[name]
            url = f"https://templateflow.s3.amazonaws.com/tpl-fsLR/{fname}"
            surface: tp.Any = nib.load(_fetch_atlas_file(url, fname))
            xyz[rows] = surface.agg_data("NIFTI_INTENT_POINTSET")[model.vertex]
    return xyz
