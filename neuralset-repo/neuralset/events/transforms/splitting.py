# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import logging
import math
import re
import typing as tp
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pydantic
import torch
import torch.nn.functional as F
from exca.cachedict import CacheDict
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from neuralset import base, extractors

from .. import etypes as ev
from ..study import EventsTransform
from . import text as _text
from . import utils as _utils

logger = logging.getLogger(__name__)


class AssignSentenceSplit(EventsTransform):
    """Assign a train/val/test split to the Words of each group of sentences, from
    a hash of the group's text.

    Consecutive sentences of a timeline form a group until the next one starts at
    least ``min_duration`` after the group's first and the group holds at least
    ``min_words`` words (each condition if set; neither: one sentence per group).
    A sentence found in groups of different
    splits, and a Word without sentence, get the ``"undefined"`` split.

    Parameters
    ----------
    ratios : tuple of float
        Train, val and test ratios, summing to 1.
    seed : int
        Seed of the hash.
    max_unmatched_ratio : float
        Maximum ratio of Words without sentence; raises above it.
    """

    min_duration: float | None = None
    min_words: int | None = None
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
    seed: int = 0
    max_unmatched_ratio: float = 0.0

    @classmethod
    def _exclude_from_cls_uid(cls) -> list[str]:
        return super()._exclude_from_cls_uid() + ["max_unmatched_ratio"]

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if not sum(self.ratios) == 1:
            raise ValueError(f"Split ratios must sum to 1, got {sum(self.ratios)}")

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        if "timeline" not in events.columns:
            events["timeline"] = "#foo#"
        wtypes = ev.EventTypesHelper("Word")
        words_df = events.loc[events.type.isin(wtypes.names), :]
        n_words = len(words_df)
        ratio = sum(not s or not isinstance(s, str) for s in words_df.sentence) / n_words
        if ratio > self.max_unmatched_ratio:
            max_unmatched_ratio = self.max_unmatched_ratio
            cls = self.__class__.__name__
            msg = f"Ratio of words with no sentence match is {ratio:.2f} while {cls}.{max_unmatched_ratio=}"
            raise RuntimeError(msg)
        sentences = _utils._extract_sentences(events)
        merged = _utils._merge_sentences(
            sentences, min_duration=self.min_duration, min_words=self.min_words
        )
        ratios = dict(train=self.ratios[0], val=self.ratios[1], test=self.ratios[2])
        ratios = {x: y for x, y in ratios.items() if y > 0}
        if len(ratios) == 1:
            events.loc[events.type.isin(wtypes.names), "split"] = list(ratios)[0]
            if tuple(events.timeline.unique()) == ("#foo#",):
                events = events.drop("timeline", axis=1)
            return events
        splitter = _utils.DeterministicSplitter(ratios, seed=self.seed)
        undef = "undefined"
        affectations: dict[str | float, tuple[str, ...] | str] = {
            _utils.MISSING_SENTENCE: undef
        }
        groups: dict[str, set[str]] = {}
        for part in merged:
            string = "".join(s.text for s in part)
            if string not in affectations:
                affectations[string] = splitter(string)
            split = affectations[string]
            for seq in part:
                groups.setdefault(seq.text, set()).add(string)
                if affectations.setdefault(seq.text, split) != split:
                    affectations[seq.text] = undef
                    conflicts = groups[seq.text]
                    logger.warning(
                        'Sequence split "%s" set to undefined because it belongs to conflicting groups: %s',
                        seq.text,
                        conflicts,
                    )
        valid = ~(np.logical_or(events.sentence.isnull(), events.sentence == ""))
        splits = events.loc[valid].sentence.apply(str).apply(lambda x: affectations[x])
        events.loc[valid, "split"] = splits
        is_word = events.type.isin(wtypes.names)
        events.loc[np.logical_and(~valid, is_word), "split"] = undef
        if tuple(events.timeline.unique()) == ("#foo#",):
            events = events.drop("timeline", axis=1)
        return events


class AssignKSplits(EventsTransform):
    """Label the Words with ``k`` contiguous splits (``"<hash>-ksplit<n>/<k>"``)
    cut at Sentence ends.

    With several timelines, ``k`` is distributed across them (at least 1 each);
    with ``groupby``, each group of that column gets ``k`` splits.
    """

    k: int
    groupby: str | None = None

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        if self.groupby is not None:
            groups = []
            sub = self.model_validate({"groupby": None, "k": self.k})
            for _, g in events.groupby(self.groupby, sort=False):
                groups.append(sub._run(g))
            return pd.concat(groups, ignore_index=True)
        if "timeline" in events.columns and len(events.timeline.unique()) > 1:
            timelines = []
            groups = [g for _, g in events.groupby("timeline", sort=False)]
            sub_ks = np.ones(len(groups))
            if self.k > len(groups):
                to_add = self.k - len(groups)
                sub_ks += np.diff(
                    [np.round(to_add * g / len(groups)) for g in range(len(groups) + 1)]
                )
            for sub_k, subevents in zip(sub_ks, groups):
                sub = self.model_validate({"k": int(sub_k)})
                timelines.append(sub._run(subevents))
            return pd.concat(timelines, ignore_index=True)
        events = events.copy(deep=True)
        events.loc[:, "split"] = ""
        sent_df = events.loc[events.type == "Sentence", :]
        hashed = hashlib.sha256(" ".join(sent_df.text).encode()).hexdigest()[:8]
        if len(sent_df) < self.k:
            msg = f"Not enough sentences for {self.k} splits: {sent_df.text}"
            raise RuntimeError(msg)
        start = min(events.start) - 1
        wtypes = ev.EventTypesHelper("Word")
        for n in range(self.k):
            ind = int(np.round((len(sent_df) - 1) * (n + 1) / self.k))
            last = sent_df.iloc[ind]
            stop = last.duration + last.start
            select: tp.Any = events.type.isin(wtypes.names)
            select = np.logical_and(select, events.start >= start)
            select = np.logical_and(select, events.start < stop)
            events.loc[select, "split"] = f"{hashed}-ksplit{n + 1}/{self.k}"
            start = stop
        return events


class AssignWordSplitAndContext(EventsTransform):
    """Removed: raises with the replacement, ``AddSentenceToWords`` +
    :class:`AssignSentenceSplit` for the sentences and splits, and
    ``AddAlignedTexts`` + ``HuggingFaceText`` for contextual word embeddings (see
    :class:`~neuralset.events.transforms.text.AddContextToWords`)."""

    @pydantic.model_validator(mode="before")
    @classmethod
    def _removed(cls, data: tp.Any) -> tp.Any:
        msg = _text._removed_context_message(cls.__name__, data, splits=True)
        raise ValueError(msg)


def _sort_key(col: pd.Series) -> pd.Series:
    """Total order on (possibly mixed-type) group values: by string, then type."""
    # not astype(str) + "\0": pandas 2 drops the NUL ("10" < "1")
    return col.astype(object).map(lambda v: (str(v), type(v).__name__))


class SklearnSplit(EventsTransform):
    """Perform train/val/test split using sklearn's ``train_test_split``.

    Parameters
    ----------
    split_by : str
        Column whose values are the groups (e.g. ``timeline`` or ``subject``).
        ``"_index"``, if not a column, splits individual rows (the index is reset
        into an ``_index`` column).
    valid_split_ratio : float
        Ratio of the groups to use for validation.
    test_split_ratio : float
        Ratio of the groups to use for testing.
    valid_random_state : int
        Random state for validation split.
    test_random_state : int
        Random state for test split.
    stratify_by : str | None
        Column name to use for stratified splitting. If None, no stratification is applied.

    Note
    ----
    Groups are assigned by their (string-sorted) values, so the split does not depend
    on the order of the events. Adding or removing a group can still change the
    assignment of the others.
    """

    split_by: str = "timeline"
    valid_split_ratio: float = pydantic.Field(
        0.2, strict=True, ge=0.0, le=1.0, allow_inf_nan=False
    )
    test_split_ratio: float = pydantic.Field(
        0.2, strict=True, ge=0.0, le=1.0, allow_inf_nan=False
    )
    valid_random_state: int = 33
    test_random_state: int = 33
    stratify_by: str | None = None

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        total = self.valid_split_ratio + self.test_split_ratio
        if total > 1.0:
            raise ValueError(
                f"valid_split_ratio + test_split_ratio must be <= 1.0, got {total}"
            )

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        if self.split_by == "_index" and "_index" not in events.columns:
            events = (
                events.copy().reset_index(drop=False).rename(columns={"index": "_index"})
            )
        cols = [self.split_by]
        if self.stratify_by is not None:
            cols.append(self.stratify_by)
        groups = events[cols].dropna().drop_duplicates()
        if self.stratify_by is not None and groups[self.split_by].duplicated().sum() != 0:
            raise ValueError(
                "Stratified splitting requires unique values in split_by: each "
                f"{self.split_by!r} value must have a single {self.stratify_by!r} value"
            )
        # by value, not appearance: reordering the events must not reshuffle splits
        groups = groups.sort_values(self.split_by, key=_sort_key, kind="stable")

        inds_train_valid, inds_test = self._draw(
            groups, self.test_split_ratio, self.test_random_state
        )
        remaining = 1.0 - self.test_split_ratio
        valid_ratio = self.valid_split_ratio / remaining if remaining > 0 else 0.0
        inds_train, inds_valid = self._draw(
            groups.loc[inds_train_valid], valid_ratio, self.valid_random_state
        )

        split_mapping = {
            **dict.fromkeys(events.loc[inds_train, self.split_by].unique(), "train"),
            **dict.fromkeys(events.loc[inds_valid, self.split_by].unique(), "val"),
            **dict.fromkeys(events.loc[inds_test, self.split_by].unique(), "test"),
        }
        events["split"] = events[self.split_by].map(split_mapping)
        return events

    def _draw(
        self, groups: pd.DataFrame, ratio: float, random_state: int
    ) -> tuple[pd.Index, pd.Index]:
        """Indices of the kept and of the drawn groups, a ``ratio`` of them drawn."""
        if ratio == 0:
            return groups.index, groups.index[:0]
        if ratio == 1:
            return groups.index[:0], groups.index
        stratify = None if self.stratify_by is None else groups[self.stratify_by]
        return train_test_split(
            groups.index,
            test_size=ratio,
            random_state=random_state,
            shuffle=True,
            stratify=stratify,
        )


class DeterministicSplit(EventsTransform):
    """Assign each ``split_by`` group to train, val or test from a seeded hash of
    its value.

    A group is in the test split if its test score (:func:`~.utils.hash_score`,
    seeded by ``test_random_state``) is below ``test_split_ratio``, else in the val
    split if its val score (seeded by ``valid_random_state``) is below
    ``valid_split_ratio / (1 - test_split_ratio)``. A group's split thus depends
    on its own value only, not on the order of the events nor on the other
    groups: tasks that keep different groups of one dataset (e.g. after their own
    filters) put every group they share in the same split, and pretraining can
    hold out the test groups of all of them.

    Split sizes are approximate (each group falls in test with probability
    ``test_split_ratio``), so prefer :class:`SklearnSplit` on a small dataset that
    no other task or pretraining shares. A split left empty (one with a positive
    ratio, or train if the ratios leave it room) takes one group of the largest
    split, with a warning.

    Parameters
    ----------
    split_by : str
        Column whose values are the groups (e.g. ``subject``).
    valid_split_ratio : float
        Ratio of the groups to use for validation.
    test_split_ratio : float
        Ratio of the groups to use for testing.
    valid_random_state : int
        Seed of the validation scores.
    test_random_state : int
        Seed of the test scores.
    remove_regex : str | None
        Regular expression whose matches are removed from each value before it
        is hashed. For example, ``"^[^/]+/"`` removes the ``<study>/`` prefix
        that ``Study`` adds to subject IDs, so that a participant recorded in
        several studies of one dataset (e.g. one study per task of a cohort)
        falls in the same split in all of them.
    """

    split_by: str = "timeline"
    valid_split_ratio: float = pydantic.Field(
        0.2, strict=True, ge=0.0, le=1.0, allow_inf_nan=False
    )
    test_split_ratio: float = pydantic.Field(
        0.2, strict=True, ge=0.0, le=1.0, allow_inf_nan=False
    )
    valid_random_state: int = 33
    test_random_state: int = 33
    remove_regex: str | None = None

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        total = self.valid_split_ratio + self.test_split_ratio
        if total > 1.0:
            raise ValueError(
                f"valid_split_ratio + test_split_ratio must be <= 1.0, got {total}"
            )
        if self.remove_regex is not None:
            re.compile(self.remove_regex)  # fails early on an invalid pattern

    def _keys(self, values: np.ndarray) -> list[str]:
        """The strings that the groups are hashed by."""
        keys = [str(value) for value in values]
        if self.remove_regex is not None:
            pattern = re.compile(self.remove_regex)
            keys = [pattern.sub("", key) for key in keys]
        return keys

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        values = np.asarray(events[self.split_by].dropna().unique())
        keys = self._keys(values)
        scores = {
            name: np.array([_utils.hash_score(key, seed, name) for key in keys])
            for name, seed in (
                ("test", self.test_random_state),
                ("val", self.valid_random_state),
            )
        }
        rest = 1.0 - self.test_split_ratio
        valid_ratio = self.valid_split_ratio / rest if rest > 0 else 0.0
        test = scores["test"] < self.test_split_ratio
        splits = np.full(len(values), "train", dtype=object)
        splits[test] = "test"
        splits[~test & (scores["val"] < valid_ratio)] = "val"
        ratios = {"test": self.test_split_ratio, "val": self.valid_split_ratio}
        for name, pick in _utils.fill_empty_splits(splits, scores, ratios):
            logger.warning(
                "No %s group fell in the %s split (%d groups): it takes %r",
                self.split_by,
                name,
                len(values),
                values[pick],
            )
        events["split"] = events[self.split_by].map(dict(zip(values, splits)))
        return events


class PredefinedSplit(EventsTransform):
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
                if _utils.hash_score(key, self.valid_random_state, "val")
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


class ChronologicalSplit(EventsTransform):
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
        names = ev.EventTypesHelper(self.event_type).names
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


class CrossValidationSplit(EventsTransform):
    """Materialize one fold of a cross-validation as the ``split`` column.

    The folds partition the values of ``split_by``: with ``n_folds=None`` each
    fold holds out one value (leave-one-group-out, e.g. one subject), otherwise
    the values form a k-fold, stratified by ``stratify_by`` if set.  With
    ``within``, the cross-validation runs separately inside each group of these
    columns (e.g. ``["subject"]`` for within-subject folds), groups with a single
    value are skipped, and the folds are numbered group after group.  The fold's
    held-out values become ``test``, the other values of its group ``train``,
    from which ``val`` is drawn; events outside its group get no split.

    Parameters
    ----------
    fold : int
        Index of the fold, in ``[0, get_n_splits(events))``.
    split_by : str
        Column whose values the folds partition.  ``"_index"`` splits single
        events, as in :class:`SklearnSplit`.
    n_folds : int or None
        Number of folds per group; ``None`` holds out one value per fold.
    within : list of str
        Columns whose groups are cross-validated separately.
    event_types : str or list of str or None
        Types of the events the folds are drawn from (e.g. the trials); other
        events follow the split of their ``split_by`` value.  ``None`` uses all.
    stratify_by : str or None
        Column to stratify the k-fold by, with one value per ``split_by`` value.
    random_state : int
        Random state of the k-fold shuffling.
    valid_split_ratio : float
        Ratio of the fold's group drawn for validation, as in :class:`SklearnSplit`
        (rounded up, as ``train_test_split``): that many of its values, taken from
        the training ones, or, when the fold trains on a single value, that many of
        its events, taken from that value's.
    valid_random_state : int
        Random state for the validation draw.
    """

    fold: int = pydantic.Field(0, ge=0)
    split_by: str = "subject"
    n_folds: int | None = pydantic.Field(None, ge=2)
    within: list[str] = []
    event_types: str | list[str] | None = None
    stratify_by: str | None = None
    random_state: int = 33
    valid_split_ratio: float = pydantic.Field(
        0.2, strict=True, gt=0.0, lt=1.0, allow_inf_nan=False
    )
    valid_random_state: int = 33

    def get_n_splits(self, events: pd.DataFrame) -> int:
        """Number of folds the events give, which bounds ``fold``."""
        return len(self._folds(self._with_index(events)))

    def _with_index(self, events: pd.DataFrame) -> pd.DataFrame:
        if self.split_by == "_index" and "_index" not in events.columns:
            events = (
                events.copy().reset_index(drop=False).rename(columns={"index": "_index"})
            )
        return events

    def _drawn(self, events: pd.DataFrame) -> pd.Series:
        """Mask of the events the folds are drawn from."""
        if self.event_types is None:
            return pd.Series(True, index=events.index)
        types = (
            [self.event_types] if isinstance(self.event_types, str) else self.event_types
        )
        return events["type"].isin(types)

    def _folds(
        self, events: pd.DataFrame
    ) -> list[tuple[tuple[tp.Any, ...], np.ndarray, np.ndarray]]:
        """``(group, test values, train values)`` of each fold, in order."""
        rows = events[self._drawn(events)]
        columns = [self.split_by, *self.within]
        if self.stratify_by is not None:
            columns.append(self.stratify_by)
        missing = sorted(set(columns) - set(rows.columns))
        if missing:
            raise ValueError(f"CrossValidationSplit: no column {missing} in the events")
        rows = rows.dropna(subset=[self.split_by, *self.within])
        groups = rows.groupby(self.within, sort=True) if self.within else [((), rows)]
        folds = []
        for key, group in groups:
            values = np.sort(group[self.split_by].unique())
            if len(values) < 2:
                continue  # nothing to hold out, e.g. a subject with one session
            labels = None
            if self.n_folds is None:
                cv: KFold | StratifiedKFold = KFold(n_splits=len(values))
            elif self.stratify_by is None:
                cv = KFold(self.n_folds, shuffle=True, random_state=self.random_state)
            else:
                pairs = group[[self.split_by, self.stratify_by]].drop_duplicates()
                if pairs[self.split_by].duplicated().any():
                    raise ValueError(
                        "Stratified folds require one stratify_by value per split_by value."
                    )
                labels = pairs.set_index(self.split_by).loc[values, self.stratify_by]
                cv = StratifiedKFold(
                    self.n_folds, shuffle=True, random_state=self.random_state
                )
            for train, test in cv.split(values, labels):
                folds.append((tuple(key), values[test], values[train]))
        return folds

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        events = self._with_index(events)
        folds = self._folds(events)
        if self.fold >= len(folds):
            raise ValueError(
                f"CrossValidationSplit: fold {self.fold} out of the {len(folds)} "
                "folds of these events"
            )
        key, test, train = folds[self.fold]
        in_group = pd.Series(True, index=events.index)
        for column, value in zip(self.within, key):
            in_group &= events[column] == value
        values = events[self.split_by]
        if len(train) >= 2:
            pool: tp.Any = train
            n_val = math.ceil(self.valid_split_ratio * (len(train) + len(test)))
        else:  # a single training value: draw validation events from it
            drawn = in_group & self._drawn(events)
            pool = events.index[drawn & values.isin(train)]
            n_val = math.ceil(self.valid_split_ratio * int(drawn.sum()))
        if n_val >= len(pool):
            raise ValueError(
                f"CrossValidationSplit: valid_split_ratio={self.valid_split_ratio} leaves "
                f"no training data in fold {self.fold}"
            )
        _, val = train_test_split(
            pool, test_size=n_val, random_state=self.valid_random_state
        )
        if len(train) >= 2:
            is_val = in_group & values.isin(val)
        else:
            is_val = pd.Series(events.index.isin(val), index=events.index)
        events["split"] = None
        events.loc[in_group & values.isin(train), "split"] = "train"
        events.loc[is_val, "split"] = "val"
        events.loc[in_group & values.isin(test), "split"] = "test"
        return events


class SimilaritySplitter(base.BaseModel):
    """Split events so that identical and similar events share a split, to avoid
    data leakage, from an agglomerative clustering of their static embeddings.

    Parameters
    ----------
    extractor : BaseStatic
        Static extractor whose event types are split and whose embeddings are
        clustered.
    ratios : dict[str, float]
        Proportion of events of each split, all positive and summing to 1.
    threshold : float
        Cosine distance threshold of the (complete-linkage) agglomerative clustering:
        clusters closer than it are merged.
    norm_feats : bool
        If True, the embeddings are layer-normalized before computing the cosine
        similarity matrix.
    cache_folder : str | Path | None
        If set, folder of a :class:`~exca.cachedict.CacheDict` of the cluster ids,
        keyed by the embeddings and the clustering parameters: the first computation
        is stored and later calls read it. The clustering depends on the CPU (its
        BLAS kernel can order near-equal distances either way), so this gives every
        node that shares the folder the same clusters.
    """

    extractor: extractors.BaseStatic
    ratios: dict[str, float] = {"train": 0.5, "val": 0.25, "test": 0.25}
    threshold: float = 0.2
    norm_feats: bool = True
    cache_folder: str | Path | None = None

    def model_post_init(self, log__) -> None:
        super().model_post_init(log__)
        if any(ratio <= 0 for ratio in self.ratios.values()):
            msg = f"All ratios must be greater than 0. Got: {self.ratios}"
            raise ValueError(msg)

        total_ratio = sum(self.ratios.values())
        if not np.isclose(total_ratio, 1.0, atol=1e-8):
            msg = f"The sum of ratios must be equal to 1.0. Got: {total_ratio}"
            raise ValueError(msg)

    def _similarity_clustering(self, embeddings) -> list[int]:
        """Cluster id of each row of ``embeddings`` (shape: (n_events, n_features))."""

        from sklearn.cluster import AgglomerativeClustering
        from sklearn.metrics.pairwise import cosine_similarity

        if self.norm_feats:
            embeddings = torch.from_numpy(embeddings)
            embeddings = F.layer_norm(embeddings, (embeddings.size(-1),)).numpy()

        if len(embeddings) == 1:  # AgglomerativeClustering needs two
            return [0]
        similarity_matrix = cosine_similarity(embeddings)
        distance_matrix = 1 - similarity_matrix

        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            distance_threshold=self.threshold,
            linkage="complete",
        )

        return [label.item() for label in clustering.fit_predict(distance_matrix)]

    def _cached_clustering(self, embeddings: np.ndarray) -> list[int]:
        """Cluster ids of ``embeddings``, read from ``cache_folder`` once stored."""
        if self.cache_folder is None:
            return self._similarity_clustering(embeddings)
        embeddings = np.ascontiguousarray(embeddings)
        params = (
            f"{embeddings.dtype}{embeddings.shape},{self.threshold},{self.norm_feats}"
        )
        key = hashlib.sha256(params.encode() + embeddings.tobytes()).hexdigest()
        cache: CacheDict[list[int]] = CacheDict(folder=self.cache_folder)
        if key not in cache:
            with cache.write():
                cache[key] = self._similarity_clustering(embeddings)
        return list(cache[key])

    def _cluster_assignment(self, clusters: list[int]) -> list[str]:
        """Split of each event, given its cluster id: whole clusters fill the splits
        up to their ratio of the events, smallest ratio first; a cluster that fits
        nowhere goes to the largest split."""
        cluster_count = Counter(clusters)
        total_count = len(clusters)
        sorted_splits = sorted(self.ratios.items(), key=lambda x: x[1])
        split_sizes = {}
        cluster_split = {}

        logger.info(f"{len(cluster_count)} clusters found for {total_count} events.")
        if len(cluster_count) < len(self.ratios):
            msg = f"{len(cluster_count)} clusters for {len(self.ratios)} splits: try "
            msg += f"lowering the threshold (currently {self.threshold})."
            raise ValueError(msg)

        remaining_count = total_count
        for split, ratio in sorted_splits[:-1]:
            split_sizes[split] = int(np.ceil(ratio * total_count))
            remaining_count -= int(np.ceil(ratio * total_count))
        largest_split = sorted_splits[-1][0]
        split_sizes[largest_split] = remaining_count

        for key, count in cluster_count.items():
            for split, size in split_sizes.items():
                if size >= count:
                    cluster_split[key] = split
                    split_sizes[split] -= count
                    break
            if key not in cluster_split:
                msg = f"Not enough space in splits to assign cluster {key} with {count} elements to one split. "
                msg += f"Assigning it to largest split which is {largest_split}."
                logger.warning(msg)
                cluster_split[key] = largest_split

        if not (set(cluster_split.values()) == set(self.ratios.keys())):
            msg = "Some splits have no clusters. Change the ratios or increase the number of examples."
            raise ValueError(msg)

        assigned_splits = [cluster_split[c] for c in clusters]
        counts = Counter(assigned_splits)
        achieved = {k: counts[k] / total_count for k in self.ratios}
        max_dev = max(abs(achieved[k] - self.ratios[k]) for k in self.ratios)

        if max_dev > 0.1:
            msg = f"Requested split ratios={ {k: f'{v:.2f}' for k, v in self.ratios.items()} }, "
            msg += (
                f"but achieved ratios={ {k: f'{achieved[k]:.2f}' for k in self.ratios} }."
            )
            msg += (
                " Consider lowering the clustering threshold or rebalancing the dataset."
            )
            logger.warning(msg)

        return assigned_splits

    def compute_clusters(self, events: pd.DataFrame) -> pd.DataFrame:
        """Events of the extractor's event types, with their ``cluster_id``."""
        self.extractor.prepare(events)
        splitted_events = events[
            events["type"].isin(ev.EventTypesHelper(self.extractor.event_types).names)
        ].copy()

        embeddings = []
        for _, row in splitted_events.iterrows():
            e = ev.Event.from_dict(row.to_dict())
            embeddings.append(self.extractor.get_static(e).flatten().numpy())
        # in order of appearance: np.unique would change the stored clusters
        distinct = {x.tobytes(): x for x in embeddings}
        cluster_ids = self._cached_clustering(np.stack(list(distinct.values())))
        mapping = dict(zip(distinct, cluster_ids))
        clusters = [mapping[x.tobytes()] for x in embeddings]

        counts = pd.Series(clusters).value_counts().values
        if max(counts) / min(counts) >= 10.0:
            msg = "The clusters are highly imbalanced. Try lowering the threshold value "
            msg += f"(currently {self.threshold}) to get more clusters."
            logger.warning(msg)

        splitted_events["cluster_id"] = clusters
        return splitted_events

    def __call__(self, events: pd.DataFrame) -> pd.DataFrame:
        """Copy of ``events`` with a ``split`` column (``""`` for the events of
        other types than the extractor's)."""
        splitted_events = self.compute_clusters(events)
        cluster_assignment = self._cluster_assignment(
            splitted_events["cluster_id"].tolist()
        )

        out_events = events.copy()
        out_events["split"] = ""
        out_events.loc[splitted_events.index, "split"] = cluster_assignment

        return out_events
