# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import logging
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
from sklearn.model_selection import train_test_split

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

        embedding_list = []
        for _, row in splitted_events.iterrows():
            e = ev.Event.from_dict(row.to_dict())
            embedding_list.append(self.extractor.get_static(e).flatten())

        embeddings = torch.stack(embedding_list).numpy()
        clusters = self._cached_clustering(embeddings)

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
