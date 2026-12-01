# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import bisect
import hashlib
import logging
import random
import re
import typing as tp
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from neuralset import utils as _ns_utils

from .. import etypes as ev

logger = logging.getLogger(__name__)


MISSING_SENTENCE = "# MISSING SENTENCE #"

_EventTypeNames = tp.TypeVar("_EventTypeNames", bound=str | tp.Sequence[str] | None)


def validate_event_types(names: _EventTypeNames) -> _EventTypeNames:
    """Validate registered event names, preserving a single name, sequence or None.

    Custom Event subclasses are supported as soon as they are defined or imported.
    """
    if names is not None:
        for name in (names,) if isinstance(names, str) else names:
            if name not in ev.Event._CLASSES:
                raise ValueError(
                    f"Unknown event type {name!r}; define or import its Event subclass "
                    "before configuring transforms."
                )
    return names


def validate_split_labels(events: pd.DataFrame) -> pd.Series:
    """Return selected events' split labels, rejecting a missing column or values."""
    if "split" not in events.columns:
        raise ValueError("Selected events must have a split column")
    labels = events["split"]
    if labels.isna().any():
        raise ValueError("Selected events have missing split labels")
    return labels


# ---------------------------------------------------------------------------
# text helpers
# ---------------------------------------------------------------------------


@lru_cache
def parse_text(text: str, language: str = "") -> tp.Any:
    nlp = _ns_utils.get_spacy_model(language=language)
    return nlp(text)


def _extract_sentences(events) -> list[ev.Sentence]:
    """Extract sentence events from the words with sentence annotations"""
    wtypes = ev.EventTypesHelper("Word")
    words_df = events.loc[events.type.isin(wtypes.names), :]
    sentences = []
    words: list[tp.Any] = []
    for k, word in enumerate(words_df.itertuples(index=False)):
        if words and words[-1].timeline == word.timeline:
            if word.start < words[-1].start:
                raise ValueError(
                    f"Words are not sorted within a timeline ({words!r} and then {word!r}"
                )
        sentence_end = False
        if k == len(words_df) - 1:  # last word event
            sentence_end = True
            words.append(word)
        if words:
            sentence_end |= words[-1].timeline != word.timeline
            sentence_end |= word.sentence != words[-1].sentence
            sentence_end |= word.sentence_char <= words[-1].sentence_char
            if sentence_end:
                w0 = words[0]
                text = w0.sentence
                if not (isinstance(text, str) and text):
                    text = MISSING_SENTENCE
                language = getattr(w0, "language", "")
                if not isinstance(language, str):
                    language = ""
                sentences.append(
                    ev.Sentence(
                        start=w0.start,
                        duration=words[-1].start + words[-1].duration - w0.start,
                        timeline=w0.timeline,
                        text=text,
                        language=language,
                    )
                )
                words = []
        words.append(word)
    return sentences


_LIGATURES = str.maketrans({"œ": "oe", "Œ": "OE", "æ": "ae", "Æ": "AE"})


def _normalize_with_positions(text: str) -> tuple[str, list[int]]:
    """Normalize *text* (lowercase, decompose ligatures, strip accents)
    and return a mapping from each normalized character index to its
    original position in *text*.
    """
    out: list[str] = []
    orig: list[int] = []
    for i, ch in enumerate(text.translate(_LIGATURES)):
        for c in unicodedata.normalize("NFKD", ch):
            if not unicodedata.combining(c):
                out.append(c)
                orig.append(i)
    return "".join(out), orig


# languages written without spaces between words
UNSPACED_LANGUAGES = frozenset({"chinese", "zh", "japanese", "ja"})


def is_unspaced(language: tp.Any) -> bool:
    """Whether *language* is written without spaces between words."""
    return isinstance(language, str) and language.lower() in UNSPACED_LANGUAGES


@dataclass(frozen=True)
class _TokenSpan:
    text: str
    idx: int
    sent: tp.Any

    def __len__(self) -> int:
        # gap resolution ends a span with idx + len(tok), as on a spacy Token
        return len(self.text)


class TextWordMatcher:
    """Match annotated words to character positions in a spaCy-parsed text.

    Two-phase strategy:
    1. Token-level Levenshtein alignment (spaCy tokens vs input words).
    2. Character-level fallback for unmatched words, using the raw text
       spans between surrounding matched tokens.

    Languages written without spaces (``UNSPACED_LANGUAGES``) skip phase 1: their
    words are often single characters, which spaCy's tokens group, so the whole
    text is aligned on characters.

    Each word gets ``sentence``, ``sentence_char``, and ``text_char``
    populated to the extent the matcher can resolve them.

    With ``merge_contractions``, the tokens spaCy splits at an apostrophe are
    rejoined before phase 1: English suffixes (``do`` + ``n't`` → ``don't``,
    also for an unset language) and French elisions (``d'`` + ``hiver`` →
    ``d'hiver``); other languages keep spaCy's tokens.
    """

    _PUNCT_RE = re.compile(r"^[\W_]+|[\W_]+$", re.UNICODE)
    _CONTRACTION_SUFFIX_RE = re.compile(
        r"^(?:n['’]t|['’](?:re|ve|ll|d|m|s))$", re.IGNORECASE
    )
    _FR_ELISION_PREFIX_RE = re.compile(
        r"^(?:jusqu|lorsqu|puisqu|quoiqu|quelqu|presqu|qu|[jldsmntc])['’]$", re.IGNORECASE
    )

    def __init__(
        self, text: str, language: str = "", merge_contractions: bool = False
    ) -> None:
        self.language = language
        self.doc = parse_text(text, language=language)
        self.text = text
        self.tokens: list[tp.Any] = [tok for sent in self.doc.sents for tok in sent]
        if merge_contractions:
            self.tokens = self._merge_contraction_tokens(self.tokens)

    def _apostrophe_merge_kinds(self) -> frozenset[str]:
        lang = self.language.lower()
        if lang in ("french", "fr"):
            return frozenset({"fr"})
        # Dutch ``'s`` (``'s avonds``) is a word of its own
        if lang in ("", "english", "en"):
            return frozenset({"en"})
        return frozenset()

    def _merge_contraction_tokens(self, tokens: list[tp.Any]) -> list[tp.Any]:
        """Merge spaCy apostrophe splits before token alignment."""
        kinds = self._apostrophe_merge_kinds()
        merged: list[tp.Any] = []
        for tok in tokens:
            prev = merged[-1] if merged else None
            if (
                prev is not None
                and prev.idx + len(prev) == tok.idx  # "it 's" stays two tokens
                and (
                    ("en" in kinds and self._CONTRACTION_SUFFIX_RE.match(tok.text))
                    or ("fr" in kinds and self._FR_ELISION_PREFIX_RE.match(prev.text))
                )
            ):
                # stacked suffixes keep extending: I + 'd + 've
                merged[-1] = _TokenSpan(
                    text=prev.text + tok.text, idx=prev.idx, sent=prev.sent
                )
            else:
                merged.append(tok)
        return merged

    @staticmethod
    def normalize(word: str) -> str:
        """Lowercase, strip accents/ligatures, and strip leading/trailing punctuation."""
        text, _ = _normalize_with_positions(word.lower())
        return TextWordMatcher._PUNCT_RE.sub("", text)

    def _char_key(self, word: str) -> str:
        """``normalize``, except that a punctuation-only word of an unspaced
        language keeps its punctuation, to be matched on the text's characters."""
        norm = self.normalize(word)
        if norm or not is_unspaced(self.language):
            return norm
        return _normalize_with_positions(word.lower())[0].strip()

    def match(self, words: tp.Sequence[str]) -> list[dict[str, tp.Any]]:
        info: list[dict[str, tp.Any]] = [{"_word": w} for w in words]
        if not is_unspaced(self.language):
            token_strs = [self.normalize(t.text) for t in self.tokens]
            tok_matched, word_matched = _ns_utils.match_list(
                token_strs, [self.normalize(w) for w in words]
            )
            for ti, wi in zip(tok_matched, word_matched):
                info[wi]["_tok"] = ti

        self._resolve_gaps(info)
        self._finalize(info)
        return info

    # -- char-level fallback ------------------------------------------------

    def _resolve_gaps(self, info: list[dict[str, tp.Any]]) -> None:
        """Find contiguous unmatched runs and resolve each via char-level matching."""
        gaps: list[tuple[int, int, int | None, int | None]] = []
        prev_tok: int | None = None
        gap_start: int | None = None
        for k, i in enumerate(info):
            if "_tok" in i:
                if gap_start is not None:
                    gaps.append((gap_start, k, prev_tok, i["_tok"]))
                    gap_start = None
                prev_tok = i["_tok"]
            elif gap_start is None:
                gap_start = k
        if gap_start is not None:
            gaps.append((gap_start, len(info), prev_tok, None))

        for gs, ge, left_tok, right_tok in gaps:
            self._resolve_one_gap(info[gs:ge], left_tok, right_tok)

    def _resolve_one_gap(
        self,
        gap: list[dict[str, tp.Any]],
        left_tok: int | None,
        right_tok: int | None,
    ) -> None:
        """Character-level Levenshtein fallback for one gap of unmatched words."""
        char_start = 0
        if left_tok is not None:
            t = self.tokens[left_tok]
            char_start = t.idx + len(t)
        char_end = len(self.text)
        if right_tok is not None:
            char_end = self.tokens[right_tok].idx

        raw = self.text[char_start:char_end].lower()
        subtext, orig_pos = _normalize_with_positions(raw)
        sep = "" if is_unspaced(self.language) else " "
        concat = sep.join(self._char_key(w["_word"]) for w in gap)
        gap_sentence = self._gap_sentence(left_tok, right_tok)
        if not subtext or not concat:
            if gap_sentence is not None:
                for w in gap:
                    w["sentence"] = gap_sentence
            return
        sub_match, concat_match = _ns_utils.match_list(subtext, concat)

        norm_lens = [len(self._char_key(w["_word"])) for w in gap]
        char_to_word = [
            (wi, ci) for wi, nlen in enumerate(norm_lens) for ci in range(nlen + len(sep))
        ]
        for ti, ci in zip(sub_match, concat_match):
            wi, charnum = char_to_word[ci]
            # character position in original text
            gap[wi].setdefault("_votes", []).append(char_start + orig_pos[ti] - charnum)

        tok_slice = self.tokens[left_tok:right_tok]
        for w, nlen in zip(gap, norm_lens):
            votes: list[int] | None = w.pop("_votes", None)
            if not votes:
                if gap_sentence is not None:
                    w["sentence"] = gap_sentence
                continue
            best = max(votes, key=votes.count)
            if votes.count(best) / max(nlen, 1) <= 0.5:
                logger.warning(
                    "Ignoring unreliable matching for '%s' near '%s'",
                    w["_word"],
                    self.text[max(best - 20, 0) : best + nlen + 20],
                )
                if gap_sentence is not None:
                    w["sentence"] = gap_sentence
                continue
            found = self.text[best : best + len(w["_word"])]
            if self.normalize(w["_word"]) != self.normalize(found):
                logger.warning(
                    "Approximately matched annotated %r with %r in text",
                    w["_word"],
                    found,
                )
            if not tok_slice:
                continue
            ind = bisect.bisect_right(tok_slice, best, key=lambda t: t.idx)
            ind = max(ind - 1, 0)
            nearest = tok_slice[ind]
            w["text_char"] = best
            w["sentence"] = nearest.sent.text_with_ws
            w["sentence_char"] = best - nearest.sent[0].idx

    def _gap_sentence(self, left_tok: int | None, right_tok: int | None) -> str | None:
        """Sentence string shared by every spaCy token in the gap, else None."""
        start = 0 if left_tok is None else left_tok + 1
        stop = len(self.tokens) if right_tok is None else right_tok
        toks = [tok for tok in self.tokens[start:stop] if self.normalize(tok.text)]
        if not toks or len({tok.sent.start for tok in toks}) != 1:
            return None
        return toks[0].sent.text_with_ws

    # -- finalization -------------------------------------------------------

    def _finalize(self, info: list[dict[str, tp.Any]]) -> None:
        """Convert internal keys to output keys and fill sentence gaps."""
        for i in info:
            i.pop("_word")
            tok_idx = i.pop("_tok", None)
            if tok_idx is not None:
                tok = self.tokens[tok_idx]
                i["text_char"] = tok.idx
                i["sentence"] = tok.sent.text_with_ws
                i["sentence_char"] = tok.idx - tok.sent[0].idx

        prev_sent_start: int | None = None  # sentence positional id
        pending: list[dict[str, tp.Any]] = []
        for i in info:
            if i.get("text_char") is None:
                pending.append(i)
                continue
            sent_start = i["text_char"] - i["sentence_char"]
            if prev_sent_start == sent_start:
                for p in pending:
                    p["sentence"] = i["sentence"]
            pending = []
            prev_sent_start = sent_start


def _merge_sentences(
    sentences: list[ev.Sentence],
    min_duration: float | None = None,
    min_words: int | None = None,
) -> list[list[ev.Sentence]]:
    """Merge consecutive sequences into groups so that there is a span of
    at least min_duration between the start of each group
    """
    out: list[list[ev.Sentence]] = []
    for s in sentences:
        new = True
        if out:
            if min_duration is not None:
                new &= s.start - out[-1][0].start >= min_duration
            if min_words is not None:
                new &= sum(len(s.text.split()) for s in out[-1]) >= min_words
        if not new:
            new |= out[-1][-1].timeline != s.timeline
        if new:
            out.append([s])
        else:
            out[-1].append(s)
    return out


# ---------------------------------------------------------------------------
# splitting helpers
# ---------------------------------------------------------------------------


@dataclass
class DeterministicSplitter:
    """Hash-based splitter that assigns a deterministic train/val/test split.

    Hashes each sample's unique ID to a float in [0, 1) and maps it to
    a split name according to cumulative ``ratios``.  The assignment is
    stable across runs and independent of dataset order.

    Parameters
    ----------
    ratios :
        Mapping from split name to proportion (must sum to 1).
    seed :
        Added to the hash to produce different splits.
    """

    ratios: dict[str, float]
    seed: float = 0.0

    def __post_init__(self) -> None:
        if not all(ratio > 0 for ratio in self.ratios.values()):
            raise ValueError(f"All ratios must be positive, got {self.ratios}")
        if not np.allclose(sum(self.ratios.values()), 1.0):
            raise ValueError(f"The sum of ratios must be equal to 1. Got {self.ratios}")

    def __call__(self, uid: str) -> str:
        hashed = int(hashlib.sha256(uid.encode()).hexdigest(), 16)
        rng = random.Random(hashed + self.seed)
        score = rng.random()
        cdf = np.cumsum(list(self.ratios.values()))
        names = list(self.ratios.keys())
        for idx, cdf_val in enumerate(cdf):
            if score < cdf_val:
                return names[idx]
        raise ValueError
