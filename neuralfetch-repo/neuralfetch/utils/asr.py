# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""In-env ASR + word-level forced alignment shared across study loaders.

Several studies need a word-level transcript of a stimulus audio track (e.g.
``Stoll2025Auditory``'s English audiobooks, which ship no transcript). This
provides one implementation that runs *inside* the neuralset env, so studies do
not need the ``whisperx`` package (whose ``torch`` / ``transformers`` pins
conflict with neuralset's):

- **faster-whisper** transcribes. Its CTranslate2 runtime is independent of the
  ``torch`` / ``transformers`` versions, so it never clashes with the env.
- **torchaudio's ``MMS_FA``** forced-alignment bundle snaps each transcribed word
  onto the waveform for precise onsets. ``torchaudio`` is already a first-class
  neuralset dependency (no extra git/PyPI package, no version conflict), and it
  is the same multilingual MMS ``wav2vec2`` CTC model used by the standalone
  ``ctc-forced-aligner`` project. When the model or a clip cannot be aligned we
  fall back to faster-whisper's native (attention-DTW) word timestamps.

:func:`align_words` forced-aligns a known transcript on its own (no Whisper), with
``MMS_FA`` or torchaudio's English ``WAV2VEC2_ASR_BASE_960H``.

The ``MMS_FA`` acoustic model has a romanised Latin vocabulary, so non-Latin
text (e.g. Greek) is romanised with :mod:`uroman` before alignment; Latin
scripts (en/de/fr/nl) are normalized in-process (accent-folded, lower-cased).
``uroman`` is optional: when it is missing, words that cannot be normalized are
simply skipped, and a clip with no alignable words falls back to native times.

The alignment recipe here (romanise -> CTC emissions -> ``forced_align`` ->
per-word spans -> frame-to-time) follows the design of Mahmoud Ashraf's
``ctc-forced-aligner`` (https://github.com/MahmoudAshraf97/ctc-forced-aligner),
re-implemented directly on torchaudio's ``MMS_FA`` bundle to avoid the extra
git dependency while using the same underlying MMS model.

The optional dependencies (faster-whisper, torchaudio, uroman) are imported
lazily and alignment expects a GPU, so importing this module is side-effect free.
Word times returned by :class:`WhisperAligner` are always relative to the clip
that was passed in.
"""

import functools
import logging
import typing as tp
import unicodedata

import numpy as np
import torch

logger = logging.getLogger(__name__)

# ISO 639-1 (Whisper) -> ISO 639-3 (uroman romanisation). Extend as studies add
# languages; used to pick the uroman language when romanising non-Latin text.
ISO1_TO_ISO3: dict[str, str] = {
    "en": "eng",
    "de": "deu",
    "fr": "fra",
    "el": "ell",
    "nl": "nld",
}

# One aligned word span: ``(text, start, stop)`` with clip-relative times in
# seconds. Deliberately *not* named ``Word`` -- that is a neuralset event type;
# this is just a lightweight timing tuple internal to the ASR utilities.
AsrWordSpan = tuple[str, float, float]

# ``MMS_FA`` sample rate and its romanised Latin vocabulary (lower-case a-z plus
# apostrophe); every alignable token must reduce to these characters.
_SAMPLE_RATE = 16_000
_MMS_VOCAB = frozenset("abcdefghijklmnopqrstuvwxyz'")
# torchaudio pipelines for align_words; both share _MMS_VOCAB and blank index 0
_ALIGNMENT_BUNDLES = {"mms": "MMS_FA", "wav2vec2": "WAV2VEC2_ASR_BASE_960H"}

# Lazily-constructed :class:`uroman.Uroman` instance (loading its data tables is
# expensive, so build it once per process on first non-Latin word).
_UROMAN: tp.Any = None


def _uroman_romanize(text: str, iso3: str | None) -> str | None:
    """Romanise *text* with uroman (``iso3`` language hint), or ``None``.

    Returns ``None`` when uroman is unavailable so the caller can skip the word.
    """
    global _UROMAN
    try:
        if _UROMAN is None:
            from uroman import Uroman

            _UROMAN = Uroman()
        return _UROMAN.romanize_string(text, lcode=iso3)
    except Exception:  # uroman missing or romanisation failure
        return None


def _strip_to_vocab(text: str) -> str:
    """Accent-fold + lower-case *text* and keep only ``MMS_FA`` vocab chars."""
    folded = unicodedata.normalize("NFKD", text)
    folded = "".join(c for c in folded if not unicodedata.combining(c)).lower()
    return "".join(c for c in folded if c in _MMS_VOCAB)


def _normalize_word(raw: str, iso3: str | None) -> str | None:
    """Reduce *raw* to an ``MMS_FA``-tokenizable string, or ``None`` to skip it.

    Latin scripts fold to the vocab directly; anything left non-empty (Greek,
    CJK, …) is romanised via uroman first.
    """
    direct = _strip_to_vocab(raw)
    if direct:
        return direct
    romanized = _uroman_romanize(raw, iso3)
    if romanized is None:
        return None
    return _strip_to_vocab(romanized) or None


@functools.cache
def _alignment_model(model: str, device: str) -> tuple[tp.Any, dict[str, int]]:
    """Load an :data:`_ALIGNMENT_BUNDLES` acoustic model and its label ids, once."""
    import torchaudio

    bundle = getattr(torchaudio.pipelines, _ALIGNMENT_BUNDLES[model])
    label_ids = {c.lower(): i for i, c in enumerate(bundle.get_labels())}
    return bundle.get_model().to(device).eval(), label_ids


def align_words(
    clip: np.ndarray,
    words: tp.Sequence[str],
    *,
    model: tp.Literal["mms", "wav2vec2"] = "mms",
    device: str = "cuda",
    iso3: str | None = None,
) -> list[AsrWordSpan]:
    """Forced-align *words* to *clip* (16 kHz mono float32).

    Returns one clip-relative ``(word, start, stop)`` per word, in order.
    ``model="wav2vec2"`` is English-only; ``iso3`` picks the uroman language for
    non-Latin words.
    """
    import torchaudio

    normalized = [_normalize_word(w, iso3) for w in words]
    unalignable = [w for w, n in zip(words, normalized) if not n]
    if unalignable:
        raise ValueError(
            f"{unalignable[:5]}: no character in the {model!r} vocabulary "
            f"({''.join(sorted(_MMS_VOCAB))}); drop them before aligning"
        )
    acoustic, label_ids = _alignment_model(model, device)
    separator = label_ids.get("|")  # wav2vec2 word boundary token
    targets: list[int] = []
    for k, norm in enumerate(tp.cast(list[str], normalized)):
        if k and separator is not None:
            targets.append(separator)
        targets.extend(label_ids[c] for c in norm)
    waveform = torch.from_numpy(clip).unsqueeze(0).to(device)
    with torch.inference_mode():
        emission, _ = acoustic(waveform)
    path, scores = torchaudio.functional.forced_align(
        emission.log_softmax(-1), torch.tensor([targets], device=device), blank=0
    )
    spans = torchaudio.functional.merge_tokens(path[0], scores[0].exp())
    seconds_per_frame = clip.shape[-1] / emission.size(1) / _SAMPLE_RATE
    out: list[AsrWordSpan] = []
    first = 0
    for word, norm in zip(words, tp.cast(list[str], normalized)):
        last = first + len(norm) - 1
        out.append(
            (
                word,
                spans[first].start * seconds_per_frame,
                spans[last].end * seconds_per_frame,
            )
        )
        first = last + 1 + (separator is not None)
    return out


class WhisperAligner:
    """Load faster-whisper (+ optional MMS_FA aligner) once, reuse across clips.

    Parameters
    ----------
    model_name:
        faster-whisper model, e.g. ``"large-v3"``.
    device / compute_type:
        Passed to ``WhisperModel``; ``"cuda"`` / ``"float16"`` for GPU.
    align:
        When ``True`` (default) also load the ``MMS_FA`` forced-alignment model
        for precise onsets; when the model cannot be loaded, transcription
        silently falls back to native word timestamps.
    """

    def __init__(
        self,
        model_name: str = "large-v3",
        device: str = "cuda",
        compute_type: str = "float16",
        *,
        align: bool = True,
    ) -> None:
        from faster_whisper import WhisperModel

        self.device = device
        self.model = WhisperModel(model_name, device=device, compute_type=compute_type)
        self._can_align = align and self._load_aligner(device)

    @staticmethod
    def _load_aligner(device: str) -> bool:
        """Load torchaudio's ``MMS_FA`` model; ``False`` when it cannot be loaded.

        Failure (missing torchaudio / weights download) is non-fatal:
        transcription then falls back to faster-whisper's native word timestamps.
        """
        try:
            _alignment_model("mms", device)
            return True
        except Exception as exc:  # missing dep / download failure
            logger.warning(
                "Could not load torchaudio MMS_FA forced-alignment model (%s); "
                "using faster-whisper native word timestamps.",
                exc,
            )
            return False

    def align(
        self, clip: np.ndarray, text: str, *, iso3: str
    ) -> list[AsrWordSpan] | None:
        """Forced-align *text* to *clip* (16 kHz mono float32) with ``MMS_FA``.

        Words are normalized to the model's romanised Latin vocabulary (Greek and
        other non-Latin scripts via uroman); words that cannot be normalized are
        skipped. Returns clip-relative ``(word, start, stop)`` rows, or ``None``
        when alignment is not possible (no aligner, no alignable words, or a
        runtime error) so the caller can fall back to native word timestamps.
        """
        if not self._can_align:
            return None
        # drop words (numbers, stray punctuation) that reduce to nothing
        words = [raw for raw in text.split() if _normalize_word(raw, iso3)]
        if not words:
            return None
        try:
            return align_words(clip, words, model="mms", device=self.device, iso3=iso3)
        except Exception as exc:  # alignment failure for this clip
            logger.warning(
                "Forced alignment failed for %r (%s); using native word "
                "timestamps for this clip.",
                iso3,
                exc,
            )
            return None

    @staticmethod
    def _dtw_words(seg_list: tp.Any) -> list[AsrWordSpan]:
        """Faster-whisper's own (cross-attention DTW) word timestamps."""
        return [
            (str(w.word).strip(), float(w.start), float(w.end))
            for s in seg_list
            for w in (s.words or [])
            if str(w.word).strip()
        ]

    @tp.overload
    def transcribe(
        self,
        clip: np.ndarray,
        language: str,
        *,
        iso3: str | None = ...,
        return_dtw: tp.Literal[False] = ...,
    ) -> tuple[str, list[AsrWordSpan]]: ...

    @tp.overload
    def transcribe(
        self,
        clip: np.ndarray,
        language: str,
        *,
        iso3: str | None = ...,
        return_dtw: tp.Literal[True],
    ) -> tuple[str, list[AsrWordSpan], list[AsrWordSpan]]: ...

    def transcribe(
        self,
        clip: np.ndarray,
        language: str,
        *,
        iso3: str | None = None,
        return_dtw: bool = False,
    ) -> tuple[str, list[AsrWordSpan]] | tuple[str, list[AsrWordSpan], list[AsrWordSpan]]:
        """Transcribe + word-align a single *clip* (16 kHz mono float32).

        ``language`` is an ISO 639-1 code forced on Whisper; ``iso3`` overrides
        the aligner language (defaults to :data:`ISO1_TO_ISO3`). Returns the
        joined ``sentence`` and clip-relative ``(word, start, stop)`` rows
        (forced-aligned when possible, else the whisper-DTW timestamps).

        When ``return_dtw`` is ``True``, a third list is returned holding
        faster-whisper's own cross-attention-DTW word timestamps *unconditionally*
        (they are computed regardless), for offline comparison against the
        forced-aligned onsets. These DTW rows are diagnostic only and must not be
        emitted as ``Word`` events -- that is reserved for forced alignment.
        """
        seg_list = list(
            self.model.transcribe(clip, language=language, word_timestamps=True)[0]
        )
        sentence = " ".join(str(s.text).strip() for s in seg_list).strip()
        if not sentence:
            return ("", [], []) if return_dtw else ("", [])
        iso3 = iso3 or ISO1_TO_ISO3.get(language)
        dtw_words = self._dtw_words(seg_list)
        aligned = self.align(clip, sentence, iso3=iso3) if iso3 else None
        words = aligned if aligned is not None else dtw_words
        return (sentence, words, dtw_words) if return_dtw else (sentence, words)


def load_audio_16k(path: str) -> np.ndarray:
    """Decode *path* to a 16 kHz mono float32 waveform (faster-whisper input).

    Raises ``RuntimeError`` naming the fix when the installed ``av`` is too new
    for faster-whisper's decoder (requirement checks only test that ``av``
    imports, not its version).
    """
    from faster_whisper.audio import decode_audio

    try:
        return decode_audio(str(path), sampling_rate=16_000)
    except TypeError as error:
        if "metadata_errors" not in str(error):
            raise
        from importlib.metadata import version

        raise RuntimeError(
            "faster-whisper's decode_audio passes av.open(metadata_errors=...), which "
            f"av {version('av')} no longer accepts; install av<19 "
            "(pip install 'av<19')."
        ) from error
