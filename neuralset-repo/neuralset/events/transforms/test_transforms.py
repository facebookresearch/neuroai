# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import json
import logging
import os
import subprocess
import sys
import typing as tp
from pathlib import Path

import numpy as np
import pandas as pd
import pydantic
import pytest
import scipy
from exca.cachedict import CacheDict
from PIL import Image

import neuralfetch.utils
import neuralset as ns
from neuralset.events import etypes
from neuralset.events import transforms as _transf
from neuralset.events.transforms import utils as _tutils
from neuralset.extractors.text import HuggingFaceText

logging.getLogger("exca").setLevel(logging.DEBUG)


def _make_test_events() -> tuple[list[str], pd.DataFrame]:
    sentence = 3 * ("This is a sentence for the unit tests.").split(" ")
    events_list = [
        dict(
            type="Word",
            text=sentence[i],
            start=i,
            duration=0.5,
            language="english",
            timeline="foo",
            split="train",
            sequence_id=0,
        )
        for i in range(len(sentence))
    ]
    events = pd.DataFrame(events_list)
    return sentence, events


@pytest.mark.parametrize(
    "cls",
    [
        _transf.AddContextToWords,
        _transf.AddConcatenationContext,
        _transf.AssignWordSplitAndContext,
    ],
)
def test_removed_context_transforms(cls: type[_transf.EventsTransform]) -> None:
    config = {"sentence_only": False, "max_context_len": 1024}
    with pytest.raises(ValueError, match="add AddAlignedTexts"):
        cls.model_validate(config)


class FeatEnhancer(_transf.EventsTransform):
    feat: ns.extractors.BaseExtractor


def test_sub_discriminator(test_data_path: Path) -> None:
    steps: tp.Any = [
        {"name": "Test2023Fmri", "path": test_data_path, "query": "timeline_index<1"},
        {"name": "FeatEnhancer", "feat": {"name": "Pulse"}},
    ]
    chain = ns.Chain(steps=steps)
    assert len(chain.steps) == 2


def test_transforms_on_study() -> None:
    try:
        STUDY_FOLDER = neuralfetch.utils.root_study_folder()
    except RuntimeError as e:
        pytest.skip(str(e))
    steps: list[tp.Any] = [
        {
            "name": "Bel2026PetitListen",
            "path": STUDY_FOLDER,
            "query": "timeline_index < 1",
        },
        {"name": "AddSentenceToWords", "max_unmatched_ratio": 0.05},
        {"name": "AddAlignedTexts"},
    ]
    events = ns.Chain(steps=steps).run()
    assert "AlignedText" in events.type.values


def _make_test_dataframe(duplicate: int = -1) -> pd.DataFrame:
    text = (
        "Peut-être bien que cet homme est absurde. Cependant il est moins absurde que le roi, que le vaniteux, "
        "que le businessman et que le buveur. Au moins son travail a-t-il un sens. Quand il allume son réverbère, "
        "c'est comme s'il faisait naître une étoile de plus, ou une fleur. Quand il éteint son réverbère ça endort "
        "la fleur ou l'étoile. C'est une occupation très jolie. C'est véritablement utile puisque c'est joli."
    )
    events = []
    for k, w in enumerate(text.split()):
        events.append(
            {
                "text": w.strip(".,"),
                "type": "Word",
                "start": k,
                "duration": 0.2,
                "timeline": "lpp",
            }
        )
        if k == duplicate:
            events.append(events[-1])
    events.append(
        {
            "type": "Text",
            "text": text,
            "start": -0.1,
            "duration": len(events),
            "timeline": "lpp",
            "language": "french",
            "subject": "test-subject",
        }
    )
    return ns.events.standardize_events(pd.DataFrame(events))


def test_standard_text_enhancement(
    tmp_path: Path, recwarn: pytest.WarningsRecorder
) -> None:
    df = _make_test_dataframe()
    df = _transf.AddSentenceToWords()(df)
    # caching may change some values
    cd: tp.Any = CacheDict(folder=tmp_path)
    with cd.write() as writer:
        writer["test"] = df
    df = cd["test"]
    df = cd["test"]
    assert set(df.loc[[37, 38]].type.unique()) == {"Word"}
    df.loc[[37, 38], "sentence"] = [np.nan, ""]
    df = _transf.AssignSentenceSplit(max_unmatched_ratio=0.05)(df)
    assert df.type[2] == df.type[70] == "Word"
    assert (df.split[2], df.split[70]) == ("test", "train"), "the split is deterministic"
    assert np.isnan(df.split[0]), "the full text gets no split"
    df = _transf.AddSentenceToWords()(_make_test_dataframe())
    sentence_row = df.loc[df.type == "Sentence"].iloc[0]
    sentence = ns.events.Event.from_dict(sentence_row)
    assert sentence.type == "Sentence"
    assert sentence.start == pytest.approx(0, abs=1e-4)
    assert sentence.duration == pytest.approx(6.2, abs=1e-4)
    assert sentence_row.subject == "test-subject", "Subject field must be added"


def test_standard_multi_timeline() -> None:
    df = _make_test_dataframe()
    df = pd.concat([df, df.assign(timeline="tl2")], ignore_index=True)
    ksplit = _transf.AssignSentenceSplit()(_transf.AddSentenceToWords()(df))
    ksplit = _transf.AssignKSplits(k=3)(ksplit)
    expected = {"4ee9472d-ksplit1/2", "4ee9472d-ksplit2/2", "4ee9472d-ksplit1/1"}
    assert set(ksplit.loc[ksplit.type == "Word"].split) == expected
    ksplit = _transf.AssignKSplits(k=2, groupby="timeline")(ksplit)
    expected = {"4ee9472d-ksplit1/2", "4ee9472d-ksplit2/2"}
    assert set(ksplit.loc[ksplit.type == "Word"].split) == expected, "repeated timelines"
    assert df.type[70] == "Word"
    df.loc[70, "type"] = "Phoneme"
    df = _transf.AssignSentenceSplit()(_transf.AddSentenceToWords()(df))
    df = _transf.AddSentenceToWords(override_sentences=True)(df)
    df = _transf.AssignSentenceSplit(ratios=(1, 0, 0))(df)
    assert all(x == "train" for x in df.loc[df.type == "Word"].split)


def test_merge_sentences() -> None:
    data = [(1, 4, "x"), (5, 3, "x"), (9, 3, "x"), (10, 3, "y"), (20, 3, "y")]
    seqs = [
        etypes.Sentence(start=s, duration=d, timeline=tl, text="z.") for s, d, tl in data
    ]
    merged = _tutils._merge_sentences(seqs, min_duration=6)
    assert tuple(len(ss) for ss in merged) == (2, 1, 1, 1)
    merged = _tutils._merge_sentences(seqs, min_words=3)
    assert tuple(len(ss) for ss in merged) == (3, 2)


def _make_sentence_events(
    text: str = "he runs. she eats",
    words: tp.Sequence[str] = tuple("he runs. she eats".split()),
    add_sentence_to_words: bool = True,
) -> pd.DataFrame:
    common = dict(timeline="foo", language="english")
    events = [dict(type="Text", start=-0.1, duration=len(words), text=text, **common)]
    events += [
        dict(type="Word", start=float(i), duration=0.1, text=word, **common)
        for i, word in enumerate(words)
    ]
    df = ns.events.standardize_events(pd.DataFrame(events))
    if add_sentence_to_words:
        df = _transf.AddSentenceToWords()(df)
    return df


def test_sentence_to_word_standard() -> None:
    text = "he runs. she eats"
    words = "he runs she eats".split()
    df = _make_sentence_events(text, words)
    assert df.iloc[2].sentence == "he runs. "
    assert df.iloc[-1].sentence == "she eats"
    assert (df[df.type == "Sentence"].language == "english").all()
    df = _make_sentence_events("he runs. yes", "he runs yes".split())
    assert df[df.type == "Sentence"].text.tolist() == ["he runs. ", "yes"]

    words = "I don't run".split()
    df = _make_sentence_events("I don't run", words)
    assert sum(df.type == "Word") == len(words) == 3, "tokenization"


def test_add_sentence_to_words_multiple_text_contexts() -> None:
    common = dict(timeline="foo", language="english")
    events = [
        dict(type="Text", start=-0.1, duration=2, text="he runs.", **common),
        dict(type="Text", start=2.0, duration=2, text="she eats", **common),
        dict(type="Word", start=0.0, duration=0.1, text="he", **common),
        dict(type="Word", start=0.5, duration=0.1, text="runs", **common),
        dict(type="Word", start=2.5, duration=0.1, text="she", **common),
        dict(type="Word", start=3.0, duration=0.1, text="eats", **common),
    ]
    df = ns.events.standardize_events(pd.DataFrame(events))
    out = _transf.AddSentenceToWords()(df)
    sentences = out.loc[out.type == "Sentence", "text"]
    assert len(sentences) == 2
    assert set(sentences) == {"he runs.", "she eats"}


def test_sentence_to_word_missing_word(caplog: pytest.LogCaptureFixture) -> None:
    text = "le petit prince"
    words = ("le", "pince")
    caplog.set_level(logging.WARNING)
    df = _make_sentence_events(text, words)
    assert "Approximately matched" in caplog.text
    assert sum(df.type == "Word") == len(words) == 2
    assert df.iloc[2].sentence == df.iloc[3].sentence
    msg = f"found 'pince' to start at the wrong character in {text!r}"
    assert df.loc[3].sentence_char == 10, msg


@pytest.mark.parametrize(
    "text,words,exp_char",
    [
        ("le petit prince", ("le", "Prince"), 9),
        ("froid d'hiver", ("froid", "hiver"), 8),
        ("froid d'hiver", ("froid", "d'hiver"), 6),
        ("froid d'hiver continental", ("froid", "hiver", "continental"), 14),
        ("froid d'hiver continental", ("froid", "hixer", "continental"), 14),
    ],
)
def test_sentence_to_word_cases(
    text: str, words: tp.Sequence[str], exp_char: int
) -> None:
    df = _make_sentence_events(text, words)
    assert sum(df.type == "Word") == len(words)
    assert df.iloc[0].text == df.iloc[1].text == text, "the Text and its Sentence"
    assert df.iloc[2].sentence == df.iloc[-1].sentence == text
    msg = f"found {words[-1]!r} to start at wrong char in {text!r}"
    assert df.iloc[-1].sentence_char == exp_char, msg


@pytest.mark.parametrize(
    "text,words,exp_chars",
    [
        ("froid d'hiver continental", ("froid", "hiver", "continental"), [0, 8, 14]),
        ("froid d'hiver continental", ("froid", "hixer", "continental"), [0, 8, 14]),
        ("froid d'hiver continental", ("froid", "dixer", "continental"), [0, 8, 14]),
        ("aaaa bbbb cccc cccc", ("aaax", "bbbx", "cccc", "cccc"), [0, 5, 10, 15]),
        ("aaaa bbbb cccc cccc", ("aaaa", "bbbx", "cccx", "cccc"), [0, 5, 10, 15]),
        ("aaaa bbbb cccc dddd", ("aaaa", "bbbx", "cccx", "dddd"), [0, 5, 10, 15]),
        ("aaaa bbbb cccc dddd", ("aaaa", "bbbb", "cccx", "dddx"), [0, 5, 10, 15]),
        ("It's a me, Mario", ("It s", "me", "Maro"), [0, 7, 11]),
        ("le petit prince", ("le", "Prince"), [0, 9]),
        (
            '"Salut, ça va ?".\n"Oui, tranquille."',
            ["salut", "va", "oui", "tranquille"],
            [1, 11, 19, 24],
        ),
        (
            '"Salut, ça va ?".\n"Oui, tranquille."',
            ["salut", "va", "oui", "tranxxxxxx"],
            [1, 11, 19, -1],
        ),
        (
            "Salut, ça va ? Oui, tranquille.",
            ["salut", "va", "oui", "tranquille"],
            [0, 10, 0, 5],
        ),
        # accents
        ("tout à fait", ["tout", "a", "fait"], [0, 5, 7]),
        ("il répondit doucement", ["il", "repondit", "doucement"], [0, 3, 12]),
        ("grâce à toi", ["grace", "a", "toi"], [0, 6, 8]),
        # ligatures
        ("une œuvre d'art", ["une", "oeuvre", "art"], [0, 4, 12]),
        ("le cœur bat", ["le", "coeur", "bat"], [0, 3, 8]),
        # a ligature in a phase-2 gap
        ("l'œuvre rare", ["zz", "oeuvre", "rare"], [-1, 2, 8]),
        ("cœur rouge", ["coeur", "rogue"], [0, 5]),
        ("coeur rouge", ["cœur", "rogue"], [0, 6]),
    ],
)
def test_match_text_words(
    text: str, words: tp.Sequence[str], exp_chars: tp.Sequence[int]
) -> None:
    info = _tutils.TextWordMatcher(text).match(words)
    out_chars = [i.get("sentence_char", -1) for i in info]
    np.testing.assert_array_equal(out_chars, exp_chars)


def test_failure_case() -> None:
    text = "It's supposed to be cement. Well? Well it's copper “Really?”"
    words = text.split()
    info = _tutils.TextWordMatcher(text).match(words)
    assert all(i for i in info), "question marks broke the match"


def test_duplicate() -> None:
    text = "It's supposed to be cement."
    words = text.split()
    words = words[:2] + words[1:]
    info = _tutils.TextWordMatcher(text).match(words)
    assert set(info[1]) == {"sentence"}, "a duplicate gets its sentence, no sentence_char"


def test_gap_sentence_at_boundary() -> None:
    text = "He ran.She walked slowly."
    info = _tutils.TextWordMatcher(text).match(["He", "ran", "She's", "walked", "slowly"])
    assert info[2]["text_char"] == 7
    assert info[2]["sentence"] == "She walked slowly.", "unmatched at a sentence boundary"


def test_unreliable_gap_keeps_gap_sentence() -> None:
    text = "And he laughed again. It'll be fine."
    info = _tutils.TextWordMatcher(text).match(
        ["And", "he", "laughed", "again", "it\\' ll", "be", "fine"]
    )
    assert info[4].get("text_char") is None
    assert info[4].get("sentence") == "It'll be fine."


def test_pending_word_between_repeated_sentence_strings() -> None:
    text = "Hi. Yes please. Hi. End now."
    info = _tutils.TextWordMatcher(text).match(["Hi", "QQQQ", "Hi", "End", "now"])
    assert info[1].get("text_char") is None
    msg = f"back-filled between two same-string sentences: {info[1]}"
    assert info[1].get("sentence") != "Hi. ", msg


def test_gap_punctuated_word_offset() -> None:
    text = "aaa hello! world bbb"
    info = _tutils.TextWordMatcher(text).match(["aaa", "hello!", "world", "bbb"])
    assert info[1].get("text_char") == 4
    assert info[2].get("text_char") == 11, "punctuation in a gap word shifted the next"


@pytest.mark.parametrize("apostrophe", ["'", "\u2019"])
def test_contraction_before_homograph(apostrophe: str) -> None:
    dont = f"don{apostrophe}t"
    text = f"take my advice: examine him carefully. {dont} do it before us, {dont} worry."
    words = ["take", "my", "advice", "examine", "him", "carefully", dont, "do", "it"]
    words += ["before", "us", dont, "wory"]
    info = _tutils.TextWordMatcher(
        text, language="english", merge_contractions=True
    ).match(words)
    assert info[6]["text_char"] == text.index(dont)
    assert info[6]["sentence"] == f"{dont} do it before us, {dont} worry."
    assert info[6]["sentence_char"] == 0
    assert info[7]["text_char"] == text.index("do", text.index(dont) + 1)
    assert info[7]["sentence_char"] == 6
    assert info[12]["text_char"] == text.index("worry")  # gap right of a merged token
    assert all(i for i in info)


@pytest.mark.parametrize(
    "text,language,tokens",
    [
        (
            "I'd've gone, you wouldn't've; IT\u2019S what it 's for.",
            "english",
            ["I'd've", "gone", ",", "you", "wouldn't've", ";", "IT\u2019S", "what"]
            + ["it", "'s", "for", "."],
        ),
        (
            "Lorsqu'il vient, puisqu'elle part, quoiqu'on dise, quelqu'un attend "
            "jusqu'au soir sur la presqu\u2019\u00eele.",
            "french",
            ["Lorsqu'il", "vient", ",", "puisqu'elle", "part", ",", "quoiqu'on"]
            + ["dise", ",", "quelqu'un", "attend", "jusqu'au", "soir", "sur", "la"]
            + ["presqu\u2019\u00eele", "."],
        ),
    ],
)
def test_contraction_tokens(text: str, language: str, tokens: list[str]) -> None:
    matcher = _tutils.TextWordMatcher(text, language=language, merge_contractions=True)
    assert [tok.text for tok in matcher.tokens] == tokens


def test_duplicate_full_pipeline(recwarn: pytest.WarningsRecorder) -> None:
    df = _make_test_dataframe(duplicate=2)
    df = _transf.AddSentenceToWords(max_unmatched_ratio=0.02)(df)
    df = _transf.AssignSentenceSplit(max_unmatched_ratio=0.02)(df)
    df = _transf.AddAlignedTexts()(df)
    ws = [x.message for x in recwarn if "removed in Pydantic V3" not in str(x.message)]
    assert not ws, f"unexpected warnings (e.g. incompatible dtype on setitem): {ws}"
    (aligned,) = ns.events.utils.extract_events(df, types="AlignedText")
    assert isinstance(aligned, etypes.AlignedText)
    spans = zip(aligned.word_char_starts, aligned.word_char_stops)
    words = [aligned.text[start:stop] for start, stop in spans]
    assert words[:5] == ["Peut-être", "bien", "que", "cet", "homme"], (
        "the duplicate must be left out, without shifting the following words"
    )


def test_remove_missing() -> None:
    df = _make_test_dataframe()
    df.loc[:, "context"] = ""
    df.loc[len(df) // 2 :, "context"] = np.nan
    df.loc[:3, "context"] = "blublu"
    out = _transf.RemoveMissing()(df)
    assert tuple(out.type) == ("Text", "Word", "Word", "Word")


@pytest.mark.parametrize("use_string_dtype", [False, True], ids=["object", "string"])
def test_remove_missing_na_treated_as_missing(use_string_dtype: bool) -> None:
    df = _make_test_dataframe()
    n_words = (df.type == "Word").sum()
    df.loc[:, "context"] = "valid"
    word_idx = df.index[df.type == "Word"]
    df.loc[word_idx[0], "context"] = np.nan
    df.loc[word_idx[1], "context"] = ""
    df.loc[word_idx[2], "context"] = pd.NA
    if use_string_dtype:
        df["context"] = df["context"].astype("string")
    out = _transf.RemoveMissing()(df)
    remaining_words = (out.type == "Word").sum()
    assert remaining_words == n_words - 3, "NaN, '' and NA are all missing"
    assert (out.type == "Text").sum() == 1


def test_ensure_texts_concatenates_unspaced_languages() -> None:
    rows = [
        dict(
            type="Word", text=w, start=float(k), duration=0.5, timeline="t", language=lang
        )
        for lang, words in [("zh", "我喜欢猫"), ("en", ["I", "like", "cats"])]
        for k, w in enumerate(words)
    ]
    for lang, expected in [("zh", "我喜欢猫"), ("en", "I like cats")]:
        df = pd.DataFrame([r for r in rows if r["language"] == lang])
        df = ns.events.standardize_events(df)
        out = _transf.EnsureTexts(punctuation=None)(df)
        (text,) = ns.events.utils.extract_events(out, types="Text")
        assert isinstance(text, etypes.Text)
        assert text.text == expected


@pytest.fixture
def blank_chinese(monkeypatch: pytest.MonkeyPatch) -> None:
    """Parse texts with a blank Chinese spaCy pipeline (character tokens, a
    sentencizer), so that the tests run without zh_core_web_lg."""
    spacy = pytest.importorskip("spacy")
    nlp = spacy.blank("zh")
    nlp.add_pipe("sentencizer")
    for module in (_tutils, _transf.text):
        monkeypatch.setattr(module, "parse_text", lambda text, language="": nlp(text))


@pytest.mark.parametrize("language", ["zh", "ZH", "Chinese"])
def test_ensure_texts_ends_unspaced_sentences_with_their_full_stop(
    blank_chinese: None, language: str
) -> None:
    rows = [
        dict(type="Word", text=w, start=float(k), duration=0.5, timeline="t")
        for k, w in enumerate(["你", "呢", "？", "我", "喜欢", "猫"])
    ]
    df = ns.events.standardize_events(pd.DataFrame(rows).assign(language=language))
    (text,) = ns.events.utils.extract_events(_transf.EnsureTexts()(df), types="Text")
    assert isinstance(text, etypes.Text)
    assert text.text == "你呢？我喜欢猫。"


@pytest.mark.parametrize(
    "sentences",
    [
        # single-character words, and a two-character one spaCy may tokenize otherwise
        [
            ["我", "喜", "欢", "这", "个", "样", "子"],
            ["一下", "这", "些", "草", "房", "子"],
        ],
        # a one-character word between repeats of the same character
        [["哈哈", "哈", "哈哈哈"]],
        # a punctuation-only word
        [["我", "喜欢", "猫", "，", "你", "呢"], ["我", "也", "是"]],
    ],
)
def test_text_word_matcher_aligns_unspaced_text_on_characters(
    blank_chinese: None, sentences: list[list[str]]
) -> None:
    text = "".join("".join(sent) + "。" for sent in sentences)
    words = [w for sent in sentences for w in sent]
    matches = _tutils.TextWordMatcher(text, language="zh").match(words)
    expected, pos = [], 0
    for sent in sentences:
        for w in sent:
            expected.append(pos)
            pos += len(w)
        pos += 1  # the full stop
    assert [m.get("text_char") for m in matches] == expected
    assert [m["sentence"] for m in matches] == [
        "".join(sent) + "。" for sent in sentences for _ in sent
    ]


def test_aligned_texts_keep_the_last_word_of_an_ensured_text() -> None:
    # the Text ends at 1.3 + (3.4 - 1.3), 4e-16 s before "sat" does
    rows = [
        dict(type="Word", text=w, start=start, duration=duration, timeline="t")
        for w, start, duration in [
            ("the", 1.3, 0.4),
            ("cat", 2.3, 0.4),
            ("sat", 3.3, 0.1),
        ]
    ]
    df = ns.events.standardize_events(pd.DataFrame(rows))
    texts = _transf.EnsureTexts(punctuation=None)(df)
    (text,) = ns.events.utils.extract_events(texts, types="Text")
    assert text.start + text.duration < 3.3 + 0.1, "the rounding this test is about"
    (aligned,) = ns.events.utils.extract_events(
        _transf.AddAlignedTexts()(texts), types="AlignedText"
    )
    assert isinstance(aligned, etypes.AlignedText)
    assert len(aligned.word_starts) == 3


def test_ensure_texts() -> None:
    words, df = _make_test_events()
    df = ns.events.standardize_events(df)
    assert "Text" not in df.type.values
    result = _transf.EnsureTexts(punctuation=None)(df)
    assert "Text" in result.type.values
    text_row = result[result.type == "Text"].iloc[0]
    assert text_row.timeline == "foo"
    assert len(_transf.EnsureTexts()(result)) == len(result), "a Text exists already"
    words[7] = 'tests?"'
    raw = df.assign(text=["this", *words[1:-1], "tests"])
    spacy_result = _transf.EnsureTexts(punctuation="spacy")(raw)
    spacy_text = spacy_result[spacy_result.type == "Text"].iloc[0].text
    assert spacy_text == " ".join(words), "capitals and periods only where missing"
    df2 = df.copy()
    df2["timeline"] = "bar"
    both = ns.events.standardize_events(pd.concat([df, df2], ignore_index=True))
    multi = _transf.EnsureTexts(punctuation=None)(both)
    assert len(multi[multi.type == "Text"]) == 2
    assert set(multi[multi.type == "Text"].timeline) == {"foo", "bar"}


def test_ensure_texts_encloses_words() -> None:
    df = pd.DataFrame(
        dict(
            type="Word",
            text=["it", "is"],
            start=[39.298, 3463.038],
            duration=0.49,
            timeline="test",
        )
    )
    result = _transf.EnsureTexts(punctuation=None)(df)
    text = result.loc[result.type == "Text"].iloc[0]
    encl = ns.segments.find_enclosed(
        result, start=float(text.start), duration=float(text.duration), tolerance=1e-6
    )
    words = result.index[result.type == "Word"]
    assert words.isin(encl).all()


@pytest.mark.skipif("CI" in os.environ, reason="DL punctuation model not in CI")
def test_ensure_texts_fullstop() -> None:
    _, df = _make_test_events()
    df["text"] = df.text.str.rstrip(".")  # else restoration has nothing to add
    df = ns.events.standardize_events(df)
    result = _transf.EnsureTexts(punctuation="fullstop")(df)
    text_row = result[result.type == "Text"].iloc[0]
    assert text_row.text != " ".join(df[df.type == "Word"].text)
    assert "." in text_row.text


@pytest.mark.parametrize("use_extra", [False, True])
def test_event_aligner(
    tmp_path: Path, use_extra: bool, caplog: pytest.LogCaptureFixture
) -> None:
    fp = tmp_path / "fake.data"
    fp.touch()
    extra: tp.Any = {"extra": {"cond": "A"}} if use_extra else {}
    events = [
        etypes.Meg(
            start=0, duration=10, filepath=fp, timeline="tl1", frequency=10, subject="s1"
        ),
        etypes.Word(start=1, duration=2, text="blublu", timeline="tl1", **extra),
        etypes.Image(start=2, duration=1, filepath=fp, timeline="tl1", **extra),
        etypes.Word(start=4, duration=1, text="other", timeline="tl1", **extra),
        etypes.Meg(
            start=0, duration=10, filepath=fp, timeline="tl2", frequency=10, subject="s1"
        ),
        etypes.Word(start=5, duration=1, text="blublu", timeline="tl2", **extra),
    ]
    df = pd.DataFrame([e.to_dict() for e in events])
    df = ns.events.standardize_events(df)
    trigger_field: tp.Any = ("text", "cond") if use_extra else "text"
    enh = _transf.AlignEvents(
        trigger_type="Word", trigger_field=trigger_field, types_to_align="Meg"
    )
    if use_extra:
        assert "{'cond'}" in caplog.text
    out = enh(df)
    out = ns.events.standardize_events(out)
    origin = df.loc[out.origin_index, ["type", "duration", "timeline"]]
    aligned = out[["type", "duration", "origin_timeline"]]
    msg = "origin_index: the input row of each aligned event"
    assert origin.values.tolist() == aligned.values.tolist(), msg
    segments = {
        seg.trigger.text: seg  # type: ignore[attr-defined]
        for seg in ns.segments.list_segments(out, out.type == "Word")
    }
    assert len(segments) == 2
    assert len(segments["blublu"].ns_events) == 4
    suffix = ",A" if use_extra else ""
    assert ("AlignEvents:blublu" + suffix,) * 4 == tuple(
        e.timeline for e in segments["blublu"].ns_events
    )
    assert len(segments["other"].ns_events) == 2


def test_short_aligned_timeline_name() -> None:
    out = _transf.AlignEvents._gen_timeline_name(("abc" * 12, 12))
    assert out == "abcabcab..bcabcabc,12,20c1ffef"


def test_query_events():
    _, events = _make_test_events()
    new_events = _transf.QueryEvents(query="text == 'a'")(events)
    assert (new_events.text == "a").all()
    with pytest.raises(ValueError):
        _transf.QueryEvents(query="text = 'a'")


@pytest.mark.parametrize(
    "query",
    [
        "index >= 0",
        "text == 'a'",
        "timeline_index < 3",
        "subject == 'subject1' and timeline_index < 2",
        "type in ['Word', 'Audio']",
        "text == '@'",
    ],
)
def test_check_query_valid(query: str) -> None:
    assert ns.base.validate_query(query) == query


@pytest.mark.parametrize(
    "query,match",
    [
        ("text = 'a'", "is not valid"),
        ("index >=", "is not valid"),
        ("def foo():", "is not valid"),
        ("import os", "is not valid"),
        ("index == @my_var", "uses '@'"),
    ],
)
def test_check_query_invalid(query: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ns.base.validate_query(query)


def _make_index_test_events() -> pd.DataFrame:
    """3 subjects x 2 timelines x 2 words = 12 rows."""
    events_list = []
    for subj_idx, subject in enumerate(["s1", "s2", "s3"]):
        for tl_idx, timeline in enumerate(["tl_a", "tl_b"]):
            for word_idx, word in enumerate(["hello", "world"]):
                events_list.append(
                    dict(
                        type="Word",
                        text=word,
                        start=float(subj_idx * 4 + tl_idx * 2 + word_idx),
                        duration=0.5,
                        subject=subject,
                        timeline=f"{subject}_{timeline}",
                    )
                )
    return pd.DataFrame(events_list)


@pytest.mark.parametrize(
    "query,expected_len,expected_subjects,expected_timelines",
    [
        ("subject_index < 2", 8, {"s1", "s2"}, 4),
        ("subject_timeline_index < 1", 6, {"s1", "s2", "s3"}, 3),
        ("subject_index < 2 and subject_timeline_index == 0", 4, {"s1", "s2"}, 2),
        ("subject == 's1'", 4, {"s1"}, 2),
        ("subject == 's1' or text == 'x_index'", 4, {"s1"}, 2),
    ],
)
def test_query_events_index_columns(
    query: str, expected_len: int, expected_subjects: set, expected_timelines: int
) -> None:
    events = _make_index_test_events()
    result = _transf.QueryEvents(query=query)(events)
    assert len(result) == expected_len
    assert set(result.subject) == expected_subjects
    assert result.timeline.nunique() == expected_timelines
    for col in ("subject_index", "subject_timeline_index"):
        assert col not in result.columns


def test_query_events_index_ambiguous():
    events = _make_index_test_events()
    events["subject_index"] = 99
    with pytest.raises(ValueError, match="Ambiguous"):
        _transf.QueryEvents(query="subject_index < 2")(events)


def test_query_events_index_preserves_insertion_order():
    events_list = []
    for subject in ["subj_b", "subj_a"]:
        for tl in ["tl1", "tl2"]:
            events_list.append(
                dict(
                    type="Word",
                    text="hello",
                    start=0.0,
                    duration=0.5,
                    subject=subject,
                    timeline=f"{subject}_{tl}",
                )
            )
    events = pd.DataFrame(events_list)  # subj_b first
    result = _transf.QueryEvents(query="subject_index < 1")(events)
    assert set(result.subject) == {"subj_b"}, "indices follow appearance, not sorting"
    result2 = _transf.QueryEvents(query="timeline_index < 2")(events)
    assert set(result2.subject) == {"subj_b"}
    assert set(result2.timeline) == {"subj_b_tl1", "subj_b_tl2"}


def test_create_column():
    _, events = _make_test_events()
    new_events = _transf.CreateColumn(
        column="split",
        default_value="train",
        query_row="text == 'a'",
        query_value="test",
        on_column_exists="ignore",
    )(events)
    assert (new_events[new_events.split == "train"].text != "a").all()
    assert (new_events[new_events.split == "test"].text == "a").all()
    is_a = events.text == "a"
    for default in (-1.0, None):
        new_events = _transf.CreateColumn(
            column="new_duration",
            default_value=default,
            query_row="text == 'a'",
            query_column_name="duration",
        )(events.copy())
        assert (new_events[is_a].new_duration == 0.5).all()
        others = new_events[~is_a].new_duration
        assert (others.isna() if default is None else others == default).all()
    exists = _transf.CreateColumn(
        column="type",
        default_value="train",
        query_row="text == 'a'",
        query_value="test",
        on_column_exists="raise",
    )
    with pytest.raises(ValueError):
        exists(events)
    with pytest.raises(pydantic.ValidationError):  # a value and a column
        _transf.CreateColumn(
            column="type",
            default_value="train",
            query_row="text == 'a'",
            query_value="test",
            query_column_name="test",
            on_column_exists="raise",
        )


def test_select_idx():
    _, events = _make_test_events()
    events.loc[0, "timeline"] = "bar"
    assert events.timeline.nunique() == 2

    for idx in (0, [0]):
        transform = _transf.SelectIdx(column="timeline", idx=idx)
        events_ = transform(events)
        assert events_.timeline.nunique() == 1
    with pytest.raises(ValueError, match="greater than or equal to 0"):
        _transf.SelectIdx(column="timeline", idx=-1)  # code of missing values


class FakeChapter(_transf.EventsTransform):
    path: Path

    @classmethod
    def _exclude_from_cls_uid(cls) -> list[str]:
        return super()._exclude_from_cls_uid() + ["path"]

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        out = []
        for tl, df in events.groupby("timeline"):
            kw = dict(timeline=tl, subject=df.subject.values[0])
            meg_fp = df.loc[df.type == "Meg", "filepath"].iloc[0]
            sound = self.path / "noise.wav"
            out.extend(
                [
                    dict(start=0, type="Meg", filepath=meg_fp, **kw),
                    dict(start=1, type="Audio", filepath=sound, **kw),
                    dict(start=1.0, duration=0.5, type="Word", text="hello", **kw),
                    dict(start=2.0, duration=0.5, type="Word", text="world", **kw),
                ]
            )
        df = pd.DataFrame(out)
        df = ns.events.standardize_events(df)

        return df


class Nothing(_transf.EventsTransform):
    is_default: int = 12

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        return events


def _custom_study(test_data_path: Path, tmp_path: Path) -> ns.Chain:
    create_wav(tmp_path / "noise.wav", fs=44100, duration=10)
    steps: list[tp.Any] = [
        # in-process
        {"name": "Test2023Meg", "path": test_data_path, "timelines": {"infra": None}},
        FakeChapter(path=tmp_path, infra="Cached"),  # type: ignore
        "Nothing",
        _transf.ChunkEvents(event_type_to_chunk="Audio", max_duration=5.0),
    ]
    return ns.Chain(
        steps=steps,
        infra={"backend": "Cached", "folder": tmp_path / "cache"},  # type: ignore[arg-type]
    )


def test_chunk(test_data_path: Path, tmp_path: Path) -> None:
    chain = _custom_study(test_data_path, tmp_path)
    events = chain.run().query('type=="Audio"')
    assert len(events) == 6
    assert events.duration.max() == 5.0


def test_configure_event_loader(test_data_path: Path) -> None:
    base_events = pd.DataFrame(
        [
            dict(
                type="Fmri",
                filepath="method:_load?timeline=tl1",
                start=0,
                duration=1.0,
                timeline="tl1",
                space="custom",
                subject="test",
                frequency=1.0,
            ),
            dict(
                type="Meg",
                filepath="method:_load_meg?timeline=tl1",
                start=0,
                duration=1.0,
                timeline="tl1",
            ),
        ]
    )
    events = pd.concat(
        [
            base_events,
            pd.DataFrame(
                [
                    dict(
                        type="Fmri",
                        filepath="/plain/path.nii",
                        start=1,
                        duration=1.0,
                        timeline="tl1",
                        space="custom",
                        subject="test",
                        frequency=1.0,
                    )
                ]
            ),
        ]
    )
    transform = _transf.ConfigureEventLoader(event_types="Fmri", params={"space": "MNI"})
    result = transform(events)

    fmri_rows = result[result.type == "Fmri"]
    assert fmri_rows.iloc[0].filepath == "method:_load?timeline=tl1&space=MNI"
    assert fmri_rows.iloc[1].filepath == "/plain/path.nii", "a plain path is kept"
    meg_path = result[result.type == "Meg"].iloc[0].filepath
    assert "space=MNI" not in meg_path, "only the configured event types"
    multi = _transf.ConfigureEventLoader(
        event_types=("Fmri", "Meg"),
        params={"preprocessing": "hp"},
    )
    assert all("preprocessing=hp" in fp for fp in multi(base_events).filepath)

    # SpecialLoader JSON filepaths
    study_events = ns.Study(
        name="Test2023Fmri",
        path=test_data_path,
    ).run()
    sl_transform = _transf.ConfigureEventLoader(
        event_types="Fmri",
        params={"space": "MNI", "resolution": "2mm"},
    )
    sl_result = sl_transform(study_events)
    assert json.loads(sl_result[sl_result.type == "Fmri"].iloc[0].filepath)["kwargs"] == {
        "space": "MNI",
        "resolution": "2mm",
    }


def test_per_step_validation_in_chain() -> None:
    class DropType(_transf.EventsTransform):
        def _run(self, events: pd.DataFrame) -> pd.DataFrame:
            return events.drop(columns=["type"])

    _, events = _make_test_events()
    transform = DropType()
    for run in (transform, transform._run):  # _run validates too, as in a chain
        with pytest.raises(ValueError, match='"type" column'):
            run(events)


def create_wav(fp: Path, fs: int = 44100, duration: float = 10) -> None:
    y = np.random.randn(int(duration * fs))
    scipy.io.wavfile.write(fp, fs, y)


def test_deterministic_splitter() -> None:
    with pytest.raises(ValueError):
        splitter = _tutils.DeterministicSplitter(ratios=dict(train=0.5))
    splitter = _tutils.DeterministicSplitter(ratios=dict(train=0.5, test=0.5))
    assert splitter("0") == "train"
    assert splitter("1") == "test"
    assert splitter("10101001010101") == "train"


def test_cluster_assignment():
    test_cases: list[dict[str, tp.Any]] = [
        {
            "clusters": [0, 0, 0, 0, 1, 1, 1, 2, 2, 3],
            "expected_splits": "train train train train val val val test test train",
            "ratios": {"train": 0.5, "val": 0.3, "test": 0.2},
        },
        {
            "clusters": [0, 0, 1, 1, 2, 2, 3, 3, 4, 5],
            "expected_splits": "train train train train train train train train test val",
            "ratios": {"train": 0.85, "val": 0.10, "test": 0.05},
        },
        {
            "clusters": [0, 0, 1, 1, 1, 2, 3, 4, 4, 5],
            "expected_splits": "train train val val val train test test test test",
            "ratios": {"train": 0.3, "val": 0.3, "test": 0.4},
        },
    ]

    for case in test_cases:
        splitter = _transf.SimilaritySplitter(
            extractor=ns.extractors.text.TfidfEmbedding(), ratios=case["ratios"]
        )
        clusters = case["clusters"]
        result = splitter._cluster_assignment(clusters)
        assert result == case["expected_splits"].split(), case["ratios"]
    with pytest.raises(ValueError, match="2 clusters for 3 splits"):
        splitter._cluster_assignment([0, 0, 0, 1, 1])


def test_sentences_dataset():
    mock_events = []
    sentences = [
        "I want to play with the cat",
        "I have a dog",
        "I want to play with the beautiful cat",
        "I am living in Brooklyn",
        "How are you",  # stop words only: null TF-IDF embedding
        "How are you",
    ]

    for sentence in sentences:
        mock_events.append(
            {
                "type": "Sentence",
                "start": 0,
                "timeline": "",
                "duration": 0.1,
                "text": sentence,
            }
        )

    mock_events.append(
        {
            "type": "Image",
            "start": 0,
            "duration": None,
            "text": "",
        }
    )

    mock_events = pd.DataFrame(mock_events)
    splitter = _transf.SimilaritySplitter(
        extractor=ns.extractors.text.TfidfEmbedding(),
        threshold=0.5,
    )
    mock_events = splitter(mock_events)

    not_sentence_event = mock_events[mock_events["type"] != "Sentence"]
    events_empty_split = mock_events[mock_events["split"] == ""]
    n_empty = len(events_empty_split)
    n_non_sent = len(not_sentence_event)
    assert n_empty == n_non_sent, "non-Sentence events must get an empty split"

    splits = mock_events["split"]
    assert splits[0] == splits[2], "Similar sentences should be grouped"
    assert splits[0] != splits[3], "Dissimilar sentences should not be grouped"
    clusters = splitter.compute_clusters(mock_events)["cluster_id"]
    assert clusters[4] == clusters[5], "Identical sentences must be grouped"
    copies = splitter.compute_clusters(mock_events.iloc[[0, 0]])
    assert copies["cluster_id"].to_list() == [0, 0]


def test_similarity_splitter_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentences = [
        "I want to play with the cat",
        "I have a dog",
        "I want to play with the beautiful cat",
        "I am living in Brooklyn",
    ]
    events = pd.DataFrame(
        [
            dict(type="Sentence", start=0, timeline="", duration=0.1, text=s)
            for s in sentences
        ]
    )

    def clusters(threshold: float) -> list[int]:
        splitter = _transf.SimilaritySplitter(
            extractor=ns.extractors.text.TfidfEmbedding(),
            threshold=threshold,
            cache_folder=tmp_path,
        )
        return splitter.compute_clusters(events)["cluster_id"].tolist()

    first = clusters(0.5)
    assert first[0] == first[2] != first[3], "the first call must cluster"
    # another CPU can break near-ties differently: the stored clusters win
    monkeypatch.setattr(
        _transf.SimilaritySplitter,
        "_similarity_clustering",
        lambda self, embeddings: list(range(len(embeddings))),
    )
    assert clusters(0.5) == first, "the stored clusters must be read back"
    assert clusters(0.6) == [0, 1, 2, 3], "another threshold must not read them"


def create_image(path: Path, pixel_value: int) -> None:
    image_shape = (100, 100)
    img_array = np.ones(image_shape, dtype=np.uint8) * pixel_value
    img = Image.fromarray(img_array)
    img.save(path)


@pytest.fixture
def image_fpaths(tmp_path: Path):
    pixel_values = [1, 1, 250, 30]
    filepaths = [tmp_path / f"image_{k + 1}.png" for k in range(len(pixel_values))]

    for fp, value in zip(filepaths, pixel_values):
        create_image(fp, value)

    return filepaths


def test_similarity_splitter(image_fpaths: list[Path]) -> None:
    mock_events = pd.DataFrame(
        {
            "type": ["Image"] * len(image_fpaths) + ["Sentence"],
            "start": [0] * len(image_fpaths) + [0],
            "timeline": [""] * len(image_fpaths) + [""] * 1,
            "duration": [0.1] * len(image_fpaths) + [None],
            "filepath": [str(filepath) for filepath in image_fpaths] + [None],
        }
    )

    feat = ns.extractors.image.HuggingFaceImage(device="cpu", layers=1.0)
    splitter = _transf.SimilaritySplitter(extractor=feat)
    events = splitter(mock_events)

    not_image_event = events[events["type"] != "Image"]
    events_empty_split = events[events["split"] == ""]

    n_empty = len(events_empty_split)
    n_non_img = len(not_image_event)
    assert n_empty == n_non_img, "non-Image events must get an empty split"

    splits = events["split"]
    assert splits[0] == splits[1], "Similar images should be grouped"
    assert splits[0] != splits[2], "Dissimilar images should not be grouped"

    splitted_events = splitter.compute_clusters(mock_events)
    clusters = splitted_events["cluster_id"].to_list()
    assert clusters[0] == clusters[1] and len(set(clusters)) == 3, clusters
    assert (splitted_events.type == "Image").all()
    assert splitted_events.shape[0] == 4


def test_sklearn_split() -> None:
    events = pd.DataFrame(
        {
            "type": ["Word"] * 20,
            "start": [float(i) for i in range(20)],
            "duration": [1.0] * 20,
            "timeline": [f"session_{i // 2}" for i in range(20)],
        }
    )
    kw: tp.Any = dict(
        split_by="timeline",
        valid_split_ratio=0.2,
        valid_random_state=42,
        test_random_state=42,
    )
    # basic split
    output = _transf.SklearnSplit(test_split_ratio=0.1, **kw)(events)
    assert set(output["split"]) == {"train", "val", "test"}
    assert output.split.value_counts().to_dict() == {"train": 14, "val": 4, "test": 2}
    output = _transf.SklearnSplit(test_split_ratio=0.0, **kw)(events)
    assert output.split.value_counts().to_dict() == {"train": 16, "val": 4}
    splitter = _transf.SklearnSplit(**kw | dict(valid_split_ratio=0, test_split_ratio=1))
    assert splitter(events).split.value_counts().to_dict() == {"test": 20}
    # stratified split
    events["label"] = events.index // 10
    output = _transf.SklearnSplit(test_split_ratio=0.2, stratify_by="label", **kw)(events)
    assert output.split.value_counts().to_dict() == {"train": 12, "val": 4, "test": 4}
    assert output.value_counts(["split", "label"]).to_dict() == {
        ("train", 1): 6,
        ("train", 0): 6,
        ("val", 0): 2,
        ("val", 1): 2,
        ("test", 1): 2,
        ("test", 0): 2,
    }
    # several labels within a split_by group
    events["label"] = events.index % 2
    with pytest.raises(ValueError, match="Stratified splitting requires unique values"):
        _transf.SklearnSplit(test_split_ratio=0.2, stratify_by="label", **kw)(events)
    events = events.drop(columns="label")
    splitter = _transf.SklearnSplit(test_split_ratio=0.2, **kw)

    def mapping(df: pd.DataFrame) -> dict[str, str]:
        return dict(zip(df.timeline, df.split))

    reference = mapping(splitter(events.copy()))
    shuffled = events.sample(frac=1.0, random_state=0).reset_index(drop=True)
    assert mapping(splitter(shuffled)) == reference, "the split depends on the row order"


def _subject_words(subjects: list[str]) -> pd.DataFrame:
    """Two Word events per subject, one timeline each."""
    n = 2 * len(subjects)
    return pd.DataFrame(
        {
            "type": ["Word"] * n,
            "start": [float(i) for i in range(n)],
            "duration": [1.0] * n,
            "timeline": [subjects[i // 2] for i in range(n)],
            "subject": [subjects[i // 2] for i in range(n)],
        }
    )


@pytest.fixture
def phoneme_events() -> pd.DataFrame:
    phonemes = [("blu", "t"), ("blublu", "t"), ("blublu", "u"), ("blublublu", "v")]
    rows = [
        dict(type="Phoneme", start=float(i), duration=1.0, text=text, timeline=timeline)
        for i, (timeline, text) in enumerate(phonemes)
    ]
    rows.append(dict(type="Word", start=0.0, duration=1.0, text="table", timeline="blu"))
    return ns.events.standardize_events(pd.DataFrame(rows))


def test_predefined_train_test_split(phoneme_events: pd.DataFrame) -> None:
    transform = _transf.PredefinedSplit(
        event_type="Phoneme",
        test_split_query="(type == 'Phoneme') & (text == 't')",
        col_name="split",
        valid_split_by="timeline",
        valid_split_ratio=0.5,
        valid_random_state=33,
    )
    new_events = transform(phoneme_events.assign(split="existing"))
    assert len(new_events) == len(phoneme_events)
    phonemes = new_events[new_events.type == "Phoneme"]
    assert phonemes.loc[phonemes.split == "test", "text"].tolist() == ["t", "t"]
    assert phonemes.loc[phonemes.split == "val", "timeline"].tolist() == ["blublublu"]
    assert set(phonemes.split) == {"train", "val", "test"}
    others = new_events[new_events.type != "Phoneme"]
    assert (others.split == "existing").all(), "only event_type is split"


def test_predefined_split_valid_query_overrides_the_random_draw(
    phoneme_events: pd.DataFrame,
) -> None:
    transform = _transf.PredefinedSplit(
        event_type="Phoneme",
        test_split_query="text == 't'",
        valid_split_query="timeline == 'blublublu'",
    )
    new_events = transform(phoneme_events)
    phonemes = new_events[new_events.type == "Phoneme"]
    assert (phonemes.loc[phonemes.split == "test", "text"] == "t").all()
    held = phonemes[phonemes.text != "t"]
    assert (held.split == "val").eq(held.timeline == "blublublu").all()
    with pytest.raises(ValueError, match="selects no training events"):
        _transf.PredefinedSplit(
            test_split_query="text == 't'", valid_split_query="text == 't'"
        )(phoneme_events)


@pytest.fixture
def chronological_events() -> pd.DataFrame:
    """Two timelines of 100 Word events at 1 Hz, plus one spanning Ieeg row, shuffled
    against splits reading the row order rather than ``start``."""
    rows = []
    for timeline in ("tl_a", "tl_b"):
        rows.append(
            dict(
                type="Ieeg",
                start=0.0,
                duration=100.0,
                frequency=100.0,
                filepath=":.fif",
                subject=timeline,
                timeline=timeline,
            )
        )
        rows += [
            dict(
                type="Word",
                start=float(i),
                duration=0.3,
                text=f"w{i}",
                timeline=timeline,
            )
            for i in range(100)
        ]
    events = pd.DataFrame(rows).sample(frac=1.0, random_state=0).reset_index(drop=True)
    return ns.events.standardize_events(events)


@pytest.mark.parametrize("fold,train_after", [(0, 0), (2, 40)])
def test_chronological_split_layout(
    chronological_events: pd.DataFrame, fold: int, train_after: int
) -> None:
    new_events = _transf.ChronologicalSplit(fold=fold)(chronological_events)
    held_out = ["val"] * 5 + ["test"] * 10 + ["val"] * 5
    expected = ["train"] * (80 - train_after) + held_out + ["train"] * train_after
    words = new_events[new_events.type == "Word"]
    for _, group in words.groupby("timeline"):
        assert list(group.sort_values("start").split) == expected


def test_chronological_split_rejections(chronological_events: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="too few to cut"):
        _transf.ChronologicalSplit()(
            chronological_events[chronological_events.start < 5.0]
        )
    words = chronological_events.type == "Word"
    silent = words & chronological_events.start.between(38.0, 62.0)
    chronological_events["code"] = None
    chronological_events.loc[words, "code"] = "speech"
    chronological_events.loc[silent, "code"] = "pause"
    # fold 2 holds out 40-60%, inside the pause
    with pytest.raises(
        ValueError, match=r"fold 2's held-out window lacks code \['speech'\]"
    ):
        _transf.ChronologicalSplit(fold=2, stratify_by="code")(chronological_events)


def test_chronological_split_val_only_per_block(
    chronological_events: pd.DataFrame,
) -> None:
    # labels in two blocks of 50 per timeline; tl_b already held out as test
    words = chronological_events.type == "Word"
    chronological_events.loc[words, "code"] = chronological_events.start[words] // 50
    events = _transf.PredefinedSplit(
        event_type="Word", test_split_query="timeline == 'tl_b'", valid_split_by=None
    )(chronological_events)
    new_events = _transf.ChronologicalSplit(
        group_by=["timeline", "code"],
        query="split == 'train'",
        valid_split_ratio=0.2,
        test_split_ratio=0.0,
        stratify_by="code",
    )(events)
    split_words = new_events[new_events.type == "Word"]
    assert (split_words.loc[split_words.timeline == "tl_b", "split"] == "test").all()
    for _, block in split_words[split_words.timeline == "tl_a"].groupby("code"):
        assert list(block.sort_values("start").split) == ["train"] * 40 + ["val"] * 10


def test_deterministic_split() -> None:
    subjects = [f"Study2025/{i:03d}" for i in range(500)]
    splitter = _transf.DeterministicSplit(split_by="subject", test_split_ratio=0.2)

    def mapping(df: pd.DataFrame) -> dict[str, str]:
        return dict(zip(df.subject, df.split))

    reference = mapping(splitter(_subject_words(subjects)))
    fractions = pd.Series(reference).value_counts(normalize=True)
    assert 0.15 < fractions["test"] < 0.25 and 0.15 < fractions["val"] < 0.25
    subset = _subject_words(subjects[::3]).sample(frac=1.0, random_state=0)
    assert mapping(splitter(subset)) == {s: reference[s] for s in subjects[::3]}, (
        "a group's split must depend on its own value only, not on the other groups"
    )
    sibling = [subject.replace("Study2025/", "Study2025Rest/") for subject in subjects]
    output = mapping(splitter(_subject_words(sibling)))
    msg = "the same ID in another study must be another group"
    assert [output[s] for s in sibling] != [reference[s] for s in subjects], msg
    strip = _transf.DeterministicSplit(
        split_by="subject", test_split_ratio=0.2, remove_regex="^[^/]+/"
    )
    stripped = mapping(strip(_subject_words(subjects)))
    output = mapping(strip(_subject_words(sibling)))
    msg = "the same group once the study prefix is removed"
    assert [output[s] for s in sibling] == [stripped[s] for s in subjects], msg
    with pytest.raises(Exception):
        _transf.DeterministicSplit(remove_regex="(")
    with pytest.raises(ValueError, match="must be <= 1.0"):
        _transf.DeterministicSplit(valid_split_ratio=0.6, test_split_ratio=0.6)


@pytest.mark.parametrize("n_groups", [3, 4, 6])
def test_deterministic_split_fills_empty_splits(n_groups: int) -> None:
    events = _subject_words([f"Study2025/{i}" for i in range(n_groups)])
    for seed in range(20):
        output = _transf.DeterministicSplit(
            split_by="subject", valid_random_state=seed, test_random_state=seed
        )(events)
        assert set(output.split) == {"train", "val", "test"}, seed


def test_hash_score() -> None:
    score = _tutils.hash_score("01", 33, "test")
    assert 0 <= score < 1
    assert score == _tutils.hash_score("01", 33, "test")
    assert score != _tutils.hash_score("01", 33, "val")
    assert score != _tutils.hash_score("01", 34, "test")


def _cv_events() -> pd.DataFrame:
    """3 subjects x 2 sessions, each a recording then 4 trials labelled 0/1."""
    rows: list[dict[str, tp.Any]] = []
    for subject in "abc":
        for session in "12":
            tl = dict(subject=subject, session=session, timeline=subject + session)
            rows.append(dict(type="Eeg", start=0.0, duration=10.0, **tl))
            rows += [
                dict(type="Stimulus", start=1.0 + t, duration=0.5, code=t % 2, **tl)
                for t in range(4)
            ]
    return pd.DataFrame(rows)


_CV_SCHEMES: dict[str, dict[str, tp.Any]] = {  # the --cv presets of neuralbench
    "cross_subject": dict(split_by="subject"),
    "cross_session": dict(split_by="session", within=["subject"]),
    "within_session": dict(
        split_by="_index", within=["subject", "session"], n_folds=2, stratify_by="code"
    ),
}


@pytest.mark.parametrize(
    "scheme, n_splits, n_val",
    # validation is ceil(0.2 x the group): 1 of 3 subjects (8 trials); 2 of a
    # subject's 8 trials, its one training session being the only value left; 1 of
    # a session's 4 trials
    [("cross_subject", 3, 8), ("cross_session", 6, 2), ("within_session", 12, 1)],
)
def test_cross_validation_split(scheme: str, n_splits: int, n_val: int) -> None:
    events = _cv_events()
    kw: tp.Any = dict(event_types="Stimulus", **_CV_SCHEMES[scheme])
    assert _transf.CrossValidationSplit(**kw).get_n_splits(events) == n_splits
    held_out: list[int] = []
    for fold in range(n_splits):
        out = _transf.CrossValidationSplit(fold=fold, **kw)(events.copy())
        trials = out[out.type == "Stimulus"].dropna(subset=["split"])
        assert set(trials.split) == {"train", "val", "test"}
        assert (trials.split == "val").sum() == n_val
        held_out += trials.index[trials.split == "test"].tolist()
        # a cross-subject fold tests one subject; the others stay in one subject
        assert trials[trials.split == "test"].subject.nunique() == 1
        assert trials.subject.nunique() == (3 if scheme == "cross_subject" else 1)
        recordings = out[out.type == "Eeg"]
        if scheme == "within_session":  # the recording rows are no trial
            assert recordings.split.isna().all()
        else:  # they follow the split of their split_by value
            assert set(recordings.split.dropna()) <= {"train", "val", "test"}
    # the folds partition the trials: each one is tested exactly once
    assert sorted(held_out) == events.index[events.type == "Stimulus"].tolist()
    with pytest.raises(ValueError, match=f"fold {n_splits} out of the {n_splits} folds"):
        _transf.CrossValidationSplit(fold=n_splits, **kw)(events)


@pytest.mark.parametrize("scheme", ["cross_subject", "cross_session", "within_session"])
def test_cross_validation_split_matches_moabb(scheme: str) -> None:
    splitters = pytest.importorskip("moabb.evaluations.splitters")
    events = _cv_events()
    trials = events[events.type == "Stimulus"]
    moabb = {
        "cross_subject": splitters.CrossSubjectSplitter(),
        "cross_session": splitters.CrossSessionSplitter(),
        "within_session": splitters.WithinSessionSplitter(n_folds=2, random_state=33),
    }[scheme]
    expected = {
        frozenset(test) for _, test in moabb.split(trials.code.to_numpy(), trials)
    }
    kw: tp.Any = dict(event_types="Stimulus", **_CV_SCHEMES[scheme])
    n = _transf.CrossValidationSplit(**kw).get_n_splits(events)
    folds = [_transf.CrossValidationSplit(fold=f, **kw)(events.copy()) for f in range(n)]
    tested = {
        frozenset(o.index[(o.split == "test") & (o.type == "Stimulus")]) for o in folds
    }
    assert tested == expected


def test_no_circular_import_extractors() -> None:
    ns_path = str(Path(__file__).resolve().parents[2])
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, types; "
            f"m = types.ModuleType('neuralset'); m.__path__ = [{ns_path!r}]; "
            "sys.modules['neuralset'] = m; "
            "import neuralset.extractors",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    msg = "extractors must load without neuralset.__init__ (as in submitit workers)"
    assert result.returncode == 0, f"{msg}\n{result.stderr}"


@pytest.mark.parametrize(
    "transform_cls,field,kwargs",
    [
        (
            _transf.AddAlignedTexts,
            "event_type_to_split_by",
            {"event_type_to_split_by": "Mge"},
        ),
        (
            _transf.ChunkEvents,
            "event_type_to_split_by",
            {"event_type_to_chunk": "Meg", "event_type_to_split_by": "Mge"},
        ),
        (_transf.RemoveMissing, "event_types", {"event_types": ["Word", "Mge"]}),
        (
            _transf.AlignEvents,
            "trigger_type",
            {"trigger_type": "Mge", "trigger_field": "text", "types_to_align": "Meg"},
        ),
        (
            _transf.AlignEvents,
            "types_to_align",
            {
                "trigger_type": "Word",
                "trigger_field": "text",
                "types_to_align": ("Word", "Mge"),
            },
        ),
        (_transf.ConfigureEventLoader, "event_types", {"event_types": ("Word", "Mge")}),
    ],
)
def test_invalid_transform_event_type(
    transform_cls: type[_transf.EventsTransform],
    field: str,
    kwargs: dict[str, tp.Any],
) -> None:
    with pytest.raises(pydantic.ValidationError, match="Unknown event type") as err:
        transform_cls.model_validate(kwargs)
    assert err.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize(
    "text_type,event_type,splits",
    [
        ("Text", "Meg", ("train", "val", "test")),
        ("Sentence", "Meg", ("train", "val", "test")),
        ("Text", "ExperimentSplit", ("session_a", "session_b", "session_c")),
    ],
)
@HuggingFaceText.no_snapshot_download()
def test_add_aligned_texts_split_by(
    text_type: tp.Literal["Text", "Sentence"],
    event_type: str,
    splits: tuple[str, str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if event_type == "ExperimentSplit":
        # registered after importing transforms: no fixed list of event types
        monkeypatch.setattr(etypes.Event, "_CLASSES", etypes.Event._CLASSES.copy())

        class ExperimentSplit(etypes.Event):
            pass

    # the real timing emitter, without a language model
    monkeypatch.setattr(
        HuggingFaceText,
        "_get_data",
        lambda self, items: [
            np.zeros((len(item.event.word_starts), 1)) for item in items
        ],
    )
    extractor = HuggingFaceText(frequency=0)
    # boundaries at 1.5 and 2.5 s: "runs" straddles one, "she" and "eats" start on them
    words = "he runs she eats".split()
    onsets = [0.0, 1.0, 1.5, 2.5]
    durations = [0.5, 0.75, 0.5, 0.5]
    rows = [
        dict(type="Word", text=w, start=start, duration=duration, timeline="t")
        for w, start, duration in zip(words, onsets, durations)
    ]
    rows.append(
        dict(
            type="Text", text="He runs. She eats!", start=-0.1, duration=4.2, timeline="t"
        )
    )
    pieces = [
        dict(
            type=event_type,
            filepath=":x.fif",
            frequency=10.0,
            subject="s",
            start=start,
            duration=duration,
            split=split,
            timeline="t",
        )
        for start, duration, split in [
            (0, 1.5, splits[0]),
            (1.5, 1, splits[1]),
            (2.5, 1.5, splits[2]),
        ]
    ]

    def aligned(pieces: list[dict[str, tp.Any]]) -> list[etypes.AlignedText]:
        events = pd.DataFrame(rows + pieces).assign(language="english")
        df = ns.events.standardize_events(events)
        transform = _transf.AddAlignedTexts(
            text_type=text_type, event_type_to_split_by=event_type
        )
        out = transform(df)
        original_words = out.loc[out.type == "Word"].sort_values("start")
        np.testing.assert_allclose(
            original_words.duration, durations, err_msg="source Words are not clipped"
        )
        texts = etypes.EventTypesHelper("AlignedText").extract(out)
        return sorted(texts, key=lambda e: e.start)  # type: ignore

    texts = aligned(pieces)
    spans = [zip(t.word_char_starts, t.word_char_stops) for t in texts]
    assert [[t.text[a:b].lower() for a, b in s] for t, s in zip(texts, spans)] == [
        ["he", "runs"],
        ["she"],
        ["eats"],
    ], "one AlignedText per split (and sentence), with its own words"
    for t, (low, high) in zip(texts, [(-np.inf, 1.5), (1.5, 2.5), (2.5, np.inf)]):
        stop = t.start + t.duration
        assert low <= t.start and stop <= high + 1e-9
        assert np.all(t.start + t.word_starts + t.word_durations <= stop + 1e-9)
        assert not t.overlapping_words(stop, stop + 0.1).size
        timed = list(extractor._get_timed_arrays([t], t.start, t.duration))
        np.testing.assert_allclose([a.duration for a in timed], t.word_durations)
        assert all(a.start + a.duration <= stop + 1e-9 for a in timed)
    if text_type == "Text":
        assert [t.start for t in texts][1:] == [1.5, 2.5]
    starts = np.concatenate([t.start + t.word_starts for t in texts])
    np.testing.assert_allclose(starts, onsets)
    np.testing.assert_allclose(np.concatenate([t.word_durations for t in texts]), 0.5)
    unsplit = aligned([{**p, "split": "test"} for p in pieces])
    assert len(unsplit) == (1 if text_type == "Text" else 2)
    np.testing.assert_allclose(
        np.concatenate([t.word_durations for t in unsplit]),
        durations,
        err_msg="a single split keeps the original durations",
    )


def test_add_aligned_texts(tmp_path: Path) -> None:
    words = "he runs she eats".split()
    rows = [
        dict(type="Word", text=w, start=float(i), duration=0.5, timeline=tl)
        for tl in ("text", "words")
        for i, w in enumerate(words)
    ]
    # a Text in one timeline, built from the Words in the other
    rows.append(
        dict(
            type="Text",
            text="He runs. She eats!",
            start=-0.1,
            duration=4.2,
            timeline="text",
        )
    )
    df = ns.events.standardize_events(pd.DataFrame(rows).assign(language="english"))
    out = _transf.AddAlignedTexts(drop_words=True, event_type_to_split_by=None)(df)
    assert set(out.type) == {"Text", "AlignedText"}
    # standardize_events + parquet round trip of the array cells
    cache: tp.Any = CacheDict(folder=tmp_path, cache_type="ValidatedParquet")
    with cache.write() as writer:
        writer["events"] = out
    events = etypes.EventTypesHelper("AlignedText").extract(cache["events"])
    assert sorted(event.timeline for event in events) == ["text", "words"]
    for event in events:
        assert isinstance(event, etypes.AlignedText)
        spans = zip(event.word_char_starts, event.word_char_stops)
        texts = [event.text[start:stop] for start, stop in spans]
        assert [text.lower() for text in texts] == words
        np.testing.assert_allclose(event.start + event.word_starts, [0, 1, 2, 3])
        np.testing.assert_allclose(event.word_durations, 0.5)
    sentence = dict(type="Sentence", text="He runs. She eats!", start=-0.1)
    sentence.update(duration=4.2, timeline="text", language="english")
    df = pd.concat([df, pd.DataFrame([sentence])], ignore_index=True)
    out = _transf.AddAlignedTexts(text_type="Sentence")(ns.events.standardize_events(df))
    aligned = etypes.EventTypesHelper("AlignedText").extract(out)
    sentence_texts = tp.cast(list[etypes.AlignedText], aligned)
    sentences = [e.text for e in sentence_texts if e.timeline == "text"]
    assert sentences == ["He runs.", "She eats!"], (
        "one AlignedText per sentence of the Texts, whatever the Sentence events"
    )
    for timeline in ("text", "words"):
        in_timeline = [e for e in sentence_texts if e.timeline == timeline]
        spanned = [
            e.text[start:stop]
            for e in in_timeline
            for start, stop in zip(e.word_char_starts, e.word_char_stops)
        ]
        assert [text.lower() for text in spanned] == words
        starts = [e.start + e.word_starts for e in in_timeline]
        np.testing.assert_allclose(np.concatenate(starts), [0, 1, 2, 3])
