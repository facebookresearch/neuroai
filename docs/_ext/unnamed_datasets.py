# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The datasets the docs do not name, and the text that stands in for them.

Read by the ``neuralbench-task`` and ``neuralbench-model`` directives and by the study
explorer (``docs/scripts/build_study_explorer.py``): tasks, scores and counts stay.
The list holds hashes (:func:`digest` of the lowercased class name), so it names nothing.
Classes public on facebookresearch/neuroai are never on it.
"""

import functools
import hashlib
import re

# datasets not named in the docs for now (review pending)
UNNAMED_DIGESTS = frozenset(
    {
        "00762761281d61d8",
        "06871f706fb37b08",
        "0785485a894fb309",
        "0c99eaa6374a54af",
        "0cabe48876507977",
        "0e9d6f781613f84c",
        "2bf405ceeb3cd566",
        "2de2ce5593e02692",
        "2f0e0232baa5c6a5",
        "31d0ed103bfbf417",
        "31dd3e70768fd024",
        "32237c58cdeca0b9",
        "3f1820cc50783b24",
        "503046bb370b7494",
        "52279bdb6c258f92",
        "5264e83ad831683d",
        "5a315b112f62e3c0",
        "5b2c0e4a885f9733",
        "5bd11fb181e25f7d",
        "5e453766743ce3af",
        "62d3ff74d5a3d1ec",
        "679e444f0ea9680a",
        "70c65b38752e0a75",
        "746836f5d053be1e",
        "75891ac4b13511c7",
        "7b1eaaac725c0b95",
        "7fcebc51241b5e02",
        "84109bb364769113",
        "8ff9cb9aa4604f78",
        "95e185c8f0aa082c",
        "966aab865fb84128",
        "9a7fbd43b5762e4b",
        "a2a6514361f201f2",
        "aba6299b86eedb4d",
        "b4615ba017cc8b14",
        "b9b9b12dcd4f8c1c",
        "bc5808b27cd4856b",
        "bd32700b5e45ff3c",
        "c44144291d836e6a",
        "c50136c44bda1a1d",
        "c6c461540a730cb4",
        "c71688de5389169b",
        "cb1f8b0bca502cc3",
        "cb349968d327c2c5",
        "d20dc25228ab1fcf",
        "d28570db33b3d0ce",
        "e1ba592a23e6d789",
        "e5cee341f6213814",
        "ea5d896fb92ef777",
        "f20d49734df5b0b0",
        "f48ee791161605cb",
        "f4904b42686dda3a",
        "fa63b420be7f8879",
        "fb1847d43b8b1ec8",
    }
)
# their bare author-year forms, which a comment may use
UNNAMED_AUTHOR_YEAR_DIGESTS = frozenset(
    {
        "00b6fa35fff5210d",
        "0247c2a39babff08",
        "0818a080ac470213",
        "0a2c437fe04dd63f",
        "0cb603713f7eb432",
        "0fff37bab614fd9b",
        "135e92484bdcecb0",
        "15084ec643411c66",
        "1965c34c7fe0434a",
        "22b2fd6897b2e2be",
        "25dc2f0c13feb64f",
        "2b999692a30a59cd",
        "2d755a664b9ee0d5",
        "2e6e7cdd27317287",
        "2fbcc55d0ec30631",
        "319fde4b3e681ef1",
        "3268d1c12ac56e04",
        "3a3568abea7581f5",
        "4cf0ec35b1258c4b",
        "4f11ce7c812dfd81",
        "4f78f194591c93d6",
        "58a2d6561b650ddf",
        "5ae4b24278510de8",
        "5db1b0c0c31289f7",
        "6896a5b07d537f0f",
        "6f7ba963d8143076",
        "75d56d24f527b2bb",
        "7e96c1df36a9c6d2",
        "86c0d7a5e765fe1f",
        "88c67cad9d38ede4",
        "8faa7510163934cd",
        "95fd97c961ed27a2",
        "9675930bfaa28b0a",
        "a28752bd5a4f8b60",
        "a45f8e3e101ab8cb",
        "a50a5a44089adc26",
        "b2c53744973c9f7d",
        "b34cb2c1ca6c6d8d",
        "b3850d2e4840936e",
        "b41080def0b8e3c3",
        "b4bcf446c84389fd",
        "b88593ac7b84b717",
        "bbcc7323b7fbf864",
        "bdd726f0c0821494",
        "bec9a79242128b13",
        "c17e9a4ed210e601",
        "cb49e1cc47907c09",
        "cf9af250f0fe9f73",
        "dd366588cac7f04a",
        "f35f28bb59b2c1cf",
        "f9b73cb494212a65",
        "fe502b03a1fefbd5",
    }
)
PLACEHOLDER = "a dataset not named here (review pending)"

_WORD = re.compile(r"[A-Za-z0-9]+")


def digest(name: str) -> str:
    """The hash the lists above hold for *name* (case-insensitive)."""
    return hashlib.sha256(name.lower().encode()).hexdigest()[:16]


def is_unnamed(study: str) -> bool:
    """Whether *study* (a class name, or ``+``-joined pooled names) includes an unnamed one."""
    return any(digest(part) in UNNAMED_DIGESTS for part in study.split("+"))


def names_unnamed(text: str) -> bool:
    """Whether *text* (e.g. a task YAML) gives an unnamed study's class name, variant stem or alias."""
    return any(True for _ in _spans(text))


def redact(text: str) -> str:
    """*text* with each unnamed study's class name, variant stem or alias replaced by the placeholder."""
    spans = sorted(set(_spans(text)))
    out, end = [], 0
    for start, stop in spans:
        if start < end:  # overlaps the previous replacement
            continue
        out += [text[end:start], PLACEHOLDER]
        end = stop
    return "".join(out) + text[end:]


def _spans(text: str):
    # a whole word (not inside a longer one; an underscore separates, as in a variant's stem)
    for m in _WORD.finditer(text):
        word = m.group(0)
        if digest(word) in UNNAMED_DIGESTS or digest(word) in UNNAMED_AUTHOR_YEAR_DIGESTS:
            yield m.span()
    if (aliases := _alias_pattern()) is not None:
        for m in aliases.finditer(text):
            yield m.span()


@functools.cache
def _alias_pattern() -> re.Pattern[str] | None:
    """The installed unnamed classes' aliases (e.g. a dataset's own name or accession number)."""
    try:
        import neuralset as ns

        catalog = ns.Study.catalog()
    except ImportError:
        return None
    terms = {
        alias
        for name, cls in catalog.items()
        if is_unnamed(name)
        for alias in getattr(cls, "aliases", ())
    }
    if not terms:
        return None
    alternatives = "|".join(re.escape(t) for t in sorted(terms))
    return re.compile(
        rf"(?<![A-Za-z0-9])(?:{alternatives})(?![A-Za-z0-9])", re.IGNORECASE
    )
