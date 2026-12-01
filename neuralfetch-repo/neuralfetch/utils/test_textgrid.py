# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import pytest

from neuralfetch.utils import textgrid

# two labelled words around an empty interval
LONG = """\
File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 2
tiers? <exists>
size = 1
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 2
        intervals: size = 3
        intervals [1]:
            xmin = 0
            xmax = 0.5
            text = " hello "
        intervals [2]:
            xmin = 0.5
            xmax = 1.0
            text = ""
        intervals [3]:
            xmin = 1.0
            xmax = 2.0
            text = "world"
"""

# a ~1e-4 s overlap, which praatio's IntervalTier validator rejects
OVERLAPPING = """\
File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 2
tiers? <exists>
size = 1
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 2
        intervals: size = 2
        intervals [1]:
            xmin = 0
            xmax = 1.0001
            text = "hello"
        intervals [2]:
            xmin = 1.0
            xmax = 2.0
            text = "world"
"""

# entries prefixed by their 1-based tier index, in time order; praatio cannot read it
CHRONOLOGICAL = """\
"Praat chronological TextGrid text file"
0 2
2
"IntervalTier" "words" 0 2
"TextTier" "marks" 0 2
1 0 0.5 " hello "
2 0.25 "beep"
1 0.5 1.0 ""
1 1.0 2.0 "world"
"""


def _write(tmp_path: Path, name: str, data: str, encoding: str = "utf-8") -> Path:
    fp = tmp_path / name
    fp.write_text(data, encoding=encoding)
    return fp


def test_long_format(tmp_path: Path) -> None:
    pytest.importorskip("praatio")
    fp = _write(tmp_path, "long.TextGrid", LONG)
    tiers = textgrid.read_tiers_lenient(fp)
    assert [name for name, _ in tiers] == ["words"]
    assert tiers[0][1] == [(0.0, 0.5, "hello"), (1.0, 2.0, "world")], "not stripped"
    with_empty = textgrid.read_tiers_lenient(fp, include_empty=True)
    assert with_empty[0][1] == [(0.0, 0.5, "hello"), (0.5, 1.0, ""), (1.0, 2.0, "world")]


def test_tolerates_boundary_overlaps(tmp_path: Path) -> None:
    ptg = pytest.importorskip("praatio.textgrid")
    errors = pytest.importorskip("praatio.utilities.errors")
    fp = _write(tmp_path, "overlap.TextGrid", OVERLAPPING)

    with pytest.raises(errors.TextgridStateError, match="overlap in time"):
        ptg.openTextgrid(str(fp), includeEmptyIntervals=False)

    tiers = textgrid.read_tiers_lenient(fp)
    assert tiers[0][1] == [(0.0, 1.0001, "hello"), (1.0, 2.0, "world")]


def test_chronological_format(tmp_path: Path) -> None:
    fp = _write(tmp_path, "chrono.TextGrid", CHRONOLOGICAL)
    assert dict(textgrid.read_tiers_lenient(fp)) == {
        "words": [(0.0, 0.5, "hello"), (1.0, 2.0, "world")],
        "marks": [(0.25, 0.25, "beep")],  # point tier: zero-length interval
    }
    with_empty = dict(textgrid.read_tiers_lenient(fp, include_empty=True))
    assert with_empty["words"] == [
        (0.0, 0.5, "hello"),
        (0.5, 1.0, ""),
        (1.0, 2.0, "world"),
    ]
    utf16 = _write(tmp_path, "chrono16.TextGrid", CHRONOLOGICAL, encoding="utf-16")
    assert dict(textgrid.read_tiers_lenient(utf16))["words"][-1] == (1.0, 2.0, "world")
    escaped = CHRONOLOGICAL.replace('"world"', '"say ""hi"""')  # "" is a literal quote
    tiers = dict(textgrid.read_tiers_lenient(_write(tmp_path, "esc.TextGrid", escaped)))
    assert tiers["words"][-1] == (1.0, 2.0, 'say "hi"')
    with pytest.raises(ValueError, match="not a Praat chronological TextGrid"):
        textgrid._parse_chronological_textgrid(LONG)
