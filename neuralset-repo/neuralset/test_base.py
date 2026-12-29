# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import typing as tp
from pathlib import Path

import exca
import numpy as np
import pandas as pd
import pytest
import yaml
from exca.cachedict import contiguous

import neuralset as ns

from . import base
from .extractors import neuro
from .segments import list_segments

logger = logging.getLogger(__name__)


class A(base._Module):
    requirements: tp.ClassVar[tuple[str, ...]] = ("req_a",)


class B(A):
    requirements: tp.ClassVar[tuple[str, ...]] = ("req_b",)


class C(B):
    pass


def test_requirements() -> None:
    assert B.requirements == ("req_a", "req_b")
    assert C.requirements == ("req_a", "req_b")


@pytest.mark.parametrize(
    "reqs,installed",
    [
        (("json",), True),
        (("json>=1.0", "os~=2.0"), True),
        (("git+https://github.com/python/json.git@main",), True),
        (("git+https://github.com/org/wrong_name#egg=json",), True),  # egg overrides path
        (("git+https://github.com/org/some_pkg.git@abc123",), False),
        (("git+https://github.com/org/repo#egg=some_pkg",), False),
    ],
)
def test_check_requirements(reqs: tuple[str, ...], installed: bool) -> None:
    cls: type[base._Module] = type("_Tmp", (base._Module,), {"requirements": reqs})
    if installed:
        cls._check_requirements()
    else:
        with pytest.raises(ModuleNotFoundError, match="pip install"):
            cls._check_requirements()


def test_frequency() -> None:
    assert yaml.safe_dump({"data": base.Frequency(10)}) == "data: 10.0\n"
    f = base.Frequency(1.0)
    vals = np.array([0.4, 1.6])
    np.testing.assert_array_equal(f.to_ind(vals), [0, 2])
    np.testing.assert_array_equal(f.to_ind(vals, mode="bin"), [0, 1])
    assert f.to_ind(1.4 - 0.4, mode="bin") == 1, "float shortfall at 1 Hz"
    f48 = base.Frequency(48_000.0)
    msg = "float shortfall at 48 kHz / 10_000 s (~1e-8 sample)"
    assert f48.to_ind(10_000.0 - (480_000_000 - 1) / 48_000, mode="bin") == 1, msg
    bad: tp.Any = "bad"
    with pytest.raises(ValueError, match="Unknown mode"):
        f.to_ind(1.0, mode=bad)


class MyCfg(ns.BaseModel):
    freq: float = base.Frequency(12)
    path: Path
    infra: exca.TaskInfra = exca.TaskInfra()

    @infra.apply
    def stuff(self) -> None:
        return None


def test_bad_module_exclude() -> None:
    with pytest.raises(TypeError):
        # pylint: disable=unused-variable
        class BadCfg(base._Module):
            _exclude_from_cls_uid: tuple[str, ...] = ()  # type: ignore


def test_frequency_exca() -> None:
    cfg = MyCfg(path=Path(__file__))
    string = cfg.infra.config(uid=True).to_yaml()
    assert "Frequency" not in string
    assert "Path" not in string


def test_data(test_data_path: Path) -> None:
    events = ns.Study(name="Test2023Meg", path=test_data_path).run()
    dset = list_segments(
        events, triggers=events.type == "Image", start=-0.3, duration=0.5
    )
    assert dset
    events = ns.Study(
        name="Test2023Fmri",
        path=test_data_path,
    ).run()
    dset = list_segments(
        events,
        triggers=events.type == "Word",
        start=-0.3,
        duration=0.5,
    )  # noqa
    assert dset


def test_strict_overlap() -> None:
    events = [
        {
            "start": i,
            "duration": 1,
            "stop": i + 1,
            "type": "Word",
            "text": "foo",
            "timeline": "bar",
        }
        for i in range(3)
    ]
    events_df = pd.DataFrame(events)  # type : ignore
    segments = list_segments(
        events_df, triggers=events_df.type == "Word", start=0.0, duration=1
    )
    msg = "events only touching a segment boundary must be excluded"
    assert [len(s.events) for s in segments] == [1, 1, 1], msg


@pytest.mark.parametrize(
    "aggreg,expected", [("sum", [0, 9, 10, 10, 1]), ("mean", [0, 3, 2.5, 2.5, 1])]
)
def test_timed_array(aggreg: str, expected: list[int]) -> None:
    d = base.TimedArray(data=np.ones((2, 10)), start=10, frequency=1)
    assert aggreg in ("sum", "mean")  # for mypy
    fill = base.TimedArray(start=8, duration=12, frequency=1, aggregation=aggreg)  # type: ignore
    fill += d
    assert fill.data.shape == (2, 12)
    np.testing.assert_array_equal(fill.data[0, :5], [0, 0, 1, 1, 1])
    # repeated overlapping adds: aggregation
    d = base.TimedArray(
        data=3 * np.ones((2, 3)),
        start=9,
        frequency=1,
        aggregation=aggreg,  # type: ignore
    )
    for _ in range(3):
        fill += d
    np.testing.assert_array_equal(fill.data[0, :5], expected)


def test_timed_array_single_disjoint() -> None:
    seg = base.TimedArray(start=0, duration=4, frequency=1, aggregation="single")
    seg += base.TimedArray(data=np.ones((2, 2)), start=0, frequency=1)
    seg += base.TimedArray(data=2 * np.ones((2, 2)), start=2, frequency=1)
    np.testing.assert_array_equal(seg.data, [[1, 1, 2, 2], [1, 1, 2, 2]])


@pytest.mark.parametrize("frequency,match", [(1, r"\[0, 1\)s"), (0, "static slot")])
def test_timed_array_single_raises(frequency: float, match: str) -> None:
    kw: tp.Any = dict(start=0, duration=1, frequency=frequency)
    seg = base.TimedArray(aggregation="single", **kw)
    add = base.TimedArray(data=np.array([[1.0]]), **kw)
    seg += add
    with pytest.raises(ValueError, match=match):
        seg += add


@pytest.mark.parametrize(
    "start,duration,ostart,oduration,num",
    [
        (10, 10, 10, 10, 10),  # all
        (15, 10, 15, 5, 5),  # right edge
        (5, 10, 10, 5, 5),  # left edge
        (12, 6, 12, 6, 6),  # inside
        (8, 15, 10, 10, 10),  # around
        (19.4, 10, 19, 1, 1),  # right edge, nearest sample
        (19.9, 10, 10, 0, 0),  # right edge, nearest sample past the end: none
        (9.6, 1, 10, 1, 1),  # left edge, nearest sample
        (9.1, 1, 9.1, 0, 0),  # left edge, nearest sample before the start: none
        (9.5, 2, 10, 1, 1),  # half-sample tie at left edge
        (10.5, 1, 10, 1, 1),  # half-sample tie (even shift)
        (11.5, 1, 11, 1, 1),  # half-sample tie (odd shift: catches banker's round)
        (12, 0.1, 12, 1, 1),  # mini middle
    ],
)
def test_timed_array_overlap(
    start: float, duration: float, ostart: float, oduration: float, num: int
) -> None:
    d = base.TimedArray(data=10 + np.arange(10)[None, :], start=10, frequency=1)
    o = d.overlap(start, duration)
    assert o is not None
    assert (o.start, o.duration, o.data.shape[-1]) == (ostart, oduration, num)
    np.testing.assert_equal(o.data, np.arange(o.start, o.start + o.duration)[None, :])
    win = base.TimedArray(start=start, duration=duration, frequency=1)
    win += d
    crop = base.TimedArray(start=start, duration=duration, frequency=1)
    crop += o
    np.testing.assert_array_equal(crop.data, win.data, err_msg="crop parity")


def test_timed_array_load_testing() -> None:
    seed = np.random.randint(2**32 - 1)
    for k in range(100):
        print(f"Seeding with {seed + k} for reproducibility")
        rng = np.random.default_rng(seed + k)
        freq = rng.uniform(0.01, 50)
        if freq > 1 and rng.integers(2):
            freq = int(freq)
        content = np.arange(1.0, 2 + rng.integers(4)) * np.ones((3, 1))
        f = base.TimedArray(data=content, start=rng.uniform(0, 1), frequency=freq)
        start = f.start + rng.uniform(-0.1, 0.1)
        end = f.start + f.duration + rng.uniform(-0.1, 0.1)
        duration = end - start
        if duration < 0:
            duration = rng.uniform(0.1, 0.2)
        s = base.TimedArray(duration=duration, start=start, frequency=freq)
        s += f
        cropped = base.TimedArray(duration=duration, start=start, frequency=freq)
        cropped += f.overlap(start, duration)
        msg = "adding a crop to its window must keep every sample of the window"
        np.testing.assert_array_equal(cropped.data, s.data, err_msg=msg)
        times = s.start + np.arange(s.data.shape[-1]) / freq
        gaps = np.abs(times[:, None] - f.start - np.arange(f.data.shape[-1]) / freq)
        expected = np.where(gaps.min(axis=1) * freq < 0.5, gaps.argmin(axis=1) + 1, 0)
        msg = "each window sample must get the array sample within half a sample of it"
        np.testing.assert_array_equal(s.data[0], expected, err_msg=msg)


@pytest.mark.parametrize(
    "start,duration,expected",
    [
        (-0.4, 0.3, [0, 0, 0, 0]),  # disjoint before start
        (-0.1, 1.0, [1, 0, 0, 0]),  # crossing start, 90% in slot 0
        (0.8, 1.0, [0, 1, 0, 0]),  # extended: matches sampled placement
        (1.8, 0.0, [0, 1, 0, 0]),  # point in last half-sample
        (1.8, 0.4, [0, 0, 1, 0]),  # crossing end, midpoint at 2.0
        (2.0, 0.0, [0, 0, 1, 0]),  # point on window boundary
    ],
)
def test_timed_array_static_placement(
    start: float, duration: float, expected: list[int]
) -> None:
    ev = base.TimedArray(frequency=0, start=start, duration=duration, data=np.ones(1))
    got = []
    for win_start in (0.0, 2.0):
        out = base.TimedArray(frequency=1, start=win_start, duration=2.0)
        out += ev
        got.extend(out.data[0].tolist())
    np.testing.assert_array_equal(got, expected)


def test_timed_array_no_freq_no_overlap() -> None:
    out = base.TimedArray(frequency=0, start=0, duration=1.0)
    d = np.array([[0.5, 1.0, 1.5]])
    content = base.TimedArray(frequency=0, start=2, duration=1.0, data=d)
    out += content
    norm = float(sum(abs(out.data.ravel())))
    assert not norm


@pytest.mark.parametrize(
    "aggreg,expected",
    [
        ("mean", [0.5, 1.0]),
        ("sum", [1.0, 2.0]),
    ],
)
def test_no_freq(aggreg: str, expected: list[float]) -> None:
    out = base.TimedArray(frequency=3, start=0, duration=1.0)
    d = np.array([0.5, 1.0])
    content = base.TimedArray(frequency=0, start=0.5, duration=1.0, data=d)
    out += content
    assert out.data.shape == (2, 3)
    np.testing.assert_array_equal(out.data, [[0.0, 0.0, 0.5], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError):
        content += out
    with pytest.raises(ValueError, match="feature and time dimensions"):
        base.TimedArray(frequency=3, start=0, data=d)
    assert aggreg in ("sum", "mean")  # for mypy
    out = base.TimedArray(start=0, frequency=0, duration=3, aggregation=aggreg)  # type: ignore
    for _ in range(2):
        out += base.TimedArray(frequency=0, start=0.5, duration=1.0, data=d)
    np.testing.assert_array_equal(out.data, expected)


@pytest.mark.parametrize("out_freq", (0, 10))
@pytest.mark.parametrize("in_freq", (0, 10))
def test_no_duration(in_freq: float, out_freq: float) -> None:
    out = base.TimedArray(frequency=out_freq, start=0, duration=1.0)
    d = np.array([0.5, 1.0])
    if in_freq:
        d = d[..., None]
    content = base.TimedArray(frequency=0, start=0.5, duration=0, data=d)
    out += content
    norm1 = float(sum(abs(out.data.ravel())))
    assert norm1


# TODO: find a way to enable this use case where freq is approximate
# def test_approx_freq() -> None:
#     tarrays = []
#     freq = 10
#     for dur in [10, 100]:
#         data = np.random.rand(4, int(freq * dur - 1))
#         dfreq = data.shape[-1] / dur
#         tarrays.append(base.TimedArray(frequency=dfreq, start=0, duration=dur, data=data))
#     tarrays[0] += tarrays[1]
#     tarrays[1] += tarrays[0]


@pytest.mark.parametrize("start", [0.0, 0.2045])
def test_approx_freq_brainvision(start: float) -> None:
    d = np.random.rand(4, 100)
    a = base.TimedArray(frequency=120, start=0, data=d.copy())
    b = base.TimedArray(frequency=119.5, start=start, data=d.copy())
    a += b
    b += a


@pytest.mark.parametrize("size", [0, 100])
def test_overlap_no_duration(size: int) -> None:
    d = np.arange(4 * size).reshape(4, size)
    ta = base.TimedArray(frequency=100, start=0, data=d)
    sub = ta.overlap(0, 0)
    np.testing.assert_array_equal(sub.data, d[:, :1])


def test_overlap_with_no_freq() -> None:
    ta = base.TimedArray(start=0, frequency=0, duration=0.001, data=np.ones((10, 1)))
    with pytest.raises(RuntimeError):
        ta.overlap(0, 1)


def _timed_array_dump_roundtrip(tmp_path: Path, ta: base.TimedArray) -> base.TimedArray:
    from exca.cachedict import DumpContext

    ctx = DumpContext(tmp_path)
    with ctx:
        info = ctx.dump_entry("test_key", ta)
    return ctx.load(info["content"])


@pytest.mark.parametrize(
    "shape,frequency",
    [
        ((1, 10), 1.0),
        ((768, 406), 2.0),
        ((4, 8, 20), 0.5),
        ((257, 768, 406), 1.0),
        ((2,), 0),  # no time dimension
    ],
)
def test_timed_array_dump(
    tmp_path: Path, shape: tuple[int, ...], frequency: float
) -> None:
    data = np.random.rand(*shape).astype(np.float32)
    meta = {"ch_names": ["E1"], "space": "MNI152"}
    ta = base.TimedArray(
        data=data,
        frequency=frequency,
        start=3.5,
        duration=2.0 if not frequency else None,
        aggregation="mean",
        header=meta,
    )
    loaded = _timed_array_dump_roundtrip(tmp_path, ta)
    np.testing.assert_array_equal(loaded.data, ta.data)
    for attr in ("frequency", "start", "duration", "aggregation", "header"):
        assert getattr(loaded, attr) == getattr(ta, attr), attr
    msg = "data must be backed by ContiguousMemmap (file-IO proxy over memmap)"
    assert isinstance(loaded.data, contiguous.ContiguousMemmap), msg


def test_timed_array_iadd_contiguous_memmap(tmp_path: Path) -> None:
    data = np.ones((2, 10), dtype=np.float32)
    mm = _timed_array_dump_roundtrip(
        tmp_path, base.TimedArray(data=data, start=0, frequency=1)
    )
    assert isinstance(mm.data, contiguous.ContiguousMemmap)
    target = mm.copy(start=0)
    target += mm
    np.testing.assert_array_equal(target.data, 2 * data)


def test_timed_array_copy_checks_aggregation_counts() -> None:
    source = base.TimedArray(
        data=np.ones((1, 3)), frequency=1, start=1, aggregation="mean"
    )
    copied = source.copy(start=0)
    assert not copied.start
    two = base.TimedArray(data=2 * np.ones((1, 3)), frequency=1, start=0)

    copied += two
    np.testing.assert_array_equal(copied.data, 1.5 * np.ones((1, 3)))

    with pytest.raises(RuntimeError, match="aggregated contribution counts"):
        copied.copy(start=0)


def test_mne_timed_array_roundtrip(tmp_path: Path) -> None:
    ta = neuro.MneTimedArray(
        data=np.random.rand(3, 100).astype(np.float32),
        frequency=100.0,
        start=0.0,
        header={"ch_names": "a,b,c", "ch_types": "eeg,eeg,eeg"},
    )
    loaded = _timed_array_dump_roundtrip(tmp_path, ta)
    actual = type(loaded).__name__
    assert type(loaded) is neuro.MneTimedArray, f"expected MneTimedArray, got {actual}"
    assert loaded.ch_names == ["a", "b", "c"]


def test_timed_array_header_in_overlap() -> None:
    meta = {"ch_names": ["E1", "E2"]}
    data = np.random.rand(2, 10).astype(np.float32)
    ta = base.TimedArray(
        data=data, frequency=1.0, start=0.0, aggregation="mean", header=meta
    )
    sub = ta.overlap(2.0, 3.0)
    assert sub.header is meta
    assert sub.aggregation == "mean"


def test_unset_start() -> None:
    data = np.random.rand(3, 10).astype(np.float32)
    meta = {"ch_names": "a,b,c"}
    unset = base.TimedArray(
        data=data, frequency=5.0, start=base._UNSET_START, duration=2.0, header=meta
    )
    assert unset.start == base._UNSET_START
    resolved = unset.copy(start=1.5)
    assert resolved.start == 1.5, "copy(start=) must resolve the sentinel"
    assert resolved.data is unset.data, "copy(start=) must share the data"
    assert resolved.header is unset.header, "copy(start=) must share the header"
    with pytest.raises(RuntimeError, match="unset start"):
        unset.overlap(0.0, 1.0)
    good = base.TimedArray(data=data, frequency=5.0, start=0.0, duration=2.0)
    target = base.TimedArray(
        data=np.zeros_like(data), frequency=5.0, start=0.0, duration=2.0
    )
    with pytest.raises(RuntimeError, match="unset start"):
        target += unset
    with pytest.raises(RuntimeError, match="unset start"):
        unset += good
