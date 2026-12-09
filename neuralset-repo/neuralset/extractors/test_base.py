# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pickle
import typing as tp
from pathlib import Path

import exca
import httpx
import numpy as np
import pandas as pd
import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError, RepositoryNotFoundError
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

import neuralset as ns
from neuralset import base as nsbase
from neuralset.events import etypes

from . import base, hf


class Model(ns.BaseModel):
    extractors: tp.Sequence[ns.extractors.BaseExtractor] = ()


class ExternExtractor(ns.extractors.Pulse):
    pass


def test_features_model() -> None:
    extractors: tp.Any = [
        {"name": "Pulse"},
        {"name": "MegExtractor", "frequency": 12},
        {"name": "ExternExtractor"},
    ]
    model = Model(extractors=extractors)
    cfg = exca.ConfDict.from_model(model, uid=True, exclude_defaults=True)

    assert (
        cfg.to_yaml()
        == """extractors:
- name: Pulse
- name: MegExtractor
  frequency: 12.0
- name: ExternExtractor
"""
    )
    string = repr(model.extractors[0])
    assert model.extractors[0].name == "Pulse", "the name field is kept (compatibility)"
    assert "\n  'name': 'Pulse'" in string, "Wrong custom repr"


def test_dynamic_feature() -> None:
    extractor = base.Pulse(
        frequency=1.0, aggregation="sum", event_types="Word", allow_missing=True
    )

    event = dict(
        type="Word",
        text="test",
        start=0.0,
        duration=2.0,
        language="english",
        timeline="foo",
    )
    extractor.prepare([ns.events.Event.from_dict(event)])

    out = extractor(event, start=0.0, duration=4.0)
    assert np.array_equal(out, [[1, 1, 0, 0]]), "single event, sliced"
    out = extractor(event, start=-4.0, duration=4.0)
    assert np.array_equal(out, [[0, 0, 0, 0]]), "segment not overlapping the event"
    event2 = dict(event)
    event2["duration"] = 1.0
    out = extractor(event2, start=0.0, duration=4.0)
    assert np.array_equal(out, [[1, 0, 0, 0]]), "overridden event duration"
    event["start"] = 2.0
    out = extractor(event, start=0.0, duration=4.0)
    assert np.array_equal(out, [[0, 0, 1, 1]]), "event starting within the segment"
    event["start"] = -2.0
    out = extractor(event, start=0.0, duration=4.0)
    msg = "event ending when the segment starts"
    assert np.array_equal(out, [[0, 0, 0, 0]]), msg
    event["duration"] = 4.0
    out = extractor(event, start=0.0, duration=4.0)
    msg = "event starting before the segment, ending within it"
    assert np.array_equal(out, [[1, 1, 0, 0]]), msg
    out = extractor(event, start=-1.0, duration=4.0)
    assert np.array_equal(out, [[1, 1, 1, 0]]), "segment starting before 0"

    segment = dict(events=pd.DataFrame([event]), start=0, duration=4.0)
    data = extractor(**segment)  # type: ignore
    assert data.max() == 1 and data.min() == 0
    assert np.array_equal(data.shape, (1, 4)), "events as a DataFrame"

    kwargs = dict(type="Word", text="test", language="english", timeline="foo")
    events = pd.DataFrame(
        [
            dict(start=0.0, duration=1.0, **kwargs),
            dict(start=2.0, duration=1.0, **kwargs),
        ]
    )
    out = extractor(events, start=0.0, duration=4)
    assert np.array_equal(out, [[1, 0, 1, 0]]), "two sequential events"

    events = pd.DataFrame(
        [
            dict(start=1.0, duration=2.0, **kwargs),
            dict(start=2.0, duration=2.0, **kwargs),
        ]
    )
    out = extractor(events, start=0.0, duration=4.0)
    assert np.array_equal(out, [[0, 1, 2, 1]]), "simultaneous events add up"

    extractor = base.Pulse(aggregation="sum", event_types="Word")
    out = extractor(events, start=0.0, duration=4.0)
    assert np.array_equal(out, [2.0]), "static extractor"
    # TODO wordpulse + phonemepulse?


class Time(base.BaseExtractor):
    """Time ramp over each event, for fill_slice tests."""

    event_types: str | tuple[str, ...] = "BaseDataEvent"
    frequency: float = 50.0

    def _get_timed_arrays(
        self, events: list[ns.events.Event], start: float, duration: float
    ) -> tp.Iterable[nsbase.TimedArray]:
        for event in events:
            length = max(1, base.Frequency(self.frequency).to_ind(event.duration))
            data = np.linspace(event.start, event.start + event.duration, length)[None, :]
            yield nsbase.TimedArray(
                data=data,
                start=event.start,
                duration=event.duration,
                frequency=self.frequency,
            )


class _TimeAndSum(Time):
    def _get_timed_arrays(
        self, events: list[ns.events.Event], start: float, duration: float
    ) -> tp.Iterable[dict[str, nsbase.TimedArray]]:
        for ta in super()._get_timed_arrays(events, start, duration):
            yield {"": ta, "sum": ta.copy(aggregation="sum")}


@pytest.mark.parametrize(
    "start,duration,expected",
    [
        (0.5, 0.6, [0.6, 0.8, 1, 0]),  # side 1
        (-0.5, 1, [0, 0, 0, 0, 0.2, 0.4]),  # side 2
        (0.2, 0.6, [0.2, 0.4, 0.6, 0.8]),  # inside
        (-0.2, 1.4, [0, 0, 0.2, 0.4, 0.6, 0.8, 1, 0]),  # around
        (0.5, 0.1, [0.6]),  # small (half freq)
        (0.5, 0.01, [0.6]),  # smaller: still one sample
        (2, 1, [0, 0, 0, 0, 0, 0]),  # no overlap after
        (-2, 1, [0, 0, 0, 0, 0, 0]),  # no overlap before
    ],
)
def test_fill_slice(start: float, duration: float, expected: list[float]) -> None:
    feat = Time(frequency=6, event_types=("Image", "Text"), allow_missing=True)
    event = etypes.Image(start=0, duration=1, timeline="stuff", filepath=__file__)
    feat.prepare([event])
    out = feat(event, start=start, duration=duration)[0]
    np.testing.assert_array_almost_equal(out, expected)


def test_event_types_sorted() -> None:
    feat = Time(event_types=("Text", "Image", "Text"))
    assert feat.event_types == ("Image", "Text")


def test_fill_small_event() -> None:
    feat = Time(frequency=6)
    event = etypes.Image(start=0.5, duration=0.01, timeline="stuff", filepath=__file__)
    out = feat(event, start=0, duration=1)[0]
    np.testing.assert_array_almost_equal(out, [0, 0, 0, 0.5, 0, 0])


@pytest.mark.parametrize(
    "aggreg,expected",
    [
        ("first", [0, 0.5, 1.0]),
        ("trigger", [0, 0, 0.7]),
        ("sum", [0, 0.5, 1.0]),
        ("mean", [0, 0.5, 1.0]),
    ],
)
def test_trigger(aggreg: tp.Literal["first", "trigger"], expected: list[float]) -> None:
    feat = Time(frequency=3, aggregation=aggreg)
    event = etypes.Image(start=0, duration=1, timeline="stuff", filepath=__file__)
    trigger = etypes.Image(start=0.7, duration=1, timeline="stuff", filepath=__file__)
    out = feat(event, start=0, duration=1, trigger=trigger)[0]
    np.testing.assert_array_almost_equal(out, expected)
    if aggreg == "trigger":
        with pytest.raises(ValueError):
            feat(event, start=0, duration=1, trigger=None)


@pytest.mark.parametrize(
    "aggreg,expected",
    [
        ("sum", [[0, 0.9, 1.9]]),
        ("mean", [[0, 0.45, 0.95]]),
        ("cat", np.array([[0, 0.5, 1], [0.0, 0.4, 0.9]])),
        ("stack", np.array([[[0, 0.5, 1]], [[0.0, 0.4, 0.9]]])),
    ],
)
def test_aggreg(aggreg: tp.Literal["first", "trigger"], expected: list[float]) -> None:
    feat = _TimeAndSum(frequency=3, aggregation=aggreg)
    events = [
        etypes.Image(start=s, duration=1, timeline="stuff", filepath=__file__)
        for s in [0, 0.4]
    ]
    # [0, 0.5, 1] from 0 to 1 and [0.4, 0.9, 1.4] from 0.4 to 1.4
    out = feat.extract(events, start=0, duration=1, trigger=None)
    np.testing.assert_array_almost_equal(out[""], expected)
    msg = "the timed arrays' own aggregation"
    np.testing.assert_array_almost_equal(out["sum"], [[0, 0.9, 1.9]], err_msg=msg)


def test_single_aggregation_accepts_disjoint() -> None:
    feat = Time(frequency=3, aggregation="single")
    events = [
        etypes.Image(start=s, duration=0.9, timeline="stuff", filepath=__file__)
        for s in [0.11, 1.01, 1.5]
    ]
    feat(events[:2], start=0.0, duration=2.0)
    with pytest.raises(ValueError, match="aggregation='single'"):
        feat(events, start=0.0, duration=2.0)


def test_series_input() -> None:
    # a pd.Series, e.g. events.iloc[0]
    word = etypes.Word(text="Hello", start=0, duration=1, timeline="stuff")
    row = pd.Series(word.to_dict())
    feat = ns.extractors.WordFrequency()
    ref = feat(word, start=0, duration=1)
    out = feat(row, start=0, duration=1)
    torch.testing.assert_close(out, ref, msg="a Series must read as its event")
    feat_trig = ns.extractors.WordFrequency(aggregation="trigger")
    ref_trig = feat_trig([], start=2, duration=1, trigger=word).item()
    assert ref_trig > 0, "a trigger outside the window must still be read"
    out_trig = feat_trig([], start=2, duration=1, trigger=row).item()
    assert out_trig == ref_trig, "a Series trigger must read as its event"


def test_fill_slice_load_testing() -> None:
    seed = np.random.randint(2**32 - 1)
    for k in range(1000):
        print(f"Seeding with {seed + k} for reproducibility")
        rng = np.random.default_rng(seed + k)
        freq = rng.uniform(0, 50)
        if freq > 1 and rng.integers(2):
            freq = int(freq)
        feat = Time(frequency=freq, allow_missing=True)
        event = etypes.Image(
            start=rng.uniform(0, 1),
            duration=rng.uniform(0, 1),
            timeline="stuff",
            filepath=__file__,
        )
        feat.prepare([event])
        start = event.start + rng.uniform(-0.1, 0.1)
        end = event.start + event.duration + rng.uniform(-0.1, 0.1)
        duration = end - start
        if duration < 0:
            duration = rng.uniform(0.1, 0.2)
        feat(event, start=start, duration=duration)


def test_meg_border_cases(test_data_path: Path) -> None:
    # neuro fills its own slice to handle mne: check it too
    query = "timeline_index < 1"
    events = ns.Study(name="Test2023Meg", path=test_data_path, query=query).run()
    event = etypes.Meg.from_dict(events.query('type=="Meg"').iloc[0])
    seed = np.random.randint(2**32 - 1001)
    for k in range(20):
        print(f"Seeding with {seed + k} for reproducibility")
        rng = np.random.default_rng(seed + k)
        extractor = ns.extractors.MegExtractor(
            frequency=rng.uniform(10, 50), allow_missing=True
        )
        extractor.prepare([event])
        start = event.start + rng.uniform(-1, 2) * event.duration
        duration = event.duration * rng.uniform(0, 1)
        out = extractor(event, start=start, duration=duration)
        time_inds = max(1, base.Frequency(extractor.frequency).to_ind(duration))
        assert out.shape[1] == time_inds


class Xp(ns.BaseModel):
    param1: int = 12
    extractor: ns.extractors.BaseExtractor = ns.extractors.Pulse()
    infra: exca.TaskInfra = exca.TaskInfra()

    @infra.apply
    def run(self) -> int:
        return self.param1


def test_cfg_feature_uid(tmp_path: Path) -> None:
    xp = Xp(extractor={"name": "HuggingFaceImage", "infra": {"folder": tmp_path}})  # type: ignore
    cfg = xp.infra.config(uid=True, exclude_defaults=True)
    assert cfg["extractor.name"] == "HuggingFaceImage"


@pytest.mark.parametrize(
    "shape,agg,max_layers,out",
    [
        ((12, 13, 14, 15), "mean", 10, (10, 14, 15)),
        ((12, 13, 14, 15), "max", None, (12, 14, 15)),
        ((12, 13, 14, 15), "sum", None, (12, 14, 15)),
        ((12, 13, 14, 15), "first", None, (12, 14, 15)),
        ((13, 14, 15), "last", 15, (13, 15)),
        ((13, 14, 15), "cat", None, (13, 14 * 15)),
        ((12, 13, 14, 15), "cat", None, (12, 13 * 14 * 15)),
        ((13, 14, 15), None, 5, (5, 14, 15)),
    ],
)
def test_hf_aggregate_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[int, ...],
    agg: str | None,
    max_layers: int | None,
    out: tuple[int, ...],
) -> None:
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **_: None)
    extractor: tp.Any = {
        "name": "HuggingFaceImage",
        "cache_n_layers": max_layers,
        "token_aggregation": agg,
        "infra": {"folder": tmp_path},
    }
    xp = Xp(extractor=extractor)
    data_n = np.random.rand(*shape)
    data_t = torch.from_numpy(data_n)
    agged_t = xp.extractor._aggregate_tokens(data_t)  # type: ignore
    agged_n = xp.extractor._aggregate_tokens(data_n)  # type: ignore
    assert agged_t.shape == out
    np.testing.assert_array_almost_equal(agged_t.numpy(), agged_n)


def test_huggingface_model_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    def snapshot_download(repo_id: str, **kwargs: tp.Any) -> None:
        if repo_id == "not_a_model" and kwargs.get("local_files_only"):
            raise LocalEntryNotFoundError("missing")
        if repo_id == "not_a_model":
            request = httpx.Request("GET", "https://huggingface.co/not_a_model")
            response = httpx.Response(404, request=request)
            raise RepositoryNotFoundError("missing", response=response)  # type: ignore

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    hf.HuggingFaceMixin(model_name="gpt2")
    with pytest.raises(RepositoryNotFoundError):
        hf.HuggingFaceMixin(model_name="not_a_model")


def test_huggingface_auto_device_resolved_on_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kw: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    built_on_cpu_node = hf.HuggingFaceMixin(model_name="gpt2")
    on_gpu_worker = pickle.loads(pickle.dumps(built_on_cpu_node))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert on_gpu_worker.device == "auto"
    assert on_gpu_worker._torch_device() == "cuda"
    assert hf.HuggingFaceMixin(model_name="gpt2", device="cpu")._torch_device() == "cpu"


def test_huggingface_config_resolves_class_defaults() -> None:
    class DummyConfig(hf.HuggingFaceConfig):
        HF_CLASS_DEFAULTS: tp.ClassVar[dict[str, dict[str, str]]] = {
            "custom-model": {
                "model_cls_name": "PatternModel",
                "processor_cls_name": "PatternProcessor",
            },
        }

    config = DummyConfig()
    assert (
        config._resolved_cls_name("model_cls_name", "org/custom-model-small")
        == "PatternModel"
    )
    assert (
        config._resolved_cls_name("processor_cls_name", "org/custom-model-small")
        == "PatternProcessor"
    )
    assert config._resolved_cls_name("model_cls_name", "org/other") == "AutoModel"

    config = DummyConfig(model_cls_name="ExplicitModel")
    assert (
        config._resolved_cls_name("model_cls_name", "org/custom-model-small")
        == "ExplicitModel"
    )


@pytest.mark.parametrize(
    "event_field", ["duration", "timeline", "int_field", "float_field", "bool_field"]
)
def test_event_field(event_field: str) -> None:
    event = dict(
        type="Word",
        start=0.0,
        duration=2.0,
        timeline="foo",
        text="test",
        language="english",
        # Extra fields
        int_field=42,
        float_field=3.14,
        bool_field=True,
    )

    extractor = base.EventField(
        frequency=10,
        event_types="Word",
        event_field=event_field,
        allow_missing=True,
    )

    if event_field in ["duration", "int_field", "float_field"]:
        extractor.prepare(pd.DataFrame([event]))
        out = extractor.get_static(ns.events.Event.from_dict(event))
        assert np.allclose(out.item(), event[event_field])  # type: ignore
        missing = extractor([], start=0.0, duration=1.0)
        assert missing.shape == (1, 10) and not missing.any(), "default from prepare"
    else:
        with pytest.raises(
            ValueError,
            match=f"Field {event_field} has type",
        ):
            extractor.prepare(pd.DataFrame([event]))


def test_label_encoder(test_data_path: Path) -> None:
    query = "timeline_index < 2"
    events = ns.Study(name="Test2023Meg", path=test_data_path, query=query).run()

    meg_extractor = base.LabelEncoder(
        event_types="Meg",
        event_field="filepath",
        return_one_hot=False,
        allow_missing=False,
    )
    img_extractor = base.LabelEncoder(
        event_types="Image",
        event_field="filepath",
        return_one_hot=False,
        allow_missing=False,
    )
    meg_extractor.prepare(events)
    img_extractor.prepare(events)

    extractors = {"Meg": meg_extractor, "Image": img_extractor}
    segments = ns.segments.list_segments(
        events,
        triggers=events.type == "Image",
        start=0.0,
        duration=1.0,
    )
    dataset = ns.SegmentDataset(extractors=extractors, segments=segments)
    out_inds = dataset.load_all().data

    assert (out_inds["Meg"][:, 0] == torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])).all()
    assert (out_inds["Image"][:, 0] == torch.tensor([2, 3, 1, 0, 2, 3, 1, 0])).all()


@pytest.mark.parametrize("return_one_hot", [True, False])
@pytest.mark.parametrize("treat_missing_as_separate_class", [True, False])
def test_label_encoder_allow_missing(
    test_data_path: Path,
    return_one_hot: bool,
    treat_missing_as_separate_class: bool,
) -> None:
    query = "timeline_index < 1"
    events = ns.Study(name="Test2023Meg", path=test_data_path, query=query).run()

    img_extractor = base.LabelEncoder(
        event_types="Image",
        event_field="filepath",
        return_one_hot=return_one_hot,
        allow_missing=True,
        treat_missing_as_separate_class=treat_missing_as_separate_class,
    )
    img_extractor.prepare(events)

    segments = ns.segments.list_segments(
        events,
        triggers=events.type == "Meg",
        start=0.0,
        duration=0.1,
        stride=0.1,
    )
    dataset = ns.SegmentDataset(extractors={"Image": img_extractor}, segments=segments)
    out = dataset.load_all().data["Image"]

    if return_one_hot:
        if treat_missing_as_separate_class:
            assert out.shape == (1000, 5)
            assert out.sum(dim=0).tolist() == [7, 7, 7, 7, 972]
        else:
            assert out.shape == (1000, 4)
            assert out.sum(dim=0).tolist() == [7, 7, 7, 7]
            msg = "segments without an Image event must be all-zero"
            assert int((out == 0).all(dim=1).sum().item()) == 972, msg
    else:
        assert out.shape == (1000, 1)
        if treat_missing_as_separate_class:
            assert set(out.unique().tolist()) == {0, 1, 2, 3, -1}
        else:
            assert set(out.unique().tolist()) == {0, 1, 2, 3}


def test_label_encoder_reprepare() -> None:
    words = ["cat", "dog", "bird"]
    events = pd.DataFrame(
        [
            {
                "type": "Word",
                "text": w,
                "start": float(i),
                "duration": 0.5,
                "timeline": "t1",
            }
            for i, w in enumerate(words)
        ]
    )
    enc = base.LabelEncoder(event_types="Word", event_field="text", return_one_hot=False)
    enc.prepare(events)
    assert enc._n_classes == 3

    enc.prepare(events[events.text == "cat"])
    assert enc._n_classes == 3, "prepare() on a subset must be a no-op"
    ev_dog = etypes.Word.from_dict(events.iloc[1].to_dict())
    assert enc.get_static(ev_dog).item() == 2, "{'bird': 0, 'cat': 1, 'dog': 2}"

    unknown = pd.DataFrame(
        [
            {
                "type": "Word",
                "text": "fish",
                "start": 0.0,
                "duration": 0.5,
                "timeline": "t1",
            }
        ]
    )
    with pytest.raises(ValueError, match="not in the existing mapping"):
        enc.prepare(unknown)


def test_label_encoder_combines_fields() -> None:
    pairs = [("t1", "s1"), ("t1", "s1"), ("t1", "s2"), ("t2", "s1")]
    events = pd.DataFrame(
        [
            {"type": "Word", "text": "car", "start": float(i), "duration": 0.5}
            | {"timeline": timeline, "session": session}
            for i, (timeline, session) in enumerate(pairs)
        ]
    )
    enc = base.LabelEncoder(event_types="Word", event_field=["timeline", "session"])
    enc.prepare(events)
    words = [etypes.Word.from_dict(row.to_dict()) for _, row in events.iterrows()]
    assert [enc.get_static(w).item() for w in words] == [0, 0, 1, 2]


@pytest.mark.parametrize("return_one_hot", [False, True])
def test_label_encoder_one_hot(test_data_path: Path, return_one_hot: bool) -> None:
    query = "timeline_index < 1"
    events = ns.Study(name="Test2023Meg", path=test_data_path, query=query).run()

    event_field = "filepath"
    extractor = base.LabelEncoder(
        event_types="Image",
        event_field=event_field,
        return_one_hot=return_one_hot,
        treat_missing_as_separate_class=False,
    )
    extractor.prepare(events)
    img_events = events[events.type == "Image"]

    inds = []
    for _, ev in img_events.iterrows():
        event = ns.events.Event.from_dict(ev.to_dict())
        inds.append(extractor(event, start=0, duration=1000))

    out_inds = torch.stack(inds, dim=0)
    assert len(out_inds) == img_events.shape[0]

    gt_event_field = img_events[event_field].to_numpy().reshape(-1, 1)
    if return_one_hot:
        encoder = OneHotEncoder(dtype=int, sparse_output=False)
        gt_inds = encoder.fit_transform(gt_event_field)
        assert out_inds.shape == (4, 4)
    else:
        gt_inds = OrdinalEncoder(dtype=int).fit_transform(gt_event_field)[:, 0]
    assert (out_inds.squeeze().numpy() == gt_inds).all()


def test_label_encoder_dynamic(test_data_path: Path) -> None:
    query = "timeline_index < 1"
    events = ns.Study(name="Test2023Meg", path=test_data_path, query=query).run()

    event_field = "filepath"

    extractor = base.LabelEncoder(
        frequency=10,
        aggregation="trigger",
        event_types="Image",
        event_field=event_field,
        return_one_hot=False,
    )

    extractor.prepare(events)
    time_segments = ns.segments.list_segments(
        events, triggers=events.type == "Image", start=0, duration=1
    )

    dataset = ns.SegmentDataset({"label": extractor}, time_segments)
    assert dataset[0].data["label"].ndim == 3
    assert dataset[0].data["label"].shape[-1] == 10
    assert (dataset[0].data["label"] != 0).sum() == 7


@pytest.mark.parametrize("allow_missing", [True, False])
def test_label_encoder_predefined_mapping(allow_missing: bool) -> None:
    mapping = {"a": 0, "b": 1, "c": 4}
    extractor = base.LabelEncoder(
        event_types="Keystroke",
        event_field="text",
        return_one_hot=False,
        predefined_mapping=mapping,
        allow_missing=allow_missing,
    )

    events = pd.DataFrame(
        [
            {"type": "Keystroke", "text": "a", "start": 0, "timeline": ""},
            {"type": "Keystroke", "text": "b", "start": 0, "timeline": ""},
            {"type": "Keystroke", "text": "c", "start": 0, "timeline": ""},
            {"type": "Keystroke", "text": "c", "start": 0, "timeline": ""},
        ]
    ).assign(duration=1.0)

    extractor.prepare(events)
    out = [
        extractor(ns.events.Event.from_dict(e), 0, 1).item() for _, e in events.iterrows()
    ]
    assert out == [0, 1, 4, 4]

    events_bad = pd.DataFrame(
        [
            {"type": "Keystroke", "text": "a", "start": 0, "timeline": ""},
            {
                "type": "Keystroke",
                "text": "d",
                "start": 0,
                "timeline": "",
            },  # Not in mapping
        ]
    )

    with pytest.raises(ValueError, match="not in the existing mapping"):
        extractor.prepare(events_bad)
    with pytest.raises(ValueError, match="must be 0 to 2"):
        base.LabelEncoder(
            event_types="Keystroke",
            event_field="text",
            return_one_hot=True,
            predefined_mapping=mapping,
        )


def test_event_detector():
    freq = 10
    duration = 0.7
    n_samples = nsbase.Frequency(freq).to_ind(duration)
    events = pd.DataFrame(
        [
            {
                "type": "Meg",
                "start": 0.0,
                "duration": 0.7,
                "frequency": 10,
                "timeline": "",
            },
            {
                "type": "Word",
                "text": "foo",
                "start": 0.1,
                "duration": 0.3,
                "timeline": "",
            },
            {
                "type": "Word",
                "text": "bar",
                "start": 0.2,
                "duration": 0.4,
                "timeline": "",
            },
        ]
    )

    f = base.EventDetector(mode="dense", event_types="Word", frequency=freq)
    f.prepare(events)
    out = f(events, start=0.0, duration=duration).data[0]
    expected = np.zeros(n_samples)
    expected[int(0.1 * freq) : int((0.1 + 0.3) * freq)] = 1
    expected[int(0.2 * freq) : int((0.2 + 0.4) * freq)] = 1
    assert np.allclose(out, expected)

    f = base.EventDetector(mode="start", event_types="Word", frequency=freq)
    f.prepare(events)
    out = f(events, start=0.0, duration=duration).data[0]
    expected = np.zeros(n_samples)
    expected[int(0.1 * freq)] = 1
    expected[int(0.2 * freq)] = 1
    assert np.allclose(out, expected)

    f = base.EventDetector(mode="center", event_types="Word", frequency=freq)
    f.prepare(events)
    out = f(events, start=0.0, duration=duration).data[0]
    expected = np.zeros(n_samples)
    expected[int((0.1 + 0.15) * freq)] = 1
    expected[int((0.2 + 0.2) * freq)] = 1
    assert np.allclose(out, expected)

    f = base.EventDetector(mode="duration", event_types="Word", frequency=freq)
    f.prepare(events)
    out = f(events, start=0.0, duration=duration).data[0]
    expected = np.zeros(n_samples)
    expected[int((0.1 + 0.15) * freq)] = 0.3 / duration
    expected[int((0.2 + 0.2) * freq)] = 0.4 / duration
    assert np.allclose(out, expected)


def test_mixed_timelines() -> None:
    event = etypes.Word(
        text="test",
        start=0.0,
        duration=2.0,
        timeline="foo",
    )
    event2 = event.model_copy()
    event2.timeline += "2"
    extractor = base.Pulse(frequency=1.0, aggregation="sum", event_types="Word")
    with pytest.raises(ValueError):
        extractor([event, event2], start=0, duration=2)


@pytest.mark.parametrize("causal", [True, False])
def test_context_window(causal: bool) -> None:
    default = base.ContextWindow(duration=30.0, overlap=0.5, causal=causal)
    window = base.ContextWindow(**default.complete({"min_context_duration": 6.0}))
    raw = default.complete({"min_context_duration": "6", "causal": str(causal)})
    assert base.ContextWindow.model_validate(raw) == window
    assert window.overlap == pytest.approx(0.2 if causal else 0.4)
    assert window.min_context == pytest.approx(6.0)
    longer = base.ContextWindow(**default.complete({"duration": 60.0}))
    assert longer == base.ContextWindow(duration=60.0, overlap=0.5, causal=causal)
    completed = default.complete(base.ContextWindow(overlap=0.1))
    assert completed == {"duration": 30.0, "overlap": 0.1, "causal": causal}
    assert base.ContextWindow().windows(10, rate=1.0) == [(0, 10, 0, 10)]
    window_input = {"duration": 30.0, "causal": causal, "min_context_duration": 6.0}
    with pytest.raises(ValueError, match="Set only one"):
        base.ContextWindow.model_validate(window_input | {"overlap": 0.5})
    with pytest.raises(ValueError, match="must be in"):
        base.ContextWindow.model_validate(window_input | {"min_context_duration": 30.0})
    with pytest.raises(ValueError, match="requires duration and causal"):
        base.ContextWindow.model_validate({"duration": 30.0, "min_context_duration": 6.0})
