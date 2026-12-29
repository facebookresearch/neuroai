# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import copy
import json
import tomllib
import types
import typing as tp
from pathlib import Path

import pandas as pd
import pytest
from helpers import TEST2023MEG_VALIDATION
from markupsafe import Markup

from neuralreport import _utils
from neuralreport._analysis.models import LinearPipelineConfig
from neuralreport.config import StudyValidation, load_validation_file
from neuralreport.report import _common, citations, data_volume, widgets
from neuralreport.report.config_toml import _config_to_toml
from neuralreport.report.overview import _build_overview_html
from neuralreport.router import _dumps_toml


def test_config_toml_omits_nested_nulls_without_changing_model(tmp_path: Path) -> None:
    model = LinearPipelineConfig(estimator={"name": "RidgeCV"}).model_dump(mode="json")
    assert model["estimator"]["cv_alpha"] is None
    validation = StudyValidation(
        event_type="Stimulus",
        start=0,
        stop=1,
        model=model,
        decoding={"test_query": []},
        data_quality=False,
    )
    before = copy.deepcopy(validation.model_dump(mode="json"))
    text = _config_to_toml(validation, "Dataset002")
    parsed = tomllib.loads(text)
    assert parsed["decoding"]["test_query"] == []
    assert parsed["data_quality"] is False
    assert parsed["start"] == 0
    assert "cv_alpha" not in parsed["model"]["estimator"]
    path = tmp_path / "report.toml"
    path.write_text(text, encoding="utf-8")
    study_name, replayed = load_validation_file(path)
    assert study_name == "Dataset002"
    assert LinearPipelineConfig.model_validate(
        replayed.model
    ) == LinearPipelineConfig.model_validate(model)
    assert validation.model_dump(mode="json") == before


@pytest.mark.parametrize("value", [[None], {"nested": [0, [None]]}])
def test_toml_rejects_null_array_positions(value: object) -> None:
    with pytest.raises(TypeError, match="TOML arrays cannot contain None"):
        _utils.toml_clean(value)
    with pytest.raises(TypeError, match="TOML arrays cannot contain None"):
        _dumps_toml({"model": {"custom": value}})
    validation = StudyValidation(
        event_type="Stimulus", start=0, stop=1, model={"custom": value}
    )
    with pytest.raises(TypeError, match="TOML arrays cannot contain None"):
        _config_to_toml(validation)
    assert _utils.toml_clean({"false": False, "zero": 0, "empty": [], "unset": None}) == {
        "false": False,
        "zero": 0,
        "empty": [],
    }


def test_slug_normalizes_titles() -> None:
    assert _common._slug("Grand Average (Decoding)") == "grand-average-decoding"
    assert _common._slug("!!!") == "section"


def test_kv_table_escapes_labels_and_values_and_drops_empty() -> None:
    html = _common._kv_table(
        [("A&B", Markup("<b>ok</b>")), ("plain", "<x>&"), ("skip", "")]
    )
    assert "A&amp;B" in html, "the label is escaped"
    assert "<b>ok</b>" in html, "a Markup value is embedded verbatim"
    assert "&lt;x&gt;&amp;" in html, "a plain value is escaped"
    assert "skip" not in html, "an empty row is dropped"


def test_model_label_handles_flat_and_nested() -> None:
    assert _common._model_label({"name": "RidgeCV"}) == "RidgeCV"
    assert _common._model_label({"estimator": {"name": "LogisticRegression"}}) == (
        "LogisticRegression"
    )
    assert _common._model_label("not-a-dict") == ""


def test_feature_model_label_prefers_override() -> None:
    v = TEST2023MEG_VALIDATION
    assert _common._feature_model_label(v) == "WordLength"
    assert _common._feature_model_label(v, {"model_name": "GloVe"}) == "GloVe"


def test_resolve_metric_falls_back_to_default() -> None:
    default = types.SimpleNamespace(scoring={"metric_name": "Pearson r"})
    step = types.SimpleNamespace(scoring={"metric_name": "Accuracy"})
    assert _common._resolve_metric(step, default) == "Accuracy"
    assert _common._resolve_metric(None, default) == "Pearson r"
    step.scoring = {"name": "acc"}
    assert _common._resolve_metric(step, default) == "Accuracy"
    step.scoring = {"name": "bac", "metric_name": "Mean class recall"}
    assert _common._resolve_metric(step, default) == "Mean class recall"


def test_study_design_html_paragraphs_and_blank() -> None:
    assert _common._study_design_html("   ") == ""
    out = _common._study_design_html("Line one\nstill one\n\nSecond para")
    assert out.count("<p") >= 2
    assert "<br>" in out


def test_population_label_from_diagnosis_column() -> None:
    events = pd.DataFrame(
        {
            "subject": ["s1", "s1", "s2", "s3"],
            "diagnosis": ["control", "control", "patient", None],
        }
    )
    assert _common._population_label(events) == "control, patient"
    assert _common._population_label(None) == ""


def test_analysis_caption_decoding_mentions_feature_and_metric() -> None:
    caption = _common._analysis_caption(
        "decoding", "MEG", TEST2023MEG_VALIDATION, "Pearson r"
    )
    assert "Predict" in caption
    assert "WordLength" in caption
    assert "Pearson r" in caption
    assert _common._analysis_caption("unknown", "MEG", TEST2023MEG_VALIDATION, "r") == ""


def test_clean_latex_strips_commands_and_braces() -> None:
    assert citations._clean_latex(r"\textbf{Hello} {World}") == "Hello World"
    assert citations._clean_latex("") == ""


def test_normalize_doi_strips_url_prefixes() -> None:
    assert citations._normalize_doi("https://doi.org/10.1/abc") == "10.1/abc"
    assert citations._normalize_doi("doi:10.2/xyz") == "10.2/xyz"
    assert citations._normalize_doi("10.3/plain") == "10.3/plain"


def test_format_bib_authors_apa_style() -> None:
    single = citations._format_bib_authors("Smith, John")
    assert single == "Smith, J."
    two = citations._format_bib_authors("Smith, John and Doe, Jane")
    assert two == "Smith, J., & Doe, J."
    many = citations._format_bib_authors(" and ".join(f"L{i}, F{i}" for i in range(8)))
    assert many.endswith(", et al.")


def test_format_citation_renders_doi_link() -> None:
    entry = {
        "author": "Smith, John and Doe, Jane",
        "year": "2022",
        "title": "A great paper.",
        "journal": "Nature",
        "volume": "1",
        "number": "2",
        "doi": "10.1/abc#appendix",
    }
    out = citations._format_citation(entry)
    assert "Smith, J., &amp; Doe, J. (2022)." in out, "the APA & is escaped"
    assert "<em>Nature, 1(2)</em>." in out
    assert 'href="https://doi.org/10.1/abc%23appendix"' in out
    assert 'href="https://example.org/?a=1&amp;b=2"' in citations._format_citation(
        {"url": "https://example.org/?a=1&b=2"}
    )
    assert citations._format_citation({"url": "ftp://example.org/public"}) == (
        "ftp://example.org/public"
    )


def test_human_bytes_units() -> None:
    assert _utils.human_bytes(512) == "512 B"
    assert _utils.human_bytes(1536) == "1.5 KB"
    assert _utils.human_bytes(5 * 1024**3) == "5.0 GB"


def test_format_duration_hms() -> None:
    assert data_volume._format_duration(45) == "45s"
    assert data_volume._format_duration(90) == "1m 30s"
    assert data_volume._format_duration(3661) == "1h 1m 1s"


def test_total_recording_seconds_sums_per_timeline_spans() -> None:
    events = pd.DataFrame(
        {
            "timeline": ["a", "a", "b", "b"],
            "start": [0.0, 4.0, 0.0, 1.0],
            "duration": [1.0, 1.0, 1.0, 1.0],
        }
    )
    msg = "timeline a: 4 + 1 - 0 = 5; b: 1 + 1 - 0 = 2"
    assert data_volume._total_recording_seconds(events) == 7.0, msg
    assert data_volume._total_recording_seconds(pd.DataFrame({"x": [1]})) is None


def test_dir_size_and_disk_usage_html(tmp_path: Path) -> None:
    (tmp_path / "sub1").mkdir()
    (tmp_path / "sub1" / "a.bin").write_bytes(b"x" * 100)
    (tmp_path / "sub2").mkdir()
    (tmp_path / "sub2" / "b.bin").write_bytes(b"y" * 50)

    assert _utils.dir_size(tmp_path) == 150
    html = data_volume._build_disk_usage_html(tmp_path)
    assert "Disk usage" in html
    assert "sub1" in html and "sub2" in html
    empty = tmp_path / "empty"
    empty.mkdir()
    assert data_volume._build_disk_usage_html(empty) == "", "no subfolders"
    assert data_volume._build_disk_usage_html(None) == ""


def test_disk_usage_schema_zero_round_trip_reuses_measurements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study_path = tmp_path / "study"
    (study_path / "subject").mkdir(parents=True)
    (study_path / "subject" / "data.bin").write_bytes(b"test")
    measured: dict = {}
    html = data_volume._build_disk_usage_html(study_path, out=measured)
    assert measured["schema"] == 0
    record_path = tmp_path / "disk_usage.json"
    record_path.write_text(json.dumps(measured), encoding="utf-8")
    persisted = json.loads(record_path.read_text(encoding="utf-8"))

    def unexpected_walk(_path: Path) -> int:
        pytest.fail("A valid persisted record must reuse the measured sizes")

    monkeypatch.setattr("neuralreport.report.data_volume.dir_size", unexpected_walk)
    carried: dict = {}
    assert (
        data_volume._build_disk_usage_html(study_path, cache=persisted, out=carried)
        == html
    )
    assert carried == persisted


@pytest.mark.parametrize("schema", [None, False, True, 0.0, 1, 2])
def test_disk_usage_rejects_nonzero_or_noninteger_schemas(
    tmp_path: Path, schema: object
) -> None:
    record = {
        "schema": schema,
        "study_path": str(tmp_path),
        "folders": [{"name": "subject", "size_bytes": 4}],
    }
    assert data_volume._disk_usage_from_cache(tmp_path, record) is None


def test_build_data_volume_html() -> None:
    n = 7
    events = pd.DataFrame(
        {
            "type": ["Word"] * n + ["Other"],
            "subject": [f"s{i}" for i in range(n)] + ["s0"],
            "timeline": [f"t{i}" for i in range(n)] + ["t0"],
            "start": [0.0] * n + [0.5],
            "duration": [0.1] * (n + 1),
        }
    )
    html = data_volume._build_data_volume_html(TEST2023MEG_VALIDATION, events.iloc[2:])
    assert "<h3>Data Volume</h3>" not in html
    assert "Total examples" in html
    assert "Word" in html
    assert "5" in html, "5 Word examples"
    assert "Show all" not in html, "five participants or fewer: no expandable list"
    html = data_volume._build_data_volume_html(TEST2023MEG_VALIDATION, events)
    msg = "more than five participants: an inline preview, the full list expandable"
    assert "<details" in html and "Show all 7 participants" in html, msg
    other = events[events["type"] == "Other"]
    msg = "the target event type is absent"
    assert data_volume._build_data_volume_html(TEST2023MEG_VALIDATION, other) == "", msg


def test_feature_unit_reflects_projection_and_space() -> None:
    def _v(projection: dict | None, space: str | None = None) -> tp.Any:
        fmri_meta = (
            types.SimpleNamespace(space=space, parcellation=None)
            if space is not None
            else None
        )
        neuro = {"projection": projection} if projection is not None else {}
        return types.SimpleNamespace(neuro=neuro, fmri_meta=fmri_meta)

    assert data_volume._feature_unit(_v({"name": "AtlasProjector"})) == "region"
    assert data_volume._feature_unit(_v({"name": "SurfaceProjector"})) == "vertex"
    msg = "no projection: the analysis space"
    assert data_volume._feature_unit(_v(None, space="fsaverage5")) == "vertex", msg
    assert data_volume._feature_unit(_v(None, space="MNI152NLin2009aSym")) == "voxel"
    assert data_volume._feature_unit(_v(None)) == "voxel"


def _fake_study_cls(**overrides: object) -> tp.Any:
    info = types.SimpleNamespace(
        data_shape=(64, 1000),
        num_subjects=10,
        num_timelines=3,
        frequency=1000.0,
    )
    defaults = dict(
        _info=info,
        aliases=["ToyMEG"],
        url="https://example.org/data",
        licence="CC0",
        description="A toy MEG study.",
        neuro_types=lambda: frozenset({"Meg"}),
    )
    defaults.update(overrides)
    return types.SimpleNamespace(**defaults)


def test_build_overview_html_key_facts_and_aliases() -> None:
    html = _build_overview_html(_fake_study_cls(), TEST2023MEG_VALIDATION, events=None)
    assert "Modality" in html and "MEG" in html
    assert "Sensors" in html, "MEG: sensors, counted from data_shape[0]"
    assert "10 in dataset" in html
    assert "1000 Hz" in html
    assert "Also known as" in html and "ToyMEG" in html, "the dataset aliases"
    assert 'href="https://example.org/data"' in html
    assert "CC0" in html


def test_timeline_label_parses_key_values() -> None:
    raw = "Study:acquisition=None,session=01,extension=.fif,run=02"
    msg = "session then run, None and unknown keys dropped"
    assert widgets._timeline_label(raw, "fallback") == "ses-01 run-02", msg
    assert widgets._timeline_label("", "fallback") == "fallback"
    msg = "nothing useful: the fallback"
    assert widgets._timeline_label("Study:extension=.fif", "fb") == "fb", msg


def test_participant_timeline_events_splits_by_timeline() -> None:
    events = pd.DataFrame(
        {
            "subject": ["s1", "s1", "s1", "s2"],
            "timeline": ["t1", "t1", "t2", "t1"],
            "type": ["Word", "Word", "Word", "Word"],
            "start": [1.0, 0.0, 0.0, 0.0],
        }
    )
    out = widgets._participant_timeline_events(events, "s1")
    labels = [label for label, _ in out]
    assert labels == ["t1", "t2"]
    t1 = dict(out)["t1"]
    assert list(t1["start"]) == [0.0, 1.0], "each timeline's frame is sorted by start"
    assert widgets._participant_timeline_events(events, "nope") == [], "unknown"
