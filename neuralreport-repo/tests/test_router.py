# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import tomllib
import typing as tp
from pathlib import Path

import pandas as pd
import pytest

import neuralset as ns
import neuralset.extractors as nse
from neuralreport import StudyValidation, builders
from neuralreport.analysis import connectivity_targets
from neuralreport.cli import _add_validate_arguments, _child_validate_flags
from neuralreport.config import (
    _merge_task_config,
    _task_label,
    load_validation_file,
    resolve_tier,
)
from neuralreport.report import _fmri_mesh
from neuralreport.router import (
    GENERATED_MARKER,
    RouteError,
    _dumps_toml,
    build_validation,
    build_validation_data_config,
    classify,
    classify_all,
    defaults,
    select,
    select_all,
    select_all_data_config,
    select_data_config,
    to_validation_toml,
)
from neuralreport.router import build as _build


@pytest.mark.parametrize(
    "study, device, task",
    [
        ("Demo2025Eeg", "eeg", "image"),
        ("Demo2025Fmri", "fmri", "image"),
        ("Demo2025Eeg", "eeg", "description"),
        ("Demo2025Eeg", "eeg", "video"),
    ],
)
def test_router_toml_round_trips_through_tomllib(
    study: str, device: str, task: str
) -> None:
    data_config = build_validation_data_config(study, device, task)
    toml_text = to_validation_toml(study, device, task)
    assert tomllib.loads(toml_text) == data_config
    body = {k: v for k, v in data_config.items() if k != "study_name"}
    StudyValidation.model_validate(body)  # without study_name


def test_router_image_route_fields() -> None:
    v = build_validation("Demo2025Meg", "meg", "image")
    assert v.neuro["name"] == "MegExtractor"
    assert v.extractor["name"] == "HuggingFaceImage"
    assert v.model["estimator"]["name"] == "RidgeCV"
    assert v.scoring["name"] == "corr"
    assert v.decoding is not None and v.encoding is not None
    assert v.sensor_3d is not None, "fast devices get the 3D sensor-location step"
    assert (v.start, v.stop) == (-0.1, 1.0)
    msg = "tiers make the generated TOML tier-runnable at once"
    assert v.tier is not None and {"light", "full"} <= set(v.tier), msg
    msg = "light decodes the route's coarse grid, full every sample"
    assert v.decoding.time_decimation > 1, msg
    assert v.tier["light"].time_decimation is None, msg
    assert v.tier["full"].time_decimation == 1, msg


@pytest.mark.parametrize(
    ("device", "task", "event_type"),
    [
        ("meg", "image", "Image"),
        ("eeg", "word", "Word"),
        ("eeg", "audio", "Audio"),
    ],
)
def test_router_appends_dropduplicateonsets_on_trigger_type(
    device: str, task: str, event_type: str
) -> None:
    v = build_validation("Demo2025Study", device, task)
    assert v.event_type == event_type
    assert v.events_transforms is not None
    assert v.events_transforms[-1] == {
        "name": "DropDuplicateOnsets",
        "event_type": event_type,
    }, (
        "the Segmenter rejects same-type triggers on one onset (WhisperX word "
        "snapping, competing Audio talkers, co-located synthetic words)"
    )


def test_router_tier_infra_is_site_agnostic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_PARTITION", "cpu")
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_QOS", "cpu_qos")
    v = build_validation("Demo2025Eeg", "eeg", "oddball")  # LabelEncoder -> CPU
    expected = {
        "cluster": "auto",
        "timeout_min": 480,
        "mem_gb": 128,
        "cpus_per_task": 10,
    }
    assert v.tier is not None
    assert v.tier["light"].infra == expected
    assert v.tier["full"].infra == expected
    msg = "placement is resolved per job at build time: no partition, QOS or account"
    assert "slurm_partition" not in v.tier["light"].infra, msg
    assert "gpus_per_node" not in v.tier["light"].infra


def test_config_needs_gpu_for_wav2vecbert_override() -> None:
    assert _build._config_needs_gpu({"encoding": {"extractor": {"name": "Wav2VecBert"}}})


@pytest.mark.parametrize(
    ("device", "task", "extractor"),
    [
        ("meg", "image", "HuggingFaceImage"),
        ("eeg", "video", "HuggingFaceVideo"),
        ("eeg", "sentence", "HuggingFaceSentence"),
        ("fmri", "image", "HuggingFaceImage"),
    ],
)
def test_router_gpu_bound_route_requests_gpu(
    device: str, task: str, extractor: str
) -> None:
    v = build_validation(f"Demo2025{device.title()}", device, task)
    assert v.tier is not None
    assert v.tier["light"].infra is not None and v.tier["full"].infra is not None
    msg = "a torch-model extraction must land on a GPU node on both tiers"
    assert v.tier["light"].infra["gpus_per_node"] == 1, msg
    assert v.tier["full"].infra["gpus_per_node"] == 1, msg
    assert _build._config_needs_gpu({"extractor": {"name": extractor}}) is True
    assert v.neuro["infra"]["gpus_per_node"] == 0, (
        "the neuro front-end is CPU-bound MNE/fMRI preprocessing: an inherited GPU "
        "idles an accelerator per worker and waits on the association GPU limit"
    )


@pytest.mark.parametrize(
    ("device", "task"),
    [
        ("eeg", "oddball"),
        ("meg", "word"),
        ("eeg", "description"),
        ("eeg", "audio"),
    ],
)
def test_router_cpu_route_omits_gpu_request(device: str, task: str) -> None:
    v = build_validation(f"Demo2025{device.title()}", device, task)
    assert v.tier is not None
    assert v.tier["light"].infra is not None and v.tier["full"].infra is not None
    msg = "sklearn, spaCy and a torchaudio log-Mel load no torch model onto a GPU"
    assert "gpus_per_node" not in v.tier["light"].infra, msg
    assert "gpus_per_node" not in v.tier["full"].infra, msg
    msg = "nothing to opt out of: the neuro front-end only carries its cache folder"
    assert set(v.neuro.get("infra", {})) <= {"folder"}, msg


def test_router_stamps_light_as_default_tier() -> None:
    v = build_validation("Chang2019Bold5000", "fmri", "image")
    assert v.default_tier == "light"
    v = build_validation("Demo2025Meg", "meg", "image")
    assert v.default_tier == "light"
    v = build_validation("Demo2025Meg", "meg", "image", include_tiers=False)
    assert v.default_tier is None, "a config generated without tiers"


def test_router_oddball_route_is_balanced_classification() -> None:
    v = build_validation(
        "Demo2025Eeg", "eeg", "oddball", field="description", chance_level=0.5
    )
    assert v.extractor["name"] == "LabelEncoder"
    assert v.extractor["event_field"] == "description"
    assert v.model["estimator"]["name"] == "RidgeClassifierCV"
    assert v.scoring["name"] == "BalancedAccuracy"
    assert v.decoding is not None and v.decoding.chance_level == 0.5


def test_categorical_chain_drops_uncoded_triggers_only(tmp_path: Path) -> None:
    codes = [0, 0, 1, 1, 0, 1, 0, 0, 1, 1]
    rows = []
    for subject in range(3):
        for run in range(2):
            timeline = f"{subject}/{run}"
            rows.append(
                dict(
                    type="Eeg",
                    subject=str(subject),
                    timeline=timeline,
                    start=0.0,
                    duration=100.0,
                    frequency=100.0,
                    filepath="unused.fif",
                )
            )
            if run == 0:
                rows.extend(
                    dict(
                        type="Stimulus",
                        subject=str(subject),
                        timeline=timeline,
                        start=start,
                        duration=0.1,
                        code=code,
                    )
                    for start, code in [(1.0, -100), (11.0, float("inf"))]
                )
            rows.extend(
                dict(
                    type="Stimulus",
                    subject=str(subject),
                    timeline=timeline,
                    start=float(i + 1),
                    duration=0.1,
                    code=code,
                )
                for i, code in enumerate(codes)
            )
    events = pd.DataFrame(rows)
    before = events.copy(deep=True)
    routed = select_data_config(events, "Test2023Meg")
    path = tmp_path / "categorical.toml"
    path.write_text(_dumps_toml(routed), encoding="utf-8")
    study_name, validation = load_validation_file(path)
    assert study_name == "Test2023Meg"
    assert validation.decoding is not None and validation.decoding.chance_level == 0.5
    chain = builders._build_decoding(study_name, validation, tmp_path, infra=None)
    kept = events
    for step in chain.steps:
        if isinstance(step, ns.EventsTransform):
            kept = step(kept)
    pd.testing.assert_frame_equal(events, before)
    pd.testing.assert_frame_equal(
        kept.loc[kept.type == "Eeg", events.columns].reset_index(drop=True),
        events.loc[events.type == "Eeg"].reset_index(drop=True),
        check_dtype=False,
    )
    segmenter = next(step for step in chain.steps if isinstance(step, ns.Segmenter))
    dataset = segmenter.apply(kept)
    assert len(dataset.segments) == 60
    assert {segment.trigger.code for segment in dataset.segments} == {0, 1}
    empty = events.copy()
    empty.loc[empty.type == "Stimulus", "code"] = -100
    assert classify(empty).family == "none"
    label_config = build_validation(
        "Test2023Meg", "eeg", "categorical", field="description"
    )
    assert label_config.events_transforms is not None
    assert all(
        t["name"] != "FilterCategoricalEvents" for t in label_config.events_transforms
    )


def test_router_categorical_chance_from_n_classes() -> None:
    v = build_validation("Demo2025Eeg", "eeg", "categorical", n_classes=4)
    assert v.decoding is not None
    msg = "1/C from n_classes (4-class SSVEP: 0.25), not the binary 0.5 default"
    assert v.decoding.chance_level == pytest.approx(0.25), msg
    v = build_validation(
        "Demo2025Eeg", "eeg", "categorical", n_classes=4, chance_level=0.5
    )
    msg = "an explicit chance_level wins over 1/C"
    assert v.decoding is not None and v.decoding.chance_level == 0.5, msg
    v = build_validation("Demo2025Eeg", "eeg", "categorical")
    msg = "without class count or override, the runner sets it from the data"
    assert v.decoding is not None and v.decoding.chance_level is None, msg


def test_router_device_alias_maps_to_extractor() -> None:
    assert build_validation("D", "ecog", "image").neuro["name"] == "IeegExtractor"
    assert build_validation("D", "emg", "word").neuro["name"] == "EmgExtractor"


def test_router_rejects_unsupported_routes() -> None:
    with pytest.raises(RouteError, match="Unknown task"):
        build_validation("D", "eeg", "resting_state")
    with pytest.raises(RouteError, match="Unknown device"):
        build_validation("D", "telepathy", "image")


def test_router_fmri_image_route_is_surface_encode_decode() -> None:
    # as Hebart2023ThingsBold: an HRF surface front-end, and encoding
    v = build_validation("Demo2025Fmri", "fmri", "image")
    assert v.neuro["name"] == "FmriExtractor"
    assert v.neuro["frequency"] == "native"
    assert v.neuro["projection"]["name"] == "SurfaceProjector"
    assert v.neuro["projection"]["mesh"] == "fsaverage5"
    assert v.extractor["name"] == "HuggingFaceImage"
    assert v.decoding is not None and v.encoding is not None
    assert v.evoked is None and v.sensor_3d is None, "fast devices only"
    msg = "a stimulus-relative HRF window: the ~4-6 s BOLD peak lands inside"
    assert (v.start, v.stop) == (0.0, 12.0), msg
    assert v.neuro["offset"] == 0.0, msg
    assert v.fmri_meta is not None
    msg = "fmri_meta auto-filled from the mesh"
    assert v.fmri_meta.space == "fsaverage5" and v.fmri_meta.n_vertices == 20484, msg
    assert v.fmri_meta.network_atlas is None, "the network breakdown is opt-in"


def test_router_fmri_word_route_emits_encoding() -> None:
    v = build_validation("Demo2025Fmri", "fmri", "word")
    assert v.neuro["name"] == "FmriExtractor"
    assert v.extractor["name"] == "WordFrequency"
    assert v.encoding is not None and v.encoding.extractor["name"] == "SpacyEmbedding"
    assert v.decoding is not None and v.encoding is not None
    assert v.evoked is None
    assert v.fmri_meta is not None


def test_router_fmri_categorical_route_has_no_encoding_or_evoked() -> None:
    v = build_validation("Demo2025Fmri", "fmri", "categorical", chance_level=0.25)
    assert v.neuro["name"] == "FmriExtractor"
    assert v.extractor["name"] == "LabelEncoder"
    assert v.scoring["name"] == "BalancedAccuracy"
    assert v.decoding is not None and v.decoding.chance_level == 0.25
    assert v.encoding is None and v.evoked is None
    assert v.fmri_meta is not None


def test_router_fmri_meta_merges_extra_fields() -> None:
    v = build_validation(
        "Demo2025Fmri", "fmri", "image", fmri_meta={"tr": 2.0, "device": "7T"}
    )
    assert v.fmri_meta is not None
    assert v.fmri_meta.tr == 2.0 and v.fmri_meta.device == "7T"
    assert v.fmri_meta.space == "fsaverage5", (
        "the caller's fields overlay auto-filled ones"
    )


def test_cli_network_atlas_flag_parses_and_overrides() -> None:
    parser = argparse.ArgumentParser()
    _add_validate_arguments(parser)

    args_default = parser.parse_args(["Demo2025Fmri", "--output-dir", "/tmp/x"])
    assert args_default.network_atlas is None, "opt-in"
    args_bare = parser.parse_args(
        ["Demo2025Fmri", "--output-dir", "/tmp/x", "--network-atlas"]
    )
    assert args_bare.network_atlas == "cabnp", "a bare flag: CAB-NP"
    args = parser.parse_args(
        ["Demo2025Fmri", "--output-dir", "/tmp/x", "--network-atlas", "yeo17"]
    )
    assert args.network_atlas == "yeo17"
    flags = _child_validate_flags(args, "/tmp/x")  # per-study subprocesses
    assert "--network-atlas" in flags
    assert flags[flags.index("--network-atlas") + 1] == "yeo17", "forwarded verbatim"
    unset = _child_validate_flags(args_default, "/tmp/x")
    assert "--network-atlas" not in unset, "unset: the flag is omitted"


def test_router_fast_word_route_emits_encoding() -> None:
    v = build_validation("Demo2025Eeg", "eeg", "word")
    assert v.extractor["name"] == "WordFrequency", "decoding: an alignment check"
    assert v.decoding is not None and v.encoding is not None
    msg = "encoding overrides the extractor with the richer spaCy embedding"
    assert v.encoding.extractor["name"] == "SpacyEmbedding", msg
    assert v.decoding.extractor == {}, "decoding inherits the top-level WordFrequency"
    assert v.evoked is not None and v.sensor_3d is not None, "fast device steps"


def test_router_emits_sensor_3d_for_fast_devices_only() -> None:
    for device in ("eeg", "meg", "ieeg", "emg"):
        assert build_validation("D", device, "image").sensor_3d is not None
    assert build_validation("D", "fmri", "image").sensor_3d is None


def _events(rows: list[dict]) -> pd.DataFrame:
    """A minimal events DataFrame with the columns select() reads."""
    return pd.DataFrame(rows, columns=["type", "timeline", "start", "code"])


def _coded(
    codes: list, event_type: str = "Stimulus", device: str = "Eeg"
) -> pd.DataFrame:
    """One *device* recording and an *event_type* event per code, 1 s apart."""
    rows = [{"type": device, "timeline": 0, "start": 0.0, "code": None}]
    rows += [
        {"type": event_type, "timeline": 0, "start": float(i + 1), "code": code}
        for i, code in enumerate(codes)
    ]
    return _events(rows)


def test_select_routes_word_and_image_from_events() -> None:
    word = _events(
        [{"type": "Eeg", "timeline": 0, "start": 0.0, "code": None}]
        + [{"type": "Word", "timeline": 0, "start": t, "code": None} for t in (1.0, 2.0)]
    )
    v = select(word, "Demo2025Eeg")
    assert v.neuro["name"] == "EegExtractor" and v.extractor["name"] == "WordFrequency"
    assert v.encoding is not None and v.encoding.extractor["name"] == "SpacyEmbedding"

    image = _events(
        [{"type": "Meg", "timeline": 0, "start": 0.0, "code": None}]
        + [{"type": "Image", "timeline": 0, "start": t, "code": None} for t in (1.0, 2.0)]
    )
    v = select(image, "Demo2025Meg")
    assert v.neuro["name"] == "MegExtractor" and v.extractor["name"] == "HuggingFaceImage"


def test_select_routes_binary_stimulus_to_oddball() -> None:
    v = select(_coded([0, 0, 1, 1, 0, 1]), "Demo2025Eeg")  # alternation 0.6 < 0.9
    assert v.extractor["name"] == "LabelEncoder"
    assert v.model["estimator"]["name"] == "RidgeClassifierCV"
    assert v.event_type == "Stimulus"
    assert v.extractor["event_types"] == "Stimulus"


def test_select_routes_action_categorical_like_stimulus() -> None:
    # self-paced motor events: Action, performed by the participant
    events = _coded([0, 0, 1, 1, 0, 1], event_type="Action")
    v = select(events, "Demo2025Eeg")
    assert v.event_type == "Action"
    assert v.extractor["name"] == "LabelEncoder"
    assert v.extractor["event_types"] == "Action", "the trigger must be the Action"
    assert v.model["estimator"]["name"] == "RidgeClassifierCV"
    assert v.scoring["name"] == "BalancedAccuracy"
    route = classify(events)
    assert route.family == "categorical"
    assert route.stimulus_type == "Action"
    assert route.n_classes == 2


def test_classify_binary_action_block_design_stays_categorical() -> None:
    # Bom2025Large's motor runs: move, rest, move, rest...
    route = classify(_coded([0, 1, 0, 1, 0, 1], event_type="Action", device="Fmri"))
    assert route.family == "categorical", (
        "the event-role antipattern is Stimulus-only: an Action block design's "
        "alternation is the target (else the no_signal_check regression)"
    )
    assert route.stimulus_type == "Action"
    assert route.n_classes == 2


def test_classify_binary_stimulus_event_roles_still_pass_through() -> None:
    route = classify(_coded([0, 1, 0, 1, 0, 1]))
    msg = "a strict Stimulus alternation: stim -> response role markers"
    assert route.family == "none", msg


def test_classify_prefers_stimulus_over_action_when_both_present() -> None:
    rows = [{"type": "Eeg", "timeline": 0, "start": 0.0, "code": None}]
    for i, c in enumerate([0, 0, 1, 1, 0, 1]):
        rows.append({"type": "Stimulus", "timeline": 0, "start": float(i + 1), "code": c})
        rows.append(
            {"type": "Action", "timeline": 0, "start": float(i + 1) + 0.5, "code": c}
        )
    route = classify(_events(rows))
    assert route.family == "categorical"
    assert route.stimulus_type == "Stimulus", "Stimulus takes precedence over Action"


def test_select_passes_through_event_role_and_no_target() -> None:
    v = select(_coded([0, 1, 0, 1, 0, 1]), "Demo2025Eeg")  # alternation 1.0 >= 0.9
    assert v.neuro["name"] == "EegExtractor"
    msg = "no grounded target: a metadata-only config, the data-quality report renders"
    assert v.decoding is None and v.encoding is None and v.evoked is None, msg
    assert v.data_quality is True
    v = select(_coded([]), "Demo2025Eeg")  # no target
    assert v.neuro["name"] == "EegExtractor"
    assert v.decoding is None
    msg = "still --tier-runnable: resolve_tier raises on an undeclared tier"
    assert v.tier is not None and set(v.tier) == {"light", "full"}, msg
    assert resolve_tier(v, "light").query == "subject_index < 3"
    assert v.events_transforms is None, "no trigger, so no DropDuplicateOnsets"
    assert v.sensor_3d is not None


def test_select_multiclass_stimulus_sets_chance_to_one_over_n() -> None:
    v = select(_coded([0, 1, 2, 0, 1, 2, 1, 0, 2]), "Demo2025Eeg")
    assert v.extractor["name"] == "LabelEncoder"
    assert v.decoding is not None and v.decoding.chance_level == pytest.approx(1 / 3)


def test_select_high_cardinality_stimulus_passes_through() -> None:
    v = select(_coded(list(range(50))), "Demo2025Eeg")
    msg = "50 codes > _MAX_CATEGORICAL_CLASSES: stimulus ids, not classes"
    assert v.decoding is None and v.data_quality is True, msg


def test_select_multiclass_ssvep_cardinality_routes_categorical() -> None:
    for n_classes in (12, 40):  # 12-class Nakanishi, 40-class Wang SSVEP
        v = select(_coded(list(range(n_classes)) * 2), "Demo2025Eeg")  # 2 per class
        msg = "a 10-class cap excluded genuine multiclass BCI paradigms"
        assert v.extractor["name"] == "LabelEncoder", msg
        assert v.decoding is not None
        assert v.decoding.chance_level == pytest.approx(1 / n_classes)


def test_response_type_induced_raises() -> None:
    # induced categorical needs a Hilbert / power template
    with pytest.raises(RouteError, match="[Ii]nduced"):
        select(_coded([0, 0, 1, 1, 0, 1]), "Demo2025Eeg", response_type="induced")
    with pytest.raises(RouteError, match="[Ii]nduced"):
        build_validation("Demo2025Eeg", "eeg", "categorical", response_type="induced")


def test_classify_returns_taxonomy_route() -> None:
    route = classify(_coded([0, 0, 1, 1, 0, 1]))
    assert route.device == "eeg"
    assert route.family == "categorical"
    assert route.response_type == "transient"
    assert route.n_classes == 2

    word = _events(
        [{"type": "Meg", "timeline": 0, "start": 0.0, "code": None}]
        + [{"type": "Word", "timeline": 0, "start": 1.0, "code": None}]
    )
    word_route = classify(word)
    assert word_route.family == "embedding"
    assert word_route.timing == "discrete"
    assert word_route.device == "meg"


def test_router_continuous_embedding_emits_stepwise_mapper() -> None:
    v = build_validation("Demo2025Eeg", "eeg", "audio")  # heard audio
    assert v.extractor.get("name") == "MelSpectrum"
    assert v.extractor.get("n_mels") == 40
    msg = "overlapping log-Mel frames are averaged, not summed"
    assert v.extractor.get("aggregation") == "mean", msg
    msg = "unset: the builder uses the [neuro] rate, aligning x and y for the mapper"
    assert "frequency" not in v.extractor, msg
    msg = "the marginal, per-lag counterpart of a TRF, both directions"
    assert v.decoding is not None and v.decoding.method == "stepwise_mapper", msg
    assert v.encoding is not None and v.encoding.method == "stepwise_mapper", msg


def test_router_categorical_alias_matches_oddball() -> None:
    via_alias = build_validation("D", "eeg", "oddball")
    via_canonical = build_validation("D", "eeg", "categorical")
    assert via_alias.model_dump() == via_canonical.model_dump()


def test_select_rejects_spike_modality() -> None:
    spikes = _events(
        [{"type": "Spikes", "timeline": 0, "start": 0.0, "code": None}]
        + [{"type": "Word", "timeline": 0, "start": 1.0, "code": None}]
    )
    with pytest.raises(RouteError, match="not handled by the router"):
        select(spikes, "Demo2025Spikes")


def test_select_routes_fmri_image_to_surface_front_end() -> None:
    image = _events(
        [{"type": "Fmri", "timeline": 0, "start": 0.0, "code": None}]
        + [{"type": "Image", "timeline": 0, "start": 1.0, "code": None}]
    )
    v = select(image, "Demo2025Fmri")
    assert v.neuro["name"] == "FmriExtractor"
    assert v.extractor["name"] == "HuggingFaceImage"
    assert v.encoding is not None and v.evoked is None
    assert v.fmri_meta is not None


def _fmri_events(spaces: list[str]) -> pd.DataFrame:
    """Fmri events in the given spaces, and one Image target."""
    rows: list[dict] = [
        {"type": "Fmri", "timeline": 0, "start": 0.0, "code": None, "space": s}
        for s in spaces
    ]
    rows.append(
        {"type": "Image", "timeline": 0, "start": 1.0, "code": None, "space": None}
    )
    return pd.DataFrame(rows, columns=["type", "timeline", "start", "code", "space"])


def _fmri_rate_events(rates: list[float]) -> pd.DataFrame:
    return _fmri_events(["MNI152NLin2009cAsym"] * len(rates)).assign(
        frequency=[*rates, None]
    )


def test_select_fmri_detects_space_and_emits_query() -> None:
    v = select(_fmri_events(["T1w", "MNI152NLin2009cAsym"]), "Demo2025Fmri")
    assert v.neuro["name"] == "FmriExtractor"
    msg = "the canonical MNI template: SurfaceProjector projects from a fixed source"
    assert v.neuro["query"] == "space == 'MNI152NLin2009cAsym'", msg
    assert "from_space" not in v.neuro, "deprecated"


def test_select_fmri_space_prefers_canonical_mni_over_other_mni() -> None:
    v = select(
        _fmri_events(["MNI152NLin6Asym", "MNI152NLin2009aSym", "MNI152NLin2009cAsym"]),
        "Demo2025Fmri",
    )
    assert v.neuro["query"] == "space == 'MNI152NLin2009cAsym'"


def test_select_fmri_rejects_native_t1w_projection() -> None:
    with pytest.raises(RouteError, match="MNI-registered"):
        select(_fmri_events(["T1w"]), "Demo2025Fmri")


def test_select_fmri_space_prefers_shared_templates() -> None:
    v = select(_fmri_events(["CIFTI", "T1w", "fsaverage"]), "Demo2025Fmri")
    assert v.neuro["query"] == "space == 'fsaverage'", "without MNI, a shared surface"
    v = select(_fmri_events(["atlas", "mni", "fsaverage"]), "Demo2025Fmri")
    assert v.neuro["query"] == "space == 'mni'", "a lowercase mni counts as MNI"


def test_select_fmri_space_falls_back_to_default_query() -> None:
    fmri = _events(
        [{"type": "Fmri", "timeline": 0, "start": 0.0, "code": None}]
        + [{"type": "Image", "timeline": 0, "start": 1.0, "code": None}]
    )
    v = select(fmri, "Demo2025Fmri")
    msg = "no sniffable space: the standard fmriprep template"
    assert v.neuro["query"] == "space == 'MNI152NLin2009cAsym'", msg
    assert "from_space" not in v.neuro


def test_select_fmri_leaves_already_reduced_data_unprojected() -> None:
    # Gifford2025Algonauts' Schaefer-1000 parcels are space="custom", as most plain
    # volumes: only the study name tells them apart
    v = select(_fmri_events(["custom"]), "Gifford2025Algonauts")
    assert "projection" not in v.neuro, "SurfaceProjector rejects parcel data"
    msg = "subject-native feature counts differ: padding keeps scores gatherable"
    assert v.neuro["padding"] == "auto", msg
    assert v.neuro["query"] == "space == 'custom'"
    assert v.fmri_meta is not None
    assert v.fmri_meta.space == "custom"
    assert v.fmri_meta.n_vertices == 1000
    assert v.fmri_meta.parcellation is not None
    assert v.fmri_meta.parcellation.n_rois == 1000
    assert _fmri_mesh(v) == "fsaverage5", "a surface fine enough to tell parcels apart"
    nsd = select(_fmri_events(["custom"]), "Allen2022Massive")
    assert nsd.fmri_meta is not None and nsd.fmri_meta.parcellation is None
    assert _fmri_mesh(nsd) is None, "subject-native ROI voxels have no surface"
    bold = select(_fmri_events(["MNI152NLin2009cAsym"]), "Gifford2025AlgonautsBold")
    msg = "the volumetric sibling projects, to the default Schaefer atlas"
    assert bold.neuro["projection"]["name"] == "AtlasProjector", msg
    with pytest.raises(RouteError, match="MNI-registered"):  # a custom volume
        select(_fmri_events(["custom"]), "Demo2025Fmri")


def test_select_data_config_explicit_from_space_emits_query() -> None:
    cfg = select_data_config(
        _fmri_events(["MNI152NLin2009cAsym", "MNI152NLin6Asym"]),
        "Demo2025Fmri",
        from_space="MNI152NLin6Asym",
    )
    assert cfg["neuro"]["query"] == "space == 'MNI152NLin6Asym'"


def test_select_fmri_registry_override_forces_template(monkeypatch) -> None:
    monkeypatch.setitem(_build._FMRI_SOURCE_SPACE, "demo2025fmri", "MNI152NLin2009aSym")
    v = select(_fmri_events(["MNI152NLin2009cAsym", "T1w"]), "Demo2025Fmri")
    assert v.neuro["query"] == "space == 'MNI152NLin2009aSym'"


def test_select_fmri_volumetric_source_defaults_to_schaefer() -> None:
    v = select(_fmri_events(["MNI152NLin2009cAsym"]), "Demo2025Fmri")
    msg = "Schaefer-1000 parcels (~fsaverage3 cost) rather than the fsaverage5 surface"
    assert v.neuro["projection"]["name"] == "AtlasProjector", msg
    assert v.neuro["projection"]["atlas"] == "schaefer_2018"
    assert v.neuro["projection"]["atlas_kwargs"]["n_rois"] == 1000
    assert v.fmri_meta is not None
    assert v.fmri_meta.space == "MNI / schaefer_2018" and v.fmri_meta.n_vertices == 1000
    msg = "parcels have no native surface: the network breakdown defaults on"
    assert v.fmri_meta.network_atlas == "cabnp", msg


def test_select_fmri_projection_fs5_forces_surface() -> None:
    v = select(
        _fmri_events(["MNI152NLin2009cAsym"]), "Demo2025Fmri", fmri_projection="fs5"
    )
    assert v.neuro["projection"]["name"] == "SurfaceProjector"
    assert v.neuro["projection"]["mesh"] == "fsaverage5"
    assert v.fmri_meta is not None
    assert v.fmri_meta.space == "fsaverage5" and v.fmri_meta.n_vertices == 20484
    assert v.fmri_meta.network_atlas is None, "a surface keeps the breakdown opt-in"


def test_select_fmri_projection_schaefer_rejects_surface_source() -> None:
    with pytest.raises(RouteError, match="schaefer1000"):
        select(
            _fmri_events(["fsaverage5"]),
            "Demo2025Fmri",
            fmri_projection="schaefer1000",
        )


@pytest.mark.parametrize(
    "space, mesh, n_vertices",
    [
        ("fsaverage6", "fsaverage5", 20484),
        ("fsaverage4", "fsaverage4", 5124),
        ("fsaverage", "fsaverage5", 20484),  # fmriprep's 164k fsaverage7
    ],
)
def test_select_fmri_surface_source_mesh_capped(
    space: str, mesh: str, n_vertices: int
) -> None:
    v = select(_fmri_events([space]), "Demo2025Fmri")
    assert v.neuro["query"] == f"space == '{space}'"
    assert v.neuro["projection"]["name"] == "SurfaceProjector"
    msg = "its own mesh, capped at fsaverage5 to keep the first pass light"
    assert v.neuro["projection"]["mesh"] == mesh, msg
    assert v.fmri_meta is not None
    assert v.fmri_meta.space == mesh and v.fmri_meta.n_vertices == n_vertices


def test_select_fmri_mesh_registry_override_forces_mesh(monkeypatch) -> None:
    monkeypatch.setitem(_build._FMRI_MESH, "demo2025fmri", "fsaverage5")
    v = select(_fmri_events(["MNI152NLin2009cAsym"]), "Demo2025Fmri")
    assert v.neuro["projection"]["mesh"] == "fsaverage5"
    assert v.fmri_meta is not None
    assert v.fmri_meta.space == "fsaverage5" and v.fmri_meta.n_vertices == 20484


def test_select_fmri_native_frequency_when_homogeneous() -> None:
    cfg = select_data_config(_fmri_rate_events([0.5, 0.5]), "Demo2025Fmri")
    assert cfg["neuro"]["frequency"] == "native"


def test_select_fmri_heterogeneous_rate_emits_coarsest() -> None:
    cfg = select_data_config(_fmri_rate_events([1.6393, 0.625, 0.6716]), "Demo2025Fmri")
    assert cfg["neuro"]["frequency"] == 0.625, (
        "the coarsest rate: one time grid to stack subjects' scores, no upsampling"
    )


def test_select_data_config_explicit_fmri_frequency_wins() -> None:
    cfg = select_data_config(
        _fmri_rate_events([1.6393, 0.625]), "Demo2025Fmri", fmri_frequency=1.0
    )
    assert cfg["neuro"]["frequency"] == 1.0


def test_build_ieeg_leaves_extractor_default_picks() -> None:
    cfg = build_validation_data_config("Demo2025Ieeg", "ieeg", "categorical")
    assert cfg["neuro"]["name"] == "IeegExtractor"
    msg = "the ieeg_250hz preset's types (DBS-lead LFP included): studies type channels"
    assert cfg["neuro"]["picks"] == ["seeg", "ecog", "dbs"], msg
    default = nse.IeegExtractor.model_fields["picks"].default
    assert tuple(cfg["neuro"]["picks"]) == tuple(default)


def test_select_fmri_no_event_passes_through_to_fmri_metadata() -> None:
    v = select(_coded([], device="Fmri"), "Demo2025Fmri")
    assert v.neuro["name"] == "FmriExtractor"
    assert v.neuro["frequency"] == "native"
    assert "projection" not in v.neuro, "metadata-only: no surface projection"
    assert v.decoding is None and v.data_quality is True
    assert v.sensor_3d is None


def test_select_fnirs_grounds_sensor_haemodynamic_front_end() -> None:
    # haemodynamic as fMRI, but at discrete optodes rather than on a surface
    nirs = _events(
        [{"type": "Fnirs", "timeline": 0, "start": 0.0, "code": None}]
        + [{"type": "Image", "timeline": 0, "start": 1.0, "code": None}]
    )
    v = select(nirs, "Demo2025Fnirs")
    assert v.neuro["name"] == "FnirsExtractor"
    assert v.neuro["frequency"] == "native"
    assert v.neuro["filter"] == [0.01, 0.5]
    assert (v.start, v.stop) == (-2.0, 15.0), "a slow band over a wide window"
    assert v.sensor_3d is not None, "the 3D optode plot"
    msg = "no phase-locked evoked section, no fMRI surface meta"
    assert v.evoked is None and v.fmri_meta is None, msg


def test_classify_routes_fmri_to_fmri_device() -> None:
    image = _events(
        [{"type": "Fmri", "timeline": 0, "start": 0.0, "code": None}]
        + [{"type": "Image", "timeline": 0, "start": 1.0, "code": None}]
    )
    route = classify(image)
    assert route.device == "fmri"
    assert route.family == "embedding" and route.timing == "discrete"


def _subject_label_events(labels: list[str], event_type: str = "Fmri") -> pd.DataFrame:
    """One neural event per subject, with its ``diagnosis``."""
    return pd.DataFrame(
        [
            {
                "type": event_type,
                "timeline": f"tl{i}",
                "subject": f"Demo/sub{i:03d}",
                "start": 0.0,
                "duration": 100.0,
                "diagnosis": dx,
            }
            for i, dx in enumerate(labels)
        ]
    )


def test_classify_detects_subject_level_diagnosis_label() -> None:
    events = _subject_label_events(["schizophrenia", "healthy_control"] * 3)
    route = classify(events)
    assert route.device == "fmri"
    assert route.family == "categorical"
    assert route.label_field == "diagnosis"
    assert route.n_classes == 2
    assert route.stimulus_type == "Fmri", "no stimulus: the recording is the trigger"


def test_select_diagnosis_emits_connectivity_classification() -> None:
    events = _subject_label_events(["schizophrenia", "healthy_control"] * 3)
    v = select(events, "Demo2025Fmri")
    assert v.event_type == "Fmri"
    msg = "the diagnosis from the upper triangle of each subject's correlation matrix"
    assert v.connectivity is not None, msg
    assert v.connectivity.target_field == "diagnosis"
    assert v.connectivity.target_type == "categorical"
    assert v.connectivity.matrix_kind == "correlation"
    msg = "Schaefer parcels in the 7 Yeo networks, as the projection"
    assert v.connectivity.atlas == "schaefer_2018", msg
    assert v.connectivity.n_networks == 7, msg
    assert v.decoding is None, "no epoch-locked decoding head"
    assert v.neuro["name"] == "FmriExtractor"
    proj = v.neuro["projection"]
    msg = "Schaefer ROIs: a tractable node count, not fsaverage vertices"
    assert proj["name"] == "AtlasProjector", msg
    assert proj["atlas"] == "schaefer_2018"
    assert proj["atlas_kwargs"] == {"n_rois": 1000, "resolution_mm": 2}
    msg = "the fixed 2 mm atlas grid: a parcel count stable across subjects"
    assert proj["resampling_target"] == "labels", msg


def test_select_diagnosis_eeg_uses_sensor_connectivity() -> None:
    events = _subject_label_events(["adhd", "control"] * 3, event_type="Eeg")
    v = select(events, "Demo2025Eeg")
    assert v.connectivity is not None
    assert v.connectivity.target_field == "diagnosis"
    assert v.connectivity.target_type == "categorical"
    msg = "unset: covariance auto-selected for sensor-space features"
    assert v.connectivity.matrix_kind is None, msg
    assert "projection" not in v.neuro, "connectivity over all sensors, no ROIs"
    assert v.decoding is None
    msg = "filed under the prediction kind, not the Eeg recording type"
    assert _task_label(v) == "Classification", msg


def test_select_diagnosis_ieeg_passes_through_to_metadata() -> None:
    events = _subject_label_events(["adhd", "control"] * 3, event_type="Ieeg")
    v = select(events, "Demo2025Ieeg")
    msg = "iEEG montages differ across subjects: no shared connectivity nodes"
    assert v.connectivity is None, msg
    assert v.data_quality is True
    assert v.decoding is None
    assert _task_label(v) == "Other", "the modality is the row, never a column"


def test_select_single_diagnosis_class_passes_through_to_metadata() -> None:
    events = _subject_label_events(["healthy_control"] * 4)
    v = select(events, "Demo2025Fmri")
    assert v.decoding is None and v.data_quality is True


def test_select_diagnosis_emits_class_stratified_light_tier() -> None:
    # grouped by class, as in clinical cohorts
    events = _subject_label_events(["healthy_control"] * 4 + ["schizophrenia"] * 4)
    cfg = select_data_config(events, "Demo2025Fmri")
    light = cfg["tier"]["light"]["query"]
    assert light.startswith("subject in ["), "subject_index < 3 would be single-class"
    per_subject = events.groupby("subject")["diagnosis"].first().astype(str)
    controls = [s for s, d in per_subject.items() if d == "healthy_control"]
    patients = [s for s, d in per_subject.items() if d == "schizophrenia"]
    assert any(s in light for s in controls), "both classes must be picked"
    assert any(s in light for s in patients), "both classes must be picked"


def test_connectivity_skips_ambiguous_participant_labels() -> None:
    base = _subject_label_events(["control", "patient"] * 2 + ["rest"])
    repeats = base.iloc[[0, 0, 4]].assign(diagnosis=[None, "control", "task"])
    events = pd.concat([base, repeats])
    expected = base.iloc[:4].set_index("subject")["diagnosis"].to_dict()
    for rows in (events, events.iloc[::-1]):
        route = classify(rows)
        assert (route.label_field, route.n_classes) == ("diagnosis", 2)
        query, _ = _build._stratified_light_query(rows, "diagnosis", per_class=3)
        assert query is not None
        assert set(rows.query(query)["subject"]) == set(expected)
        validation = select(rows, "Demo2025Fmri")
        assert validation.connectivity is not None
        matrices = dict.fromkeys(base["subject"])
        assert connectivity_targets(validation.connectivity, matrices, rows) == expected


def _desc_events(rows: list[dict]) -> pd.DataFrame:
    """An events DataFrame with a ``description`` column."""
    return pd.DataFrame(
        rows, columns=["type", "timeline", "start", "code", "description"]
    )


def _described(
    labels: list[str], codes: list[int] | None = None, event_type: str = "Stimulus"
) -> pd.DataFrame:
    """An Eeg recording and one labelled event per label (codes default to i % 3)."""
    if codes is None:
        codes = [i % 3 for i in range(len(labels))]
    rows = [
        {"type": "Eeg", "timeline": 0, "start": 0.0, "code": None, "description": None}
    ]
    rows += [
        {
            "type": event_type,
            "timeline": 0,
            "start": float(i + 1),
            "code": c,
            "description": d,
        }
        for i, (c, d) in enumerate(zip(codes, labels))
    ]
    return _desc_events(rows)


def test_router_description_route_fields() -> None:
    v = build_validation("Demo2025Eeg", "eeg", "description")
    msg = "DescriptionToWord copies the free-text label onto a Word SpacyEmbedding reads"
    assert v.event_type == "Word", msg
    assert v.events_transforms == [
        {
            "name": "DescriptionToWord",
            "trigger_event": "Stimulus",
            "description_field": "description",
        },
        {"name": "DropDuplicateOnsets", "event_type": "Word"},
    ], "co-located synthetic Words must not collide at the Segmenter"
    assert v.extractor["name"] == "SpacyEmbedding"
    assert v.model["estimator"]["name"] == "RidgeCV"
    assert v.scoring["name"] == "corr"
    assert v.decoding is not None and v.encoding is None, "decode-only"
    assert v.evoked is not None and v.sensor_3d is not None, "fast device steps"
    assert (v.start, v.stop) == (-0.2, 1.0)
    assert _task_label(v) == "Description", "its own report column, not Word"


def test_router_description_alias_and_action_trigger() -> None:
    assert (
        build_validation("D", "eeg", "desc").events_transforms
        == build_validation("D", "eeg", "description").events_transforms
    )
    v = build_validation("D", "eeg", "description", trigger_event="Action")
    assert v.events_transforms is not None
    assert v.events_transforms[0]["trigger_event"] == "Action"


def test_router_fmri_description_is_event_related_encoding() -> None:
    # the ~300-d embedding of each trial's label onto surface BOLD (HRF window)
    v = build_validation("Bom2025Large", "fmri", "description", trigger_event="Action")
    assert v.neuro["name"] == "FmriExtractor"
    assert v.events_transforms is not None
    assert v.events_transforms[0]["name"] == "DescriptionToWord"
    assert v.events_transforms[0]["trigger_event"] == "Action"
    assert v.extractor["name"] == "SpacyEmbedding"
    msg = "encode-only, unlike the fast-device decode"
    assert v.encoding is not None and v.decoding is None, msg
    assert v.fmri_meta is not None
    assert (v.start, v.stop) == (0.0, 12.0)
    assert v.neuro["offset"] == 0.0
    assert _task_label(v) == "Description"


def test_router_fnirs_description_is_sensor_haemodynamic_decode() -> None:
    v = build_validation(
        "Luke2021Analysis", "fnirs", "description", trigger_event="Stimulus"
    )
    assert v.neuro["name"] == "FnirsExtractor"
    assert v.neuro["filter"] == [0.01, 0.5]
    assert v.extractor["name"] == "SpacyEmbedding"
    assert v.decoding is not None and v.encoding is None, "decode-only"
    assert v.evoked is None and v.sensor_3d is not None
    assert (v.start, v.stop) == (-2.0, 15.0)
    assert _task_label(v) == "Description"


def test_router_fast_frontend_matches_pr_preprocessing() -> None:
    v = build_validation("Demo2025Eeg", "eeg", "description")
    n = v.neuro
    msg = "every electrophysiology task shares the eeg_100hz preset"
    assert n["frequency"] == 100.0, msg
    assert n["filter"] == [0.1, 40.0], msg
    assert n["scaler"] == "RobustScaler"
    assert n["clamp"] == 5.0, "a +/-5 outlier clamp"
    assert n["baseline"] == [0.0, 0.2], "the pre-onset part of a [-0.2, ...] window"
    img = build_validation("Demo2025Eeg", "eeg", "image")
    assert img.neuro["filter"] == [0.1, 40.0], "a uniform band"
    msg = "a shorter [-0.1, ...] window shrinks the baseline to match"
    assert img.neuro["baseline"] == [0.0, 0.1], msg


def test_router_ieeg_frontend_uses_per_device_toml() -> None:
    v = build_validation("Demo2025Ieeg", "ieeg", "image")  # a [-0.1, 1.0] window
    n = v.neuro
    assert n["name"] == "IeegExtractor"
    assert n["frequency"] == 250.0, "the ieeg_250hz preset, from ieeg.toml"
    assert v.decoding is not None and v.decoding.time_decimation == 25
    assert n["clamp"] == 5.0
    msg = "ieeg.toml's fixed baseline, whatever the window"
    assert n["baseline"] == [0.0, 0.2], msg
    eeg = build_validation("Demo2025Eeg", "eeg", "image").neuro
    assert eeg["baseline"] == [0.0, 0.1], "EEG keeps the window-derived slice"
    ecog = build_validation("D", "ecog", "image").neuro
    assert ecog["baseline"] == [0.0, 0.2], "device aliases: the same iEEG front-end"


def test_router_fnirs_frontend_has_clamp_and_wide_baseline() -> None:
    v = build_validation(
        "Luke2021Analysis", "fnirs", "description", trigger_event="Stimulus"
    )
    n = v.neuro
    assert n["frequency"] == "native"
    assert n["filter"] == [0.01, 0.5]
    assert n["clamp"] == 5.0
    assert n["baseline"] == [0.0, 2.0], "the pre-onset slice of the (-2, 15) window"


def test_router_fmri_frontend_has_no_clamp_or_baseline() -> None:
    n = build_validation("Demo2025Fmri", "fmri", "image").neuro
    assert n["frequency"] == "native"
    assert "clamp" not in n and "baseline" not in n, "projection-only"


def test_select_routes_stimulus_description_to_description_family() -> None:
    events = _described(["happy", "fear", "sad", "happy", "fear", "sad"])
    v = select(events, "Liu2022Comparing")
    msg = "embedding the label wins over classifying the code"
    assert v.event_type == "Word", msg
    assert v.extractor["name"] == "SpacyEmbedding"
    assert v.events_transforms is not None
    assert v.events_transforms[0]["trigger_event"] == "Stimulus"
    assert v.decoding is not None and v.encoding is None
    assert _task_label(v) == "Description"


def test_select_routes_action_description_to_motor_trigger() -> None:
    labels = ["left hand", "right hand", "feet", "left hand", "right hand", "rest"]
    v = select(_described(labels, event_type="Action"), "Kueper2024Eeg")
    assert v.extractor["name"] == "SpacyEmbedding"
    assert v.events_transforms is not None
    assert v.events_transforms[0]["trigger_event"] == "Action"


def test_classify_description_requires_semantic_variance() -> None:
    codes = [0, 0, 1, 1, 0, 1]
    numeric = _described([str(c) for c in codes], codes)
    msg = "stringified codes carry no semantic variance"
    assert classify(numeric).family == "categorical", msg
    constant = _described(["face"] * 6, [0, 1, 0, 1, 0, 1])
    assert classify(constant).family != "description", "a constant label: no contrast"


def test_classify_binary_labels_stay_categorical() -> None:
    codes = [0, 0, 1, 1, 0, 1]  # not alternating: a real 2-class contrast
    events = _described(["target" if c == 0 else "non-target" for c in codes], codes)
    msg = (
        "a two-point SpacyEmbedding target has no semantic geometry: P300 or 2-class "
        "motor imagery decode the code (_MIN_DESCRIPTION_CLASSES = 3)"
    )
    assert classify(events).family == "categorical", msg
    v = select(events, "Cattan2019Dataset")
    assert v.extractor["name"] == "LabelEncoder"
    assert v.model["estimator"]["name"] == "RidgeClassifierCV"
    assert v.events_transforms == [
        {"name": "FilterCategoricalEvents", "event_type": "Stimulus"},
        {"name": "DropDuplicateOnsets", "event_type": "Stimulus"},
    ], "code classification filters ignored markers, not semantic descriptions"
    labels = ["left hand", "right hand", "feet", "left hand", "right hand", "feet"]
    msg = "a third label tips the same trigger over"
    assert classify(_described(labels)).family == "description", msg


def test_classify_word_events_win_over_description() -> None:
    rows = [
        {"type": "Eeg", "timeline": 0, "start": 0.0, "code": None, "description": None},
        {"type": "Word", "timeline": 0, "start": 1.0, "code": None, "description": None},
        {
            "type": "Stimulus",
            "timeline": 0,
            "start": 2.0,
            "code": 1,
            "description": "happy",
        },
        {
            "type": "Stimulus",
            "timeline": 0,
            "start": 3.0,
            "code": 2,
            "description": "sad",
        },
    ]
    route = classify(_desc_events(rows))
    msg = "Word events take precedence over a described Stimulus"
    assert route.family == "embedding" and route.stimulus_type == "Word", msg


def test_router_video_route_is_static_clip_embedding_decode() -> None:
    v = build_validation("Liu2024Eeg2video", "eeg", "video")
    assert v.event_type == "Video"
    assert v.events_transforms == [
        {
            "name": "ChunkEvents",
            "event_type_to_chunk": "Video",
            "max_duration": 2.0,
            "min_duration": 1.0,
            "tiling": "max",
        },
        {"name": "DropDuplicateOnsets", "event_type": "Video"},
    ], "movies chunked into ~2 s clips (as neuro_benchmarks) before embedding"
    msg = "a native clip embedding snapped to the onset"
    assert v.extractor["name"] == "ToStatic", msg
    inner = v.extractor["extractor"]
    msg = "ToStatic needs a single-aggregation inner extractor"
    assert inner["name"] == "HuggingFaceVideo" and inner["aggregation"] == "single", msg
    assert v.model["estimator"]["name"] == "RidgeCV"
    assert v.decoding is not None and v.encoding is not None
    assert v.evoked is not None and v.sensor_3d is not None
    msg = "inside one 2 s clip: a single target never sees two clip embeddings"
    assert (v.start, v.stop) == (0.0, 1.9), msg
    assert _task_label(v) == "Video"
    movie = build_validation("D", "eeg", "movie")
    assert movie.extractor["name"] == "ToStatic", "movie and clip are aliases"


def test_router_video_fmri_uses_surface_front_end() -> None:
    v = build_validation("VanEssen2012HumanMovie", "fmri", "video")
    assert v.neuro["name"] == "FmriExtractor"
    assert v.extractor["name"] == "ToStatic"
    assert v.fmri_meta is not None
    assert (v.start, v.stop) == (0.0, 12.0)
    assert v.neuro["offset"] == 0.0
    assert v.evoked is None and v.sensor_3d is None


def _video_chunk(v: "StudyValidation") -> dict:
    """Return the ChunkEvents events-transform from a routed video config."""
    chunks = [t for t in (v.events_transforms or []) if t["name"] == "ChunkEvents"]
    assert len(chunks) == 1
    return chunks[0]


def test_router_video_chunk_is_device_aware_hemodynamic() -> None:
    for study, device in (("VanEssen2012HumanMovie", "fmri"), ("Demo2025Fnirs", "fnirs")):
        chunk = _video_chunk(build_validation(study, device, "video"))
        msg = "the device TOML's chunk durations: video.toml's 2/1 s miss slow BOLD"
        assert chunk["max_duration"] == 60.0, msg
        assert chunk["min_duration"] == 30.0
        assert chunk["tiling"] == "max"


def test_select_routes_video_from_events() -> None:
    video = _events(
        [{"type": "Eeg", "timeline": 0, "start": 0.0, "code": None}]
        + [
            {"type": "Video", "timeline": 0, "start": t, "code": None}
            for t in (1.0, 2.0, 3.0)
        ]
    )
    v = select(video, "Liu2024Eeg2video")
    assert v.event_type == "Video"
    assert v.extractor["name"] == "ToStatic"
    assert v.extractor["extractor"]["name"] == "HuggingFaceVideo"


def test_router_sentence_route_is_multilingual_sentence_embedding() -> None:
    v = build_validation("Demo2025Eeg", "eeg", "sentence")
    assert v.event_type == "Sentence"
    assert v.extractor["name"] == "HuggingFaceSentence"
    assert v.extractor["event_types"] == "Sentence"
    assert v.extractor["model_name"] == "google-bert/bert-base-multilingual-cased"
    assert "contextualized" not in v.extractor
    assert v.decoding is not None and v.encoding is not None
    assert v.events_transforms == [
        {"name": "FilterReadingEvents"},
        {"name": "DropDuplicateOnsets", "event_type": "Sentence"},
        {
            "name": "KeepUsableReadingSubjects",
            "device": "eeg",
            "event_type": "Sentence",
            "min_targets": 5,
        },
    ]


def test_select_routes_text_events_to_sentence_embedding() -> None:
    # e.g. displayed reading lines
    rows = [{"type": "Eeg", "timeline": 0, "start": 0.0, "code": None}]
    rows += [
        {"type": "Text", "timeline": 0, "start": float(t), "code": None}
        for t in range(1, 7)
    ]
    route = classify(_events(rows))
    assert route.family == "embedding" and route.stimulus_type == "Text"
    v = select(_events(rows), "Mou2024ChineseEeg")
    assert v.event_type == "Sentence"
    assert v.extractor["name"] == "HuggingFaceSentence"
    assert v.events_transforms is not None
    assert v.events_transforms[0] == {"name": "FilterReadingEvents"}
    assert v.events_transforms[1] == {
        "name": "QueryEvents",
        "query": "type != 'Sentence'",
    }
    assert v.events_transforms[2] == {
        "name": "CreateColumn",
        "column": "type",
        "query_row": "type == 'Text'",
        "query_value": "Sentence",
        "on_column_exists": "ignore",
    }
    assert v.events_transforms[-2] == {
        "name": "DropDuplicateOnsets",
        "event_type": "Sentence",
    }
    assert v.events_transforms[-1]["name"] == "KeepUsableReadingSubjects"
    assert _task_label(v) == "Sentence"


def test_text_retype_transform_resolves_and_runs() -> None:
    v = build_validation("Demo2025Eeg", "eeg", "sentence", event_type="Text")
    assert v.events_transforms is not None
    step = ns.Step.model_validate(dict(v.events_transforms[2]))
    events = pd.DataFrame(
        {
            "type": ["Text", "Text", "Word"],
            "start": [1.0, 2.0, 3.0],
            "duration": [1.0, 1.0, 0.3],
            "timeline": ["t0"] * 3,
            "text": ["the cat sat", "on the mat", "dog"],
        }
    )
    assert step._run(events)["type"].tolist() == ["Sentence", "Sentence", "Word"]


def test_router_text_task_retypes_text_events() -> None:
    v = build_validation("Demo2025Eeg", "eeg", "text")
    assert v.event_type == "Sentence"
    assert v.events_transforms is not None
    assert v.events_transforms[2]["query_row"] == "type == 'Text'"


def test_classify_audio_wins_over_sentence() -> None:
    rows = [{"type": "Eeg", "timeline": 0, "start": 0.0, "code": None}]
    rows += [{"type": "Audio", "timeline": 0, "start": 0.0, "code": None}]
    rows += [
        {"type": "Sentence", "timeline": 0, "start": float(t), "code": None}
        for t in (1.0, 5.0)
    ]
    msg = "continuous Audio outranks Sentence annotations"
    assert classify(_events(rows)).stimulus_type == "Audio", msg


def test_classify_video_wins_over_description_bearing_stimulus() -> None:
    # movie watching (Shirazi2024HbnVideo) also has described Stimulus markers
    rows = [
        {"type": "Eeg", "timeline": 0, "start": 0.0, "code": None, "description": None},
        {"type": "Video", "timeline": 0, "start": 1.0, "code": None, "description": None},
        {"type": "Video", "timeline": 0, "start": 3.0, "code": None, "description": None},
    ]
    for i, d in enumerate(["happy", "fear", "sad"]):
        rows.append(
            {
                "type": "Stimulus",
                "timeline": 0,
                "start": 5.0 + i,
                "code": i,
                "description": d,
            }
        )
    route = classify(_desc_events(rows))
    msg = "the naturalistic Video is the grounded target"
    assert route.family == "embedding" and route.stimulus_type == "Video", msg


def test_select_caps_n_splits_to_segment_count() -> None:
    four = _events(
        [{"type": "Eeg", "timeline": 0, "start": 0.0, "code": None}]
        + [
            {"type": "Video", "timeline": 0, "start": float(i), "code": None}
            for i in range(4)
        ]
    )
    msg = "4 clips per subject cannot support the default 5 folds"
    assert select(four, "VanEssen2012HumanMovie").cv["n_splits"] == 4, msg

    plenty = _events(
        [{"type": "Eeg", "timeline": 0, "start": 0.0, "code": None}]
        + [
            {"type": "Video", "timeline": 0, "start": float(i), "code": None}
            for i in range(20)
        ]
    )
    assert select(plenty, "Liu2024Eeg2video").cv["n_splits"] == 5


def _split_events(split_values: list[str], column: str = "split") -> pd.DataFrame:
    """Movie events carrying *split_values* (one per clip) under *column*."""
    rows: list[dict[str, tp.Any]] = [
        {"type": "Eeg", "timeline": 0, "start": 0.0, "code": None, column: "train"}
    ]
    for i, value in enumerate(split_values):
        rows.append(
            {
                "type": "Video",
                "timeline": 0,
                "start": float(i),
                "code": None,
                column: value,
            }
        )
    # not _events(): that helper pins the column list and would drop *column*.
    return pd.DataFrame(rows, columns=["type", "timeline", "start", "code", column])


def test_select_uses_dataset_split_over_kfold() -> None:
    events = _split_events(["train", "train", "test", "test"])
    cv = select(events, "Huth2012Continuous").cv
    assert cv == {"name": "PresetSplit", "split_column": "split"}, (
        "shuffled folds scatter adjacent (or repeated) trials across train and "
        "test: leakage_suspect scores"
    )


def _subject_split_events(assignments: dict[str, list[str | None]]) -> pd.DataFrame:
    """Movie events for ``{subject: split_values}``, one clip per value."""
    rows: list[dict[str, tp.Any]] = []
    for timeline, (subject, values) in enumerate(assignments.items()):
        for i, value in enumerate(values):
            rows.append(
                {
                    "type": "Video",
                    "timeline": timeline,
                    "start": float(i),
                    "code": None,
                    "subject": subject,
                    "split": value,
                }
            )
        rows.append(
            {
                "type": "Eeg",
                "timeline": timeline,
                "start": 0.0,
                "code": None,
                "subject": subject,
                "split": values[0],
            }
        )
    return pd.DataFrame(rows)


def test_build_rejects_folds_alongside_a_preset_split() -> None:
    with pytest.raises(ValueError, match="meaningless alongside split_column"):
        build_validation_data_config(
            "Huth2012Continuous",
            "fmri",
            "video",
            n_splits=5,
            split_column="split",
        )


def test_select_keeps_kfold_for_subject_level_splits() -> None:
    events = _subject_split_events({"S01": ["train"] * 3, "S02": ["test"] * 3})
    cv = select(events, "Brown2012Adhd200").cv
    assert cv["name"] == "Cv", "cv.build runs per subject: a global check passes"


def test_select_uses_preset_split_when_every_subject_has_both() -> None:
    events = _subject_split_events(
        {"S01": ["train", "train", "test"], "S02": ["train", "test", "test"]}
    )
    cv = select(events, "Huth2012Continuous").cv
    assert cv == {"name": "PresetSplit", "split_column": "split"}


def test_select_trains_on_val_when_the_study_ships_one() -> None:
    # Mantegna2026Libribrain100's broad cohort only ships val and test sessions
    events = _subject_split_events(
        {"S00": ["train", "val", "test"], "S01": ["val", "val", "test"]}
    )
    cv = select(events, "Mantegna2026Libribrain100").cv
    assert cv == {
        "name": "PresetSplit",
        "split_column": "split",
        "train_labels": ["train", "val"],
    }, "val joins training: a val/test-only subject still scores"


def test_select_keeps_kfold_for_val_without_test() -> None:
    events = _subject_split_events({"S01": ["train", "val", "val"]})
    assert select(events, "Mantegna2026Libribrain100").cv["name"] == "Cv"


def test_select_keeps_kfold_when_a_subject_has_no_labels() -> None:
    events = _subject_split_events({"S01": ["train", "test"], "S02": [None, None]})
    cv = select(events, "Brown2012Adhd200").cv
    assert cv["name"] == "Cv", "an unlabelled subject is incomplete, not absent"


def test_select_ignores_labels_outside_the_trigger_rows() -> None:
    events = pd.DataFrame(
        [
            {
                "type": "Video",
                "timeline": 0,
                "start": float(i),
                "code": None,
                "subject": "S01",
                "split": "test",
            }
            for i in range(3)
        ]
        + [
            {
                "type": "Eeg",
                "timeline": 0,
                "start": 0.0,
                "code": None,
                "subject": "S01",
                "split": "train",
            }
        ]
    )
    msg = "only the triggers reach PresetSplit: the train recording row does not count"
    assert select(events, "Liu2024Eeg2video").cv["name"] == "Cv", msg


def _recording_split_events(
    trigger_values: list[str], with_recording: set[str]
) -> pd.DataFrame:
    """One clip per timeline; only clips split into *with_recording* ship fMRI."""
    rows: list[dict[str, tp.Any]] = []
    for i, value in enumerate(trigger_values):
        rows.append(
            {"type": "Video", "timeline": i, "start": 0.0, "code": None, "split": value}
        )
        if value in with_recording:
            rows.append(
                {
                    "type": "Fmri",
                    "timeline": i,
                    "start": 0.0,
                    "code": None,
                    "split": value,
                }
            )
    return pd.DataFrame(rows)


def test_select_keeps_kfold_when_the_test_side_has_no_recording() -> None:
    # Gifford2025AlgonautsBold's competition season is test, with no fMRI released
    events = _recording_split_events(["train", "train", "test", "test"], {"train"})
    cv = select(events, "Huth2012Continuous").cv
    assert cv["name"] == "Cv", "the loader drops unrecorded segments: train only"


def test_select_caps_folds_to_the_recorded_segments() -> None:
    events = _recording_split_events(["train", "train", "test", "test"], {"train"})
    cv = select(events, "Huth2012Continuous").cv
    assert cv["n_splits"] == 2, "4 folds over the 2 recorded segments: sklearn raises"


def test_select_uses_preset_split_when_the_recording_covers_both_sides() -> None:
    events = _recording_split_events(
        ["train", "train", "test", "test"], {"train", "test"}
    )
    cv = select(events, "Huth2012Continuous").cv
    assert cv == {"name": "PresetSplit", "split_column": "split"}


@pytest.mark.parametrize(
    "split_values",
    [
        ["train", "train", "hold-out"],  # Ozdogan2025Libribrain
        ["train", "train", "eval"],  # tuh_eeg
        ["train", "train", "train"],  # Grootswagers2022Human
    ],
)
def test_select_keeps_kfold_without_a_usable_split(split_values: list[str]) -> None:
    cv = select(_split_events(split_values), "Liu2024Eeg2video").cv
    assert cv["name"] == "Cv", "PresetSplit raises without both train and test"


def test_select_ignores_the_bids_file_split_entity() -> None:
    events = _split_events(["train", "test"], column="file_split")
    cv = select(events, "Liu2024Eeg2video").cv
    assert cv["name"] == "Cv", "file_split is the BIDS file-level entity"


def test_select_data_config_round_trips_through_select() -> None:
    image = _events(
        [{"type": "Eeg", "timeline": 0, "start": 0.0, "code": None}]
        + [{"type": "Image", "timeline": 0, "start": t, "code": None} for t in (1.0, 2.0)]
    )
    data_config = select_data_config(image, "Demo2025Eeg")
    assert data_config["study_name"] == "Demo2025Eeg"
    body = {k: v for k, v in data_config.items() if k != "study_name"}
    assert StudyValidation.model_validate(body) == select(image, "Demo2025Eeg")
    toml_text = to_validation_toml("Demo2025Eeg", "eeg", "image")
    assert toml_text.startswith(GENERATED_MARKER.splitlines()[0])
    assert tomllib.loads(toml_text) == build_validation_data_config(
        "Demo2025Eeg", "eeg", "image"
    )


def test_defaults_loader_exposes_curated_devices_and_events() -> None:
    for device in defaults.CANONICAL_DEVICES:
        spec = defaults.neural(device)
        assert spec["extractor"].endswith("Extractor")
        assert spec["frontend"] in {"fast", "surface", "fnirs"}
    for event in defaults.CANONICAL_EVENTS:
        spec = defaults.event(event)
        assert spec["family"] in {"embedding", "categorical", "description"}


def test_defaults_loader_device_aliases_resolve() -> None:
    assert defaults.neural("ecog")["extractor"] == "IeegExtractor"
    assert defaults.neural("seeg")["extractor"] == "IeegExtractor"
    assert defaults.neural("bold")["extractor"] == "FmriExtractor"
    assert defaults.neural("nirs")["extractor"] == "FnirsExtractor"


def test_defaults_loader_rejects_unknown_device_and_event() -> None:
    with pytest.raises(RouteError):
        defaults.neural("spikes")
    with pytest.raises(RouteError):
        defaults.event("telepathy")


def test_defaults_loader_returns_defensive_copies() -> None:
    first = defaults.infra()
    first["mem_gb"] = -1
    assert defaults.infra()["mem_gb"] != -1
    tiers = defaults.tiers()
    tiers["default_tier"] = "mutated"
    assert defaults.tiers()["default_tier"] != "mutated"


def test_defaults_resolve_mesh_curated_options() -> None:
    assert defaults.resolve_mesh("fsaverage3") == ("fsaverage3", 1284)
    assert defaults.resolve_mesh("fsaverage5") == ("fsaverage5", 20484)
    assert defaults.resolve_mesh("fsaverage7") == ("fsaverage7", 327684)
    with pytest.raises(RouteError):
        defaults.resolve_mesh("fsaverage99")


def test_defaults_validate_extractor_name_uses_neuralset_registry() -> None:
    defaults.validate_extractor_name("HuggingFaceImage")
    with pytest.raises(RouteError):
        defaults.validate_extractor_name("TotallyMadeUpExtractor")


def test_defaults_compute_matches_router_infra_and_tiers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("NEURALREPORT_DEFAULT_SLURM_PARTITION", raising=False)
    data_config = build_validation_data_config("Demo2025Eeg", "eeg", "image")
    infra = defaults.infra()
    tier = data_config["tier"]
    assert tier["full"]["infra"]["cluster"] == infra["cluster"]
    assert tier["full"]["infra"]["mem_gb"] == infra["mem_gb"]
    msg = "placement is resolved per job at build time"
    assert "slurm_partition" not in infra, msg
    assert "slurm_partition" not in tier["full"]["infra"], msg
    assert data_config["default_tier"] == defaults.tiers()["default_tier"]
    n = int(defaults.tiers()["light_n_subjects"])
    assert tier["light"]["query"] == f"subject_index < {n}"


def test_router_mesh_selection_switches_vertex_count() -> None:
    v = build_validation("Demo2025Fmri", "fmri", "image", mesh="fsaverage5")
    assert v.neuro["projection"]["mesh"] == "fsaverage5"
    assert v.fmri_meta is not None
    assert v.fmri_meta.space == "fsaverage5" and v.fmri_meta.n_vertices == 20484


def test_router_unknown_mesh_raises() -> None:
    with pytest.raises(RouteError):
        build_validation_data_config("Demo2025Fmri", "fmri", "image", mesh="bogus")


def test_router_embedding_override_sets_model_name() -> None:
    v = build_validation("Demo2025Eeg", "eeg", "image", embedding="facebook/dinov2-base")
    assert v.extractor["name"] == "HuggingFaceImage"
    assert v.extractor["model_name"] == "facebook/dinov2-base"


def test_router_embedding_override_targets_video_inner_extractor() -> None:
    v = build_validation(
        "Demo2025Eeg", "eeg", "video", embedding="MCG-NJU/videomae-large"
    )
    assert v.extractor["name"] == "ToStatic"
    assert v.extractor["extractor"]["model_name"] == "MCG-NJU/videomae-large"


def test_router_embedding_override_dict_can_swap_extractor() -> None:
    v = build_validation(
        "Demo2025Eeg",
        "eeg",
        "image",
        embedding={"name": "HuggingFaceImage", "model_name": "facebook/dinov2-large"},
    )
    assert v.extractor["model_name"] == "facebook/dinov2-large"


def test_router_embedding_override_rejects_unregistered_name() -> None:
    with pytest.raises(RouteError):
        build_validation_data_config(
            "Demo2025Eeg", "eeg", "image", embedding={"name": "NotARealExtractor"}
        )


def test_select_data_config_threads_mesh_and_speech_encoding() -> None:
    audio_events = _events(
        [{"type": "Eeg", "timeline": 0, "start": 0.0, "code": None}]
        + [{"type": "Audio", "timeline": 0, "start": t, "code": None} for t in (1.0, 2.0)]
    )
    data_config = select_data_config(audio_events, "Demo2025Eeg", speech_encoding="trf")
    assert data_config["encoding"]["method"] == "trf"


@pytest.mark.parametrize(
    "device, task, window",
    [
        ("fmri", "audio", (0.0, 12.0)),
        ("fnirs", "audio", (-2.0, 15.0)),
        ("eeg", "speech", (-0.2, 0.5)),  # speech: the heard-audio alias
    ],
)
def test_router_trf_window_is_the_device_window(
    device: str, task: str, window: tuple[float, float]
) -> None:
    study = f"Demo2025{device.title()}"
    v = build_validation(study, device, task, speech_encoding="trf")
    assert v.encoding is not None and v.encoding.method == "trf"
    msg = "the device TOML's window, else audio.toml's fast-device one"
    assert (v.encoding.tmin, v.encoding.tmax) == window, msg


def test_explicit_frequency_and_bandpass_override_the_preset() -> None:
    v = build_validation(
        "Demo2025Eeg", "eeg", "description", frequency=50.0, bandpass=(0.5, 20.0)
    )
    assert v.neuro["frequency"] == 50.0
    assert v.neuro["filter"] == [0.5, 20.0]
    assert v.neuro["notch_filter"] == [50.0, 60.0]  # the rest stays the preset's
    assert v.neuro["scaler"] == "RobustScaler"

    unfiltered = build_validation("Demo2025Eeg", "eeg", "description", bandpass=None)
    assert "filter" not in unfiltered.neuro
    assert unfiltered.neuro["frequency"] == 100.0

    default = build_validation("Demo2025Eeg", "eeg", "description")
    assert (default.neuro["frequency"], default.neuro["filter"]) == (100.0, [0.1, 40.0])

    meta = _build._metadata_only_validation("meg", frequency=200.0, bandpass=(1.0, 80.0))
    assert (meta.neuro["frequency"], meta.neuro["filter"]) == (200.0, [1.0, 80.0])


def test_low_explicit_rate_keeps_decimation_at_least_one() -> None:
    v = build_validation("Demo2025Eeg", "eeg", "image", frequency=5.0)
    msg = "a rate below the analysis rate scales decimation down, not to 0"
    assert v.decoding is not None and v.decoding.time_decimation == 1, msg


def _multitype_eeg_events() -> pd.DataFrame:
    """An Eeg recording, Video events, and a binary Action contrast."""
    rows: list[dict] = [{"type": "Eeg", "timeline": 0, "start": 0.0, "code": None}]
    rows += [
        {"type": "Video", "timeline": 0, "start": t, "code": None}
        for t in (1.0, 2.0, 3.0)
    ]
    # alternation 0.6 < 0.9: a real 2-class contrast
    for i, c in enumerate([0, 0, 1, 1, 0, 1]):
        rows.append({"type": "Action", "timeline": 0, "start": float(i + 1), "code": c})
    return _events(rows)


def test_classify_all_routes_every_present_type() -> None:
    events = _multitype_eeg_events()
    assert classify(events).stimulus_type == "Video", "classify picks by precedence"
    routes = classify_all(events)
    by_type = {r.stimulus_type: r for r in routes}
    assert set(by_type) == {"Video", "Action"}
    assert by_type["Video"].family == "embedding"
    assert by_type["Action"].family == "categorical"
    assert by_type["Action"].n_classes == 2
    msg = "the order of _ROUTABLE_EVENT_TYPES"
    assert [r.stimulus_type for r in routes] == ["Video", "Action"], msg


def test_multitype_routing_of_a_single_type_is_flat() -> None:
    image = _events(
        [{"type": "Meg", "timeline": 0, "start": 0.0, "code": None}]
        + [{"type": "Image", "timeline": 0, "start": t, "code": None} for t in (1.0, 2.0)]
    )
    assert classify_all(image) == [classify(image)]
    config = select_all_data_config(image, "Demo2025Meg")
    assert "tasks" not in config
    assert config == select_data_config(image, "Demo2025Meg")


def test_classify_all_skips_degenerate_categorical() -> None:
    rows: list[dict] = [{"type": "Eeg", "timeline": 0, "start": 0.0, "code": None}]
    rows += [
        {"type": "Video", "timeline": 0, "start": t, "code": None} for t in (1.0, 2.0)
    ]
    for i, c in enumerate([0, 1, 0, 1, 0, 1]):
        rows.append({"type": "Stimulus", "timeline": 0, "start": float(i + 1), "code": c})
    routes = classify_all(_events(rows))
    msg = "a strictly alternating Stimulus (event roles) is no task"
    assert [r.stimulus_type for r in routes] == ["Video"], msg


def test_classify_all_raises_on_unsupported_modality() -> None:
    rows = [{"type": "Spikes", "timeline": 0, "start": 0.0, "code": None}]
    with pytest.raises(RouteError):
        classify_all(_events(rows))


def test_select_all_data_config_builds_one_task_per_type() -> None:
    config = select_all_data_config(_multitype_eeg_events(), "Demo2025Eeg")
    assert config["study_name"] == "Demo2025Eeg"
    assert config["sensor_3d"] == {}, "the non-TaskConfig device blocks are hoisted"
    msg = "the [neuro] front-end and the analysis head live per task"
    assert "neuro" not in config, msg
    assert "extractor" not in config and "decoding" not in config
    assert "event_type" not in config

    tasks = config["tasks"]
    assert set(tasks) == {"video", "action"}

    video = tasks["video"]
    assert video["event_type"] == "Video"
    assert video["neuro"]["name"] == "EegExtractor"
    assert video["extractor"]["name"] == "ToStatic"
    assert "decoding" in video
    msg = "ChunkEvents travels with its task"
    assert any(t["name"] == "ChunkEvents" for t in video["events_transforms"]), msg

    action = tasks["action"]
    assert action["event_type"] == "Action"
    assert action["neuro"]["name"] == "EegExtractor"
    assert action["extractor"]["name"] == "LabelEncoder"
    assert action["extractor"]["event_types"] == "Action"
    assert action["model"]["estimator"]["name"] == "RidgeClassifierCV"
    assert action["decoding"]["chance_level"] == 0.5
    msg = "the GPU-bound Video task makes the shared tier request a GPU"
    assert config["tier"]["light"]["infra"]["gpus_per_node"] == 1, msg
    assert config["tier"]["full"]["infra"]["gpus_per_node"] == 1, msg
    msg = "each CPU-bound neuro front-end opts out of the shared GPU"
    assert video["neuro"]["infra"]["gpus_per_node"] == 0, msg
    assert action["neuro"]["infra"]["gpus_per_node"] == 0, msg
    assert tomllib.loads(_dumps_toml(config)) == config


def test_select_all_validates_and_merges_per_task() -> None:
    validation = select_all(_multitype_eeg_events(), "Demo2025Eeg")
    assert validation.tasks is not None
    assert set(validation.tasks) == {"video", "action"}

    action = _merge_task_config(validation, validation.tasks["action"])
    assert action.event_type == "Action"
    assert action.extractor["name"] == "LabelEncoder"
    assert action.neuro["name"] == "EegExtractor", "the task's own front-end"
    assert action.tasks is None, "merged into a flat single-task config"
