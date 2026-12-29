# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
import tomllib
import types
import typing as tp
from pathlib import Path

import exca
import pytest
from helpers import DISCOVERED

import neuralset as ns
from neuralreport import (
    StudyValidation,
    _analysis,
    _placement,
    _timeline_cache,
    builders,
    config,
    report,
)
from neuralreport._analysis.models import _resolve_device
from neuralreport._placement import _memory_bounded_workers as _real_memory_bound
from neuralreport.cache_urls import cache_entry_path, resolve_cache_url
from neuralreport.figures import ReportFigures
from neuralset.extractors.hf import HuggingFaceMixin

# The per-timeline body only picks a dispatcher; every cache invariant below has
# to hold whichever one is configured, so the coherence tests run against both.
TIMELINE_BACKENDS = ("Cached", "ProcessPool")


def _set_timeline_backend(study_config: dict, backend: str) -> dict:
    """Swap the per-timeline backend in place, dropping keys it doesn't accept."""
    infra = dict(study_config["timelines"]["infra"])
    infra["backend"] = backend
    if backend == "Cached":
        infra.pop("max_jobs", None)  # pool-only field; Cached forbids extras
    study_config["timelines"]["infra"] = infra
    return study_config


def test_build_sliding_window(tmp_path: Path) -> None:
    v = DISCOVERED["Test2023Meg"]
    assert v.decoding is not None, "Test2023Meg must have a [decoding] section"
    chain = builders._build_sliding_window(
        "Test2023Meg", v, step_cfg=v.decoding, mode="decod", study_folder=tmp_path
    )
    assert isinstance(chain, ns.Chain)
    scatter = chain[-1]
    assert isinstance(scatter, _analysis.ScatterDataset)
    assert scatter.over == "subject"
    assert isinstance(scatter.body, _analysis.Analysis)
    assert isinstance(scatter.body.estimator, _analysis.SlidingWindow)

    encod = builders._build_sliding_window(
        "Test2023Meg", v, step_cfg=v.decoding, mode="encod", study_folder=tmp_path
    )
    decod_segmenter = chain[1]
    encod_segmenter = encod[1]
    assert isinstance(decod_segmenter, ns.Segmenter)
    assert isinstance(encod_segmenter, ns.Segmenter)
    decod_x = decod_segmenter.extractors["x"]
    encod_y = encod_segmenter.extractors["y"]
    msg = "decod puts the neuro stream on x, encod on y"
    assert type(decod_x).__name__ == type(encod_y).__name__, msg


@pytest.mark.parametrize("backend", TIMELINE_BACKENDS)
def test_study_config_does_not_cache_its_own_gathered_output(
    tmp_path: Path, backend: str
) -> None:
    cache = tmp_path / ".cache"
    study_config, _ = builders._build_study_config(
        "Test2023Meg", tmp_path / "study", cache, None, None
    )
    _set_timeline_backend(study_config, backend)
    study_instance = ns.Study.model_validate(study_config)
    assert study_instance.infra is None, (
        "a hit on an outer all-timelines cache would skip dispatching to "
        "study.timelines: a successful run must mean every timeline is cached"
    )
    assert study_instance.timelines.infra is not None
    assert study_instance.timelines.infra.folder == cache

    study_instance.run()
    assert not study_instance.lookup().cached(), "no aggregate entry to hit"


def test_study_config_defaults_to_a_capped_timeline_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _timelines_infra() -> dict:
        study_config, _ = builders._build_study_config(
            "Test2023Meg", tmp_path / "study", tmp_path / ".cache", None, None
        )
        return study_config["timelines"]["infra"]

    monkeypatch.setattr(_placement, "_available_cpus", lambda: 256)
    infra = _timelines_infra()
    assert infra["backend"] == "ProcessPool"
    assert infra["max_jobs"] == _placement._DEFAULT_TIMELINE_WORKERS

    monkeypatch.setattr(_placement, "_available_cpus", lambda: 4)
    msg = "capped by the allocation: a 4-CPU job does not get 32 parsing workers"
    assert _timelines_infra()["max_jobs"] == 4, msg
    monkeypatch.setattr(_placement, "_available_cpus", lambda: 1)
    assert _timelines_infra()["max_jobs"] == 1, "never 0, which exca rejects"


def test_available_cpus_follows_affinity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2}, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 128)
    monkeypatch.setattr(_placement, "_cpu_quota", lambda: None)
    msg = "affinity, not the host's CPU count: that is what a cgroup limits"
    assert _placement._available_cpus() == 3, msg
    monkeypatch.setattr(_placement, "_cpu_quota", lambda: 2)  # e.g. a k8s quota
    assert _placement._available_cpus() == 2


def test_timeline_backend_is_excluded_from_every_cache_id(tmp_path: Path) -> None:
    v = DISCOVERED["Test2023Meg"]
    cache = tmp_path / ".cache"
    original = builders._build_study_config

    def _ids_for(backend: str, **extra: object) -> tuple[Path, Path, str]:
        assert v.decoding is not None, "Test2023Meg must have a [decoding] section"

        def patched(*args: object, **kwargs: object) -> tuple[dict, dict | None]:
            study_config, infra = original(*args, **kwargs)  # type: ignore[arg-type]
            folder = study_config["timelines"]["infra"]["folder"]
            study_config["timelines"]["infra"] = {
                "backend": backend,
                "folder": folder,
                **extra,
            }
            return study_config, infra

        builders._build_study_config = patched  # type: ignore[assignment]
        try:
            chain = builders._build_sliding_window(
                "Test2023Meg",
                v,
                step_cfg=v.decoding,
                mode="decod",
                study_folder=tmp_path / "study",
                cache_dir=cache,
            )
        finally:
            builders._build_study_config = original  # type: ignore[assignment]
        # The per-timeline folder has no public accessor; _timelines_lookup is
        # the one shim for it (see "exca API surface" in docs/architecture.md).
        assert isinstance(chain[0], ns.Study)
        timelines = _timeline_cache.lookup(chain[0])[2]
        return (
            timelines.paths.step_folder,
            chain.lookup().paths.step_folder,
            exca.ConfDict.from_model(chain, uid=True, exclude_defaults=True).to_uid(),
        )

    inline = _ids_for("Cached")
    msg = (
        "Backend._exclude_from_cls_uid drops the whole infra: switching the "
        "dispatcher must not invalidate or strand a cached entry"
    )
    assert _ids_for("ProcessPool", max_jobs=8) == inline, msg
    assert _ids_for("Slurm", partition="test-cpu") == inline, msg


def test_events_url_map_and_figure_uid_survive_a_pool_run_study(
    tmp_path: Path,
) -> None:
    # the pool backend returns a lazy source holding the worker pool
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    cache = out_dir / ".cache"
    v = DISCOVERED["Test2023Meg"]

    study_config, _ = builders._build_study_config(
        "Test2023Meg", tmp_path / "study", cache, None, None
    )
    assert study_config["timelines"]["infra"]["backend"] == "ProcessPool"
    study_instance = ns.Study.model_validate(study_config)
    events = study_instance.run()

    url_map = _timeline_cache.events_url_map(
        study_instance, report_dir=out_dir, served_root=out_dir
    )
    msg = "every selected timeline resolves to a parquet under the served root"
    assert set(url_map) == set(events["timeline"].unique()), msg
    for url in url_map.values():
        assert url.startswith(".cache/")
        parquet = resolve_cache_url(url, out_dir, out_dir)
        assert parquet is not None and parquet.is_file()

    figures = ReportFigures(
        validation=v,
        fmri=report._is_fmri(v),
        mesh=report._fmri_mesh(v),
        enc_metric=report._resolve_metric(v.encoding, v),
        study=ns.Study.model_validate(study_config),
        decoding=None,
        encoding=None,
        neuro_extractor=None,
    )
    msg = "exca derives the figure uid from a deep copy"
    assert figures.model_copy(deep=True) is not None, msg


@pytest.mark.parametrize("backend", TIMELINE_BACKENDS)
def test_missing_per_timeline_entry_self_heals_without_recomputing_the_rest(
    tmp_path: Path, backend: str
) -> None:
    cache = tmp_path / ".cache"
    study_config, _ = builders._build_study_config(
        "Test2023Meg", tmp_path / "study", cache, None, None
    )
    _set_timeline_backend(study_config, backend)
    study_instance = ns.Study.model_validate(study_config)
    study_instance.run()

    cd = _timeline_cache.lookup(study_instance)[2].cache_dict
    all_keys = set(cd.keys())
    assert len(all_keys) == 3, "Test2023Meg's timelines"

    dropped_key = next(iter(all_keys))
    with cd.write():
        del cd[dropped_key]  # e.g. left by a prior restrictive-query run
    kept_paths = {k: cache_entry_path(cd, k) for k in all_keys - {dropped_key}}
    kept_mtimes = {k: p.stat().st_mtime for k, p in kept_paths.items()}

    ns.Study.model_validate(study_config).run()  # what the next run builds

    cd_after = _timeline_cache.lookup(study_instance)[2].cache_dict
    assert set(cd_after.keys()) == all_keys, "backfilled by the next run"
    for k, p in kept_paths.items():
        assert p.stat().st_mtime == kept_mtimes[k], (
            "kept timelines must not be recomputed"
        )


def test_build_sliding_window_classification(tmp_path: Path) -> None:
    v = StudyValidation(
        event_type="Action",
        start=-0.5,
        stop=4.0,
        neuro={"name": "EegExtractor", "frequency": 100, "filter": [8.0, 30.0]},
        extractor={
            "name": "LabelEncoder",
            "event_field": "description",
            "aggregation": "trigger",
        },
        model={"estimator": {"name": "RidgeClassifierCV"}},
        cv={"name": "Cv", "n_splits": 5, "shuffle": True},
        scoring={"name": "BalancedAccuracy", "metric_name": "Balanced accuracy"},
        decoding=config.DecodingConfig(chance_level=0.5),
    )
    assert v.decoding is not None
    chain = builders._build_sliding_window(
        "Test2023Meg", v, step_cfg=v.decoding, mode="decod", study_folder=tmp_path
    )
    assert isinstance(chain, ns.Chain)
    scatter = chain[-1]
    assert isinstance(scatter, _analysis.ScatterDataset)
    assert isinstance(scatter.body, _analysis.Analysis)
    estimator = scatter.body.estimator
    assert isinstance(estimator, _analysis.SlidingWindow)
    assert estimator.model.estimator.name == "RidgeClassifierCV"
    assert estimator.scoring.name == "BalancedAccuracy"


def _word_validation(**fields: tp.Any) -> StudyValidation:
    """An EEG word-onset regression, with *fields* on top."""
    base: dict[str, tp.Any] = dict(
        event_type="Word",
        neuro={"name": "EegExtractor", "frequency": 100},
        extractor={
            "name": "EventField",
            "event_types": "Word",
            "event_field": "start",
            "aggregation": "trigger",
        },
        model={"estimator": {"name": "RidgeCV"}},
        cv={"name": "Cv", "n_splits": 5, "shuffle": True},
    )
    return StudyValidation(**{**base, **fields})


def test_cohort_independent_enables_branch_sharing(tmp_path: Path) -> None:
    indep = _word_validation(decoding=config.DecodingConfig())
    assert indep.decoding is not None
    assert builders._is_cohort_independent(indep, indep.decoding) is True
    chain = builders._build_sliding_window(
        "Test2023Meg", indep, step_cfg=indep.decoding, mode="decod", study_folder=tmp_path
    )
    scatter = chain[-1]
    assert isinstance(scatter, _analysis.ScatterDataset)
    assert scatter.inherit_upstream_branch_excludes is True, (
        "no pooling: a subject scored under tier.light's query is reused by tier.full"
    )
    # LabelEncoder builds its label -> index map over the pooled cohort
    dep = indep.model_copy(
        update={
            "extractor": {
                "name": "LabelEncoder",
                "event_field": "description",
                "aggregation": "trigger",
            },
            "model": {"estimator": {"name": "RidgeClassifierCV"}},
            "scoring": {"name": "BalancedAccuracy"},
        }
    )
    assert dep.decoding is not None
    assert builders._is_cohort_independent(dep, dep.decoding) is False
    dep_chain = builders._build_sliding_window(
        "Test2023Meg", dep, step_cfg=dep.decoding, mode="decod", study_folder=tmp_path
    )
    assert isinstance(dep_chain[-1], _analysis.ScatterDataset)
    assert dep_chain[-1].inherit_upstream_branch_excludes is False
    split = indep.model_copy(update={"events_transforms": [{"name": "SklearnSplit"}]})
    assert split.decoding is not None
    msg = "a global train/test split pools the cohort too"
    assert builders._is_cohort_independent(split, split.decoding) is False, msg


def test_encoding_channel_order_unique_disables_branch_sharing(tmp_path: Path) -> None:
    v = _word_validation(
        scoring={"name": "corr", "metric_name": "Pearson r"},
        encoding=config.EncodingConfig(),
    )
    assert v.encoding is not None
    assert builders._is_cohort_independent(v, v.encoding, mode="encod") is False, (
        "channel_order='unique' maps channels on a stateful attribute: a subject's "
        "width depends on its dispatch (Grootswagers2022Human's 63 vs 127 channels), "
        "and in encoding that is the scored dim axis"
    )
    msg = "in decoding, neuro is the model input, not the scored axis"
    assert builders._is_cohort_independent(v, v.encoding, mode="decod") is True, msg

    chain = builders._build_sliding_window(
        "Test2023Meg", v, step_cfg=v.encoding, mode="encod", study_folder=tmp_path
    )
    scatter = chain[-1]
    assert isinstance(scatter, _analysis.ScatterDataset)
    assert scatter.inherit_upstream_branch_excludes is False, (
        "a query change (e.g. dropping the outlier montage) must bust stale caches"
    )
    per_recording = v.model_copy(
        update={
            "neuro": {
                "name": "EegExtractor",
                "frequency": 100,
                "channel_order": "per_recording",
            }
        }
    )
    assert per_recording.encoding is not None
    assert (
        builders._is_cohort_independent(
            per_recording, per_recording.encoding, mode="encod"
        )
        is True
    ), "channel_order='per_recording' pools nothing"


def test_auto_padded_fmri_encoding_is_cohort_dependent() -> None:
    v = _word_validation(
        neuro={"name": "FmriExtractor", "frequency": "native", "padding": "auto"},
        scoring={"name": "corr", "metric_name": "Pearson r"},
        encoding=config.EncodingConfig(),
    )
    assert v.encoding is not None
    msg = "padding='auto' pads to the largest selected subject"
    assert builders._is_cohort_independent(v, v.encoding, mode="encod") is False, msg
    assert builders._is_cohort_independent(v, v.encoding, mode="decod") is True
    unpadded = v.model_copy(
        update={"neuro": {"name": "FmriExtractor", "frequency": "native"}}
    )
    assert builders._is_cohort_independent(unpadded, v.encoding, mode="encod") is True


def test_config_toml_records_the_scoring_package_version() -> None:
    section = report._build_validation_config_html(StudyValidation(), "Demo2025")
    msg = "neuralreport owns the scoring code: its version is the provenance"
    assert "<strong>neuralreport</strong>" in section, msg
    assert "<strong>neuralset</strong>" in section


def test_config_toml_infra_note() -> None:
    v = StudyValidation(infra={"cluster": "slurm", "slurm_partition": "test-cpu"})
    toml_str = report._config_to_toml(v, "Demo2025")
    lines = toml_str.splitlines()
    infra_idx = lines.index("[infra]")
    for offset, note_line in enumerate(report._INFRA_NOTE, start=1):
        comment_line = lines[infra_idx + offset]
        msg = "[infra] is flagged environment-specific by TOML comments in its table"
        assert comment_line.lstrip().startswith("#"), msg
        assert note_line in comment_line
    section = report._build_validation_config_html(v, "Demo2025")
    assert "NOTE:" in section
    assert 'class="tok-comment"' in section, "a highlighted comment in the report"


def test_make_analysis_infra_fans_out_for_slurm_route() -> None:
    result = _placement._make_analysis_infra(
        {
            "cluster": "slurm",
            "slurm_partition": "test-cpu",
            "slurm_constraint": "volta32gb",
            "gpus_per_node": 1,
            "timeout_min": 120,
            "cpus_per_task": 10,
            "mem_gb": 64,
            "folder": "/some/cache",
            "mode": "cached",
        },
        wants_gpu=True,
    )
    assert result["backend"] == "Slurm"
    assert result["folder"] == "/some/cache"
    assert result["mode"] == "cached"
    msg = "the report spells these slurm_*, the chains Slurm backend does not"
    assert result["partition"] == "test-cpu", msg
    assert result["constraint"] == "volta32gb", msg
    assert "slurm_partition" not in result, msg
    assert "slurm_constraint" not in result, msg
    assert result["gpus_per_node"] == 1, "scoring gets the resources the route asked"
    assert result["timeout_min"] == 120
    assert result["cpus_per_task"] == 10
    assert result["mem_gb"] == 64


def test_forced_fanout_scores_with_everything_upstream_cached() -> None:
    forced = {"cluster": "slurm", "mode": "force", "folder": "/some/cache"}
    scoring = builders.forced_fanout_scoring_infra(forced)
    assert scoring is not None
    msg = (
        "the extractors and study inherit it: workers re-run Prepare, and a forced "
        "extractor would redo the driver's work"
    )
    assert scoring["mode"] == "cached", msg
    analysis = _placement._make_analysis_infra(scoring)
    assert analysis["mode"] == "force", "a forced fan-out still re-scores"
    assert _placement._scatter_cache_infra(analysis, run_mode="force")["mode"] == "force"

    extractor: dict[str, tp.Any] = {"name": "WordLength", "infra": {"mode": "force"}}
    _placement._inject_infra(extractor, scoring)
    msg = "an extractor's own force must not survive into the workers"
    assert extractor["infra"]["mode"] == "cached", msg
    extractor = {"name": "WordLength", "infra": {"mode": "force"}}
    _placement._inject_infra(extractor, {"mode": "cached", "folder": "/some/cache"})
    msg = "outside the fan-out, an extractor's own settings win"
    assert extractor["infra"]["mode"] == "force", msg
    inline = builders.forced_fanout_scoring_infra({**forced, "cluster": None})
    assert inline is None, "nothing to split inline"
    unforced = builders.forced_fanout_scoring_infra({**forced, "mode": "cached"})
    assert unforced is None, "nothing to split when the run is not forced"
    assert builders.forced_fanout_scoring_infra(None) is None


def test_an_extractor_forced_in_its_own_config_also_splits(tmp_path: Path) -> None:
    v = DISCOVERED["Test2023Meg"]
    forced_neuro = v.model_copy(update={"neuro": {**v.neuro, "infra": {"mode": "force"}}})
    infra = {"cluster": "slurm", "folder": str(tmp_path)}

    def chain(validation: StudyValidation) -> ns.Chain:
        return builders._build_decoding(
            "Test2023Meg", validation, study_folder=tmp_path, cache_dir=tmp_path
        )

    scoring = builders.forced_fanout_scoring_infra(infra, chain(forced_neuro))
    msg = "else every worker redoes the forced extractor over the whole dataset"
    assert scoring is not None, msg
    assert scoring["mode"] == "cached"
    msg = "the analysis keeps the run's own mode: not re-scored"
    assert _placement._make_analysis_infra(scoring)["mode"] == "cached", msg

    assert builders.forced_fanout_scoring_infra(infra, chain(v)) is None
    assert (
        builders.forced_fanout_scoring_infra(
            {**infra, "cluster": None}, chain(forced_neuro)
        )
        is None
    )


def test_cpu_only_scoring_does_not_reserve_a_gpu() -> None:
    infra = {
        "cluster": "slurm",
        "gpus_per_node": 1,
        "cpus_per_task": 10,
        "folder": "/some/cache",
    }
    msg = "the extractor's GPU request would queue every subject for a GPU"
    assert "gpus_per_node" not in _placement._make_analysis_infra(infra), msg
    msg = "only the GPU is conditional"
    assert _placement._make_analysis_infra(infra)["cpus_per_task"] == 10, msg
    assert _placement._make_analysis_infra(infra, wants_gpu=True)["gpus_per_node"] == 1


def test_estimator_wants_gpu_follows_the_estimator_device() -> None:
    assert not builders._estimator_wants_gpu(_analysis.SlidingWindow())
    assert not builders._estimator_wants_gpu(
        _analysis.Trf(tmin=0.0, tmax=0.5, device="cpu")
    )
    assert builders._estimator_wants_gpu(_analysis.Trf(tmin=0.0, tmax=0.5, device="cuda"))


@pytest.fixture
def site_slurm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A site with separate CPU and GPU partitions and QOS."""
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_PARTITION", "cpu")
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_QOS", "cpu_qos")
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_GPU_PARTITION", "gpu")
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_GPU_QOS", "gpu_qos")
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_ACCOUNT", "acct")


def test_site_slurm_defaults_split_cpu_and_gpu(site_slurm_env: None) -> None:
    assert _placement.site_slurm_defaults(gpu=False) == {
        "slurm_partition": "cpu",
        "slurm_qos": "cpu_qos",
        "slurm_account": "acct",
    }
    assert _placement.site_slurm_defaults(gpu=True) == {
        "slurm_partition": "gpu",
        "slurm_qos": "gpu_qos",
        "slurm_account": "acct",
    }


def test_site_slurm_defaults_gpu_falls_back_to_cpu_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_PARTITION", "shared")
    msg = "a single-partition site: GPU jobs reuse the CPU variables"
    assert _placement.site_slurm_defaults(gpu=True) == {"slurm_partition": "shared"}, msg
    monkeypatch.delenv("NEURALREPORT_DEFAULT_SLURM_PARTITION")
    assert _placement.site_slurm_defaults(gpu=True) == {}


def test_make_analysis_infra_site_placement(site_slurm_env: None) -> None:
    infra = {"cluster": "slurm", "gpus_per_node": 1}
    cpu = _placement._make_analysis_infra(infra)  # estimator does not want the GPU
    placement = (cpu["partition"], cpu["qos"], cpu["account"])
    msg = "CPU-only scoring lands on the CPU placement, even under a GPU route"
    assert placement == ("cpu", "cpu_qos", "acct"), msg
    gpu = _placement._make_analysis_infra(infra, wants_gpu=True)
    assert (gpu["partition"], gpu["qos"], gpu["account"]) == ("gpu", "gpu_qos", "acct")
    assert (
        _placement._make_analysis_infra({"cluster": "slurm"}, wants_gpu=True)["partition"]
        == "cpu"
    ), "wants_gpu without a GPU request is a CPU job"
    result = _placement._make_analysis_infra(
        {
            "cluster": "slurm",
            "slurm_partition": "p",
            "slurm_qos": "q",
            "slurm_account": "a",
        }
    )
    msg = "an explicit placement beats the site's"
    assert (result["partition"], result["qos"], result["account"]) == ("p", "q", "a"), msg
    result = _placement._make_analysis_infra({"cluster": "local", "folder": "/c"})
    assert not {"partition", "qos", "account"} & set(result)


def test_inject_infra_resolves_site_placement_per_extractor(site_slurm_env: None) -> None:
    route_infra = {"cluster": "slurm", "gpus_per_node": 1}
    gpu_extractor: dict[str, tp.Any] = {}
    _placement._inject_infra(gpu_extractor, route_infra)
    assert gpu_extractor["infra"]["slurm_partition"] == "gpu"
    assert gpu_extractor["infra"]["slurm_qos"] == "gpu_qos"
    neuro: dict[str, tp.Any] = {"infra": {"gpus_per_node": 0}}
    _placement._inject_infra(neuro, route_infra)
    msg = "an extractor that opted out of the route's GPU: the CPU placement"
    assert neuro["infra"]["slurm_partition"] == "cpu", msg
    assert neuro["infra"]["slurm_qos"] == "cpu_qos", msg
    assert neuro["infra"]["slurm_account"] == "acct"
    pinned: dict[str, tp.Any] = {}
    _placement._inject_infra(
        pinned, {**route_infra, "slurm_partition": "p", "slurm_qos": "q"}
    )
    assert (pinned["infra"]["slurm_partition"], pinned["infra"]["slurm_qos"]) == (
        "p",
        "q",
    ), "an explicit run-wide value wins over the site default"


def test_inject_infra_uses_extractor_default_gpu_request(site_slurm_env: None) -> None:
    route_infra = {"cluster": "slurm"}  # no run-wide GPU request
    hf: dict[str, tp.Any] = {"name": "HuggingFaceImage"}  # class default: 1 GPU
    _placement._inject_infra(hf, route_infra)
    assert (hf["infra"]["slurm_partition"], hf["infra"]["slurm_qos"]) == (
        "gpu",
        "gpu_qos",
    ), "exca applies the class-default gpus_per_node only after validation"
    opted_out: dict[str, tp.Any] = {
        "name": "HuggingFaceImage",
        "infra": {"gpus_per_node": 0},
    }
    _placement._inject_infra(opted_out, route_infra)
    assert opted_out["infra"]["slurm_partition"] == "cpu"
    cpu_only: dict[str, tp.Any] = {"name": "WordFrequency"}  # no default GPU
    _placement._inject_infra(cpu_only, route_infra)
    assert cpu_only["infra"]["slurm_partition"] == "cpu"


def test_empty_placement_counts_as_unset(site_slurm_env: None) -> None:
    # empty values count as unset, for extractors and analyses alike
    infra = {"cluster": "slurm", "slurm_partition": "", "slurm_qos": None}
    extractor: dict[str, tp.Any] = {}
    _placement._inject_infra(extractor, infra)
    assert (extractor["infra"]["slurm_partition"], extractor["infra"]["slurm_qos"]) == (
        "cpu",
        "cpu_qos",
    )
    analysis = _placement._make_analysis_infra(infra)
    assert (analysis["partition"], analysis["qos"]) == ("cpu", "cpu_qos")


def test_resolve_slurm_placement_precedence(site_slurm_env: None) -> None:
    # GPU-only run value > run-wide value > site default; GPU-only skips CPU jobs
    infra = {"slurm_qos": "q", "slurm_gpu_qos": "gq", "slurm_gpu_partition": "gp"}
    assert _placement.resolve_slurm_placement(infra, gpu=False) == {
        "slurm_partition": "cpu",
        "slurm_qos": "q",
        "slurm_account": "acct",
    }
    assert _placement.resolve_slurm_placement(infra, gpu=True) == {
        "slurm_partition": "gp",
        "slurm_qos": "gq",
        "slurm_account": "acct",
    }
    assert _placement.resolve_slurm_placement(None, gpu=True)["slurm_partition"] == "gpu"


def test_gpu_only_placement_applies_to_gpu_jobs_only(site_slurm_env: None) -> None:
    route = {"cluster": "slurm", "gpus_per_node": 1, "slurm_gpu_qos": "gq"}
    gpu_extractor: dict[str, tp.Any] = {}
    _placement._inject_infra(gpu_extractor, route)
    assert (
        gpu_extractor["infra"]["slurm_partition"],
        gpu_extractor["infra"]["slurm_qos"],
    ) == (
        "gpu",
        "gq",
    )
    assert "slurm_gpu_qos" not in gpu_extractor["infra"], "never reaches exca"
    neuro: dict[str, tp.Any] = {"infra": {"gpus_per_node": 0}}
    _placement._inject_infra(neuro, route)
    assert (neuro["infra"]["slurm_partition"], neuro["infra"]["slurm_qos"]) == (
        "cpu",
        "cpu_qos",
    ), "--slurm-gpu-* leave CPU jobs' placement alone"
    pinned: dict[str, tp.Any] = {"infra": {"slurm_qos": "own"}}
    _placement._inject_infra(pinned, route)
    assert pinned["infra"]["slurm_qos"] == "own", "the extractor's own value wins"
    assert _placement._make_analysis_infra(route, wants_gpu=True)["qos"] == "gq"
    assert _placement._make_analysis_infra(route)["qos"] == "cpu_qos"


def test_make_analysis_infra_resolves_reachable_auto_to_slurm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_placement, "_slurm_reachable", lambda: True)
    result = _placement._make_analysis_infra(
        {
            "cluster": "auto",
            "slurm_partition": "test-cpu",
            "slurm_constraint": "volta32gb",
            "cpus_per_task": 10,
            "folder": "/some/cache",
        }
    )
    assert result["backend"] == "Slurm"
    assert result["partition"] == "test-cpu"
    assert result["constraint"] == "volta32gb"
    assert result["cpus_per_task"] == 10


def test_make_analysis_infra_rejects_an_unknown_cluster() -> None:
    # silently inline would mean hours of serial scoring
    with pytest.raises(ValueError, match="unknown infra cluster 'slrum'"):
        _placement._make_analysis_infra({"cluster": "slrum", "folder": "/some/cache"})


@pytest.mark.parametrize("cluster", sorted(_placement._CLUSTER_TO_BACKEND, key=str))
def test_every_cluster_builds_a_real_exca_backend(
    cluster: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # handed to the real consumer: a name exca lacks, or a field the backend rejects
    # (pools take no timeout_min), fails here, not just a table matching itself
    monkeypatch.setattr(_placement, "_slurm_reachable", lambda: True)  # auto -> Slurm
    infra: tp.Any = _placement._make_analysis_infra(
        {
            "cluster": cluster,
            "slurm_partition": "test-cpu",
            "slurm_constraint": "volta32gb",
            "timeout_min": 240,
            "cpus_per_task": 10,
            "folder": "/some/cache",
        }
    )
    backend = _analysis.Analysis(estimator=_analysis.Mapper(), infra=infra).infra
    resolved = _placement._resolve_cluster(cluster)  # reachable auto -> slurm
    assert type(backend).__name__ == _placement._CLUSTER_TO_BACKEND[resolved]


def test_scatter_keeps_a_cache_only_backend_on_a_slurm_route() -> None:
    analysis = _placement._make_analysis_infra(
        {
            "cluster": "slurm",
            "slurm_partition": "test-cpu",
            "timeout_min": 240,
            "gpus_per_node": 1,
            "folder": "/some/cache",
            "mode": "cached",
        }
    )
    assert analysis["backend"] == "Slurm", "the body fans out"
    scatter = _placement._scatter_cache_infra(analysis, run_mode="cached")
    assert scatter == {"backend": "Cached", "folder": "/some/cache", "mode": "cached"}, (
        "a submitit scatter waits out the walltime it shares with its children: "
        "SLURM cancels it before they return"
    )


def test_make_analysis_infra_stays_inline_without_a_cluster() -> None:
    assert _placement._make_analysis_infra(None) == {}
    result = _placement._make_analysis_infra(
        {"folder": "/some/cache", "gpus_per_node": 1}
    )
    msg = "no cluster: persisted to disk, but no jobs"
    assert result == {"backend": "Cached", "folder": "/some/cache"}, msg


def test_inject_infra_propagates_gpus_and_constraint() -> None:
    extractor: dict[str, tp.Any] = {"name": "Wav2VecBert"}
    _placement._inject_infra(
        extractor,
        {
            "cluster": "slurm",
            "slurm_constraint": "volta32gb",
            "gpus_per_node": 1,
        },
    )
    assert extractor["infra"]["slurm_constraint"] == "volta32gb"
    assert extractor["infra"]["gpus_per_node"] == 1


def test_inject_infra_passes_only_map_infra_modes() -> None:
    for mode in ("cached", "force", "read-only"):
        extractor: dict[str, tp.Any] = {"name": "Wav2VecBert"}
        _placement._inject_infra(extractor, {"mode": mode})
        assert extractor["infra"]["mode"] == mode
    extractor = {"name": "Wav2VecBert"}
    _placement._inject_infra(extractor, {"cluster": "slurm", "mode": "retry"})
    assert "mode" not in extractor["infra"], (
        "a Backend-only mode raises deep inside Segmenter construction; skipped, "
        "not substituted: MapInfra.mode already defaults to cached"
    )
    assert extractor["infra"]["cluster"] == "slurm"


def test_inject_infra_resolves_extractors_through_the_registry() -> None:
    slurm_infra = {
        "cluster": "slurm",
        "slurm_partition": "test-cpu",
        "timeout_min": 480,
        "mem_gb": 128,
        "cpus_per_task": 10,
    }
    extractor: dict[str, tp.Any] = {"name": "ToStatic"}
    _placement._inject_infra(extractor, slurm_infra)
    assert "infra" not in extractor, (
        "ToStatic has no infra and is not re-exported by neuralset.extractors: "
        "getattr misses it, then extra_forbidden on a decode Segmenter's y side"
    )
    for name in ("FmriExtractor", "EegExtractor", "SpacyEmbedding"):
        extractor = {"name": name}
        _placement._inject_infra(extractor, slurm_infra)
        assert extractor["infra"]["cluster"] == "slurm", name


def test_inject_infra_reaches_nested_extractor_of_infra_less_wrapper() -> None:
    slurm_infra = {
        "cluster": "slurm",
        "slurm_partition": "test-cpu",
        "gpus_per_node": 1,
        "folder": "/tmp/cache",
    }
    nested: dict[str, tp.Any] = {"name": "HuggingFaceVideo"}
    extractor: dict[str, tp.Any] = {"name": "ToStatic", "extractor": nested}
    _placement._inject_infra(extractor, slurm_infra)

    assert "infra" not in extractor
    assert extractor["extractor"]["infra"]["cluster"] == "slurm", (
        "the wrapped HuggingFaceVideo decodes the frames: skipped, it ran on the "
        "submitting host (a shared login node) while the rest went to SLURM"
    )
    assert extractor["extractor"]["infra"]["gpus_per_node"] == 1
    assert "infra" not in nested, "the shared StudyValidation's dict is copied first"


def test_inject_infra_reaches_sequences_of_sub_extractors() -> None:
    for container in (list, tuple):
        extractor: dict[str, tp.Any] = {
            "name": "AggregatedExtractor",
            "extractors": container(  # type: ignore[call-arg]
                [{"name": "HuggingFaceVideo"}, {"name": "HuggingFaceImage"}]
            ),
        }
        _placement._inject_infra(extractor, {"cluster": "slurm"})
        assert isinstance(extractor["extractors"], container)
        assert [e["infra"]["cluster"] for e in extractor["extractors"]] == [
            "slurm",
            "slurm",
        ]


def test_inject_infra_skips_non_extractor_subconfigs() -> None:
    extractor: dict[str, tp.Any] = {
        "name": "ToStatic",
        "extractor": {"name": "HuggingFaceVideo", "hf_config": {"name": "videomae"}},
    }
    _placement._inject_infra(extractor, {"cluster": "slurm"})
    msg = "only registered extractors are recursed into"
    assert "infra" not in extractor["extractor"]["hf_config"], msg


@HuggingFaceMixin.no_snapshot_download()
def test_build_decoding_fmri_video_no_infra_on_y_target(tmp_path: Path) -> None:
    # A routed fMRI decode chain under a SLURM tier.
    slurm_infra: dict[str, tp.Any] = {
        "cluster": "slurm",
        "slurm_partition": "test-cpu",
        "timeout_min": 480,
        "mem_gb": 128,
        "cpus_per_task": 10,
        "folder": str(tmp_path),
    }
    validation = StudyValidation(
        event_type="Video",
        start=0.0,
        stop=12.0,
        neuro={
            "name": "FmriExtractor",
            "from_space": "auto",
            "projection": {"name": "SurfaceProjector", "mesh": "fsaverage3"},
        },
        extractor={
            "name": "ToStatic",
            "extractor": {
                "name": "HuggingFaceVideo",
                "model_name": "MCG-NJU/videomae-base",
                "num_frames": 16,
                "frequency": 2.0,
                "context": {"duration": 0.5, "overlap": 0.0},
                "aggregation": "single",
            },
        },
        model={"estimator": {"name": "RidgeCV", "y_scaler": "StandardScaler"}},
        cv={"name": "Cv", "n_splits": 5, "shuffle": True},
        scoring={"name": "corr"},
        decoding=config.DecodingConfig(time_decimation=2),
        encoding=config.EncodingConfig(),
    )

    decod = builders._build_decoding(
        "Test2023Meg",
        validation,
        study_folder=tmp_path,
        infra=dict(slurm_infra),
    )
    seg = decod[1]
    assert isinstance(seg, ns.Segmenter)
    msg = "infra on the ToStatic target raises extra_forbidden in ns.Segmenter"
    assert "infra" not in seg.extractors["y"].model_dump(), msg
    assert isinstance(seg.extractors["x"], ns.extractors.FmriExtractor)
    assert seg.extractors["x"].infra.cluster == "slurm"

    encod = builders._build_encoding(
        "Test2023Meg",
        validation,
        study_folder=tmp_path,
        infra=dict(slurm_infra),
    )
    seg_e = encod[1]
    assert isinstance(seg_e, ns.Segmenter)
    assert "infra" not in seg_e.extractors["x"].model_dump()
    assert isinstance(seg_e.extractors["y"], ns.extractors.FmriExtractor)
    assert seg_e.extractors["y"].infra.cluster == "slurm", "neuro keeps it on y"


@HuggingFaceMixin.no_snapshot_download()
def test_events_transforms_inserted_after_study() -> None:
    validation = StudyValidation(
        event_type="Audio",
        neuro={"name": "MegExtractor", "frequency": 100.0},
        extractor={"name": "Wav2VecBert", "aggregation": "mean"},
        model={"estimator": {"name": "RidgeCV", "y_scaler": "StandardScaler"}},
        cv={"name": "Cv", "n_splits": 2},
        scoring={"name": "corr", "metric_name": "Pearson r"},
        events_transforms=[
            {"name": "ChunkEvents", "event_type_to_chunk": "Audio", "max_duration": 20.0}
        ],
        encoding=config.EncodingConfig(method="stepwise_mapper"),
    )
    chain = builders._build_encoding(
        "Test2023Meg", validation, study_folder=Path("/tmp/x")
    )
    names = [type(s).__name__ for s in chain.steps]
    assert names[:3] == ["Test2023Meg", "ChunkEvents", "Segmenter"]
    assert isinstance(chain[1], ns.events.transforms.ChunkEvents)
    assert chain[1].event_type_to_chunk == "Audio"
    assert chain[1].max_duration == 20.0


def test_encoding_exclude_query_restricts_only_encoding(tmp_path: Path) -> None:
    # the escape hatch for subjects on another montage, which break encoding's
    # per-channel gather()
    validation = _word_validation(
        scoring={"name": "corr", "metric_name": "Pearson r"},
        decoding=config.DecodingConfig(),
        encoding=config.EncodingConfig(exclude="subject in ['49', '50']"),
    )
    enc_chain = builders._build_encoding(
        "Test2023Meg", validation, study_folder=tmp_path, query="subject_index < 10"
    )
    assert isinstance(enc_chain[0], ns.Study)
    assert enc_chain[0].query == (
        "(subject_index < 10) and (not (subject in ['49', '50']))"
    )

    dec_chain = builders._build_decoding(
        "Test2023Meg", validation, study_folder=tmp_path, query="subject_index < 10"
    )
    assert isinstance(dec_chain[0], ns.Study)
    msg = "decoding from the same validation is untouched"
    assert dec_chain[0].query == "subject_index < 10", msg


def test_analysis_caption_uses_per_step_extractor() -> None:
    validation = StudyValidation(
        event_type="Word",
        neuro={"name": "MegExtractor", "frequency": 100.0},
        extractor={"name": "WordFrequency", "aggregation": "trigger"},
        model={"estimator": {"name": "RidgeCV"}},
        encoding=config.EncodingConfig(
            extractor={"name": "SpacyEmbedding", "aggregation": "trigger"},
            model={"estimator": {"name": "RidgeCV", "y_scaler": "StandardScaler"}},
        ),
    )
    dec = report._analysis_caption("decoding", "MEG", validation, "Pearson r")
    enc = report._analysis_caption("encoding", "MEG", validation, "Pearson r")
    assert "WordFrequency" in dec and "SpacyEmbedding" not in dec
    msg = "the per-step feature, not the shared top-level default"
    assert "SpacyEmbedding" in enc and "WordFrequency" not in enc, msg


@pytest.mark.parametrize(
    "backend,method,y_scaler,x_scaler,scoring_name,wants_gpu",
    [
        ("blockwise", "stepwise_mapper", None, "StandardScaler", "corr", True),
        ("blockwise", "trf", "StandardScaler", "StandardScaler", "Correlation", True),
        ("sklearn", "stepwise_mapper", "StandardScaler", "StandardScaler", "corr", True),
        ("sklearn", "trf", None, "StandardScaler", "Correlation", True),
        ("blockwise", "stepwise_mapper", "RobustScaler", "StandardScaler", "corr", True),
        ("blockwise", "trf", "RobustScaler", "StandardScaler", "corr", True),
        ("sklearn", "stepwise_mapper", "RobustScaler", "StandardScaler", "corr", False),
        ("sklearn", "trf", "RobustScaler", "StandardScaler", "corr", False),
        ("blockwise", "stepwise_mapper", None, "RobustScaler", "corr", False),
        ("blockwise", "trf", None, "RobustScaler", "corr", True),
        ("sklearn", "stepwise_mapper", None, "RobustScaler", "corr", False),
        ("sklearn", "trf", None, "RobustScaler", "corr", True),
        ("blockwise", "stepwise_mapper", None, "StandardScaler", "spearmanr", False),
        ("sklearn", "trf", None, "StandardScaler", "spearmanr", False),
    ],
)
@HuggingFaceMixin.no_snapshot_download()
def test_continuous_encoding_uses_cuda_when_gpu_allocated(
    tmp_path: Path,
    backend: str,
    method: tp.Literal["stepwise_mapper", "trf"],
    y_scaler: str | None,
    x_scaler: str,
    scoring_name: str,
    wants_gpu: bool,
) -> None:
    validation = StudyValidation(
        event_type="Audio",
        neuro={"name": "MegExtractor", "frequency": 100.0},
        extractor={"name": "Wav2VecBert", "aggregation": "mean"},
        model={
            "estimator": {
                "name": "RidgeCV",
                "y_scaler": y_scaler,
                "backend": backend,
            },
            "x_scaler": x_scaler,
        },
        cv={"name": "Cv", "n_splits": 2},
        scoring={"name": scoring_name},
        encoding=config.EncodingConfig(method=method),
    )

    def _estimator_device(infra: dict[str, tp.Any] | None) -> tp.Any:
        chain = builders._build_encoding(
            "Test2023Meg",
            validation,
            study_folder=Path("/tmp/x"),
            cache_dir=tmp_path,
            infra=infra,
        )
        analysis = tp.cast(tp.Any, chain).steps[-1].body
        if not wants_gpu:
            assert getattr(analysis.infra, "gpus_per_node", None) in (None, 0)
        return analysis.estimator.device

    expected = "auto" if wants_gpu else None
    msg = "auto: cuda where the fit runs, else CPU, so a GPU-less GPU job degrades"
    assert _estimator_device({"cluster": "slurm", "gpus_per_node": 1}) == expected, msg
    assert _estimator_device({"gpus_per_node": 1}) == expected
    assert _estimator_device({"cluster": "slurm", "gpus_per_node": 0}) is None
    assert _estimator_device({"cluster": "slurm"}) is None
    assert _estimator_device(None) is None


@pytest.mark.parametrize("method", ["stepwise_mapper", "trf"])
@pytest.mark.parametrize("array_api,device", [("0", None), ("1", "auto")])
def test_continuous_encoding_honors_array_api_opt_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    method: tp.Literal["stepwise_mapper", "trf"],
    array_api: str,
    device: str | None,
) -> None:
    monkeypatch.setenv("SCIPY_ARRAY_API", array_api)
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    validation = StudyValidation(
        event_type="Audio",
        neuro={"name": "MegExtractor", "frequency": 100},
        extractor={"name": "WordLength", "aggregation": "sum", "frequency": 100},
        scoring={"name": "corr"},
        encoding=config.EncodingConfig(method=method),
    )
    chain = builders._build_encoding(
        "Test2023Meg",
        validation,
        study_folder=tmp_path / "study",
        cache_dir=tmp_path / "cache",
        infra={"cluster": "slurm", "gpus_per_node": 1},
    )
    analysis = tp.cast(tp.Any, chain).steps[-1].body
    assert analysis.estimator.device == device
    assert _resolve_device(analysis.estimator.device) == (
        None if array_api == "0" else "cuda"
    )
    if array_api == "0":
        assert analysis.infra.gpus_per_node in (None, 0)
        assert "SCIPY_ARRAY_API=0" in caplog.text
    else:
        assert analysis.infra.gpus_per_node == 1


@pytest.mark.parametrize(
    "model,device",
    [
        ({"cv_alpha": True, "solver": "cholesky"}, None),
        ({"cv_alpha": True, "solver": "lsqr"}, None),
        ({"cv_alpha": True, "solver": "svd"}, "auto"),
        ({"cv_alpha": True}, "auto"),
        ({"cv_alpha": False, "solver": "cholesky"}, "auto"),
        ({"cv_alpha": True, "alpha_per_target": False, "solver": "cholesky"}, "auto"),
    ],
)
def test_job_gpu_respects_ridge_alpha_solver(model, device) -> None:
    kwargs = {"model": {"estimator": {"name": "RidgeCV", "backend": "sklearn", **model}}}
    builders._use_job_gpu(kwargs, {"gpus_per_node": 1}, scale_x=True)
    assert kwargs.get("device") == device


def _continuous_feature_extractor(chain: ns.Chain, side: str) -> tp.Any:
    """The constructed *side* extractor of the chain's Segmenter."""
    for step in chain.steps:
        extractors = getattr(step, "extractors", None)
        if extractors:
            return extractors[side]
    raise AssertionError("no Segmenter with extractors found in chain")


def _continuous_splitter(chain: ns.Chain) -> tp.Any:
    """The Analysis splitter of the chain's ScatterDataset."""
    for step in chain.steps:
        splitter = getattr(getattr(step, "body", None), "splitter", None)
        if splitter is not None:
            return splitter
    raise AssertionError("no ScatterDataset with an Analysis body found in chain")


def _speech_validation(cv: tp.Any = None, **encoding_kwargs: tp.Any) -> "StudyValidation":
    """A minimal stepwise-mapper encoding."""
    extractor = encoding_kwargs.pop("extractor")
    return StudyValidation(
        event_type="Audio",
        neuro={"name": "MegExtractor", "frequency": 100.0},
        extractor=extractor,
        model={"estimator": {"name": "RidgeCV", "y_scaler": "StandardScaler"}},
        cv=cv or {"name": "Cv", "n_splits": 2},
        scoring={"name": "corr", "metric_name": "Pearson r"},
        encoding=config.EncodingConfig(method="stepwise_mapper", **encoding_kwargs),
    )


def test_continuous_aggregation_extractor_takes_effect() -> None:
    v = _speech_validation(
        extractor={"name": "MelSpectrum", "n_mels": 40, "aggregation": "mean"},
    )
    for validation in (
        v,
        StudyValidation.model_validate(tomllib.loads(report._config_to_toml(v))),
    ):
        chain = builders._build_encoding(
            "Test2023Meg", validation, study_folder=Path("/tmp/x")
        )
        x = _continuous_feature_extractor(chain, "x")  # encoding: x = features
        assert type(x).__name__ == "MelSpectrum"
        assert x.aggregation == "mean", (
            "the extractor's aggregation was silently clobbered"
        )


def test_continuous_aggregation_step_fallback() -> None:
    v = _speech_validation(
        extractor={"name": "MelSpectrum", "n_mels": 40},
        aggregation="mean",
    )
    chain = builders._build_encoding("Test2023Meg", v, study_folder=Path("/tmp/x"))
    x = _continuous_feature_extractor(chain, "x")
    assert x.aggregation == "mean", "the step's value is the fallback"


def test_continuous_aggregation_conflict_raises() -> None:
    v = _speech_validation(
        extractor={"name": "MelSpectrum", "n_mels": 40, "aggregation": "mean"},
        aggregation="sum",
    )
    for validation in (
        v,
        StudyValidation.model_validate(tomllib.loads(report._config_to_toml(v))),
    ):
        with pytest.raises(ValueError, match="Conflicting aggregation"):
            builders._build_encoding(
                "Test2023Meg", validation, study_folder=Path("/tmp/x")
            )


@pytest.mark.parametrize(
    "cv, expected, why",
    [
        (
            {"name": "PresetSplit", "split_column": "split"},
            {"split_column": "split"},
            "PresetSplit forbids extras: no group or shuffle forced on it",
        ),
        (
            {"name": "SingleSplit", "test_size": 0.2},
            {"group": None},
            "SingleSplit.group stratifies: filepath would spread recordings over "
            "both sides, and raise for one seen once",
        ),
        (
            None,
            {"group": "filepath", "shuffle": False},
            "Cv keeps the leakage guard: a recording's segments stay together",
        ),
    ],
)
def test_continuous_chain_groups_only_kfold_by_filepath(
    cv: dict | None, expected: dict, why: str
) -> None:
    v = _speech_validation(cv=cv, extractor={"name": "MelSpectrum", "n_mels": 40})
    chain = builders._build_encoding("Test2023Meg", v, study_folder=Path("/tmp/x"))
    splitter = _continuous_splitter(chain)
    assert type(splitter).__name__ == (cv or {"name": "Cv"})["name"]
    assert {key: getattr(splitter, key) for key in expected} == expected, why


def test_merge_task_config_events_transforms() -> None:
    parent = StudyValidation(
        events_transforms=[{"name": "ChunkEvents", "event_type_to_chunk": "Audio"}]
    )
    merged = config._merge_task_config(parent, config.TaskConfig(description="t"))
    msg = "inherited when the task sets none"
    assert merged.events_transforms == parent.events_transforms, msg
    task_filter = [
        {"name": "QueryEvents", "query": "type != 'Stimulus' or description == 'Coin'"}
    ]
    merged = config._merge_task_config(
        parent, config.TaskConfig(description="t", events_transforms=task_filter)
    )
    assert merged.events_transforms == task_filter, "the task's own list replaces it"
    merged_empty = config._merge_task_config(
        parent, config.TaskConfig(description="t", events_transforms=[])
    )
    msg = "an explicit empty list overrides, unlike None"
    assert merged_empty.events_transforms == [], msg


def test_config_to_toml_resolves_inherited_steps() -> None:
    v = StudyValidation(
        extractor={"name": "Feat", "model_name": "demo"},
        model={"estimator": {"name": "RidgeCV"}},
        decoding=config.DecodingConfig(),
        encoding=config.EncodingConfig(),
    )
    toml_str = report._config_to_toml(v, "Demo")
    msg = "inherited values are spelled out under each enabled step"
    assert "[decoding.extractor]" in toml_str, msg
    assert "[encoding.extractor]" in toml_str, msg
    msg = "top-level, decoding and encoding"
    assert toml_str.count('name = "Feat"') == 3, msg
    assert "[decoding.model.estimator]" in toml_str


def test_config_to_toml_drops_empty() -> None:
    v = StudyValidation(
        montage="",
        design_description="",
        decoding=config.DecodingConfig(),
    )
    toml_str = report._config_to_toml(v, "Demo")
    assert 'montage = ""' not in toml_str
    assert 'design_description = ""' not in toml_str
    assert "test_query = []" in toml_str, "explicit empty arrays retain their meaning"
    assert "= {}" not in toml_str and "[decoding.extractor]" not in toml_str
    assert "show_peak_table = false" in toml_str, "meaningful scalars are kept"
    assert "data_quality = true" in toml_str


def test_make_study_shares_the_validation_timeline_cache(tmp_path: Path) -> None:
    cache = tmp_path / ".cache"
    study_config, _ = builders._build_study_config(
        "Test2023Meg", tmp_path / "study", cache, None, None
    )
    validation_study = ns.Study.model_validate(study_config)
    smoke_study = builders.make_study(
        "Test2023Meg", tmp_path / "study", cache, mode="retry"
    )

    def folder(study: ns.Study) -> Path:
        return _timeline_cache.lookup(study)[2].paths.step_folder

    assert folder(smoke_study) == folder(validation_study)
    assert smoke_study.timelines.infra is not None
    assert smoke_study.timelines.infra.mode == "retry"


@pytest.mark.parametrize("reachable", [True, False])
def test_auto_cluster_falls_back_to_a_capped_local_pool(
    monkeypatch: pytest.MonkeyPatch, reachable: bool
) -> None:
    monkeypatch.setattr(_placement, "_slurm_reachable", lambda: reachable)
    monkeypatch.setattr(_placement, "_available_cpus", lambda: 6)
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_PARTITION", "cpu")
    for other in ("slurm", "local", None):
        assert _placement._resolve_cluster(other) == other

    analysis = _placement._make_analysis_infra({"cluster": "auto"})
    extractor: dict = {"name": "MegExtractor"}
    _placement._inject_infra(extractor, {"cluster": "auto"})
    if reachable:
        msg = "neuralset parallelises extractor preparation only for slurm"
        assert _placement._resolve_cluster("auto") == "slurm", msg
        assert analysis["backend"] == "Slurm" and analysis["partition"] == "cpu"
        assert extractor["infra"]["cluster"] == "slurm"
        assert "max_jobs" not in extractor["infra"]
    else:
        msg = "a pool capped as the timeline pool, not one process per job"
        assert _placement._resolve_cluster("auto") == "processpool", msg
        assert analysis["backend"] == "ProcessPool" and analysis["max_jobs"] == 6
        assert "partition" not in analysis
        assert extractor["infra"]["cluster"] == "processpool"
        assert extractor["infra"]["max_jobs"] == 6
        assert "slurm_partition" not in extractor["infra"]


def test_auto_fallback_isolates_gpu_work_and_shares_cpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_placement, "_slurm_reachable", lambda: False)
    monkeypatch.setattr(_placement, "_available_cpus", lambda: 24)
    infra = {"cluster": "auto", "gpus_per_node": 1}
    gpu = _placement._make_analysis_infra(infra, wants_gpu=True)
    assert (gpu["backend"], gpu["max_jobs"]) == ("LocalProcess", 1), (
        "one fresh subprocess, never a fork: the driver may hold CUDA, and local "
        "workers would share one device"
    )
    cpu = _placement._make_analysis_infra(infra, wants_gpu=False)
    assert (cpu["backend"], cpu["max_jobs"]) == ("ProcessPool", 24)
    cpu10 = _placement._make_analysis_infra({"cluster": "auto", "cpus_per_task": 10})
    assert cpu10["max_jobs"] == 2, "24 CPUs / 10 per job"

    gpu_extractor: dict = {"name": "HuggingFaceImage"}  # defaults to 1 GPU
    _placement._inject_infra(gpu_extractor, {"cluster": "auto"})
    assert gpu_extractor["infra"]["cluster"] == "local"
    assert gpu_extractor["infra"]["max_jobs"] == 1
    cpu_extractor: dict = {"name": "MegExtractor"}
    _placement._inject_infra(cpu_extractor, {"cluster": "auto", "cpus_per_task": 4})
    assert cpu_extractor["infra"]["cluster"] == "processpool"
    assert cpu_extractor["infra"]["max_jobs"] == 6, "24 CPUs / 4 per job"


def _fake_cgroup(root: Path, limit: str, anon_gib: float, file_gib: float) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "memory.max").write_text(limit + "\n", encoding="utf8")
    gib = 2**30
    (root / "memory.stat").write_text(
        f"anon {int(anon_gib * gib)}\nfile {int(file_gib * gib)}\nshmem 0\n",
        encoding="utf8",
    )


def test_memory_bound_counts_process_memory_not_page_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_placement, "_own_cgroups", lambda: [tmp_path])
    monkeypatch.setitem(sys.modules, "psutil", None)  # no fallback
    _fake_cgroup(tmp_path, str(32 * 2**30), anon_gib=2, file_gib=25)
    msg = "(32 - 2) GiB / 3 GiB: a login pod's page cache is reclaimable"
    assert _real_memory_bound() == 10, msg
    monkeypatch.setenv("NEURALREPORT_WORKER_MEM_GB", "6")
    assert _real_memory_bound() == 5
    _fake_cgroup(tmp_path, str(2 * 2**30), anon_gib=2, file_gib=0)
    assert _real_memory_bound() == 1, "never 0"
    _fake_cgroup(tmp_path, "max", anon_gib=2, file_gib=0)
    assert _real_memory_bound() is None
    monkeypatch.setattr(_placement, "_own_cgroups", lambda: [tmp_path / "absent"])
    assert _real_memory_bound() is None


def test_timeline_workers_follow_the_memory_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_placement, "_available_cpus", lambda: 96)
    monkeypatch.setattr(_placement, "_memory_bounded_workers", lambda: 7)
    assert _placement._timeline_workers() == 7
    monkeypatch.setattr(_placement, "_memory_bounded_workers", lambda: None)
    assert _placement._timeline_workers() == _placement._DEFAULT_TIMELINE_WORKERS


@pytest.mark.parametrize(
    ("env", "reachable", "missing", "mode", "expected"),
    [
        ({}, True, 300, None, "Slurm"),  # big cold load
        ({}, True, 10, None, "ProcessPool"),  # small load
        ({}, False, 300, None, "ProcessPool"),  # no sbatch
        ({}, True, 300, "read-only", "ProcessPool"),  # computes nothing
        ({"NEURALREPORT_TIMELINES_SLURM_MIN": "5"}, True, 10, None, "Slurm"),
        ({"NEURALREPORT_TIMELINES_CLUSTER": "local"}, True, 300, None, "ProcessPool"),
        ({"NEURALREPORT_TIMELINES_CLUSTER": "slurm"}, True, 0, None, "Slurm"),
        ({"NEURALREPORT_TIMELINES_CLUSTER": "slurm"}, False, 0, None, "ProcessPool"),
    ],
)
def test_timeline_loading_moves_to_slurm_for_big_cold_loads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env: dict,
    reachable: bool,
    missing: int,
    mode: str | None,
    expected: str,
) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("NEURALREPORT_DEFAULT_SLURM_PARTITION", "cpu")
    monkeypatch.setattr(_placement, "_slurm_reachable", lambda: reachable)
    monkeypatch.setattr(_placement, "_missing_timelines", lambda cfg, m: missing)
    study_config, _ = builders._build_study_config(
        "Test2023Meg",
        tmp_path / "study",
        tmp_path / ".cache",
        None,
        {"mode": mode} if mode else None,
    )
    infra = study_config["timelines"]["infra"]
    assert infra["backend"] == expected
    if expected == "Slurm":
        assert infra["partition"] == "cpu"
        assert infra["max_jobs"] == _placement._TIMELINES_SLURM_RESOURCES["max_jobs"]


def test_unknown_timelines_cluster_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEURALREPORT_TIMELINES_CLUSTER", "slrum")
    with pytest.raises(ValueError, match="NEURALREPORT_TIMELINES_CLUSTER"):
        builders._build_study_config(
            "Test2023Meg", tmp_path / "study", tmp_path / ".cache", None, None
        )


def test_missing_timelines_counts_the_cache_gap(tmp_path: Path) -> None:
    study_config, _ = builders._build_study_config(
        "Test2023Meg", tmp_path / "study", tmp_path / ".cache", None, None
    )
    assert _placement._missing_timelines(study_config, None) == 3, "cold"
    ns.Study.model_validate(study_config).run()
    assert _placement._missing_timelines(study_config, None) == 0, "warm"
    assert _placement._missing_timelines(study_config, "force") == 3


def test_auto_fallback_honors_each_jobs_memory_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_placement, "_slurm_reachable", lambda: False)
    monkeypatch.setattr(_placement, "_available_cpus", lambda: 32)
    monkeypatch.setattr(
        _placement,
        "_memory_bounded_workers",
        lambda budget_gb=None: {None: None, 128.0: 1, 16.0: 5}[budget_gb],
    )
    routed = {"cluster": "auto", "cpus_per_task": 10, "mem_gb": 128}  # the default
    msg = "the pool drops mem_gb: memory headroom over each job's request, not 3"
    assert _placement._make_analysis_infra(routed)["max_jobs"] == 1, msg
    small = {"cluster": "auto", "cpus_per_task": 2, "mem_gb": 16}
    assert _placement._make_analysis_infra(small)["max_jobs"] == 5, "memory, not 16"
    extractor: dict = {"name": "MegExtractor"}
    _placement._inject_infra(extractor, routed)
    assert extractor["infra"]["max_jobs"] == 1


def test_cgroup_limits_come_from_the_process_own_cgroup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "memory.max").write_text("max\n", encoding="utf8")
    (tmp_path / "cpu.max").write_text("max 100000\n", encoding="utf8")
    job = tmp_path / "slurm" / "job_1"
    _fake_cgroup(job, str(32 * 2**30), anon_gib=2, file_gib=10)
    (job / "cpu.max").write_text("250000 100000\n", encoding="utf8")
    step = job / "step_0"
    step.mkdir()
    (step / "memory.max").write_text("max\n", encoding="utf8")

    mountinfo = (
        "22 1 0:21 / / rw - ext4 /dev/sda1 rw\n"
        f"35 22 0:27 / {tmp_path} rw,nosuid - cgroup2 cgroup2 rw,nsdelegate\n"
    )
    dirs = _placement._cgroup_dirs("0::/slurm/job_1/step_0\n", mountinfo)
    msg = "the cgroup2 mount is found in mountinfo, wherever it is mounted"
    assert dirs == [step, job, job.parent, tmp_path], msg
    assert _placement._cgroup_dirs("0::/\n", mountinfo) == [tmp_path]
    nested_mount = mountinfo.replace(" 0:27 / ", " 0:27 /kubepods/pod1 ")
    assert (
        _placement._cgroup_dirs("0::/kubepods/pod1/slurm/job_1\n", nested_mount)[0] == job
    ), "a container mounting a sub-tree: the path is relative to its root"
    no_cgroup2 = "22 1 0:21 / / rw - ext4 /dev/sda1 rw\n"  # cgroup v1 only, macOS
    assert _placement._cgroup_dirs("0::/\n", no_cgroup2) == []
    monkeypatch.setattr(_placement, "_own_cgroups", lambda: dirs)
    msg = "the nested job's limit, not the root's: (32 GiB - 2 GiB anon) / 3 GiB"
    assert _real_memory_bound() == 10, msg
    assert _placement._cpu_quota() == 3, "2.5 CPUs, rounded up"

    (job / "memory.max").write_text("max\n", encoding="utf8")  # no finite limit left
    fake = types.SimpleNamespace(
        virtual_memory=lambda: types.SimpleNamespace(available=12 * 2**30)
    )
    monkeypatch.setitem(sys.modules, "psutil", fake)
    assert _real_memory_bound() == 4, "psutil's 12 GiB available / 3 GiB"
    monkeypatch.setitem(sys.modules, "psutil", None)
    assert _real_memory_bound() is None


def test_memory_headroom_is_the_tightest_remainder_across_ancestors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = tmp_path / "parent"
    child = parent / "child"
    _fake_cgroup(parent, str(128 * 2**30), anon_gib=120, file_gib=0)
    _fake_cgroup(child, str(96 * 2**30), anon_gib=10, file_gib=0)
    monkeypatch.setattr(_placement, "_own_cgroups", lambda: [child, parent])
    msg = "a 96 GiB child (10 used) in a 128 GiB parent (120 used): 8 GiB, not 86"
    assert _placement._memory_headroom() == 8 * 2**30, msg
    assert _real_memory_bound() == 2, "8 GiB / 3 GiB"


def test_auto_fallback_clamps_an_explicit_max_jobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_placement, "_slurm_reachable", lambda: False)
    monkeypatch.setattr(_placement, "_available_cpus", lambda: 8)
    big = {"cluster": "auto", "max_jobs": 128}
    msg = "an explicit max_jobs lowers the job count, never raises it past the CPUs"
    assert _placement._make_analysis_infra(big)["max_jobs"] == 8, msg
    small = {"cluster": "auto", "max_jobs": 3}
    assert _placement._make_analysis_infra(small)["max_jobs"] == 3
    extractor: dict = {"name": "MegExtractor", "infra": {"max_jobs": 128}}
    _placement._inject_infra(extractor, {"cluster": "auto"})
    assert extractor["infra"]["max_jobs"] == 8


def test_memory_headroom_counts_kernel_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gib = 2**30
    (tmp_path / "memory.max").write_text(f"{32 * gib}\n", encoding="utf8")
    (tmp_path / "memory.stat").write_text(
        f"anon {2 * gib}\nfile {20 * gib}\nkernel {4 * gib}\nsock {gib}\nshmem 0\n",
        encoding="utf8",
    )
    monkeypatch.setattr(_placement, "_own_cgroups", lambda: [tmp_path])
    msg = "32 - 2 - 4 - 1: memory.max charges kernel memory, file is reclaimable"
    assert _placement._memory_headroom() == 25 * gib, msg
