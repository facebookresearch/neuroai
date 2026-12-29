# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import contextlib
import json
import typing as tp
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import helpers
import pandas as pd
import pytest

import neuralreport
from neuralreport import StudyValidation, _utils, cache_graph, router, runner
from neuralreport._snapshots import STAMP_FORMAT, report_filename
from neuralreport._utils import record_path_for
from neuralreport.compute import PhaseTimings
from neuralreport.router.classify import _subject_label_route
from neuralreport.treeshake import run_treeshake
from neuralset.events import study
from neuralset.events.utils import query_with_index

#: Successive stamps, for the tests that take more than one snapshot.
STAMPS = (helpers.STAMP, "20260102T000000Z", "20260103T000000Z")


def _generated_at(stamp: str) -> str:
    """The instant *stamp* was built from: a run dates its report filename and its
    record from one ``datetime``."""
    moment = datetime.strptime(stamp, STAMP_FORMAT).replace(tzinfo=UTC)
    return moment.isoformat()


GENERATED_AT = _generated_at(helpers.STAMP)


def _report_path(tmp_path: Path, stamp: str = helpers.STAMP) -> Path:
    """The stamped report path one ``Test2023Meg`` snapshot writes to."""
    return tmp_path / "test2023meg" / report_filename("test2023meg", stamp)


def _run_task(tmp_path: Path, stamp: str = helpers.STAMP, **kwargs: tp.Any) -> Path:
    """Run the Test2023Meg task into its *stamp* snapshot under *tmp_path*."""
    task: dict[str, tp.Any] = {
        "name": "Test2023Meg",
        "study_cls": study.STUDIES["Test2023Meg"],
        "validation": helpers.TEST2023MEG_VALIDATION,
        "report_path": _report_path(tmp_path, stamp),
        "output_dir": tmp_path,
        "study_folder": tmp_path,
        "cache_path": tmp_path / ".cache",
        "query": None,
        "infra": None,
        "generated_at": _generated_at(stamp),
    }
    return runner._run_single_task(**{**task, **kwargs})


class _FakeChain:
    """Stand-in for an analysis chain: ``model_copy().run()`` is the only call."""

    def __init__(self, run_result: object = None, raises: bool = False) -> None:
        self._run_result = run_result
        self._raises = raises

    def model_copy(self, deep: bool = False) -> _FakeChain:
        return self

    def run(self) -> object:
        if self._raises:
            raise RuntimeError("boom")
        return self._run_result


@pytest.mark.parametrize("raises", [False, True])
def test_run_scoring_chains(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, raises: bool
) -> None:
    sentinel = object()
    chain = _FakeChain(run_result=sentinel, raises=raises)
    monkeypatch.setattr(runner, "_build_decoding", lambda *a, **k: chain)
    dec_obj, enc_obj, dec_scores, enc_scores, failures = runner._run_scoring_chains(
        "Test2023Meg",
        helpers.TEST2023MEG_VALIDATION,
        study_folder=tmp_path,
        cache_path=tmp_path,
        query=None,
        infra=None,
        timings=PhaseTimings(),
    )
    msg = "the pristine chain is returned for figure embedding, even if it failed"
    assert dec_obj is chain, msg
    assert enc_obj is None and enc_scores is None, "the toy validation has no encoding"
    if raises:
        assert dec_scores is None
        assert len(failures) == 1, "a raising run is collected, not raised"
        assert failures[0].startswith("Decoding scoring failed")
    else:
        assert dec_scores is sentinel
        assert failures == []


def test_load_events_collects_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _boom(*_a: object, **_k: object) -> object:
        raise RuntimeError("no study")

    monkeypatch.setattr(runner, "_build_study_config", _boom)

    events_df, study_instance, study_config, study_path, failures = runner._load_events(
        "Test2023Meg",
        study_folder=tmp_path,
        cache_path=tmp_path,
        query=None,
        infra=None,
        timings=PhaseTimings(),
    )

    assert events_df is None
    assert study_instance is None
    assert study_config is None
    assert study_path == tmp_path
    assert len(failures) == 1, "a study build or load failure is collected"
    assert failures[0].startswith("events loading failed")


def _stub_single_task_deps(
    monkeypatch: pytest.MonkeyPatch, *, score_failures: list[str]
) -> None:
    """Replace the heavy ``_run_single_task`` collaborators with light stubs."""
    monkeypatch.setattr(runner, "_log_device_probe", lambda *a, **k: None)
    monkeypatch.setattr(
        runner,
        "_run_scoring_chains",
        lambda *a, **k: (None, None, None, None, list(score_failures)),
    )
    monkeypatch.setattr(
        runner,
        "_load_events",
        lambda *a, **k: (None, None, None, k.get("study_folder"), []),
    )
    monkeypatch.setattr(runner, "_make_report_figures", lambda *a, **k: None)
    monkeypatch.setattr(
        runner.verdict, "build_summary", lambda *a, **k: {"verdict": "fail"}
    )
    monkeypatch.setattr(
        runner.cache_graph,
        "record_cache_usage",
        lambda *a, **k: contextlib.nullcontext(set()),
    )

    def _fake_generate_report(
        study_cls: object, validation: object, report_path: Path, **_kwargs: object
    ) -> Path:
        Path(report_path).write_text("<html></html>", encoding="utf-8")
        return Path(report_path)

    monkeypatch.setattr(runner, "generate_report", _fake_generate_report)


def test_run_single_task_reraises_on_failure_after_writing_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_single_task_deps(monkeypatch, score_failures=["Decoding scoring failed: boom"])
    report_path = _report_path(tmp_path)

    with pytest.raises(RuntimeError, match="Decoding scoring failed"):  # re-raised
        _run_task(tmp_path)
    msg = "the report and its verdict record are written before the failure is raised"
    assert report_path.exists(), msg
    assert (report_path.parent / f"{report_path.stem}.summary.json").exists(), msg


@pytest.mark.parametrize("projection", [None, "schaefer1000"])
def test_run_single_task_returns_path_on_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, projection: str | None
) -> None:
    _stub_single_task_deps(monkeypatch, score_failures=[])
    report_path = _report_path(tmp_path)
    validation = helpers.TEST2023MEG_VALIDATION
    if projection:
        validation = validation.model_copy(
            update={
                "neuro": {
                    "name": "FmriExtractor",
                    "projection": {
                        "name": "AtlasProjector",
                        "atlas": "schaefer_2018",
                        "atlas_kwargs": {"n_rois": 1000},
                    },
                }
            }
        )

    assert _run_task(tmp_path, validation=validation) == report_path
    assert report_path.exists()
    assert (report_path.parent / f"{report_path.stem}.summary.json").exists()
    record = json.loads(record_path_for(report_path).read_text("utf-8"))
    assert record["projection"] == projection
    assert record["index"]["projection"] == projection
    assert record["index"]["task_name"] is None


@pytest.mark.parametrize("cluster", [None, "local", "slurm"])
def test_extractor_slurm_stats_follow_jobs_not_scoring_route(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cluster: str | None
) -> None:
    _stub_single_task_deps(monkeypatch, score_failures=[])
    prepare_stats = {"Feature": {"seconds": 1.0, "slurm_jobs": ["123"]}}
    monkeypatch.setattr(
        runner, "collect_prepare_stats", lambda: contextlib.nullcontext(prepare_stats)
    )
    monkeypatch.setattr(runner, "collect_slurm_timings", lambda *a, **k: [])
    enriched = []

    def collect(
        *args: tp.Any, prepare_stats: dict[str, dict[str, tp.Any]], **kwargs: tp.Any
    ) -> list:
        enriched.append(prepare_stats)
        prepare_stats["Feature"]["slurm_task_max_s"] = 5.0
        return []

    monkeypatch.setattr(runner, "collect_slurm_timings", collect)
    report_path = _report_path(tmp_path)
    _run_task(tmp_path, infra={"cluster": cluster} if cluster is not None else None)
    assert len(enriched) == 1 and enriched[0] is prepare_stats
    record = json.loads(
        (report_path.parent / f"{report_path.stem}.summary.json").read_text("utf8")
    )
    assert record["timings"]["extractor_prepare"]["Feature"]["slurm_task_max_s"] == 5.0


def test_cached_rerun_carries_record_forward(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_single_task_deps(monkeypatch, score_failures=[])
    branches = iter(["name=S-1/x=1+name=Sc-3-a", "name=S-1/x=1+name=Sc-3-b"])

    def _fake_generate_report(
        study_cls: object, validation: object, report_path: Path, **kw: tp.Any
    ) -> Path:
        Path(report_path).write_text("<html></html>", encoding="utf-8")
        branch = next(branches)
        kw["record_out"].update(
            {
                "index": {"study": "Test2023Meg", "report": "x", "device": "MEG"},
                "cache_deps": {
                    "cache_root": "0123456789abcdef",
                    "top_level": ["name=S-1"],
                    "branches": [branch],
                    "complete": True,
                    "owned": {"0123456789abcdef": {branch: {".": ["subject-1"]}}},
                },
            }
        )
        # the Data Volume section reuses a passed-in breakdown, else walks
        kw["disk_usage_out"].update(kw["disk_usage_cache"] or {"walked": True})
        return Path(report_path)

    monkeypatch.setattr(runner, "generate_report", _fake_generate_report)
    cache = tmp_path / ".cache"
    records = []
    for infra, stamp in (({"mode": "force"}, STAMPS[0]), (None, STAMPS[1])):
        report_path = _run_task(tmp_path, stamp, cache_path=cache, infra=infra)
        records.append(json.loads(record_path_for(report_path).read_text("utf-8")))

    first, second = records
    msg = "each snapshot's own record holds the verdict and index fields"
    assert second["verdict"] == "fail", msg
    assert second["index"]["device"] == "MEG", msg
    assert first["timings"]["mode"] == "force"
    msg = "invocation timings stay fresh"
    assert second["timings"]["mode"] == "cached", msg
    assert second["timings"]["recorded_at"] == second["generated_at"], msg
    assert second["timings"] != first["timings"], msg
    msg = "reused disk usage survives a cached run with changed settings"
    assert second["disk_usage"] == first["disk_usage"] == {"walked": True}, msg
    assert second["cache_deps"]["branches"] == ["name=S-1/x=1+name=Sc-3-b"]
    assert second["cache_deps"]["owned"] == {
        "0123456789abcdef": {
            "name=S-1/x=1+name=Sc-3-a": {".": ["subject-1"]},
            "name=S-1/x=1+name=Sc-3-b": {".": ["subject-1"]},
        }
    }, "ownership survives too"
    assert not (cache / "index").exists()


def test_failed_index_assembly_keeps_prior_record_fields(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_single_task_deps(monkeypatch, score_failures=[])
    root = cache_graph.cache_root_id(tmp_path / ".cache")  # this run's cache
    calls = iter([True, False])

    def _fake_generate_report(
        study_cls: object, validation: object, report_path: Path, **kw: tp.Any
    ) -> Path:
        Path(report_path).write_text("<html></html>", encoding="utf-8")
        if next(calls):  # first run assembles; the second fails (returns {})
            kw["record_out"].update(
                {
                    "index": {
                        "study": "Test2023Meg",
                        "report": helpers.report_rel("test2023meg", STAMPS[0]),
                        "device": "MEG",
                    },
                    "cache_deps": {
                        "cache_root": root,
                        "complete": True,
                        "top_level": ["name=S-1"],
                        "branches": ["name=S-1/x=1+name=Sc-3-a"],
                        "owned": {root: {"name=S-1/x=1+name=Sc-3-a": {".": ["s1"]}}},
                    },
                }
            )
        return Path(report_path)

    monkeypatch.setattr(runner, "generate_report", _fake_generate_report)
    records = []
    for stamp in STAMPS[:2]:
        report_path = _run_task(tmp_path, stamp)
        records.append(json.loads(record_path_for(report_path).read_text("utf-8")))
    first, second = records
    msg = "an unassembled index carries the labels of the record that had them"
    assert second["index"]["study"] == first["index"]["study"], msg
    assert second["index"]["device"] == "MEG", msg
    assert first["index"]["report"] == helpers.report_rel("test2023meg", STAMPS[0])
    assert second["index"]["report"] == helpers.report_rel("test2023meg", STAMPS[1]), (
        "never the predecessor's report: treeshake would retire it as superseded, "
        "leaving this run's HTML without a record"
    )
    assert second["index"]["snapshot_key"] == "test2023meg"
    assert first["cache_deps"]["complete"] is True
    assert second["cache_deps"] == {**first["cache_deps"], "complete": False}, (
        "references, root and ownership kept, but stale: never complete for treeshake"
    )
    assert second["cache_deps"]["owned"][root]


def test_events_loading_writes_are_claimed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    real_record_cache_usage = cache_graph.record_cache_usage
    _stub_single_task_deps(monkeypatch, score_failures=[])
    monkeypatch.setattr(cache_graph, "record_cache_usage", real_record_cache_usage)
    cache = (tmp_path / ".cache").resolve()

    def _fake_load_events(*_a: object, **k: tp.Any) -> tuple:
        helpers.scatter_like_chain(cache).run()  # stands in for an events cache write
        return None, None, None, k.get("study_folder"), []

    dependencies: list[dict[str, list[str]]] = []
    claimed: list[dict] = []

    def _fake_generate_report(
        study_cls: object, validation: object, report_path: Path, **kw: tp.Any
    ) -> Path:
        Path(report_path).write_text("<html></html>", encoding="utf-8")
        dependencies.append(cache_graph.snapshot_dependencies(kw["cache_path"]))
        claimed.append(cache_graph.claim_written_branches(kw["cache_path"]))
        return Path(report_path)

    monkeypatch.setattr(runner, "_load_events", _fake_load_events)
    monkeypatch.setattr(runner, "generate_report", _fake_generate_report)
    _run_task(tmp_path, cache_path=cache)
    (claim,) = claimed
    msg = "cache items computed while loading events are this task's too"
    assert len(claim) == 1, msg
    (branch,) = claim
    assert dependencies[0] == {
        "top_level": [Path(branch).parts[0]],
        "branches": [branch],
    }


def test_record_write_never_overwrites_a_record_that_keeps_changing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _stub_single_task_deps(monkeypatch, score_failures=[])
    prev_record = helpers.write_snapshot(
        tmp_path, "test2023meg", {"study": "Test2023Meg"}
    )
    report_path = _report_path(tmp_path, STAMPS[1])
    record_path = record_path_for(report_path)

    @contextlib.contextmanager
    def _no_lock(_path: object):
        yield False

    writes = iter(range(100))
    real_read = runner._read_bytes

    def _changing_read(path: Path) -> bytes | None:
        # another writer rewrites the previous record right before every read
        path.write_text(json.dumps({"concurrent": next(writes)}), encoding="utf-8")
        return real_read(path)

    monkeypatch.setattr(runner, "record_lock", _no_lock)
    monkeypatch.setattr(runner, "_read_bytes", _changing_read)
    with caplog.at_level("WARNING", logger="neuralreport.runner"):
        _run_task(tmp_path, STAMPS[1])
    assert report_path.is_file(), "the report itself is written"
    assert not record_path.exists(), "but no record assembled from an unstable read"
    msg = "the concurrent writer's last word stands"
    assert set(json.loads(prev_record.read_text("utf-8"))) == {"concurrent"}, msg
    assert "kept changing concurrently" in caplog.text


def test_record_written_without_lock_when_it_cannot_be_taken(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _stub_single_task_deps(monkeypatch, score_failures=[])
    helpers.write_snapshot(tmp_path, "test2023meg", {"study": "Test2023Meg"})

    with caplog.at_level("WARNING", logger="neuralreport.runner"):
        record_path = record_path_for(_run_task(tmp_path, STAMPS[1]))
    msg = "the normal locked path does not warn"
    assert record_path.is_file() and "was unlocked" not in caplog.text, msg
    caplog.clear()

    def _refused(*_a: object) -> bool:
        raise PermissionError("share refuses creating files here")

    monkeypatch.setattr(_utils, "_try_create_lock", _refused)
    with caplog.at_level("WARNING", logger="neuralreport.runner"):
        record_path = record_path_for(_run_task(tmp_path, STAMPS[2]))
    msg = "a share refusing the lock: the record is still written, best-effort"
    assert json.loads(record_path.read_text("utf-8"))["verdict"] == "fail", msg
    assert "was unlocked" in caplog.text


def test_record_written_with_warning_when_lock_is_held_past_timeout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _stub_single_task_deps(monkeypatch, score_failures=[])
    monkeypatch.setattr(_utils, "LOCK_TIMEOUT_S", 0.2)
    prev_record = helpers.write_snapshot(
        tmp_path, "test2023meg", {"study": "Test2023Meg"}
    )
    report_path = _report_path(tmp_path, STAMPS[1])
    record_path = record_path_for(report_path)
    lock = prev_record.parent / f".{prev_record.name}.lock"
    lock.write_text("other-host 99 0", encoding="utf-8")
    with caplog.at_level("WARNING", logger="neuralreport.runner"):
        _run_task(tmp_path, STAMPS[1])
    msg = "a foreign lock held past the timeout: the record is written best-effort"
    assert json.loads(record_path.read_text("utf-8"))["verdict"] == "fail", msg
    assert "was unlocked" in caplog.text and str(lock) in caplog.text, "naming the lock"
    assert "other-host" in caplog.text and "remove it by hand" in caplog.text
    assert lock.read_text("utf-8") == "other-host 99 0", "the lock is never touched"


def _owned_stale_branch(output_dir: Path, cache: Path) -> Path:
    """A ``Test2023Meg`` branch in *cache* that a dead record owns: reclaimable
    unless a live report of the study protects it."""
    rel = "name=Test2023Meg-aaaa/x=1+name=Sc-3-stale"
    branch = cache / rel
    (branch / "cache").mkdir(parents=True)
    (branch / "uid.yaml").write_text(
        "- name: ScatterDataset\n  over: subject\n", encoding="utf-8"
    )
    (branch / "cache" / "h-1-info.jsonl").write_text(
        json.dumps({"#key": "s1", "filename": "data/s1.h5"}) + "\n", encoding="utf-8"
    )
    root = cache_graph.cache_root_id(cache)
    helpers.write_record(
        output_dir,
        "test2023meg_old",
        {
            "cache_deps": {
                "cache_root": root,
                "complete": True,
                "owned": {root: {rel: {".": ["s1"]}}},
            },
        },
    )
    return branch


def _run_failing_assembly(tmp_path: Path) -> dict:
    return json.loads(record_path_for(_run_task(tmp_path)).read_text("utf-8"))


def test_failed_assembly_without_previous_record_protects_the_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_single_task_deps(monkeypatch, score_failures=[])
    cache = tmp_path / ".cache"
    branch = _owned_stale_branch(tmp_path, cache)
    record = _run_failing_assembly(tmp_path)
    assert record["index"]["study"] == "Test2023Meg"
    assert record["index"]["report"] == helpers.report_rel("test2023meg")
    assert record["cache_deps"]["cache_root"] == cache_graph.cache_root_id(cache)
    assert record["cache_deps"]["complete"] is False
    msg = "an incomplete record of the study protects its cache"
    assert run_treeshake(tmp_path, cache).orphaned_branches == [], msg
    assert branch.is_dir()


def test_failed_assembly_after_another_cache_keeps_its_claims(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_single_task_deps(monkeypatch, score_failures=[])
    cache = tmp_path / ".cache"
    branch = _owned_stale_branch(tmp_path, cache)
    other = "fedcba9876543210"
    record_path = record_path_for(_report_path(tmp_path))
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(
        json.dumps(
            {
                "index": {
                    "study": "Test2023Meg",
                    "report": helpers.report_rel("test2023meg"),
                },
                "cache_deps": {
                    "cache_root": other,
                    "complete": True,
                    "top_level": ["name=Test2023Meg-zzzz"],
                    "branches": ["name=Test2023Meg-zzzz/x=1+name=Sc-3-o"],
                    "owned": {
                        other: {"name=Test2023Meg-zzzz/x=1+name=Sc-3-o": {".": ["s"]}}
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    record = _run_failing_assembly(tmp_path)
    deps = record["cache_deps"]
    assert (
        deps["cache_root"] == cache_graph.cache_root_id(cache)
        and deps["complete"] is False
    )
    msg = "the other cache's references are dropped"
    assert deps["top_level"] == [] and deps["branches"] == [], msg
    assert deps["owned"][other], "the other cache's claims are kept"
    assert run_treeshake(tmp_path, cache).orphaned_branches == []
    assert branch.is_dir()


def _one_subject_events(**cols: object) -> pd.DataFrame:
    """A 1-subject sniff events frame (one Fmri row) carrying *cols*."""
    return pd.DataFrame([{"type": "Fmri", "subject": "S/sub000", **cols}])


def _labelled_summary(labels: list[str], field: str = "group") -> pd.DataFrame:
    return pd.DataFrame(
        [{"subject": f"S/sub{i:03d}", field: lab} for i, lab in enumerate(labels)]
    )


@pytest.mark.parametrize(
    "summary, events, rebuild",
    [
        pytest.param(
            _labelled_summary(["control"] * 6),
            _one_subject_events(group="control"),
            False,
            id="constant-label",
        ),
        pytest.param(  # only loaded events carry it: its cardinality is unknown
            pd.DataFrame({"subject": [f"S/sub{i:03d}" for i in range(6)]}),
            _one_subject_events(diagnosis="control"),
            True,
            id="label-absent-from-summary",
        ),
        pytest.param(
            pd.DataFrame({"subject": ["S/sub000"]}),
            _one_subject_events(),
            False,
            id="no-label",
        ),
        pytest.param(None, _one_subject_events(group="a"), True, id="no-summary"),
    ],
)
def test_should_rebuild_for_subject_label(
    summary: pd.DataFrame | None, events: pd.DataFrame, rebuild: bool
) -> None:
    assert runner._should_rebuild_for_subject_label(summary, events) is rebuild


def test_label_routing_query_stratifies_per_class() -> None:
    summary = _labelled_summary(["control"] * 6 + ["patient"] * 2)
    query = runner._label_routing_query(summary)
    assert query is not None
    picked = query_with_index(summary, query)
    msg = "up to 3 per class: a first-N slice of a cohort in order is single-class"
    assert picked.groupby("group").size().to_dict() == {"control": 3, "patient": 2}, msg


def test_label_routing_query_reads_diagnosis_or_group() -> None:
    summary = _labelled_summary(["a", "b"] * 3).assign(diagnosis="x")
    query = runner._label_routing_query(summary)
    msg = "a single-class diagnosis gives way to a varying group"
    assert query is not None and len(query_with_index(summary, query)) == 6, msg
    dx = _labelled_summary(["a", "b"] * 2, field="diagnosis")
    assert runner._label_routing_query(dx) is not None


def test_subject_label_prefers_diagnosis_over_group() -> None:
    # e.g. Cavanagh2019Erps: group is the data collection, diagnosis the cohort
    summary = _labelled_summary(["c1", "c2"] * 3).assign(
        diagnosis=["control", "mtbi", "tbi"] * 2
    )
    assert runner._subject_label_route(summary) == ("diagnosis", 3)


def test_label_routing_query_none_without_varying_label() -> None:
    assert runner._label_routing_query(None) is None
    assert runner._label_routing_query(_labelled_summary(["control"] * 4)) is None
    assert runner._label_routing_query(pd.DataFrame({"subject": ["S/a", "S/b"]})) is None


class _RoutingStudy:
    """Stand-in for ``ns.Study``: records each built query, serves canned data."""

    def __init__(
        self,
        config: dict[str, object],
        summary: pd.DataFrame,
        events: pd.DataFrame,
        built: list[str | None],
    ) -> None:
        query = config.get("query")
        assert query is None or isinstance(query, str)
        self._query = query
        self._summary = summary
        self._events = events
        self._built = built

    def study_summary(self, apply_query: bool = True) -> pd.DataFrame:
        return self._summary

    def run(self) -> pd.DataFrame:
        self._built.append(self._query)
        if self._query is None:
            return self._events
        picked = query_with_index(self._summary, self._query)["subject"]
        return self._events[self._events["subject"].isin(picked)]


def _patch_routing(
    monkeypatch: pytest.MonkeyPatch,
    summary: pd.DataFrame,
    events: pd.DataFrame,
    has_stimulus: bool = False,
) -> list[str | None]:
    """Route like the real router: a stimulus route when *has_stimulus*, else a
    label route once the events span >=2 classes, else metadata-only."""
    built: list[str | None] = []
    monkeypatch.setattr(
        runner.ns.Study,
        "model_validate",
        lambda config: _RoutingStudy(config, summary, events, built),
    )

    def select(
        ev: pd.DataFrame, name: str, *, speech_encoding: str = "stepwise_mapper"
    ) -> dict[str, object]:
        assert speech_encoding == "stepwise_mapper"
        if has_stimulus:
            return {"task": "stimulus"}
        field, n = _subject_label_route(ev)
        return (
            {"label": field, "n_subjects": ev.subject.nunique()}
            if n >= 2
            else {"data_quality": True}
        )

    monkeypatch.setattr(router, "select_data_config", select)
    return built


def test_route_labelled_study_resniffs_light_tier_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    summary = _labelled_summary(["control"] * 20 + ["patient"] * 20)
    built = _patch_routing(monkeypatch, summary, summary.assign(type="Eeg"))

    cfg = runner.route_study_config("S", study_folder=tmp_path)
    msg = "a 1-subject sniff, then 6 stratified subjects: never the 40-subject cohort"
    assert built[0] == "subject_index < 1" and None not in built and len(built) == 2, msg
    assert cfg == {"label": "group", "n_subjects": 6}


def test_route_stimulus_study_with_group_sniffs_one_subject(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    summary = _labelled_summary(["control", "patient"] * 10)
    built = _patch_routing(
        monkeypatch, summary, summary.assign(type="Eeg"), has_stimulus=True
    )

    runner.route_study_config("S", study_folder=tmp_path)

    assert built == ["subject_index < 1"]


def test_route_rebuilds_when_label_only_in_events(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    summary = pd.DataFrame({"subject": [f"S/sub{i:03d}" for i in range(4)]})
    events = summary.assign(
        type="Eeg", diagnosis=["control", "control", "patient", "patient"]
    )
    built = _patch_routing(monkeypatch, summary, events)

    runner.route_study_config("S", study_folder=tmp_path)

    assert built == ["subject_index < 1", None]


def test_route_event_only_diagnosis_not_masked_by_summary_group(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    summary = _labelled_summary(["c1", "c2"] * 4)
    events = summary.assign(type="Eeg", diagnosis=["control"] * 6 + ["patient"] * 2)
    built = _patch_routing(monkeypatch, summary, events)

    cfg = runner.route_study_config("S", study_folder=tmp_path)

    assert built == ["subject_index < 1", None]
    assert cfg == {"label": "diagnosis", "n_subjects": 8}


def test_route_explicit_query_skips_label_sniff(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    summary = _labelled_summary(["control", "patient"] * 3)
    built = _patch_routing(monkeypatch, summary, summary.assign(type="Eeg"))

    runner.route_study_config("S", study_folder=tmp_path, query="subject_index < 1")

    assert built == ["subject_index < 1"]


def test_cached_rerun_preserves_force_timings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_single_task_deps(monkeypatch, score_failures=[])
    report_kwargs: list[dict] = []

    def _capture(
        study_cls: object, validation: object, report_path: Path, **kwargs: object
    ) -> Path:
        report_kwargs.append(kwargs)
        Path(report_path).write_text("<html></html>", encoding="utf-8")
        return Path(report_path)

    monkeypatch.setattr(runner, "generate_report", _capture)

    def _run(infra: dict | None, stamp: str) -> dict:
        report_path = _run_task(tmp_path, stamp, infra=infra)
        return json.loads(record_path_for(report_path).read_text(encoding="utf-8"))

    first = _run({"mode": "force"}, "20260920T140311Z")
    forced = first["timings"]
    assert forced["mode"] == "force"
    msg = "a fresh measurement dates its block and record with one instant"
    assert (
        forced["recorded_at"] == first["generated_at"] == "2026-09-20T14:03:11+00:00"
    ), msg
    assert report_kwargs[0]["prior_timings"] is None
    assert report_kwargs[0]["generated_at"] == first["generated_at"]

    second = _run(None, "20260924T190311Z")
    assert second["timings"] != forced, "a cached run records its own timings"
    assert second["timings"]["mode"] == "cached"
    assert second["timings"]["recorded_at"] == second["generated_at"]
    assert second["generated_at"] == "2026-09-24T19:03:11+00:00"
    msg = "and compares the preceding same-config invocation"
    assert report_kwargs[1]["prior_timings"] == forced, msg


def test_cold_cached_invocation_keeps_new_subject_measurements(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_single_task_deps(monkeypatch, score_failures=[])
    measurements = iter(["first", "second"])

    def score(*args: tp.Any, **kwargs: tp.Any) -> tuple:
        measurement_id = next(measurements)
        kwargs["timings"].record("decoding", 1.0)
        scores = SimpleNamespace(
            attrs={
                "nr_subject_timings": json.dumps(
                    {"subject": {"measurement_id": measurement_id, "fit_s": 2.0}}
                )
            }
        )
        return None, None, scores, None, []

    monkeypatch.setattr(runner, "_run_scoring_chains", score)
    records = []
    for stamp in STAMPS[:2]:
        path = _run_task(tmp_path, stamp)
        records.append(json.loads(record_path_for(path).read_text("utf8")))
    assert (
        records[0]["timings"]["subject_compute"]["decoding"]["subject"]["measurement_id"]
        == "first"
    )
    assert (
        records[1]["timings"]["subject_compute"]["decoding"]["subject"]["measurement_id"]
        == "second"
    )


def test_elapsed_task_timing_includes_unphased_work(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_single_task_deps(monkeypatch, score_failures=[])
    clock = [0.0]
    monkeypatch.setattr(runner.time, "perf_counter", lambda: clock[0])

    def account(*args: tp.Any, **kwargs: tp.Any) -> list:
        clock[0] += 30.0
        return []

    monkeypatch.setattr(runner, "collect_slurm_timings", account)
    path = _report_path(tmp_path)
    _run_task(tmp_path, route_seconds=5.0)
    block = json.loads(record_path_for(path).read_text("utf8"))["timings"]
    assert block["total_s"] == 30.0
    assert block["accounted_s"] == 0.0
    assert block["overhead_s"] == 30.0
    assert block["phases"]["routing"] == 5.0


@pytest.mark.parametrize("enabled", [False, True])
def test_extractor_call_diagnostics_are_opt_in(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    enabled: bool,
) -> None:
    _stub_single_task_deps(monkeypatch, score_failures=[])
    calls = []

    def diagnostic() -> tp.Any:
        calls.append(True)
        return contextlib.nullcontext({"Feature": 2.0})

    monkeypatch.setattr(runner, "collect_extractor_timings", diagnostic)
    path = _report_path(tmp_path)
    _run_task(
        tmp_path,
        validation=helpers.TEST2023MEG_VALIDATION.model_copy(
            update={"timing_diagnostics": enabled}
        ),
    )
    assert bool(calls) is enabled
    assert json.loads(record_path_for(path).read_text("utf8"))["timings"][
        "extractors"
    ] == ({"Feature": 2.0} if enabled else {})


def test_route_study_config_returns_routed_dict(tmp_path: Path) -> None:
    config = neuralreport.route_study_config(
        "test2023meg", study_folder=tmp_path, cache_dir=tmp_path / ".cache"
    )

    assert isinstance(config, dict)
    assert config["study_name"] == "Test2023Meg"
    assert config["neuro"]["name"] == "MegExtractor"
    body = {k: v for k, v in config.items() if k != "study_name"}
    StudyValidation.model_validate(body)  # a plain, validatable config dict
    assert not (tmp_path / "configs").exists()
    config = neuralreport.route_study_config(
        "test2023meg",
        study_folder=tmp_path,
        cache_dir=tmp_path / ".cache",
        frequency=50.0,
        bandpass=(1.0, 20.0),
    )
    msg = "an explicit rate and band reach the router and override the preset"
    assert config["neuro"]["frequency"] == 50.0, msg
    assert config["neuro"]["filter"] == [1.0, 20.0], msg


def test_run_single_task_sets_chance_from_transformed_events(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_single_task_deps(monkeypatch, score_failures=[])
    rows = [
        dict(type="Meg", start=0.0, duration=60.0, filepath="x.fif"),
        *(
            dict(type="Stimulus", start=float(i), duration=0.1, code=i % 2)
            for i in range(1, 9)
        ),
        dict(type="Stimulus", start=1.0, duration=0.1, code=2),  # a duplicate onset
    ]
    events = pd.DataFrame(rows).assign(timeline="tl", subject="Test2023Meg/s1")
    monkeypatch.setattr(
        runner, "_load_events", lambda *a, **k: (events, None, None, tmp_path, [])
    )
    seen: dict[str, tp.Any] = {}
    monkeypatch.setattr(
        runner.verdict,
        "build_summary",
        lambda **k: seen.update(k) or {"verdict": "ok"},
    )
    validation = router.build_validation("Test2023Meg", "meg", "categorical")
    assert validation.events_transforms is not None
    assert any(t["name"] == "DropDuplicateOnsets" for t in validation.events_transforms)

    _run_task(tmp_path, validation=validation)

    msg = "the third class sits on a duplicate onset, dropped before scoring"
    assert seen["validation"].decoding.chance_level == pytest.approx(0.5), msg
    assert len(seen["scored_events"]) == len(events) - 1
    assert seen["events"] is events


def test_with_scored_chance_survives_a_failing_transform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Boom:
        def run(self, events: pd.DataFrame) -> pd.DataFrame:
            raise RuntimeError("boom")

    monkeypatch.setattr(runner, "_build_events_transforms", lambda v: [_Boom()])
    events = pd.DataFrame(
        dict(type="Stimulus", start=float(i), code=i % 3, subject="s1") for i in range(9)
    )
    validation = router.build_validation("Test2023Meg", "meg", "categorical")
    assert runner._with_scored_chance(validation, events) == (validation, None)


@pytest.mark.parametrize("with_tasks", [False, True])
def test_validate_study_applies_tier_time_decimation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_tasks: bool
) -> None:
    body: dict[str, tp.Any] = {
        "event_type": "Word",
        "decoding": {"time_decimation": 10},
        "tier": {"light": {"query": "subject_index < 3"}, "full": {"time_decimation": 1}},
    }
    if with_tasks:
        body["tasks"] = {"a": {"event_type": "Word"}}
    validation = StudyValidation.model_validate(body)
    seen: dict[str, int] = {}

    def _capture(**kwargs: tp.Any) -> Path:
        seen[kwargs["tier"]] = kwargs["validation"].decoding.time_decimation
        return kwargs["report_path"]

    monkeypatch.setattr(runner, "_resolve_study_class", lambda name: study.Study)
    monkeypatch.setattr(runner, "_run_single_task", _capture)
    for tier in ("light", "full"):
        runner.validate_study(
            name="Test2023Meg",
            output_dir=tmp_path,
            validation=validation,
            study_folder=tmp_path,
            tier=tier,
        )
    assert seen == {"light": 10, "full": 1}, "full decodes every sample"
