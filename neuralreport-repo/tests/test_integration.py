# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


from pathlib import Path

import pytest
from helpers import DISCOVERED

from neuralreport import _snapshots, cache_graph, runner
from neuralreport import treeshake as ts
from neuralreport._utils import record_path_for


@pytest.mark.integration
@pytest.mark.slow
def test_validate_study_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    study_folder = tmp_path / "study"

    report_path = runner.validate_study(
        name="Test2023Meg",
        output_dir=out_dir,
        validation=DISCOVERED["Test2023Meg"],
        study_folder=study_folder,
        cache_dir=out_dir / ".cache",
    )

    assert report_path.is_file()
    key, stamp = _snapshots.parse_report_stem(report_path.stem)
    assert key == "test2023meg" and stamp, "stamped with the run's instant"
    assert out_dir in report_path.parents, "under the served root, in a study folder"
    content = report_path.read_text("utf-8")
    assert "Test2023Meg" in content
    assert "neuralset" in content
    assert "Generated on" in content
    assert 'id="back-to-index" class="theme-toggle" href="../index.html"' in content

    assert record_path_for(report_path).is_file(), "a verdict record beside the report"
    assert (out_dir / ".cache").is_dir(), "the figure / parquet cache, colocated"


@pytest.mark.integration
@pytest.mark.slow
def test_treeshake_reclaims_only_computed_stale_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # real chains and exca layout: another writer scores C, then this run A, then B
    out_dir = tmp_path / "out"
    cache = (out_dir / ".cache").resolve()
    base = DISCOVERED["Test2023Meg"]

    def _validate(n_splits: int) -> Path:
        validation = base.model_copy(update={"cv": {"name": "Cv", "n_splits": n_splits}})
        return runner.validate_study(
            name="Test2023Meg",
            output_dir=out_dir,
            validation=validation,
            study_folder=tmp_path / "study",
            cache_dir=cache,
        )

    def _branches() -> set[str]:
        (snapshot,) = _snapshots.latest_study_snapshots(out_dir, "test2023meg")
        return set(snapshot.record["cache_deps"]["branches"])

    with monkeypatch.context() as m:  # C: same cache, no ownership record, no report
        m.setattr(cache_graph, "claim_written_branches", lambda *a, **k: {})
        report_c = _validate(4)
    c_branches = _branches()
    record_path_for(report_c).unlink()
    report_c.unlink()
    assert c_branches and not cache_graph.read_owned_branches(out_dir, cache)

    report_a = _validate(2)
    a_branches = _branches()
    report_b = _validate(3)
    b_branches = _branches()
    assert a_branches and b_branches, "each config writes per-subject branches"
    assert not a_branches & b_branches, "a config change writes new branch folders"
    assert not c_branches & (a_branches | b_branches)
    assert set(cache_graph.read_owned_branches(out_dir, cache)) == a_branches | b_branches
    assert not (cache / "index").exists(), "nothing per-report in the cache"
    recorded = a_branches | b_branches | c_branches
    msg = "recorded branches are the outermost reclaim units treeshake enumerates"
    assert not any(
        o != i and i.startswith(o + "/") for o in recorded for i in recorded
    ), msg
    study_dirs = {cache / b.split("/", 1)[0] for b in recorded}
    enumerated = {
        b.path.relative_to(cache).as_posix()
        for d in study_dirs
        for b in ts.enumerate_subject_branches(d)
    }
    assert enumerated == recorded, msg
    report = ts.run_treeshake(out_dir, cache)
    rel = {b.path.relative_to(cache).as_posix() for b in report.orphaned_branches}
    assert rel == a_branches, "exactly the stale branches this run computed"
    unowned = {
        b.path.relative_to(cache).as_posix() for b in report.unowned_stale_branches
    }
    assert unowned == c_branches, "not the other writer's, which pre-existed"
    (superseded,) = report.superseded_snapshots
    msg = "B superseded A: A's report and record go with the branches only A used"
    assert superseded.files == [report_a, record_path_for(report_a)], msg
    moves = ts.plan_quarantine(report, cache)
    assert {m.kind for m in moves} == {"orphaned_branch", "superseded_snapshot"}
    applied = ts.apply_quarantine(
        moves,
        cache,
        output_dir=out_dir,
        quarantine_dir=cache / ts.DEFAULT_QUARANTINE_DIRNAME,
        writers_stopped=True,
    )
    assert len(applied) == len(a_branches) + len(superseded.files)
    assert all(not (cache / b).exists() for b in a_branches)
    assert not report_a.exists() and report_b.is_file()
    msg = "quarantined branches leave the carried-forward record"
    assert set(cache_graph.read_owned_branches(out_dir, cache)) == b_branches, msg
    assert all((cache / b).is_dir() for b in b_branches | c_branches)
    assert cache_graph._current_sink.get() is None, "each task's claims dropped with it"
    rerun = _validate(3)
    assert rerun.is_file()
    msg = "B renders from its untouched cache: a fresh snapshot, nothing re-created"
    stem = _snapshots.parse_report_stem
    assert stem(rerun.stem)[0] == stem(report_b.stem)[0], msg
    assert _branches() == b_branches, msg
    assert cache_graph.claim_written_branches(cache) == {}, msg
