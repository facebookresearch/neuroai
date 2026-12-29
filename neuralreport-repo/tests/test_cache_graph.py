# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import contextvars
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from exca.cachedict import CacheDict
from helpers import scatter_like_chain

from neuralreport import cache_graph

_SCATTER_UID = "- name: Prepare\n- name: ScatterDataset\n  over: subject\n"


def _mk_step(folder: Path, uid_yaml: str) -> Path:
    """An exca step folder: identity file + an (empty) ``cache/``."""
    (folder / "cache").mkdir(parents=True)
    (folder / "uid.yaml").write_text(uid_yaml, encoding="utf-8")
    return folder


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def test_reduce_folder(tmp_path: Path) -> None:
    cache = (tmp_path / ".cache").resolve()
    top_level = "fmri=True,type=_RenderSectionStep,study=Allen2022"
    assert cache_graph.reduce_folder(cache / top_level / "cache", cache) == (
        top_level,
        None,
    )
    # the branch: a config-keyed step folder whose (truncated) name need not carry
    # ``over``, identified by its uid.yaml listing the scatter step
    step = cache / "name=S-1-a" / "name=Prepare-1-b" / "x=1+name=Sc+name=Analysis-4-c"
    _mk_step(step, _SCATTER_UID + "- name: Analysis\n")
    assert cache_graph.reduce_folder(step / "cache", cache) == (
        "name=S-1-a",
        "name=S-1-a/name=Prepare-1-b/x=1+name=Sc+name=Analysis-4-c",
    )
    step = _mk_step(cache / "name=S-1-a" / "name=Prepare-1-b", "- name: Prepare\n")
    msg = "a non-scatter step is not a branch"
    assert cache_graph.reduce_folder(step / "cache", cache) == ("name=S-1-a", None), msg
    other = cache / "name=S-1-a" / "other" / "cache"
    other.mkdir(parents=True)
    assert cache_graph.reduce_folder(other, cache)[1] is None, "no identity file"
    _mk_step(cache / "name=T-1-a", _SCATTER_UID)
    msg = "a top-level step is never a branch"
    assert cache_graph.reduce_folder(cache / "name=T-1-a" / "cache", cache)[1] is None, (
        msg
    )
    outside = tmp_path / "elsewhere" / "x"
    assert cache_graph.reduce_folder(outside, cache) == (None, None), "outside the cache"
    outer = _mk_step(cache / "name=S-2-a" / "x=1+name=Sc-3-a", _SCATTER_UID)
    inner = _mk_step(outer / "x=1+name=Analysis-4-b", _SCATTER_UID + "- name: A\n")
    msg = "a branch-shaped body step nested in a branch reduces to the outer one"
    assert cache_graph.reduce_folder(inner / "cache", cache)[1] == (
        "name=S-2-a/" + outer.name
    ), msg


def test_record_cache_usage(tmp_path: Path) -> None:
    cache = (tmp_path / ".cache").resolve()
    cache.mkdir()
    original = CacheDict.__init__
    with cache_graph.record_cache_usage(cache):
        assert CacheDict.__init__ is not original, "patched while active"
        deps = cache_graph.snapshot_dependencies(cache)
    assert CacheDict.__init__ is original, "restored on exit"
    assert deps == {"top_level": [], "branches": []}, "nothing touched"
    branch = _mk_step(cache / "name=Kept2020-aaaa" / "x=1+name=Sc-3-x", _SCATTER_UID)
    # memoised across run() calls: constructed before the scope
    cd: CacheDict = CacheDict(
        folder=cache / "name=Reused-bbbb" / "cache", keep_in_ram=True
    )
    with cache_graph.record_cache_usage(cache):
        CacheDict(folder=cache / "name=Kept2020-aaaa" / "cache", keep_in_ram=True)
        CacheDict(folder=branch / "cache", keep_in_ram=True)
        CacheDict(folder=tmp_path / "other" / "cache", keep_in_ram=True)
        _ = "missing" in cd  # __contains__ triggers a folder read
        deps = cache_graph.snapshot_dependencies(cache)
    msg = "a study's top-level cache, and a reused one accessed in the scope"
    assert deps["top_level"] == ["name=Kept2020-aaaa", "name=Reused-bbbb"], msg
    msg = "the per-subject scatter branch; a cache outside the root is ignored"
    assert deps["branches"] == ["name=Kept2020-aaaa/x=1+name=Sc-3-x"], msg


def test_claims_branch_this_run_computed(tmp_path: Path) -> None:
    cache = (tmp_path / ".cache").resolve()
    with cache_graph.record_cache_usage(cache):
        scatter_like_chain(cache).run()
        deps = cache_graph.snapshot_dependencies(cache)
        claimed = cache_graph.claim_written_branches(cache)
    assert sorted(claimed) == deps["branches"] and len(claimed) == 1
    ((rel, steps),) = claimed.items()
    branch = cache / rel
    msg = "the computed items are exactly the branch's entries, per step folder"
    assert steps == {".": cache_graph.cache_entry_keys(branch)} and steps["."], msg
    assert cache_graph.is_owned_branch(branch, steps)
    assert {p.name for p in branch.iterdir()} <= {
        "cache",
        "uid.yaml",
        "full-uid.yaml",
        "config.yaml",
        "inflight.db",
    }, "nothing is written into the exca folder itself"
    cd: CacheDict = CacheDict(folder=branch / "cache")
    with cd.write():
        cd["foreign-key"] = np.zeros(2)
    msg = "another writer's entry: no longer wholly ours"
    assert not cache_graph.is_owned_branch(branch, steps), msg


def test_preexisting_branch_only_read_is_not_claimed(tmp_path: Path) -> None:
    cache = (tmp_path / ".cache").resolve()
    scatter_like_chain(cache).run()  # another writer, outside any recording scope
    with cache_graph.record_cache_usage(cache):
        scatter_like_chain(cache).run()  # a pure cache hit: nothing dispatched
        deps = cache_graph.snapshot_dependencies(cache)
        claimed = cache_graph.claim_written_branches(cache)
    assert len(deps["branches"]) == 1, "a cache hit is a dependency of the report"
    assert claimed == {}, "but not computed by it"
    assert not cache_graph.is_owned_branch(cache / deps["branches"][0], {})


def test_foreign_nested_step_with_same_uids_is_not_owned(tmp_path: Path) -> None:
    cache = (tmp_path / ".cache").resolve()
    with cache_graph.record_cache_usage(cache):
        scatter_like_chain(cache).run()
        ((rel, steps),) = cache_graph.claim_written_branches(cache).items()
    branch = cache / rel
    keys = cache_graph.cache_entry_keys(branch)
    assert keys and cache_graph.is_owned_branch(branch, steps)
    nested = _mk_step(branch / "x=1+name=Analysis-4-theirs", _SCATTER_UID)
    cd: CacheDict = CacheDict(folder=nested / "cache")
    with cd.write():
        for key in keys:
            cd[key] = np.zeros(2)
    msg = "exca keeps item uids through a body's steps: a flattened check would pass"
    assert cache_graph.cache_entry_keys(nested) == keys, msg
    assert not cache_graph.is_owned_branch(branch, steps), msg
    empty = _mk_step(branch / "x=1+name=Other-4-empty", _SCATTER_UID)
    msg = "even an empty unclaimed cache folder blocks the branch"
    assert not cache_graph.is_owned_branch(
        branch, {**steps, _rel(nested, branch): keys}
    ), msg
    assert cache_graph.is_owned_branch(
        branch, {**steps, _rel(nested, branch): keys, _rel(empty, branch): set()}
    )


def test_dispatch_claims_are_scoped_to_one_task(tmp_path: Path) -> None:
    cache = (tmp_path / ".cache").resolve()
    claims = []
    for coeff in (2.0, 3.0):  # two sequential report tasks
        sink: cache_graph.DispatchSink = {}
        with cache_graph.record_cache_usage(cache, dispatches=sink):  # scoring phase
            scatter_like_chain(cache, coeff=coeff).run()
        with cache_graph.record_cache_usage(cache, dispatches=sink):  # report phase
            claims.append(cache_graph.claim_written_branches(cache))
        assert cache_graph._current_sink.get() is None
    first, second = claims
    msg = "a task's sink spans its scoring and report scopes"
    assert len(first) == len(second) == 1, msg
    assert set(first).isdisjoint(second), "each task claims only its own items"
    msg = "nothing is kept: outside any scope, nothing is claimable"
    assert cache_graph.claim_written_branches(cache) == {}, msg


def test_concurrent_tasks_claim_only_their_own_items(tmp_path: Path) -> None:
    cache = (tmp_path / ".cache").resolve()
    both_in_scope = threading.Barrier(2)
    both_ran = threading.Barrier(2)

    def _task(coeff: float) -> dict:
        with cache_graph.record_cache_usage(cache, dispatches={}):
            both_in_scope.wait()  # both scopes (and sinks) live at once
            scatter_like_chain(cache, coeff=coeff).run()
            both_ran.wait()  # both dispatched before either claims
            return cache_graph.claim_written_branches(cache)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(_task, (2.0, 3.0))
    assert len(first) == len(second) == 1
    msg = "each scope's sink receives only what its own context dispatched"
    assert set(first).isdisjoint(second), msg


def test_dispatch_from_an_unscoped_thread_is_not_recorded(tmp_path: Path) -> None:
    cache = (tmp_path / ".cache").resolve()
    sink: dict = {}
    with cache_graph.record_cache_usage(cache, dispatches=sink):
        bare = threading.Thread(target=scatter_like_chain(cache, coeff=2.0).run)
        bare.start()
        bare.join()
        assert sink == {}, "a thread without the task's context records nothing"
        ctx = contextvars.copy_context()
        copied = threading.Thread(
            target=ctx.run, args=(scatter_like_chain(cache, coeff=3.0).run,)
        )
        copied.start()
        copied.join()
        msg = "one started with the context copied reaches the task's sink"
        assert len(cache_graph.claim_written_branches(cache)) == 1, msg


def test_nested_scope_reuses_an_empty_enclosing_sink(tmp_path: Path) -> None:
    cache = (tmp_path / ".cache").resolve()
    outer: dict = {}
    with cache_graph.record_cache_usage(cache, dispatches=outer):
        with cache_graph.record_cache_usage(cache):  # nested, no explicit sink
            scatter_like_chain(cache).run()
        msg = "a nested scope shares the enclosing sink, even an empty one"
        assert outer, msg
        assert len(cache_graph.claim_written_branches(cache)) == 1
