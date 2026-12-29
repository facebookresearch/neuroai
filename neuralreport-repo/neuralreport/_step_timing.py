# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Driver wall time per chain step, splitting a decoding / encoding phase.

A scoring chain (``Study -> [transforms] -> Segmenter -> Prepare ->
ScatterDataset``) is lazy: the steps only compute when the scatter enumerates
its branches, which pulls every upstream step through in one read before the
per-subject jobs are dispatched. Timing ``Chain.run()`` therefore yields a
single number. Instead, :func:`collect_step_timings` instruments the methods
where a step does its own work -- ``_run``, each item yielded by
``_run_batch``, and a scatter's ``_run_items`` / ``branches`` / ``gather`` --
on the exclusive :data:`STEPS` channel, so the labels partition the phase's
driver time. The lazy scatter carrier's read is timed as well: it waits for
submitted results before calling ``gather``. Queueing and worker execution
therefore land on the parent scatter label rather than untracked overhead.

Only the collecting process and thread are observed; threaded and forked
workers do not add their durations to the driver's wall-clock breakdown.
The lazy-wait hook relies on exca's private ``patterns._Gather`` carrier.
"""

import contextlib
import typing as tp

from exca.steps import patterns

from ._timing import Channel

STEPS = Channel("chain steps", exclusive=True)

_METHODS = ("_run", "_run_batch", "_run_items", "branches", "gather")


def _label(step: tp.Any) -> str | None:
    """Report label for *step*, or ``None`` to leave its time with the caller."""
    from exca.steps.base import Chain

    from neuralset.dataloader import Segmenter
    from neuralset.events.study import EventsTransform, Study, TimelineLoader

    from ._analysis import Analysis, Prepare, ScatterDataset

    if step is None or isinstance(step, Chain):
        return None
    if isinstance(step, (Study, TimelineLoader)):
        return "events loading"
    if isinstance(step, EventsTransform):
        return "events transforms"
    if isinstance(step, Segmenter):
        return "segmentation"
    if isinstance(step, Prepare):
        return "extractor preparation"
    if isinstance(step, ScatterDataset):
        return "scoring (dispatch + wait)"
    if isinstance(step, Analysis):
        return "scoring (inline)"
    return type(step).__name__


def _install(step_cls: type) -> None:
    """Instrument the compute methods *step_cls* uses, on the class defining each.

    exca's base ``Step`` methods stay untouched: subclasses' step flags are
    derived by identity against them, and their defaults (loop ``_run``, append
    to the carrier) do no work of their own.
    """
    from exca.steps.base import Step

    for name in _METHODS:
        owner = next((k for k in step_cls.__mro__ if name in k.__dict__), None)
        if owner is None or owner is object or owner is Step:
            continue
        STEPS.instrument(owner, name, _label, iterates=name == "_run_batch")


def _walk(step: tp.Any) -> tp.Iterator[tp.Any]:
    """Visit the executable graph once, using exca's memoized resolution.

    Resolution finalizes config just as execution does; exca rejects nonconvergent
    and self-containing resolutions. A shared child is not a graph cycle.
    """
    from exca.steps.base import Step
    from exca.steps.utils import nested_steps, resolved_step

    seen: set[int] = set()
    visiting: set[int] = set()

    def visit(node: tp.Any) -> tp.Iterator[tp.Any]:
        if not isinstance(node, Step):
            return
        key = id(node)
        if key in visiting:
            raise RuntimeError(f"Cycle in executable step graph at {type(node).__name__}")
        if key in seen:
            return
        visiting.add(key)
        try:
            resolved = resolved_step(node)
            if resolved is not node:
                yield from visit(resolved)
            else:
                yield node
                for child in nested_steps(node).values():
                    yield from visit(child)
            seen.add(key)
        finally:
            visiting.remove(key)

    yield from visit(step)


def _gather_label(carrier: tp.Any) -> str | None:
    return _label(getattr(carrier._gather, "__self__", None))


@contextlib.contextmanager
def collect_step_timings(*chains: tp.Any) -> tp.Iterator[dict[str, float]]:
    """``{label: seconds}`` of driver time per step of *chains* during the block.

    Labels group step classes (``events loading``, ``segmentation``, ``extractor
    preparation``, ``scoring (dispatch + wait)``...); unknown steps use their
    class name. The dict is filled in place. Executable ``_resolve_step`` graphs
    are finalized through exca's resolution helper before instrumentation.
    """
    with STEPS.collect(driver_only=True) as out:
        for chain in chains:
            for step in _walk(chain):
                _install(type(step))
        # exca's lazy carrier waits before gather, outside Scatter._run_items.
        STEPS.instrument(patterns._Gather, "__getitem__", _gather_label)
        yield out
