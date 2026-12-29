# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Wall-clock primitives for report timing.

A :class:`Channel` accumulates seconds per label while a :meth:`Channel.collect`
block is open. Work is attributed with :meth:`Channel.span`, :meth:`Channel.timed`
or :meth:`Channel.instrument` (runtime decoration of a neuralset / exca method).

An *exclusive* channel credits nested spans to the inner label only; an inclusive
channel lets each span keep its full duration. Each accumulator has independent
per-thread accounting, so separate channels and nested collectors with distinct
accumulators do not subtract from one another.

The active accumulator is process-wide rather than a ``ContextVar``: neuralset
prepares cluster extractors in a ``ThreadPoolExecutor``, whose threads do not
inherit the caller's context. Collectors may nest in their owner thread, but must
not overlap across threads.
"""

from __future__ import annotations

import contextlib
import functools
import os
import threading
import time
import typing as tp
import uuid
import weakref

Label = str | tp.Callable[[tp.Any], str | None] | None

# Wrappers carry only an identifier; live locks and thread state never serialize.
_CHANNELS: weakref.WeakValueDictionary[str, Channel] = weakref.WeakValueDictionary()


class Stopwatch:
    """Elapsed seconds of a :func:`stopwatch` / :meth:`Channel.span` block."""

    __slots__ = ("start", "seconds", "_child")

    def __init__(self) -> None:
        self.start = time.perf_counter()
        self.seconds = 0.0
        self._child = 0.0


@contextlib.contextmanager
def stopwatch() -> tp.Iterator[Stopwatch]:
    """Time a block; ``.seconds`` is set when it exits (also on error)."""
    sw = Stopwatch()
    try:
        yield sw
    finally:
        sw.seconds = time.perf_counter() - sw.start


def _resolve_label(label: Label, args: tuple[tp.Any, ...]) -> str | None:
    if callable(label):
        return label(args[0]) if args else None
    return label


def _timed_call(
    fn: tp.Callable,
    channel_id: str,
    label: Label,
    args: tuple[tp.Any, ...],
    kwargs: dict[str, tp.Any],
) -> tp.Any:
    channel = _CHANNELS.get(channel_id)
    if channel is None or not channel._recording():
        return fn(*args, **kwargs)
    with channel.span(_resolve_label(label, args)):
        return fn(*args, **kwargs)


def _timed_iter(
    fn: tp.Callable,
    channel_id: str,
    label: Label,
    args: tuple[tp.Any, ...],
    kwargs: dict[str, tp.Any],
) -> tp.Iterator[tp.Any]:
    channel = _CHANNELS.get(channel_id)
    if channel is None or not channel._recording():
        yield from fn(*args, **kwargs)
        return
    name = _resolve_label(label, args)
    with channel.span(name):
        iterator = iter(fn(*args, **kwargs))
    while True:
        if not channel._recording():
            yield from iterator
            return
        with channel.span(name):
            try:
                value = next(iterator)
            except StopIteration:
                return
        yield value


def _decorate(
    fn: tp.Callable, *, channel_id: str, label: Label, iterates: bool
) -> tp.Callable:
    if iterates:

        @functools.wraps(fn)
        def timed_iter(*args: tp.Any, **kwargs: tp.Any) -> tp.Iterator[tp.Any]:
            yield from _timed_iter(fn, channel_id, label, args, kwargs)

        wrapped: tp.Callable = timed_iter
    else:

        @functools.wraps(fn)
        def timed_call(*args: tp.Any, **kwargs: tp.Any) -> tp.Any:
            return _timed_call(fn, channel_id, label, args, kwargs)

        wrapped = timed_call
    marks = set(getattr(fn, "_nr_channels", ())) | {channel_id}
    wrapped._nr_channels = frozenset(marks)  # type: ignore[attr-defined]
    return wrapped


class Channel:
    """Per-label seconds for one kind of work (phases, steps, prepare...)."""

    def __init__(self, name: str, *, exclusive: bool) -> None:
        self.name = name
        self.exclusive = exclusive
        self._id = uuid.uuid4().hex
        self._lock = threading.Lock()
        self._active: dict[str, float] | None = None
        self._owner: tuple[int, int] | None = None
        self._collector_owner: tuple[int, int] | None = None
        self._local = threading.local()
        _CHANNELS[self._id] = self

    def _recording(self) -> bool:
        if self._active is None:
            return False
        if self._collector_owner is not None and self._collector_owner[0] != os.getpid():
            return False
        return self._owner is None or self._owner == (os.getpid(), threading.get_ident())

    @contextlib.contextmanager
    def collect(
        self, into: dict[str, float] | None = None, *, driver_only: bool = False
    ) -> tp.Iterator[dict[str, float]]:
        """Accumulate into *into* (or a fresh dict) for the block.

        Same-thread nested collectors temporarily replace the active accumulator;
        enclosing spans keep their own duration, without subtracting spans from a
        distinct accumulator. Reusing *into* shares exclusive accounting. Finish
        worker spans before leaving the block. Overlapping collectors in other
        threads are rejected. Forked workers ignore inherited collectors before
        touching the driver's lock and cannot open a collection over them.

        With *driver_only*, only the collecting process and thread contribute;
        worker durations are covered by the driver's dispatch/wait spans.
        """
        owner = os.getpid(), threading.get_ident()
        if self._collector_owner is not None and self._collector_owner[0] != owner[0]:
            raise RuntimeError(f"{self.name} collection cannot start in a forked worker")
        out = into if into is not None else {}
        with self._lock:
            if self._collector_owner is not None and self._collector_owner != owner:
                raise RuntimeError(
                    f"{self.name} collectors cannot overlap across threads"
                )
            previous = self._active, self._owner, self._collector_owner
            self._active = out
            self._owner = owner if driver_only else None
            self._collector_owner = owner
        try:
            yield out
        finally:
            if os.getpid() == owner[0]:
                with self._lock:
                    self._active, self._owner, self._collector_owner = previous

    @contextlib.contextmanager
    def span(self, label: str | None) -> tp.Iterator[Stopwatch]:
        """Time the block under *label*; ``None`` leaves it with the caller."""
        sw = Stopwatch()
        active = self._active
        if active is None or label is None or not self._recording():
            try:
                yield sw
            finally:
                sw.seconds = time.perf_counter() - sw.start
            return
        pid = os.getpid()
        frames: list[tuple[dict[str, float], Stopwatch]] = (
            self._local.__dict__.setdefault("frames", [])
        )
        frames.append((active, sw))
        try:
            yield sw
        finally:
            frames.pop()
            sw.seconds = time.perf_counter() - sw.start
            if os.getpid() == pid:
                own = sw.seconds
                if self.exclusive:
                    for accumulator, parent in reversed(frames):
                        if accumulator is active:
                            parent._child += sw.seconds
                            break
                    own -= sw._child
                with self._lock:
                    active[label] = active.get(label, 0.0) + own

    def timed(self, label: Label, *, iterates: bool = False) -> tp.Callable:
        """Decorator: time each call under *label*.

        *label* is a string, or a callable of the first argument (the instance,
        for a method) returning the label or ``None``. With *iterates*, the call
        returns an iterator and each ``next`` is timed instead. Wrappers do not
        retain the Channel: keep it alive while collecting. In a fresh worker
        process their identifier is absent, so the original method runs untimed.
        """
        return functools.partial(
            _decorate, channel_id=self._id, label=label, iterates=iterates
        )

    def instrument(
        self, cls: type, name: str, label: Label, *, iterates: bool = False
    ) -> bool:
        """Apply :meth:`timed` to ``cls.<name>`` in place (idempotent).

        Only a method *cls* defines itself is wrapped; returns whether it was.
        """
        original = cls.__dict__.get(name)
        if original is None or not callable(original):
            return False
        if self._id in getattr(original, "_nr_channels", ()):
            return False
        setattr(cls, name, self.timed(label, iterates=iterates)(original))
        return True
