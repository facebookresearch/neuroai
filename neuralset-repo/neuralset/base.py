# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import ast
import collections
import importlib.util
import inspect
import io
import logging
import math
import pprint
import shlex
import tokenize
import typing as tp
from pathlib import Path
from urllib.parse import urlparse

import exca
import exca.steps
import numpy as np
import pydantic
import yaml
from exca.cachedict import DumpContext
from packaging.requirements import Requirement

PathLike = str | Path


# # # # # CONFIGURE LOGGER # # # # #
logger = logging.getLogger("neuralset")
_handler = logging.StreamHandler()
_formatter = logging.Formatter(
    "%(asctime)s - %(levelname)s - %(name)s:%(lineno)d - %(message)s", "%Y-%m-%d %H:%M:%S"
)
_handler.setFormatter(_formatter)
logger.addHandler(_handler)
logger.setLevel(logging.INFO)
# # # # # CONFIGURED LOGGER # # # # #


def _int_cast(v: tp.Any) -> tp.Any:
    """casts integers to string"""
    if isinstance(v, int):
        return str(v)
    return v


StrCast = tp.Annotated[str, pydantic.BeforeValidator(_int_cast)]
"""String field that also accepts an int, e.g. a ``subject`` that pandas read as int."""


def _coerce_spec(v: tp.Any) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        for key, val in v.items():
            if not isinstance(key, str) or not isinstance(val, str):
                raise TypeError(
                    f"spec keys and values must be strings, got {key!r}: {val!r}"
                )
        return "&".join(f"{k}={v[k]}" for k in sorted(v))
    raise TypeError(f"spec must be a dict[str, str], got {type(v).__name__}")


FmriSpec = tp.Annotated[str, pydantic.BeforeValidator(_coerce_spec)]
"""Variant parameters encoded as sorted ``key=value&...`` string.

Accepts a ``dict[str, str]`` on input and auto-encodes it::

    spec={"registration": "msmall", "resolution": "1.6mm"}
    # stored as "registration=msmall&resolution=1.6mm"
"""


def validate_query(query: str) -> str:
    """Ensure a pandas query string is a valid Python expression.

    Examples
    --------
    >>> validate_query("index >= 0")
    'index >= 0'
    >>> validate_query("type in ['Word', 'Audio']")
    "type in ['Word', 'Audio']"

    Raises
    ------
    ValueError
        If the query is not valid Python expression syntax, or if it
        contains ``@`` references to local variables (fragile when the
        query is defined far from its execution site).
    """
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(query).readline))
    except (SyntaxError, tokenize.TokenError):  # reported by ast.parse below
        tokens = []
    if any(tok.exact_type == tokenize.AT for tok in tokens):
        raise ValueError(
            f"Query '{query}' uses '@' to reference local variables. "
            "This is not supported because the query may be evaluated in a "
            "different scope from where it was defined."
        )
    try:
        ast.parse(query, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Query '{query}' is not valid: {exc}") from exc
    return query


Query = tp.Annotated[str, pydantic.AfterValidator(validate_query)]
"""Validated pandas query string.

Use as a Pydantic field type to automatically check syntax on construction::

    class MyModel(pydantic.BaseModel):
        query: Query               # required valid query
        query: Query | None = None # optional query, None means "no filter"
"""

CACHE_FOLDER = Path.home() / ".cache/neuralset/"
CACHE_FOLDER.mkdir(parents=True, exist_ok=True)


class MissingRequirementError(ModuleNotFoundError):
    """Optional packages a class lists in its ``requirements`` are not installed."""


class NamedModel(exca.helpers.DiscriminatedModel, discriminator_key="name"):
    @property
    def name(self) -> str:  # for compatibility
        return self.__class__.__name__


class BaseModel(pydantic.BaseModel):
    """Base pydantic model with extra=forbid and nicer print"""

    model_config = pydantic.ConfigDict(protected_namespaces=(), extra="forbid")

    def __repr__(self) -> str:
        data = self.model_dump()
        return f"{self.__class__.__name__}(**\n{pprint.pformat(data, indent=2)}\n)"


class _Module(BaseModel):
    requirements: tp.ClassVar[tuple[str, ...]] = ()

    @classmethod
    def _check_requirements(cls) -> None:
        """Verify that all packages listed in ``requirements`` are importable.

        Raises :class:`MissingRequirementError` (a ``ModuleNotFoundError``) with a
        copy-pasteable ``pip install`` command when one or more packages are missing.
        """
        # pip name → importable name, for packages where they differ
        import_names = {
            "pillow": "PIL",
            "scikit-image": "skimage",
            "opencv-python": "cv2",
            "datalad-installer": "datalad_installer",
            "openneuro-py": "openneuro",
            "pybids": "bids",
            "nemar-py": "nemar",
            "sonar-space": "sonar",
        }
        missing = []
        for req in cls.requirements:
            if "://" in req:
                # VCS URL, not PEP 508: #egg= fragment, else last path segment
                parsed = urlparse(req.split("+", 1)[-1])
                name = parsed.path.rsplit("/", 1)[-1].split("@")[0].removesuffix(".git")
                for part in parsed.fragment.split("&"):
                    if part.startswith("egg="):
                        name = part.split("=", 1)[-1]
                        break
            else:
                name = Requirement(req).name
            spec_name = import_names.get(name, name.replace("-", "_"))
            try:
                found = importlib.util.find_spec(spec_name) is not None
            except (ModuleNotFoundError, ValueError):
                found = False
            if not found:
                missing.append(req)
        if missing:
            raise MissingRequirementError(
                f"{cls.__name__} requires packages that are not installed.\n"
                f"  pip install {' '.join(shlex.quote(m) for m in missing)}"
            )

    @classmethod
    def _exclude_from_cls_uid(cls) -> list[str]:
        return []

    @tp.final
    def __post_init__(self) -> None:
        """Not for subclasses: use pydantic's ``model_post_init``."""

    @classmethod
    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        # prepend superclass requirements
        reqs = tuple(x.strip() for x in cls.requirements)
        for base in cls.__bases__:
            breqs = getattr(base, "requirements", ())
            if breqs is not cls.requirements:
                reqs = breqs + reqs
        cls.requirements = tuple(dict.fromkeys(reqs))

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: tp.Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        exc_tag = "_exclude_from_cls_uid"
        if exc_tag in getattr(cls, "__private_attributes__", {}):
            msg = f"Class {cls.__name__!r} cannot have a private attr {exc_tag!r} "
            msg += f"(ignored as such): use a method `def {exc_tag}(cls) -> list[str]` "
            msg += f"instead (defined in module: {cls.__module__})"
            raise TypeError(msg)

    @classmethod
    def _can_be_instantiated(cls) -> bool:
        return not cls.__name__.startswith(("Base", "_"))


class Frequency(float):
    """Sampling rate in Hz (a ``float``), with second/sample conversions.

    Samples partition time into half-open bins ``[k / f, (k + 1) / f)``.
    See :meth:`to_ind` for ``"count"`` vs ``"bin"`` modes.

    Examples
    --------
    >>> freq = Frequency(1.0)
    >>> freq.to_ind(1.6)              # count -> nearest sample count
    2
    >>> freq.to_ind(1.6, mode="bin")  # bin -> [1, 2)
    1
    >>> freq.to_sec(2)
    2.0
    """

    @tp.overload
    def to_ind(
        self, seconds: float, *, mode: tp.Literal["count", "bin"] = "count"
    ) -> int: ...

    @tp.overload
    def to_ind(
        self,
        seconds: np.ndarray,
        *,
        mode: tp.Literal["count", "bin"] = "count",
    ) -> np.ndarray: ...

    def to_ind(
        self,
        seconds: tp.Any,
        *,
        mode: tp.Literal["count", "bin"] = "count",
    ) -> tp.Any:
        """Convert seconds to a sample count or bin index.

        Parameters
        ----------
        seconds : float or np.ndarray
            Time in seconds.
        mode : {"count", "bin"}, default "count"
            - ``"count"``: nearest integer (``round``), for durations and
              own-grid offsets.
            - ``"bin"``: half-open bin containing a continuous offset (``floor``).
        """
        if mode == "count":
            if isinstance(seconds, np.ndarray):
                return np.round(seconds * self).astype(int)
            return int(round(seconds * self))
        if mode == "bin":
            scaled = seconds * self + 1e-6  # float noise at high f / long runs
            if isinstance(seconds, np.ndarray):
                return np.floor(scaled).astype(int)
            return math.floor(scaled)
        raise ValueError(f"Unknown mode={mode!r}, expected 'count' or 'bin'")

    @tp.overload
    def to_sec(self, index: int) -> float: ...

    @tp.overload  # noqa
    def to_sec(self, index: np.ndarray) -> np.ndarray:  # noqa
        ...

    def to_sec(self, index: tp.Any) -> tp.Any:  # noqa
        """Convert a sample index to a time in seconds."""
        return index / self

    @staticmethod
    def _yaml_representer(dumper, data):
        "Represents Frequency instances as floats in yamls"
        return dumper.represent_scalar("tag:yaml.org,2002:float", str(float(data)))


def _linear_resample(
    data: np.ndarray, frequency: float, new_frequency: float
) -> np.ndarray:
    """``data`` resampled along its last (time) axis to one sample per bin of
    ``new_frequency`` over the same duration, interpolated linearly between bin
    centers; the edge samples extend to the edges."""
    n_samples = data.shape[-1]
    n_new = Frequency(new_frequency).to_ind(n_samples / frequency)
    # new bin centers, in samples of the input
    positions = (np.arange(n_new) + 0.5) * frequency / new_frequency - 0.5
    positions = np.clip(positions, 0, n_samples - 1)
    left = positions.astype(int)
    right = left + (positions > left)  # exact hits ignore a NaN right neighbour
    weights = (positions - left).astype(np.float32)
    out = data[..., left] * (1 - weights)
    out += data[..., right] * weights
    return out


_UNSET_START = float("inf")

_TA = tp.TypeVar("_TA", bound="TimedArray")


@DumpContext.register
class TimedArray:
    """Numpy array annotated with time metadata.

    Carries ``frequency``, ``start``, ``duration``, and an optional
    ``header`` dict for domain-specific attributes (channel names,
    electrode positions, space info). Time is always the last dimension
    (when ``frequency > 0``): slot ``k`` is the bin
    ``[start + k / frequency, start + (k + 1) / frequency)``.

    ``+=`` places added data on the contiguous bins closest to its
    midpoint (ties go right), and ``overlap`` returns the slice a
    window ``+=`` reads::

        # 1 Hz window [0, 2) -> bins [0, 1) and [1, 2)
        #   point at 1.8                    -> data [0, 1]  (inside [1, 2))
        #   span [0.8, 1.8)                 -> data [0, 1]  (midpoint 1.3 -> [1, 2))
        #   1-sample array at start=0.8     -> data [0, 1]  (matches span)

    .. admonition:: Design rationale

       Attaching ``frequency`` and ``start`` to the array lets extractors
       handle time slicing uniformly — whether the data is a time series
       (``frequency > 0``, slicing by sample indices) or a single static
       representation (``frequency == 0``, no time dimension).
       Slicing and ``+=`` handle time alignment automatically (resampling
       and shifting to a common grid). Data can be backed by memmap for
       fast access without loading full arrays into memory.
    """

    _INIT_PARAMS: tp.ClassVar[dict[type[tp.Any], tuple[str, ...]]] = {}

    def __init__(
        self,
        *,  # forbid positional
        frequency: float,
        start: float,
        data: np.ndarray | None = None,
        duration: float | None = None,
        aggregation: tp.Literal["sum", "mean", "single"] | None = None,
        header: dict[str, tp.Any] | None = None,
    ) -> None:
        """
        Parameters
        ----------
        frequency : float
            Sampling frequency of the data. If >0, the last dimension
            of the data is time; if 0 the data has no time dimension.
        start : float
            Start time of the data in seconds.
        data : optional array
            If provided, the data with time as last dimension (when
            frequency > 0).
        duration : optional float
            Duration of the data. If ``data`` is also provided and
            ``frequency > 0``, the last dimension is checked for
            consistency. If ``data`` is not provided, shape is inferred
            from the first data added.
        aggregation : "sum", "mean", "single" or None
            Aggregation mode on the time domain when adding to the timed
            array. ``"single"`` raises if any output sample receives a
            second contribution. None leaves it to the context: ``"sum"``
            when adding to this array, the extractor's ``aggregation``
            when an extractor combines the arrays it yields.
        header : optional dict
            Domain-specific attributes (channel names, electrode
            positions, space info, etc.) persisted alongside the data.
        """
        self.frequency = Frequency(frequency)
        self.start = start
        self.aggregation = aggregation
        self.header = header
        exp_size = 0
        if duration is not None and duration < 0:
            raise ValueError(f"duration should be None or >=0, got {duration}")

        if data is None:
            if duration is None:
                raise ValueError("Missing data or duration")
            # empty data (size 0), shaped by the first __iadd__
            if not frequency:
                data = np.zeros((0,))
            else:
                exp_size = max(1, self.frequency.to_ind(duration))
                data = np.zeros((0, exp_size))
        self.data = data
        if frequency and data.ndim < 2:
            msg = f"Data with {frequency=} needs feature and time dimensions, "
            raise ValueError(msg + f"got shape {data.shape}")
        if frequency and duration is not None:
            exp_size = 0 if not duration else max(1, self.frequency.to_ind(duration))
            if duration and not self.data.shape[-1]:
                msg = "Last dimension is empty but frequency and duration are not null "
                msg += f"(shape={self.data.shape})"
                raise ValueError(msg)
            if abs(data.shape[-1] - exp_size) > 1:
                msg = f"Data has incorrect (last) dimension {data.shape} for duration "
                msg += f"{duration} and frequency {frequency} (expected {exp_size})"
                raise ValueError(msg)
        if frequency:
            self.duration = self.frequency.to_sec(data.shape[-1])
        elif duration is None:
            raise ValueError(f"duration must be provided if {frequency=}")
        else:
            self.duration = duration
        # per-sample contribution count (mean: online average; single: collision check)
        self._overlapping_data_count: None | np.ndarray = None
        if aggregation in ("mean", "single"):
            num = self.data.shape[-1] if self.frequency else 1
            self._overlapping_data_count = bool(self.data.size) * np.ones(num, dtype=int)
        elif aggregation not in ("sum", None):
            raise ValueError(f"Unknown {aggregation=}")

    def __repr__(self) -> str:
        # shape/dtype only: printing data reads the memmap (very slow on network storage)
        cls = self.__class__.__name__
        fields = "frequency,start,duration,aggregation".split(",")
        string = ",".join(f"{f}={getattr(self, f)}" for f in fields)
        return f"{cls}({string},data=<{self.data.shape} {self.data.dtype}>)"

    def __iadd__(self, other: "TimedArray") -> "TimedArray":
        if other.frequency and self.frequency != other.frequency:
            diff = abs(self.frequency - other.frequency)
            if diff * max(self.duration, other.duration) >= 0.5:  # half sample diff
                msg = f"Cannot add with different (non-0) frequencies ({other.frequency} and {self.frequency})"
                raise ValueError(msg)
        if not self.data.size:
            # post-poned initialization of data, recover shape from other.data
            last = -1 if other.frequency else None
            shape = other.data.shape[:last]
            if self.frequency:
                shape += (self.data.shape[-1],)
            self.data = np.zeros(shape, dtype=other.data.dtype)
        if self.frequency:
            if other.frequency:
                self._check_time(other.start)
                shift = self._shift(other.start, self.start)
                lo = max(shift, 0)
                hi = min(shift + other.data.shape[-1], self.data.shape[-1])
                if hi <= lo:
                    return self  # no overlap
                self_slice: slice | None = slice(lo, hi)
                other_slice: slice | None = slice(lo - shift, hi - shift)
            else:
                self_slice = self._overlap_slice(other.start, other.duration)
                if self_slice is None:
                    return self  # no overlap
                other_slice = None
        else:
            if self._overlap_slice(other.start, other.duration) is None:
                return self  # no overlap
            self_slice = None
            other_slice = None
        # materialize ContiguousMemmap (file-IO proxy) before arithmetic
        self.data = np.asarray(self.data)
        other_data = np.asarray(other.data[..., other_slice])
        if self._overlapping_data_count is None:  # sum
            self.data[..., self_slice] += other_data
        elif self.aggregation == "single":
            counts = self._overlapping_data_count[..., self_slice]
            if counts.any():
                freq = self.frequency
                if freq:
                    assert self_slice is not None
                    offsets = np.flatnonzero(counts)
                    lo = self.start + freq.to_sec(self_slice.start + int(offsets[0]))
                    hi = self.start + freq.to_sec(self_slice.start + int(offsets[-1]) + 1)
                    where = f"output samples [{lo:g}, {hi:g})s at {freq}Hz"
                else:
                    where = f"the static slot at start={self.start}s (frequency=0)"
                raise ValueError(
                    f"aggregation='single' got a colliding contribution on "
                    f"{where} — added arrays cover overlapping time ranges. "
                    "Use 'sum' or 'mean' if merging is intended."
                )
            self.data[..., self_slice] += other_data
            counts += 1
        else:  # mean: online average
            counts = self._overlapping_data_count[..., self_slice]
            upd = counts / (1.0 + counts)
            self.data[..., self_slice] *= upd
            self.data[..., self_slice] += (1 - upd) * other_data
            counts += 1
        return self

    def _shift(self, src_start: float, dst_start: float) -> int:
        """Destination slot holding sample 0 of a sampled array at ``src_start``."""
        f = self.frequency
        return f.to_ind(src_start - dst_start + 0.5 / f, mode="bin")

    def _check_time(self, start: float, duration: float = 0.0) -> None:
        if _UNSET_START in (self.start, start):
            raise RuntimeError(
                "Cannot compute overlap on a TimedArray with unset start time. "
                "Call copy(start=...) first."
            )
        if duration < 0:
            raise ValueError(f"duration should be >=0, got {duration=}")

    def _overlap_slice(self, start: float, duration: float) -> slice | None:
        """Samples filled by ``[start, start + duration)``, None without overlap;
        ``slice(None)`` for static arrays."""
        self._check_time(start, duration)
        if self.frequency:
            f = self.frequency
            count = max(f.to_ind(duration), 1)
            first = f.to_ind(
                start - self.start + 0.5 * (duration - (count - 1) / f), mode="bin"
            )
            lo, hi = max(first, 0), min(first + count, self.data.shape[-1])
            return slice(lo, hi) if hi > lo else None
        overlap_start = max(start, self.start)
        overlap_stop = min(start + duration, self.start + self.duration)
        if overlap_stop < overlap_start:
            return None  # no overlap
        if overlap_stop == overlap_start and self.duration and duration:
            return None  # nonzero durations, one starting when the other ends
        return slice(None)

    def copy(self: _TA, **changes: tp.Any) -> _TA:
        """Shallow copy, overriding the given fields and carrying the rest over."""
        counts = self._overlapping_data_count
        if counts is not None:
            safe_empty = not self.data.size and not counts.any()
            safe_single = bool(self.data.size) and np.all(counts == 1)
            if not (safe_empty or safe_single):
                raise RuntimeError(
                    "Cannot copy a TimedArray with aggregated contribution counts"
                )
        cls = type(self)
        if cls not in self._INIT_PARAMS:  # signature() is ~10us, copy is used intensely
            self._INIT_PARAMS[cls] = tuple(inspect.signature(cls).parameters)
        kw = {name: getattr(self, name) for name in self._INIT_PARAMS[cls]}
        kw.update(changes)
        return cls(**kw)

    def overlap(self: _TA, start: float, duration: float) -> _TA:
        """Return the samples used to fill the requested window with ``+=``.

        Without overlap, return a TimedArray of 0 duration with an empty time
        dimension.
        """
        if not self.frequency:
            msg = "Cannot call overlap with no time dimension (TimedArray.frequency = 0)"
            raise RuntimeError(msg)
        self._check_time(start, duration)
        f = self.frequency
        first = -self._shift(self.start, start)
        count = max(f.to_ind(duration), 1)
        lo, hi = max(first, 0), min(first + count, self.data.shape[-1])
        if hi > lo:
            ostart = self.start + f.to_sec(lo)
            oduration = f.to_sec(hi - lo)
            sl = slice(lo, hi)
        else:
            ostart, oduration, sl = min(start, self.start), 0, slice(0, 0)
        cls = type(self)
        return cls(
            frequency=self.frequency,
            start=ostart,
            duration=oduration,
            data=self.data[..., sl],
            aggregation=self.aggregation,
            header=self.header,
        )

    # -- DumpContext serialization protocol --

    def __dump_info__(self, ctx: tp.Any) -> dict[str, tp.Any]:
        # Time-first on disk: time-slice reads become contiguous (~9s → sequential on NFS)
        data = np.moveaxis(self.data, -1, 0) if self.frequency else self.data
        info: dict[str, tp.Any] = {
            "data": ctx.dump(data),
            "frequency": float(self.frequency),
            "start": self.start,
            "duration": self.duration,
        }
        if self.aggregation is not None:
            info["aggregation"] = self.aggregation
        if self.header:
            info["header"] = ctx.dump(self.header)
        return info

    @classmethod
    def __load_from_info__(cls, ctx: tp.Any, **content: tp.Any) -> "TimedArray":
        # file-IO proxy: reads into freeable heap buffers instead of faulting memmap pages
        ctx.options.replace.setdefault("MemmapArray", "ContiguousMemmapArray")
        data = ctx.load(content.pop("data"))
        if content.get("frequency"):
            data = np.moveaxis(data, 0, -1)  # disk is time-first, memory is time-last
        if "header" in content:
            content["header"] = ctx.load(content["header"])
        return cls(data=data, **content)


yaml.representer.SafeRepresenter.add_representer(Frequency, Frequency._yaml_representer)


class Step(exca.steps.Step, _Module, discriminator_key="name"):
    """Base class for composable pipeline nodes.

    A ``Step`` represents a single operation in a data processing pipeline,
    such as loading a study (:class:`~neuralset.events.Study`) or transforming
    events (:class:`~neuralset.events.EventsTransform`). Steps can be executed
    individually via ``.run()`` or grouped into a :class:`Chain`.

    Inherits caching and execution infrastructure from ``exca.steps.Step``
    (configured via the ``infra`` parameter).

    Parameters
    ----------
    infra : exca.steps.Backend, optional
        Caching and execution infrastructure. Supports caching to disk
        (e.g. ``Cached`` backend) and executing remotely on a cluster
        (e.g. ``Slurm``). Pydantic will coerce a dict, e.g.
        ``{"backend": "Cached", "folder": "~/.cache/neuralset"}``.
    """

    # Cache format; read by exca.
    CACHE_TYPE: tp.ClassVar[str | None] = None

    @pydantic.model_validator(mode="wrap")
    @classmethod
    def _discover_study(
        cls,
        value: tp.Any,
        handler: pydantic.ValidatorFunctionWrapHandler,
    ) -> "Step":
        """Trigger lazy study-package scanning for unknown discriminator names."""
        if isinstance(value, dict):
            name = value.get(cls._exca_discriminator_key)
            if name and name not in cls._get_discriminated_subclasses():
                from .events import study as _study

                _study._resolve_study(name)
        return handler(value)


class Chain(exca.steps.Chain, Step):
    """A sequence of processing steps executed in order.

    A ``Chain`` groups multiple ``Step`` objects (such as :class:`~neuralset.events.Study`
    and :class:`~neuralset.events.EventsTransform`) into a single cohesive pipeline.
    Because a ``Chain`` is itself a ``Step``, it can be nested inside other chains or
    used anywhere a ``Step`` is expected. When you call ``.run()``, it passes the
    output of each step as the input to the next.

    Parameters
    ----------
    steps : list of Step or dict of str to Step
        The ordered sequence of steps to execute. Pydantic will coerce each entry
        from a dict (strongly recommended over instantiated objects for simplicity).
    infra : exca.steps.Backend, optional
        Caching and execution infrastructure inherited from ``Step``.
        If provided, it determines how the final output of the chain is cached
        (e.g. using the ``Cached`` backend) or executed remotely (e.g. via ``Slurm``).

    Examples
    --------
    .. code-block:: python

        chain = ns.Chain(steps=[
            {"name": "MyStudy", "path": "/data",
             "infra": {"backend": "Cached", "folder": "/cache"}},
            {"name": "QueryEvents", "query": "timeline_index < 5"},
        ])
        events = chain.run()
    """

    steps: list[Step] | collections.OrderedDict[str, Step]  # type: ignore
