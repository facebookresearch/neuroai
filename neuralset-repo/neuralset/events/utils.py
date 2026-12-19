# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Event utilities: extraction, validation, and BIDS entity constants."""

import functools
import inspect
import io
import logging
import re
import tokenize
import typing as tp
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pydantic
import ujson
from exca.cachedict import DumpContext
from exca.cachedict.handlers import ParquetPandasDataFrame

from neuralset import utils

from .base import Event, EventTypesHelper

logger = logging.getLogger(__name__)
TypesParam = str | tp.Sequence[str] | type[Event] | EventTypesHelper

_VALIDATED = "neuralset_validated"  # DataFrame.attrs flag

# BIDS entity columns of every events DataFrame (DataFrame-level, not Event fields)
BIDS_ENTITIES = ("subject", "session", "task", "run")
BIDS_ENTITY_DEFAULT = ""


def extract_events(obj: tp.Any, types: TypesParam | None = None) -> list[Event]:
    """Events of a dataframe, event, dict/row, list of events, Segment or SegmentList.

    Parameters
    ----------
    obj : DataFrame, Event, dict, pandas.Series, list of Event, Segment or SegmentList
        The object to extract events from, generally a dataframe or a SegmentList.
    types : str, sequence of str, Event class or EventTypesHelper, optional
        Keep only events of these types (subclasses included).

    Returns
    -------
    list of Event
    """
    from neuralset import segments  # lazy to avoid circular imports

    helper: EventTypesHelper | None = None
    if isinstance(types, EventTypesHelper):
        helper = types
    elif types is not None:
        helper = EventTypesHelper(types)
    # fast path: list of events, the most common input
    if isinstance(obj, (list, tuple)):
        if not obj:
            return []
        if isinstance(obj[0], Event):
            if helper is not None:
                obj = [e for e in obj if isinstance(e, helper.classes)]
            return obj
    if isinstance(obj, pd.DataFrame):
        if helper is not None:
            obj = obj.loc[obj.type.isin(helper.names), :]
        unknown = set(obj.type) - set(Event._CLASSES)
        if unknown:
            logger.warning("Ignoring unknown event types: %s", unknown)
            obj = obj.loc[~obj.type.isin(unknown), :]
        # iloc beats itertuples for up to 2 rows
        num = len(obj)
        iterable = (obj.iloc[k, :] for k in range(num)) if num <= 2 else obj.itertuples()
        out = [Event.from_dict(r) for r in iterable]
        for i, e in zip(obj.index, out):
            e._index = i  # noqa
        return out
    if isinstance(obj, Event):
        obj = [obj]
    elif isinstance(obj, (dict, pd.Series)):
        obj = [Event.from_dict(obj)]
    if isinstance(obj, segments.Segment):
        obj = obj.ns_events + [obj.trigger]
    if isinstance(obj, segments.SegmentList):
        obj = obj.ns_events + obj.unique_triggers()[0]
    if isinstance(obj, list):  # the triggers may be among the events
        obj = list({id(e): e for e in obj}.values())
    if not isinstance(obj, (list, tuple)):
        raise NotImplementedError(f"Conversion of {type(obj)} is not supported")
    if not obj:
        return []
    if not isinstance(obj[0], Event):
        raise NotImplementedError(f"Unexpected list of {type(obj[0])} is not supported")
    return extract_events(obj, types=helper)


def expand_bids_fmri(
    pattern: str, preproc: str, **common: tp.Any
) -> list[dict[str, tp.Any]]:
    """Resolve a BIDS glob pattern into one Fmri event dict per space.

    Parameters
    ----------
    pattern
        Glob pattern ending with ``*`` (e.g.
        ``"derivatives/deepprep/.../sub-01_ses-01_task-rest_run-1_*"``).
    preproc
        Preprocessing pipeline name (``"deepprep"``, ``"fmriprep"``).
    **common
        Fields shared across all output dicts (``start``, ``frequency``, …).

    Returns
    -------
    list[dict]
        One dict per discovered space, ready for ``pd.DataFrame``.
    """
    from bids.layout import parse_file_entities  # type: ignore[import-untyped]

    fp_pattern = Path(pattern)
    fps: defaultdict[str, dict[str, tp.Any]] = defaultdict(dict)
    for ext in (".nii.gz", ".gii", ".dtseries.nii"):
        for fp in fp_pattern.parent.glob(fp_pattern.name + ext):
            ents = parse_file_entities(str(fp))
            if fp.name.endswith(".dtseries.nii") and (
                "space" not in ents or "den" not in ents
            ):
                match = re.search(
                    r"_space-([^_]+)(?:_den-([^_]+))?_bold\.dtseries\.nii$",
                    fp.name,
                )
                if match is not None:
                    if "space" not in ents:
                        ents["space"] = match.group(1)
                    if "den" not in ents and match.group(2) is not None:
                        ents["den"] = match.group(2)
            space = ents.get("space")
            if space is None:
                continue
            if "hemi" in ents:
                part = "left" if ents["hemi"] == "L" else "right"
            elif ents.get("suffix") == "mask":
                part = "mask"
            elif ents.get("suffix") == "bold" and ents.get("desc") == "preproc":
                part = "data"
            elif fp.name.endswith("_bold.dtseries.nii"):
                part = "data"
            else:
                continue
            fps[space][part] = str(fp)
            if part == "data" and "den" in ents:
                fps[space]["spec"] = {"den": str(ents["den"])}
    typed: list[dict[str, tp.Any]] = []
    for space, parts in fps.items():
        kw: dict[str, tp.Any] = {
            **common,
            "space": space,
            "preproc": preproc,
            "type": "Fmri",
        }
        if "left" in parts:  # left path only: Fmri._read derives the hemi-R one
            kw.update(filepath=parts["left"])
        elif "data" in parts:
            kw.update(filepath=parts["data"])
            if "mask" in parts:
                kw["mask_filepath"] = parts["mask"]
            if "spec" in parts:
                kw["spec"] = parts["spec"]
        else:
            continue
        typed.append(kw)
    return typed


def query_with_index(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """Execute a pandas query with auto-generated index columns.

    Recognizes ``<col>_index`` and ``<col1>_<col2>_index`` names in the
    query and resolves them as virtual columns, absent from the result.

    Example::

        # Filter by subject name
        query_with_index(df, 'subject == "Subject1"')

        # Keep only the first 2 subjects
        query_with_index(df, "subject_index < 2")

        # Keep only the first timeline per subject
        query_with_index(df, "subject_timeline_index < 1")
    """
    index_columns: dict[str, pd.Series] = {}
    columns = set(df.columns)

    names = {
        tok.string
        for tok in tokenize.generate_tokens(io.StringIO(query).readline)
        if tok.type == tokenize.NAME
    }
    for token in sorted(name for name in names if re.fullmatch(r"\w+_index", name)):
        if token in columns:
            raise ValueError(
                f"Ambiguous index token {token!r}: a column with that name "
                "already exists in the dataframe."
            )
        prefix = token.rsplit("_index", 1)[0]
        if prefix in columns:
            index_columns[token] = df.groupby(prefix, sort=False).ngroup()
        else:
            matched = False
            for col in sorted(columns, key=len, reverse=True):
                if not prefix.startswith(col + "_"):
                    continue
                remainder = prefix[len(col) + 1 :]
                if remainder in columns:
                    index_columns[token] = df.groupby(col, sort=False)[
                        remainder
                    ].transform(lambda x: pd.factorize(x)[0])
                    matched = True
                    break
            if not matched:
                raise ValueError(
                    f"Cannot resolve index token {token!r}: "
                    "no matching columns found in the dataframe"
                )

    return df.query(query, engine="python", resolvers=[index_columns])


def _propagate_bids(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure BIDS entity and ``study`` columns exist as strings, fill
    empty values from siblings in the same timeline, raise on conflicts.

    Mutates ``df`` in place.
    """
    invariants = BIDS_ENTITIES + ("study",)
    # fast path: nothing to propagate if each column is all filled or all empty
    any_work = False
    for col in invariants:
        if col not in df.columns:
            df[col] = BIDS_ENTITY_DEFAULT
        s = df[col].fillna(BIDS_ENTITY_DEFAULT).astype(str)
        df[col] = s
        has_empty = (s == BIDS_ENTITY_DEFAULT).any()
        if not any_work and has_empty and (s != BIDS_ENTITY_DEFAULT).any():
            any_work = True
    if not any_work:
        return df
    tl_codes, _ = pd.factorize(df["timeline"], sort=False)
    n_tls = int(tl_codes.max()) + 1 if len(tl_codes) else 0
    for col in invariants:
        codes, uniques = pd.factorize(df[col], sort=False)
        empty_locs = np.where(uniques == BIDS_ENTITY_DEFAULT)[0]
        empty_code = int(empty_locs[0]) if len(empty_locs) else -2
        has = codes != empty_code
        if not has.any():
            continue
        # vectorized groupby(timeline).first(): reverse-assign so the smallest index wins
        first_idx = np.full(n_tls, -1, dtype=np.int64)
        wh = np.flatnonzero(has)
        first_idx[tl_codes[wh[::-1]]] = wh[::-1]
        has_per_tl = first_idx >= 0
        safe = np.where(has_per_tl, first_idx, 0)
        fill_codes = codes[safe[tl_codes]]
        conflict = has & has_per_tl[tl_codes] & (codes != fill_codes)
        if conflict.any():
            bad = np.unique(tl_codes[conflict])
            sample_mask = (tl_codes == bad[0]) & has
            sample_vals = sorted(np.unique(uniques[codes[sample_mask]]).tolist())
            sample_tl = df["timeline"].iloc[int(np.flatnonzero(sample_mask)[0])]
            n = len(bad)
            raise ValueError(
                f"Column {col!r} has conflicting non-empty values within "
                f"{n} timeline{'' if n == 1 else 's'}; BIDS entities and "
                f"'study' must be invariant per timeline (transform wrote "
                f"bad values, or timelines were merged). Example: "
                f"timeline={sample_tl!r} has values={sample_vals}."
            )
        need = (~has) & has_per_tl[tl_codes]
        if need.any():
            arr = df[col].to_numpy().copy()
            arr[need] = uniques[fill_codes[need]]
            df[col] = arr
    return df


def _warn_overlapping_durations(df: pd.DataFrame) -> None:
    if "start" not in df.columns:
        return
    keys = ["timeline", "type"] if "timeline" in df.columns else ["type"]
    affected: dict[str, float] = {}
    for _, group in df.groupby(keys, sort=False):
        if len(group) < 2:
            continue
        group = group.sort_values("start", kind="stable")
        gaps = np.diff(group["start"].to_numpy(dtype=float, na_value=np.nan))
        positive = gaps > 0
        if not positive.any():
            continue
        durations = group["duration"].to_numpy(dtype=float, na_value=np.nan)
        ratios = durations[:-1][positive] / gaps[positive]
        median = float(np.median(ratios))
        if median > 2 and (ratios > 1).mean() > 0.5:
            event_type = str(group["type"].iloc[0])
            affected[event_type] = max(median, affected.get(event_type, 0.0))
    if affected:
        details = ", ".join(f"{name} ({ratio:.2g}x)" for name, ratio in affected.items())
        warnings.warn(
            f"Event durations greatly exceed inter-event gaps: {details}. "
            "Check for non-compliant duration units (milliseconds or samples "
            "instead of seconds)."
        )


def standardize_events(
    events: pd.DataFrame,
    auto_fill: bool = True,
) -> pd.DataFrame:
    """Normalize an events DataFrame into canonical form.

    Sorts by (timeline, start ASC, duration DESC) preserving first-seen
    timeline order, propagates per-timeline invariants
    (``subject``/``session``/``task``/``run``/``study``), reorders
    columns, and adds a computed ``stop`` column. Always returns a new
    DataFrame.

    Parameters
    ----------
    events : pd.DataFrame
        DataFrame containing events. Must have at least a ``type`` column
        with string values.
    auto_fill : bool
        Validate the events against their Event model, filling defaults and coercing
        types. Skipped for frames this function already validated: flagged in
        ``DataFrame.attrs``, which pandas keeps through filtering and edits.

    Returns
    -------
    pd.DataFrame
        Normalized DataFrame, flagged if its rows are validated.
    """
    if events.empty:
        raise ValueError("Cannot normalize an empty events DataFrame.")
    for name in ["index", "Index"]:
        if name in events.columns:
            msg = f"The events dataframe contains an `{name}` column. This is "
            msg += "dangerous, please add drop=True in calls to df.reset_index(). "
            msg += "Dropping it automatically."
            warnings.warn(msg)
            events = events.drop(columns=[name])
    msg = 'events DataFrame must have a "type" column with strings'
    if "type" not in events:
        raise ValueError(msg)
    types = events["type"].unique()
    if not all(isinstance(typ, str) for typ in types):
        raise ValueError(msg)
    validated = events.attrs.get(_VALIDATED, False)
    if auto_fill and not validated:
        df = _validate_events(events)
        null = df.loc[df.duration <= 0, :]
        if not null.empty:
            types = null["type"].unique()
            msg = f"Found {len(null)} event(s) with null duration (types: {types})"
            warnings.warn(msg)
        _warn_overlapping_durations(df)
    else:
        df = events
    for col in ("start", "duration"):
        if col not in df.columns:
            raise ValueError(f"Events DataFrame is missing required column '{col}'.")
        if df[col].isna().any():
            n = df[col].isna().sum()
            raise ValueError(
                f"Events DataFrame has {n} row(s) with NaN {col}. "
                f"Use auto_fill=True if events were built without {col}."
            )
    if (df["duration"] < 0).any():
        bad = df.loc[df["duration"] < 0, ["type", "start", "duration"]].head(3)
        raise ValueError(f"Events DataFrame has negative durations:\n{bad}")
    if "timeline" in df.columns and df["timeline"].isna().any():
        n = df["timeline"].isna().sum()
        raise ValueError(
            f"Events DataFrame contains {n} row(s) with NaN timeline. "
            "All events must have a valid 'timeline' value."
        )
    tl_order = pd.Categorical(
        df["timeline"], categories=df["timeline"].unique(), ordered=True
    )
    df = df.assign(_tl_order=tl_order.codes)
    df = df.sort_values(
        ["_tl_order", "start", "duration"],
        ascending=[True, True, False],
        ignore_index=True,
    )
    df = df.drop(columns=["_tl_order"])
    df = _propagate_bids(df)
    important = ["type", "start", "duration", "timeline"] + list(BIDS_ENTITIES)
    columns = important + [c for c in df.columns if c not in important]
    df = df.loc[:, columns]
    df = df.assign(stop=lambda x: x.start + x.duration)
    df.attrs[_VALIDATED] = auto_fill or validated
    return df


def _validate_events(events: pd.DataFrame) -> pd.DataFrame:
    lower = {name.lower(): name for name in Event._CLASSES}
    parts = []
    frame = events.reset_index(drop=True)  # labels may repeat (e.g. after pd.concat)
    for name, part in frame.groupby("type", sort=False):
        name = str(name)
        if name in Event._CLASSES:
            part = _validate_type(Event._CLASSES[name], part)
        elif (close := lower.get(name.lower())) is not None:
            raise ValueError(f"Unknown event type {name!r} (did you mean {close!r}?)")
        else:
            utils.warn_once(
                f'Unexpected type "{name}". Support for new event types can be added '
                "by creating new `Event` subclasses."
            )
        parts.append(part)
    return pd.concat(parts).sort_index().infer_objects()  # rows back in input order


def _validate_type(cls: type[Event], events: pd.DataFrame) -> pd.DataFrame:
    has_own_validation = (
        inspect.unwrap(cls.model_post_init) is not inspect.unwrap(Event.model_post_init)
        or cls.__pydantic_decorators__.field_validators
        or cls.__pydantic_decorators__.model_validators
    )
    if has_own_validation:
        rows = events.to_dict("records")
        records = [{**row, **cls.from_dict(row).to_dict()} for row in rows]
        return pd.DataFrame(records, index=events.index)
    out = events.copy()
    for name, field in cls.model_fields.items():
        if name == "extra":
            continue
        column = out[name] if name in out else pd.Series(np.nan, index=out.index)
        values, missing = column.tolist(), column.isna()
        if missing.any():
            if field.is_required():
                rows = out.index[missing].tolist()
                raise ValueError(
                    f"{cls.__name__}.{name} is required, missing in {len(rows)} of "
                    f"{len(out)} {cls.__name__} events (rows {rows[:5]})"
                )
            default = field.get_default(call_default_factory=True)
            values = [default if m else v for v, m in zip(values, missing)]
        try:
            values = _column_validator(cls, name).validate_python(values)
        except pydantic.ValidationError as e:
            e.add_note(f"in column {name!r} of {cls.__name__} events")
            raise
        out[name] = pd.Series(values, index=out.index)
    return out


@functools.cache
def _column_validator(cls: type[Event], name: str) -> pydantic.TypeAdapter[tp.Any]:
    field = cls.model_fields[name]
    ann = (
        tp.Annotated[(field.annotation, *field.metadata)]  # type: ignore[valid-type]
        if field.metadata
        else field.annotation
    )
    return pydantic.TypeAdapter(list[ann])  # type: ignore[valid-type]


@DumpContext.register
class ValidatedParquet(ParquetPandasDataFrame):
    """Parquet cache type of events dataframes, normalized on dump and load.

    Dump: :func:`standardize_events` (validating frames not yet validated),
    without the derived ``stop`` column.
    Load: :func:`standardize_events` without validation (re-sorts, fills BIDS
    columns, recomputes ``stop``).
    """

    @classmethod
    def __dump_info__(cls, ctx: DumpContext, value: tp.Any) -> dict[str, tp.Any]:
        value = standardize_events(value)
        value = value.drop(columns=["stop"], errors="ignore")
        # mixed-type object columns (e.g. int + str) -> str, else ArrowInvalid
        for col in value.columns:
            if value[col].dtype == object:
                types = {type(v) for v in value[col].dropna()}
                if len(types) > 1:
                    value[col] = value[col].astype(str)
        return super().__dump_info__(ctx, value)

    @classmethod
    def __load_from_info__(cls, ctx: DumpContext, filename: str) -> tp.Any:
        df = pd.read_parquet(ctx.folder / filename)
        return standardize_events(df, auto_fill=False)


class SpecialLoader:
    """Loader for study methods, serialized (:meth:`to_json`) as an event filepath.

    Parameters
    ----------
    method : bound method of a Study
        Method to use for loading.
    timeline : dict[str, Any]
        Parameters defining the timeline (subject, task, etc.).
    **kwargs : Any
        Additional (JSON-able) parameters used to call the method.

    Example
    -------
    In ``_load_timeline_events``::

        loader = SpecialLoader(method=self._my_method, timeline=timeline, additional_param=...)

    In the method::

        def _my_method(self, timeline: dict[str, tp.Any], additional_param):
            ...
    """

    def __init__(
        self,
        method: tp.Callable[..., tp.Any],
        timeline: dict[str, tp.Any],
        **kwargs: tp.Any,
    ) -> None:
        self.method = method
        self.timeline = timeline
        self.kwargs = kwargs

    @classmethod
    def from_json(cls, string: str) -> "SpecialLoader":
        from .study import STUDIES, STUDY_PATHS  # deferred: study imports utils

        data = ujson.loads(string)
        name = data["cls"]
        if name not in STUDIES or name not in STUDY_PATHS:
            raise RuntimeError(
                f"Study class {name!r} is not available in this process "
                f"(registered: {list(STUDIES)}, with path: {list(STUDY_PATHS)}).\n"
                "A Study instance must be constructed before SpecialLoader.from_json "
                "can be used — in a child job / subprocess, make sure the study "
                "module is imported and the Study is instantiated."
            )
        scls = STUDIES[name]
        study = scls(path=STUDY_PATHS[name], **data.get("cls_kwargs", {}))
        method = getattr(study, data["method"])
        kwargs = data.get("kwargs", {})
        return cls(method=method, timeline=data["timeline"], **kwargs)

    def load(self) -> tp.Any:
        return self.method(timeline=self.timeline, **self.kwargs)  # type: ignore

    def to_json(self) -> str:
        inst = self.method.__self__  # type: ignore
        data = {
            "cls": inst.__class__.__name__,
            "timeline": self.timeline,
            "method": self.method.__name__,
        }
        if self.kwargs:
            data["kwargs"] = self.kwargs
        cls_kwargs = inst._cls_kwargs()
        if cls_kwargs:
            data["cls_kwargs"] = cls_kwargs
        return ujson.dumps(data, sort_keys=True)

    def specs(self) -> dict[str, list[str]]:
        """Extract configurable parameters from the method's Literal type hints.

        Returns a dict mapping parameter names to their allowed values,
        e.g. ``{"registration": ["msmall", "none", "mni"], ...}``.
        """
        hints = tp.get_type_hints(self.method)
        sig = inspect.signature(self.method)
        out: dict[str, list[str]] = {}
        for name, _param in sig.parameters.items():
            if name in ("self", "timeline"):
                continue
            hint = hints.get(name)
            if hint is None:
                continue
            args = tp.get_args(hint)
            if args and all(isinstance(a, str) for a in args):
                out[name] = list(args)
        return out

    def specs_json(self) -> str:
        """JSON string of :meth:`specs`, suitable for a DataFrame column."""
        return ujson.dumps(self.specs(), sort_keys=True)
