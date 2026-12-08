# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import difflib
import functools
import importlib.metadata
import logging
import typing as tp
import warnings
from pathlib import Path

import exca
import pandas as pd
import pydantic
from exca.steps import backends, patterns

from neuralset import base

from . import etypes, fmri_derivatives, utils

# re-export: study implementations use study.SpecialLoader
from .utils import SpecialLoader as SpecialLoader  # isort: skip  # pylint: disable=W0611

logger = logging.getLogger(__name__)


def _identify_study_subfolder(path: str | Path, name: str) -> Path:
    """If provided with path and study name, if
    path / name or path / name.lower() exist then returns the first.
    This way path can be generic for all studies provided the actual study
    folder is a sub-folder with its name.
    """
    path = Path(path)
    if path.name.lower() != name.lower():
        # use the subfolder with capitalized or uncapitalized name if it exists,
        # this enables using same folder everywhere
        for n in (name, name.lower()):
            if (path / n).exists():
                logger.debug("Updating study path to %s", path)
                return path / n
    return path


def _scan_package_for_studies(base_dir: Path, base_module: str, name: str) -> None:
    """Scan a package directory tree for study modules and import those
    that may define a class matching *name*.

    When *name* is empty, every non-test module is imported so that all
    ``__init_subclass__`` registrations fire (:meth:`Study.catalog`, and the
    close-match suggestions of a failed lookup).

    Matches class definitions (``class Name``), module-level aliases
    (``Name =``), and string literals (``"Name"``).
    """
    for fp in base_dir.rglob("*.py"):
        if fp.name.startswith(("test_", "_")) or "-" in fp.stem:
            continue
        rel = fp.relative_to(base_dir).with_suffix("")
        module = base_module + "." + ".".join(rel.parts)
        if not fp.exists():
            continue  # dangling link: removed since a strict editable install
        if name and name not in fp.read_text("utf8"):
            continue
        importlib.import_module(module)
        if name and name in STUDIES:
            logger.debug("study %r found in %s", name, module)
            return


@functools.lru_cache(maxsize=1)
def _get_study_packages() -> tuple[str, ...]:
    """Return deduplicated module paths registered under the
    ``neuralset.studies`` entry-point group.  Each value is a dotted
    module path used as the scan root for study discovery.
    """
    packages = dict.fromkeys(
        ep.value for ep in importlib.metadata.entry_points(group="neuralset.studies")
    )
    result = tuple(packages)
    logger.debug("study packages discovered via entry points: %s", result)
    return result


def _resolve_study(name: str = "") -> type["Study"] | None:
    """Look up *name* in STUDIES, scanning external packages if needed.

    Returns the class if found, None otherwise.
    Pass empty string to trigger a full scan of all study packages.
    """
    if name and name in STUDIES:
        return STUDIES[name]
    for pkg_name in _get_study_packages():
        if name and name in STUDIES:
            break
        try:
            pkg = importlib.import_module(pkg_name)
        except ImportError:
            continue
        if pkg.__file__ is None:
            continue
        _scan_package_for_studies(Path(pkg.__file__).parent, pkg_name, name)
    cls = STUDIES.get(name)
    if name and cls is None:
        scanned = ", ".join(_get_study_packages())
        hint = "import the module that defines it before use"
        if importlib.util.find_spec("neuralfetch") is None:
            hint = f"run `pip install neuralfetch` for public-data studies, or {hint}"
        with contextlib.suppress(Exception):
            _resolve_study()  # full scan, so close matches cover unimported studies
        known = set(STUDIES) | set(base.Step._get_discriminated_subclasses())
        close = difflib.get_close_matches(name, sorted(known), n=5)
        near = f" Did you mean: {', '.join(close)}?" if close else ""
        msg = f"{name!r} not found (scanned: {scanned}), {hint}."
        raise ImportError(f"{msg}{near} Study.catalog() lists all studies.")
    return cls


class StudyInfo(base.BaseModel):
    """Records expected dataset characteristics for testing and validation.

    Provides a baseline for automatic unit tests to verify that a study's
    data loading logic and file parsing behave correctly and completely.

    Attributes
    ----------
    num_timelines : int
        The total number of timelines (e.g. subject sessions) expected.
    num_subjects : int
        The expected number of unique subjects.
    query : str
        A query applied during tests to subsample the data (default: ``"timeline_index < 1"``).
    num_events_in_query : int
        The expected number of events after applying the query.
    event_types_in_query : set of str
        The expected set of event types present in the queried data.
    data_shape : tuple of int
        The expected shape of the primary data arrays.
    frequency : float
        The expected sampling frequency of the data, in Hz.
    fmri_spaces : tuple of str
        (fMRI only) The expected spatial reference spaces for the data.
    """

    model_config = pydantic.ConfigDict(extra="forbid")
    num_timelines: int = 0
    num_subjects: int = 0
    # from query
    query: str = "timeline_index < 1"
    num_events_in_query: int = 0
    event_types_in_query: set[str] = set()
    data_shape: tuple[int, ...] = ()
    frequency: float = 0.0
    # for FMRI only
    fmri_spaces: tuple[str, ...] | set[str] = ()


# Lives here (not in transforms/) to avoid circular import: events → transforms → extractors
class EventsTransform(base.Step):
    """Base class for steps that modify an :term:`events <event>` dataframe.

    Transforms take an input events DataFrame, modify it (e.g. by adding new
    columns, filtering rows, or deriving new events), and return the modified
    DataFrame.

    Subclasses should override ``_run(self, events: pd.DataFrame) -> pd.DataFrame``.

    Examples
    --------
    .. code-block:: python

        class MyFilter(ns.EventsTransform):
            def _run(self, events: pd.DataFrame) -> pd.DataFrame:
                return events[events["type"] == "Audio"]
    """

    CACHE_TYPE: tp.ClassVar[str | None] = "ValidatedParquet"

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: tp.Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        if "_run" in cls.__dict__:
            original = cls.__dict__["_run"]

            @functools.wraps(original)
            def _validated_run(self: tp.Any, *args: tp.Any, **kw: tp.Any) -> pd.DataFrame:
                result = original(self, *args, **kw)
                try:
                    return utils.standardize_events(result, auto_fill=False)
                except ValueError as exc:
                    exc.add_note(f"in {type(self).__name__}._run output")
                    raise

            cls._run = _validated_run  # type: ignore[assignment]

    def __call__(self, events: pd.DataFrame) -> pd.DataFrame:
        """Standalone usage: delegates directly to _run."""
        return self._run(events)

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError


# STUDY V2
STUDY_PATHS: dict[str, Path] = {}
STUDIES: dict[str, type["Study"]] = {}


def _dict_to_kv(d: dict[str, tp.Any]) -> str:
    """Format dict as ``key=val,key2=val2`` with sorted keys."""
    return ",".join(f"{k}={v}" for k, v in sorted(d.items()))


class TimelineLoader(base.Step):
    """Per-timeline caching body for :class:`Study` (one cache entry per timeline)."""

    CACHE_TYPE: tp.ClassVar[str | None] = "ValidatedParquet"  # preserves str dtypes

    # Study._body downgrades this to inline when no cache folder resolves
    infra: backends.Backend | None = backends.ProcessPool(keep_in_ram=True)

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        return events


class Study(patterns.Scatter, base.Step):  # type: ignore[misc]
    """Interface to an external dataset: loads :term:`events <event>` from raw recordings.

    Subclass ``Study`` to create an interface to a new dataset. Override
    :meth:`iter_timelines` to enumerate :term:`timelines <timeline>` and
    :meth:`_load_timeline_events` to load events for each one. Define a reusable
    subclass-only base with ``class MyBase(Study, register=False)``; the opt-out
    does not affect its named subclasses.

    Parameters
    ----------
    path : Path
        Root directory for the study data. All studies can use the same
        ``path`` (e.g. ``path="/data"``): each study automatically
        resolves its own subfolder (e.g. ``/data/MyStudy``), so you
        only need to configure one path for your entire data store.
    timelines : TimelineLoader
        Per-timeline loader; ``timelines.infra`` sets how loads are dispatched and
        cached (default: a process pool). Disable the pool via ``infra=None``
        (inline, uncached) or ``infra.derive("Cached")`` (cached, in-process).
    version : str
        Cache-busting key kept in the uid; bump when loading logic changes.
    query : Query or None
        Optional timeline selection, applied before loading (e.g.
        ``"timeline_index < 5"``); filter loaded rows with ``QueryEvents``.
    exclude_events : str, tuple of str, or None
        Types and subclasses to omit before validation and caching.

    Examples
    --------
    .. code-block:: python

        # Direct instantiation:
        study = MyStudy(path="/data/studies")
        # path auto-resolves to /data/studies/MyStudy if that subfolder exists
        events = study.run()

        # By name (auto-imports the study class):
        study = Study(name="MyStudy", path="/data/studies")
        events = study.run()

    .. note::

        Studies reference third-party datasets that are subject to their own
        licenses. You may have other legal obligations or restrictions that
        govern your use of that content. Check each study's :attr:`licence`
        and :attr:`url` attributes for details.

    """

    CACHE_TYPE: tp.ClassVar[str | None] = "ValidatedParquet"
    path: Path
    timelines: TimelineLoader = TimelineLoader()
    version: str = ""
    query: base.Query | None = None
    exclude_events: str | tuple[str, ...] | None = None

    # internal
    _cls_string: str = ""  # cache
    _timelines: list[dict[str, tp.Any]] | None = (
        None  # iter_timelines() memo; dropped at pickle
    )
    _inline_loader: TimelineLoader | None = None
    _register_study: tp.ClassVar[bool] = False

    # Class level info
    _info: tp.ClassVar[None | StudyInfo] = None  # for easy testing
    aliases: tp.ClassVar[tuple[str, ...]] = ()
    url: tp.ClassVar[str] = ""
    bibtex: tp.ClassVar[str] = ""
    licence: tp.ClassVar[str] = ""
    description: tp.ClassVar[str] = ""

    @classmethod
    def catalog(cls) -> dict[str, type["Study"]]:
        """All registered Study subclasses, keyed by name.

        Triggers lazy imports so that studies from all installed
        packages (e.g. neuralfetch) are discovered.

        Returns
        -------
        dict[str, type[Study]]
            ``{name: StudySubclass}`` for every registered study.
        """
        _resolve_study()
        out = dict(STUDIES)
        if not out:
            raise ImportError(
                "No studies found. Install a study package (e.g. pip install neuralfetch) "
                "or import your own Study subclass before calling catalog()."
            )
        return out

    @classmethod
    def neuro_types(cls) -> frozenset[str]:
        """Neural recording event types from ``_info``, empty if ``_info`` is not set."""
        if cls._info is None:
            return frozenset()
        names = set(etypes.EventTypesHelper(("MneRaw", "Fmri")).names)
        return frozenset(cls._info.event_types_in_query & names)

    if tp.TYPE_CHECKING:

        def __init__(  # pylint: disable=super-init-not-called
            self, **kwargs: tp.Any
        ) -> None: ...  # override needed: __new__ breaks mypy field detection

    def __new__(cls, /, **kwargs: tp.Any) -> "Study":
        # __new__ because discovery must happen before DiscriminatedModel dispatches
        # (model_validator runs too late — after __new__ already picked the class)
        name = kwargs.get(cls._exca_discriminator_key, "")
        if name:
            _resolve_study(name)
        return super().__new__(cls, **kwargs)  # type: ignore[return-value]

    @pydantic.model_validator(mode="before")
    @classmethod
    def _migrate_infra_timelines(cls, data: tp.Any) -> tp.Any:
        # deprecated: most submitit knobs don't map cleanly to steps-backends.
        if not isinstance(data, dict) or "infra_timelines" not in data:
            return data
        data = dict(data)
        legacy = data.pop("infra_timelines")
        if isinstance(legacy, exca.MapInfra):
            # set fields only: defaults would falsely trip the error below
            legacy = {k: getattr(legacy, k) for k in legacy.model_fields_set}
        if isinstance(legacy, dict) and legacy == {"cluster": None}:
            warnings.warn(
                "infra_timelines={'cluster': None} is deprecated; pass "
                "timelines={'infra': {'backend': 'Cached'}} (cached) or "
                "timelines={'infra': None} (uncached) instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            # cluster=None was inline but cached: Cached with a folder, else None.
            infra = data.get("infra")
            if isinstance(infra, backends.Backend):
                folder = infra.folder
            elif isinstance(infra, dict):
                folder = infra.get("folder")
            else:
                folder = None
            downgrade = {"backend": "Cached"} if folder is not None else None
            data.setdefault("timelines", {"infra": downgrade})
            return data
        raise ValueError(
            f"infra_timelines={legacy!r} was removed; configure the per-timeline "
            "loader via timelines={'infra': {...}}, e.g.\n"
            "  infra_timelines={'cluster': 'slurm', 'folder': F, 'slurm_partition': P}"
            "  # old\n"
            "  timelines={'infra': {'backend': 'Slurm', 'folder': F, 'partition': P}}"
            "  # new\n"
            "cluster->backend: None->Cached (or infra=None to skip caching), "
            "processpool->ProcessPool, slurm->Slurm, auto->Auto; "
            "slurm_partition->partition."
        )

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        raise NotImplementedError
        # # example:
        # for subject in range(20):
        #     for session in range(10):
        #         yield dict(subject=subject, session=session)

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        raise NotImplementedError
        # # example
        # event = dict(
        #     type="Eeg",
        #     subject=params["subject"],
        #     start=0,
        #     duration=100,
        #     filepath=f"{params['subject']}-{params['session']}.fif",
        # )
        # return pd.DataFrame([event])

    def _add_fmri_derivatives(
        self, timeline: dict[str, tp.Any], events: pd.DataFrame
    ) -> pd.DataFrame:
        """Append one ``Fmri`` event per derivative file of the timeline's run.

        The run is the raw BOLD event of ``events``, else :meth:`_fmri_run`.
        Derivative trees are discovered under ``path`` (see
        :mod:`neuralset.events.fmri_derivatives`). Timelines without a run, or
        that already include derivatives, are unchanged. Override to skip some
        timelines.
        """
        if fmri_derivatives.has_raw_bold(events):
            # Case 1: the study emits a raw BOLD; match its derivatives by file name.
            trees = fmri_derivatives.find_derivatives(self.path)
            return fmri_derivatives.augment_events(events, trees)
        run = self._fmri_run(timeline)
        if run is None:
            # Case 3: no raw BOLD and no declared run; nothing to add.
            return events
        # Case 2: no raw BOLD, but the study declares its run (preprocessed data only).
        trees = fmri_derivatives.find_derivatives(self.path)
        return fmri_derivatives.add_run_events(events, trees, run)

    def _fmri_run(self, timeline: dict[str, tp.Any]) -> dict[str, tp.Any] | None:
        """The timeline's BIDS run, for studies without raw BOLD files.

        Override to return ``{"entities": {...}, "frequency": ..., ...}``: BIDS
        entities as written in the derivative file names (those not given match
        any value), and the fields copied to its ``Fmri`` events (see
        :func:`neuralset.events.fmri_derivatives.add_run_events`).
        """
        return None

    def _fmri_motion_filepath(self, timeline: dict[str, tp.Any]) -> str | Path | None:
        """Head-motion parameters of the timeline's run, for its ``Fmri`` events read
        by a study method (:class:`SpecialLoader`).

        Events with a file path find them next to it (see
        :class:`~neuralset.extractors.FmriCleaner`). Override to return the run's
        confounds table (``*_desc-confounds_timeseries.tsv``) or
        ``Movement_Regressors.txt`` (HCP).
        """
        return None

    def _download(self, overwrite: bool = False) -> None:
        """Download dataset.

        Needs to be overridden by user. Overrides MUST accept ``overwrite``
        (see :meth:`download`): when True the study should redo the work --
        ignore success markers/exists-gates and force per-file re-transfer or
        re-verification rather than trusting mere existence on disk.
        """
        raise NotImplementedError("Dataset not available to download yet.")

    @tp.final
    def download(self, **kwargs: tp.Any) -> None:
        # ``**kwargs`` (notably ``overwrite``) is forwarded verbatim to
        # ``_download``; every ``_download`` override must therefore accept it,
        # or ``neuralfetch download <Study>`` raises TypeError before doing any
        # work (the CLI always passes ``overwrite=``).
        self._check_requirements()
        # The study subfolder is settled in ``model_post_init`` (see there), so
        # ``download()`` never reassigns ``self.path`` and is safe to call on a
        # frozen post-``run()`` instance.
        if not self.path.parent.exists():
            msg = f"Parent folder {self.path.parent} of {type(self).__name__}.path"
            raise RuntimeError(f"{msg} must exist first.")
        self.path.mkdir(exist_ok=True)
        self._download(**kwargs)
        if not self.path.exists():
            raise RuntimeError(f"Path does not exist: {self.path}")
        if not self.path.is_dir():
            raise RuntimeError(f"Path is not a directory: {self.path}")
        if not any(self.path.iterdir()):
            raise RuntimeError(f"Directory is empty: {self.path}")
        logger.info(f"Success: Study downloaded to {self.path}.")
        self.lookup().clear_cache()

    def _cls_kwargs(self) -> dict[str, tp.Any]:
        """Descriptor for the study instance parametrization"""
        cls_kwargs: tp.Any = self.model_dump(serialize_as_any=True, exclude_defaults=True)
        # Exclude standard fields from class kwargs
        for p in [
            "infra",
            "timelines",
            "version",
            "path",
            "name",
            "query",
            "exclude_events",
        ]:
            cls_kwargs.pop(p, None)
        if cls_kwargs:
            # should the class parameter be part of the timeline? or does
            # it select a subset? the behavior is unclear and should be
            # specified precisely first.
            msg = "Class parameters are not yet supported, bring up your use-case!"
            raise RuntimeError(msg)

        return cls_kwargs

    def _to_timeline_string(self, timeline: dict[str, tp.Any]):
        if not self._cls_string:
            self._cls_string = self.__class__.__name__
            cls_kwargs = self._cls_kwargs()
            if cls_kwargs:
                self._cls_string += ":" + _dict_to_kv(cls_kwargs)
        return self._cls_string + ":" + _dict_to_kv(timeline)

    @classmethod
    def _exclude_from_cls_uid(cls) -> list[str]:
        # path locates data; timelines is a no-op caching body (load is in take)
        return super()._exclude_from_cls_uid() + ["path", "timelines"]

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if not type(self)._register_study:
            raise TypeError(
                f"{type(self).__name__} cannot be instantiated directly — use a subclass, "
                "or pass name= to dispatch: Study(name='MyStudy2024', path=...)"
            )
        name = self.__class__.__name__
        # frozen post-run() -> download() can't reassign self.path; settle it here (#153)
        self.path = _identify_study_subfolder(self.path, name)
        if self.path.name.lower() != name.lower():
            self.path = self.path / name
        STUDY_PATHS[self.__class__.__name__] = self.path  # record for path lookup

    def __init_subclass__(cls, *, register: bool = True, **kwargs: tp.Any) -> None:
        name = cls.__name__
        super().__init_subclass__(**kwargs)
        # The opt-out applies only to this class, not its named subclasses.
        cls._register_study = register
        if register and not name.startswith("_"):
            existing = STUDIES.get(name)
            if existing is not None and existing is not cls:
                raise RuntimeError(
                    f"Study name collision: {name!r} is already registered to "
                    f"{existing.__module__}.{existing.__qualname__}, "
                    f"cannot re-register to {cls.__module__}.{cls.__qualname__}"
                )
            STUDIES[name] = cls

    def __getstate__(self) -> dict[str, tp.Any]:
        out = super().__getstate__()
        private = out.get("__pydantic_private__")
        if private is not None:
            private["_timelines"] = None  # workers re-scan; don't ship the memo
        return out

    def __setstate__(self, state: dict[str, tp.Any]) -> None:
        super().__setstate__(state)
        # Re-register for SpecialLoader in spawn workers. Pickle cycle
        # resolution can call us mid-build with empty ``__dict__``;
        # the assembled call follows.
        if "path" in self.__dict__:
            STUDY_PATHS[self.__class__.__name__] = self.path

    def _load_one(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Load and standardize one timeline's events."""
        cls_name = self.__class__.__name__
        if "subject" not in timeline:
            raise RuntimeError("timeline dict must contain 'subject' key")
        out = self._add_fmri_derivatives(timeline, self._load_timeline_events(timeline))
        if self.exclude_events is not None:
            names = etypes.EventTypesHelper(self.exclude_events).names
            out = out.loc[~out.type.isin(names)].copy()
        # Core columns are always overwritten
        out.loc[:, "subject"] = f"{cls_name}/{timeline['subject']}"
        out.loc[:, "timeline"] = self._to_timeline_string(timeline)
        out.loc[:, "study"] = cls_name
        # Extra columns from timeline dict: conflict-check then set
        extra: dict[str, str] = {}
        for key, value in timeline.items():
            if key not in ("subject", "path", "timeline"):
                extra[key] = str(value)
        for entity in utils.BIDS_ENTITIES:
            if entity != "subject":
                extra.setdefault(entity, utils.BIDS_ENTITY_DEFAULT)
        for col, value in extra.items():
            if col not in out.columns:
                out.loc[:, col] = value
            elif (out[col].astype(str) == value).all():
                warnings.warn(
                    f"Column '{col}' from timeline dict already exists "
                    f"in the events dataframe with matching values. "
                    f"Remove it from _load_timeline_events to avoid "
                    f"future errors.",
                    FutureWarning,
                )
            elif (
                col in utils.BIDS_ENTITIES
                and (out[col].astype(str) == utils.BIDS_ENTITY_DEFAULT).all()
            ):
                out.loc[:, col] = value
            else:
                raise ValueError(
                    f"Column '{col}' from timeline dict already exists "
                    f"in the events dataframe with different values."
                )
        return utils.standardize_events(out)

    def _branch_excludes(self) -> list[str]:
        # query only selects which timelines run; the input is empty (a source).
        # Neither defines a timeline.
        return ["query", self._INPUT]

    def _all_timelines(self) -> list[dict[str, tp.Any]]:
        if self._timelines is not None:
            return self._timelines
        name = self.__class__.__name__
        tls: list[dict[str, tp.Any]] = []
        # accumulate (not list(...)) so the except can tell a first-item failure
        try:
            for tl in self.iter_timelines():
                tls.append(tl)
        except Exception as e:
            if not tls and not self.path.exists():  # almost surely not downloaded
                msg = f"For {name}, you may need to run study.download() first "
                msg += f"as {self.path} does not exist."
                raise RuntimeError(msg) from e
            raise
        if not tls:
            raise RuntimeError(f"No timeline found for {name} in {self.path}")
        if (
            self._info is not None
            and self.query is None
            and self._info.num_timelines != len(tls)
        ):
            msg = f"Dataset {name} is corrupted, expected {self._info.num_timelines} "
            msg += f"timelines but found {len(tls)} (check/redownload dataset "
            msg += f"folder {self.path} or update study class)"
            raise RuntimeError(msg)
        self._timelines = tls
        return tls

    def _body(self) -> base.Step:
        """The timeline loader, inline when no cache folder resolves."""
        loader = self.timelines
        if "infra" in loader.model_fields_set or loader.infra is None:
            return loader  # explicit choice
        if loader.infra.folder is not None:
            return loader
        if self._inline_loader is None:
            self._inline_loader = loader.model_copy(update={"infra": None})
        return self._inline_loader

    def branches(self, item: tp.Any) -> list[dict[str, tp.Any]]:
        """Query-selected timeline dicts to load, one per branch (``item`` is unused)."""
        name = self.__class__.__name__
        tls = self._all_timelines()
        if self.query is None:
            return tls
        # study_summary reads the same memoized tls, so its index maps back to tls[k]
        summ = self.study_summary(apply_query=True)
        selected = [tls[k] for k in summ.index]
        if not selected:
            msg = f"Did not find any timeline for {name}.query={self.query} "
            msg += f"with summary:\n{self.study_summary(apply_query=False)}"
            raise RuntimeError(msg)
        return selected

    def take(self, item: tp.Any, branch: dict[str, tp.Any]) -> pd.DataFrame:
        return self._load_one(branch)

    def gather(self, results: list[patterns.BranchResult]) -> pd.DataFrame:
        """Concatenated per-timeline events."""
        out = pd.concat([r.result for r in results]).reset_index(drop=True)
        return utils.standardize_events(out, auto_fill=False)

    def build(self) -> pd.DataFrame:
        """alias for run"""
        return self.run()

    def study_summary(self, apply_query: bool = True) -> pd.DataFrame:
        """Returns a dataframe with 1 row per timeline and study attributes as columns.
        :code:`query` parameter is used on this dataframe for subselection

        Parameter
        ---------
        apply_query: bool
            if False returns the full summary, otherwise filter it
            according to the query

        Virtual query columns
        ---------------------
        The following columns are **not** present in the returned DataFrame
        but are auto-generated by :func:`~neuralset.events.transforms.query_with_index`
        when ``apply_query=True`` and the ``query`` string references them:

        :code:`subject_index`: int
            the index of the subject in the study
        :code:`timeline_index`: int
            the index of the timeline in the study (equivalent to "index")
        :code:`subject_timeline_index`: int
            the index of the timeline among a subject's timelines in the study
            (used for querying at most :code:`n` timelines per subjects)
        """
        name = self.__class__.__name__
        tls = self._all_timelines()
        out = pd.DataFrame(tls)
        out["subject"] = out["subject"].apply(lambda x: f"{name}/{x}")
        out.loc[:, "timeline"] = [self._to_timeline_string(tl) for tl in tls]
        out = out.sort_values("subject", kind="stable")
        if apply_query and self.query is not None:
            out = utils.query_with_index(out, self.query)
        return out
