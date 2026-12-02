# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import math
import os
import shutil
import typing as tp
from pathlib import Path

from . import _timeline_cache, config

logger = logging.getLogger(__name__)

_INFRA_PROPAGATE_KEYS = (
    "cluster",
    "slurm_partition",
    "slurm_constraint",
    "timeout_min",
    "folder",
    "mode",
    "cpus_per_task",
    "mem_gb",
    "max_jobs",
    "gpus_per_node",
    "slurm_account",
    "slurm_qos",
)

# Site SLURM placement, read from the environment when each job is built so a
# routed config stays site-agnostic.  CPU-only and GPU jobs resolve separately
# because many clusters keep GPUs in dedicated partitions (each with its own
# QOS); a GPU variable falls back to its CPU counterpart for clusters that run
# both on one partition.  These only fill keys left unset -- an explicit config
# or CLI value always wins.
_SITE_SLURM_ENV: dict[str, tuple[str, str]] = {
    "slurm_partition": (
        "NEURALREPORT_DEFAULT_SLURM_PARTITION",
        "NEURALREPORT_DEFAULT_SLURM_GPU_PARTITION",
    ),
    "slurm_qos": ("NEURALREPORT_DEFAULT_SLURM_QOS", "NEURALREPORT_DEFAULT_SLURM_GPU_QOS"),
    "slurm_account": (
        "NEURALREPORT_DEFAULT_SLURM_ACCOUNT",
        "NEURALREPORT_DEFAULT_SLURM_ACCOUNT",
    ),
}
_SITE_SLURM_CLUSTERS = frozenset({"slurm", "auto"})
_PLACEMENT_KEYS = ("slurm_partition", "slurm_qos", "slurm_account")
# Run-wide placement keys that apply only to jobs requesting a GPU (CLI
# ``--slurm-gpu-partition`` / ``--slurm-gpu-qos``, or ``[infra]``).  They are
# consumed here and never propagated to exca.
_GPU_PLACEMENT_KEYS = {
    "slurm_partition": "slurm_gpu_partition",
    "slurm_qos": "slurm_gpu_qos",
}


def site_slurm_defaults(*, gpu: bool) -> dict[str, str]:
    """The site's default SLURM placement for a CPU-only or GPU job.

    Returns the ``slurm_partition`` / ``slurm_qos`` / ``slurm_account`` keys whose
    ``NEURALREPORT_DEFAULT_SLURM_*`` variable is set (``*_GPU_*`` first when *gpu*);
    unset variables are omitted so SLURM applies the cluster's own defaults.
    """
    defaults: dict[str, str] = {}
    for key, (cpu_var, gpu_var) in _SITE_SLURM_ENV.items():
        value = (os.environ.get(gpu_var) if gpu else None) or os.environ.get(cpu_var)
        if value:
            defaults[key] = value
    return defaults


def resolve_slurm_placement(
    infra: tp.Mapping[str, tp.Any] | None, *, gpu: bool
) -> dict[str, str]:
    """The ``slurm_partition`` / ``slurm_qos`` / ``slurm_account`` a job gets.

    Precedence, highest first: for a GPU job the run-wide GPU-only value
    (``slurm_gpu_partition`` / ``slurm_gpu_qos``), then the run-wide value (applies
    to every job), then :func:`site_slurm_defaults`.  Empty / ``None`` values count
    as unset (never a valid SLURM value).
    """
    infra = infra or {}
    placement = site_slurm_defaults(gpu=gpu)
    for key in _PLACEMENT_KEYS:
        if infra.get(key):
            placement[key] = infra[key]
    if gpu:
        for key, gpu_key in _GPU_PLACEMENT_KEYS.items():
            if infra.get(gpu_key):
                placement[key] = infra[gpu_key]
    return placement


# Valid values of the extractor ``infra.mode`` field; any other value is not
# propagated by _inject_infra, see its docstring.
_MAP_INFRA_MODES = ("cached", "force", "read-only")

_DEFAULT_TIMELINE_WORKERS = 32
# Memory a local pool worker is budgeted (``NEURALREPORT_WORKER_MEM_GB``).
_DEFAULT_WORKER_MEM_GB = 3.0
# Missing timelines at which loading moves from the local pool to SLURM
# (``NEURALREPORT_TIMELINES_SLURM_MIN``), and the per-job resources there.
_DEFAULT_TIMELINES_SLURM_MIN = 256
_TIMELINES_SLURM_RESOURCES: dict[str, tp.Any] = {
    "cpus_per_task": 2,
    "mem_gb": 16,
    "timeout_min": 120,
    "max_jobs": 128,
}
# One decision per (study, folder, cache, query, mode) and process: building a
# report calls _build_study_config several times, and counting re-lists timelines.
_TIMELINES_CHOICE: dict[tuple[tp.Any, ...], str] = {}


# Maps the report's ``infra.cluster`` value to the chains
# ``exca.steps.backends.Backend`` discriminator (``backend``): ``cluster=None``
# runs inline (``Cached``) while ``cluster="slurm"`` submits the per-subject
# branches as cluster jobs (``Slurm``).  Matches the ``_CLUSTER`` ClassVars in
# ``exca/steps/backends.py``.
# exca spells "where does this run" two ways for the same set of executors:
# ``MapInfra.cluster`` takes the lowercase submitit name (``"slurm"``) while a
# ``steps`` backend is discriminated by class name (``"Slurm"``).  The report has
# one ``cluster`` field feeding both -- the extractors via ``_inject_infra`` and
# the analysis via :func:`_make_analysis_infra` -- so it uses ``MapInfra``'s
# vocabulary and translates here.  Keep this covering every ``MapInfra.cluster``
# value: an entry missing from this table is rejected outright.
_CLUSTER_TO_BACKEND = {
    None: "Cached",
    "slurm": "Slurm",
    "auto": "Auto",
    "local": "LocalProcess",
    "debug": "SubmititDebug",
    "processpool": "ProcessPool",
    "threadpool": "ThreadPool",
}


def _slurm_reachable() -> bool:
    """Whether this machine can submit SLURM jobs."""
    return shutil.which("sbatch") is not None


def _resolve_cluster(cluster: str | None, *, gpu: bool = False) -> str | None:
    """``"auto"`` means SLURM (``"slurm"``) where one is reachable, else local.

    exca's own ``auto`` falls back to submitit's local executor with no overall
    cap, starting every job as its own process at once (up to ``max_jobs``, 128
    by default). Resolved here instead, CPU work lands on a ``processpool``
    capped by :func:`_local_pool_jobs`. GPU work (*gpu*) lands on ``local``
    with a single job: a fresh submitit subprocess rather than a fork, because
    the driver has usually initialized CUDA already (``log_compute_banner``) and
    CUDA cannot be re-initialized in a forked child; one at a time because local
    workers would all share the visible device. Every other value is returned
    unchanged.
    """
    if cluster != "auto":
        return cluster
    if _slurm_reachable():
        # Explicitly "slurm", not exca's "auto": neuralset only prepares
        # extractors in parallel when their cluster is exactly "slurm".
        return "slurm"
    return "local" if gpu else "processpool"


def _local_pool_jobs(cpus_per_task: tp.Any, mem_gb: tp.Any = None) -> int:
    """Jobs for a local CPU pool, honoring each job's CPU and memory request.

    The pool cap is shared out by ``cpus_per_task``: each job is itself parallel
    (``MneRaw`` defaults to ``mne_cpus=-1``, ``Trf`` to ``n_jobs=-1``), so one
    job per CPU would oversubscribe the machine many times over. ``mem_gb`` (the
    job's SLURM memory request, dropped by the pool backend) bounds the count by
    memory headroom. A forked worker keeps the driver's full CPU affinity, so a
    job may still spread over every core; on SLURM the allocation enforces both.
    """
    jobs = _timeline_workers() // max(1, int(cpus_per_task or 1))
    if mem_gb:
        memory_bound = _memory_bounded_workers(float(mem_gb))
        if memory_bound is not None:
            jobs = min(jobs, memory_bound)
    return max(1, jobs)


# Backends that accept SLURM's placement fields.  ``Auto`` takes them too: it
# resolves to SLURM where one is reachable and to a local executor where it is
# not, so a config carrying a partition stays portable to a SLURM-less machine.
_SLURM_PLACEMENT_BACKENDS = frozenset({"Slurm", "Auto"})

# Backends that run through submitit and so accept its resource fields.  The
# pool backends do not: they take only a folder/mode, and handing them a
# ``timeout_min`` is a validation error.
_SUBMITIT_BACKENDS = frozenset({"Slurm", "Auto", "LocalProcess", "SubmititDebug"})

# Submitit resource fields passed straight through to the chains
# ``_SubmititBackend``.  ``slurm_constraint`` is not here: the backend calls it
# ``constraint`` and it is mapped explicitly in ``_make_analysis_infra``.
_SUBMITIT_INFRA_KEYS = ("timeout_min", "cpus_per_task", "mem_gb", "gpus_per_node")


def _make_analysis_infra(
    infra: config.ConfigMapping | None, *, wants_gpu: bool = False
) -> config.ConfigMapping:
    """Translate the report's ``infra`` dict into a chains ``Backend`` infra.

    The chains ``Analysis`` / ``ScatterDataset`` ``infra`` is an
    ``exca.steps.backends.Backend`` (discriminated by ``backend``).  This maps the
    infra keys onto it so per-subject scoring fans out to the cluster:

    * ``cluster`` -> ``backend`` (``None`` -> ``"Cached"``, ``"slurm"`` ->
      ``"Slurm"``, ``"auto"`` -> ``"Slurm"`` where SLURM is reachable, otherwise a
      capped ``"ProcessPool"`` (or one ``"LocalProcess"`` job for GPU work, see
      :func:`_resolve_cluster`), ``"local"`` ->
      ``"LocalProcess"``, ``"debug"`` ->
      ``"SubmititDebug"``).  An unrecognized value raises rather than quietly
      falling back to inline scoring;
    * ``slurm_partition`` / ``slurm_qos`` / ``slurm_account`` -> ``partition`` /
      ``qos`` / ``account`` (``Slurm`` / ``Auto``), resolved by
      :func:`resolve_slurm_placement` as a GPU job when the analysis actually
      requests a GPU, else as a CPU-only job;
    * ``slurm_constraint`` -> ``constraint`` (``Slurm`` / ``Auto``, e.g.
      ``"volta32gb"`` to pin a 32 GB V100 instead of a 16 GB GP100 on a mixed
      partition);
    * ``timeout_min`` / ``cpus_per_task`` / ``mem_gb`` / ``folder`` pass through
      directly, to the submitit-backed backends;
    * ``gpus_per_node`` passes through only when *wants_gpu*, i.e. when the
      estimator this infra will carry actually computes on the GPU;
    * ``mode`` passes through (Backend ``mode`` accepts
      ``"cached"``/``"force"``/``"read-only"``/``"retry"``, so the ``mode="force"``
      retry path works); an internal ``scoring_mode`` overrides it for the
      analysis alone, unless the run is read-only (see :func:`neuralreport.builders.forced_fanout_scoring_infra`).

    When ``folder`` is set without a (non-local) cluster we default to
    ``backend="Cached"`` so the step's output is persisted to disk.  Returns an
    empty dict when *infra* is ``None``.
    """
    if infra is None:
        return {}
    result: config.ConfigMapping = {}
    if infra.get("folder"):
        result["folder"] = str(infra["folder"])
    if "mode" in infra:
        result["mode"] = infra["mode"]
    if "scoring_mode" in infra and infra.get("mode") != "read-only":
        result["mode"] = infra["scoring_mode"]
    # A GPU only matters for the estimator this infra carries (see wants_gpu).
    gpu_bound = wants_gpu and bool(infra.get("gpus_per_node"))
    cluster = _resolve_cluster(infra.get("cluster"), gpu=gpu_bound)
    if cluster not in _CLUSTER_TO_BACKEND:
        # Refuse rather than degrade: ``--cluster`` takes no ``choices`` and
        # defaults from ``NEURALREPORT_DEFAULT_CLUSTER``, so a typo would
        # otherwise score every subject inline in the driver -- hours of silent
        # serial work that looks like a deliberate local run.
        known = sorted(str(k) for k in _CLUSTER_TO_BACKEND if k is not None)
        raise ValueError(
            f"unknown infra cluster {cluster!r}; expected one of {known} "
            f"(or no cluster at all, which runs inline)."
        )
    backend = _CLUSTER_TO_BACKEND[cluster]
    if backend != "Cached":
        result["backend"] = backend
        if backend == "ProcessPool":
            # The resource-derived count is an upper bound: an explicit max_jobs
            # may lower it but not oversubscribe a small machine or container.
            limit = _local_pool_jobs(infra.get("cpus_per_task"), infra.get("mem_gb"))
            result["max_jobs"] = min(infra.get("max_jobs") or limit, limit)
        elif backend == "LocalProcess" and infra.get("cluster") == "auto":
            result["max_jobs"] = 1  # the auto fallback for GPU work
        if backend in _SLURM_PLACEMENT_BACKENDS:
            if infra.get("max_jobs") is not None:
                result["max_jobs"] = infra["max_jobs"]
            placement = resolve_slurm_placement(
                infra, gpu=wants_gpu and bool(infra.get("gpus_per_node"))
            )
            for src, dst in (
                ("slurm_partition", "partition"),
                ("slurm_qos", "qos"),
                ("slurm_account", "account"),
            ):
                if placement.get(src):
                    result[dst] = placement[src]
            # ``slurm_constraint`` (infra dict) -> ``constraint`` (chains backend).
            if infra.get("slurm_constraint"):
                result["constraint"] = infra["slurm_constraint"]
        if backend in _SUBMITIT_BACKENDS:
            for key in _SUBMITIT_INFRA_KEYS:
                if key == "gpus_per_node" and not wants_gpu:
                    # The GPU is requested for the *extractor*
                    # (``_GPU_BOUND_EXTRACTORS``), and scoring inherits the same
                    # infra dict.  That cost nothing while scoring ran inline;
                    # fanned out it would hold an idle GPU per subject, behind a
                    # GPU queue, to run a CPU-only fit.
                    continue
                if infra.get(key) is not None:
                    result[key] = infra[key]
    elif result.get("folder"):
        result.setdefault("backend", "Cached")
    return result


def _scatter_cache_infra(
    analysis_infra: config.ConfigMapping, *, run_mode: str | None
) -> config.ConfigMapping:
    """Strip *analysis_infra* down to a cache-only backend for the ``ScatterDataset``.

    The scatter's infra exists to persist the gathered (all-subjects) array;
    distribution belongs on ``body.infra``, as ``ScatterDataset`` documents.  Give
    the scatter a submitit backend instead and it becomes a job that submits the
    per-subject jobs and then idles until they return -- against a walltime it
    shares with them -- so SLURM cancels the parent before its children can
    finish. A read-only scoring overlay does not freeze the gathered cache;
    an overall read-only run does. Force with read-only scoring uses a cached
    gather; the runner clears only that aggregate at execution time.
    """
    result = {k: v for k, v in analysis_infra.items() if k in ("folder", "mode")}
    if run_mode == "read-only":
        result["mode"] = "read-only"
    elif result.get("mode") == "read-only":
        result["mode"] = "cached" if run_mode in (None, "force") else run_mode
    if result.get("folder"):
        result["backend"] = "Cached"
    return result


def _inject_nested_infra(
    extractor_dict: config.ConfigMapping, infra: config.ConfigMapping
) -> None:
    """Propagate *infra* into the sub-extractors of an infra-less wrapper.

    Pass-through wrappers (``ToStatic``, ``CroppedExtractor``,
    ``TimeAggregatedExtractor``, ``AggregatedExtractor``) expose no ``infra``
    field of their own, but the extractor they wrap is the one doing the heavy
    compute.  Stopping at the wrapper therefore leaves that work running
    in-process on the submitting host (e.g. a routed ``ToStatic`` +
    ``HuggingFaceVideo`` chain decoding movie frames on the login node) while
    the rest of the chain fans out to the cluster.

    A nested config is recursed into only when its ``name`` resolves in the
    extractor registry, so sibling non-extractor sub-configs (``hf_config``,
    ``projection``, ...) are left alone.  Each one is copied before injection so
    the recursion never writes into the ``StudyValidation`` sub-dicts that the
    decode and encode builds share; a sequence of sub-extractors keeps its
    original list/tuple type, which pydantic distinguishes on some fields.
    """
    import neuralset.extractors as _nse

    registry = _nse.BaseExtractor._CLASSES

    def _is_extractor(value: object) -> bool:
        return isinstance(value, dict) and value.get("name") in registry

    for key, value in list(extractor_dict.items()):
        if key == "infra":
            continue
        if _is_extractor(value):
            nested = dict(tp.cast(config.ConfigMapping, value))
            _inject_infra(nested, infra)
            extractor_dict[key] = nested
        elif isinstance(value, (list, tuple)) and any(_is_extractor(v) for v in value):
            items: list[tp.Any] = []
            for item in value:
                if _is_extractor(item):
                    nested = dict(tp.cast(config.ConfigMapping, item))
                    _inject_infra(nested, infra)
                    items.append(nested)
                else:
                    items.append(item)
            extractor_dict[key] = items if isinstance(value, list) else tuple(items)


def _inject_infra(
    extractor_dict: config.ConfigMapping, infra: config.ConfigMapping
) -> None:
    """Propagate cluster ``infra`` keys into an extractor config dict in place.

    Only extractors that actually expose an ``infra`` field accept it; lightweight
    static extractors (e.g. ``LabelEncoder``, ``EventField`` used for categorical
    classification targets, or wrapper targets like ``ToStatic``) have no
    ``infra`` field and a strict pydantic model, so injecting one raises
    ``extra_forbidden``.  When the extractor class can be resolved and lacks an
    ``infra`` field, the wrapper itself is skipped but its nested sub-extractors
    still receive the infra via :func:`_inject_nested_infra`.  If the class
    cannot be resolved, the keys are injected.

    Class resolution goes through neuralset's extractor registry
    (``BaseExtractor._CLASSES``), which is keyed by the ``name`` discriminator
    and covers *every* concrete extractor -- including ones not re-exported at
    the top level of ``neuralset.extractors`` (e.g. wrapper/meta extractors such
    as ``ToStatic``).  A plain ``getattr(neuralset.extractors, name)`` would miss
    those and wrongly inject ``infra`` onto, say, the y (target) extractor of an
    fMRI decode chain, tripping ``extra_forbidden`` on the ``Segmenter``.

    The extractor ``infra`` only accepts ``"cached"``/``"force"``/``"read-only"``
    for ``mode``; any other value is skipped rather than propagated, leaving the
    extractor ``mode`` at its default (``"cached"``), which recomputes any
    genuinely missing item on its own.
    """
    name = extractor_dict.get("name")
    # Placement set in the extractor's own config always wins.
    own_placement = {
        key for key in _PLACEMENT_KEYS if (extractor_dict.get("infra") or {}).get(key)
    }
    cls: tp.Any = None
    if name is not None:
        import neuralset.extractors as _nse

        cls = _nse.BaseExtractor._CLASSES.get(name)
        if cls is None:
            cls = getattr(_nse, name, None)
        if cls is not None and "infra" not in getattr(cls, "model_fields", {}):
            _inject_nested_infra(extractor_dict, infra)
            return
    sub_infra = dict(extractor_dict.setdefault("infra", {}))
    extractor_dict["infra"] = sub_infra
    for key in _INFRA_PROPAGATE_KEYS:
        if key not in infra:
            continue
        value = infra[key]
        if key == "mode" and value not in _MAP_INFRA_MODES:
            continue
        if key == "mode" and ("scoring_mode" in infra or value == "read-only"):
            # A forced fan-out's scoring chain: an extractor configured with its
            # own ``mode="force"`` would re-force in every worker, so the
            # ``cached`` of :func:`neuralreport.builders.forced_fanout_scoring_infra` overrides it.
            sub_infra[key] = value
        elif key == "max_jobs":
            if value is not None:
                own_limit = sub_infra.get(key)
                sub_infra[key] = value if own_limit is None else min(own_limit, value)
        else:
            sub_infra.setdefault(key, value)
    if sub_infra.get("cluster") == "auto":
        gpu_bound = bool(sub_infra.get("gpus_per_node", _default_gpus_per_node(cls)))
        sub_infra["cluster"] = _resolve_cluster("auto", gpu=gpu_bound)
        if sub_infra["cluster"] != "slurm":  # the local fallback
            limit = (
                1
                if gpu_bound
                else _local_pool_jobs(
                    sub_infra.get("cpus_per_task"), sub_infra.get("mem_gb")
                )
            )
            sub_infra["max_jobs"] = min(sub_infra.get("max_jobs") or limit, limit)
    if sub_infra.get("cluster") in _SITE_SLURM_CLUSTERS:
        # Resolved per extractor from its *effective* GPU request: an explicit
        # ``gpus_per_node`` (e.g. the neuro front-end's ``0`` on a GPU route) wins,
        # else the extractor class's default ``infra`` -- GPU-backed extractors
        # (HuggingFace*, Wav2Vec, MelSpectrum, ...) default to 1, which exca only
        # applies after validation, so the raw config alone would miss it.  The
        # placement itself comes from :func:`resolve_slurm_placement` (run-wide /
        # GPU-only values over site defaults), unless the extractor set its own.
        gpus = sub_infra.get("gpus_per_node", _default_gpus_per_node(cls))
        for key, value in resolve_slurm_placement(infra, gpu=bool(gpus)).items():
            if key not in own_placement:
                sub_infra[key] = value


def _default_gpus_per_node(cls: tp.Any) -> int | None:
    """``gpus_per_node`` of extractor *cls*'s default ``infra`` (``None`` if unknown)."""
    field = getattr(cls, "model_fields", {}).get("infra")
    return getattr(getattr(field, "default", None), "gpus_per_node", None)


def _cgroup2_mount(mountinfo: str) -> tuple[Path, str] | None:
    """Mount point and root of the cgroup v2 filesystem in ``/proc/self/mountinfo``.

    Looked up rather than assumed at ``/sys/fs/cgroup``, which is only the usual
    location. ``None`` where cgroup v2 is not mounted (macOS, Windows, cgroup
    v1-only Linux).
    """
    for line in mountinfo.splitlines():
        fields, sep, tail = line.partition(" - ")
        if sep and tail.split()[:1] == ["cgroup2"]:
            parts = fields.split()
            return Path(parts[4]), parts[3]
    return None


def _cgroup_dirs(proc_self_cgroup: str, mountinfo: str) -> list[Path]:
    """This process's cgroup v2 directory and its ancestors, innermost first.

    *proc_self_cgroup* and *mountinfo* are the contents of ``/proc/self/cgroup``
    and ``/proc/self/mountinfo``. A SLURM step or a container sits in a nested
    cgroup, so the hierarchy root's ``memory.max`` / ``cpu.max`` describe the
    unbounded parent, not the job. Empty when cgroup v2 is not in use.
    """
    mount = _cgroup2_mount(mountinfo)
    path = next(
        (
            ln.split("::", 1)[1]
            for ln in proc_self_cgroup.splitlines()
            if ln.startswith("0::")
        ),
        None,
    )
    if mount is None or path is None:
        return []
    mount_point, mount_root = mount
    # A container may mount a sub-tree of the hierarchy: make the path relative
    # to what is mounted.
    root = mount_root.rstrip("/")
    if root and (path == root or path.startswith(root + "/")):
        path = path[len(root) :]
    current = mount_point / path.strip("/")
    dirs = [current]
    while current != mount_point and mount_point in current.parents:
        current = current.parent
        dirs.append(current)
    return dirs


def _own_cgroups() -> list[Path]:
    """This process's cgroup v2 directories, innermost first (empty if none)."""
    try:
        return _cgroup_dirs(
            Path("/proc/self/cgroup").read_text("utf8"),
            Path("/proc/self/mountinfo").read_text("utf8"),
        )
    except OSError:  # not Linux, or no procfs
        return []


def _cpu_quota() -> int | None:
    """CPUs allowed by the tightest cgroup CPU quota (``cpu.max``), if any."""
    quotas = []
    for cgroup in _own_cgroups():
        try:
            quota, period = (cgroup / "cpu.max").read_text("utf8").split()
        except (OSError, ValueError):
            continue
        if quota != "max":
            quotas.append(math.ceil(int(quota) / int(period)))
    return min(quotas) if quotas else None


def _available_cpus() -> int:
    """CPUs this process may actually use, not the ones the machine has.

    exca bounds its pool with ``os.cpu_count()``, which reports the host --
    inside a 4-CPU SLURM allocation on a 100-core node that is 100. Affinity
    reflects a cpuset (SLURM pinning), and a cgroup CPU quota (Kubernetes, CFS)
    further limits it without changing affinity, so the cap takes both.
    """
    try:
        cpus = len(os.sched_getaffinity(0))  # Linux; honors cpuset/SLURM pinning
    except AttributeError:  # pragma: no cover - non-Linux
        cpus = os.cpu_count() or 1
    quota = _cpu_quota()
    return max(1, min(cpus, quota) if quota is not None else cpus)


def _timeline_workers() -> int:
    """Worker cap for local process pools: per-timeline loading, and the
    ``auto`` fallback on a machine without SLURM (:func:`_resolve_cluster`).

    Only an upper bound: exca sizes the pool at
    ``min(n_timelines, cpu_count - 1, max_jobs)``.  It needs capping because each
    worker opens its own recording handles and holds its own events in memory,
    so an uncapped pool on a 100+ core node would spawn a worker per timeline.

    Clamped to the CPUs this process is allowed to use -- exca's own bound reads
    the host's count, which would oversubscribe a login node or a small
    allocation.
    """
    caps = [_DEFAULT_TIMELINE_WORKERS, _available_cpus()]
    memory_bound = _memory_bounded_workers()
    if memory_bound is not None:
        caps.append(memory_bound)
    return max(1, min(caps))


def _memory_headroom() -> int | None:
    """Bytes of memory a new worker could still use, or ``None`` if unknown.

    The smallest ``memory.max`` minus charged, non-reclaimable memory (``anon``,
    ``shmem``, ``kernel`` and ``sock`` in ``memory.stat``) over this process's
    cgroup and every ancestor with a finite limit -- not ``memory.current``, whose page cache from reading
    recordings fills most of a login pod's counter but is reclaimable. A SLURM
    job's cgroup carries its memory request, so this bounds a pool there too.
    With no finite cgroup limit, ``psutil.virtual_memory().available`` stands in
    when psutil is installed (``MemAvailable`` on Linux, which already discounts
    reclaimable cache). Python's own APIs (``os.sysconf``) report the host, not
    a container's limit, so they are not used.
    """
    headrooms = []
    for cgroup in _own_cgroups():
        try:
            limit = (cgroup / "memory.max").read_text("utf8").strip()
        except OSError:
            continue
        if limit == "max":
            continue
        try:
            stat = (cgroup / "memory.stat").read_text("utf8")
        except OSError:
            stat = ""
        used = 0
        for line in stat.splitlines():
            key, _, value = line.partition(" ")
            # Charged and not reclaimable: process memory and kernel memory
            # (``kernel`` sums stacks, page tables, slab, ...; older kernels
            # without it are close enough with these alone).
            if key in ("anon", "shmem", "kernel", "sock"):
                used += int(value)
        headrooms.append(max(0, int(limit) - used))
    if headrooms:
        # Each finite ancestor can OOM-kill us on its own: a roomy child inside
        # a nearly full parent has only the parent's remainder.
        return min(headrooms)
    try:
        import psutil
    except ImportError:
        return None
    return int(psutil.virtual_memory().available)


def _memory_bounded_workers(budget_gb: float | None = None) -> int | None:
    """Workers the memory headroom leaves room for, or ``None`` if unknown.

    Each worker is budgeted *budget_gb*, by default ``NEURALREPORT_WORKER_MEM_GB``
    (3); see :func:`_memory_headroom` for what counts as headroom.
    """
    headroom = _memory_headroom()
    if headroom is None:
        return None
    if budget_gb is None:
        budget_gb = float(
            os.environ.get("NEURALREPORT_WORKER_MEM_GB", _DEFAULT_WORKER_MEM_GB)
        )
    return max(1, int(headroom // (budget_gb * 2**30)))


def _missing_timelines(study_config: config.ConfigMapping, mode: str | None) -> int:
    """How many of the run's query-selected timelines the cache lacks."""
    import neuralset as ns

    study = ns.Study.model_validate(study_config)
    selected = study.branches(None)
    if mode == "force":
        return len(selected)
    uid, keyer, handle = _timeline_cache.lookup(study)
    cached = set(handle.cache_dict.keys())
    return sum(keyer.branch_uid(uid, tl) not in cached for tl in selected)


def _timelines_cluster(study_config: config.ConfigMapping, mode: str | None) -> str:
    """``"local"`` (driver pool) or ``"slurm"`` for loading the study's timelines.

    ``NEURALREPORT_TIMELINES_CLUSTER`` picks: ``local``, ``slurm``, or ``auto``
    (default), which sends a cold load to SLURM once at least
    ``NEURALREPORT_TIMELINES_SLURM_MIN`` (default 256) of the selected timelines
    are missing: below that, the local pool finishes before a queued job would
    start. A warm run submits nothing either way, and the backend is excluded
    from every cache uid, so the choice never moves a cache entry. Without
    ``sbatch`` it is always local.
    """
    choice = os.environ.get("NEURALREPORT_TIMELINES_CLUSTER", "auto")
    if choice not in ("auto", "local", "slurm"):
        raise ValueError(
            f"NEURALREPORT_TIMELINES_CLUSTER={choice!r}; expected auto, local or slurm"
        )
    if choice == "local" or not _slurm_reachable():
        if choice == "slurm":
            logger.warning("No SLURM here; loading timelines on the local pool")
        return "local"
    if choice == "slurm":
        return "slurm"
    if mode == "read-only":
        return "local"  # computes nothing
    key = (
        study_config["name"],
        study_config["path"],
        study_config["timelines"]["infra"]["folder"],
        study_config.get("query"),
        mode,
    )
    if key not in _TIMELINES_CHOICE:
        threshold = int(
            os.environ.get(
                "NEURALREPORT_TIMELINES_SLURM_MIN", _DEFAULT_TIMELINES_SLURM_MIN
            )
        )
        try:
            missing = _missing_timelines(study_config, mode)
        except Exception as exc:  # noqa: BLE001 - e.g. not downloaded yet
            logger.debug("Could not count missing timelines: %s", exc)
            missing = 0
        _TIMELINES_CHOICE[key] = "slurm" if missing >= threshold else "local"
        logger.info(
            "%d timeline(s) of %s to load: %s",
            missing,
            study_config["name"],
            "SLURM" if _TIMELINES_CHOICE[key] == "slurm" else "local pool",
        )
    return _TIMELINES_CHOICE[key]
