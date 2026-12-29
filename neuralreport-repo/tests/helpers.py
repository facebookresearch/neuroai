# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared, importable test data and helpers for the neuralreport test suite.

Kept separate from ``conftest.py`` (which holds pytest fixtures and the toy
``Test2023Meg`` study registration): pytest discourages importing symbols from
a ``conftest`` module, so reusable constants/helpers live here and test modules
import them with ``from helpers import ...`` (the ``tests/`` directory is on
``sys.path`` under pytest's default prepend import mode).
"""

import contextlib
import json
import os
import threading
import typing as tp
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import exca.steps

from neuralreport import StudyValidation
from neuralreport._utils import record_path_for
from neuralreport.cache_graph import cache_root_id

# A hand-authored stand-in for the (now-deleted) committed ``test2023meg.toml``:
# auto-routing never commits TOMLs into a package, so there is no discovery
# registry to pull a fixture config from -- tests build one directly instead.
TEST2023MEG_VALIDATION = StudyValidation.model_validate(
    {
        "description": "Toy sliding-window decoding of Word events from MEG",
        "event_type": "Word",
        "start": 0.0,
        "stop": 0.5,
        "neuro": {"name": "MegExtractor", "frequency": 100},
        "extractor": {"name": "WordLength", "aggregation": "trigger"},
        "model": {"estimator": {"name": "RidgeCV"}},
        "cv": {"name": "Cv", "n_splits": 2},
        "scoring": {"name": "corr", "metric_name": "Pearson r"},
        "decoding": {},
        "evoked": {},
    }
)
DISCOVERED = {"Test2023Meg": TEST2023MEG_VALIDATION}


def _make_synthetic_scores(n_subjects: int = 3, n_times: int = 4):
    """Helper: small xarray of SlidingWindow-shaped synthetic scores."""
    import numpy as np
    import xarray

    subjects = [f"Test2023Meg/{i}" for i in range(n_subjects)]
    data = np.linspace(0.0, 0.5, n_subjects * n_times).reshape(
        n_subjects, 1, 1, 1, 1, 1, n_times
    )
    return xarray.DataArray(
        data=data,
        dims=[
            "subject",
            "split",
            "dim",
            "train_shift",
            "test_shift",
            "test_time",
            "train_time",
        ],
        coords={
            "subject": subjects,
            "split": [0],
            "dim": [0],
            "train_shift": [0],
            "test_shift": [0],
            "test_time": [0],
            "train_time": list(np.linspace(0.0, 0.3, n_times)),
        },
    )


class LedgerGen(exca.steps.Step):
    """Tiny generator step for cache-ownership tests."""

    value: float = 1.0

    def _run(self, value: float = 0) -> float:
        return value + self.value


class LedgerBody(exca.steps.Step):
    """A step with an ``over`` field: its folder reads as a scatter branch."""

    over: str = ""
    coeff: float = 2.0

    def _run(self, value: float) -> float:
        return value * self.coeff


def scatter_like_chain(cache: "str | Path", coeff: float = 2.0) -> exca.steps.Chain:
    """``LedgerGen -> LedgerBody(over=...)`` cached under *cache* (inline)."""
    infra: tp.Any = {"backend": "Cached", "folder": cache}
    return exca.steps.Chain(
        steps=[LedgerGen(), LedgerBody(over="subject", coeff=coeff)], infra=infra
    )


#: Stamp every helper-written snapshot carries unless a test asks for another.
STAMP = "20260101T000000Z"


def report_rel(key: str, stamp: str = STAMP) -> str:
    """Output-dir-relative report path of the *key* snapshot taken at *stamp*.

    ``"kept2020"`` -> ``"kept2020/kept2020_20260101T000000Z_validation.html"``.
    A key carrying a task/tier suffix lands in its study's folder, as the
    runner writes it: ``"bom_light"`` -> ``"bom/bom_light_<stamp>_..."``.
    """
    from neuralreport._snapshots import report_filename

    return f"{key.split('_')[0]}/{report_filename(key, stamp)}"


def write_snapshot(
    output_dir: "str | Path",
    key: str,
    fields: dict,
    *,
    stamp: str = STAMP,
    html: str = "<html/>",
) -> Path:
    """Write one report snapshot: its HTML plus the record beside it.

    *fields* is the flat view :func:`write_record` takes, with ``report``
    filled in from *key* and *stamp* (:func:`report_rel`) -- so a test that
    needs a second snapshot of the same report just passes a later *stamp*.
    Returns the record path.
    """
    output_dir = Path(output_dir)
    report = report_rel(key, stamp)
    path = output_dir / report
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return write_record(output_dir, key, {**fields, "report": report})


def write_record(output_dir: "str | Path", key: str, fields: dict) -> Path:
    """Write a per-report record (``<stem>.summary.json``) from flat *fields*.

    *fields* is the flat view (``report``, ``study``, ``figures``, ...,
    ``verdict``, ``cache_deps``, plus any top-level record keys like
    ``timings``); the landing-page keys go under the record's ``index`` block.
    The record lands next to ``output_dir / fields["report"]``, or at
    :func:`report_rel`'s path for *key* when there is no ``report`` (a record
    whose report is gone, which readers must still find).  Returns its path.
    """
    index_keys = {
        "study",
        "task",
        "device",
        "report",
        "figures",
        "primary",
        "primary_kind",
        "spatial",
        "tier",
        "tier_description",
        "tier_query",
    }
    output_dir = Path(output_dir)
    record = {k: v for k, v in fields.items() if k not in index_keys}
    record["index"] = {k: v for k, v in fields.items() if k in index_keys}
    report = fields.get("report")
    rel = report if isinstance(report, str) and report else report_rel(key)
    path = record_path_for(output_dir / rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


@contextlib.contextmanager
def edit_record(report: str | Path, keep_mtime: bool = False) -> tp.Iterator[tp.Any]:
    """Edit the JSON record of *report* in place, rewritten when the block exits.

    *keep_mtime* restores the record's mtime, so only a content check can see the edit.
    """
    path = record_path_for(report)
    before = path.stat()
    record = json.loads(path.read_text("utf8"))
    yield record
    path.write_text(json.dumps(record), encoding="utf8")
    if keep_mtime:
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def record_cache_dependencies(
    output: Path, cache: Path, tops: list[str], html: str = "<html/>"
) -> None:
    """Write report ``study/study_validation.html`` (*html*) granting *cache*'s *tops*."""
    report = output / "study" / "study_validation.html"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(html, encoding="utf8")
    write_record(
        output,
        "study",
        {
            "study": "Study",
            "report": "study/study_validation.html",
            "cache_deps": {"cache_root": cache_root_id(cache), "top_level": tops},
        },
    )


@contextlib.contextmanager
def serving(handler: tp.Any) -> tp.Iterator[str]:
    """Serve *handler* (a ``_make_handler`` factory) on loopback; yields the base URL."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(  # 10 ms shutdown instead of 0.5 s
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@contextlib.contextmanager
def fetch(
    url: str, method: str = "GET", headers: dict[str, str] | None = None
) -> tp.Iterator[tp.Any]:
    """Open *url*; yields the response, or the ``HTTPError`` of an error status."""
    request = urllib.request.Request(url, method=method, headers=headers or {})
    try:
        response = urllib.request.urlopen(request, timeout=5)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        yield response


def status(url: str, method: str = "GET", headers: dict[str, str] | None = None) -> int:
    """HTTP status code of a request to *url*."""
    with fetch(url, method, headers) as response:
        return response.status


def _triaxial_opm_info(
    n_loc: int = 8, opm_coil: bool = True, pos: tp.Any = None, center: tp.Any = None
) -> tp.Any:
    """Triaxial OPM layout: per location one radial and two tangential channels.

    ``opm_coil=False`` keeps the default magnetometer coil, as in an ``Info``
    rebuilt from a neuro cache written before coil types were stored.  *pos*
    (n_loc, 3) overrides the random upper-hemisphere positions; radial axes
    point away from *center* (default: the origin).
    """
    import mne
    import numpy as np

    if pos is None:
        rng = np.random.default_rng(0)
        pos = rng.normal(size=(n_loc, 3))
        pos[:, 2] = np.abs(pos[:, 2]) + 0.5  # upper hemisphere
        pos = 0.09 * pos / np.linalg.norm(pos, axis=1, keepdims=True)
    center = np.zeros(3) if center is None else np.asarray(center)
    names, locs = [], []
    for i, p in enumerate(pos):
        radial = (p - center) / np.linalg.norm(p - center)
        tan1 = np.cross(radial, [0.0, 0.0, 1.0] if abs(radial[2]) < 0.9 else [1.0, 0, 0])
        tan1 /= np.linalg.norm(tan1)
        tan2 = np.cross(radial, tan1)
        for axis, ez in (("Z", radial), ("X", tan1), ("Y", tan2)):
            names.append(f"{axis}{i}")
            loc = np.zeros(12)
            loc[:3], loc[9:12] = p, ez
            locs.append(loc)
    info = mne.create_info(names, sfreq=100.0, ch_types="mag")
    for ch, loc in zip(info["chs"], locs):
        ch["loc"][:] = loc
        # MNE groups colocated channels by orientation only for OPM coils.
        if opm_coil:
            ch["coil_type"] = mne.io.constants.FIFF.FIFFV_COIL_QUSPIN_ZFOPM_MAG2
    return info


def _device_frame_opm_info(registered: bool = True, opm_coil: bool = True) -> tp.Any:
    """Partial OPM array in a tilted, shifted device frame (like QuSpin's).

    In head coordinates: a dense cluster over the back of the head plus sparse
    sensors elsewhere on a 10 cm sphere around (0, 0, 0.04).  The array is then
    tilted 70 deg about x and shifted ~25 cm; ``dev_head_t`` undoes that when
    *registered*, else it stays identity.
    """
    import mne
    import numpy as np

    rng = np.random.default_rng(1)

    def cap(n: int, theta: tuple[float, float], phi: tuple[float, float]) -> tp.Any:
        t = np.radians(rng.uniform(*theta, n))
        f = np.radians(rng.uniform(*phi, n))
        return 0.1 * np.c_[np.sin(t) * np.cos(f), np.sin(t) * np.sin(f), np.cos(t)]

    center = np.array([0.0, 0.0, 0.04])
    head = center + np.r_[cap(40, (40, 80), (-120, -60)), cap(16, (10, 70), (-180, 180))]
    a = np.radians(70)
    tilt = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    shift = np.array([0.0, 0.035, -0.244])
    info = _triaxial_opm_info(
        pos=head @ tilt.T + shift, center=center @ tilt.T + shift, opm_coil=opm_coil
    )
    if registered:
        head_dev = np.eye(4)
        head_dev[:3, :3], head_dev[:3, 3] = tilt, shift
        info["dev_head_t"] = mne.transforms.Transform(
            "meg", "head", np.linalg.inv(head_dev)
        )
    return info, head
