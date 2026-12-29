# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

from exca.steps import backends, base, identity, patterns

import neuralset as ns

from .cache_urls import cache_entry_path, cache_relative_url


def lookup(
    study_instance: ns.Study,
) -> tuple[str, patterns._BranchKeyer, backends.LookupHandle]:
    """Uid, branch keyer and lookup handle of the study's per-timeline cache.

    exca has no public accessor for a ``Scatter``'s per-branch cache, so this
    mirrors ``Scatter.lookup``'s own resolution. It is the only place neuralreport
    reaches for that; see "exca API surface" in ``docs/architecture.md``.
    """
    uid = identity.materialize_uid(study_instance, identity.NoValue())
    keyer = patterns._BranchKeyer.from_scatter(study_instance, ())
    handle = study_instance.timelines.lookup(_runner=base.Runner(keyer.steps), _uid=uid)
    return uid, keyer, handle


def events_url_map(
    study_instance: ns.Study,
    report_dir: Path,
    served_root: Path,
) -> dict[str, str]:
    """Map each timeline string to a report-relative URL for its cached parquet.

    The interactive events table reads per-timeline events straight from the
    parquet files that the study's per-timeline loader already writes into the
    exca cache: directly when the cache is colocated under the served root, else
    through the virtual ``_cache/`` prefix (see
    :func:`~neuralreport.cache_urls.cache_relative_url`).

    The cache key is derived from the study object itself (its per-branch
    uids), not by parsing the on-disk key string.
    exca shortens/hashes any ``item_uid`` longer than 256 chars (see
    :class:`exca.utils.ShortItemUid`), so decoding the key string directly
    would fail for studies with long timeline dicts.  Building
    ``key -> timeline`` from :meth:`Study.iter_timelines` +
    :meth:`Study._to_timeline_string` matches whatever exca actually stored,
    short or hashed.

    Parameters
    ----------
    study_instance : Study
        The events study instance, already ``run()``, whose per-timeline
        loader cache holds one parquet per timeline.
    report_dir : Path
        Directory the report HTML lives in (the base for the relative URLs).
    served_root : Path
        The directory expected to be served over HTTP.

    Returns
    -------
    dict[str, str]
        ``{timeline_string: relative_parquet_url}`` for every cached timeline.

    Raises
    ------
    ValueError
        When the timeline cache has no folder, or its parquet files fall
        outside both *served_root* and that folder.
    """
    infra = study_instance.timelines.infra
    if infra is None or infra.folder is None:
        raise ValueError(
            "Timeline cache has no folder; cannot serve events from parquet. "
            "Use a colocated cache (output_dir/.cache)."
        )
    uid, keyer, handle = lookup(study_instance)
    cd = handle.cache_dict

    # Keys from the study, not on-disk strings: ShortItemUid may hash long uids.
    key_to_tlstr: dict[str, str] = {
        keyer.branch_uid(uid, tl): study_instance._to_timeline_string(tl)
        for tl in study_instance.iter_timelines()
    }

    url_map: dict[str, str] = {}
    # Iterate the on-disk cache: query-excluded timelines are absent, so skipped.
    for key in cd:
        tl_str = key_to_tlstr.get(key)
        if tl_str is None:
            continue
        parquet_abs = cache_entry_path(cd, key)
        url = cache_relative_url(parquet_abs, report_dir, served_root, infra.folder)
        if url is None:
            raise ValueError(
                f"Timeline cache {parquet_abs} is neither under the served root "
                f"{served_root} nor the cache {infra.folder}; the events table "
                "cannot link to it."
            )
        url_map[tl_str] = url
    return url_map
