# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import json
import logging
import os
import tomllib
import typing as tp
from pathlib import Path

from .. import _resource_roots
from ..cache_urls import external_cache_root

logger = logging.getLogger("neuralreport.cli")  # preserve CLI log filters


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("NEURALREPORT_OUTPUT_DIR"),
        help=(
            "Directory holding the generated reports (their manifests define "
            "what must be exported to serve them). Defaults to the "
            "NEURALREPORT_OUTPUT_DIR environment variable when set."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("NEURALREPORT_CACHE_DIR"),
        help=(
            "Default analysis cache for referenced report figures/events; "
            "download/model caches are not collected. Defaults to "
            "NEURALREPORT_CACHE_DIR, otherwise <output-dir>/.cache."
        ),
    )
    parser.add_argument(
        "--resource-root",
        action="append",
        metavar="ROOT_ID=PATH",
        help=(
            "Bind a recorded cache_deps.cache_root ID (16 lowercase hex) to an "
            "additional or relocated analysis cache (repeatable). Supplements "
            "or overrides that ID, not the default computation cache. "
            "Cannot combine with --single-file."
        ),
    )
    parser.add_argument(
        "--study",
        action="append",
        default=None,
        dest="study",
        help=(
            "Restrict the export to one or more study names (case-insensitive; "
            "repeatable). When omitted, every report in the output dir is "
            "exported."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help=(
            "Emit the machine-readable export manifest as JSON instead of a "
            "table. When combined with --single-file, the JSON gains a "
            "'single_file' key listing the copies written (stdout stays pure "
            "JSON)."
        ),
    )
    parser.add_argument(
        "--build-explorer",
        action="store_true",
        help=(
            "Build the index's Studies pane from declared metadata before rebuilding the index. "
            "Writes a build-only fragment and local runtime assets; never runs studies or uploads files."
        ),
    )
    parser.add_argument(
        "--explorer-config",
        type=Path,
        help="Explorer presentation TOML; requires --build-explorer.",
    )
    parser.add_argument(
        "--no-build-index",
        action="store_true",
        dest="no_build_index",
        help=(
            "Skip rebuilding index.html before exporting. By default it is "
            "rebuilt from the current per-report records so the exported copy "
            "always reflects the reports actually being exported."
        ),
    )
    parser.add_argument(
        "--all-snapshots",
        action="store_true",
        dest="all_snapshots",
        help=(
            "Export every snapshot still on disk, not only the latest of each "
            "study/task/tier. The extra reports are not linked from "
            "index.html; use it to archive a study's history."
        ),
    )
    parser.add_argument(
        "--single-file",
        action="store_true",
        dest="single_file",
        help=(
            "Also write a self-contained <report>.single.html per report: every "
            "figure inlined as its cached SVG, no external scripts or CDN "
            "references, so one file can be mailed or archived on its own. The "
            "interactive events browser is omitted. Creating the file requires "
            "access to the Alpine.js CDN and its upstream MIT notice; opening it does not."
        ),
    )
    parser.add_argument(
        "--layout",
        choices=("tabs", "flat"),
        default="tabs",
        help="Self-contained export layout: tabs by default; flat shows all tasks. One task has no tab bar.",
    )
    parser.add_argument(
        "--single-file-dir",
        default=None,
        dest="single_file_dir",
        help=(
            "Destination root for --single-file, preserving report-relative "
            "study folders to avoid filename collisions. By default copies "
            "are written beside their source reports."
        ),
    )


def run(args: argparse.Namespace) -> None:
    if args.output_dir is None:
        raise SystemExit(
            "error: --output-dir is required (or set NEURALREPORT_OUTPUT_DIR)"
        )
    if args.single_file and args.resource_root:
        raise SystemExit(
            "error: --single-file cannot be combined with --resource-root; "
            "the offline writer supports only the default analysis cache"
        )
    try:
        resource_roots = _resource_roots.parse_resource_roots(args.resource_root)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    if args.explorer_config is not None and not args.build_explorer:
        raise SystemExit("error: --explorer-config requires --build-explorer")
    if args.build_explorer and args.no_build_index:
        raise SystemExit("error: --build-explorer requires rebuilding the index")
    from ..export import collect_export_files, manifest_to_dict, render_export_report

    if args.build_explorer:
        from .. import study_explorer  # optional site build

        explorer_config = None
        if args.explorer_config is not None:
            with args.explorer_config.open("rb") as stream:
                explorer_config = tomllib.load(stream)
        explorer_html = study_explorer.build_explorer(
            args.output_dir, config=explorer_config
        )

    # Rebuild index.html once first so it reflects the current manifests before
    # its files get isolated below (on by default; --no-build-index skips it).
    # Never let an index failure block the export.
    if not args.no_build_index:
        try:
            from ..index import build_index

            if args.build_explorer:
                build_index(
                    args.output_dir,
                    args.cache_dir,
                    resource_roots=resource_roots,
                    trusted_explorer_html=explorer_html,
                )
            else:
                build_index(
                    args.output_dir, args.cache_dir, resource_roots=resource_roots
                )
        except Exception as exc:  # noqa: BLE001 - index is best-effort
            if args.build_explorer:
                raise
            logger.warning("Index generation failed: %s", exc)

    manifest = collect_export_files(
        args.output_dir,
        args.cache_dir,
        resource_roots=resource_roots,
        studies=args.study,
        all_snapshots=args.all_snapshots,
    )
    # --json promises one machine-readable document on stdout, so the
    # conversions report themselves inside the payload there and print their
    # progress only for a human reader.
    single_file = None
    if args.single_file:
        single_file = _write_single_files(
            manifest,
            args.output_dir,
            args.single_file_dir,
            progress=not args.as_json,
            layout=args.layout,
            cache_dir=args.cache_dir,
        )
        manifest = collect_export_files(
            args.output_dir,
            args.cache_dir,
            resource_roots=resource_roots,
            studies=args.study,
            all_snapshots=args.all_snapshots,
        )
    if not args.as_json:
        print(render_export_report(manifest))

    if args.as_json:
        payload = manifest_to_dict(manifest)
        if single_file is not None:
            payload["single_file"] = single_file
        print(json.dumps(payload, indent=2))


def _write_single_files(
    manifest: tp.Any,
    output_dir: str | Path,
    dest_dir: str | None,
    *,
    progress: bool = True,
    layout: tp.Literal["tabs", "flat"] = "tabs",
    cache_dir: str | None = None,
) -> list[dict[str, tp.Any]]:
    """Write a self-contained copy of every report in *manifest*.

    ``index.html`` is skipped: it has no figures to inline and renders its whole
    matrix client-side from the manifest JSON, so a script-free copy would be an
    empty page.

    Returns one result dict per report, so ``--json`` can report the conversions
    in its payload instead of appending prose to a JSON document.  *progress*
    prints the same results as they happen, for a human reader.
    """
    reports = [
        f
        for f in manifest.files
        if f.kind == "report" and Path(f.rel_path).name != "index.html"
    ]
    if not reports:
        if progress:
            print("\nNo report HTML to convert with --single-file.")
        return []

    if progress:
        print("\nSelf-contained copies:")
    served_root = Path(output_dir).resolve()

    # Reported as each one lands rather than collected first: converting a
    # study's worth of reports takes long enough that silence reads as a hang.
    results: list[dict[str, tp.Any]] = []
    for entry in sorted(reports, key=lambda e: e.rel_path):
        row = _convert_single_file(
            entry, dest_dir, served_root, layout, cache_dir=cache_dir
        )
        results.append(row)
        if row["error"] is not None:
            logger.warning("Could not convert %s: %s", row["rel_path"], row["error"])
        if progress:
            print(_single_file_line(row))
    return results


def _convert_single_file(
    entry: tp.Any,
    dest_dir: str | None,
    served_root: Path,
    layout: tp.Literal["tabs", "flat"] = "tabs",
    cache_dir: str | None = None,
) -> dict[str, tp.Any]:
    """Convert one report into a result row.  A failure is a row too."""
    from ..single_file import write_single_file

    row: dict[str, tp.Any] = {
        "rel_path": entry.rel_path,
        "source": str(entry.path),
        "path": None,
        "size_bytes": None,
        "error": None,
    }
    # With no --single-file-dir the copy lands beside its source, so a manifest
    # naming a report outside the output tree would have this command write
    # outside the tree it was pointed at.  The manifest is data, not code:
    # check rather than trust it.
    source = Path(entry.path).resolve()
    if not source.is_relative_to(served_root):
        return {**row, "error": f"report lies outside {served_root}"}
    try:
        resource_cache_root = external_cache_root(served_root, cache_dir)
        out = write_single_file(
            source,
            dest_dir,
            served_root=served_root,
            layout=layout,
            cache_dir=str(resource_cache_root)
            if resource_cache_root is not None
            else cache_dir,
        )
    except Exception as exc:  # noqa: BLE001 - one bad report must not stop the rest
        return {**row, "error": str(exc)}
    return {**row, "path": str(out), "size_bytes": out.stat().st_size}


def _single_file_line(row: dict[str, tp.Any]) -> str:
    """One line of the human listing for a converted report."""
    from .._utils import human_bytes

    if row["error"] is not None:
        return f"  {'failed':>10}  {row['rel_path']}: {row['error']}"
    return f"  {human_bytes(row['size_bytes']):>10}  {row['path']}"
