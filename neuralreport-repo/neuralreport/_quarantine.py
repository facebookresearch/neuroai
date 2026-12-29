# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import logging
import shutil
import typing as tp
from pathlib import Path

if tp.TYPE_CHECKING:
    from .treeshake import QuarantineMove

logger = logging.getLogger("neuralreport.treeshake")  # preserve treeshake log filters


def destination_path(
    move: QuarantineMove, cache_root: Path, output_root: Path, quarantine_root: Path
) -> Path:
    """Require the plan's destination to match the source's mirrored path."""
    if move.kind == "orphaned_branch":
        source_root, destination_root = cache_root, quarantine_root
    elif move.kind == "superseded_snapshot":
        source_root, destination_root = output_root, quarantine_root / "_reports"
    else:
        raise ValueError(f"Unknown quarantine move kind: {move.kind!r}")

    source = move.src.resolve()
    if (
        move.src.is_symlink()
        or source == source_root
        or not source.is_relative_to(source_root)
        or source.is_relative_to(quarantine_root)
        or quarantine_root.is_relative_to(source)
    ):
        raise ValueError(f"Invalid quarantine source: {move.src}")
    destination = destination_root / source.relative_to(source_root)
    if move.dest.absolute() != destination or destination.resolve() != destination:
        raise ValueError(f"Invalid quarantine destination: {move.dest}")
    return destination


def move_candidates(
    moves: list[QuarantineMove],
    *,
    checks: tp.Mapping[str, tp.Callable[[Path], bool]],
    cache_root: Path,
    output_root: Path,
    quarantine_root: Path,
) -> list[QuarantineMove]:
    """Execute the preflighted plan, checking each source and destination again."""
    applied = []
    for move in moves:
        if not move.src.exists():
            logger.warning("Skipping %s (source no longer exists)", move.src)
            continue
        if not checks[move.kind](move.src):
            logger.warning("Skipping %s: no longer reclaimable", move.src)
            continue
        destination = destination_path(move, cache_root, output_root, quarantine_root)
        if destination.exists():
            logger.warning("Skipping %s (destination already exists)", destination)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(move.src), str(destination))
        applied.append(move)
    return applied
