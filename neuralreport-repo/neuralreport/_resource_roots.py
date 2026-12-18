# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

from . import _utils, cache_graph, cache_urls


def _binding(root_id: str, directory: str | Path) -> tuple[str, Path]:
    if not cache_graph.is_cache_root_id(root_id) or len(root_id) != 16:
        raise ValueError(
            f"Invalid report-resource root ID {root_id!r}; use the 16-hex "
            "cache_deps.cache_root value from the report summary"
        )
    if directory == "":
        raise ValueError(f"Report-resource root {root_id} requires a directory")
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Report-resource root {root_id} is not a directory: {root}")
    return root_id, root


def parse_resource_roots(values: tp.Iterable[str] | None) -> dict[str, Path]:
    """Parse explicit recorded-resource-ID-to-analysis-directory bindings."""
    roots: dict[str, Path] = {}
    for value in values or ():
        root_id, separator, directory = value.partition("=")
        if not separator:
            raise ValueError("--resource-root expects ROOT_ID=PATH")
        root_id, root = _binding(root_id, directory)
        if root_id in roots and roots[root_id] != root:
            raise ValueError(
                f"Report-resource root {root_id} has conflicting directories"
            )
        roots[root_id] = root
    return roots


def resolve_resource_roots(
    output_dir: str | Path,
    cache_dir: str | Path | None = None,
    resource_roots: tp.Mapping[str, str | Path] | None = None,
) -> dict[str, Path]:
    """Resolve known analysis-cache roots, with explicit recorded-ID bindings first.

    A binding may identify a relocated cache; it is an operator assertion of
    resource provenance, not a claim that the directory's contents were hashed.
    """
    output = Path(output_dir).expanduser().resolve()
    default = _utils.resolve_cache_dir(output, cache_dir).resolve()
    roots = {cache_graph.cache_root_id(default): default}
    colocated = output / ".cache"
    if _utils.contained_path(output, ".cache") == colocated:
        roots[cache_graph.cache_root_id(colocated)] = colocated
    for root_id, directory in (resource_roots or {}).items():
        root_id, root = _binding(root_id, directory)
        roots[root_id] = root
    return roots


def source_path(
    relative: Path,
    output_dir: Path,
    source_root: Path | None,
    default_root: Path,
    known_roots: tp.Iterable[Path],
    relocate_colocated: bool = False,
) -> tuple[Path, Path, bool]:
    """Map one served resource path to its declared source directory."""
    root = source_root if source_root is not None else default_root
    if relative.parts[0] == cache_urls.CACHE_URL_PREFIX or (
        relative.parts[0] == ".cache" and relocate_colocated
    ):
        return root / Path(*relative.parts[1:]), root, True
    target = output_dir / relative
    for candidate in dict.fromkeys([root, *known_roots]):
        if target.is_relative_to(candidate):
            return target, candidate, True
    return target, output_dir, False
