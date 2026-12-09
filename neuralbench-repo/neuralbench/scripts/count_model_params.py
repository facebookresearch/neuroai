# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Count backbone parameters for neuralbench models.

Builds each :data:`neuralbench.plots._models.MODELS` entry that has a ``builder``,
subtracts its ``backbone_subtract`` modules (the task-specific head, whose size
depends on ``n_outputs``) and writes the counts to ``neuralbench/plots/model_params.json``,
which the plots and the LaTeX tables read (``MODEL_PARAMS``).

Usage::

    python neuralbench-repo/neuralbench/scripts/count_model_params.py
    python neuralbench-repo/neuralbench/scripts/count_model_params.py --check
"""

import argparse
import sys

from torch import nn

from neuralbench.plots import _models
from neuralbench.plots._style import format_params


def _n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _resolve_attr(model: nn.Module, dotted: str) -> nn.Module | None:
    sub: nn.Module | None = model
    for part in dotted.split("."):
        sub = getattr(sub, part, None)  # type: ignore[assignment]
        if sub is None:
            return None
    return sub if isinstance(sub, nn.Module) else None


def _backbone_n_params(model: nn.Module, subtract: tuple[str, ...]) -> int:
    total = _n_params(model)
    for attr in subtract:
        sub = _resolve_attr(model, attr)
        if sub is not None:
            total -= _n_params(sub)
    return total


def _print_children(name: str, model: nn.Module) -> None:
    print(f"\n  [{name}] top-level children:")
    for child_name, child in model.named_children():
        print(f"    {child_name:30s} {_n_params(child):>12,}")
    print(f"    {'TOTAL':30s} {_n_params(model):>12,}")


def count_all() -> dict[str, int]:
    results: dict[str, int] = {}
    for entry in _models.MODELS:
        if entry.builder is None:
            continue
        print(f"\n=== {entry.name} ===")
        model = entry.builder()
        _print_children(entry.name, model)
        results[entry.name] = _backbone_n_params(model, entry.backbone_subtract)
    return results


def _check(results: dict[str, int]) -> int:
    """Compare *results* against the cached JSON values; return exit code."""
    cached = _models.load_param_counts()
    mismatches: list[str] = []
    for name, n in results.items():
        if cached.get(name) != n:
            mismatches.append(f"  {name}: computed={n:,}  cached={cached.get(name)!r}")
    if mismatches:
        print("\nCached parameter counts differ from freshly computed values:")
        print("\n".join(mismatches))
        return 1
    print("\nAll cached parameter counts match freshly computed values.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Compare freshly computed counts against the cached JSON values "
            "without rewriting the cache. Exit non-zero on mismatch."
        ),
    )
    args = parser.parse_args()

    results = count_all()

    print("\n" + "=" * 55)
    print("  Model backbone parameter counts")
    print("=" * 55)
    for name, n in results.items():
        print(f"  {name:25s} {n:>12,}  ({format_params(n)})")
    print("=" * 55)

    if args.check:
        sys.exit(_check(results))

    _models.write_param_counts(results)
    print(f"\nWrote parameter counts to {_models.PARAM_COUNT_CACHE_PATH}")


if __name__ == "__main__":
    main()
