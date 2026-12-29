# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Loader for the shared router defaults shipped under ``router/defaults/``.

The router's defaults -- per neural device front-end, per experimental event
type, plus the compute (``infra``/``tier``) blocks -- live as human-readable TOML
files so they are transparent and tracked in one place.  This module reads them
(cached) and exposes typed accessors; :mod:`.build` composes them into the
emitted, full self-contained study config.

Neural devices and the fMRI mesh are a *curated* set (unknown names raise
:class:`.classify.RouteError`); embedding extractors are *open* -- an override
only has to name a real neuralset-registered extractor
(:func:`validate_extractor_name`), with the field-level validation left to
neuralset itself.
"""

import copy
import json
import tomllib
import typing as tp
from functools import cache
from importlib import resources

from .classify import RouteError

#: Package-relative directory holding the default TOMLs (shipped as package data).
_DEFAULTS_PKG = "neuralreport"
_DEFAULTS_DIR = "router/defaults"

#: Canonical neural device types (one TOML each under ``router/defaults/``).
CANONICAL_DEVICES: tuple[str, ...] = ("eeg", "meg", "ieeg", "emg", "fmri", "fnirs")

#: Canonical experimental event types (one TOML each).
CANONICAL_EVENTS: tuple[str, ...] = (
    "audio",
    "categorical",
    "description",
    "image",
    "sentence",
    "video",
    "word",
)

#: Device aliases -> canonical device file (the only neural "logic" kept here).
DEVICE_ALIASES: dict[str, str] = {
    "ecog": "ieeg",
    "seeg": "ieeg",
    "bold": "fmri",
    "nirs": "fnirs",
}


@cache
def _load(name: str) -> dict[str, tp.Any]:
    """Parse and cache the TOML file ``<name>`` from ``router/defaults/``."""
    text = (
        resources.files(_DEFAULTS_PKG)
        .joinpath(_DEFAULTS_DIR, name)
        .read_text(encoding="utf-8")
    )
    return tomllib.loads(text)


def neural(device: str) -> dict[str, tp.Any]:
    """Return the default front-end config for a neural *device* (alias-aware)."""
    canon = DEVICE_ALIASES.get(device, device)
    if canon not in CANONICAL_DEVICES:
        raise RouteError(
            f"Unknown neural device {device!r}. Known: {sorted(CANONICAL_DEVICES)}."
        )
    return _load(f"{canon}.toml")


def event(task: str) -> dict[str, tp.Any]:
    """Return the default analysis head for an experimental event type."""
    if task not in CANONICAL_EVENTS:
        raise RouteError(
            f"Unknown event type {task!r}. Known: {sorted(CANONICAL_EVENTS)}."
        )
    return _load(f"{task}.toml")


def resolve_mesh(name: str) -> tuple[str, int]:
    """Resolve a curated fMRI mesh *name* to ``(mesh, n_vertices)``.

    Raises :class:`.classify.RouteError` for a mesh not declared in
    ``fmri.toml`` -- the mesh is a curated choice, not a free-form value.
    """
    meshes = _load("fmri.toml").get("mesh", {})
    if name not in meshes:
        raise RouteError(
            f"Unknown fMRI mesh {name!r}. Curated options: {sorted(meshes)}."
        )
    return name, int(meshes[name]["n_vertices"])


def infra() -> dict[str, tp.Any]:
    """Return a fresh copy of the default SLURM ``[infra]`` block."""
    return dict(_load("infra.toml"))


def preset(name: str) -> dict[str, tp.Any]:
    """A fresh copy of the extractor config of :mod:`neuralset.presets` preset *name*.

    Without infra: the config caches under the report's cache dir like any other,
    so a cache dir set to the team's shared folder reuses the entries every other
    project computed for the same preset.
    """
    from neuralset import presets

    if name not in presets.EXTRACTORS:
        raise RouteError(f"Unknown preset {name!r}, use one of {presets.EXTRACTORS}")
    config = json.loads(json.dumps(presets.extractor(name)))
    del config["infra"]
    return {key: value for key, value in config.items() if value is not None}


def tiers() -> dict[str, tp.Any]:
    """Return a fresh (deep) copy of the default tier config.

    The tier config is nested (per-tier overlay tables), so a deep copy keeps
    callers from mutating the cached source.
    """
    return copy.deepcopy(_load("tier.toml"))


@cache
def extractor_names() -> frozenset[str]:
    """All neuralset-registered extractor names (the ``name`` discriminator).

    Keys the open embedding-override validation: any extractor neuralset knows
    about is allowed, with field-level validation left to neuralset.
    """
    import neuralset.extractors as nse

    return frozenset(nse.BaseExtractor._CLASSES)


def validate_extractor_name(name: str) -> None:
    """Raise :class:`.classify.RouteError` if *name* is not a neuralset extractor."""
    known = extractor_names()
    if name not in known:
        raise RouteError(
            f"Unknown embedding/extractor {name!r}: not a registered neuralset "
            "extractor. Use a name from neuralset.extractors."
        )
