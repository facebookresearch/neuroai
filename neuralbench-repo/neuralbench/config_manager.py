# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import getpass
import json
import os
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from warnings import warn


def _is_interactive() -> bool:
    return hasattr(sys.stdin, "isatty") and sys.stdin.isatty()


def get_default_config_path() -> Path:
    return Path.home() / ".neuralbench" / "config.json"


class ConfigNotFoundError(FileNotFoundError):
    """No config file, and no terminal to run the setup prompt in."""


def _available_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS, Windows
        return os.cpu_count() or 1


def resolve_cluster(cluster: str | None) -> str | None:
    """``"auto"`` without SLURM (no ``srun``) runs in-process, one run after another."""
    return None if cluster == "auto" and shutil.which("srun") is None else cluster


def _prompt_for_path(description: str, default: Path) -> str:
    response = input(f"{description} [{default}]: ").strip()
    return str(Path(response or default).expanduser().absolute())


def _make_dirs(config: dict[str, Any]) -> list[Path]:
    """Create the configured directories, returning those that did not exist."""
    created = []
    for key in ("CACHE_DIR", "SAVE_DIR", "DATA_DIR"):
        if config.get(key) is None:
            continue
        path = Path(str(config[key]))
        if path.is_dir():
            continue
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            # an unmounted or read-only path must not stop a command that never
            # touches it, such as --plot-cached on a login node
            warn(f"Could not create {key} {path}: {error}")
            continue
        created.append(path)
    return created


def setup_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load the config at *config_path*, or prompt for one and save it there; with
    ``None``, prompt for the location too (default ``~/.neuralbench/config.json``)."""
    if config_path is None:
        print("\nNeuralbench Configuration Setup")
        print("=" * 50)
        response = (
            input(
                "\nConfiguration file not found.\n"
                "Do you want to use the default location (~/.neuralbench/config.json)? [Y/n]: "
            )
            .strip()
            .lower()
        )

        if response in ["n", "no"]:
            custom_path = input("Enter custom configuration file path: ").strip()
            config_path = Path(custom_path).expanduser()
        else:
            config_path = get_default_config_path()

    if config_path.exists():
        with config_path.open(encoding="utf8") as f:
            config = json.load(f)
        print(f"\nLoaded configuration from: {config_path}")
        return config

    print(f"\nSetting up new configuration at: {config_path}")
    print("-" * 50)
    username = getpass.getuser()
    config = {
        "USER": username,
        "ENTITY_NAME": username,
        "PROJECT_NAME": "neuralbench",
        # SLURM settings, to edit in config.json
        **{f"SLURM_{key}": "" for key in ("PARTITION", "CONSTRAINT", "ACCOUNT", "QOS")},
        **{f"SLURM_{key}": "" for key in ("EXTRACTOR_QOS", "CPU_PARTITION", "CPU_QOS")},
        "N_CPUS": min(10, _available_cpus()),
        # "auto": SLURM if available, else local; null: local; "slurm"
        "CLUSTER": "auto",
    }
    print("\nPlease provide the following paths:\n")
    root = Path.home() / "neuralbench"
    config["CACHE_DIR"] = _prompt_for_path(
        "CACHE_DIR - Where to cache intermediate results from experiments", root / "cache"
    )
    config["SAVE_DIR"] = _prompt_for_path(
        "SAVE_DIR - Where to save experiment results", root / "results"
    )
    config["DATA_DIR"] = _prompt_for_path(
        "DATA_DIR - Where to download and store datasets", root / "data"
    )
    for path in _make_dirs(config):
        print(f"Created directory: {path}")
    print()
    wandb_host = input(
        "WANDB_HOST - Weights & Biases server URL\n"
        "(leave empty to skip, e.g. https://wandb.ai/): "
    ).strip()
    config["WANDB_HOST"] = wandb_host
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2), encoding="utf8")

    print(f"\nConfiguration saved to: {config_path}")
    print("=" * 50)
    print()

    return config


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load the config at *config_path*, else ``$NEURALBENCH_CONFIG``, else
    ``~/.neuralbench/config.json``; a missing one is set up interactively."""
    if config_path is None:
        env_path = os.environ.get("NEURALBENCH_CONFIG")
        config_path = (
            Path(env_path).expanduser() if env_path else get_default_config_path()
        )

    if not config_path.exists():
        if not _is_interactive():
            raise ConfigNotFoundError(
                f"No neuralbench config at {config_path}, and stdin is not a "
                "terminal, so the setup prompt cannot run. Run neuralbench once "
                "from a terminal, or write a config file and point "
                "NEURALBENCH_CONFIG at it: https://facebookresearch.github.io/"
                "neuroai/stable/neuralbench/install.html#first-run-configuration"
            )
        return setup_config(config_path)

    with config_path.open(encoding="utf8") as f:
        config = json.load(f)
    # a hand-written config names directories the wizard would have created
    _make_dirs(config)
    return config


_config: dict[str, Any] | None = None


def get_config() -> dict[str, Any]:
    """The configuration, loaded on first use."""
    global _config
    if _config is None:
        _config = load_config()
    return _config


if TYPE_CHECKING:
    USER: str
    ENTITY_NAME: str
    PROJECT_NAME: str
    DATA_DIR: str
    CACHE_DIR: str
    SAVE_DIR: str
    WANDB_HOST: str
    SLURM_PARTITION: str
    SLURM_CONSTRAINT: str
    SLURM_ACCOUNT: str | None
    SLURM_QOS: str | None
    SLURM_EXTRACTOR_QOS: str | None
    SLURM_CPU_PARTITION: str
    SLURM_CPU_QOS: str | None
    N_CPUS: int
    CLUSTER: str | None


def _initialize_module_vars() -> None:
    config = get_config()
    partition = config.get("SLURM_PARTITION", "")
    # exca forwards "" to sbatch as an explicit empty option; None leaves Slurm's
    # per-user default (submitit strips SBATCH_* variables, which cannot replace these)
    unset_is_none = ("SLURM_ACCOUNT", "SLURM_QOS", "SLURM_EXTRACTOR_QOS", "SLURM_CPU_QOS")
    required = (
        "USER",
        "ENTITY_NAME",
        "PROJECT_NAME",
        "DATA_DIR",
        "CACHE_DIR",
        "SAVE_DIR",
    )
    globals().update(
        {key: config[key] for key in required},
        WANDB_HOST=config.get("WANDB_HOST", ""),
        SLURM_PARTITION=partition,
        SLURM_CONSTRAINT=config.get("SLURM_CONSTRAINT", ""),
        SLURM_CPU_PARTITION=config.get("SLURM_CPU_PARTITION") or partition,
        N_CPUS=config.get("N_CPUS", 10),
        CLUSTER=resolve_cluster(config.get("CLUSTER", "auto")),
        **{key: config.get(key) or None for key in unset_is_none},
    )


# The config values YAML configs read (``!!python/name:neuralbench.config_manager.DATA_DIR``),
# resolved on first access by ``__getattr__``: importing the module prompts for nothing.
_LAZY_CONFIG_KEYS = {
    "USER",
    "ENTITY_NAME",
    "PROJECT_NAME",
    "DATA_DIR",
    "CACHE_DIR",
    "SAVE_DIR",
    "WANDB_HOST",
    "SLURM_PARTITION",
    "SLURM_CONSTRAINT",
    "SLURM_ACCOUNT",
    "SLURM_QOS",
    "SLURM_EXTRACTOR_QOS",
    "SLURM_CPU_PARTITION",
    "SLURM_CPU_QOS",
    "N_CPUS",
    "CLUSTER",
}
_initialized = False


def _ensure_initialized() -> None:
    global _initialized
    if not _initialized:
        _initialize_module_vars()
        _initialized = True


def __getattr__(name: str) -> Any:
    if name in _LAZY_CONFIG_KEYS:
        _ensure_initialized()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
