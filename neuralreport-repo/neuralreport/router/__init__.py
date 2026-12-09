# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Route study events or an explicit (device, task) into a validation config.

The router separates what to predict from how to read the neural signal.
Fast EEG/MEG/iEEG/EMG routes use their device preprocessing presets; fNIRS uses
its sensor-based hemodynamic front-end. fMRI uses a stimulus-relative HRF
window, with Schaefer-1000 for identified MNI volumes by default or a native
fsaverage surface capped at fsaverage5. Standard projections do not register
native/custom volumes; those require a scientifically validated manual config.
Already-reduced data and projection-free metadata reports remain supported.

``classify`` selects one usable analysis by the existing priority rules;
``classify_all`` and ``select_all`` opt into one task per supported event type.
Image/word/video/audio use embedding heads, Stimulus/Action use description
embeddings or categorical classification, and subject labels can supply a
connectivity fallback. Unsupported neural modalities and induced categorical
routes raise ``RouteError`` rather than guessing a pipeline.

The returned ``StudyValidation`` or self-contained TOML uses the same builders
as a hand-authored config. Per-task event-transform lists replace study-level
lists; unset lists inherit. ``light``/``full`` choose scope independently of
the analysis and projection. See ``docs/auto-routing.md`` for the contracts.
"""

from .build import (
    _DEFAULT_FREQUENCY,
    _DEFAULT_WINDOW,
    _default_slurm_infra,
    _default_tiers,
    _metadata_only_validation,
    build_validation,
    build_validation_data_config,
    select,
    select_all,
    select_all_data_config,
    select_data_config,
)
from .classify import (
    GENERATED_MARKER,
    RouteError,
    TaskRoute,
    classify,
    classify_all,
)
from .toml import _dumps_toml, to_validation_toml

__all__ = [
    "GENERATED_MARKER",
    "RouteError",
    "TaskRoute",
    "build_validation",
    "build_validation_data_config",
    "classify",
    "classify_all",
    "select",
    "select_all",
    "select_all_data_config",
    "select_data_config",
    "to_validation_toml",
]
