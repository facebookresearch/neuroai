# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pretraining: joint masked modeling of brain recordings and stimulus features."""

import importlib
import typing as tp

from neuraltrain.models.common import PatchLayers

from .masking import (
    CombinedMask,
    DimensionMask,
    ForecastingMask,
    MaskingStrategy,
    ModalityMask,
    MultiMask,
    RandomMask,
    SpatialBlockMask,
)
from .model import PretrainedModel
from .patching import (
    NonOverlapping,
    Patchifier,
)
from .pos_embedding import (
    AbsoluteEmbeddings,
    PositionalEmbedder,
    SinusoidalEmbeddings,
    TimeInSeconds,
)
from .tokenizer import (
    Tokenizer,
)
from .utils import FeatureSpec

if tp.TYPE_CHECKING:
    from .main import Data, PretrainingExperiment

__all__ = [
    "Data",
    "PretrainingExperiment",
    "PretrainedModel",
    "PatchLayers",
    "FeatureSpec",
    "MaskingStrategy",
    "ModalityMask",
    "RandomMask",
    "SpatialBlockMask",
    "DimensionMask",
    "ForecastingMask",
    "CombinedMask",
    "MultiMask",
    "Tokenizer",
    "Patchifier",
    "NonOverlapping",
    "PositionalEmbedder",
    "AbsoluteEmbeddings",
    "SinusoidalEmbeddings",
    "TimeInSeconds",
]


def __getattr__(name: str) -> tp.Any:
    if name in ("Data", "PretrainingExperiment"):  # lazy: main imports Lightning and W&B
        return getattr(importlib.import_module(".main", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
