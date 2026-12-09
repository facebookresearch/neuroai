# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Brain-JEPA ep300 target-encoder support for downstream feature extraction.

JEPA pretraining, masking, predictor, and EMA machinery are not included.
"""

from .model import NtBrainJepaVitB

__all__ = ["NtBrainJepaVitB"]
