# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""BrainMass online-encoder support for downstream feature extraction.

BYOL pretraining, masked-ROI modeling, the target network and the projection
heads are not included.
"""

from .model import NtBrainMass

__all__ = ["NtBrainMass"]
