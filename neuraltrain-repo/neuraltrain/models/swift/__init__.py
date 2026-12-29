# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""SwiFT's pretrained 4-D Swin encoder for downstream features (no contrastive training)."""

from .model import NtSwift

__all__ = ["NtSwift"]
