# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pytest bootstrap: enable scipy's Array API support project-wide.

Runs before scipy/sklearn are imported, which is required because scipy reads
``SCIPY_ARRAY_API`` once at import time. Needed for array_api_dispatch on torch
tensors (e.g. ``Mapper(device="cpu" | "cuda")``).
"""

import os

import matplotlib

matplotlib.use("Agg")

# setdefault so a developer can opt out by exporting SCIPY_ARRAY_API=0
# in their shell (useful for reproducing pure-numpy behavior locally).
os.environ.setdefault("SCIPY_ARRAY_API", "1")
