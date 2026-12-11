# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pretraining utilities.

A :class:`FeatureSpec` is the static description of one feature stream (inferred
from a probe batch). Shape canonicalization now lives with the tokenizers (see
:mod:`neuraltrain.pretrain.tokenizer`), which turn heterogeneous extractor outputs into
named tokens and reconstruction targets uniformly.
"""

import typing as tp

import pydantic

Kind = tp.Literal["continuous", "categorical"]


class FeatureSpec(pydantic.BaseModel):
    """Static description of one feature stream, inferred from a probe batch.

    Parameters
    ----------
    kind : {"continuous", "categorical"}
        ``"continuous"``: patches regressed by the tokenizer's loss;
        ``"categorical"``: class indices, predicted as logits.
    in_dim : int
        Flattened input feature dimension ``(num_layers * feature_dim)`` for
        continuous features. For categorical features (always one-hot) this is
        the number of classes.
    static : bool
        If ``True``, the stream carries a single value per segment (no time
        dimension).
    shape : tuple[int, ...] | None
        Probe-batch feature shape without the leading batch dimension. Tokenizers
        use this to size patch projection heads before training starts.
    frequency : float | None
        Temporal sampling rate in Hz for dynamic feature streams. Static features
        and native-rate streams whose effective rate is not yet known use
        ``None``.
    parts : tuple[int, ...] | None
        Channel widths of the sub-extractors of a concatenating
        ``AggregatedExtractor`` stream, in order (they sum to ``in_dim``); None
        otherwise.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    kind: Kind = "continuous"
    in_dim: int = 1
    static: bool = False
    shape: tuple[int, ...] | None = None
    frequency: float | None = None
    parts: tuple[int, ...] | None = None
