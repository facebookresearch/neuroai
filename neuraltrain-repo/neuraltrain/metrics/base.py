# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pydantic configurations for metrics."""

import typing as tp
from inspect import isclass

import exca
import pydantic
import torch
import torchmetrics
from torchmetrics import Metric

from neuraltrain.metrics import metrics
from neuraltrain.metrics import utils as metric_utils
from neuraltrain.utils import all_subclasses, convert_to_pydantic

custom_metrics = [
    obj for obj in metrics.__dict__.values() if isclass(obj) and issubclass(obj, Metric)
]


TORCHMETRICS_NAMES = {
    metric_class.__name__: metric_class
    for metric_class in all_subclasses(Metric)
    if metric_class not in custom_metrics
}


class BaseMetric(exca.helpers.DiscriminatedModel, discriminator_key="name"):
    """Base class for metric configurations.

    Parameters
    ----------
    log_name :
        Name the metric is logged under, after its split (e.g. ``val/<log_name>``).
    splits :
        Splits to compute the metric on. The training loop that builds the
        metric decides how to honor it (see neuralbench's ``Experiment``).
    """

    log_name: str
    splits: list[tp.Literal["train", "val", "test"]] = ["val", "test"]

    def build(self) -> Metric:
        raise NotImplementedError


# Fields of BaseMetric that are not arguments of the metric class
CONFIG_ONLY_FIELDS = ["log_name", "splits"]

# Generate config classes using convert_to_pydantic for custom metrics
for metric_class in custom_metrics:
    if metric_class.__name__.startswith("_"):
        continue
    config_cls = convert_to_pydantic(
        metric_class,
        metric_class.__name__,
        parent_class=BaseMetric,
        exclude_from_build=CONFIG_ONLY_FIELDS,
    )
    globals()[metric_class.__name__] = config_cls


# Base class for torchmetrics configs (using kwargs pattern)
class BaseTorchMetric(BaseMetric):
    """Base class for torchmetrics configurations."""

    _METRIC_CLASS: tp.ClassVar[type[Metric]]
    kwargs: dict[str, tp.Any] = {}

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        # validation of mandatory/extra args + basic types (str/int/float)
        exca.helpers.validate_kwargs(self._METRIC_CLASS, self.kwargs)

    def build(self) -> Metric:
        return self._METRIC_CLASS(**self.kwargs)


class _Float64PearsonCorrCoef(torchmetrics.PearsonCorrCoef):
    def __init__(self, num_outputs: int = 1, **kwargs: tp.Any) -> None:
        super().__init__(num_outputs=num_outputs, **kwargs)
        metric_utils.add_range_states(self, num_outputs)

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        super().update(preds, target)
        metric_utils.update_ranges(self, preds, target)

    def compute(self) -> torch.Tensor:
        return metric_utils.zero_where_constant(self, super().compute())

    def _apply(
        self, fn: tp.Callable, exclude_state: tp.Sequence[str] = ""
    ) -> torch.nn.Module:
        try:
            fn(torch.zeros((), dtype=torch.float64))
        except TypeError:  # target device has no float64 (MPS)
            self.set_dtype(torch.float32)
        return super()._apply(fn, exclude_state)


class PearsonCorrCoef(BaseTorchMetric):
    """:class:`torchmetrics.PearsonCorrCoef` accumulated in float64, or float32
    on devices without float64 support (MPS). Constant predictions score 0."""

    _METRIC_CLASS: tp.ClassVar[type[Metric]] = _Float64PearsonCorrCoef

    def build(self) -> Metric:
        # float32 returns NaN once var / max_abs_dev**2 < sqrt(eps)
        return super().build().set_dtype(torch.float64)


# Generate config classes for all other torchmetrics
for metric_name, metric_class in TORCHMETRICS_NAMES.items():
    if metric_name == PearsonCorrCoef.__name__:
        continue
    torch_config_cls: type[BaseTorchMetric] = pydantic.create_model(  # type: ignore[assignment]
        metric_name,
        __base__=BaseTorchMetric,
    )
    torch_config_cls._METRIC_CLASS = metric_class  # type: ignore[attr-defined]
    globals()[metric_name] = torch_config_cls
