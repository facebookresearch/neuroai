# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import exca
import pydantic
import pytest

import neuralset as ns
from neuralset.events import etypes
from neuralset.extractors import steps

from . import scope


class _Nested(pydantic.BaseModel):
    keyed: float = 1.0
    late: float = 0.0
    hidden: float = 0.0

    @classmethod
    def _exclude_from_cls_uid(cls) -> list[str]:
        return ["hidden"]


class _ScaleExtractor(steps.BaseStepExtractor):
    select: steps.EventSelector = steps.EventSelector(types="Stimulus")
    frequency: float = 1.0
    factor: float = 2.0
    runtime_offset: float = 0.0
    sub: _Nested = _Nested()

    @classmethod
    def _exclude_from_cls_uid(cls) -> list[str]:
        return [*super()._exclude_from_cls_uid(), "runtime_offset"]

    def item_uid(self, event: etypes.Event | float) -> str:
        return str(event.start if isinstance(event, etypes.Event) else event)

    def _run(self, value: float) -> float:
        return value * self.factor + self.runtime_offset + self.sub.late + self.sub.hidden


def _scope(
    factor: float = 3.0,
    offset: float = 1.0,
    keyed: float = 2.0,
    late: float = 5.0,
    hidden: float = 3.0,
) -> scope.Scope:
    owner = _ScaleExtractor(
        factor=factor,
        runtime_offset=offset,
        sub=_Nested(keyed=keyed, late=late, hidden=hidden),
    )
    return scope.Scope(owner=owner, method="_run", exclude=("sub.late",))


def _uid(step: scope.Scope) -> str:
    return exca.ConfDict.from_model(step, uid=True, exclude_defaults=True).to_uid()


@pytest.mark.parametrize(
    "update,rekeys",
    [
        ({"factor": 4.0}, True),
        ({"keyed": 4.0}, True),  # sibling of an excluded field
        ({"offset": 9.0}, False),  # out of the class uid
        ({"hidden": 9.0}, False),  # out of the class uid, nested
        ({"late": 9.0}, False),  # out of the cache uid only
    ],
)
def test_scope_keys_on_owner_uid_fields_only(update: tp.Any, rekeys: bool) -> None:
    assert (_uid(_scope(**update)) != _uid(_scope())) is rekeys, f"on {update}"


def test_scope_reads_declared_fields_only() -> None:
    assert _scope().run(2.0) == 15.0, "runtime and cache-excluded fields stay readable"
    poisoned = scope.Scope(owner=_ScaleExtractor(), method="_run", exclude=("factor",))
    with pytest.raises(RuntimeError, match="factor"):
        poisoned.run(2.0)
    with pytest.raises(ValueError, match="must also be a Step"):
        scope.Scope(owner=ns.extractors.Pulse(), method="get_static")
