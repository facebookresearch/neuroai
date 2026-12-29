# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import typing as tp

import exca
import pydantic
from exca import steps

from neuralset.extractors.base import BaseExtractor

type _Fields = set[str] | list[str] | tuple[str, ...]


def _prefixes(key: str) -> set[str]:
    parts = key.split(".")
    return {".".join(parts[: k + 1]) for k in range(len(parts))}


class _Poison:
    def __init__(self, field: str) -> None:
        self._field = field

    def __reduce__(self) -> tuple[type, tuple[str]]:
        return (_Poison, (self._field,))

    def _fail(self, *_: tp.Any, **__: tp.Any) -> tp.NoReturn:
        raise RuntimeError(
            f"Scope read owner field {self._field!r} outside its cache identity; "
            "include the field or exclude it from the owner's class UID"
        )

    __getattr__ = __call__ = __bool__ = __iter__ = __len__ = _fail
    __str__ = __format__ = _fail
    __int__ = __float__ = __index__ = __hash__ = _fail
    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _fail
    __add__ = __radd__ = __sub__ = __rsub__ = _fail
    __mul__ = __rmul__ = __truediv__ = __rtruediv__ = _fail
    __getitem__ = __contains__ = _fail


class Scope(steps.Step):
    """Runs an extractor method as a step, under a restricted cache identity.

    The owner's dump is split in two: ``owner`` holds the fields the cache is
    keyed on, ``runtime`` the ones kept out of the uid. Fields in neither are
    poisoned, so a cached run cannot silently read one.
    """

    owner: tp.Any
    runtime: dict[str, tp.Any] = pydantic.Field(default_factory=dict)
    method: str | None = None
    batch_method: str | None = None
    include: _Fields | None = None
    exclude: _Fields = ()

    @staticmethod
    def _field_sets(
        owner: BaseExtractor, include: _Fields | None, exclude: _Fields
    ) -> tuple[set[str], set[str]]:
        """Returns the dotted owner keys keying the cache, and those out of the uid."""
        config = exca.ConfDict.from_model(owner, uid=True).flat()
        every = exca.ConfDict.from_model(owner).flat()
        requested = set(include) if include is not None else set(type(owner).model_fields)
        excluded = set(exclude)
        keyed = {
            key
            for key in config
            if key.split(".", maxsplit=1)[0] in requested
            and not excluded & _prefixes(key)
        }
        keyed.add(type(owner)._exca_discriminator_key)
        # a nested exclusion leaves the value readable: the step needs the sub-model
        nested = {name for name in excluded if "." in name}
        outside = {key for key in every if not _prefixes(key) & set(config)}
        return keyed, outside | nested

    @pydantic.model_validator(mode="before")
    @classmethod
    def _split_owner(cls, data: tp.Any) -> tp.Any:
        if not isinstance(data, dict):
            return data
        owner = data.get("owner")
        if not isinstance(owner, BaseExtractor):
            return data
        if not isinstance(owner, steps.Step):
            raise ValueError(
                f"Scope owner must also be a Step, got {type(owner).__name__}"
            )
        data = dict(data)
        keyed, runtime = cls._field_sets(
            owner, data.get("include"), data.get("exclude", ())
        )
        dumped = exca.ConfDict(owner.model_dump(exclude_defaults=True)).flat()
        for field, keys in (("owner", keyed), ("runtime", runtime)):
            # a dotted key is kept when itself or an ancestor is selected
            selected = {k: v for k, v in dumped.items() if _prefixes(k) & keys}
            data[field] = dict(exca.ConfDict(selected))
        return data

    @pydantic.model_validator(mode="after")
    def _validate_method(self) -> tp.Self:
        if self.method is not None and self.batch_method is not None:
            raise ValueError("set at most one of method and batch_method")
        if self.method is None and self.batch_method is None and self.infra is not None:
            raise ValueError("an identity Scope cannot have infra")
        return self

    def model_post_init(self, context: tp.Any) -> None:
        super().model_post_init(context)
        # _run_batch always exists -> drop the "batched" flag when unused
        flags = set(self._step_flags)
        if self.batch_method is None:
            flags.discard("batched")
        object.__setattr__(self, "_step_flags", frozenset(flags))

    @functools.cached_property
    def _owner(self) -> BaseExtractor:
        config = exca.ConfDict(self.owner)
        config.update(self.runtime)  # merges sub-models split by a nested exclusion
        owner = BaseExtractor.model_validate(dict(config))
        keyed, runtime = self._field_sets(owner, self.include, self.exclude)
        covered = {key.split(".", maxsplit=1)[0] for key in keyed | runtime}
        for field in type(owner).model_fields:
            if field not in covered:
                object.__setattr__(owner, field, _Poison(field))
        return owner

    def _exca_uid_dict_override(self) -> dict[str, tp.Any]:
        method = self.batch_method or self.method
        name = type(self._owner).__name__
        if method is not None:
            name = f"{name}.{method}"
        return {**self.owner, type(self._owner)._exca_discriminator_key: name}

    def item_uid(self, value: tp.Any) -> str | None:
        owner = self._owner
        if not isinstance(owner, steps.Step):
            raise TypeError(f"Scope owner is not a Step: {type(owner).__name__}")
        return owner.item_uid(value)

    def _run(self, value: tp.Any) -> tp.Any:
        if self.method is None:
            return value
        return getattr(self._owner, self.method)(value)

    def _run_batch(self, values: tp.Iterable[tp.Any]) -> tp.Iterator[tp.Any]:
        if self.batch_method is None:
            raise RuntimeError("unexpected call to Scope._run_batch")
        yield from getattr(self._owner, self.batch_method)(values)
