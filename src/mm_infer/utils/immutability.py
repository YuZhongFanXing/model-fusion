from __future__ import annotations

from dataclasses import fields, is_dataclass
from types import MappingProxyType
from typing import Any, Iterable, Mapping


class FrozenList(tuple):
    def __new__(cls, values: Iterable[Any] = ()) -> FrozenList:
        return super().__new__(cls, values)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, list):
            return list(self) == other
        return super().__eq__(other)

    __hash__ = tuple.__hash__


def freeze_dataclass_containers(instance: object) -> None:
    if not is_dataclass(instance):
        raise TypeError(f"expected dataclass instance: {type(instance)!r}")
    for field in fields(instance):
        value = getattr(instance, field.name)
        object.__setattr__(instance, field.name, freeze_container(value))


def freeze_container(value: Any) -> Any:
    if isinstance(value, MappingProxyType):
        return value
    if isinstance(value, dict):
        return MappingProxyType(
            {key: freeze_container(item) for key, item in value.items()}
        )
    if isinstance(value, list | tuple):
        return FrozenList(freeze_container(item) for item in value)
    return value


def thaw_container(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: thaw_container(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_container(item) for item in value]
    return value
