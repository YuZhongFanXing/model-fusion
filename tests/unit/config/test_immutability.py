from __future__ import annotations

import unittest
from dataclasses import dataclass, FrozenInstanceError
from types import MappingProxyType

from mm_infer.utils.immutability import (
    FrozenList,
    freeze_dataclass_containers,
    freeze_container,
    thaw_container,
)


@dataclass(frozen=True)
class FrozenPayload:
    values: list[object]
    metadata: dict[str, object]

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)


class ImmutabilityTest(unittest.TestCase):
    def test_freeze_container_recursively_freezes_lists_and_dicts(self) -> None:
        frozen = freeze_container({"items": [{"ids": [1, 2]}]})

        self.assertIsInstance(frozen, MappingProxyType)
        self.assertIsInstance(frozen["items"], FrozenList)
        self.assertIsInstance(frozen["items"][0], MappingProxyType)
        self.assertIsInstance(frozen["items"][0]["ids"], FrozenList)
        self.assertEqual(frozen["items"][0]["ids"], [1, 2])
        with self.assertRaises(TypeError):
            frozen["new"] = "value"  # type: ignore[index]

    def test_frozen_dataclass_containers_are_deeply_immutable(self) -> None:
        payload = FrozenPayload(
            values=[1, {"nested": [2]}],
            metadata={"tags": ["a"]},
        )

        self.assertIsInstance(payload.values, FrozenList)
        self.assertIsInstance(payload.metadata, MappingProxyType)
        with self.assertRaises(FrozenInstanceError):
            payload.values = []  # type: ignore[misc]
        with self.assertRaises(AttributeError):
            payload.values.append(3)  # type: ignore[attr-defined]
        with self.assertRaises(TypeError):
            payload.metadata["tags"] = []  # type: ignore[index]

    def test_thaw_container_returns_mutable_plain_containers(self) -> None:
        frozen = freeze_container({"items": [{"ids": [1, 2]}]})
        thawed = thaw_container(frozen)

        self.assertEqual(thawed, {"items": [{"ids": [1, 2]}]})
        thawed["items"][0]["ids"].append(3)
        self.assertEqual(thawed["items"][0]["ids"], [1, 2, 3])

    def test_freeze_dataclass_containers_rejects_non_dataclass(self) -> None:
        with self.assertRaises(TypeError):
            freeze_dataclass_containers(object())


if __name__ == "__main__":
    unittest.main()
