"""Strict YAML scalar/container readers used by the manifest parser."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import yaml
from .schema import BindConfig


def _read_yaml(path: Path, label: str) -> dict[str, Any]:
    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"unable to read {label} {path}: {exc}") from exc
    return _mapping(yaml.safe_load(content) or {}, label)


def _parse_bind(raw: dict[str, Any], path: str) -> BindConfig:
    return BindConfig(
        host=_required_str(raw, "host", path),
        port=_required_int(raw, "port", path),
    )


def _section(mapping: dict[str, Any], key: str, path: str) -> dict[str, Any]:
    if key not in mapping:
        raise ValueError(f"missing required section: {path}.{key}")
    return _mapping(mapping[key], f"{path}.{key}")


def _mapping(value: object, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a mapping")
    return value


def _list(mapping: dict[str, Any], key: str, path: str) -> list[Any]:
    value = mapping.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{path}.{key} must be a list")
    return value


def _only_keys(mapping: dict[str, Any], allowed: set[str], path: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(
            f"unknown configuration field(s) in {path}: {', '.join(unknown)}"
        )


def _required_str(mapping: dict[str, Any], key: str, path: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"missing or invalid string field: {path}.{key}")
    return value


def _optional_str(
    mapping: dict[str, Any], key: str, default: str, path: str
) -> str:
    value = mapping.get(key, default)
    if not isinstance(value, str):
        raise ValueError(f"invalid string field: {path}.{key}")
    return value


def _optional_int(
    mapping: dict[str, Any], key: str, default: int, path: str
) -> int:
    value = mapping.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"invalid int field: {path}.{key}")
    return value


def _optional_str_list(
    mapping: dict[str, Any], key: str, default: list[str], path: str
) -> list[str]:
    value = mapping.get(key, default)
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise ValueError(f"invalid string list field: {path}.{key}")
    result = list(value)
    if len(set(result)) != len(result):
        raise ValueError(f"duplicate values in {path}.{key}")
    return result


def _optional_nullable_str(
    mapping: dict[str, Any], key: str, default: str, path: str
) -> str:
    value = mapping.get(key, default)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"invalid string field: {path}.{key}")
    return value


def _required_int(mapping: dict[str, Any], key: str, path: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"missing or invalid int field: {path}.{key}")
    return value


def _required_float(mapping: dict[str, Any], key: str, path: str) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"missing or invalid float field: {path}.{key}")
    if not math.isfinite(value):
        raise ValueError(f"{path}.{key} must be finite")
    return float(value)


def _required_bool(mapping: dict[str, Any], key: str, path: str) -> bool:
    value = mapping.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"missing or invalid bool field: {path}.{key}")
    return value


def _optional_bool(
    mapping: dict[str, Any], key: str, default: bool, path: str
) -> bool:
    value = mapping.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"invalid bool field: {path}.{key}")
    return value


def _required_int_list(
    mapping: dict[str, Any], key: str, path: str
) -> list[int]:
    value = mapping.get(key)
    if not isinstance(value, list) or any(
        isinstance(item, bool) or not isinstance(item, int) for item in value
    ):
        raise ValueError(f"missing or invalid int list field: {path}.{key}")
    return list(value)


def _require_unique(values: list[str], path: str) -> None:
    duplicates = sorted({value for value in values if values.count(value) > 1})
    if duplicates:
        raise ValueError(f"duplicate values in {path}: {', '.join(duplicates)}")
