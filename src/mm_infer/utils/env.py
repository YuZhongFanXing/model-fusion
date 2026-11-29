from __future__ import annotations

import os


def read_int_list_env(name: str) -> list[int]:
    value = os.getenv(name, "").strip()
    if not value:
        return []
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def read_float_list_env(name: str) -> list[float]:
    value = os.getenv(name, "").strip()
    if not value:
        return []
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def read_nonnegative_int_env(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return max(0, default)
    return max(0, value)
