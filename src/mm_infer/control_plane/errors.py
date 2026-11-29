from __future__ import annotations

from typing import Literal


ControlPlaneErrorCode = Literal[
    "ModelNotFound",
    "ModelUnavailable",
    "DomainNotActive",
]


def resolve_model_error(*, known_model: bool, healthy: bool) -> ControlPlaneErrorCode:
    if not known_model:
        return "ModelNotFound"
    if not healthy:
        return "ModelUnavailable"
    raise ValueError("resolve_model_error should only be called for unavailable routes")
