from __future__ import annotations

from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

from .models import summarize_model_status


def check_vllm_backend(base_url: str, *, timeout_s: float = 2.0) -> dict[str, Any]:
    target = base_url.rstrip("/")
    try:
        with urlopen(f"{target}/health", timeout=timeout_s) as response:
            status_code = int(response.status)
    except (OSError, URLError) as exc:
        return {
            "status": "unhealthy",
            "target": target,
            "error": type(exc).__name__,
        }
    return {
        "status": "healthy" if 200 <= status_code < 300 else "unhealthy",
        "target": target,
        "http_status": status_code,
    }


def build_health_response(
    *,
    vllm_backend_url: str,
    vllm_check: dict[str, Any],
    control_plane_target: str,
    snapshot: dict[str, Any] | None,
    control_plane_error: str = "",
) -> tuple[int, dict[str, Any]]:
    checks: dict[str, Any] = {
        "gateway": {"status": "healthy"},
        "vllm_backend": vllm_check
        or {"status": "unhealthy", "target": vllm_backend_url.rstrip("/")},
        "control_plane": {
            "status": "healthy" if snapshot is not None else "unhealthy",
            "target": control_plane_target,
        },
        "models": summarize_model_status(snapshot or {}),
    }
    if control_plane_error:
        checks["control_plane"]["error"] = control_plane_error

    if checks["vllm_backend"].get("status") != "healthy":
        status = "unhealthy"
        http_status = 503
    elif checks["control_plane"].get("status") != "healthy":
        status = "unhealthy"
        http_status = 503
    elif checks["models"].get("unavailable_domain_count", 0) > 0:
        status = "degraded"
        http_status = 200
    else:
        status = "healthy"
        http_status = 200

    return http_status, {
        "status": status,
        "service": "mm-infer-main",
        "version": "3",
        "checks": checks,
    }
