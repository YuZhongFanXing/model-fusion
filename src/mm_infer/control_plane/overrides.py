from __future__ import annotations

from .registry import DomainRegistry


def apply_domain_status_override(*, registry: DomainRegistry, raw: str) -> None:
    if not raw:
        return
    for part in raw.split(","):
        token = part.strip()
        if not token or ":" not in token:
            continue
        service_id, status = token.split(":", 1)
        service_id = service_id.strip()
        status = status.strip()
        if not service_id or status not in {"healthy", "unavailable"}:
            continue
        registry.set_status(service_id, status)
