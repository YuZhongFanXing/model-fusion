from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .registry import DomainRegistry


def registry_to_snapshot(registry: DomainRegistry) -> dict[str, Any]:
    return {
        "generic_model_alias": registry.generic_model_alias,
        "records": [
            {
                "service_id": record.service_id,
                "model_name": record.model_name,
                "model_path": record.model_path,
                "endpoint": record.endpoint,
                "health_service": record.health_service,
                "status": record.status,
                "model_version": record.model_version,
                "context_limit": record.context_limit,
                "tokenizer_id": record.tokenizer_id,
                "capabilities": list(record.capabilities),
                "model_type": record.model_type,
                "architecture": record.architecture,
                "main_model": record.main_model,
                "diff_base_model": record.diff_base_model,
                "domain_model": record.domain_model,
                "route_type": record.route_type,
                "routable": record.routable,
                "route_block_reason": record.route_block_reason,
            }
            for record in registry.records()
        ],
        "in_flight": [
            {
                "request_id": request.request_id,
                "model_name": request.model_name,
                "route_type": request.route_type,
                "service_id": request.service_id,
            }
            for request in registry.in_flight_requests()
        ],
        "aborted": [
            {
                "request_id": request.request_id,
                "model_name": request.model_name,
                "service_id": request.service_id,
                "reason": request.reason,
            }
            for request in registry.aborted_requests()
        ],
    }


def save_registry_snapshot(*, registry: DomainRegistry, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = registry_to_snapshot(registry)
    path.write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
