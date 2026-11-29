from __future__ import annotations

from typing import Any


def build_models_response(
    snapshot: dict[str, Any],
    *,
    include_unavailable: bool = False,
    include_inactive: bool = False,
) -> dict[str, Any]:
    generic_model_alias = str(snapshot.get("generic_model_alias") or "")
    records = [
        record
        for record in list(snapshot.get("records") or [])
        if isinstance(record, dict)
    ]
    data: list[dict[str, Any]] = []
    if generic_model_alias:
        data.append(
            {
                "id": generic_model_alias,
                "object": "model",
                "owned_by": "mm-infer",
                "root": generic_model_alias,
                "permission": [],
                "mm_infer": {
                    "role": "main",
                    "route_type": "main",
                    "status": "healthy",
                },
            }
        )

    for record in records:
        status = str(record.get("status") or "")
        if status != "healthy" and not include_unavailable:
            continue
        routable = bool(record.get("routable", True))
        if not routable and not include_inactive:
            continue
        data.append(
            {
                "id": str(record.get("model_name") or ""),
                "object": "model",
                "owned_by": "mm-infer",
                "root": str(record.get("model_path") or ""),
                "permission": [],
                "mm_infer": {
                    "role": "domain",
                    "route_type": "domain_collaboration",
                    "routable": routable,
                    "route_block_reason": str(record.get("route_block_reason") or ""),
                    "service_id": str(record.get("service_id") or ""),
                    "endpoint": str(record.get("endpoint") or ""),
                    "status": status,
                    "main_model": str(record.get("main_model") or generic_model_alias),
                    "diff_base_model": str(record.get("diff_base_model") or ""),
                    "domain_model": str(record.get("domain_model") or record.get("model_name") or ""),
                    "context_limit": int(record.get("context_limit") or 0),
                    "tokenizer_id": str(record.get("tokenizer_id") or ""),
                    "capabilities": list(record.get("capabilities") or []),
                    "model_version": str(record.get("model_version") or ""),
                    "health_service": str(record.get("health_service") or ""),
                    "model_type": str(record.get("model_type") or ""),
                    "architecture": str(record.get("architecture") or ""),
                },
            }
        )
    return {"object": "list", "data": data}


def build_domains_response(snapshot: dict[str, Any]) -> dict[str, Any]:
    records = list(snapshot.get("records") or [])
    return {
        "generic_model_alias": str(snapshot.get("generic_model_alias") or ""),
        "data": records,
        "domains": records,
    }


def build_runtime_response(
    snapshot: dict[str, Any],
    *,
    public_base_url: str,
    vllm_backend_url: str,
    control_plane_target: str,
) -> dict[str, Any]:
    records = [
        record
        for record in list(snapshot.get("records") or [])
        if isinstance(record, dict)
    ]
    healthy_domains = [record for record in records if record.get("status") == "healthy"]
    routable_domains = [
        record
        for record in healthy_domains
        if bool(record.get("routable", True))
    ]
    return {
        "phase": "v3",
        "public_base_url": public_base_url.rstrip("/"),
        "internal": {
            "vllm_backend_url": vllm_backend_url.rstrip("/"),
            "control_plane_target": control_plane_target,
        },
        "models": {
            "main": str(snapshot.get("generic_model_alias") or ""),
            "active_domains": [
                {
                    "service_id": str(record.get("service_id") or ""),
                    "model_name": str(record.get("model_name") or ""),
                    "status": str(record.get("status") or ""),
                    "endpoint": str(record.get("endpoint") or ""),
                    "model_path": str(record.get("model_path") or ""),
                }
                for record in routable_domains
            ],
            "all_domain_count": len(records),
            "healthy_domain_count": len(healthy_domains),
            "routable_domain_count": len(routable_domains),
        },
        "api": {
            "openai_compatible": [
                "GET /v1/models",
                "POST /v1/chat/completions",
                "POST /v1/completions",
                "POST /v1/responses",
                "POST /v1/messages",
                "POST /v1/messages/count_tokens",
                "POST /v1/requests/{request_id}/cancel",
                "POST /mm-infer/v1/chat/collaboration-compare",
            ],
            "control": [
                "GET /health",
                "GET /mm-infer/v1/runtime",
                "GET /mm-infer/v1/domains",
                "POST /mm-infer/v1/models/register",
                "POST /mm-infer/v1/domains/register",
                "POST /mm-infer/v1/domains/{service_id}/heartbeat",
            ],
            "internal_vllm_native": [
                "GET /health",
                "GET /version",
                "GET /metrics",
                "GET/POST /ping",
                "GET /load",
                "POST /tokenize",
                "POST /detokenize",
                "POST /v1/chat/completions/render",
                "POST /v1/completions/render",
                "GET /v1/models",
                "POST /v1/chat/completions",
                "POST /v1/chat/completions/batch",
                "POST /v1/completions",
                "POST /v1/responses",
                "GET /v1/responses/{response_id}",
                "POST /v1/responses/{response_id}/cancel",
                "POST /v1/messages",
                "POST /v1/messages/count_tokens",
                "POST /inference/v1/generate",
                "POST /invocations",
                "POST /generative_scoring",
                "POST /scale_elastic_ep",
                "POST /is_scaling_elastic_ep",
            ],
            "unsupported": [
                "POST /v1/embeddings",
            ],
        },
    }


def summarize_model_status(snapshot: dict[str, Any]) -> dict[str, Any]:
    records = [
        record
        for record in list(snapshot.get("records") or [])
        if isinstance(record, dict)
    ]
    healthy_count = sum(1 for record in records if record.get("status") == "healthy")
    routable_count = sum(
        1
        for record in records
        if record.get("status") == "healthy" and bool(record.get("routable", True))
    )
    unavailable_count = sum(
        1 for record in records if record.get("status") == "unavailable"
    )
    return {
        "generic_model_alias": str(snapshot.get("generic_model_alias") or ""),
        "healthy_domain_count": healthy_count,
        "routable_domain_count": routable_count,
        "unavailable_domain_count": unavailable_count,
        "registered_model_count": len(records) + (1 if snapshot.get("generic_model_alias") else 0),
    }
