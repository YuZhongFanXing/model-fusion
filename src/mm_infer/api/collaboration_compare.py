from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mm_infer.observability import read_jsonl_events

from .proxy import ModelProxyError


COMPARE_REQUEST_PREFIX = "mmcmp"
DEFAULT_MAX_TOKENS = 64
MAX_COMPARE_TOKENS = 256


@dataclass(frozen=True)
class CompareRequest:
    base_request_id: str
    trace_request_id: str
    original_model: str
    rewritten_model: str
    selected_domain: dict[str, Any]
    payload: dict[str, Any]
    route_headers: dict[str, str]


@dataclass(frozen=True)
class CompareEvidence:
    request_id: str
    requested_request_id: str
    main_token_ids: list[int]
    collaborative_token_ids: list[int]
    compare_events: list[dict[str, Any]]
    fusion_events: list[dict[str, Any]]
    dispatch_events: list[dict[str, Any]]
    lifecycle_open: dict[str, Any] | None
    commit_events: list[dict[str, Any]]
    finish_events: list[dict[str, Any]]


def prepare_compare_request(
    *,
    payload: dict[str, Any],
    snapshot: dict[str, Any],
) -> CompareRequest:
    generic_model_alias = str(snapshot.get("generic_model_alias") or "")
    if not generic_model_alias:
        raise ModelProxyError(
            "ModelRegistryInvalid",
            "control-plane snapshot is missing generic_model_alias",
            status_code=503,
        )

    requested_model = str(payload.get("model") or "")
    if not requested_model:
        raise ModelProxyError("InvalidRequest", "missing domain model", status_code=400)
    if requested_model == generic_model_alias:
        raise ModelProxyError(
            "InvalidCompareModel",
            "collaboration compare requires a healthy domain model, not the main model",
            status_code=400,
        )

    selected = _healthy_domain_for_model(snapshot=snapshot, model=requested_model)
    if selected is None:
        known_models = [
            str(record.get("model_name") or "")
            for record in list(snapshot.get("records") or [])
            if isinstance(record, dict) and record.get("status") == "healthy"
        ]
        raise ModelProxyError(
            "DomainUnavailable",
            (
                f"domain model is unavailable for collaboration compare: {requested_model}; "
                f"healthy_domain_models={known_models}"
            ),
            status_code=503,
        )

    _validate_compare_payload(payload)
    base_request_id = f"{COMPARE_REQUEST_PREFIX}-{uuid.uuid4().hex}"
    trace_request_id = f"chatcmpl-{base_request_id}"
    rewritten = _normalize_generation_payload(
        payload=payload,
        generic_model_alias=generic_model_alias,
        base_request_id=base_request_id,
    )
    return CompareRequest(
        base_request_id=base_request_id,
        trace_request_id=trace_request_id,
        original_model=requested_model,
        rewritten_model=generic_model_alias,
        selected_domain=selected,
        payload=rewritten,
        route_headers={
            "X-Request-Id": base_request_id,
            "X-MM-Infer-Route-Type": "domain",
            "X-MM-Infer-Original-Model": requested_model,
            "X-MM-Infer-Route-Model": requested_model,
            "X-MM-Infer-Route-Service-Id": str(selected.get("service_id") or ""),
            "X-MM-Infer-Route-Endpoint": str(selected.get("endpoint") or ""),
            "X-MM-Infer-Compare": "1",
        },
    )


def wait_for_compare_evidence(
    *,
    trace_path: str | Path,
    request_id: str,
    timeout_s: float,
) -> CompareEvidence:
    deadline = time.monotonic() + max(0.0, timeout_s)
    last_error: ModelProxyError | None = None
    while True:
        try:
            evidence = _collect_compare_evidence(trace_path=trace_path, request_id=request_id)
            _validate_evidence(evidence)
            return evidence
        except ModelProxyError as exc:
            last_error = exc
        if time.monotonic() >= deadline:
            if last_error is not None:
                raise ModelProxyError(
                    "CollaborationTraceTimeout",
                    (
                        f"timed out waiting for collaboration compare evidence for "
                        f"request_id={request_id}: {last_error.code}"
                    ),
                    status_code=504,
                ) from last_error
            raise
        time.sleep(0.1)


def build_compare_response(
    *,
    backend_payload: dict[str, Any],
    compare_request: CompareRequest,
    evidence: CompareEvidence,
    main_content: str,
) -> dict[str, Any]:
    collaborative_content = _extract_chat_content(backend_payload)
    first_diff_index = _first_diff_index(
        evidence.main_token_ids,
        evidence.collaborative_token_ids,
    )
    main_shadow_mode = "pre_fusion_argmax_on_collaborative_context"
    return {
        "id": compare_request.base_request_id,
        "object": "mm_infer.chat.collaboration_compare",
        "model": compare_request.original_model,
        "main_model": compare_request.rewritten_model,
        "domain_model": compare_request.original_model,
        "collaboration": {
            "triggered": True,
            "request_id": evidence.request_id,
            "domain_service_id": str(compare_request.selected_domain.get("service_id") or ""),
            "domain_endpoint": str(compare_request.selected_domain.get("endpoint") or ""),
            "dispatch_steps": len(evidence.dispatch_events),
            "fusion_steps": len(evidence.fusion_events),
            "compare_steps": len(evidence.compare_events),
            "commit_events": len(evidence.commit_events),
            "finish_events": len(evidence.finish_events),
        },
        "outputs": {
            "main_shadow": {
                "mode": main_shadow_mode,
                "context_mode": "collaborative_context",
                "detokenized_trace": main_content,
                "token_ids": evidence.main_token_ids,
                "description": (
                    "Per-step Main argmax before Domain diff is applied, evaluated "
                    "on the actual collaborative generation context. This is not an "
                    "independent Main continuation."
                ),
            },
            "collaborative": {
                "mode": "actual_fused_generation",
                "context_mode": "collaborative_context",
                "content": collaborative_content,
                "token_ids": evidence.collaborative_token_ids,
            },
        },
        "semantics": {
            "purpose": "show_fusion_process",
            "single_generation": True,
            "main_shadow_is_independent_output": False,
            "main_shadow_mode": main_shadow_mode,
        },
        "comparison": {
            "first_diff_index": first_diff_index,
            "per_token": _build_per_token_comparison(evidence),
        },
        "usage": backend_payload.get("usage") or {},
        "backend_id": backend_payload.get("id"),
    }


def parse_json_body(body: bytes) -> dict[str, Any]:
    try:
        value = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelProxyError(
            "BackendInvalidJson",
            "vLLM backend returned a non-JSON response",
            status_code=502,
        ) from exc
    if not isinstance(value, dict):
        raise ModelProxyError(
            "BackendInvalidResponse",
            "vLLM backend response must be a JSON object",
            status_code=502,
        )
    return value


def _healthy_domain_for_model(
    *,
    snapshot: dict[str, Any],
    model: str,
) -> dict[str, Any] | None:
    for record in list(snapshot.get("records") or []):
        if (
            isinstance(record, dict)
            and str(record.get("model_name") or "") == model
            and record.get("status") == "healthy"
        ):
            return dict(record)
    return None


def _validate_compare_payload(payload: dict[str, Any]) -> None:
    if payload.get("stream") not in (None, False):
        raise ModelProxyError(
            "UnsupportedCompareParameter",
            "collaboration compare requires stream=false",
            status_code=400,
        )
    if int(payload.get("n") or 1) != 1:
        raise ModelProxyError(
            "UnsupportedCompareParameter",
            "collaboration compare requires n=1",
            status_code=400,
        )
    if float(payload.get("temperature", 0) or 0) != 0.0:
        raise ModelProxyError(
            "UnsupportedCompareParameter",
            "collaboration compare requires temperature=0",
            status_code=400,
        )
    if payload.get("use_beam_search") not in (None, False):
        raise ModelProxyError(
            "UnsupportedCompareParameter",
            "collaboration compare does not support beam search",
            status_code=400,
        )
    requested_max_tokens = _requested_max_tokens(payload)
    if requested_max_tokens is not None and requested_max_tokens > MAX_COMPARE_TOKENS:
        raise ModelProxyError(
            "UnsupportedCompareParameter",
            (
                "collaboration compare is intended for short debugging runs; "
                f"max_tokens must be <= {MAX_COMPARE_TOKENS}"
            ),
            status_code=400,
        )


def _normalize_generation_payload(
    *,
    payload: dict[str, Any],
    generic_model_alias: str,
    base_request_id: str,
) -> dict[str, Any]:
    rewritten = dict(payload)
    rewritten["model"] = generic_model_alias
    rewritten["request_id"] = base_request_id
    rewritten["stream"] = False
    rewritten["n"] = 1
    rewritten["temperature"] = 0
    if "max_tokens" not in rewritten and "max_completion_tokens" not in rewritten:
        rewritten["max_tokens"] = DEFAULT_MAX_TOKENS
    chat_template_kwargs = dict(rewritten.get("chat_template_kwargs") or {})
    chat_template_kwargs["enable_thinking"] = False
    rewritten["chat_template_kwargs"] = chat_template_kwargs
    rewritten.pop("thinking_token_budget", None)
    return rewritten


def _requested_max_tokens(payload: dict[str, Any]) -> int | None:
    raw = payload.get("max_completion_tokens")
    if raw is None:
        raw = payload.get("max_tokens")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ModelProxyError(
            "InvalidRequest",
            "max_tokens must be an integer",
            status_code=400,
        ) from exc


def _collect_compare_evidence(
    *,
    trace_path: str | Path,
    request_id: str,
) -> CompareEvidence:
    try:
        events = read_jsonl_events(trace_path, skip_malformed=True)
    except FileNotFoundError as exc:
        raise ModelProxyError(
            "CollaborationTraceMissing",
            f"main trace file does not exist: {trace_path}",
            status_code=503,
        ) from exc

    lifecycle_open: dict[str, Any] | None = None
    actual_request_id = request_id
    compare_events: list[dict[str, Any]] = []
    fusion_events: list[dict[str, Any]] = []
    dispatch_events: list[dict[str, Any]] = []
    commit_events: list[dict[str, Any]] = []
    finish_events: list[dict[str, Any]] = []

    for event in events:
        event_name = str(event.get("event") or "")
        event_request_id = str(event.get("request_id") or "")
        if event_name == "lifecycle_open" and _request_id_matches(event_request_id, request_id):
            lifecycle_open = event
            actual_request_id = event_request_id
        elif event_name in {"dispatch_lifecycle_sessions", "dispatch_lifecycle_sessions_async"}:
            if any(_request_id_matches(item, request_id) for item in _string_list(event.get("request_ids"))):
                dispatch_events.append(event)
        elif event_name == "main_fusion_applied" and _request_id_matches(event_request_id, request_id):
            fusion_events.append(event)
        elif event_name == "main_fusion_compare" and _request_id_matches(event_request_id, request_id):
            compare_events.append(event)
        elif event_name == "commit_events":
            if any(
                _request_id_matches(item, request_id)
                for item in _string_list(event.get("committed_request_ids"))
            ):
                commit_events.append(event)
        elif event_name == "lifecycle_finish" and _request_id_matches(event_request_id, request_id):
            finish_events.append(event)

    compare_events.sort(key=_trace_sort_key)
    collaborative_token_ids: list[int] = []
    for event in commit_events:
        token_ids_by_request = event.get("token_ids_by_request") or {}
        if isinstance(token_ids_by_request, dict):
            for key, value in token_ids_by_request.items():
                if _request_id_matches(str(key), request_id):
                    collaborative_token_ids.extend(_int_list(value))

    return CompareEvidence(
        request_id=actual_request_id,
        requested_request_id=request_id,
        main_token_ids=[
            int(event["main_top_token_id"])
            for event in compare_events
            if "main_top_token_id" in event
        ],
        collaborative_token_ids=collaborative_token_ids,
        compare_events=compare_events,
        fusion_events=fusion_events,
        dispatch_events=dispatch_events,
        lifecycle_open=lifecycle_open,
        commit_events=commit_events,
        finish_events=finish_events,
    )


def _validate_evidence(evidence: CompareEvidence) -> None:
    if evidence.lifecycle_open is None:
        raise ModelProxyError(
            "CollaborationNotOpened",
            f"missing lifecycle_open for request_id={evidence.requested_request_id}",
            status_code=424,
        )
    if not bool(evidence.lifecycle_open.get("accepted")):
        raise ModelProxyError(
            "CollaborationNotOpened",
            (
                f"lifecycle_open rejected request_id={evidence.request_id}: "
                f"{evidence.lifecycle_open.get('error_code') or 'unknown'}"
            ),
            status_code=424,
        )
    if not evidence.dispatch_events:
        raise ModelProxyError(
            "CollaborationNotDispatched",
            f"missing domain dispatch for request_id={evidence.requested_request_id}",
            status_code=424,
        )
    if not evidence.fusion_events:
        raise ModelProxyError(
            "CollaborationNotApplied",
            f"missing main_fusion_applied for request_id={evidence.requested_request_id}",
            status_code=424,
        )
    if not evidence.compare_events or not evidence.main_token_ids:
        raise ModelProxyError(
            "CollaborationCompareUnavailable",
            f"missing main_fusion_compare shadow tokens for request_id={evidence.requested_request_id}",
            status_code=424,
        )
    if not evidence.commit_events or not evidence.collaborative_token_ids:
        raise ModelProxyError(
            "CollaborationNotCommitted",
            f"missing committed collaborative tokens for request_id={evidence.requested_request_id}",
            status_code=424,
        )


def _build_per_token_comparison(evidence: CompareEvidence) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    max_len = max(len(evidence.main_token_ids), len(evidence.collaborative_token_ids))
    for index in range(max_len):
        event = evidence.compare_events[index] if index < len(evidence.compare_events) else {}
        main_token_id = (
            evidence.main_token_ids[index] if index < len(evidence.main_token_ids) else None
        )
        collaborative_token_id = (
            evidence.collaborative_token_ids[index]
            if index < len(evidence.collaborative_token_ids)
            else None
        )
        items.append(
            {
                "index": index,
                "main_token_id": main_token_id,
                "collaborative_token_id": collaborative_token_id,
                "fused_top_token_id": event.get("fused_top_token_id"),
                "changed": main_token_id != collaborative_token_id,
                "changed_by_fusion_top": bool(event.get("changed_top_token", False)),
                "step_id": event.get("step_id"),
                "dispatch_id": event.get("dispatch_id"),
                "source": event.get("source"),
                "main_top_logit": event.get("main_top_logit"),
                "fused_top_logit": event.get("fused_top_logit"),
                "sparse_token_ids": event.get("sparse_token_ids") or [],
                "deltas": event.get("deltas") or [],
            }
        )
    return items


def _extract_chat_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message") or {}
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(item.get("text") or "") if isinstance(item, dict) else str(item) for item in content)
    return "" if content is None else str(content)


def _first_diff_index(left: list[int], right: list[int]) -> int | None:
    for index, (left_item, right_item) in enumerate(zip(left, right)):
        if left_item != right_item:
            return index
    if len(left) != len(right):
        return min(len(left), len(right))
    return None


def _trace_sort_key(event: dict[str, Any]) -> tuple[float, int]:
    return (float(event.get("ts_s") or 0.0), int(event.get("step_id") or 0))


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def _request_id_matches(actual: str, expected_prefix: str) -> bool:
    return actual == expected_prefix or actual.startswith(f"{expected_prefix}-")


def _int_list(value: object) -> list[int]:
    if not isinstance(value, list):
        return []
    return [int(item) for item in value]
