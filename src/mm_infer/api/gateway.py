from __future__ import annotations

import json
import math
import os
import uuid
from dataclasses import dataclass
from typing import Any

import grpc
from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from mm_infer.control_plane import GrpcControlPlaneClient

from .collaboration_compare import (
    build_compare_response,
    parse_json_body,
    prepare_compare_request,
    wait_for_compare_evidence,
)
from .health import build_health_response, check_vllm_backend
from .models import build_domains_response, build_models_response, build_runtime_response
from .proxy import (
    ModelProxyError,
    normalize_tool_finish_reason,
    openai_error_payload,
    post_backend_json,
    proxy_json_request,
    proxy_json_request_async,
    proxy_stream_request_async,
    resolve_openai_model_request,
    restore_openai_response_model,
)
from .tool_repair import repair_raw_tool_calls_in_chat_response


class GatewaySettings(BaseModel):
    public_base_url: str = "http://127.0.0.1:8100"
    control_plane_target: str = "127.0.0.1:19090"
    vllm_backend_url: str = "http://127.0.0.1:8102"
    main_trace_path: str = "var/trace/main-trace.jsonl"
    grpc_timeout_s: float = 5.0
    vllm_health_timeout_s: float = 2.0
    proxy_timeout_s: float = 300.0
    compare_trace_timeout_s: float = 10.0
    enable_mm_infer_extra_body: bool = True
    expose_debug_api: bool = True
    enable_tool_call_repair: bool = False
    domain_generation_reserve_cap: int = Field(default=0, ge=0)
    domain_subquery_enabled: bool = False
    observability_config: dict[str, Any] = Field(default_factory=dict)
    fusion_model: str = ""
    fusion_backend_model: str = ""
    greedy_only: bool = False
    max_active_requests: int = Field(default=1024, ge=1)
    max_completion_tokens: int = Field(default=0, ge=0)
    api_key_env: str = ""


class DomainRegistrationRequest(BaseModel):
    protocol_version: int = Field(..., ge=1)
    service_id: str
    model_name: str = ""
    model: str = ""
    endpoint: str
    health_service: str
    model_path: str
    domain_model_path: str = ""
    main_model: str = ""
    diff_base_model: str = ""
    domain_model: str = ""
    model_version: str = ""
    context_limit: int = 0
    tokenizer_id: str = ""
    capabilities: list[str] = Field(default_factory=list)
    model_type: str = ""
    architecture: str = ""
    routable: bool | None = None
    route_block_reason: str = ""


@dataclass(frozen=True)
class PreparedOpenAIProxyRequest:
    payload: dict[str, Any]
    route_headers: dict[str, str]
    request_id: str
    original_model: str
    rewritten_model: str


def create_app(settings: GatewaySettings | None = None) -> FastAPI:
    resolved_settings = settings or GatewaySettings()
    app = FastAPI(title="mm-infer Main Gateway", version="3")
    app.state.settings = resolved_settings
    if resolved_settings.api_key_env:
        from .auth import ApiKeyMiddleware
        secret = os.environ.get(resolved_settings.api_key_env)
        if not secret:
            raise ValueError(f"missing API key environment variable: {resolved_settings.api_key_env}")
        app.add_middleware(ApiKeyMiddleware, api_key=secret)
    from .request_log import RequestLogMiddleware
    app.add_middleware(RequestLogMiddleware)
    from .observability import register_observability

    register_observability(app, resolved_settings)
    from .lifecycle import ManagedResponse, RequestRegistry, owner_key

    app.state.requests = RequestRegistry(resolved_settings.max_active_requests)

    def managed(request, payload, path):
        request_id = _request_id(request)
        return ManagedResponse(
            request=request, request_id=request_id, registry=app.state.requests,
            timeout_s=resolved_settings.proxy_timeout_s,
            operation=lambda: _proxy_openai_payload(
                request, payload, settings=resolved_settings, path=path,
                request_id=request_id,
            ),
        )

    @app.get("/health")
    def health() -> JSONResponse:
        snapshot: dict[str, Any] | None = None
        control_plane_error = ""
        try:
            snapshot = _registry_snapshot(resolved_settings)
        except Exception as exc:  # grpc raises several subclasses at runtime.
            control_plane_error = type(exc).__name__
        vllm_check = check_vllm_backend(
            resolved_settings.vllm_backend_url,
            timeout_s=resolved_settings.vllm_health_timeout_s,
        )
        status_code, payload = build_health_response(
            vllm_backend_url=resolved_settings.vllm_backend_url,
            vllm_check=vllm_check,
            control_plane_target=resolved_settings.control_plane_target,
            snapshot=snapshot,
            control_plane_error=control_plane_error,
        )
        return JSONResponse(status_code=status_code, content=payload)

    @app.get("/v1/models")
    def models(
        include_unavailable: bool = Query(default=False),
        include_inactive: bool = Query(default=False),
    ) -> dict[str, Any]:
        snapshot = _snapshot_or_503(resolved_settings)
        if resolved_settings.fusion_model:
            return {"object": "list", "data": [{"id": resolved_settings.fusion_model,
                    "object": "model", "owned_by": "mm-infer"}]}
        return build_models_response(
            snapshot,
            include_unavailable=include_unavailable,
            include_inactive=include_inactive,
        )

    @app.get("/mm-infer/v1/domains")
    def domains() -> dict[str, Any]:
        return build_domains_response(_snapshot_or_503(resolved_settings))

    @app.get("/mm-infer/v1/runtime")
    def runtime() -> dict[str, Any]:
        snapshot = _snapshot_or_503(resolved_settings)
        return build_runtime_response(
            snapshot,
            public_base_url=resolved_settings.public_base_url,
            vllm_backend_url=resolved_settings.vllm_backend_url,
            control_plane_target=resolved_settings.control_plane_target,
        )

    @app.post("/mm-infer/v1/models/register")
    def register_model(request: DomainRegistrationRequest) -> dict[str, Any]:
        try:
            result = _register_domain(resolved_settings, request)
        except grpc.RpcError as exc:
            raise _control_plane_unavailable(exc) from exc
        if not bool(result.get("accepted")):
            error_code = str(result.get("error_code") or "InvalidRegistration")
            status_code = 409 if error_code == "ProtocolVersionMismatch" else 400
            raise HTTPException(status_code=status_code, detail=result)
        return result

    @app.post("/mm-infer/v1/domains/register")
    def register_domain(request: DomainRegistrationRequest) -> dict[str, Any]:
        return register_model(request)

    @app.post("/mm-infer/v1/domains/{service_id}/heartbeat")
    def heartbeat(service_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        status = str(payload.get("status") or "")
        if status == "unavailable":
            reason = str(payload.get("reason") or "HeartbeatUnavailable")
            try:
                with GrpcControlPlaneClient(
                    resolved_settings.control_plane_target,
                    timeout_s=resolved_settings.grpc_timeout_s,
                ) as client:
                    client.mark_domain_unavailable(service_id, reason)
            except grpc.RpcError as exc:
                raise _control_plane_unavailable(exc) from exc
            return {"ok": True, "service_id": service_id}
        if status == "healthy":
            return {
                "ok": False,
                "service_id": service_id,
                "error_code": "HeartbeatHealthyNotSupported",
                "error_message": (
                    "current control-plane gRPC API cannot promote a domain "
                    "back to healthy from the gateway"
                ),
            }
        raise HTTPException(
            status_code=400,
            detail={
                "error_code": "InvalidHeartbeat",
                "error_message": "status must be healthy or unavailable",
            },
        )

    @app.post("/v1/completions")
    async def proxy_completions(
        request: Request,
        payload: Any = Body(...),
    ) -> Response:
        return managed(request, payload, "/v1/completions")

    @app.post("/v1/chat/completions")
    async def proxy_chat_completions(
        request: Request,
        payload: Any = Body(...),
    ) -> Response:
        return managed(request, payload, "/v1/chat/completions")

    @app.post("/v1/responses")
    async def proxy_responses(request: Request, payload: Any = Body(...)) -> Response:
        return managed(request, payload, "/v1/responses")

    @app.post("/v1/messages")
    async def proxy_messages(request: Request, payload: Any = Body(...)) -> Response:
        return managed(request, payload, "/v1/messages")

    @app.post("/v1/messages/count_tokens")
    async def count_message_tokens(request: Request, payload: Any = Body(...)) -> Response:
        return managed(request, payload, "/v1/messages/count_tokens")

    @app.post("/v1/requests/{request_id}/cancel")
    async def cancel_request(request: Request, request_id: str) -> Response:
        try:
            return JSONResponse(app.state.requests.cancel(request_id, owner_key(request.headers)))
        except ModelProxyError as exc:
            return _openai_error_response(exc, request_id=request_id)

    @app.get("/v1/requests/{request_id}")
    async def request_status(request: Request, request_id: str) -> Response:
        try:
            return JSONResponse(app.state.requests.status(request_id, owner_key(request.headers)))
        except ModelProxyError as exc:
            return _openai_error_response(exc, request_id=request_id)

    if resolved_settings.expose_debug_api:
        @app.post("/mm-infer/v1/chat/collaboration-compare")
        async def collaboration_compare(request: Request) -> JSONResponse:
            return await _collaboration_compare(request, settings=resolved_settings)

    @app.post("/v1/embeddings")
    def embeddings_not_supported() -> JSONResponse:
        error = ModelProxyError(
            "EndpointNotSupported",
            "The gateway does not provide an embeddings model",
            status_code=501,
        )
        return _openai_error_response(error, request_id="")

    return app


def _registry_snapshot(settings: GatewaySettings) -> dict[str, Any]:
    with GrpcControlPlaneClient(
        settings.control_plane_target,
        timeout_s=settings.grpc_timeout_s,
    ) as client:
        return client.registry_snapshot()


def _snapshot_or_503(settings: GatewaySettings) -> dict[str, Any]:
    try:
        return _registry_snapshot(settings)
    except grpc.RpcError as exc:
        raise _control_plane_unavailable(exc) from exc


def _control_plane_unavailable(exc: grpc.RpcError) -> HTTPException:
    return HTTPException(
        status_code=503,
        detail={
            "error_code": "ControlPlaneUnavailable",
            "error_message": exc.details() or type(exc).__name__,
        },
    )


def _register_domain(
    settings: GatewaySettings,
    request: DomainRegistrationRequest,
) -> dict[str, Any]:
    with GrpcControlPlaneClient(
        settings.control_plane_target,
        timeout_s=settings.grpc_timeout_s,
    ) as client:
        return client.register_domain(
            protocol_version=request.protocol_version,
            service_id=request.service_id,
            model_name=request.model_name or request.model,
            model_version=request.model_version,
            endpoint=request.endpoint,
            context_limit=request.context_limit,
            tokenizer_id=request.tokenizer_id,
            capabilities=request.capabilities,
            health_service=request.health_service,
            model_path=request.domain_model_path or request.model_path,
            model_type=request.model_type,
            architecture=request.architecture,
            main_model=request.main_model,
            diff_base_model=request.diff_base_model,
            domain_model=request.domain_model or request.model_name or request.model,
            routable=request.routable,
            route_block_reason=request.route_block_reason,
        )


async def _proxy_openai_json(
    request: Request,
    *,
    settings: GatewaySettings,
    path: str,
) -> Response:
    request_id = _request_id(request)
    try:
        payload = await request.json()
    except json.JSONDecodeError as exc:
        error = ModelProxyError("InvalidJson", "request body must be JSON", status_code=400)
        return _openai_error_response(error, request_id=request_id)
    return await _proxy_openai_payload(request, payload, settings=settings, path=path)


async def _proxy_openai_payload(
    request: Request,
    payload: Any,
    *,
    settings: GatewaySettings,
    path: str,
    request_id: str | None = None,
) -> Response:
    from mm_infer.observability.run_log import elapsed_ms, event
    from .request_log import budget_fields
    import time
    start = time.monotonic()
    request_id = request_id or _request_id(request)
    if not isinstance(payload, dict):
        error = ModelProxyError("InvalidRequest", "request body must be a JSON object", status_code=400)
        return _openai_error_response(error, request_id=request_id)
    try:
        from .validation import validate_agent_payload
        payload = validate_agent_payload(payload, path=path, greedy_only=settings.greedy_only,
                                         max_completion_tokens=settings.max_completion_tokens)
        adapter = None
        if path == '/v1/responses':
            from .responses_tools import ResponsesTools
            adapter = ResponsesTools(payload)
            payload = adapter.payload
        prepared = await run_in_threadpool(
            _prepare_openai_proxy_request,
            payload=payload,
            request_id=request_id,
            settings=settings,
            path=path,
        )
        event("gateway_routed", backend_id=prepared.route_headers["X-Request-Id"],
              stream=payload.get("stream") is True, tool_count=len(payload.get("tools") or []),
              output_budget=budget_fields(payload), duration_ms=elapsed_ms(start))
        from .lifecycle import owner_key
        active = request.app.state.requests.active.get((owner_key(request.headers), request_id))
        if active is not None:
            active.backend_id = prepared.route_headers['X-Request-Id']
            from mm_infer.execution.cancellation import prepare_batch
            prepare_batch(active.backend_id)
        index = request.app.state.observability
        handle = index.register(request_id, prepared.route_headers.get("X-MM-Infer-Route-Type", "unknown"))
        if prepared.payload.get("stream") is True:
            status_code, body_iter, headers = await proxy_stream_request_async(
                backend_url=settings.vllm_backend_url,
                path=path,
                payload=prepared.payload,
                incoming_headers=dict(request.headers),
                route_headers=prepared.route_headers,
                timeout_s=settings.proxy_timeout_s,
                response_transform=adapter.restore if adapter else None,
            )
            from mm_infer.observability.request_index import observe_stream

            response = StreamingResponse(
                observe_stream(body_iter, index, handle),
                status_code=status_code,
                media_type=headers.get("Content-Type", "text/event-stream"),
                headers={"X-Request-Id": request_id, "X-MM-Infer-Observation": handle},
            )
            response.upstream_close = getattr(body_iter, "aclose", None)
            return response
        status_code, body, headers = await proxy_json_request_async(
            backend_url=settings.vllm_backend_url,
            path=path,
            payload=prepared.payload,
            incoming_headers=dict(request.headers),
            route_headers=prepared.route_headers,
            timeout_s=settings.proxy_timeout_s,
        )
        if (
            settings.enable_tool_call_repair
            and path == "/v1/chat/completions"
            and status_code < 400
        ):
            body = repair_raw_tool_calls_in_chat_response(
                body=body,
                content_type=headers.get("Content-Type", "application/json"),
                request_payload=payload,
            )
        if adapter is not None and 'application/json' in headers.get('Content-Type', ''):
            try:
                body = json.dumps(adapter.restore(json.loads(body)), ensure_ascii=False).encode()
            except (ValueError, UnicodeDecodeError):
                pass
        body = restore_openai_response_model(
            body=body,
            content_type=headers.get("Content-Type", "application/json"),
            original_model=prepared.original_model,
            rewritten_model=prepared.rewritten_model,
        )
        if path == "/v1/chat/completions" and status_code < 400:
            body = normalize_tool_finish_reason(body)
        if status_code < 400 and prepared.payload.get("tools"):
            try:
                result = json.loads(body)
                count = sum(len((choice.get("message") or {}).get("tool_calls") or [])
                            for choice in result.get("choices", []))
                count += sum(item.get("type") in ("tool_use", "function_call")
                             for item in (result.get("content") or result.get("output") or []) if isinstance(item, dict))
                event("tool_response", tool_calls=count)
            except (ValueError, AttributeError, TypeError):
                event("tool_response_unavailable")
        index.finish(handle, "completed" if status_code < 400 else "failed")
    except ModelProxyError as exc:
        event("gateway_rejected", error_code=exc.code, http_status=exc.status_code, param=exc.param,
              output_budget=budget_fields(payload), output_limit=settings.max_completion_tokens)
        return _openai_error_response(exc, request_id=request_id)
    return Response(
        content=body,
        status_code=status_code,
        media_type=headers.get("Content-Type", "application/json"),
        headers={"X-Request-Id": request_id},
    )


def _request_id(request: Request) -> str:
    incoming = getattr(getattr(request, "state", None), "public_request_id", None) or request.headers.get("x-request-id") or request.headers.get("X-Request-Id")
    if incoming:
        return incoming
    return f"req-{uuid.uuid4().hex}"


def _prepare_openai_proxy_request(
    payload: dict[str, Any],
    *,
    request_id: str,
    settings: GatewaySettings,
    path: str = "/v1/chat/completions",
) -> PreparedOpenAIProxyRequest:
    proxy_payload, extra_headers = _strip_mm_infer_extra(payload, settings=settings)
    original_model = str(proxy_payload.get("model") or "")
    if settings.fusion_model:
        if original_model != settings.fusion_model:
            raise ModelProxyError("ModelNotFound", f"unknown model: {original_model}", status_code=404)
        proxy_payload = {**proxy_payload, "model": settings.fusion_backend_model}
    rewritten_payload, route_headers = resolve_openai_model_request(
        payload=proxy_payload,
        snapshot=_snapshot_for_openai_proxy(settings),
    )
    route_headers.update(extra_headers)
    route_kind = (
        "domain"
        if route_headers.get("X-MM-Infer-Route-Type") == "domain_collaboration"
        else "main"
    )
    if route_kind == "domain" and path in ("/v1/chat/completions", "/v1/completions"):
        rewritten_payload = _apply_domain_completion_reserve(
            rewritten_payload,
            generation_reserve_cap=settings.domain_generation_reserve_cap,
            subquery_enabled=settings.domain_subquery_enabled,
        )
        service_id = route_headers.get("X-MM-Infer-Route-Service-Id", "unknown")
        user_salt = str(rewritten_payload.get("cache_salt") or "")
        rewritten_payload["cache_salt"] = (
            f"mm-infer-domain:{service_id}:{user_salt}"
        )
    from mm_infer.observability.run_log import attempt
    route_headers["X-Request-Id"] = f"mm-{route_kind}-{attempt.get() or uuid.uuid4().hex}"
    prompt = rewritten_payload.get("prompt")
    if (path == "/v1/completions" and isinstance(prompt, list) and len(prompt) > 1
            and isinstance(prompt[0], (str, list))):
        route_headers["X-Request-Id"] += f"-batch{len(prompt)}"
    route_headers["X-MM-Infer-Request-Id"] = request_id
    route_headers["X-MM-Infer-Original-Model"] = original_model
    if path == "/v1/chat/completions" and rewritten_payload.get("tools") and settings.greedy_only:
        rewritten_payload["request_id"] = route_headers["X-Request-Id"]
    if path == "/v1/responses":
        rewritten_payload["request_id"] = "resp-" + route_headers["X-Request-Id"]
    return PreparedOpenAIProxyRequest(
        payload=rewritten_payload,
        route_headers=route_headers,
        request_id=request_id,
        original_model=str(route_headers.get("X-MM-Infer-Original-Model") or ""),
        rewritten_model=str(rewritten_payload.get("model") or ""),
    )


def _apply_domain_completion_reserve(
    payload: dict[str, Any],
    *,
    generation_reserve_cap: int,
    subquery_enabled: bool = False,
) -> dict[str, Any]:
    if generation_reserve_cap <= 0:
        return payload

    rewritten = dict(payload)
    requested: list[tuple[str, int]] = []
    for field in ("max_completion_tokens", "max_tokens"):
        raw_value = rewritten.get(field)
        if raw_value is None:
            continue
        if isinstance(raw_value, bool) or not isinstance(raw_value, int):
            raise ModelProxyError(
                "InvalidRequest",
                f"{field} must be an integer",
                status_code=400,
                param=field,
            )
        if raw_value <= 0:
            raise ModelProxyError(
                "InvalidRequest",
                f"{field} must be greater than 0",
                status_code=400,
                param=field,
            )
        requested.append((field, raw_value))

    if not requested:
        rewritten["max_tokens"] = generation_reserve_cap
        return rewritten

    for field, value in requested:
        if value > generation_reserve_cap and not subquery_enabled:
            raise ModelProxyError(
                "CompletionReserveExceeded",
                (
                    f"{field} {value} exceeds the active Domain generation "
                    f"reserve cap {generation_reserve_cap}"
                ),
                status_code=400,
                param=field,
            )
    return rewritten


def _snapshot_for_openai_proxy(settings: GatewaySettings) -> dict[str, Any]:
    try:
        return _registry_snapshot(settings)
    except grpc.RpcError as exc:
        raise ModelProxyError(
            "ControlPlaneUnavailable",
            exc.details() or type(exc).__name__,
            status_code=503,
        ) from exc


def _strip_mm_infer_extra(
    payload: dict[str, Any],
    *,
    settings: GatewaySettings,
) -> tuple[dict[str, Any], dict[str, str]]:
    if "mm_infer" not in payload:
        return payload, {}
    if not settings.enable_mm_infer_extra_body:
        raise ModelProxyError(
            "MmInferExtraBodyDisabled",
            "mm_infer extra body is disabled",
            status_code=400,
        )
    extra = payload.get("mm_infer")
    if not isinstance(extra, dict):
        raise ModelProxyError(
            "InvalidMmInferExtraBody",
            "mm_infer extra body must be an object",
            status_code=400,
        )
    stripped = dict(payload)
    stripped.pop("mm_infer", None)
    return stripped, _mm_infer_extra_headers(extra)


def _mm_infer_extra_headers(extra: dict[str, Any]) -> dict[str, str]:
    headers: dict[str, str] = {}
    bool_fields = {
        "collaboration": "X-MM-Infer-Collaboration",
        "trace": "X-MM-Infer-Trace",
        "debug": "X-MM-Infer-Debug",
    }
    for field, header in bool_fields.items():
        if field in extra:
            value = extra[field]
            if not isinstance(value, bool):
                raise ModelProxyError(
                    "InvalidMmInferExtraBody",
                    f"mm_infer.{field} must be a boolean",
                    status_code=400,
                    param=f"mm_infer.{field}",
                )
            headers[header] = "1" if value else "0"
    if "fusion_weight" in extra:
        value = extra["fusion_weight"]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ModelProxyError(
                "InvalidMmInferExtraBody",
                "mm_infer.fusion_weight must be a number",
                status_code=400,
                param="mm_infer.fusion_weight",
            )
        if not math.isfinite(value) or value < 0:
            raise ModelProxyError(
                "InvalidMmInferExtraBody", "mm_infer.fusion_weight must be finite and non-negative",
                status_code=400, param="mm_infer.fusion_weight",
            )
        headers["X-MM-Infer-Fusion-Weight"] = str(float(value))
    return headers


def _openai_error_response(error: ModelProxyError, *, request_id: str) -> JSONResponse:
    headers = {"X-Request-Id": request_id} if request_id else None
    return JSONResponse(
        status_code=error.status_code,
        content=openai_error_payload(error),
        headers=headers,
    )


async def _collaboration_compare(
    request: Request,
    *,
    settings: GatewaySettings,
) -> JSONResponse:
    try:
        payload = await request.json()
    except json.JSONDecodeError as exc:
        error = ModelProxyError("InvalidJson", "request body must be JSON", status_code=400)
        return JSONResponse(status_code=error.status_code, content=openai_error_payload(error))
    if not isinstance(payload, dict):
        error = ModelProxyError("InvalidRequest", "request body must be a JSON object", status_code=400)
        return JSONResponse(status_code=error.status_code, content=openai_error_payload(error))

    try:
        compare_request = prepare_compare_request(
            payload=payload,
            snapshot=_snapshot_or_503(settings),
        )
        status_code, body, headers = proxy_json_request(
            backend_url=settings.vllm_backend_url,
            path="/v1/chat/completions",
            payload=compare_request.payload,
            incoming_headers=dict(request.headers),
            route_headers=compare_request.route_headers,
            timeout_s=settings.proxy_timeout_s,
        )
        if status_code >= 400:
            return Response(
                content=body,
                status_code=status_code,
                media_type=headers.get("Content-Type", "application/json"),
            )
        backend_payload = parse_json_body(body)
        evidence = wait_for_compare_evidence(
            trace_path=settings.main_trace_path,
            request_id=compare_request.trace_request_id,
            timeout_s=settings.compare_trace_timeout_s,
        )
        main_content = _detokenize_tokens(
            settings=settings,
            model=compare_request.rewritten_model,
            token_ids=evidence.main_token_ids,
        )
        result = build_compare_response(
            backend_payload=backend_payload,
            compare_request=compare_request,
            evidence=evidence,
            main_content=main_content,
        )
    except ModelProxyError as exc:
        return JSONResponse(status_code=exc.status_code, content=openai_error_payload(exc))
    return JSONResponse(status_code=200, content=result)


def _detokenize_tokens(
    *,
    settings: GatewaySettings,
    model: str,
    token_ids: list[int],
) -> str:
    if not token_ids:
        return ""
    status_code, body, _headers = post_backend_json(
        backend_url=settings.vllm_backend_url,
        path="/detokenize",
        payload={
            "model": model,
            "tokens": token_ids,
        },
        timeout_s=settings.vllm_health_timeout_s,
    )
    if status_code >= 400:
        raise ModelProxyError(
            "DetokenizeFailed",
            f"vLLM detokenize failed with HTTP {status_code}",
            status_code=502,
        )
    payload = parse_json_body(body)
    prompt = payload.get("prompt")
    return prompt if isinstance(prompt, str) else ""
