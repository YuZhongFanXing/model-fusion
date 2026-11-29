from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import httpx


OPENAI_PROXY_HEADERS = {
    "content-type",
    "authorization",
    "openai-organization",
    "openai-project",
    "x-request-id",
    "anthropic-version",
    "anthropic-beta",
    "x-api-key",
}


def resolve_openai_model_request(
    *,
    payload: dict[str, Any],
    snapshot: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    requested_model = str(payload.get("model") or "")
    generic_model_alias = str(snapshot.get("generic_model_alias") or "")
    if not requested_model:
        raise ModelProxyError("InvalidRequest", "missing model", status_code=400)
    if requested_model == generic_model_alias:
        return dict(payload), {
            "X-MM-Infer-Route-Type": "main",
            "X-MM-Infer-Original-Model": requested_model,
        }

    records = [
        record
        for record in list(snapshot.get("records") or [])
        if isinstance(record, dict) and str(record.get("model_name") or "") == requested_model
    ]
    if not records:
        raise ModelProxyError("ModelNotFound", f"unknown model: {requested_model}", status_code=404)
    healthy = [record for record in records if record.get("status") == "healthy"]
    if not healthy:
        raise ModelProxyError(
            "ModelUnavailable",
            f"model is unavailable: {requested_model}",
            status_code=503,
        )

    routable = [record for record in healthy if bool(record.get("routable", True))]
    if not routable:
        reason = str(healthy[0].get("route_block_reason") or "domain_not_active")
        raise ModelProxyError(
            "DomainNotActive",
            f"model is registered but not active in this phase: {requested_model} ({reason})",
            status_code=503,
        )

    selected = routable[0]
    return dict(payload), {
        "X-MM-Infer-Route-Type": "domain_collaboration",
        "X-MM-Infer-Original-Model": requested_model,
        "X-MM-Infer-Route-Model": requested_model,
        "X-MM-Infer-Route-Service-Id": str(selected.get("service_id") or ""),
        "X-MM-Infer-Route-Endpoint": str(selected.get("endpoint") or ""),
        "X-MM-Infer-Main-Model": str(selected.get("main_model") or generic_model_alias),
        "X-MM-Infer-Diff-Base-Model": str(selected.get("diff_base_model") or ""),
        "X-MM-Infer-Domain-Model": str(selected.get("domain_model") or requested_model),
    }


def proxy_json_request(
    *,
    backend_url: str,
    path: str,
    payload: dict[str, Any],
    incoming_headers: dict[str, str],
    route_headers: dict[str, str],
    timeout_s: float,
) -> tuple[int, bytes, dict[str, str]]:
    headers = {
        key: value
        for key, value in incoming_headers.items()
        if key.lower() in OPENAI_PROXY_HEADERS
        and key.lower() not in {name.lower() for name in route_headers}
    }
    headers.update(route_headers)
    headers["Content-Type"] = "application/json"
    data = json.dumps(payload).encode("utf-8")
    request = Request(
        backend_url.rstrip("/") + path,
        data=data,
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_s) as response:
            body = response.read()
            response_headers = {
                key: value
                for key, value in response.headers.items()
                if key.lower() in {"content-type"}
            }
            return int(response.status), body, response_headers
    except HTTPError as exc:
        body = exc.read()
        response_headers = {
            key: value
            for key, value in exc.headers.items()
            if key.lower() in {"content-type"}
        }
        return int(exc.code), body, response_headers
    except (OSError, URLError) as exc:
        raise ModelProxyError(
            "BackendUnavailable",
            f"vLLM backend unavailable: {type(exc).__name__}",
            status_code=503,
        ) from exc


async def proxy_json_request_async(**kwargs):
    status, stream, headers = await proxy_stream_request_async(**kwargs)
    try:
        return status, b"".join([chunk async for chunk in stream]), headers
    finally:
        await stream.aclose()


class UpstreamStream:
    """Closable even when cancellation precedes the first iterator advance."""
    def __init__(self, iterator, response, client):
        self.iterator, self.response, self.client = iterator, response, client
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await anext(self.iterator)

    async def aclose(self):
        if self.closed:
            return
        self.closed = True
        try:
            await self.iterator.aclose()
        finally:
            try:
                await self.response.aclose()
            finally:
                await self.client.aclose()


async def proxy_stream_request_async(
    *,
    backend_url: str,
    path: str,
    payload: dict[str, Any],
    incoming_headers: dict[str, str],
    route_headers: dict[str, str],
    timeout_s: float,
    response_transform=None,
):
    headers = {
        key: value
        for key, value in incoming_headers.items()
        if key.lower() in OPENAI_PROXY_HEADERS
        and key.lower() not in {name.lower() for name in route_headers}
    }
    headers.update(route_headers)
    headers["Content-Type"] = "application/json"
    client = httpx.AsyncClient(timeout=timeout_s)
    backend_request = client.build_request(
        "POST",
        backend_url.rstrip("/") + path,
        json=payload,
        headers=headers,
    )
    try:
        response = await client.send(backend_request, stream=True)
    except httpx.HTTPError as exc:
        await client.aclose()
        raise ModelProxyError(
            "BackendUnavailable",
            f"vLLM backend unavailable: {type(exc).__name__}",
            status_code=503,
        ) from exc
    except BaseException:
        await client.aclose()
        raise

    response_headers = {
        "Content-Type": value
        for key, value in response.headers.items()
        if key.lower() == "content-type"
    }

    async def _iter_response():
        try:
            pending = b""
            tool_choices: set[int] | None = (
                set() if path == "/v1/chat/completions" else None
            )
            is_sse = "text/event-stream" in response_headers.get("Content-Type", "").lower()
            async for chunk in response.aiter_bytes():
                if not is_sse:
                    yield chunk
                    continue
                pending += chunk
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    yield _restore_sse_line(line, str(route_headers.get("X-MM-Infer-Original-Model") or payload.get("model") or ""), tool_choices, response_transform) + b"\n"
            if pending:
                yield _restore_sse_line(pending, str(route_headers.get("X-MM-Infer-Original-Model") or payload.get("model") or ""), tool_choices, response_transform)
        finally:
            await response.aclose()
            await client.aclose()

    return int(response.status_code), UpstreamStream(_iter_response(), response, client), response_headers


def post_backend_json(
    *,
    backend_url: str,
    path: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout_s: float,
) -> tuple[int, bytes, dict[str, str]]:
    data = json.dumps(payload).encode("utf-8")
    request = Request(
        backend_url.rstrip("/") + path,
        data=data,
        headers={
            "Content-Type": "application/json",
            **(headers or {}),
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_s) as response:
            body = response.read()
            response_headers = {
                key: value
                for key, value in response.headers.items()
                if key.lower() in {"content-type"}
            }
            return int(response.status), body, response_headers
    except HTTPError as exc:
        body = exc.read()
        response_headers = {
            key: value
            for key, value in exc.headers.items()
            if key.lower() in {"content-type"}
        }
        return int(exc.code), body, response_headers
    except (OSError, URLError) as exc:
        raise ModelProxyError(
            "BackendUnavailable",
            f"vLLM backend unavailable: {type(exc).__name__}",
            status_code=503,
        ) from exc


def restore_openai_response_model(
    *,
    body: bytes,
    content_type: str,
    original_model: str,
    rewritten_model: str,
) -> bytes:
    if not original_model or "application/json" not in content_type.lower():
        return body
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return body
    # Only response metadata is owned by the gateway, never nested model output.
    if not isinstance(payload, dict):
        return body
    metadata = payload
    # Responses SSE wraps metadata in response; never traverse output/tool args.
    if str(payload.get("type", "")).startswith("response.") and isinstance(payload.get("response"), dict):
        metadata = payload["response"]
    elif payload.get("type") == "message_start" and isinstance(payload.get("message"), dict):
        metadata = payload["message"]
    if not isinstance(metadata.get("model"), str) or metadata["model"] == original_model:
        return body
    metadata["model"] = original_model
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def normalize_tool_finish_reason(
    body: bytes, *, tool_choices: set[int] | None = None,
) -> bytes:
    """Normalize response metadata from explicit tool calls, never parse content.

    Streaming callers retain choice indices across chunks. Length/error finishes
    remain authoritative even when a partial tool call has already been emitted.
    """
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return body
    if not isinstance(payload, dict) or payload.get("error"):
        return body
    seen = tool_choices if tool_choices is not None else set()
    changed = False
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return body
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        index = choice.get("index", 0)
        if not isinstance(index, int):
            continue
        message = choice.get("delta" if tool_choices is not None else "message")
        if isinstance(message, dict) and message.get("tool_calls"):
            seen.add(index)
        if index in seen and choice.get("finish_reason") == "stop":
            choice["finish_reason"] = "tool_calls"
            changed = True
    if not changed:
        return body
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()


def _restore_sse_line(
    line: bytes, model: str, tool_choices: set[int] | None = None, response_transform=None,
) -> bytes:
    if not line.startswith(b"data:"):
        return line
    suffix = b"\r" if line.endswith(b"\r") else b""
    data = line[5:].strip()
    restored = restore_openai_response_model(
        body=data, content_type="application/json",
        original_model=model, rewritten_model="",
    )
    if tool_choices is not None:
        restored = normalize_tool_finish_reason(restored, tool_choices=tool_choices)
    if response_transform is not None and data != b'[DONE]':
        try:
            restored = json.dumps(response_transform(json.loads(restored)), ensure_ascii=False, separators=(',', ':')).encode()
        except (ValueError, UnicodeDecodeError):
            pass
    if restored == data:
        return line
    return b"data: " + restored + suffix


class ModelProxyError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int,
        param: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.param = param


def openai_error_payload(error: ModelProxyError) -> dict[str, Any]:
    return {
        "error": {
            "message": error.message,
            "type": _openai_error_type(error),
            "param": _openai_error_param(error),
            "code": error.code,
        }
    }


def _openai_error_type(error: ModelProxyError) -> str:
    return {
        "ModelNotFound": "model_not_found",
        "ModelUnavailable": "model_unavailable",
        "DomainNotActive": "domain_not_active",
        "ControlPlaneUnavailable": "control_plane_unavailable",
        "BackendUnavailable": "backend_unavailable",
        "InvalidJson": "invalid_request_error",
        "InvalidRequest": "invalid_request_error",
        "UnsupportedParameter": "invalid_request_error",
        "InvalidTools": "invalid_request_error",
        "InvalidRequestId": "invalid_request_error",
        "DuplicateRequestId": "invalid_request_error",
        "RequestCancelled": "invalid_request_error",
        "RequestTimeout": "server_error",
        "CompletionReserveExceeded": "invalid_request_error",
        "InvalidMmInferExtraBody": "invalid_request_error",
        "MmInferExtraBodyDisabled": "invalid_request_error",
        "EndpointNotSupported": "endpoint_not_supported",
    }.get(error.code, error.code[:1].lower() + error.code[1:])


def _openai_error_param(error: ModelProxyError) -> str | None:
    if error.param is not None:
        return error.param
    if error.code in {"ModelNotFound", "ModelUnavailable", "DomainNotActive"}:
        return "model"
    if error.code in {"InvalidMmInferExtraBody", "MmInferExtraBodyDisabled"}:
        return "mm_infer"
    if error.code in {"InvalidJson", "InvalidRequest"}:
        return None
    return None
