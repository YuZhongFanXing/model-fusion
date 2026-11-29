"""Bind a gateway attempt before authentication or body parsing."""
import os
from pathlib import Path
import re
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from mm_infer.observability.run_log import attempt, elapsed_ms, event

_PATHS = {"/v1/completions", "/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/messages/count_tokens"}


def budget_fields(payload):
    # Record invalid types without serializing caller-controlled strings or objects.
    fields = {}
    for name in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
        if name in payload:
            value = payload[name]
            fields[name] = value if type(value) is int and value.bit_length() <= 64 else type(value).__name__
    return fields


class RequestLogMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        aid = uuid.uuid4().hex
        incoming = Headers(scope=scope)
        rid = incoming.get("x-request-id") or f"req-{aid}"
        safe_id = rid if re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", rid) else None
        scope.setdefault("state", {})["public_request_id"] = rid
        token = attempt.set(aid)
        start = time.monotonic()
        status = None
        try:
            directory = os.getenv("MM_INFER_LOG_RUN_DIR")
            if safe_id and directory:
                selector = Path(directory) / "detail-request-id"
                try:
                    if selector.is_file() and selector.read_text()[:129].strip() == safe_id:
                        (Path(directory) / ("detail-" + aid)).touch(mode=0o600)
                except OSError:
                    pass
            path = scope["path"]
            endpoint = path if path in _PATHS or path in ("/health", "/v1/models") else "other"
            agent = incoming.get("user-agent", "").lower()
            family = next((s for s in ("harness", "deepseek", "opencode", "claude", "codex",
                                      "openai", "curl", "httpx", "node", "bun") if s in agent), "unknown")
            event("gateway_received", public_request_id=safe_id, endpoint=endpoint, method=scope["method"],
                  client_family=family, client_address=(scope.get("client") or (None,))[0])

            async def observed_send(message):
                nonlocal status
                if message["type"] == "http.response.start":
                    status = message["status"]
                    headers = MutableHeaders(scope=message)
                    if safe_id:
                        headers["x-request-id"] = safe_id
                    headers["x-mm-infer-attempt-id"] = aid
                    route = scope.get("route")
                    event("gateway_headers", http_status=status, endpoint=getattr(route, "path", endpoint),
                          duration_ms=elapsed_ms(start))
                await send(message)

            await self.app(scope, receive, observed_send)
        except Exception as exc:
            event("gateway_error", error_code=type(exc).__name__)
            raise
        finally:
            event("gateway_closed", http_status=status, duration_ms=elapsed_ms(start))
            attempt.reset(token)
