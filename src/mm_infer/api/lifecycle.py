"""Own the upstream connection from admission through the last response byte.

Cancellation here acknowledges transport closure, never physical KV cleanup.
The engine's terminal evidence remains authoritative for physical cleanup.
"""
from __future__ import annotations

import asyncio
import hashlib
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from starlette.responses import JSONResponse, Response, StreamingResponse

from .proxy import ModelProxyError, openai_error_payload


def owner_key(headers) -> str:
    credential = headers.get("authorization") or headers.get("x-api-key") or ""
    if credential.lower().startswith('bearer '):
        credential = credential[7:]
    return hashlib.sha256(credential.encode()).hexdigest()


@dataclass
class ActiveRequest:
    request_id: str
    owner: str
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    status: str = "running"
    ended: float = 0.0
    backend_id: str = ""

    def signal_cancel(self):
        from mm_infer.execution.cancellation import request_cancel
        if self.backend_id:
            request_cancel(self.backend_id)
        self.cancel.set()


class RequestRegistry:
    def __init__(self, capacity: int = 1024, retention_s: float = 300):
        self.capacity, self.retention_s = capacity, retention_s
        self.active: dict[tuple[str, str], ActiveRequest] = {}
        self.finished: OrderedDict[tuple[str, str], ActiveRequest] = OrderedDict()

    def _prune(self):
        now = time.monotonic()
        while self.finished:
            first = next(iter(self.finished.values()))
            if len(self.finished) <= self.capacity and now - first.ended <= self.retention_s:
                break
            _, expired = self.finished.popitem(last=False)
            from mm_infer.execution.cancellation import forget_acknowledged
            forget_acknowledged(expired.backend_id)

    def register(self, request_id: str, owner: str) -> ActiveRequest:
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", request_id):
            raise ModelProxyError("InvalidRequestId", "X-Request-Id must be 1-128 ASCII identifier characters", status_code=400)
        self._prune()
        key = owner, request_id
        # Keep completed IDs reserved during retention: a late cancel must not
        # cancel a retry that accidentally reused a previous identity.
        if key in self.active or key in self.finished:
            raise ModelProxyError("DuplicateRequestId", "use a new X-Request-Id for each attempt", status_code=409)
        if len(self.active) >= self.capacity:
            raise ModelProxyError("TooManyRequests", "gateway request capacity reached", status_code=429)
        entry = ActiveRequest(request_id, owner)
        self.active[key] = entry
        return entry

    def finish(self, entry: ActiveRequest, status: str):
        key = entry.owner, entry.request_id
        if self.active.get(key) is not entry:
            return
        del self.active[key]
        entry.status, entry.ended = status, time.monotonic()
        self.finished[key] = entry
        self._prune()

    def _lookup(self, request_id: str, owner: str) -> ActiveRequest:
        self._prune()
        entry = self.active.get((owner, request_id)) or self.finished.get((owner, request_id))
        if entry is None:
            raise ModelProxyError("RequestNotFound", "unknown request", status_code=404)
        return entry

    def cancel(self, request_id: str, owner: str) -> dict:
        entry = self._lookup(request_id, owner)
        if entry.status == "running":
            entry.status = "cancelling"
            entry.signal_cancel()
            from mm_infer.observability.run_log import event
            event("cancel_requested", engine_id=entry.backend_id, source="explicit", public_request_id=request_id)
        return self._state(entry)

    def status(self, request_id: str, owner: str) -> dict:
        return self._state(self._lookup(request_id, owner))

    @staticmethod
    def _state(entry: ActiveRequest) -> dict:
        from mm_infer.execution.cancellation import cleanup_acknowledged
        return {"id": entry.request_id, "status": entry.status,
                "transport_closed": bool(entry.ended),
                "cleanup_acknowledged": cleanup_acknowledged(entry.backend_id)}


class ManagedResponse(Response):
    """ASGI response with a single disconnect reader, including before headers."""
    def __init__(self, *, request, request_id, registry, timeout_s, operation):
        super().__init__()
        self.request, self.request_id = request, request_id
        self.registry, self.timeout_s, self.operation = registry, timeout_s, operation

    async def __call__(self, scope, receive, send):
        try:
            entry = self.registry.register(self.request_id, owner_key(self.request.headers))
        except ModelProxyError as exc:
            await JSONResponse(openai_error_payload(exc), status_code=exc.status_code)(scope, receive, send)
            return
        started = False
        complete = False
        response = None

        async def tracked_send(message):
            nonlocal started, complete
            await send(message)
            started |= message["type"] == "http.response.start"
            complete |= message["type"] == "http.response.body" and not message.get("more_body", False)

        async def execute():
            nonlocal response
            try:
                response = await self.operation()
                if isinstance(response, StreamingResponse):
                    # We own the one disconnect listener for both JSON and SSE.
                    await response.stream_response(tracked_send)
                    if response.background is not None:
                        await response.background()
                else:
                    await response(scope, receive, tracked_send)
            finally:
                if isinstance(response, StreamingResponse):
                    close = getattr(response.body_iterator, "aclose", None)
                    if close is not None:
                        await close()
                    upstream_close = getattr(response, "upstream_close", None)
                    if upstream_close is not None:
                        await upstream_close()

        async def disconnected():
            while (await receive())["type"] != "http.disconnect":
                pass

        work = asyncio.create_task(execute())
        disconnect = asyncio.create_task(disconnected())
        cancel = asyncio.create_task(entry.cancel.wait())
        status = "failed"
        try:
            done, _ = await asyncio.wait(
                (work, disconnect, cancel), timeout=self.timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if work in done:
                await work
                status = "completed" if complete else "failed"
            else:
                status = "cancelled" if done else "timed_out"
                from mm_infer.observability.run_log import event
                source = "disconnect" if disconnect in done else "explicit" if cancel in done else "timeout"
                event("transport_cancel", source=source)
                entry.signal_cancel()
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)
                if disconnect not in done:
                    if not started:
                        error = ModelProxyError(
                            "RequestCancelled" if done else "RequestTimeout",
                            "request cancelled" if done else "request deadline exceeded",
                            status_code=409 if done else 504,
                        )
                        await JSONResponse(openai_error_payload(error), status_code=error.status_code)(scope, receive, send)
                    elif not complete:
                        # End a truncated stream without inventing a success
                        # event, usage, or [DONE] marker.
                        await send({"type": "http.response.body", "body": b"", "more_body": False})
        finally:
            for task in (work, disconnect, cancel):
                if not task.done():
                    task.cancel()
            await asyncio.gather(work, disconnect, cancel, return_exceptions=True)
            self.registry.finish(entry, status)
