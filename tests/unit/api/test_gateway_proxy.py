from __future__ import annotations

import inspect
import json
import unittest
from unittest.mock import patch

from fastapi.responses import StreamingResponse

from mm_infer.api.gateway import (
    GatewaySettings,
    create_app,
    _prepare_openai_proxy_request,
    _proxy_openai_json,
)
from mm_infer.api.proxy import (
    ModelProxyError,
    proxy_stream_request_async,
    restore_openai_response_model,
)


SNAPSHOT = {
    "generic_model_alias": "main-model",
    "records": [
        {
            "service_id": "domain-gas",
            "model_name": "domain-model",
            "status": "healthy",
            "routable": True,
            "endpoint": "127.0.0.1:9101",
            "main_model": "main-model",
            "diff_base_model": "base-model",
            "domain_model": "domain-model",
        }
    ],
}


class _Request:
    def __init__(self, payload: dict, headers: dict[str, str] | None = None) -> None:
        self._payload = payload
        self.headers = headers or {}
        self.app = create_app()

    async def json(self):  # noqa: ANN201
        return self._payload


class GatewayProxyTest(unittest.IsolatedAsyncioTestCase):
    def test_prepare_rejects_invalid_fusion_override(self) -> None:
        for value in (float('nan'), float('inf'), -1.0):
            with self.subTest(value=value), self.assertRaisesRegex(ModelProxyError, 'finite and non-negative'):
                _prepare_openai_proxy_request(
                    {'model': 'domain-model', 'mm_infer': {'fusion_weight': value}},
                    request_id='invalid-weight', settings=GatewaySettings(),
                )

    def test_response_model_restored_when_request_alias_was_not_rewritten(self) -> None:
        body = json.dumps({'model': 'main-model', 'choices': [{'text': 'ok'}]}).encode()
        result = restore_openai_response_model(
            body=body, content_type='application/json',
            original_model='domain-model', rewritten_model='domain-model',
        )
        self.assertEqual(json.loads(result)['model'], 'domain-model')

    def test_prepare_preserves_openai_fields_and_strips_mm_infer_extension(self) -> None:
        payload = {
            "model": "domain-model",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
            "temperature": 0.2,
            "mm_infer": {"collaboration": True, "fusion_weight": 0.75},
        }
        with patch(
            "mm_infer.api.gateway._snapshot_for_openai_proxy", return_value=SNAPSHOT
        ):
            prepared = _prepare_openai_proxy_request(
                payload=payload,
                request_id="req-test",
                settings=GatewaySettings(),
            )

        self.assertNotIn("mm_infer", prepared.payload)
        self.assertEqual(prepared.payload["tools"], payload["tools"])
        self.assertEqual(prepared.payload["temperature"], 0.2)
        self.assertEqual(prepared.route_headers["X-MM-Infer-Collaboration"], "1")
        self.assertEqual(prepared.route_headers["X-MM-Infer-Fusion-Weight"], "0.75")
        self.assertTrue(
            prepared.route_headers["X-Request-Id"].startswith("mm-domain-")
        )
        self.assertEqual(prepared.route_headers["X-MM-Infer-Request-Id"], "req-test")
        self.assertEqual(
            prepared.payload["cache_salt"],
            "mm-infer-domain:domain-gas:",
        )

    def test_prepare_marks_main_backend_request_id_for_hook_bypass(self) -> None:
        main_snapshot = {**SNAPSHOT, "generic_model_alias": "main-model"}
        with patch(
            "mm_infer.api.gateway._snapshot_for_openai_proxy",
            return_value=main_snapshot,
        ):
            prepared = _prepare_openai_proxy_request(
                {"model": "main-model", "messages": []},
                request_id="req-main",
                settings=GatewaySettings(),
            )

        self.assertTrue(prepared.route_headers["X-Request-Id"].startswith("mm-main-"))
        self.assertEqual(prepared.route_headers["X-MM-Infer-Request-Id"], "req-main")
        self.assertNotIn("cache_salt", prepared.payload)

    def test_prepare_domain_injects_completion_reserve_when_omitted(self) -> None:
        with patch(
            "mm_infer.api.gateway._snapshot_for_openai_proxy",
            return_value=SNAPSHOT,
        ):
            prepared = _prepare_openai_proxy_request(
                {"model": "domain-model", "messages": []},
                request_id="req-domain-default",
                settings=GatewaySettings(domain_generation_reserve_cap=2048),
            )

        self.assertEqual(prepared.payload["max_tokens"], 2048)

    def test_prepare_domain_rejects_completion_reserve_exceeded(self) -> None:
        with (
            patch(
                "mm_infer.api.gateway._snapshot_for_openai_proxy",
                return_value=SNAPSHOT,
            ),
            self.assertRaises(ModelProxyError) as raised,
        ):
            _prepare_openai_proxy_request(
                {
                    "model": "domain-model",
                    "messages": [],
                    "max_tokens": 4096,
                },
                request_id="req-domain-large",
                settings=GatewaySettings(domain_generation_reserve_cap=2048),
            )

        self.assertEqual(raised.exception.code, "CompletionReserveExceeded")
        self.assertEqual(raised.exception.status_code, 400)

    def test_subquery_route_allows_completion_larger_than_one_window(self) -> None:
        with patch(
            "mm_infer.api.gateway._snapshot_for_openai_proxy",
            return_value=SNAPSHOT,
        ):
            prepared = _prepare_openai_proxy_request(
                {
                    "model": "domain-model",
                    "messages": [],
                    "max_tokens": 4096,
                },
                request_id="req-domain-subquery",
                settings=GatewaySettings(
                    domain_generation_reserve_cap=2048,
                    domain_subquery_enabled=True,
                ),
            )

        self.assertEqual(prepared.payload["max_tokens"], 4096)

    def test_prepare_main_does_not_apply_domain_completion_reserve(self) -> None:
        with patch(
            "mm_infer.api.gateway._snapshot_for_openai_proxy",
            return_value=SNAPSHOT,
        ):
            prepared = _prepare_openai_proxy_request(
                {"model": "main-model", "messages": []},
                request_id="req-main-default",
                settings=GatewaySettings(domain_generation_reserve_cap=2048),
            )

        self.assertNotIn("max_tokens", prepared.payload)

    async def test_streaming_request_uses_stream_proxy(self) -> None:
        request = _Request(
            {"model": "main-model", "messages": [], "stream": True},
            {"x-request-id": "stream-id"},
        )
        with (
            patch(
                "mm_infer.api.gateway._snapshot_for_openai_proxy", return_value=SNAPSHOT
            ),
            patch(
                "mm_infer.api.gateway.proxy_stream_request_async",
                return_value=(
                    200,
                    iter((b"data: ok\n\n",)),
                    {"Content-Type": "text/event-stream"},
                ),
            ) as stream_proxy,
            patch("mm_infer.api.gateway.proxy_json_request_async") as json_proxy,
        ):
            response = await _proxy_openai_json(
                request, settings=GatewaySettings(), path="/v1/chat/completions"
            )

        self.assertIsInstance(response, StreamingResponse)
        self.assertEqual(response.headers["x-request-id"], "stream-id")
        stream_proxy.assert_called_once()
        json_proxy.assert_not_called()

    async def test_non_streaming_request_returns_backend_body_and_request_id(self) -> None:
        request = _Request({"model": "main-model", "prompt": "hello"})
        body = json.dumps({"model": "main-model", "choices": []}).encode()
        with (
            patch(
                "mm_infer.api.gateway._snapshot_for_openai_proxy", return_value=SNAPSHOT
            ),
            patch(
                "mm_infer.api.gateway.proxy_json_request_async",
                return_value=(200, body, {"Content-Type": "application/json"}),
            ) as json_proxy,
            patch("mm_infer.api.gateway.proxy_stream_request_async") as stream_proxy,
        ):
            response = await _proxy_openai_json(
                request, settings=GatewaySettings(), path="/v1/completions"
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.body, body)
        self.assertTrue(response.headers["x-request-id"].startswith("req-"))
        json_proxy.assert_called_once()
        stream_proxy.assert_not_called()

    def test_openai_proxy_routes_are_async_for_cancellable_streaming(self) -> None:
        app = create_app(GatewaySettings())
        endpoints = {
            route.path: route.endpoint
            for route in app.routes
            if route.path in {"/v1/completions", "/v1/chat/completions"}
        }

        self.assertEqual(len(endpoints), 2)
        self.assertTrue(
            all(inspect.iscoroutinefunction(endpoint) for endpoint in endpoints.values())
        )

    async def test_chat_tool_finish_is_normalized_at_public_gateway(self) -> None:
        payload = {"model": "domain-model", "messages": []}
        body = json.dumps({"model": "main-model", "choices": [{
            "index": 0, "message": {"tool_calls": [{"id": "call-1", "function": {
                "name": "lookup", "arguments": "{}"}}]}, "finish_reason": "stop",
        }]}).encode()
        with (
            patch("mm_infer.api.gateway._snapshot_for_openai_proxy", return_value=SNAPSHOT),
            patch("mm_infer.api.gateway.proxy_json_request_async", return_value=(200, body, {"Content-Type": "application/json"})),
        ):
            response = await _proxy_openai_json(
                _Request(payload), settings=GatewaySettings(), path="/v1/chat/completions",
            )
        restored = json.loads(response.body)
        self.assertEqual(restored["model"], "domain-model")
        self.assertEqual(restored["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(restored["choices"][0]["message"], json.loads(body)["choices"][0]["message"])

    async def test_async_stream_proxy_closes_backend_when_consumer_cancels(self) -> None:
        class AsyncBackendResponse:
            status_code = 200
            headers = {"Content-Type": "text/event-stream"}

            def __init__(self) -> None:
                self.closed = False

            async def aiter_bytes(self):
                yield b"data: one\n\n"
                yield b"data: two\n\n"

            async def aclose(self) -> None:
                self.closed = True

        class AsyncBackendClient:
            def __init__(self, response) -> None:
                self.response = response
                self.closed = False

            def build_request(self, *args, **kwargs):
                return object()

            async def send(self, request, *, stream: bool):
                self.assert_stream = stream
                return self.response

            async def aclose(self) -> None:
                self.closed = True

        backend = AsyncBackendResponse()
        client = AsyncBackendClient(backend)
        with patch("mm_infer.api.proxy.httpx.AsyncClient", return_value=client):
            status, chunks, headers = await proxy_stream_request_async(
                backend_url="http://127.0.0.1:8102",
                path="/v1/chat/completions",
                payload={"model": "main-model", "stream": True},
                incoming_headers={},
                route_headers={},
                timeout_s=1.0,
            )
            iterator = chunks.__aiter__()
            self.assertEqual(await anext(iterator), b"data: one\n")
            await iterator.aclose()

        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "text/event-stream")
        self.assertTrue(backend.closed)
        self.assertTrue(client.closed)

    async def test_sse_restores_alias_across_arbitrary_byte_boundaries(self) -> None:
        import httpx

        raw = ('data: {"model":"main-model","choices":[{"delta":{"content":"温度"}}]}\r\n\r\n'
               ': heartbeat\n\ndata: [DONE]\n\n').encode()

        class ByteStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                for byte in raw:
                    yield bytes([byte])

        client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda req: httpx.Response(200, headers={'Content-Type': 'text/event-stream'}, stream=ByteStream())
        ))
        with patch('mm_infer.api.proxy.httpx.AsyncClient', return_value=client):
            _, chunks, _ = await proxy_stream_request_async(
                backend_url='http://backend', path='/v1/completions',
                payload={'model': 'domain-model', 'stream': True},
                incoming_headers={}, route_headers={}, timeout_s=1,
            )
            body = b''.join([chunk async for chunk in chunks])
        self.assertIn(b'"model":"domain-model"', body)
        self.assertIn('温度'.encode(), body)
        self.assertIn(b': heartbeat\n\ndata: [DONE]\n\n', body)
        self.assertTrue(client.is_closed)

    def test_response_model_does_not_rewrite_nested_model_content(self) -> None:
        payload = {'model': 'main', 'choices': [{'message': {'model': 'user-data'}}]}
        restored = restore_openai_response_model(
            body=json.dumps(payload).encode(), content_type='application/json',
            original_model='domain', rewritten_model='main',
        )
        self.assertEqual(json.loads(restored)['choices'], payload['choices'])


if __name__ == "__main__":
    unittest.main()
