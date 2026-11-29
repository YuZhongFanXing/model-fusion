from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import httpx

from mm_infer.api.proxy import normalize_tool_finish_reason, proxy_stream_request_async


class ToolFinishReasonTest(unittest.IsolatedAsyncioTestCase):
    def test_only_successful_explicit_tool_calls_are_normalized(self):
        for reason in ('stop', 'length', 'error', 'content_filter'):
            with self.subTest(reason=reason):
                body = {'choices': [
                    {'index': 0, 'message': {'tool_calls': [{'id': 'call-1'}]}, 'finish_reason': reason},
                    {'index': 1, 'message': {'content': 'tool_calls'}, 'finish_reason': 'stop'},
                ]}
                result = json.loads(normalize_tool_finish_reason(json.dumps(body).encode()))
                self.assertEqual(result['choices'][0]['finish_reason'], 'tool_calls' if reason == 'stop' else reason)
                self.assertEqual(result['choices'][1], body['choices'][1])

    async def test_stream_retains_tools_by_choice_across_byte_boundaries(self):
        chunks = [
            {'choices': [{'index': 1, 'delta': {'tool_calls': [{'index': 0, 'function': {'name': 'lookup'}}]}, 'finish_reason': None}]},
            {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}, {'index': 1, 'delta': {}, 'finish_reason': 'stop'}]},
        ]
        raw = ''.join('data: ' + json.dumps(chunk) + '\r\n\r\n' for chunk in chunks).encode() + b'data: [DONE]\n\n'

        class ByteStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                for byte in raw:
                    yield bytes([byte])

        client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda req: httpx.Response(200, headers={'Content-Type': 'text/event-stream'}, stream=ByteStream())
        ))
        with patch('mm_infer.api.proxy.httpx.AsyncClient', return_value=client):
            _, stream, _ = await proxy_stream_request_async(
                backend_url='http://backend', path='/v1/chat/completions',
                payload={'model': 'domain', 'stream': True}, incoming_headers={}, route_headers={}, timeout_s=1,
            )
            output = b''.join([chunk async for chunk in stream])
        events = [json.loads(line[5:]) for line in output.splitlines() if line.startswith(b'data: {')]
        self.assertIsNone(events[0]['choices'][0]['finish_reason'])
        self.assertEqual([c['finish_reason'] for c in events[1]['choices']], ['stop', 'tool_calls'])
        self.assertIn(b'data: [DONE]', output)
        self.assertTrue(client.is_closed)

    def test_invalid_and_error_payloads_are_unchanged(self):
        for body in (b'[DONE]', b'invalid', b'{"error": {"message":"failed"}}', b'{"choices":null}'):
            self.assertEqual(normalize_tool_finish_reason(body), body)
