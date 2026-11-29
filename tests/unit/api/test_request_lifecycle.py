import asyncio
import json
from types import SimpleNamespace
import unittest

from starlette.responses import JSONResponse, StreamingResponse

from mm_infer.api.lifecycle import ManagedResponse, RequestRegistry, owner_key
from mm_infer.api.proxy import ModelProxyError


class RequestLifecycleTest(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, *, stream=False, disconnect=False, deadline=False):
        registry = RequestRegistry()
        admitted, closed = asyncio.Event(), asyncio.Event()
        queue = asyncio.Queue()
        sent = []
        request = SimpleNamespace(headers={})

        async def operation():
            self.assertIn((owner_key({}), 'r'), registry.active)
            if stream:
                async def chunks():
                    try:
                        admitted.set()
                        yield b'data: partial\n\n'
                        await asyncio.Event().wait()
                    finally:
                        closed.set()
                return StreamingResponse(chunks())
            try:
                admitted.set()
                await asyncio.Event().wait()
            finally:
                closed.set()

        response = ManagedResponse(request=request, request_id='r', registry=registry,
                                   timeout_s=0.03 if deadline else 2, operation=operation)
        async def send(message):
            sent.append(message)
        task = asyncio.create_task(response({'type': 'http'}, queue.get, send))
        await admitted.wait()
        if disconnect:
            await queue.put({'type': 'http.disconnect'})
        elif not deadline:
            accepted = registry.cancel('r', owner_key({}))
            self.assertEqual(accepted['status'], 'cancelling')
            self.assertFalse(accepted['transport_closed'])
        await asyncio.wait_for(task, 1)
        self.assertTrue(closed.is_set())
        self.assertFalse(registry.active)
        final = registry.cancel('r', owner_key({}))
        self.assertEqual(final['status'], 'timed_out' if deadline else 'cancelled')
        self.assertTrue(final['transport_closed'])
        self.assertNotIn(b'[DONE]', b''.join(x.get('body', b'') for x in sent))
        if not stream and not disconnect:
            self.assertEqual(sent[0]['status'], 504 if deadline else 409)

    async def test_disconnect_and_explicit_cancel_before_headers_and_during_stream(self):
        for stream in (False, True):
            for disconnect in (False, True):
                with self.subTest(stream=stream, disconnect=disconnect):
                    await self.exercise(stream=stream, disconnect=disconnect)

    async def test_total_deadline_covers_headers_and_stream(self):
        for stream in (False, True):
            await self.exercise(stream=stream, deadline=True)

    async def test_cancel_is_idempotent_owner_scoped_and_does_not_cancel_retry(self):
        registry = RequestRegistry(capacity=1)
        entry = registry.register('a', 'owner')
        self.assertEqual(registry.status('a', 'owner')['status'], 'running')
        with self.assertRaises(ModelProxyError):
            registry.status('a', 'another-owner')
        with self.assertRaises(ModelProxyError):
            registry.cancel('a', 'another-owner')
        self.assertFalse(entry.cancel.is_set())
        with self.assertRaisesRegex(ModelProxyError, 'capacity'):
            registry.register('b', 'owner')
        registry.cancel('a', 'owner')
        registry.finish(entry, 'cancelled')
        registry.finish(entry, 'completed')
        self.assertEqual(registry.cancel('a', 'owner')['status'], 'cancelled')
        with self.assertRaisesRegex(ModelProxyError, 'new X-Request-Id'):
            registry.register('a', 'owner')
        retry = registry.register('b', 'owner')
        registry.cancel('a', 'owner')
        self.assertFalse(retry.cancel.is_set())

    async def test_complete_request_has_one_terminal_response(self):
        registry = RequestRegistry()
        sent = []
        async def operation():
            return JSONResponse({'ok': True})
        async def receive():
            await asyncio.Event().wait()
        async def send(message):
            sent.append(message)
        response = ManagedResponse(request=SimpleNamespace(headers={}), request_id='complete',
                                   registry=registry, timeout_s=1, operation=operation)
        await response({'type': 'http'}, receive, send)
        self.assertEqual(json.loads(sent[-1]['body']), {'ok': True})
        self.assertEqual(registry.cancel('complete', owner_key({}))['status'], 'completed')
