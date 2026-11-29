"""Own a gRPC asyncio server on the process main thread."""
from __future__ import annotations

import asyncio
import threading

import grpc


class MainThreadServer:
    def __init__(self, register, servicer, method_names):
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("service decision loop must be constructed on the main thread")
        self.loop = asyncio.new_event_loop()
        self._fatal = None
        self._closed = False
        self.loop.run_until_complete(self._create(register, servicer, method_names))

    async def _create(self, register, servicer, method_names):
        self.shutdown = asyncio.Event()
        self.server = grpc.aio.server()
        owner = self

        def handler(method):
            async def call(_adapter, request, context):
                try:
                    # Deliberately no executor: the converter's Python loop runs
                    # here, on the same main thread that owns the event loop.
                    return method(request, context)
                except Exception as exc:
                    owner._fatal = exc
                    owner.shutdown.set()
                    raise
            return call

        adapter = type("MainThreadServicer", (), {
            name: handler(getattr(servicer, name)) for name in method_names
        })()
        register(adapter, self.server)

    def start(self, address):
        async def start():
            port = self.server.add_insecure_port(address)
            if not port:
                raise RuntimeError(f"failed to bind {address}")
            await self.server.start()
            return port
        return self.loop.run_until_complete(start())

    def request_shutdown(self):
        if not self._closed:
            self.loop.call_soon_threadsafe(self.shutdown.set)

    def wait_for_termination(self):
        self.loop.run_until_complete(self.shutdown.wait())
        if self._fatal is not None:
            raise self._fatal

    def stop(self, grace_s=0):
        if self._closed:
            return
        self._closed = True
        try:
            self.loop.run_until_complete(self.server.stop(grace_s))
            self.loop.run_until_complete(self.loop.shutdown_asyncgens())
        finally:
            self.loop.close()
