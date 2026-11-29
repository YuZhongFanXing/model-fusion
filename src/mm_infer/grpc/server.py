from __future__ import annotations

from mm_infer.grpc.main_thread_server import MainThreadServer
from mm_infer.grpc.generated import domain_data_plane_pb2_grpc as dpb_grpc

from mm_infer.domain import DomainRuntime
from mm_infer.grpc.servicer import DomainDataPlaneServicer


class RunningDomainDataPlaneServer:
    def __init__(
        self,
        *,
        runtime: object | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        bind_address: str | None = None,
        target: str | None = None,
        max_workers: int = 8,
    ) -> None:
        self.host = host
        self.port = port
        self.bind_address = bind_address
        self._target = target
        self.runtime = runtime or DomainRuntime(
            domain_id="domain-a",
            tokenizer_id="qwen-tokenizer",
        )
        self._owner = MainThreadServer(
            dpb_grpc.add_DomainDataPlaneServicer_to_server,
            DomainDataPlaneServicer(self.runtime),
            ("OpenRequest", "AdvanceBatch", "AbortRequest"),
        )
        self.server = self._owner.server

    @property
    def target(self) -> str:
        if self._target is not None:
            return self._target
        return f"{self.host}:{self.port}"

    def start(self) -> None:
        address = self.bind_address or f"{self.host}:{self.port}"
        try:
            bound_port = self._owner.start(address)
        except RuntimeError as exc:
            self._owner.stop()
            raise DomainDataPlaneBindError(str(exc)) from exc
        if bound_port == 0:
            raise DomainDataPlaneBindError(f"failed to bind {address}")
        if self.bind_address is None:
            self.port = bound_port

    def request_shutdown(self) -> None:
        self._owner.request_shutdown()

    def wait_for_termination(self) -> None:
        self._owner.wait_for_termination()

    def stop(self, grace_s: float = 5.0) -> None:
        try:
            self._owner.stop(grace_s)
        finally:
            close_fn = getattr(self.runtime, "close", None)
            if callable(close_fn):
                close_fn()


class DomainDataPlaneBindError(RuntimeError):
    pass
