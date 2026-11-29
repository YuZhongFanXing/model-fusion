from __future__ import annotations

from mm_infer.grpc.main_thread_server import MainThreadServer
from mm_infer.grpc.generated import control_plane_pb2_grpc as cpb_grpc

from .registry import DomainRegistry
from .service import ControlPlaneServicer


class RunningControlPlaneServer:
    def __init__(
        self,
        *,
        registry: DomainRegistry,
        host: str = "127.0.0.1",
        port: int = 0,
        max_workers: int = 8,
        expected_protocol_version: int = 3,
    ) -> None:
        self.registry = registry
        self.host = host
        self.port = port
        self._owner = MainThreadServer(
            cpb_grpc.add_ControlPlaneServicer_to_server,
            ControlPlaneServicer(registry=registry,
                                 expected_protocol_version=expected_protocol_version),
            ("RegisterDomain", "ResolveRoute", "StartRequest", "FinishRequest",
             "MarkDomainUnavailable", "RegistrySnapshot", "AbortedSnapshot"),
        )
        self.server = self._owner.server

    @property
    def target(self) -> str:
        return f"{self.host}:{self.port}"

    def start(self) -> None:
        try:
            bound_port = self._owner.start(f"{self.host}:{self.port}")
        except RuntimeError as exc:
            self._owner.stop()
            raise ControlPlaneBindError(str(exc)) from exc
        if bound_port == 0:
            raise ControlPlaneBindError(f"failed to bind {self.host}:{self.port}")
        self.port = bound_port

    def request_shutdown(self) -> None:
        self._owner.request_shutdown()

    def wait_for_termination(self) -> None:
        self._owner.wait_for_termination()

    def stop(self) -> None:
        self._owner.stop()


class ControlPlaneBindError(RuntimeError):
    pass
