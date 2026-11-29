from __future__ import annotations

import grpc
from mm_infer.grpc.generated import control_plane_pb2 as cpb
from mm_infer.grpc.generated import control_plane_pb2_grpc as cpb_grpc

from .service import ResolveRouteResponse


class GrpcControlPlaneClient:
    def __init__(self, target: str, *, timeout_s: float = 5.0) -> None:
        self.target = target
        self.timeout_s = timeout_s
        self.channel = grpc.insecure_channel(target)
        self.stub = cpb_grpc.ControlPlaneStub(self.channel)

    def __enter__(self) -> GrpcControlPlaneClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def resolve_route(self, model_name: str) -> ResolveRouteResponse:
        response = self.stub.ResolveRoute(
            cpb.ResolveRouteRequest(model_name=model_name),
            timeout=self.timeout_s,
        )
        return ResolveRouteResponse(
            ok=response.ok,
            route_type=response.route_type,
            model_name=response.model_name,
            service_id=response.service_id,
            endpoint=response.endpoint,
            error_code=response.error_code,
            model_version=response.model_version,
            context_limit=response.context_limit,
            tokenizer_id=response.tokenizer_id,
            capabilities=tuple(response.capabilities),
            health_status=response.health_status,
            model_path=response.model_path,
            main_model=response.main_model,
            diff_base_model=response.diff_base_model,
            domain_model=response.domain_model,
            routable=response.routable,
            route_block_reason=response.route_block_reason,
        )

    def register_domain(
        self,
        *,
        protocol_version: int,
        service_id: str,
        model_name: str,
        endpoint: str,
        health_service: str,
        model_path: str,
        model_version: str = "",
        context_limit: int = 0,
        tokenizer_id: str = "",
        capabilities: list[str] | None = None,
        model_type: str = "",
        architecture: str = "",
        main_model: str = "",
        diff_base_model: str = "",
        domain_model: str = "",
        routable: bool | None = None,
        route_block_reason: str = "",
    ) -> dict[str, object]:
        route_state = "" if routable is None else ("routable" if routable else "inactive")
        response = self.stub.RegisterDomain(
            cpb.RegisterDomainRequest(
                protocol_version=protocol_version,
                service_id=service_id,
                model_name=model_name,
                model_version=model_version,
                endpoint=endpoint,
                context_limit=context_limit,
                tokenizer_id=tokenizer_id,
                capabilities=capabilities or [],
                health_service=health_service,
                model_path=model_path,
                model_type=model_type,
                architecture=architecture,
                main_model=main_model,
                diff_base_model=diff_base_model,
                domain_model=domain_model,
                route_state=route_state,
                route_block_reason=route_block_reason,
            ),
            timeout=self.timeout_s,
        )
        return {
            "accepted": response.accepted,
            "service_id": response.service_id,
            "model_name": response.model_name,
            "error_code": response.error_code,
            "error_message": response.error_message,
        }

    def start_request(self, request_id: str, model_name: str) -> dict[str, object]:
        response = self.stub.StartRequest(
            cpb.StartRequestRequest(
                request_id=request_id,
                model_name=model_name,
            ),
            timeout=self.timeout_s,
        )
        return {
            "accepted": response.accepted,
            "request_id": response.request_id,
            "route_type": response.route_type,
            "service_id": response.service_id,
            "error_code": response.error_code,
        }

    def finish_request(self, request_id: str) -> dict[str, object]:
        response = self.stub.FinishRequest(
            cpb.FinishRequestRequest(request_id=request_id),
            timeout=self.timeout_s,
        )
        return {
            "ok": response.ok,
            "request_id": response.request_id,
        }

    def mark_domain_unavailable(self, service_id: str, reason: str) -> dict[str, object]:
        response = self.stub.MarkDomainUnavailable(
            cpb.MarkDomainUnavailableRequest(
                service_id=service_id,
                reason=reason,
            ),
            timeout=self.timeout_s,
        )
        return {"ok": response.ok}

    def registry_snapshot(self) -> dict[str, object]:
        response = self.stub.RegistrySnapshot(
            cpb.RegistrySnapshotRequest(),
            timeout=self.timeout_s,
        )
        return {
            "generic_model_alias": response.generic_model_alias,
            "records": [
                {
                    "service_id": record.service_id,
                    "model_name": record.model_name,
                    "endpoint": record.endpoint,
                    "context_limit": record.context_limit,
                    "tokenizer_id": record.tokenizer_id,
                    "capabilities": list(record.capabilities),
                    "health_service": record.health_service,
                    "model_path": record.model_path,
                    "status": record.status,
                    "model_version": record.model_version,
                    "model_type": record.model_type,
                    "architecture": record.architecture,
                    "main_model": record.main_model,
                    "diff_base_model": record.diff_base_model,
                    "domain_model": record.domain_model,
                    "route_type": record.route_type,
                    "routable": record.routable,
                    "route_block_reason": record.route_block_reason,
                }
                for record in response.records
            ],
        }

    def aborted_snapshot(self) -> list[dict[str, object]]:
        response = self.stub.AbortedSnapshot(
            cpb.AbortedSnapshotRequest(),
            timeout=self.timeout_s,
        )
        return [
            {
                "request_id": item.request_id,
                "model_name": item.model_name,
                "service_id": item.service_id,
                "reason": item.reason,
            }
            for item in response.aborted
        ]

    def close(self) -> None:
        self.channel.close()
