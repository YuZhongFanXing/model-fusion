from __future__ import annotations

from dataclasses import dataclass

from mm_infer.grpc.generated import control_plane_pb2 as cpb
from mm_infer.grpc.generated import control_plane_pb2_grpc as cpb_grpc

from .registry import DomainRegistry


@dataclass(frozen=True)
class ResolveRouteResponse:
    ok: bool
    route_type: str
    model_name: str
    service_id: str
    endpoint: str
    error_code: str
    model_version: str = ""
    context_limit: int = 0
    tokenizer_id: str = ""
    capabilities: tuple[str, ...] = ()
    health_status: str = ""
    model_path: str = ""
    main_model: str = ""
    diff_base_model: str = ""
    domain_model: str = ""
    routable: bool = True
    route_block_reason: str = ""


class ControlPlaneServicer(cpb_grpc.ControlPlaneServicer):
    def __init__(
        self,
        *,
        registry: DomainRegistry,
        expected_protocol_version: int = 3,
    ) -> None:
        self.registry = registry
        self.expected_protocol_version = expected_protocol_version

    def RegisterDomain(self, request, context):
        result = self.registry.register_domain(
            protocol_version=int(request.protocol_version),
            expected_protocol_version=self.expected_protocol_version,
            service_id=request.service_id,
            model_name=request.model_name,
            endpoint=request.endpoint,
            health_service=request.health_service,
            model_path=request.model_path,
            model_version=request.model_version,
            context_limit=int(request.context_limit),
            tokenizer_id=request.tokenizer_id,
            capabilities=list(request.capabilities),
            model_type=request.model_type,
            architecture=request.architecture,
            main_model=request.main_model,
            diff_base_model=request.diff_base_model,
            domain_model=request.domain_model,
            routable=(
                True
                if request.route_state == "routable"
                else False
                if request.route_state == "inactive"
                else None
            ),
            route_block_reason=request.route_block_reason,
        )
        return cpb.RegisterDomainResponse(
            accepted=result.accepted,
            service_id=result.service_id,
            model_name=result.model_name,
            error_code=result.error_code,
            error_message=result.error_message,
        )

    def ResolveRoute(self, request, context):
        result = self.registry.resolve_route(request.model_name)
        return cpb.ResolveRouteResponse(
            ok=result.ok,
            route_type=result.route_type or "",
            model_name=result.model_name,
            service_id=result.service_id,
            endpoint=result.endpoint,
            model_version=result.model_version,
            context_limit=result.context_limit,
            tokenizer_id=result.tokenizer_id,
            capabilities=list(result.capabilities),
            model_path=result.model_path,
            error_code=result.error_code or "",
            health_status=(
                result.health_status
                if result.ok and result.route_type in {"domain", "domain_collaboration"}
                else ("healthy" if result.ok and result.route_type in {"generic", "main"} else "")
            ),
            main_model=result.main_model,
            diff_base_model=result.diff_base_model,
            domain_model=result.domain_model,
            routable=result.routable,
            route_block_reason=result.route_block_reason,
        )

    def StartRequest(self, request, context):
        result = self.registry.start_request(
            request_id=request.request_id,
            model_name=request.model_name,
        )
        return cpb.StartRequestResponse(
            accepted=result.accepted,
            request_id=result.request_id,
            route_type=result.route_type,
            service_id=result.service_id,
            error_code=result.error_code,
        )

    def FinishRequest(self, request, context):
        ok = self.registry.finish_request(request_id=request.request_id)
        return cpb.FinishRequestResponse(
            ok=ok,
            request_id=request.request_id,
        )

    def MarkDomainUnavailable(self, request, context):
        self.registry.mark_unavailable(
            request.service_id,
            request.reason or "DomainUnavailable",
        )
        return cpb.MarkDomainUnavailableResponse(ok=True)

    def RegistrySnapshot(self, request, context):
        return cpb.RegistrySnapshotResponse(
            generic_model_alias=self.registry.generic_model_alias,
            records=[
                cpb.DomainRecord(
                    service_id=record.service_id,
                    model_name=record.model_name,
                    model_version=record.model_version,
                    endpoint=record.endpoint,
                    context_limit=record.context_limit,
                    tokenizer_id=record.tokenizer_id,
                    capabilities=list(record.capabilities),
                    health_service=record.health_service,
                    model_path=record.model_path,
                    status=record.status,
                    model_type=record.model_type,
                    architecture=record.architecture,
                    main_model=record.main_model,
                    diff_base_model=record.diff_base_model,
                    domain_model=record.domain_model,
                    route_type=record.route_type,
                    routable=record.routable,
                    route_block_reason=record.route_block_reason,
                )
                for record in self.registry.records()
            ],
        )

    def AbortedSnapshot(self, request, context):
        return cpb.AbortedSnapshotResponse(
            aborted=[
                cpb.AbortedRequest(
                    request_id=item.request_id,
                    model_name=item.model_name,
                    service_id=item.service_id,
                    reason=item.reason,
                )
                for item in self.registry.aborted_requests()
            ]
        )
