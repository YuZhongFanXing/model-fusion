from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import Literal

from mm_infer.protocol.phase2_contract import PHASE2_REQUIRED_CAPABILITIES

from .errors import ControlPlaneErrorCode, resolve_model_error


RouteType = Literal["main", "domain_collaboration"]
DomainStatus = Literal["healthy", "unavailable"]


@dataclass(frozen=True)
class DomainRecord:
    service_id: str
    model_name: str
    model_path: str
    endpoint: str
    health_service: str
    status: DomainStatus = "healthy"
    model_version: str = ""
    context_limit: int = 0
    tokenizer_id: str = ""
    capabilities: tuple[str, ...] = ()
    model_type: str = ""
    architecture: str = ""
    main_model: str = ""
    diff_base_model: str = ""
    domain_model: str = ""
    route_type: RouteType = "domain_collaboration"
    routable: bool = True
    route_block_reason: str = ""


@dataclass(frozen=True)
class ResolveRouteResult:
    ok: bool
    route_type: RouteType | None
    service_id: str
    model_name: str
    model_path: str
    endpoint: str
    error_code: ControlPlaneErrorCode | None = None
    model_version: str = ""
    context_limit: int = 0
    tokenizer_id: str = ""
    capabilities: tuple[str, ...] = ()
    health_status: str = ""
    main_model: str = ""
    diff_base_model: str = ""
    domain_model: str = ""
    routable: bool = True
    route_block_reason: str = ""


@dataclass(frozen=True)
class RegisterDomainResult:
    accepted: bool
    service_id: str
    model_name: str
    error_code: str = ""
    error_message: str = ""


@dataclass(frozen=True)
class StartRequestResult:
    accepted: bool
    request_id: str
    route_type: str
    service_id: str
    error_code: str = ""


@dataclass(frozen=True)
class InFlightRequest:
    request_id: str
    model_name: str
    route_type: str
    service_id: str = ""


@dataclass(frozen=True)
class AbortedRequest:
    request_id: str
    model_name: str
    service_id: str
    reason: str


class DomainRegistry:
    def __init__(self, *, generic_model_alias: str) -> None:
        self.generic_model_alias = generic_model_alias
        self._lock = threading.Lock()
        self._records_by_service_id: dict[str, DomainRecord] = {}
        self._round_robin_cursor_by_model: dict[str, int] = {}
        self._in_flight_by_request_id: dict[str, InFlightRequest] = {}
        self._aborted_requests: list[AbortedRequest] = []
        self._max_aborted_requests = 10000

    def upsert(self, record: DomainRecord) -> None:
        with self._lock:
            self._records_by_service_id[record.service_id] = record

    def register_domain(
        self,
        *,
        protocol_version: int,
        expected_protocol_version: int,
        service_id: str,
        model_name: str,
        endpoint: str,
        health_service: str,
        model_path: str,
        model_version: str = "",
        context_limit: int = 0,
        tokenizer_id: str = "",
        capabilities: list[str] | tuple[str, ...] = (),
        model_type: str = "",
        architecture: str = "",
        main_model: str = "",
        diff_base_model: str = "",
        domain_model: str = "",
        routable: bool | None = None,
        route_block_reason: str = "",
    ) -> RegisterDomainResult:
        if protocol_version != expected_protocol_version:
            return RegisterDomainResult(
                accepted=False,
                service_id=service_id,
                model_name=model_name,
                error_code="ProtocolVersionMismatch",
                error_message=f"expected {expected_protocol_version}",
            )
        if expected_protocol_version != 3:
            raise ValueError("only protocol v3 registration is supported")
        missing_capabilities = sorted(
            PHASE2_REQUIRED_CAPABILITIES - set(capabilities)
        )
        if context_limit <= 0 or not tokenizer_id or missing_capabilities:
            details: list[str] = []
            if context_limit <= 0:
                details.append("context_limit")
            if not tokenizer_id:
                details.append("tokenizer_id")
            if missing_capabilities:
                details.append("capabilities=" + ",".join(missing_capabilities))
            return RegisterDomainResult(
                accepted=False,
                service_id=service_id,
                model_name=model_name,
                error_code="MissingProtocolV3Capability",
                error_message="missing or invalid: " + ";".join(details),
            )
        missing = [
            name
            for name, value in (
                ("service_id", service_id),
                ("model_name", model_name),
                ("endpoint", endpoint),
                ("health_service", health_service),
                ("model_path", model_path),
            )
            if not value
        ]
        if missing:
            return RegisterDomainResult(
                accepted=False,
                service_id=service_id,
                model_name=model_name,
                error_code="InvalidRegistration",
                error_message="missing fields: " + ",".join(missing),
            )

        existing = self._records_by_service_id.get(service_id)
        # A service_id re-registering at a DIFFERENT endpoint is a hijack
        # (silent route steal + shared-key poisoning of MarkDomainUnavailable),
        # not a refresh.  Ported from the phase-3 line's guard.
        if existing is not None and existing.endpoint and endpoint and \
                existing.endpoint != endpoint:
            return RegisterDomainResult(
                accepted=False,
                service_id=service_id,
                model_name=model_name,
                error_code="ServiceIdEndpointConflict",
                error_message=(
                    "service_id already registered at "
                    f"{existing.endpoint}; refusing to move it to {endpoint}"
                ),
            )
        mismatch = _registration_declaration_mismatch(
            existing,
            model_name=model_name,
            context_limit=context_limit,
            tokenizer_id=tokenizer_id,
            capabilities=capabilities,
            main_model=main_model,
            diff_base_model=diff_base_model,
            domain_model=domain_model or model_name,
        )
        if mismatch:
            return RegisterDomainResult(
                accepted=False,
                service_id=service_id,
                model_name=model_name,
                error_code="RegistrationDeclarationMismatch",
                error_message=mismatch,
            )
        if routable is None:
            resolved_routable = existing.routable if existing is not None else True
        else:
            resolved_routable = routable
        resolved_block_reason = route_block_reason
        if not resolved_routable and not resolved_block_reason:
            resolved_block_reason = (
                existing.route_block_reason
                if existing is not None
                else "domain_not_active"
            )

        self.upsert(
            DomainRecord(
                service_id=service_id,
                model_name=model_name,
                model_path=model_path,
                endpoint=endpoint,
                health_service=health_service,
                status="healthy",
                model_version=model_version,
                context_limit=context_limit,
                tokenizer_id=tokenizer_id,
                capabilities=tuple(capabilities),
                model_type=model_type,
                architecture=architecture,
                main_model=main_model,
                diff_base_model=diff_base_model,
                domain_model=domain_model or model_name,
                routable=resolved_routable,
                route_block_reason=resolved_block_reason,
            )
        )
        return RegisterDomainResult(
            accepted=True,
            service_id=service_id,
            model_name=model_name,
        )

    def mark_unavailable(self, service_id: str, reason: str = "DomainUnavailable") -> None:
        with self._lock:
            record = self._records_by_service_id.get(service_id)
            if record is None:
                return
            if record.status != "unavailable":
                self._records_by_service_id[service_id] = replace(record, status="unavailable")
            survivors: dict[str, InFlightRequest] = {}
            for request_id, request in self._in_flight_by_request_id.items():
                if request.service_id == service_id:
                    if len(self._aborted_requests) >= self._max_aborted_requests:
                        self._aborted_requests.pop(0)
                    self._aborted_requests.append(
                        AbortedRequest(
                            request_id=request.request_id,
                            model_name=request.model_name,
                            service_id=request.service_id,
                            reason=reason,
                        )
                    )
                else:
                    survivors[request_id] = request
            self._in_flight_by_request_id = survivors

    def set_status(self, service_id: str, status: DomainStatus) -> None:
        with self._lock:
            record = self._records_by_service_id.get(service_id)
            if record is None:
                return
            self._records_by_service_id[service_id] = replace(record, status=status)

    def records(self) -> list[DomainRecord]:
        with self._lock:
            return sorted(self._records_by_service_id.values(), key=lambda item: item.service_id)

    def keep_only(self, service_ids: set[str]) -> None:
        with self._lock:
            self._records_by_service_id = {
                service_id: record
                for service_id, record in self._records_by_service_id.items()
                if service_id in service_ids
            }

    def resolve_route(self, model_name: str) -> ResolveRouteResult:
        if model_name == self.generic_model_alias:
            return ResolveRouteResult(
                ok=True,
                route_type="main",
                service_id="",
                model_name=model_name,
                model_path="",
                endpoint="",
                health_status="healthy",
            )

        with self._lock:
            all_records = sorted(
                self._records_by_service_id.values(), key=lambda item: item.service_id
            )
            candidates = [
                record for record in all_records if record.model_name == model_name
            ]
            if not candidates:
                return _error_result(model_name=model_name, known_model=False, healthy=False)

            healthy_candidates = [record for record in candidates if record.status == "healthy"]
            if not healthy_candidates:
                return _error_result(model_name=model_name, known_model=True, healthy=False)

            routable_candidates = [record for record in healthy_candidates if record.routable]
            if not routable_candidates:
                return _error_result(
                    model_name=model_name,
                    known_model=True,
                    healthy=True,
                    routable=False,
                    route_block_reason=healthy_candidates[0].route_block_reason,
                )

            selected = self._choose_round_robin(model_name, routable_candidates)
        return ResolveRouteResult(
            ok=True,
            route_type="domain_collaboration",
            service_id=selected.service_id,
            model_name=selected.model_name,
            model_path=selected.model_path,
            endpoint=selected.endpoint,
            model_version=selected.model_version,
            context_limit=selected.context_limit,
            tokenizer_id=selected.tokenizer_id,
            capabilities=selected.capabilities,
            health_status=selected.status,
            main_model=selected.main_model,
            diff_base_model=selected.diff_base_model,
            domain_model=selected.domain_model,
            routable=selected.routable,
            route_block_reason=selected.route_block_reason,
        )

    def start_request(self, *, request_id: str, model_name: str) -> StartRequestResult:
        with self._lock:
            all_records = sorted(
                self._records_by_service_id.values(), key=lambda item: item.service_id
            )
            candidates = [
                record for record in all_records if record.model_name == model_name
            ]
            if not candidates:
                return StartRequestResult(
                    accepted=False,
                    request_id=request_id,
                    route_type="",
                    service_id="",
                    error_code="ModelNotFound",
                )
            healthy_candidates = [record for record in candidates if record.status == "healthy"]
            if not healthy_candidates:
                return StartRequestResult(
                    accepted=False,
                    request_id=request_id,
                    route_type="",
                    service_id="",
                    error_code="ModelUnavailable",
                )
            routable_candidates = [record for record in healthy_candidates if record.routable]
            if not routable_candidates:
                return StartRequestResult(
                    accepted=False,
                    request_id=request_id,
                    route_type="",
                    service_id="",
                    error_code="DomainNotActive",
                )
            selected = self._choose_round_robin(model_name, routable_candidates)
            self._in_flight_by_request_id[request_id] = InFlightRequest(
                request_id=request_id,
                model_name=model_name,
                route_type="domain_collaboration",
                service_id=selected.service_id,
            )
        return StartRequestResult(
            accepted=True,
            request_id=request_id,
            route_type="domain_collaboration",
            service_id=selected.service_id,
        )

    def finish_request(self, *, request_id: str) -> bool:
        with self._lock:
            self._in_flight_by_request_id.pop(request_id, None)
        return True

    def in_flight_requests(self) -> list[InFlightRequest]:
        with self._lock:
            return sorted(
                self._in_flight_by_request_id.values(),
                key=lambda item: item.request_id,
            )

    def aborted_requests(self) -> list[AbortedRequest]:
        with self._lock:
            return list(self._aborted_requests)

    def _choose_round_robin(
        self,
        model_name: str,
        candidates: list[DomainRecord],
    ) -> DomainRecord:
        index = self._round_robin_cursor_by_model.get(model_name, 0) % len(candidates)
        selected = candidates[index]
        self._round_robin_cursor_by_model[model_name] = index + 1
        return selected


def _registration_declaration_mismatch(
    existing: DomainRecord | None,
    *,
    model_name: str,
    context_limit: int,
    tokenizer_id: str,
    capabilities: list[str] | tuple[str, ...],
    main_model: str,
    diff_base_model: str,
    domain_model: str,
) -> str:
    if existing is None:
        return ""
    mismatches: list[str] = []
    for name, declared, registered in (
        ("model_name", existing.model_name, model_name),
        ("context_limit", existing.context_limit, context_limit),
        ("tokenizer_id", existing.tokenizer_id, tokenizer_id),
        ("main_model", existing.main_model, main_model),
        ("diff_base_model", existing.diff_base_model, diff_base_model),
        ("domain_model", existing.domain_model, domain_model),
    ):
        if declared not in {"", 0} and declared != registered:
            mismatches.append(name)
    missing_capabilities = sorted(set(existing.capabilities) - set(capabilities))
    if missing_capabilities:
        mismatches.append("capabilities=" + ",".join(missing_capabilities))
    return "static declaration conflict: " + ", ".join(mismatches) if mismatches else ""


def _error_result(
    *,
    model_name: str,
    known_model: bool,
    healthy: bool,
    routable: bool = True,
    route_block_reason: str = "",
) -> ResolveRouteResult:
    if known_model and healthy and not routable:
        error_code: ControlPlaneErrorCode = "DomainNotActive"
    else:
        error_code = resolve_model_error(known_model=known_model, healthy=healthy)
    return ResolveRouteResult(
        ok=False,
        route_type=None,
        service_id="",
        model_name=model_name,
        model_path="",
        endpoint="",
        error_code=error_code,
        routable=routable,
        route_block_reason=route_block_reason,
    )
