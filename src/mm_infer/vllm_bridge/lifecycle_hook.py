from __future__ import annotations

from mm_infer.observability import latency_trace as latency

import os
import threading
from typing import Any

from mm_infer.config.schema import PromptViewConfig, SubQueryConfig
from mm_infer.control_plane import GrpcControlPlaneClient
from mm_infer.domain import DomainRuntime
from mm_infer.grpc import GrpcDomainDataPlaneClient
from mm_infer.main import MainRequestLifecycleManager, should_route_to_domain
from mm_infer.observability import write_important_log, write_trace_event
from mm_infer.protocol import (
    PHASE2_REQUIRED_CAPABILITIES,
    SUBQUERY_ROLLOVER_CAPABILITY,
)
from mm_infer.utils.env import read_int_list_env


_GLOBAL_MANAGER: MainRequestLifecycleManager | None = None
_GLOBAL_CONTROL_PLANE_CLIENT: GrpcControlPlaneClient | None = None
_MANAGER_LOCK = threading.Lock()
_CP_CLIENT_LOCK = threading.Lock()


def open_from_vllm(*, request: object, vllm_config: object) -> None:
    request_id = str(getattr(request, "request_id"))
    prompt_token_ids = getattr(request, "prompt_token_ids", None)
    from mm_infer.observability.visualization_events import emit_observation

    from mm_infer.observability.run_log import event
    event("engine_received", engine_id=request_id, response_id=getattr(request, "external_req_id", None))
    emit_observation("request_identity", request_id=request_id,
                     response_id=getattr(request, "external_req_id", None),
                     main_prompt_token_count=len(prompt_token_ids) if prompt_token_ids is not None else None)
    if not should_route_to_domain(
        request_id=request_id,
        prompt_token_ids=list(prompt_token_ids) if prompt_token_ids is not None else None,
        request_ids=_read_str_list_env("MM_INFER_PHASE1_DOMAIN_ROUTE_REQUEST_IDS")
        or _read_singleton_str_env("MM_INFER_PHASE1_DOMAIN_ROUTE_REQUEST_ID")
        or _read_singleton_str_env("MM_INFER_PHASE1_FAKE_DIFF_REQUEST_ID"),
        prompt_prefix_token_ids=read_int_list_env(
            "MM_INFER_PHASE1_DOMAIN_ROUTE_PROMPT_PREFIX_TOKEN_IDS"
        ),
    ):
        write_trace_event(
            "lifecycle_route_skipped",
            request_id=request_id,
            reason="domain_route_guard",
        )
        write_important_log(
            "lifecycle_route_skipped",
            request_id=request_id,
            reason="domain_route_guard",
        )
        return

    control_plane_client = _control_plane_client_from_env()
    resolved_route = None
    if control_plane_client is not None:
        route_model_name = _control_plane_model_name(vllm_config)
        route = control_plane_client.resolve_route(route_model_name)
        if not route.ok or not _is_domain_route(route.route_type):
            write_trace_event(
                "lifecycle_open",
                request_id=request_id,
                accepted=False,
                error_code=route.error_code or "DomainUnavailable",
            )
            write_important_log(
                "error",
                request_id=request_id,
                error_code=route.error_code or "DomainUnavailable",
                error="domain route was not resolved",
            )
            raise RuntimeError(
                "domain route was not resolved: "
                f"{route.error_code or 'DomainUnavailable'}"
            )
        if os.getenv("MM_INFER_PHASE1_NATIVE_ROUTE_ALL") == "1":
            # Native Phase3 explicitly supports a Qwen3.5 Main tokenizer
            # with a Qwen3 Base/Domain route.  The static ControlPlane
            # tokenizer label belongs to the Domain pair, so the legacy
            # Main==route identity check is invalid here; keep the protocol
            # and capability checks while Phase3 performs conversion.
            _validate_phase2_route(
                route,
                protocol_version=int(
                    os.getenv("MM_INFER_PHASE1_PROTOCOL_VERSION", "3")
                ),
                tokenizer_id=str(getattr(route, "tokenizer_id", "")),
                subquery_enabled=(
                    os.getenv("MM_INFER_PHASE2_SUBQUERY_ENABLED") == "1"
                ),
            )
        else:
            _validate_phase2_route(
                route,
                protocol_version=int(
                    os.getenv("MM_INFER_PHASE1_PROTOCOL_VERSION", "3")
                ),
                tokenizer_id=_tokenizer_id(vllm_config),
                subquery_enabled=(
                    os.getenv("MM_INFER_PHASE2_SUBQUERY_ENABLED") == "1"
                ),
            )
        resolved_route = route
        started = control_plane_client.start_request(
            request_id=request_id,
            model_name=route_model_name,
        )
        if not bool(started.get("accepted")):
            write_trace_event(
                "lifecycle_open",
                request_id=request_id,
                accepted=False,
                error_code=str(started.get("error_code") or "DomainUnavailable"),
            )
            write_important_log(
                "error",
                request_id=request_id,
                error_code=str(started.get("error_code") or "DomainUnavailable"),
                error="control plane did not accept request start",
            )
            raise RuntimeError(
                "control plane did not accept request start: "
                f"{started.get('error_code') or 'DomainUnavailable'}"
            )

    manager = _manager_from_env(
        vllm_config=vllm_config,
        resolved_route=resolved_route,
    )
    event = manager.open_from_engine_request(
        request=request,
        model_name=_model_name(vllm_config),
        tokenizer_id=_tokenizer_id(vllm_config),
    )
    prompt_view_trace_record = getattr(event, "prompt_view_trace_record", None)
    if prompt_view_trace_record is not None:
        prompt_view_fields = dict(prompt_view_trace_record)
        prompt_view_event = str(prompt_view_fields.pop("event"))
        write_trace_event(
            prompt_view_event,
            request_id=event.request_id,
            **prompt_view_fields,
        )
    write_trace_event(
        "lifecycle_open",
        request_id=event.request_id,
        accepted=event.accepted,
        error_code=event.error_code,
    )
    write_important_log(
        "lifecycle_open",
        request_id=event.request_id,
        accepted=str(event.accepted).lower(),
        error_code=event.error_code,
    )
    if not event.accepted:
        write_important_log(
            "error",
            request_id=event.request_id,
            error_code=event.error_code or "DomainUnavailable",
            error=event.error_message,
        )
        raise RuntimeError(
            "domain lifecycle open failed: "
            f"{event.error_code or 'DomainUnavailable'} {event.error_message}"
        )


def abort_from_vllm(*, request_ids: list[str], error_code: str, error_message: str) -> None:
    from mm_infer.main.async_diff import cleanup_async_request
    from mm_infer.vllm_bridge.dispatch_hook import cleanup_coordinated_request

    manager = current_main_request_lifecycle_manager()
    control_plane_client = _control_plane_client_from_env()
    if manager is None:
        return
    for request_id in request_ids:
        cleanup_async_request(request_id)
        cleanup_coordinated_request(request_id)
        if manager.session_for(request_id) is None:
            if manager.is_main_only(request_id):
                manager.abort_request(
                    request_id,
                    error_code=error_code,
                    error_message=error_message,
                )
                if control_plane_client is not None:
                    control_plane_client.finish_request(request_id)
                continue
            terminal_action = manager.terminal_action_for(request_id)
            native_cleanup = getattr(manager, 'native_inactive_abort', None)
            if callable(native_cleanup):
                native_cleanup(request_id)
            write_trace_event(
                "lifecycle_abort_skipped",
                request_id=request_id,
                reason=(
                    f"already_{terminal_action}"
                    if terminal_action is not None
                    else "no_domain_session"
                ),
            )
            write_important_log(
                "lifecycle_abort_skipped",
                request_id=request_id,
                reason=(
                    f"already_{terminal_action}"
                    if terminal_action is not None
                    else "no_domain_session"
                ),
            )
            continue
        event = manager.abort_request(
            request_id,
            error_code=error_code,
            error_message=error_message,
        )
        if control_plane_client is not None and error_code == "DomainUnavailable":
            control_plane_client.mark_domain_unavailable(
                service_id=manager.domain_id,
                reason=error_code,
            )
        write_trace_event(
            "lifecycle_abort",
            request_id=event.request_id,
            accepted=event.accepted,
            error_code=event.error_code,
        )
        write_important_log(
            "lifecycle_abort",
            request_id=event.request_id,
            accepted=str(event.accepted).lower(),
            error_code=event.error_code or error_code,
            error=error_message,
        )


def finish_from_vllm(*, engine_core_outputs: object) -> None:
    try:
        return _finish_from_vllm(engine_core_outputs=engine_core_outputs)
    except BaseException:
        latency.mark("main.finish.error")
        latency.flush()
        raise
    finally:
        if (getattr(engine_core_outputs, "finished_requests", None)
                or any(getattr(output, "finished", False)
                       for output in (getattr(engine_core_outputs, "outputs", None) or []))):
            latency.mark("main.finish.end")
            latency.flush()


def _finish_from_vllm(*, engine_core_outputs: object) -> None:
    from mm_infer.main.async_diff import cleanup_async_request
    from mm_infer.vllm_bridge.dispatch_hook import (
        cleanup_coordinated_request,
        require_legacy_terminal_commit,
        take_precommitted_terminal,
        take_terminal_commit,
        wait_for_pending_dispatch,
    )

    manager = current_main_request_lifecycle_manager()
    control_plane_client = _control_plane_client_from_env()
    if manager is None:
        return
    request_ids: set[str] = set()
    finished_requests = getattr(engine_core_outputs, "finished_requests", None)
    if finished_requests:
        request_ids.update(finished_requests)
    for output in getattr(engine_core_outputs, "outputs", []) or []:
        if getattr(output, "finished", False):
            request_ids.add(getattr(output, "request_id"))
    for request_id in request_ids:
        if manager.session_for(request_id) is None:
            if manager.is_main_only(request_id):
                cleanup_async_request(request_id)
                cleanup_coordinated_request(request_id)
                manager.finish_request(request_id)
                if control_plane_client is not None:
                    control_plane_client.finish_request(request_id)
                continue
            terminal_action = manager.terminal_action_for(request_id)
            write_trace_event(
                "lifecycle_finish_skipped",
                request_id=request_id,
                reason=(
                    f"already_{terminal_action}"
                    if terminal_action is not None
                    else "no_domain_session"
                ),
            )
            write_important_log(
                "lifecycle_finish_skipped",
                request_id=request_id,
                reason=(
                    f"already_{terminal_action}"
                    if terminal_action is not None
                    else "no_domain_session"
                ),
            )
            continue
        session = manager.session_for(request_id)
        require_legacy_terminal_commit(request_id)
        terminal_commit = take_terminal_commit(request_id)
        try:
            precommitted_state = take_precommitted_terminal(request_id)
        except (RuntimeError, TimeoutError) as exc:
            abort_from_vllm(
                request_ids=[request_id],
                error_code="CommitFailed",
                error_message=str(exc),
            )
            raise
        if session is None:
            abort_from_vllm(
                request_ids=[request_id],
                error_code="CommitMissing",
                error_message="finished request has no Domain session",
            )
            continue
        if terminal_commit is None and precommitted_state != "finished":
            try:
                wait_for_pending_dispatch(request_id)
            except (RuntimeError, TimeoutError) as exc:
                abort_from_vllm(
                    request_ids=[request_id],
                    error_code="CommitFailed",
                    error_message=str(exc),
                )
                raise
        if precommitted_state == "finished":
            commit_result = None
        elif precommitted_state == "committed" or terminal_commit is None:
            commit_result = session.finish_without_commit(finish_reason="finished")
        else:
            commit_result = session.finish_with_commit(
                terminal_commit,
                finish_reason="finished",
            )
        if commit_result is not None and commit_result.error_code is not None:
            if (os.getenv("MM_INFER_PHASE1_NATIVE_ROUTE_ALL") == "1"
                    and commit_result.error_code == "IdempotencyConflict"):
                # Native EngineCore can replay a terminal callback after the
                # in-process DomainRuntime has already recorded the canonical
                # commit.  The runtime has validated the committed payload;
                # treat this duplicate terminal acknowledgement as success.
                cleanup_async_request(request_id)
                cleanup_coordinated_request(request_id)
                event = manager.finish_request(request_id)
                write_trace_event(
                    "lifecycle_finish",
                    request_id=event.request_id,
                    accepted=event.accepted,
                    error_code="",
                    native_terminal_retry=True,
                )
                continue
            abort_from_vllm(
                request_ids=[request_id],
                error_code=commit_result.error_code,
                error_message=commit_result.error_message,
            )
            raise RuntimeError(
                f"final Domain commit failed for {request_id}: "
                f"{commit_result.error_code}: {commit_result.error_message}"
            )
        cleanup_async_request(request_id)
        cleanup_coordinated_request(request_id)
        event = manager.finish_request(request_id)
        if control_plane_client is not None:
            control_plane_client.finish_request(request_id)
        write_trace_event(
            "lifecycle_finish",
            request_id=event.request_id,
            accepted=event.accepted,
            error_code=event.error_code,
        )
        write_important_log(
            "lifecycle_finish",
            request_id=event.request_id,
            accepted=str(event.accepted).lower(),
            error_code=event.error_code,
        )


def current_main_request_lifecycle_manager() -> MainRequestLifecycleManager | None:
    return _GLOBAL_MANAGER


def _manager_from_env(
    *,
    vllm_config: object | None,
    resolved_route: object | None = None,
) -> MainRequestLifecycleManager:
    global _GLOBAL_MANAGER
    if _GLOBAL_MANAGER is not None:
        return _GLOBAL_MANAGER
    with _MANAGER_LOCK:
        if _GLOBAL_MANAGER is not None:
            return _GLOBAL_MANAGER
        domain_id = os.getenv("MM_INFER_PHASE1_DOMAIN_ID", "domain-a")
        tokenizer_id = _tokenizer_id(vllm_config)
        domain_client = _domain_client_from_env(
            domain_id=domain_id,
            tokenizer_id=tokenizer_id,
            resolved_route=resolved_route,
        )
        protocol_version = int(os.getenv("MM_INFER_PHASE1_PROTOCOL_VERSION", "3"))
        prompt_view_config = PromptViewConfig(
                enabled=True,
                policy=os.getenv("MM_INFER_PHASE2_PROMPT_VIEW_POLICY", "head_tail_v1"),
                policy_version=int(
                    os.getenv("MM_INFER_PHASE2_PROMPT_VIEW_POLICY_VERSION", "1")
                ),
                head_tokens=int(
                    os.getenv("MM_INFER_PHASE2_PROMPT_VIEW_HEAD_TOKENS", "1024")
                ),
                generation_reserve_cap=int(
                    os.getenv("MM_INFER_PHASE2_GENERATION_RESERVE_CAP", "2048")
                ),
                safety_margin_tokens=int(
                    os.getenv("MM_INFER_PHASE2_SAFETY_MARGIN_TOKENS", "32")
                ),
                omission_marker=os.getenv(
                    "MM_INFER_PHASE2_OMISSION_MARKER", "\n[...context omitted...]\n"
                ),
                overflow_behavior=os.getenv(
                    "MM_INFER_PHASE2_OVERFLOW_BEHAVIOR", "strict_error"
                ),
        )
        subquery_config = SubQueryConfig(
            enabled=os.getenv("MM_INFER_PHASE2_SUBQUERY_ENABLED") == "1",
            window_tokens=int(
                os.getenv("MM_INFER_PHASE2_SUBQUERY_WINDOW_TOKENS", "0")
            ),
            min_recent_generated_tokens=int(
                os.getenv("MM_INFER_PHASE2_SUBQUERY_MIN_RECENT_TOKENS", "1")
            ),
            rollover_margin_tokens=int(
                os.getenv(
                    "MM_INFER_PHASE2_SUBQUERY_ROLLOVER_MARGIN_TOKENS", "0"
                )
            ),
            hard_next_token_guard=int(
                os.getenv("MM_INFER_PHASE2_SUBQUERY_HARD_GUARD", "1")
            ),
            max_subqueries=int(
                os.getenv("MM_INFER_PHASE2_SUBQUERY_MAX_COUNT", "1")
            ),
            rpc_retry_attempts=int(
                os.getenv(
                    "MM_INFER_PHASE2_SUBQUERY_RPC_RETRY_ATTEMPTS", "2"
                )
            ),
        )
        domain_context_limit = int(
            getattr(resolved_route, "context_limit", 0)
            or os.getenv("MM_INFER_PHASE2_DOMAIN_CONTEXT_LIMIT", "0")
        )
        omission_marker_token_ids = tuple(
            read_int_list_env("MM_INFER_PHASE2_OMISSION_MARKER_TOKEN_IDS")
        )
        _GLOBAL_MANAGER = MainRequestLifecycleManager(
            domain_client=domain_client,
            domain_id=domain_id,
            block_size=int(os.getenv("MM_INFER_PHASE1_BLOCK_SIZE", "4")),
            prefix_cache_enabled=os.getenv("MM_INFER_PHASE1_PREFIX_CACHE_ENABLED") == "1",
            num_local_cached_tokens=int(
                os.getenv("MM_INFER_PHASE1_NUM_LOCAL_CACHED_TOKENS", "0")
            ),
            protocol_version=protocol_version,
            domain_context_limit=domain_context_limit,
            prompt_view_config=prompt_view_config,
            omission_marker_token_ids=omission_marker_token_ids,
            subquery_config=subquery_config,
        )
    return _GLOBAL_MANAGER


def _domain_client_from_env(
    *,
    domain_id: str,
    tokenizer_id: str,
    resolved_route: object | None = None,
) -> Any:
    if resolved_route is not None and getattr(resolved_route, "endpoint", ""):
        timeout_ms = float(os.getenv("MM_INFER_PHASE1_DOMAIN_RPC_TIMEOUT_MS", "1000"))
        return GrpcDomainDataPlaneClient(
            getattr(resolved_route, "endpoint"), timeout_s=timeout_ms / 1000.0
        )
    control_plane_client = _control_plane_client_from_env()
    if control_plane_client is not None:
        route = control_plane_client.resolve_route(_control_plane_model_name(None))
        if route.ok and _is_domain_route(route.route_type) and route.endpoint:
            timeout_ms = float(os.getenv("MM_INFER_PHASE1_DOMAIN_RPC_TIMEOUT_MS", "1000"))
            return GrpcDomainDataPlaneClient(route.endpoint, timeout_s=timeout_ms / 1000.0)

    grpc_target = os.getenv("MM_INFER_PHASE1_DOMAIN_DATA_PLANE_TARGET")
    if grpc_target:
        timeout_ms = float(os.getenv("MM_INFER_PHASE1_DOMAIN_RPC_TIMEOUT_MS", "1000"))
        return GrpcDomainDataPlaneClient(grpc_target, timeout_s=timeout_ms / 1000.0)

    return DomainRuntime(
        domain_id=domain_id,
        tokenizer_id=tokenizer_id,
        block_size=int(os.getenv("MM_INFER_PHASE1_BLOCK_SIZE", "4")),
        max_model_len=int(os.getenv("MM_INFER_PHASE1_MAX_MODEL_LEN", "8192")),
        protocol_version=int(os.getenv("MM_INFER_PHASE1_PROTOCOL_VERSION", "3")),
    )


def _validate_phase2_route(
    route: object,
    *,
    protocol_version: int,
    tokenizer_id: str,
    subquery_enabled: bool = False,
) -> None:
    context_limit = int(getattr(route, "context_limit", 0))
    route_tokenizer_id = str(getattr(route, "tokenizer_id", ""))
    capabilities = set(getattr(route, "capabilities", ()))
    required_capabilities = PHASE2_REQUIRED_CAPABILITIES
    if subquery_enabled:
        required_capabilities |= {SUBQUERY_ROLLOVER_CAPABILITY}
    missing = sorted(required_capabilities - capabilities)
    if context_limit <= 0:
        raise RuntimeError("protocol v3 route is missing Domain context_limit")
    if route_tokenizer_id != tokenizer_id:
        raise RuntimeError(
            "protocol v3 route tokenizer_id does not match Main tokenizer_id"
        )
    if missing:
        raise RuntimeError(
            "protocol v3 route is missing capabilities: " + ", ".join(missing)
        )


def _read_str_list_env(name: str) -> list[str]:
    value = os.getenv(name, "").strip()
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _is_domain_route(route_type: str | None) -> bool:
    return route_type in {"domain", "domain_collaboration"}


def _read_singleton_str_env(name: str) -> list[str]:
    value = os.getenv(name, "").strip()
    return [value] if value else []


def _model_name(vllm_config: object | None) -> str:
    env_model_name = os.getenv("MM_INFER_PHASE1_MODEL_NAME")
    if env_model_name:
        return env_model_name
    model_config = getattr(vllm_config, "model_config", None)
    served_model_name = getattr(model_config, "served_model_name", None)
    if isinstance(served_model_name, list):
        return str(served_model_name[0])
    if served_model_name:
        return str(served_model_name)
    model = getattr(model_config, "model", None)
    return str(model or "unknown-model")


def _control_plane_model_name(vllm_config: object | None) -> str:
    env_model_name = os.getenv("MM_INFER_CONTROL_PLANE_MODEL_NAME", "").strip()
    if env_model_name:
        return env_model_name
    return _model_name(vllm_config)


def _control_plane_client_from_env() -> GrpcControlPlaneClient | None:
    global _GLOBAL_CONTROL_PLANE_CLIENT
    target = os.getenv("MM_INFER_CONTROL_PLANE_TARGET", "").strip()
    if not target:
        return None
    if _GLOBAL_CONTROL_PLANE_CLIENT is not None and _GLOBAL_CONTROL_PLANE_CLIENT.target == target:
        return _GLOBAL_CONTROL_PLANE_CLIENT
    with _CP_CLIENT_LOCK:
        if _GLOBAL_CONTROL_PLANE_CLIENT is not None and _GLOBAL_CONTROL_PLANE_CLIENT.target == target:
            return _GLOBAL_CONTROL_PLANE_CLIENT
        if _GLOBAL_CONTROL_PLANE_CLIENT is not None:
            _GLOBAL_CONTROL_PLANE_CLIENT.close()
        _GLOBAL_CONTROL_PLANE_CLIENT = GrpcControlPlaneClient(target, timeout_s=5.0)
    return _GLOBAL_CONTROL_PLANE_CLIENT


def _tokenizer_id(vllm_config: object | None) -> str:
    env_tokenizer_id = os.getenv("MM_INFER_PHASE1_TOKENIZER_ID")
    if env_tokenizer_id:
        return env_tokenizer_id
    model_config = getattr(vllm_config, "model_config", None)
    tokenizer = getattr(model_config, "tokenizer", None)
    return str(tokenizer or "unknown-tokenizer")
