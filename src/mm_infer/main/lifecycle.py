from __future__ import annotations

import threading
from dataclasses import dataclass

from mm_infer.config.schema import PromptViewConfig, SubQueryConfig
from mm_infer.main.prompt_view import (
    build_prompt_view,
    prompt_view_build_to_trace_record,
)
from mm_infer.main.session import MainDataPlaneSession
from mm_infer.observability import export_request_performance


@dataclass(frozen=True)
class MainRequestOpenInfo:
    request_id: str
    model_name: str
    prompt_token_ids: list[int]
    tokenizer_id: str
    cache_salt: str | None = None
    max_completion_tokens: int | None = None


@dataclass(frozen=True)
class MainRequestLifecycleEvent:
    request_id: str
    action: str
    accepted: bool
    error_code: str = ""
    error_message: str = ""
    prompt_view_trace_record: dict[str, object] | None = None


class MainRequestLifecycleManager:
    def __init__(
        self,
        *,
        domain_client: object,
        domain_id: str,
        block_size: int,
        prefix_cache_enabled: bool = False,
        num_local_cached_tokens: int = 0,
        protocol_version: int = 3,
        domain_context_limit: int = 0,
        prompt_view_config: PromptViewConfig | None = None,
        omission_marker_token_ids: tuple[int, ...] = (),
        subquery_config: SubQueryConfig | None = None,
    ) -> None:
        self.domain_client = domain_client
        self.domain_id = domain_id
        self.block_size = block_size
        self.prefix_cache_enabled = prefix_cache_enabled
        self.num_local_cached_tokens = num_local_cached_tokens
        self.protocol_version = protocol_version
        self.domain_context_limit = domain_context_limit
        self.prompt_view_config = prompt_view_config
        self.omission_marker_token_ids = omission_marker_token_ids
        self.subquery_config = subquery_config or SubQueryConfig()
        if protocol_version != 3:
            raise ValueError("only data-plane protocol v3 is supported")
        if (
            prompt_view_config is None or domain_context_limit <= 0
        ):
            raise ValueError("protocol v3 requires PromptView config and context limit")
        self._lock = threading.Lock()
        self.sessions: dict[str, MainDataPlaneSession] = {}
        self.events: list[MainRequestLifecycleEvent] = []
        self.terminal_actions: dict[str, str] = {}
        self.main_only_requests: set[str] = set()

    def open_request(self, info: MainRequestOpenInfo) -> MainRequestLifecycleEvent:
        session_max_completion_tokens = info.max_completion_tokens
        assert self.prompt_view_config is not None
        max_completion_tokens = (
            info.max_completion_tokens
            if info.max_completion_tokens is not None
            else self.prompt_view_config.generation_reserve_cap
        )
        session_max_completion_tokens = max_completion_tokens
        view_completion_tokens = (
            min(max_completion_tokens, self.subquery_config.window_tokens)
            if self.subquery_config.enabled
            else max_completion_tokens
        )
        build_result = build_prompt_view(
            info.prompt_token_ids,
            tokenizer_id=info.tokenizer_id,
            omission_marker_token_ids=self.omission_marker_token_ids,
            domain_context_limit=self.domain_context_limit,
            max_completion_tokens=view_completion_tokens,
            config=self.prompt_view_config,
            min_recent_generated_tokens=(
                self.subquery_config.min_recent_generated_tokens
                if self.subquery_config.enabled
                else 1
            ),
            hard_next_token_guard=(
                self.subquery_config.hard_next_token_guard
                if self.subquery_config.enabled
                else 0
            ),
        )
        prompt_view_trace_record = prompt_view_build_to_trace_record(build_result)
        if not build_result.collaboration_enabled:
            event = MainRequestLifecycleEvent(
                request_id=info.request_id,
                action=build_result.decision,
                accepted=build_result.decision == "main_only_fallback",
                error_code=build_result.error_code,
                error_message=build_result.error_message,
                prompt_view_trace_record=prompt_view_trace_record,
            )
            with self._lock:
                if event.accepted:
                    self.main_only_requests.add(info.request_id)
                    self.terminal_actions.pop(info.request_id, None)
                self.events.append(event)
            return event
        domain_prompt_view = build_result.view
        session = MainDataPlaneSession(
            domain_client=self.domain_client,
            domain_id=self.domain_id,
            tokenizer_id=info.tokenizer_id,
            model_name=info.model_name,
            prompt_token_ids=info.prompt_token_ids,
            block_size=self.block_size,
            prefix_cache_enabled=self.prefix_cache_enabled,
            num_local_cached_tokens=self.num_local_cached_tokens,
            protocol_version=self.protocol_version,
            cache_salt=info.cache_salt,
            max_completion_tokens=session_max_completion_tokens,
            domain_prompt_view=domain_prompt_view,
            prompt_view_config=self.prompt_view_config,
            subquery_config=self.subquery_config,
            omission_marker_token_ids=self.omission_marker_token_ids,
        )
        try:
            response = session.open_request(request_id=info.request_id)
        except (ConnectionError, TimeoutError, OSError) as exc:
            event = MainRequestLifecycleEvent(
                request_id=info.request_id,
                action="open",
                accepted=False,
                error_code="DomainUnavailable",
                error_message=f"domain is unavailable: {exc}",
                prompt_view_trace_record=prompt_view_trace_record,
            )
            with self._lock:
                self.events.append(event)
            return event
        except ValueError as exc:
            event = MainRequestLifecycleEvent(
                request_id=info.request_id,
                action="open",
                accepted=False,
                error_code="PayloadMismatch",
                error_message=str(exc),
                prompt_view_trace_record=prompt_view_trace_record,
            )
            with self._lock:
                self.events.append(event)
            return event
        event = MainRequestLifecycleEvent(
            request_id=info.request_id,
            action="open",
            accepted=response.accepted,
            error_code=response.error_code,
            error_message=response.error_message,
            prompt_view_trace_record=prompt_view_trace_record,
        )
        with self._lock:
            if response.accepted:
                self.main_only_requests.discard(info.request_id)
                self.terminal_actions.pop(info.request_id, None)
                self.sessions[info.request_id] = session
            self.events.append(event)
        return event

    def open_from_engine_request(
        self,
        *,
        request: object,
        model_name: str,
        tokenizer_id: str,
    ) -> MainRequestLifecycleEvent:
        prompt_token_ids = getattr(request, "prompt_token_ids", None)
        if prompt_token_ids is None:
            event = MainRequestLifecycleEvent(
                request_id=getattr(request, "request_id"),
                action="open",
                accepted=False,
                error_code="PayloadMismatch",
                error_message="prompt_token_ids are required for a Domain route",
            )
            with self._lock:
                self.events.append(event)
            return event
        return self.open_request(
            MainRequestOpenInfo(
                request_id=getattr(request, "request_id"),
                model_name=model_name,
                prompt_token_ids=list(prompt_token_ids),
                tokenizer_id=tokenizer_id,
                cache_salt=getattr(request, "cache_salt", None),
                max_completion_tokens=getattr(
                    getattr(request, "sampling_params", None),
                    "max_tokens",
                    None,
                ),
            )
        )

    def finish_request(self, request_id: str) -> MainRequestLifecycleEvent:
        with self._lock:
            removed = self.sessions.pop(request_id, None)
            was_main_only = request_id in self.main_only_requests
            self.main_only_requests.discard(request_id)
            if removed is not None or was_main_only:
                self.terminal_actions[request_id] = "finish"
            event = MainRequestLifecycleEvent(
                request_id=request_id,
                action="finish",
                accepted=removed is not None or was_main_only,
                error_code="" if removed is not None or was_main_only else "PayloadMismatch",
                error_message=(
                    "" if removed is not None or was_main_only else "unknown request session"
                ),
            )
            self.events.append(event)
        if removed is not None:
            export_request_performance(request_id, role="main")
        return event

    def abort_request(
        self,
        request_id: str,
        *,
        error_code: str,
        error_message: str,
    ) -> MainRequestLifecycleEvent:
        with self._lock:
            session = self.sessions.get(request_id)
            was_main_only = request_id in self.main_only_requests
        if was_main_only:
            with self._lock:
                self.main_only_requests.discard(request_id)
                self.terminal_actions[request_id] = "abort"
                event = MainRequestLifecycleEvent(
                    request_id=request_id,
                    action="abort",
                    accepted=True,
                )
                self.events.append(event)
            export_request_performance(request_id, role="main")
            return event
        rollover_cleanup_completed = False
        terminal = None
        if session is not None:
            if session.subquery_state == "rollover_failed_cleaned":
                rollover_cleanup_completed = True
            elif session.subquery_state == "client_error":
                rollover_cleanup_completed = session.cleanup_failed_rollover(
                    error_message
                )
            else:
                terminal = session.finish_without_commit(
                    finish_reason=f"{error_code}: {error_message}".strip()
                )
        with self._lock:
            removed = self.sessions.pop(request_id, None)
            if removed is not None:
                self.terminal_actions[request_id] = "abort"
            event = MainRequestLifecycleEvent(
                request_id=request_id,
                action="abort",
                accepted=(
                    rollover_cleanup_completed
                    or (terminal is not None and terminal.completed)
                ),
                error_code=(
                    ""
                    if rollover_cleanup_completed
                    or (terminal is not None and terminal.completed)
                    else "DomainAbortFailed"
                ),
                error_message=(
                    ""
                    if rollover_cleanup_completed
                    or (terminal is not None and terminal.completed)
                    else (
                        terminal.error_message
                        if terminal is not None
                        else "unknown request session"
                    )
                ),
            )
            self.events.append(event)
        if removed is not None:
            export_request_performance(request_id, role="main")
        return event

    def session_for(self, request_id: str) -> MainDataPlaneSession | None:
        with self._lock:
            return self.sessions.get(request_id)

    def terminal_action_for(self, request_id: str) -> str | None:
        with self._lock:
            return self.terminal_actions.get(request_id)

    def is_main_only(self, request_id: str) -> bool:
        with self._lock:
            return request_id in self.main_only_requests

    def drain_events(self) -> list[MainRequestLifecycleEvent]:
        with self._lock:
            events = list(self.events)
            self.events.clear()
        return events

    def drain_terminal_actions(self) -> dict[str, str]:
        with self._lock:
            actions = dict(self.terminal_actions)
            self.terminal_actions.clear()
        return actions
