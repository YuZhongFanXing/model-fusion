from __future__ import annotations

from mm_infer.observability import latency_trace as latency

from .rpc_operation import RpcOperation, run_synchronously

import threading
import time
from dataclasses import dataclass

from mm_infer.config.schema import PromptViewConfig, SubQueryConfig
from mm_infer.main.canonical_ledger import CanonicalLedger
from mm_infer.main.commit import MainTokenCommitEvent
from mm_infer.main.dispatch import MainDispatchRegistry
from mm_infer.main.prompt_view import build_prompt_view
from mm_infer.protocol import (
    AdvanceBatchMessage,
    AdvanceEntryMessage,
    AbortRequestMessage,
    CanonicalIdentity,
    DomainStepResultMessage,
    EnginePhase,
    EngineProgress,
    MainToDomainStepMessage,
    OpenRequestMessage,
    OpenRequestResponseMessage,
    PrefixCacheReport,
    PromptView,
    PromptViewIdentity,
    RequestTarget,
    SparseDiff,
    SubQueryHandoff,
    TargetPhase,
    VerificationDiffBundle,
    cache_report_to_trace_record,
    validate_prompt_view_ack,
)


@dataclass(frozen=True)
class MainDataPlaneStepResult:
    error_code: str | None
    error_message: str
    domain_result: DomainStepResultMessage | None
    sparse_diff: SparseDiff | None = None
    verification_bundle: VerificationDiffBundle | None = None
    main_cache_report: dict[str, object] | None = None
    domain_cache_report: dict[str, object] | None = None


@dataclass(frozen=True)
class MainDataPlaneCommitResult:
    error_code: str | None
    error_message: str
    completed: bool


@dataclass(frozen=True)
class MainDataPlaneBatchItem:
    session: MainDataPlaneSession
    request_id: str
    step_id: int
    dispatch_id: int
    tokens_to_advance: int
    is_generate_step: bool
    previous_event: MainTokenCommitEvent | None = None
    finish_reason: str = ""
    proposal_token_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class SubQueryRolloverRecord:
    previous_view_id: str
    next_view_id: str
    canonical_index: int
    source_output_hash: str


class MainDataPlaneSession:
    def __init__(
        self,
        *,
        domain_client: object,
        domain_id: str,
        tokenizer_id: str,
        model_name: str,
        prompt_token_ids: list[int],
        block_size: int,
        prefix_cache_enabled: bool = False,
        num_local_cached_tokens: int = 0,
        num_external_cached_tokens: int = 0,
        diff_timeout_ms: float = 1000.0,
        commit_timeout_ms: float = 1000.0,
        protocol_version: int = 3,
        main_service_id: str = "main",
        dispatch_registry: MainDispatchRegistry | None = None,
        cache_salt: str | None = None,
        max_completion_tokens: int | None = None,
        domain_prompt_view: PromptView | None = None,
        prompt_view_config: PromptViewConfig | None = None,
        subquery_config: SubQueryConfig | None = None,
        omission_marker_token_ids: tuple[int, ...] = (),
    ) -> None:
        self.domain_client = domain_client
        self.domain_id = domain_id
        self.tokenizer_id = tokenizer_id
        self.model_name = model_name
        self.prompt_token_ids = list(prompt_token_ids)
        self.block_size = block_size
        self.prefix_cache_enabled = prefix_cache_enabled
        self.num_local_cached_tokens = num_local_cached_tokens
        self.num_external_cached_tokens = num_external_cached_tokens
        self.diff_timeout_ms = diff_timeout_ms
        self.commit_timeout_ms = commit_timeout_ms
        self.protocol_version = protocol_version
        self.main_service_id = main_service_id
        self.dispatch_registry = dispatch_registry or MainDispatchRegistry()
        self.cache_salt = cache_salt
        self.max_completion_tokens = max_completion_tokens
        self.domain_prompt_view = domain_prompt_view
        self.prompt_view_config = prompt_view_config
        self.subquery_config = subquery_config or SubQueryConfig()
        self.omission_marker_token_ids = tuple(omission_marker_token_ids)
        if protocol_version != 3:
            raise ValueError("only data-plane protocol v3 is supported")
        if domain_prompt_view is None:
            raise ValueError("protocol v3 requires a Domain PromptView")
        self.main_prompt_identity = self._source_prompt_hash()
        self.canonical_ledger = CanonicalLedger()
        self.canonical_index = domain_prompt_view.descriptor.canonical_start_index
        self.base_progress: EngineProgress | None = None
        self.domain_progress: EngineProgress | None = None
        self.current_target: RequestTarget | None = None
        self._next_target_epoch = 1
        self._target_by_dispatch: dict[tuple[int, int], RequestTarget] = {}
        self._commit_count_by_dispatch: dict[tuple[int, int], int] = {}
        self._async_key_by_dispatch: dict[tuple[int, int], object] = {}
        self.request_id: str | None = None
        self.num_tokens_advanced = 0
        self._next_step_id = 1
        self._cached_prompt_hash: str | None = None
        self._latest_dispatch_id = 0
        self._completion_tokens_committed = 0
        self.subquery_state = "active"
        self.rollover_records: list[SubQueryRolloverRecord] = []
        self._lock = threading.Lock()

    def update_main_cache_observation(
        self,
        *,
        prefix_cache_enabled: bool | None = None,
        num_local_cached_tokens: int | None = None,
        num_external_cached_tokens: int | None = None,
    ) -> None:
        with self._lock:
            if prefix_cache_enabled is not None:
                self.prefix_cache_enabled = prefix_cache_enabled
            if num_local_cached_tokens is not None:
                self.num_local_cached_tokens = num_local_cached_tokens
            if num_external_cached_tokens is not None:
                self.num_external_cached_tokens = num_external_cached_tokens
            cached_prompt_tokens = min(
                len(self.prompt_token_ids),
                self.num_local_cached_tokens + self.num_external_cached_tokens,
            )
            self.num_tokens_advanced = max(
                self.num_tokens_advanced,
                cached_prompt_tokens,
            )

    def open_request(self, *, request_id: str) -> OpenRequestResponseMessage:
        with self._lock:
            self.request_id = request_id
        assert self.domain_prompt_view is not None
        return self._open_prompt_view(self.domain_prompt_view)

    def _open_prompt_view(self, prompt_view: PromptView) -> OpenRequestResponseMessage:
        return run_synchronously(self._open_prompt_view_transaction(prompt_view))

    def _open_prompt_view_transaction(self, prompt_view):
        request_id = self.request_id or ""
        report = self._main_cache_report(request_id)
        descriptor = prompt_view.descriptor
        request = OpenRequestMessage(
            protocol_version=3,
            request_id=request_id,
            domain_id=self.domain_id,
            model_name=self.model_name,
            prompt_token_ids=list(prompt_view.domain_prompt_token_ids),
            tokenizer_id=self.tokenizer_id,
            prompt_hash=descriptor.source_prompt_hash,
            cache_salt=report.cache_salt or "",
            prompt_view=descriptor,
        )
        attempts = (
            self.subquery_config.rpc_retry_attempts
            if descriptor.subquery_id > 0 and self.subquery_config.enabled
            else 1
        )
        last_error: Exception | None = None
        for _attempt in range(attempts):
            try:
                response = yield RpcOperation(self.domain_client, "open_request", request)
                validate_prompt_view_ack(request, response)
                return response
            except (ConnectionError, TimeoutError, OSError) as exc:
                last_error = exc
        assert last_error is not None
        raise last_error

    @latency.boundary("main.session", lambda self, **kw: {k: kw[k] for k in ("request_id", "step_id", "dispatch_id") if k in kw})
    def run_step(
        self,
        *,
        request_id: str,
        step_id: int,
        tokens_to_advance: int,
        is_generate_step: bool,
        register_sparse_diff: bool = True,
        proposal_token_ids: tuple[int, ...] = (),
        dispatch_id: int = 0,
        previous_event: MainTokenCommitEvent | None = None,
    ) -> MainDataPlaneStepResult:
        if is_generate_step and self.subquery_config.enabled and self.needs_subquery_rollover(
            previous_event=previous_event, verification_width=len(proposal_token_ids) + 1
        ):
            # Native synchronous dispatch must use the same commit/handoff/open
            # transaction as the batched route when its configured view ends.
            from .batch import advance_domain_batch
            return advance_domain_batch([MainDataPlaneBatchItem(
                session=self, request_id=request_id, step_id=step_id,
                dispatch_id=dispatch_id, tokens_to_advance=tokens_to_advance,
                is_generate_step=is_generate_step, previous_event=previous_event,
                proposal_token_ids=proposal_token_ids,
            )])[request_id]
        entry, report = self.build_advance_entry(
            request_id=request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            batch_index=0,
            tokens_to_advance=tokens_to_advance,
            is_generate_step=is_generate_step,
            previous_event=previous_event,
            proposal_token_ids=proposal_token_ids,
        )
        try:
            batch_result = self.domain_client.advance_batch(
                AdvanceBatchMessage(
                    protocol_version=3,
                    domain_id=self.domain_id,
                    batch_id=step_id,
                    entries=[entry],
                )
            )
        except (ConnectionError, TimeoutError, OSError) as exc:
            return MainDataPlaneStepResult(
                error_code="DomainUnavailable",
                error_message=f"domain is unavailable: {exc}",
                domain_result=None,
                main_cache_report=cache_report_to_trace_record(report),
            )
        if batch_result.error_code or len(batch_result.step_results) != 1:
            return MainDataPlaneStepResult(
                error_code=batch_result.error_code or "DiffTimeout",
                error_message=batch_result.error_message or "missing Domain result",
                domain_result=None,
                main_cache_report=cache_report_to_trace_record(report),
            )
        latency.mark("main.result.validate.start")
        accepted = self.accept_advance_result(
            result=batch_result.step_results[0],
            main_report=report,
            tokens_to_advance=tokens_to_advance,
            is_generate_step=is_generate_step,
            expected_request_id=request_id,
            expected_step_id=step_id,
            expected_dispatch_id=dispatch_id,
        )
        latency.mark("main.result.validate.end")
        if accepted.error_code is None and previous_event is not None:
            self.record_committed_tokens(previous_event)
        latency.mark("main.ledger.end")
        return accepted

    def build_advance_entry(
        self,
        *,
        request_id: str,
        step_id: int,
        dispatch_id: int,
        batch_index: int,
        tokens_to_advance: int,
        is_generate_step: bool,
        previous_event: MainTokenCommitEvent | None,
        proposal_token_ids: tuple[int, ...] = (),
    ) -> tuple[AdvanceEntryMessage, PrefixCacheReport]:
        return self._build_v3_advance_entry(
            request_id=request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            batch_index=batch_index,
            tokens_to_advance=tokens_to_advance,
            is_generate_step=is_generate_step,
            previous_event=previous_event,
            proposal_token_ids=proposal_token_ids,
        )

    def accept_advance_result(
        self,
        *,
        result: DomainStepResultMessage,
        main_report: PrefixCacheReport,
        tokens_to_advance: int,
        is_generate_step: bool,
        expected_request_id: str,
        expected_step_id: int,
        expected_dispatch_id: int,
    ) -> MainDataPlaneStepResult:
        received_key = (result.request_id, result.step_id, result.dispatch_id)
        expected_key = (
            expected_request_id,
            expected_step_id,
            expected_dispatch_id,
        )
        if received_key != expected_key:
            return MainDataPlaneStepResult(
                error_code="PayloadMismatch",
                error_message=(
                    f"Domain result key mismatch: expected={expected_key} "
                    f"received={received_key}"
                ),
                domain_result=result,
                main_cache_report=cache_report_to_trace_record(main_report),
            )
        return self._accept_v3_advance_result(
            result=result,
            main_report=main_report,
            tokens_to_advance=tokens_to_advance,
            is_generate_step=is_generate_step,
            expected_key=(expected_step_id, expected_dispatch_id),
        )

    def finish_with_commit(
        self,
        event: MainTokenCommitEvent,
        *,
        finish_reason: str = "",
    ) -> MainDataPlaneCommitResult:
        return self._v3_commit_only(
            event=event,
            finished=True,
            finish_reason=finish_reason,
        )

    def commit_without_next(
        self,
        event: MainTokenCommitEvent,
    ) -> MainDataPlaneCommitResult:
        return self._v3_commit_only(event=event, finished=False)

    def commit_reaches_completion_limit(self, event: MainTokenCommitEvent) -> bool:
        with self._lock:
            maximum = self.max_completion_tokens
            committed = self._completion_tokens_committed
        return maximum is not None and committed + len(event.token_ids) >= maximum

    def record_committed_tokens(self, event: MainTokenCommitEvent) -> None:
        with self._lock:
            appended = self.canonical_ledger.append(event)
            if not appended.duplicate:
                self._completion_tokens_committed += len(event.token_ids)
                from mm_infer.observability.visualization_events import emit_observation

                descriptor = self.domain_prompt_view.descriptor if self.domain_prompt_view else None
                emit_observation("canonical_commit", request_id=self.request_id,
                    step_id=event.step_id, dispatch_id=event.dispatch_id,
                    view_id=descriptor.view_id if descriptor else None,
                    subquery_id=descriptor.subquery_id if descriptor else None,
                    canonical_index=appended.canonical_index_before,
                    canonical_end_index=appended.canonical_index_after,
                    final_token_count=len(event.token_ids))

    @property
    def canonical_output_token_ids(self) -> tuple[int, ...]:
        with self._lock:
            return self.canonical_ledger.token_ids

    @property
    def canonical_output_hash(self) -> str:
        with self._lock:
            return self.canonical_ledger.output_hash

    def needs_subquery_rollover(
        self,
        *,
        previous_event: MainTokenCommitEvent | None,
        verification_width: int = 1,
    ) -> bool:
        config = self.subquery_config
        if not config.enabled:
            return False
        if verification_width <= 0:
            raise ValueError("verification_width must be positive")
        assert self.domain_prompt_view is not None
        descriptor = self.domain_prompt_view.descriptor
        projected_global = self.canonical_index + (
            len(previous_event.token_ids) if previous_event is not None else 0
        )
        local_generated = projected_global - descriptor.canonical_start_index
        if local_generated < 0:
            raise RuntimeError("global canonical index regressed behind PromptView")
        window_exhausted = (
            local_generated + verification_width > descriptor.output_reserve
        )
        physical_limit = (
            descriptor.domain_context_limit - descriptor.hard_next_token_guard
        )
        physical_exhausted = (
            descriptor.domain_token_count
            + local_generated
            + verification_width
            + config.rollover_margin_tokens
            > physical_limit
        )
        return window_exhausted or physical_exhausted

    def build_commit_entry(
        self,
        event: MainTokenCommitEvent | None,
        *,
        finished: bool,
        finish_reason: str = "",
    ) -> AdvanceEntryMessage:
        request_id = event.request_id if event is not None else (self.request_id or "")
        return AdvanceEntryMessage(
            request_id=request_id,
            previous_step_id=int(event.step_id or 0) if event is not None else 0,
            previous_dispatch_id=(
                int(event.dispatch_id or 0) if event is not None else 0
            ),
            committed_token_ids=(list(event.token_ids) if event is not None else []),
            finished=finished,
            finish_reason=finish_reason,
            cancel_dispatch_id=self._latest_dispatch_id,
            canonical=self._canonical(self.canonical_index),
        )

    def accept_commit_success(
        self,
        event: MainTokenCommitEvent | None,
        *,
        finished: bool,
        rollover: bool = False,
    ) -> None:
        token_count = len(event.token_ids) if event is not None else 0
        with self._lock:
            self.canonical_index += token_count
            self.base_progress = None
            self.domain_progress = None
            self.current_target = None
            self._target_by_dispatch.clear()
            self._commit_count_by_dispatch.clear()
            if rollover:
                self.subquery_state = "opening_new_view"
            elif finished:
                self.subquery_state = "terminal"
        if event is not None:
            self.record_committed_tokens(event)
        if self.canonical_index != self.canonical_ledger.canonical_index:
            raise RuntimeError("Domain commit and Main canonical ledger diverged")

    def open_next_subquery(self) -> SubQueryRolloverRecord:
        return run_synchronously(self.open_next_subquery_transaction())

    def open_next_subquery_transaction(self):
        started = time.perf_counter()
        config = self.subquery_config
        if not config.enabled or self.prompt_view_config is None:
            raise RuntimeError("SubQuery rollover is not configured")
        assert self.domain_prompt_view is not None
        previous = self.domain_prompt_view
        next_subquery_id = previous.descriptor.subquery_id + 1
        if next_subquery_id >= config.max_subqueries:
            self.subquery_state = "client_error"
            raise RuntimeError("SubQueryLimitExceeded: max_subqueries reached")
        remaining = (
            self.max_completion_tokens - self.canonical_index
            if self.max_completion_tokens is not None
            else config.window_tokens
        )
        if remaining <= 0:
            self.subquery_state = "client_error"
            raise RuntimeError("SubQuery rollover has no completion budget remaining")
        output_tokens = self.canonical_ledger.token_ids
        source_tokens = tuple(self.prompt_token_ids) + output_tokens
        build_result = build_prompt_view(
            source_tokens,
            tokenizer_id=self.tokenizer_id,
            omission_marker_token_ids=self.omission_marker_token_ids,
            domain_context_limit=previous.descriptor.domain_context_limit,
            max_completion_tokens=min(remaining, config.window_tokens),
            config=self.prompt_view_config,
            subquery_id=next_subquery_id,
            revision=previous.descriptor.revision,
            canonical_start_index=self.canonical_index,
            parent_view_id=previous.descriptor.view_id,
            source_output_token_ids=output_tokens,
            min_recent_generated_tokens=config.min_recent_generated_tokens,
            hard_next_token_guard=config.hard_next_token_guard,
        )
        if not build_result.collaboration_enabled or build_result.view is None:
            self.subquery_state = "client_error"
            raise RuntimeError(
                f"{build_result.error_code}: {build_result.error_message}".strip()
            )
        next_descriptor = build_result.view.descriptor
        SubQueryHandoff(
            previous_view=PromptViewIdentity(
                request_id=self.request_id or "",
                subquery_id=previous.descriptor.subquery_id,
                revision=previous.descriptor.revision,
                view_id=previous.descriptor.view_id,
            ),
            next_view=PromptViewIdentity(
                request_id=self.request_id or "",
                subquery_id=next_descriptor.subquery_id,
                revision=next_descriptor.revision,
                view_id=next_descriptor.view_id,
            ),
            canonical_index=self.canonical_index,
            source_output_token_count=next_descriptor.source_output_token_count,
            source_output_hash=next_descriptor.source_output_hash,
        )
        response = yield from self._open_prompt_view_transaction(build_result.view)
        if not response.accepted:
            self.subquery_state = "client_error"
            raise RuntimeError(
                f"{response.error_code}: {response.error_message}".strip()
            )
        self.domain_prompt_view = build_result.view
        self.subquery_state = "active"
        record = SubQueryRolloverRecord(
            previous_view_id=previous.descriptor.view_id,
            next_view_id=build_result.view.descriptor.view_id,
            canonical_index=self.canonical_index,
            source_output_hash=self.canonical_ledger.output_hash,
        )
        self.rollover_records.append(record)
        from mm_infer.protocol.prompt_view import prompt_view_to_trace_record
        from mm_infer.observability.visualization_events import emit_observation

        view_record = prompt_view_to_trace_record(build_result.view)
        view_record.pop("event")
        emit_observation("prompt_view_built", request_id=self.request_id, **view_record)
        from mm_infer.observability import performance_recorder, write_trace_event

        duration_ms = (time.perf_counter() - started) * 1000.0
        write_trace_event(
            "subquery_rollover",
            request_id=self.request_id,
            previous_view_id=record.previous_view_id,
            next_view_id=record.next_view_id,
            subquery_id=next_descriptor.subquery_id,
            canonical_index=record.canonical_index,
            source_output_hash=record.source_output_hash,
            domain_prompt_token_count=next_descriptor.domain_token_count,
            output_reserve=next_descriptor.output_reserve,
            duration_ms=duration_ms,
        )
        recorder = performance_recorder()
        if recorder is not None:
            recorder.record_span(
                "subquery_rollover",
                duration_ms,
                request_id=self.request_id,
            )
        return record

    def cleanup_failed_rollover(self, error_message: str) -> bool:
        return run_synchronously(self.cleanup_failed_rollover_transaction(error_message))

    def cleanup_failed_rollover_transaction(self, error_message):
        abort = getattr(self.domain_client, "abort_request", None)
        if not callable(abort):
            return False
        try:
            response = yield RpcOperation(self.domain_client, "abort_request",
                AbortRequestMessage(
                    protocol_version=3,
                    request_id=self.request_id or "",
                    domain_id=self.domain_id,
                    error_code="SubQueryOpenFailed",
                    error_message=error_message,
                )
            )
        except Exception:
            import traceback
            traceback.print_exc()
            raise
        if not response.ok:
            return False
        self.subquery_state = "rollover_failed_cleaned"
        return True

    def finish_without_commit(self, *, finish_reason: str) -> MainDataPlaneCommitResult:
        return self._v3_commit_only(
            event=None,
            finished=True,
            finish_reason=finish_reason,
        )

    def allocate_step_id(self) -> int:
        with self._lock:
            step_id = self._next_step_id
            self._next_step_id += 1
        return step_id

    def infer_is_generate_step(self, *, tokens_to_advance: int) -> bool:
        prompt_len = len(self.prompt_token_ids)
        with self._lock:
            num_tokens_advanced = self.num_tokens_advanced
        if num_tokens_advanced >= prompt_len:
            return True
        return num_tokens_advanced + tokens_to_advance >= prompt_len

    def async_diff_key(
        self, request_id: str, step_id: int, dispatch_id: int
    ) -> object:
        from mm_infer.main.async_diff import AsyncDiffKey

        dispatch_key = (step_id, dispatch_id)
        existing = self._async_key_by_dispatch.get(dispatch_key)
        if existing is not None:
            return existing
        assert self.domain_prompt_view is not None
        descriptor = self.domain_prompt_view.descriptor
        key = AsyncDiffKey(
            request_id,
            step_id,
            dispatch_id,
            subquery_id=descriptor.subquery_id,
            revision=descriptor.revision,
            view_id=descriptor.view_id,
            canonical_index=self.canonical_index,
        )
        self._async_key_by_dispatch[dispatch_key] = key
        return key

    def _build_v3_advance_entry(
        self,
        *,
        request_id: str,
        step_id: int,
        dispatch_id: int,
        batch_index: int,
        tokens_to_advance: int,
        is_generate_step: bool,
        previous_event: MainTokenCommitEvent | None,
        proposal_token_ids: tuple[int, ...],
    ) -> tuple[AdvanceEntryMessage, PrefixCacheReport]:
        report = self._main_cache_report(request_id)
        committed_token_ids = (
            list(previous_event.token_ids) if previous_event is not None else []
        )
        canonical_before = self._canonical(self.canonical_index)
        canonical_after = self._canonical(
            self.canonical_index + len(committed_token_ids)
        )
        local_generated_count = (
            canonical_after.canonical_index
            - self.domain_prompt_view.descriptor.canonical_start_index
        )
        if local_generated_count < 0:
            raise RuntimeError("RequestTarget regressed behind the current SubQuery")
        phase = (
            TargetPhase.WARM
            if not is_generate_step
            else (
                TargetPhase.BOUNDARY_LOGITS
                if local_generated_count == 0
                else TargetPhase.DECODE
            )
        )
        domain_prompt_len = len(self.domain_prompt_view.domain_prompt_token_ids)
        max_computed_tokens = max(
            0,
            domain_prompt_len
            + local_generated_count
            + len(proposal_token_ids)
            - (1 if phase == TargetPhase.WARM else 0),
        )
        with self._lock:
            target_epoch = self._next_target_epoch
            self._next_target_epoch += 1
            self._latest_dispatch_id = max(self._latest_dispatch_id, dispatch_id)
        target = RequestTarget(
            canonical=canonical_after,
            phase=phase,
            max_computed_tokens=max_computed_tokens,
            target_epoch=target_epoch,
            proposal_token_ids=proposal_token_ids if is_generate_step else (),
        )
        key = (step_id, dispatch_id)
        self.current_target = target
        self._target_by_dispatch[key] = target
        self._commit_count_by_dispatch[key] = len(committed_token_ids)
        step = MainToDomainStepMessage(
            protocol_version=3,
            request_id=request_id,
            step_id=step_id,
            domain_id=self.domain_id,
            is_generate_step=is_generate_step,
            expects_diff=is_generate_step,
            expects_commit=is_generate_step,
            dispatch_id=dispatch_id,
            batch_index=batch_index,
            request_target=target,
        )
        return (
            AdvanceEntryMessage(
                request_id=request_id,
                previous_step_id=(
                    int(previous_event.step_id or 0) if previous_event else 0
                ),
                previous_dispatch_id=(
                    int(previous_event.dispatch_id or 0) if previous_event else 0
                ),
                committed_token_ids=committed_token_ids,
                finished=False,
                next_step=step,
                canonical=canonical_before,
            ),
            report,
        )

    def _accept_v3_advance_result(
        self,
        *,
        result: DomainStepResultMessage,
        main_report: PrefixCacheReport,
        tokens_to_advance: int,
        is_generate_step: bool,
        expected_key: tuple[int, int],
    ) -> MainDataPlaneStepResult:
        target = self._target_by_dispatch.get(expected_key)
        if target is None or result.canonical != target.canonical:
            return self._v3_step_error(
                result,
                main_report,
                "CanonicalMismatch",
                "Domain result does not match the active RequestTarget",
            )
        if result.error_code:
            return self._v3_step_error(
                result, main_report, result.error_code, result.error_message
            )
        progress = result.progress
        if progress is None or progress.canonical != target.canonical:
            return self._v3_step_error(
                result,
                main_report,
                "ProgressMissing",
                "Domain omitted canonical progress",
            )
        self.base_progress = progress.base
        self.domain_progress = progress.domain_model
        if is_generate_step:
            ready = all(
                item is not None
                and item.phase == EnginePhase.LOGITS_READY
                and item.num_computed_tokens >= target.max_computed_tokens
                for item in (self.base_progress, self.domain_progress)
            )
            if not ready:
                return self._v3_step_error(
                    result,
                    main_report,
                    "DomainNotReady",
                    "Base and Domain model logits are not aligned to the target",
                )
            if result.sparse_diff is None and result.sparse_main_vocab_dist is None:
                return self._v3_step_error(
                    result,
                    main_report,
                    "DiffMissing",
                    "aligned Domain result omitted sparse diff",
                )
            if target.proposal_token_ids and result.verification_bundle is None:
                return self._v3_step_error(
                    result,
                    main_report,
                    "VerificationBundleMissing",
                    "speculative Domain result omitted verification bundle",
                )
            bundle = result.verification_bundle
            if bundle is not None and (
                bundle.canonical != target.canonical
                or bundle.dispatch_id != expected_key[1]
                or bundle.proposal_token_ids != target.proposal_token_ids
                or bundle.proposal_hash != target.proposal_hash
            ):
                return self._v3_step_error(
                    result,
                    main_report,
                    "ProposalMismatch",
                    "Domain verification bundle does not match RequestTarget",
                )
        with self._lock:
            self.canonical_index = target.canonical.canonical_index
            self.num_tokens_advanced += tokens_to_advance
        self._target_by_dispatch.pop(expected_key, None)
        self._commit_count_by_dispatch.pop(expected_key, None)
        sparse_diff = result.sparse_diff
        if sparse_diff is None and result.sparse_main_vocab_dist is not None:
            # Phase 3: the converter hub's cross-tokenizer rows enter the
            # Phase 1 fusion contract through the retained adapter
            # (main/fusion.phase3_dist_to_sparse_diff, ported verbatim).
            from mm_infer.main.fusion import phase3_dist_to_sparse_diff

            sparse_diff = phase3_dist_to_sparse_diff(result.sparse_main_vocab_dist)
        return MainDataPlaneStepResult(
            error_code=None,
            error_message="",
            domain_result=result,
            sparse_diff=sparse_diff if is_generate_step else None,
            verification_bundle=(
                result.verification_bundle if is_generate_step else None
            ),
            main_cache_report=cache_report_to_trace_record(main_report),
        )

    def _v3_step_error(
        self,
        result: DomainStepResultMessage,
        main_report: PrefixCacheReport,
        error_code: str,
        error_message: str,
    ) -> MainDataPlaneStepResult:
        return MainDataPlaneStepResult(
            error_code=error_code,
            error_message=error_message,
            domain_result=result,
            main_cache_report=cache_report_to_trace_record(main_report),
        )

    def _v3_commit_only(
        self,
        *,
        event: MainTokenCommitEvent | None,
        finished: bool,
        finish_reason: str = "",
    ) -> MainDataPlaneCommitResult:
        entry = self.build_commit_entry(
            event,
            finished=finished,
            finish_reason=finish_reason,
        )
        try:
            result = self.domain_client.advance_batch(
                AdvanceBatchMessage(
                    protocol_version=3,
                    domain_id=self.domain_id,
                    batch_id=int(event.step_id or 0) if event is not None else 0,
                    entries=[entry],
                )
            )
        except (ConnectionError, TimeoutError, OSError) as exc:
            return MainDataPlaneCommitResult(
                error_code="DomainUnavailable",
                error_message=f"domain is unavailable: {exc}",
                completed=False,
            )
        completed = not bool(result.error_code)
        if completed:
            self.accept_commit_success(event, finished=finished)
        return MainDataPlaneCommitResult(
            error_code=result.error_code or None,
            error_message=result.error_message,
            completed=completed,
        )

    def _canonical(self, canonical_index: int) -> CanonicalIdentity:
        assert self.domain_prompt_view is not None
        descriptor = self.domain_prompt_view.descriptor
        return CanonicalIdentity(
            prompt_view=PromptViewIdentity(
                request_id=self.request_id or "",
                subquery_id=descriptor.subquery_id,
                revision=descriptor.revision,
                view_id=descriptor.view_id,
            ),
            canonical_index=canonical_index,
        )

    def _source_prompt_hash(self) -> str:
        from mm_infer.protocol.cache_report import stable_prompt_hash

        return stable_prompt_hash(
            self.prompt_token_ids,
            tokenizer_id=self.tokenizer_id,
        )

    def _main_cache_report(self, request_id: str) -> PrefixCacheReport:
        with self._lock:
            if self._cached_prompt_hash is None:
                from mm_infer.protocol.cache_report import stable_prompt_hash
                self._cached_prompt_hash = stable_prompt_hash(
                    self.prompt_token_ids,
                    tokenizer_id=self.tokenizer_id,
                    cache_salt=self.cache_salt,
                )
            cached_prompt_hash = self._cached_prompt_hash
            prefix_cache_enabled = self.prefix_cache_enabled
            num_local_cached_tokens = self.num_local_cached_tokens
            num_external_cached_tokens = self.num_external_cached_tokens
            cache_salt = self.cache_salt
        return PrefixCacheReport(
            protocol_version=self.protocol_version,
            service_id=self.main_service_id,
            request_id=request_id,
            tokenizer_id=self.tokenizer_id,
            prompt_hash=cached_prompt_hash,
            prompt_len=len(self.prompt_token_ids),
            block_size=self.block_size,
            prefix_cache_enabled=prefix_cache_enabled,
            num_local_cached_tokens=num_local_cached_tokens,
            num_external_cached_tokens=num_external_cached_tokens,
            cache_salt=cache_salt,
        )
