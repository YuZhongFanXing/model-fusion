from __future__ import annotations

from mm_infer.observability import latency_trace as latency

import threading
import time
import os

from mm_infer.domain.passive_runner import PassiveDomainRunner
from mm_infer.domain.runner import (
    DomainRunner,
    DomainTargetBatchItem,
    DomainTargetExecution,
)
from mm_infer.domain.v3_state import DomainV3RequestState, DomainV3TerminalRecord
from mm_infer.observability import (
    export_request_performance,
)
from mm_infer.protocol import (
    AdvanceBatchMessage,
    AdvanceBatchResultMessage,
    AbortRequestMessage,
    AbortResponseMessage,
    CanonicalIdentity,
    DomainProgressBundle,
    DomainStepResultMessage,
    EnginePhase,
    EngineProgress,
    EngineRole,
    MainToDomainStepMessage,
    OpenRequestMessage,
    OpenRequestResponseMessage,
    PrefixCacheReport,
    PromptViewAck,
    PromptViewIdentity,
    RequestTarget,
    TargetPhase,
    make_prefix_cache_report,
    SparseDiff,
    validate_advance_batch_contract,
    validate_open_request_contract,
    validate_prefix_cache_report,
    stable_token_sequence_hash,
)


class DomainRuntime:
    def __init__(
        self,
        *,
        domain_id: str,
        tokenizer_id: str,
        vocab_size: int = 32,
        argmax_offset: int = 3,
        max_model_len: int = 128,
        block_size: int = 4,
        protocol_version: int = 3,
        runner: DomainRunner | None = None,
        target_alignment_timeout_ms: float = 1000.0,
    ) -> None:
        self.domain_id = domain_id
        self.tokenizer_id = tokenizer_id
        self.block_size = block_size
        if protocol_version != 3:
            raise ValueError("only data-plane protocol v3 is supported")
        self.protocol_version = protocol_version
        self.runner = runner or PassiveDomainRunner(
            vocab_size=vocab_size,
            argmax_offset=argmax_offset,
            max_model_len=max_model_len,
        )
        self.target_alignment_timeout_ms = target_alignment_timeout_ms
        self.v3_requests: dict[str, DomainV3RequestState] = {}
        self.terminal_requests: dict[str, DomainV3TerminalRecord] = {}
        self.terminal_history: dict[tuple[str, str], DomainV3TerminalRecord] = {}
        self.max_terminal_tombstones = 10000
        self._lock = threading.Lock()

    def open_request(self, request: OpenRequestMessage) -> OpenRequestResponseMessage:
        error = self._validate_common(
            protocol_version=request.protocol_version,
            request_id=request.request_id,
            domain_id=request.domain_id,
        )
        if error is not None:
            return OpenRequestResponseMessage(
                accepted=False,
                request_id=request.request_id,
                domain_id=request.domain_id,
                error_code=error[0],
                error_message=error[1],
            )
        return self._open_request_v3(request)

    def _open_request_v3(
        self, request: OpenRequestMessage
    ) -> OpenRequestResponseMessage:
        try:
            validate_open_request_contract(request)
        except ValueError as exc:
            return self._v3_open_error(request, "PayloadMismatch", str(exc))
        if request.tokenizer_id != self.tokenizer_id:
            return self._v3_open_error(
                request,
                "TokenizerMismatch",
                f"expected tokenizer_id {self.tokenizer_id}",
            )
        descriptor = request.prompt_view
        assert descriptor is not None
        prompt_tokens = tuple(request.prompt_token_ids)
        with self._lock:
            existing = self.v3_requests.get(request.request_id)
            predecessor = self.terminal_requests.get(request.request_id)
        if existing is not None:
            if (
                existing.prompt_view == descriptor
                and existing.prompt_token_ids == prompt_tokens
            ):
                return self._v3_open_ack(request)
            return self._v3_open_error(
                request, "PayloadMismatch", "duplicate request changed PromptView"
            )
        handoff_error = self._validate_v3_handoff(
            request_id=request.request_id,
            descriptor=descriptor,
            predecessor=predecessor,
        )
        if handoff_error is not None:
            return self._v3_open_error(request, handoff_error[0], handoff_error[1])

        open_view = getattr(self.runner, "open_view", None)
        if not callable(open_view):
            return self._v3_open_error(
                request,
                "TargetRunnerUnavailable",
                "Domain runner does not implement protocol v3 target execution",
            )
        try:
            open_view(
                request.request_id,
                prompt_tokens,
                cache_salt=request.cache_salt,
            )
        except Exception as exc:
            if getattr(self.runner, "fail_fast_execution", False):
                raise
            return self._v3_open_error(request, "PayloadMismatch", str(exc))

        view_identity = PromptViewIdentity(
            request_id=request.request_id,
            subquery_id=descriptor.subquery_id,
            revision=descriptor.revision,
            view_id=descriptor.view_id,
        )
        canonical = CanonicalIdentity(
            view_identity, descriptor.canonical_start_index
        )
        state = DomainV3RequestState(
            request_id=request.request_id,
            prompt_view=descriptor,
            prompt_token_ids=prompt_tokens,
            cache_salt=request.cache_salt,
            canonical_index=descriptor.canonical_start_index,
            canonical_output_token_ids=(
                predecessor.canonical_output_token_ids
                if predecessor is not None
                else ()
            ),
            base_progress=EngineProgress(
                canonical=canonical,
                engine_role=EngineRole.BASE,
                phase=EnginePhase.OPEN,
                num_computed_tokens=0,
                progress_epoch=0,
            ),
            domain_progress=EngineProgress(
                canonical=canonical,
                engine_role=EngineRole.DOMAIN_MODEL,
                phase=EnginePhase.OPEN,
                num_computed_tokens=0,
                progress_epoch=0,
            ),
        )
        with self._lock:
            if request.request_id in self.v3_requests:
                abort_view = getattr(self.runner, "abort_view", None)
                if callable(abort_view):
                    abort_view(request.request_id)
                return self._v3_open_error(
                    request, "PayloadMismatch", "duplicate request"
                )
            self.v3_requests[request.request_id] = state
            self.terminal_requests.pop(request.request_id, None)
        return self._v3_open_ack(request)

    def _v3_open_ack(
        self, request: OpenRequestMessage
    ) -> OpenRequestResponseMessage:
        descriptor = request.prompt_view
        assert descriptor is not None
        return OpenRequestResponseMessage(
            accepted=True,
            request_id=request.request_id,
            domain_id=request.domain_id,
            protocol_version=3,
            prompt_view_ack=PromptViewAck(
                request_id=request.request_id,
                subquery_id=descriptor.subquery_id,
                revision=descriptor.revision,
                view_id=descriptor.view_id,
                domain_prompt_hash=descriptor.domain_prompt_hash,
                domain_token_count=descriptor.domain_token_count,
            ),
        )

    def _v3_open_error(
        self,
        request: OpenRequestMessage,
        error_code: str,
        error_message: str,
    ) -> OpenRequestResponseMessage:
        return OpenRequestResponseMessage(
            accepted=False,
            request_id=request.request_id,
            domain_id=request.domain_id,
            error_code=error_code,
            error_message=error_message,
            protocol_version=3,
        )

    def run_step(self, step: MainToDomainStepMessage) -> DomainStepResultMessage:
        error = self._validate_common(
            protocol_version=step.protocol_version,
            request_id=step.request_id,
            domain_id=step.domain_id,
        )
        if error is not None:
            raise ValueError(f"{error[0]}: {error[1]}")
        with self._lock:
            state = self.v3_requests.get(step.request_id)
        if step.request_target is None:
            raise ValueError("protocol v3 run_step requires RequestTarget")
        if state is None:
            return self._v3_error_result(
                step,
                state=None,
                error_code="PayloadMismatch",
                error_message="unknown protocol v3 request",
            )
        return self._run_v3_target(state, step)

    def advance_batch(self, batch: AdvanceBatchMessage) -> AdvanceBatchResultMessage:
        if batch.protocol_version != self.protocol_version:
            return AdvanceBatchResultMessage(
                protocol_version=self.protocol_version,
                domain_id=batch.domain_id,
                batch_id=batch.batch_id,
                step_results=[],
                error_code="VersionMismatch",
                error_message=f"expected protocol_version {self.protocol_version}",
            )
        if batch.domain_id != self.domain_id:
            return AdvanceBatchResultMessage(
                protocol_version=self.protocol_version,
                domain_id=batch.domain_id,
                batch_id=batch.batch_id,
                step_results=[],
                error_code="DomainMismatch",
                error_message=f"expected domain_id {self.domain_id}",
            )
        return self._advance_batch_v3(batch)

    def _advance_batch_v3(
        self, batch: AdvanceBatchMessage
    ) -> AdvanceBatchResultMessage:
        try:
            validate_advance_batch_contract(batch)
        except ValueError as exc:
            return AdvanceBatchResultMessage(
                protocol_version=3,
                domain_id=batch.domain_id,
                batch_id=batch.batch_id,
                step_results=[],
                error_code="PayloadMismatch",
                error_message=str(exc),
            )

        results: list[DomainStepResultMessage] = []
        terminal_error: tuple[str, str] | None = None
        pending_targets: list[
            tuple[DomainV3RequestState, MainToDomainStepMessage]
        ] = []
        for entry in batch.entries:
            with self._lock:
                state = self.v3_requests.get(entry.request_id)
                terminal_record = self.terminal_requests.get(entry.request_id)
                historical_terminal = self.terminal_history.get(
                    (
                        entry.request_id,
                        entry.canonical.prompt_view.view_id,
                    )
                )
            if state is None:
                retry_record = historical_terminal or terminal_record
                if retry_record is not None and entry.finished:
                    terminal_retry_error = self._validate_terminal_retry(
                        retry_record, entry
                    )
                    if terminal_retry_error is None:
                        continue
                    terminal_error = terminal_retry_error
                    continue
                if entry.next_step is not None:
                    results.append(
                        self._v3_error_result(
                            entry.next_step,
                            state=None,
                            error_code="PayloadMismatch",
                            error_message="unknown protocol v3 request",
                        )
                    )
                    continue
                terminal_error = (
                    "PayloadMismatch",
                    f"unknown protocol v3 request {entry.request_id}",
                )
                continue

            if entry.canonical.prompt_view != self._v3_view_identity(state):
                terminal_retry_error = None
                if entry.finished and historical_terminal is not None:
                    terminal_retry_error = self._validate_terminal_retry(
                        historical_terminal, entry
                    )
                    if terminal_retry_error is None:
                        continue
                stale_error = terminal_retry_error or (
                    "PromptViewMismatch",
                    "advance entry belongs to a stale PromptView",
                )
                if entry.next_step is not None:
                    results.append(
                        self._v3_error_result(
                            entry.next_step,
                            state=None,
                            error_code=stale_error[0],
                            error_message=stale_error[1],
                        )
                    )
                else:
                    terminal_error = stale_error
                continue

            error = self._apply_v3_commit(state, entry)
            if error is not None:
                if entry.next_step is not None:
                    results.append(
                        self._v3_error_result(
                            entry.next_step,
                            state=state,
                            error_code=error[0],
                            error_message=error[1],
                        )
                    )
                    self._terminate_v3_request(state, error[1])
                    continue
                terminal_error = error
                self._terminate_v3_request(state, error[1])
                continue

            if entry.finished:
                if not entry.committed_token_ids:
                    abort_view = getattr(self.runner, "abort_view", None)
                    if callable(abort_view):
                        abort_view(state.request_id)
                self._finish_v3_request(
                    state,
                    entry.finish_reason,
                    terminal_entry=entry,
                )
                continue
            if entry.next_step is None:
                continue
            pending_targets.append((state, entry.next_step))

        prepare_batch = getattr(self.runner, "prepare_target_batch", None)
        if pending_targets and callable(prepare_batch):
            results.extend(
                self._run_v3_target_batch(pending_targets, prepare_batch)
            )
        else:
            for state, step in pending_targets:
                results.append(self._run_v3_target(state, step))

        return AdvanceBatchResultMessage(
            protocol_version=3,
            domain_id=batch.domain_id,
            batch_id=batch.batch_id,
            step_results=results,
            error_code=terminal_error[0] if terminal_error else "",
            error_message=terminal_error[1] if terminal_error else "",
        )

    @latency.boundary("domain.commit", lambda self, state, entry: latency.entry_identity(entry))
    def _apply_v3_commit(
        self,
        state: DomainV3RequestState,
        entry: object,
    ) -> tuple[str, str] | None:
        canonical = entry.canonical
        assert canonical is not None
        if canonical.prompt_view != self._v3_view_identity(state):
            return ("PromptViewMismatch", "commit PromptView identity mismatch")
        token_ids = tuple(entry.committed_token_ids)
        if not token_ids:
            if canonical.canonical_index != state.canonical_index:
                return ("CanonicalMismatch", "terminal canonical index mismatch")
            return None

        commit_key = (canonical.canonical_index, entry.previous_dispatch_id)
        previous_payload = state.committed_payloads.get(commit_key)
        if previous_payload is not None:
            if previous_payload != token_ids:
                return ("IdempotencyConflict", "commit payload changed on retry")
            return None
        if canonical.canonical_index != state.canonical_index:
            return (
                "CanonicalMismatch",
                f"expected canonical index {state.canonical_index}, "
                f"received {canonical.canonical_index}",
            )
        if state.pending_dispatch != (
            entry.previous_step_id,
            entry.previous_dispatch_id,
        ):
            return (
                "PayloadMismatch",
                "commit does not match the logits dispatch awaiting commit",
            )
        commit = getattr(self.runner, "commit_canonical", None)
        if not callable(commit):
            return (
                "TargetRunnerUnavailable",
                "Domain runner does not implement canonical commit",
            )
        try:
            latency.mark("domain.runner_commit.start")
            commit(
                state.request_id,
                token_ids,
                finished=bool(entry.finished),
            )
            latency.mark("domain.runner_commit.end")
        except Exception as exc:
            if getattr(self.runner, "fail_fast_execution", False):
                raise
            return ("StepAlignmentError", str(exc))
        state.committed_payloads[commit_key] = token_ids
        commit_hook = getattr(self.runner, "commit_tokens", None)
        if callable(commit_hook) and token_ids and not getattr(
                self.runner, "commit_canonical_consumes_main_tokens", False):
            commit_hook(state.request_id, token_ids)
        state.canonical_index += len(token_ids)
        state.canonical_output_token_ids = (
            state.canonical_output_token_ids + token_ids
        )
        state.pending_dispatch = None
        state.current_target = None
        canonical_after = self._v3_canonical(state)
        state.base_progress = EngineProgress(
            canonical=canonical_after,
            engine_role=EngineRole.BASE,
            phase=EnginePhase.OPEN,
            num_computed_tokens=0,
            progress_epoch=state.base_progress.progress_epoch,
        )
        state.domain_progress = EngineProgress(
            canonical=canonical_after,
            engine_role=EngineRole.DOMAIN_MODEL,
            phase=EnginePhase.OPEN,
            num_computed_tokens=0,
            progress_epoch=state.domain_progress.progress_epoch,
        )
        return None

    @latency.boundary("domain.target", lambda self, state, step: {"request_id": state.request_id, "step_id": step.step_id, "dispatch_id": step.dispatch_id})
    def _run_v3_target(
        self,
        state: DomainV3RequestState,
        step: MainToDomainStepMessage,
    ) -> DomainStepResultMessage:
        target = step.request_target
        assert target is not None
        if target.canonical != self._v3_canonical(state):
            return self._v3_target_failure(
                state, step, "CanonicalMismatch", "RequestTarget canonical mismatch"
            )
        previous_target = state.current_target
        if previous_target is not None:
            if target.target_epoch < previous_target.target_epoch:
                return self._v3_target_failure(
                    state, step, "StaleTargetEpoch", "target epoch regressed"
                )
            if (
                target.target_epoch == previous_target.target_epoch
                and target != previous_target
            ):
                return self._v3_target_failure(
                    state,
                    step,
                    "IdempotencyConflict",
                    "target changed within one target epoch",
                )
        cached = state.target_results.get(target.target_epoch)
        if cached is not None:
            return cached
        state.current_target = target

        prepare = getattr(self.runner, "prepare_target", None)
        if not callable(prepare):
            return self._v3_target_failure(
                state,
                step,
                "TargetRunnerUnavailable",
                "Domain runner does not implement target execution",
            )
        deadline = time.monotonic() + self.target_alignment_timeout_ms / 1000.0
        while True:
            try:
                execution = prepare(
                    state.request_id,
                    target,
                    step_id=step.step_id,
                    dispatch_id=step.dispatch_id,
                )
                self._apply_v3_execution(state, execution, target)
            except Exception as exc:
                if getattr(self.runner, "fail_fast_execution", False):
                    raise
                return self._v3_target_failure(
                    state, step, "TargetViolation", str(exc)
                )
            if target.phase == TargetPhase.WARM:
                break
            if self._v3_logits_ready(state, target):
                break
            return self._v3_target_failure(
                state,
                step,
                "TargetTimeout",
                "Target runner returned before the requested logits boundary",
            )

        return self._complete_v3_target(state, step, target, execution)

    def _run_v3_target_batch(
        self,
        pending: list[tuple[DomainV3RequestState, MainToDomainStepMessage]],
        prepare_batch: object,
    ) -> list[DomainStepResultMessage]:
        ordered_request_ids = [state.request_id for state, _step in pending]
        completed: dict[str, DomainStepResultMessage] = {}
        active: list[tuple[DomainV3RequestState, MainToDomainStepMessage]] = []
        for state, step in pending:
            target = step.request_target
            assert target is not None
            if target.canonical != self._v3_canonical(state):
                completed[state.request_id] = self._v3_target_failure(
                    state, step, "CanonicalMismatch", "RequestTarget canonical mismatch"
                )
                continue
            previous_target = state.current_target
            if previous_target is not None and target.target_epoch < previous_target.target_epoch:
                completed[state.request_id] = self._v3_target_failure(
                    state, step, "StaleTargetEpoch", "target epoch regressed"
                )
                continue
            if (
                previous_target is not None
                and target.target_epoch == previous_target.target_epoch
                and target != previous_target
            ):
                completed[state.request_id] = self._v3_target_failure(
                    state,
                    step,
                    "IdempotencyConflict",
                    "target changed within one target epoch",
                )
                continue
            cached = state.target_results.get(target.target_epoch)
            if cached is not None:
                completed[state.request_id] = cached
                continue
            state.current_target = target
            active.append((state, step))

        deadline = time.monotonic() + self.target_alignment_timeout_ms / 1000.0
        while active:
            items = [
                DomainTargetBatchItem(
                    request_id=state.request_id,
                    target=step.request_target,
                    step_id=step.step_id,
                    dispatch_id=step.dispatch_id,
                )
                for state, step in active
                if step.request_target is not None
            ]
            try:
                executions = prepare_batch(items)
                if set(executions) != {item.request_id for item in items}:
                    raise RuntimeError("target runner returned a different request set")
            except Exception as exc:
                if getattr(self.runner, "fail_fast_execution", False):
                    raise
                for state, step in active:
                    completed[state.request_id] = self._v3_target_failure(
                        state, step, "TargetViolation", str(exc)
                    )
                break

            waiting: list[
                tuple[DomainV3RequestState, MainToDomainStepMessage]
            ] = []
            for state, step in active:
                target = step.request_target
                assert target is not None
                execution = executions[state.request_id]
                if isinstance(execution, Exception):
                    if getattr(self.runner, "fail_fast_execution", False):
                        raise execution
                    completed[state.request_id] = self._v3_target_failure(
                        state, step, "TargetViolation", str(execution)
                    )
                    continue
                try:
                    self._apply_v3_execution(state, execution, target)
                except Exception as exc:
                    if getattr(self.runner, "fail_fast_execution", False):
                        raise
                    completed[state.request_id] = self._v3_target_failure(
                        state, step, "TargetViolation", str(exc)
                    )
                    continue
                if target.phase == TargetPhase.WARM or self._v3_logits_ready(
                    state, target
                ):
                    completed[state.request_id] = self._complete_v3_target(
                        state, step, target, execution
                    )
                else:
                    completed[state.request_id] = self._v3_target_failure(
                        state,
                        step,
                        "TargetTimeout",
                        "Target runner returned before the requested logits boundary",
                    )
            active = []

        return [completed[request_id] for request_id in ordered_request_ids]

    def _complete_v3_target(
        self,
        state: DomainV3RequestState,
        step: MainToDomainStepMessage,
        target: RequestTarget,
        execution: DomainTargetExecution,
    ) -> DomainStepResultMessage:
        sparse_diff = execution.sparse_diff if self._v3_logits_ready(state, target) else None
        if (self._v3_logits_ready(state, target) and sparse_diff is None
                and getattr(execution, "phase3_payload", None) is None):
            sparse_diff = SparseDiff(
                mode="tfs_corrected_delta",
                score_space="log_probs",
                token_ids=[],
                deltas=[],
                mask_token_count=0,
                payload_bytes=0,
                early_exit_reason="passive_runner",
            )
        bundle = state.progress_bundle()
        assert bundle is not None
        result = DomainStepResultMessage(
            protocol_version=3,
            request_id=step.request_id,
            step_id=step.step_id,
            domain_id=step.domain_id,
            sparse_diff=sparse_diff,
            sparse_diff_mode=sparse_diff.mode if sparse_diff is not None else "",
            score_space=sparse_diff.score_space if sparse_diff is not None else "",
            mask_token_count=(sparse_diff.mask_token_count if sparse_diff else 0),
            payload_bytes=sparse_diff.payload_bytes if sparse_diff else 0,
            diff_latency_ms=0.0,
            dispatch_id=step.dispatch_id,
            canonical=target.canonical,
            progress=bundle,
            verification_bundle=execution.verification_bundle,
            sparse_main_vocab_dist=getattr(execution, "phase3_payload", None),
            wasted_forwards=getattr(execution, "wasted_forwards", 0),
            rebuild_events=getattr(execution, "rebuild_events", 0),
        )
        if self._v3_logits_ready(state, target):
            state.pending_dispatch = (step.step_id, step.dispatch_id)
        state.target_results[target.target_epoch] = result
        return result

    def _apply_v3_execution(
        self,
        state: DomainV3RequestState,
        execution: DomainTargetExecution,
        target: RequestTarget,
    ) -> None:
        base_report = self._v3_engine_cache_report(
            state,
            service_id=f"{self.domain_id}:base",
            enabled=execution.base_prefix_cache_enabled,
            local=execution.base_num_local_cached_tokens,
            external=execution.base_num_external_cached_tokens,
        )
        domain_report = self._v3_engine_cache_report(
            state,
            service_id=f"{self.domain_id}:domain_model",
            enabled=execution.domain_prefix_cache_enabled,
            local=execution.domain_num_local_cached_tokens,
            external=execution.domain_num_external_cached_tokens,
        )
        for report in (base_report, domain_report):
            validation = validate_prefix_cache_report(
                report, expected_protocol_version=3
            )
            if not validation.ok:
                raise ValueError(validation.error_message)
        base = EngineProgress(
            canonical=target.canonical,
            engine_role=EngineRole.BASE,
            phase=execution.base_phase,
            num_computed_tokens=execution.base_num_computed_tokens,
            progress_epoch=execution.base_progress_epoch,
            cache_observation=base_report,
        )
        domain = EngineProgress(
            canonical=target.canonical,
            engine_role=EngineRole.DOMAIN_MODEL,
            phase=execution.domain_phase,
            num_computed_tokens=execution.domain_num_computed_tokens,
            progress_epoch=execution.domain_progress_epoch,
            cache_observation=domain_report,
        )
        self._validate_v3_progress(state.base_progress, base)
        self._validate_v3_progress(state.domain_progress, domain)
        state.base_progress = base
        state.domain_progress = domain

    def _validate_v3_progress(
        self,
        previous: EngineProgress | None,
        current: EngineProgress,
    ) -> None:
        if previous is None or previous.canonical != current.canonical:
            return
        if current.progress_epoch < previous.progress_epoch:
            raise ValueError("progress epoch regressed")
        if current.progress_epoch > previous.progress_epoch:
            if current.phase not in {EnginePhase.OPEN, EnginePhase.WARMING}:
                raise ValueError("new progress epoch must restart from open or warming")
            return
        if current.num_computed_tokens < previous.num_computed_tokens:
            raise ValueError("computed token progress regressed")
        phase_order = {
            EnginePhase.OPEN: 0,
            EnginePhase.WARMING: 1,
            EnginePhase.WARM_READY: 2,
            EnginePhase.LOGITS_READY: 3,
            EnginePhase.WAITING_COMMIT: 4,
            EnginePhase.TERMINAL: 5,
        }
        if phase_order[current.phase] < phase_order[previous.phase]:
            raise ValueError("engine phase regressed")

    def _v3_logits_ready(
        self, state: DomainV3RequestState, target: RequestTarget
    ) -> bool:
        return all(
            progress is not None
            and progress.canonical == target.canonical
            and progress.phase == EnginePhase.LOGITS_READY
            and progress.num_computed_tokens >= target.max_computed_tokens
            for progress in (state.base_progress, state.domain_progress)
        )

    def _v3_engine_cache_report(
        self,
        state: DomainV3RequestState,
        *,
        service_id: str,
        enabled: bool,
        local: int,
        external: int,
    ) -> PrefixCacheReport:
        return make_prefix_cache_report(
            service_id=service_id,
            request_id=state.request_id,
            prompt_token_ids=list(state.prompt_token_ids),
            tokenizer_id=self.tokenizer_id,
            block_size=self.block_size,
            prefix_cache_enabled=enabled,
            num_local_cached_tokens=local,
            num_external_cached_tokens=external,
            cache_salt=state.cache_salt,
            protocol_version=3,
        )

    def _v3_target_failure(
        self,
        state: DomainV3RequestState,
        step: MainToDomainStepMessage,
        error_code: str,
        error_message: str,
    ) -> DomainStepResultMessage:
        result = self._v3_error_result(
            step,
            state=state,
            error_code=error_code,
            error_message=error_message,
        )
        self._terminate_v3_request(state, error_message)
        return result

    def _v3_error_result(
        self,
        step: MainToDomainStepMessage,
        *,
        state: DomainV3RequestState | None,
        error_code: str,
        error_message: str,
    ) -> DomainStepResultMessage:
        target = step.request_target
        assert target is not None
        bundle = state.progress_bundle() if state is not None else None
        if bundle is None or bundle.canonical != target.canonical:
            bundle = DomainProgressBundle(
                canonical=target.canonical,
                base=EngineProgress(
                    canonical=target.canonical,
                    engine_role=EngineRole.BASE,
                    phase=EnginePhase.OPEN,
                    num_computed_tokens=0,
                    progress_epoch=0,
                ),
                domain_model=EngineProgress(
                    canonical=target.canonical,
                    engine_role=EngineRole.DOMAIN_MODEL,
                    phase=EnginePhase.OPEN,
                    num_computed_tokens=0,
                    progress_epoch=0,
                ),
            )
        return DomainStepResultMessage(
            protocol_version=3,
            request_id=step.request_id,
            step_id=step.step_id,
            domain_id=step.domain_id,
            sparse_diff=None,
            sparse_diff_mode="",
            score_space="",
            mask_token_count=0,
            payload_bytes=0,
            diff_latency_ms=0.0,
            error_code=error_code,
            error_message=error_message,
            dispatch_id=step.dispatch_id,
            canonical=target.canonical,
            progress=bundle,
        )

    def _v3_view_identity(self, state: DomainV3RequestState) -> PromptViewIdentity:
        view = state.prompt_view
        return PromptViewIdentity(
            request_id=state.request_id,
            subquery_id=view.subquery_id,
            revision=view.revision,
            view_id=view.view_id,
        )

    def _v3_canonical(self, state: DomainV3RequestState) -> CanonicalIdentity:
        return CanonicalIdentity(self._v3_view_identity(state), state.canonical_index)

    def _finish_v3_request(
        self,
        state: DomainV3RequestState,
        finish_reason: str,
        *,
        terminal_entry: object | None = None,
    ) -> None:
        state.terminal_reason = finish_reason or "finished"
        terminal_record = DomainV3TerminalRecord(
            prompt_view=self._v3_view_identity(state),
            canonical_index=state.canonical_index,
            canonical_output_token_ids=state.canonical_output_token_ids,
            finish_reason=state.terminal_reason,
            terminal_canonical_index=(
                terminal_entry.canonical.canonical_index
                if terminal_entry is not None
                else state.canonical_index
            ),
            previous_step_id=(
                int(terminal_entry.previous_step_id)
                if terminal_entry is not None
                else 0
            ),
            previous_dispatch_id=(
                int(terminal_entry.previous_dispatch_id)
                if terminal_entry is not None
                else 0
            ),
            committed_token_ids=(
                tuple(terminal_entry.committed_token_ids)
                if terminal_entry is not None
                else ()
            ),
        )
        with self._lock:
            self.v3_requests.pop(state.request_id, None)
            self._remember_terminal_locked(state.request_id, terminal_record)
        export_request_performance(state.request_id, role="domain")

    def _terminate_v3_request(
        self, state: DomainV3RequestState, reason: str
    ) -> None:
        abort_view = getattr(self.runner, "abort_view", None)
        if callable(abort_view):
            abort_view(state.request_id)
        self._finish_v3_request(state, reason)

    def abort_request(self, request: AbortRequestMessage) -> AbortResponseMessage:
        with self._lock:
            state = self.v3_requests.pop(request.request_id, None)
            if state is not None:
                terminal_record = DomainV3TerminalRecord(
                    prompt_view=self._v3_view_identity(state),
                    canonical_index=state.canonical_index,
                    canonical_output_token_ids=state.canonical_output_token_ids,
                    finish_reason=request.error_code or "aborted",
                    terminal_canonical_index=state.canonical_index,
                    previous_step_id=0,
                    previous_dispatch_id=0,
                    committed_token_ids=(),
                )
                self._remember_terminal_locked(request.request_id, terminal_record)
        abort_view = getattr(self.runner, "abort_view", None)
        if callable(abort_view):
            abort_view(request.request_id)
        else:
            raise RuntimeError("Domain runner does not implement abort_view")
        export_request_performance(request.request_id, role="domain")
        return AbortResponseMessage(
            ok=True,
            request_id=request.request_id,
            domain_id=request.domain_id,
        )

    def context_for(self, request_id: str) -> list[int]:
        return self.runner.context_for(request_id)

    def close(self) -> None:
        with self._lock:
            self.v3_requests.clear()
            self.terminal_requests.clear()
            self.terminal_history.clear()
        self.runner.close()

    def _validate_common(
        self,
        *,
        protocol_version: int,
        request_id: str,
        domain_id: str,
    ) -> tuple[str, str] | None:
        if protocol_version != self.protocol_version:
            return ("ProtocolVersionMismatch", f"expected {self.protocol_version}")
        if domain_id != self.domain_id:
            return ("PayloadMismatch", f"expected domain_id {self.domain_id}")
        if not request_id:
            return ("PayloadMismatch", "request_id is required")
        return None

    def _remember_terminal_locked(
        self,
        request_id: str,
        record: DomainV3TerminalRecord,
    ) -> None:
        self.terminal_requests.pop(request_id, None)
        self.terminal_requests[request_id] = record
        self.terminal_history[(request_id, record.prompt_view.view_id)] = record
        while len(self.terminal_requests) > self.max_terminal_tombstones:
            expired_request_id = next(iter(self.terminal_requests))
            self.terminal_requests.pop(expired_request_id, None)
        while len(self.terminal_history) > self.max_terminal_tombstones:
            expired_key = next(iter(self.terminal_history))
            self.terminal_history.pop(expired_key, None)

    def _validate_v3_handoff(
        self,
        *,
        request_id: str,
        descriptor: object,
        predecessor: DomainV3TerminalRecord | None,
    ) -> tuple[str, str] | None:
        if descriptor.subquery_id == 0:
            if predecessor is not None:
                return (
                    "PayloadMismatch",
                    "a terminal client request cannot be reopened as an initial view",
                )
            return None
        if predecessor is None:
            return ("SubQueryHandoffMissing", "rollover Open has no predecessor")
        if predecessor.finish_reason != "subquery_rollover":
            return (
                "SubQueryHandoffMismatch",
                "predecessor was not terminated for SubQuery rollover",
            )
        if descriptor.parent_view_id != predecessor.prompt_view.view_id:
            return ("SubQueryHandoffMismatch", "parent_view_id mismatch")
        if descriptor.subquery_id != predecessor.prompt_view.subquery_id + 1:
            return ("SubQueryHandoffMismatch", "subquery_id is not contiguous")
        if descriptor.canonical_start_index != predecessor.canonical_index:
            return ("CanonicalMismatch", "handoff canonical index mismatch")
        if descriptor.source_output_token_count != predecessor.canonical_index:
            return ("CanonicalMismatch", "handoff output token count mismatch")
        expected_hash = stable_token_sequence_hash(
            predecessor.canonical_output_token_ids
        )
        if descriptor.source_output_hash != expected_hash:
            return ("SubQueryHandoffMismatch", "handoff output hash mismatch")
        if predecessor.prompt_view.request_id != request_id:
            return ("SubQueryHandoffMismatch", "handoff request_id mismatch")
        return None

    def _validate_terminal_retry(
        self,
        record: DomainV3TerminalRecord,
        entry: object,
    ) -> tuple[str, str] | None:
        canonical = entry.canonical
        if canonical is None or canonical.prompt_view != record.prompt_view:
            return ("PromptViewMismatch", "terminal retry PromptView mismatch")
        actual = (
            canonical.canonical_index,
            int(entry.previous_step_id),
            int(entry.previous_dispatch_id),
            tuple(entry.committed_token_ids),
            entry.finish_reason or "finished",
        )
        expected = (
            record.terminal_canonical_index,
            record.previous_step_id,
            record.previous_dispatch_id,
            record.committed_token_ids,
            record.finish_reason,
        )
        if actual != expected:
            if os.getenv("MM_INFER_PHASE1_NATIVE_ROUTE_ALL") == "1":
                # vLLM's native EngineCore may replay the terminal callback
                # with a fresh scheduler step/dispatch key after the
                # in-process runtime has already committed the same tokens.
                # Preserve the strict payload check for normal services; in
                # native mode accept only an identical canonical position,
                # token payload, and finish reason.
                canonical_delta = actual[0] - expected[0]
                if (actual[3] == expected[3]
                        and actual[4] == expected[4]
                        and canonical_delta in (0, len(actual[3]))):
                    return None
            return ("IdempotencyConflict", "terminal retry payload changed")
        return None
