"""Fixed-wheel dispatch ABI and scheduler coordination."""
from __future__ import annotations

from mm_infer.observability import latency_trace as latency

import os
import threading
import time
from itertools import count
from typing import Any
import json

from mm_infer.main.commit import MainTokenCommitEvent
from mm_infer.main.dispatch import MainDispatchRegistry
from mm_infer.main.fusion import StaticSparseDiffProvider
from mm_infer.main.async_diff import AsyncDiffKey, versioned_async_runtime
from mm_infer.main.session import MainDataPlaneBatchItem
from mm_infer.main.batch import advance_domain_batch_transaction
from mm_infer.observability import speed_span
from mm_infer.observability import (
    performance_recorder,
    write_important_log,
    write_trace_event,
)
from mm_infer.protocol import SparseDiff
from mm_infer.utils.env import read_float_list_env, read_int_list_env
from mm_infer.vllm_bridge.lifecycle_hook import current_main_request_lifecycle_manager

from .worker_proposals import (
    publish_worker_proposals, _reserve_worker_proposal, _wait_for_worker_proposal, WorkerProposalOperation,
    _discard_worker_proposal, _phase2_debug,
    _WORKER_PROPOSAL_CAPACITIES, _WORKER_PROPOSAL_EVENTS, _WORKER_PROPOSALS,
)

_STEP_IDS = count(1)
_DISPATCH_REGISTRY = MainDispatchRegistry()
_ASYNC_DIFF_PROVIDER = StaticSparseDiffProvider()
_COORDINATOR_LOCK = threading.Lock()
_COORDINATOR_LAST_EXPECTS_COMMIT: dict[str, bool] = {}
_COORDINATOR_LAST_KEY: dict[str, tuple[int, int]] = {}
_COORDINATOR_BATCHES: dict[tuple[int, int], dict[str, Any]] = {}
_COORDINATOR_COMMITS: dict[str, MainTokenCommitEvent] = {}
_COORDINATOR_LEGACY_REQUESTS: set[str] = set()
_COORDINATOR_LEGACY_COMMIT_FAILURES: dict[str, str] = {}
_COORDINATOR_PRECOMMITTED: dict[str, dict[str, Any]] = {}
_FAILED_REQUESTS: dict[str, None] = {}
_FAILED_CLEANUPS: dict[str, object] = {}
_AsyncJob = tuple[
    object,
    object,
    str,
    int,
    int,
    int,
    bool,
    tuple[int, ...] | None,
]


def _phase3_step_trace_fields(result: object) -> dict[str, object]:
    domain_result = getattr(result, "domain_result", None)
    dist = getattr(domain_result, "sparse_main_vocab_dist", None)
    if dist is None:
        return {}

    def ledger_record(ledger: object) -> dict[str, float]:
        return {
            "S_c": float(ledger.committed),
            "S_u": float(ledger.unknown),
            "S_i": float(ledger.impossible),
            "S_n": float(ledger.ngram),
            "D": float(ledger.dropped),
            "N": float(ledger.remaining),
        }

    return {
        "phase3_metrics": {
            "forward_count": dist.forward_count,
            "round_depth": dist.round_depth,
            "reached_max_depth": dist.reached_max_depth,
            "committer_seconds": dist.committer_seconds,
            "assigner_seconds": dist.assigner_seconds,
            "tree_forward_seconds": dist.tree_forward_seconds,
            "payload_ready_seconds": dist.payload_ready_seconds,
            "work": dist.work.as_dict() if dist.work is not None else None,
            "domain": ledger_record(dist.domain_ledger),
            "base": ledger_record(dist.base_ledger),
        },
        "wasted_forwards": domain_result.wasted_forwards,
        "rebuild_events": domain_result.rebuild_events,
    }


def get_main_dispatch_registry() -> MainDispatchRegistry:
    return _DISPATCH_REGISTRY


def get_async_diff_provider() -> StaticSparseDiffProvider:
    return _ASYNC_DIFF_PROVIDER


def requires_scheduler_final_commit_drain(*, scheduler_output: object) -> bool:
    """Prevent Main queue lookahead from overtaking canonical Domain commit."""

    manager = current_main_request_lifecycle_manager()
    if manager is None:
        return False
    return any(
        int(tokens) > 0 and manager.session_for(str(request_id)) is not None
        for request_id, tokens in (
            getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        ).items()
    )


def take_failed_request_ids() -> list[str]:
    with _COORDINATOR_LOCK:
        request_ids = list(_FAILED_REQUESTS)
        _FAILED_REQUESTS.clear()
        cleanups = [_FAILED_CLEANUPS.pop(rid) for rid in request_ids if rid in _FAILED_CLEANUPS]
    for cleanup in cleanups:
        cleanup()
    return request_ids


def _queue_failed_request(request_id: str, cleanup=None) -> None:
    with _COORDINATOR_LOCK:
        _FAILED_REQUESTS[str(request_id)] = None
        if cleanup is not None:
            _FAILED_CLEANUPS[str(request_id)] = cleanup


def register_from_vllm(*, scheduler_output: object) -> None:
    _phase2_debug(
        "dispatch_hook_entry",
        scheduler_output_id=id(scheduler_output),
        scheduled_request_ids=list(
            (getattr(scheduler_output, "num_scheduled_tokens", None) or {}).keys()
        ),
        manager_exists=current_main_request_lifecycle_manager() is not None,
    )
    if _register_from_lifecycle_sessions(scheduler_output=scheduler_output):
        return

    token_ids = read_int_list_env("MM_INFER_PHASE1_FAKE_DIFF_TOKEN_IDS")
    deltas = read_float_list_env("MM_INFER_PHASE1_FAKE_DIFF_DELTAS")
    if not token_ids and (single_token := os.getenv("MM_INFER_PHASE1_FAKE_DIFF_TOKEN_ID")):
        token_ids = [int(single_token)]
    if not deltas and (single_delta := os.getenv("MM_INFER_PHASE1_FAKE_DIFF_DELTA")):
        deltas = [float(single_delta)]
    if not token_ids and not deltas:
        return
    if len(token_ids) != len(deltas):
        raise ValueError(
            "MM_INFER_PHASE1 fake diff token/delta length mismatch: "
            f"token_ids={len(token_ids)} deltas={len(deltas)}"
        )

    request_ids = [
        request_id
        for request_id, tokens in (getattr(scheduler_output, "num_scheduled_tokens", None) or {}).items()
        if int(tokens) > 0
    ]
    request_filter = os.getenv("MM_INFER_PHASE1_FAKE_DIFF_REQUEST_ID")
    if request_filter:
        request_ids = [request_id for request_id in request_ids if request_id == request_filter]
    diff = SparseDiff(
        mode="tfs_corrected_delta",
        score_space="log_probs",
        token_ids=token_ids,
        deltas=deltas,
        mask_token_count=len(token_ids),
        payload_bytes=len(token_ids) * 8,
    )
    _DISPATCH_REGISTRY.register(
        scheduler_output=scheduler_output,
        request_ids=request_ids,
        diffs_by_request_id={request_id: diff for request_id in request_ids},
    )


def _register_from_lifecycle_sessions(*, scheduler_output: object) -> bool:
    manager = current_main_request_lifecycle_manager()
    if manager is None:
        return False

    request_filter = os.getenv("MM_INFER_PHASE1_FAKE_DIFF_REQUEST_ID")
    scheduled_request_ids = [
        request_id
        for request_id, tokens in (getattr(scheduler_output, "num_scheduled_tokens", None) or {}).items()
        if int(tokens) > 0
    ]
    request_ids: list[str] = []
    skipped_request_ids: list[str] = []
    tokens_to_advance_by_request: dict[str, int] = {}
    is_generate_step_by_request: dict[str, bool] = {}
    step_id = next(_STEP_IDS)
    for rid in scheduled_request_ids:
        latency.mark("main.dispatch.enter", request_id=rid, step_id=step_id)
    dispatched = False

    optimized = os.getenv("MM_INFER_ACCELERATION_MODE") == "optimized"
    use_async = optimized or os.getenv("MM_INFER_PHASE1_ASYNC_DISPATCH") == "1"
    if use_async:
        # StaticSparseDiffProvider is request keyed for the synchronous ABI.
        # Establish a generation boundary before queuing this scheduler turn;
        # otherwise score_batch can consume the preceding turn's diff without
        # waiting for the current versioned async result.
        for request_id, tokens in (
            getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        ).items():
            if int(tokens) > 0:
                _ASYNC_DIFF_PROVIDER.clear_diff(str(request_id))
    sync_dispatch_id = (
        None if use_async else _DISPATCH_REGISTRY.allocate_dispatch_id()
    )
    diffs_by_request_id: dict[str, SparseDiff] = {}
    cache_reports_main_by_request: dict[str, dict[str, object]] = {}
    cache_reports_domain_by_request: dict[str, dict[str, object]] = {}
    step_traces_by_request: dict[str, dict[str, object]] = {}
    async_jobs: list[
        tuple[object, object, str, int, int, bool, tuple[int, ...] | None]
    ] = []
    scheduled_proposals = (
        getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
    )

    for request_id, tokens in (getattr(scheduler_output, "num_scheduled_tokens", None) or {}).items():
        if request_filter is not None and request_id != request_filter:
            continue
        tokens_to_advance = int(tokens)
        if tokens_to_advance <= 0:
            continue
        session = manager.session_for(request_id)
        if session is None:
            continue
        _update_session_cache_observation_from_scheduler_output(
            session=session,
            scheduler_output=scheduler_output,
            request_id=request_id,
        )
        is_generate_step = session.infer_is_generate_step(
            tokens_to_advance=tokens_to_advance
        )
        scheduled_proposal = tuple(
            int(token_id)
            for token_id in scheduled_proposals.get(request_id, ())
        )
        if scheduled_proposal and tokens_to_advance != len(scheduled_proposal) + 1:
            raise RuntimeError(
                "Main speculative schedule width mismatch: "
                f"request={request_id} scheduled={tokens_to_advance} "
                f"proposal={len(scheduled_proposal)}"
            )
        if any(token_id < 0 for token_id in scheduled_proposal):
            first_padding = next(
                index for index, token_id in enumerate(scheduled_proposal)
                if token_id < 0
            )
            # ngram_gpu can return a valid prefix followed by -1 padding.
            # The worker trims that capacity before publishing exact proposals.
            if not optimized or any(
                token_id != -1 for token_id in scheduled_proposal[first_padding:]
            ):
                raise RuntimeError(
                    "Main received an invalid speculative proposal placeholder: "
                    f"request={request_id}"
                )
            proposal_token_ids: tuple[int, ...] | None = None
        else:
            proposal_token_ids = scheduled_proposal
        tokens_to_advance_by_request[request_id] = tokens_to_advance
        is_generate_step_by_request[request_id] = is_generate_step
        request_ids.append(request_id)
        dispatched = True
        write_important_log(
            "dispatch",
            request_id=request_id,
            step_id=step_id,
            tokens_to_advance=tokens_to_advance,
            is_generate_step=str(is_generate_step).lower(),
            mode="async" if use_async else "sync",
        )

        if use_async:
            async_jobs.append(
                (
                    session,
                    manager,
                    request_id,
                    step_id,
                    tokens_to_advance,
                    is_generate_step,
                    proposal_token_ids,
                )
            )
        else:
            # Synchronous: call run_step directly
            if proposal_token_ids is None:
                raise RuntimeError(
                    "GPU proposal placeholders require optimized async dispatch"
                )
            # The native DSX can optionally start the current Main prefix
            # forward before Phase3 advances Base/Domain.  The prefix is the
            # prompt plus the canonical output, including the commit that is
            # about to be applied in this transaction.  The callback is
            # backend-owned and absent on ordinary vLLM routes.
            prefetch = getattr(manager, "native_main_prefetch", None)
            if callable(prefetch) and is_generate_step:
                with _COORDINATOR_LOCK:
                    pending_event = _COORDINATOR_COMMITS.get(request_id)
                prefix = list(session.prompt_token_ids)
                prefix.extend(session.canonical_output_token_ids)
                if pending_event is not None:
                    prefix.extend(pending_event.token_ids)
                prefetch(request_id, prefix)
            result = _run_legacy_step(session,
                request_id=request_id,
                step_id=step_id,
                tokens_to_advance=tokens_to_advance,
                is_generate_step=is_generate_step,
                register_sparse_diff=False,
                proposal_token_ids=proposal_token_ids,
                dispatch_id=sync_dispatch_id,
            )
            if result.main_cache_report is not None:
                cache_reports_main_by_request[request_id] = result.main_cache_report
            if result.domain_cache_report is not None:
                cache_reports_domain_by_request[request_id] = result.domain_cache_report
            step_traces_by_request[request_id] = {
                "request_id": request_id,
                "step_id": step_id,
                "error_code": result.error_code,
                "error_message": result.error_message,
                "tokens_to_advance": tokens_to_advance,
                "is_generate_step": is_generate_step,
                **_phase3_step_trace_fields(result),
            }
            if result.error_code is not None:
                abort_event = manager.abort_request(
                    request_id,
                    error_code=str(result.error_code),
                    error_message=result.error_message,
                )
                write_trace_event(
                    "dispatch_lifecycle_abort",
                    request_id=abort_event.request_id,
                    step_id=step_id,
                    accepted=abort_event.accepted,
                    error_code=result.error_code,
                    error_message=result.error_message,
                )
                write_important_log(
                    "error",
                    request_id=request_id,
                    step_id=step_id,
                    error_code=result.error_code,
                    error=result.error_message,
                )
                continue
            if is_generate_step and result.sparse_diff is None:
                error_code = "DiffMissing"
                error_message = "domain did not return sparse diff for generate step"
                abort_event = manager.abort_request(
                    request_id,
                    error_code=error_code,
                    error_message=error_message,
                )
                step_traces_by_request[request_id]["error_code"] = error_code
                step_traces_by_request[request_id]["error_message"] = error_message
                write_trace_event(
                    "dispatch_lifecycle_abort",
                    request_id=abort_event.request_id,
                    step_id=step_id,
                    accepted=abort_event.accepted,
                    error_code=error_code,
                    error_message=error_message,
                )
                write_important_log(
                    "error",
                    request_id=request_id,
                    step_id=step_id,
                    error_code=error_code,
                    error=error_message,
                )
                continue
            if result.sparse_diff is not None:
                diffs_by_request_id[request_id] = result.sparse_diff
                # Native sparse execution consumes the same compact diff
                # through its static provider. The synchronous Phase1 hook
                # has no versioned async publisher, so mirror it here.
                _ASYNC_DIFF_PROVIDER.set_diff(request_id, result.sparse_diff)

    skipped_request_ids = [
        request_id for request_id in scheduled_request_ids if request_id not in set(request_ids)
    ]
    if request_ids:
        dispatch_record = _DISPATCH_REGISTRY.register(
            scheduler_output=scheduler_output,
            request_ids=request_ids,
            diffs_by_request_id=diffs_by_request_id,
            step_id=step_id,
            dispatch_id=sync_dispatch_id,
        )
        dispatch_id = dispatch_record.dispatch_id if dispatch_record is not None else None
        if not use_async:
            for request_id in diffs_by_request_id:
                _register_legacy_step(request_id, step_id, dispatch_id)
        _phase2_debug(
            "dispatch_registry_attached",
            scheduler_output_id=id(scheduler_output),
            step_id=step_id,
            dispatch_id=dispatch_id,
            request_ids=request_ids,
        )
        if use_async:
            optimized_jobs: list[_AsyncJob] = []
            for (
                session,
                manager,
                request_id,
                async_step_id,
                tokens_to_advance,
                is_generate_step,
                proposal_token_ids,
            ) in async_jobs:
                async_args = (
                    session,
                    manager,
                    request_id,
                    async_step_id,
                    dispatch_id,
                    tokens_to_advance,
                    is_generate_step,
                    proposal_token_ids,
                )
                if optimized:
                    if dispatch_id is None:
                        raise RuntimeError("optimized async dispatch requires a dispatch id")
                    if proposal_token_ids is None:
                        _reserve_worker_proposal(
                            step_id=async_step_id,
                            dispatch_id=int(dispatch_id),
                            request_id=request_id,
                            capacity=tokens_to_advance - 1,
                        )
                    runtime = versioned_async_runtime()
                    runtime.store.reserve(
                        _async_diff_key(
                            session, request_id, async_step_id, int(dispatch_id)
                        ),
                        is_generate_step=is_generate_step,
                    )
                    optimized_jobs.append(async_args)
                else:
                    _async_run_step(*async_args)
            if optimized_jobs:
                _queue_versioned_batch(runtime=runtime, jobs=optimized_jobs)
        trace_event_name = "dispatch_lifecycle_sessions_async" if use_async else "dispatch_lifecycle_sessions"
        trace_data: dict[str, object] = {
            "step_id": step_id,
            "dispatch_id": dispatch_id,
            "dispatch_mode": "async" if use_async else "sync",
            "scheduled_request_ids": scheduled_request_ids,
            "request_ids": request_ids,
            "skipped_request_ids": skipped_request_ids,
            "tokens_to_advance_by_request": tokens_to_advance_by_request,
            "is_generate_step_by_request": is_generate_step_by_request,
        }
        if not use_async:
            trace_data.update({
                "cache_reports_main_by_request": cache_reports_main_by_request,
                "cache_reports_domain_by_request": cache_reports_domain_by_request,
                "step_traces_by_request": step_traces_by_request,
                "diff_request_ids": sorted(diffs_by_request_id),
            })
        for rid in request_ids:
            latency.mark("main.dispatch.end", request_id=rid, step_id=step_id, dispatch_id=dispatch_id)
        write_trace_event(trace_event_name, **trace_data)
    return dispatched


def _register_legacy_step(
    request_id: str, step_id: int, dispatch_id: int | None,
) -> None:
    if dispatch_id is None:
        raise RuntimeError(f"legacy dispatch missing identity for {request_id}")
    with _COORDINATOR_LOCK:
        if request_id in _COORDINATOR_LEGACY_COMMIT_FAILURES:
            raise RuntimeError(_COORDINATOR_LEGACY_COMMIT_FAILURES[request_id])
        if _COORDINATOR_LAST_EXPECTS_COMMIT.get(request_id, False):
            raise RuntimeError(f"uncommitted Main step for {request_id}")
        _COORDINATOR_LEGACY_REQUESTS.add(request_id)
        _COORDINATOR_LAST_EXPECTS_COMMIT[request_id] = True
        _COORDINATOR_LAST_KEY[request_id] = (step_id, int(dispatch_id))


def _run_legacy_step(session: object, *, request_id: str, **step):
    with _COORDINATOR_LOCK:
        if request_id in _COORDINATOR_LEGACY_COMMIT_FAILURES:
            raise RuntimeError(_COORDINATOR_LEGACY_COMMIT_FAILURES[request_id])
        event = None
        if _COORDINATOR_LAST_EXPECTS_COMMIT.get(request_id, False):
            if request_id not in _COORDINATOR_LEGACY_REQUESTS:
                raise RuntimeError(f"versioned commit cannot use legacy dispatch: {request_id}")
            event = _COORDINATOR_COMMITS.get(request_id)
            if event is None:
                raise RuntimeError(
                    f"Main commit missing before next Domain advance: {request_id}"
                )
        # Domain applies the prior commit before computing the next diff in the
        # same RPC. Keep it pending until both canonical ack and ledger succeed.
        try:
            result = session.run_step(
                request_id=request_id, **step,
                **({"previous_event": event} if event is not None else {}),
            )
        except Exception as exc:
            if event is not None:
                error = f"Domain commit failed for {request_id}: {type(exc).__name__}: {exc}"
                _COORDINATOR_LEGACY_COMMIT_FAILURES[request_id] = error
                latency.mark("main.transaction.error", request_id=request_id, error=type(exc).__name__)
                latency.flush()
                raise RuntimeError(error) from exc
            raise
        if event is not None:
            if result.error_code is not None:
                error = (
                    f"Domain commit failed for {request_id}: "
                    f"{result.error_code}: {result.error_message}"
                )
                _COORDINATOR_LEGACY_COMMIT_FAILURES[request_id] = error
                raise RuntimeError(error)
            _COORDINATOR_COMMITS.pop(request_id)
            _COORDINATOR_LAST_EXPECTS_COMMIT[request_id] = False
        return result


def _async_run_step(
    session: object,
    manager: object,
    request_id: str,
    step_id: int,
    dispatch_id: int | None,
    tokens_to_advance: int,
    is_generate_step: bool,
    proposal_token_ids: tuple[int, ...],
) -> None:
    """Execute the legacy caller-thread step and store its diff."""
    started_s = time.time()
    write_trace_event(
        "async_run_step_start",
        request_id=request_id,
        step_id=step_id,
        dispatch_id=dispatch_id,
        dispatch_mode="async",
        tokens_to_advance=tokens_to_advance,
        is_generate_step=is_generate_step,
        async_started_ts_s=started_s,
    )
    try:
        step_started = time.perf_counter()
        result = _run_legacy_step(session,
            request_id=request_id,
            step_id=step_id,
            tokens_to_advance=tokens_to_advance,
            is_generate_step=is_generate_step,
            register_sparse_diff=False,
            proposal_token_ids=proposal_token_ids,
            dispatch_id=int(dispatch_id),
        )
    except Exception as exc:
        error_code = "AsyncRunStepError"
        error_message = str(exc)
        write_trace_event(
            "async_run_step_error",
            request_id=request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            dispatch_mode="async",
            tokens_to_advance=tokens_to_advance,
            is_generate_step=is_generate_step,
            async_started_ts_s=started_s,
            async_duration_ms=(time.time() - started_s) * 1000.0,
            error_code=error_code,
            error=error_message,
        )
        write_important_log(
            "error",
            request_id=request_id,
            step_id=step_id,
            error_code=error_code,
            error=error_message,
        )
        _abort_request_after_async_error(
            manager=manager,
            request_id=request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            error_code=error_code,
            error_message=error_message,
        )
        raise

    done_s = time.time()
    write_trace_event(
        "async_run_step_result",
        request_id=request_id,
        step_id=step_id,
        dispatch_id=dispatch_id,
        dispatch_mode="async",
        tokens_to_advance=tokens_to_advance,
        is_generate_step=is_generate_step,
        async_started_ts_s=started_s,
        async_done_ts_s=done_s,
        async_duration_ms=(done_s - started_s) * 1000.0,
        error_code=result.error_code,
        error_message=result.error_message,
        has_diff=result.sparse_diff is not None,
        **_phase3_step_trace_fields(result),
    )

    if result.error_code is not None:
        _abort_request_after_async_error(
            manager=manager,
            request_id=request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            error_code=str(result.error_code),
            error_message=result.error_message,
        )
        return

    if is_generate_step and result.sparse_diff is None:
        error_code = "DiffMissing"
        error_message = "domain did not return sparse diff for generate step"
        write_trace_event(
            "async_run_step_error",
            request_id=request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            dispatch_mode="async",
            tokens_to_advance=tokens_to_advance,
            is_generate_step=is_generate_step,
            async_started_ts_s=started_s,
            async_duration_ms=(time.time() - started_s) * 1000.0,
            error_code=error_code,
            error=error_message,
        )
        write_important_log(
            "error",
            request_id=request_id,
            step_id=step_id,
            error_code=error_code,
            error=error_message,
        )
        _abort_request_after_async_error(
            manager=manager,
            request_id=request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            error_code=error_code,
            error_message=error_message,
        )
        return

    speed_span(request_id, "async_domain_step", (time.perf_counter() - step_started) * 1000.0)
    if is_generate_step:
        _register_legacy_step(request_id, step_id, dispatch_id)
    if result.sparse_diff is not None:
        _ASYNC_DIFF_PROVIDER.set_diff(request_id, result.sparse_diff)


def _versioned_async_run_batch(
    jobs: list[_AsyncJob],
    previous_events: dict[str, MainTokenCommitEvent],
    terminal_finish_reasons: dict[str, str] | None = None,
) -> None:
    runtime = versioned_async_runtime()
    terminal_finish_reasons = terminal_finish_reasons or {}
    _phase2_debug(
        "async_batch_start",
        jobs=[
            {
                "request_id": job[2],
                "step_id": job[3],
                "dispatch_id": job[4],
                "is_generate_step": job[6],
            }
            for job in jobs
        ],
    )
    write_important_log(
        "async_batch_start",
        request_ids=",".join(job[2] for job in jobs),
        step_id=jobs[0][3],
        dispatch_id=jobs[0][4],
    )
    started_s = time.time()
    started_perf = time.perf_counter()
    try:
        resolved_jobs: list[_AsyncJob] = []
        for job in jobs:
            proposal_token_ids = job[7]
            tokens_to_advance = job[5]
            if proposal_token_ids is None:
                if os.getenv("MM_INFER_LLAMA_SPARSE_MAIN") == "1":
                    # Native llama.cpp execution has no vLLM speculative
                    # proposal producer.  Treat the absent proposal as an
                    # empty tuple and preserve EngineCore's scheduled width;
                    # waiting for WorkerProposalOperation here deadlocks the
                    # Phase3 transaction before advance_batch is called.
                    proposal_token_ids = ()
                else:
                    proposal_token_ids = yield WorkerProposalOperation(
                        step_id=job[3],
                        dispatch_id=job[4],
                        request_id=job[2],
                    )
                    # ngram-gpu may trim unmatched placeholder slots. The exact
                    # Domain target width follows the valid GPU proposal, not
                    # the optimistic placeholder capacity authored by EngineCore.
                    tokens_to_advance = len(proposal_token_ids) + 1
                    _phase2_debug(
                        "worker_proposal_resolved",
                        request_id=job[2],
                        step_id=job[3],
                        dispatch_id=job[4],
                        proposal_count=len(proposal_token_ids),
                        tokens_to_advance=tokens_to_advance,
                    )
            resolved_jobs.append(
                (
                    job[0],
                    job[1],
                    job[2],
                    job[3],
                    job[4],
                    tokens_to_advance,
                    job[6],
                    proposal_token_ids,
                )
            )
        jobs = resolved_jobs
        grouped: dict[
            tuple[int, str],
            list[_AsyncJob],
        ] = {}
        for job in jobs:
            session = job[0]
            grouped.setdefault(
                (id(session.domain_client), str(session.domain_id)), []
            ).append(job)
        results: dict[str, object] = {}
        for domain_jobs in grouped.values():
            write_important_log(
                "async_domain_call_start",
                request_ids=",".join(job[2] for job in domain_jobs),
                step_id=domain_jobs[0][3],
                dispatch_id=domain_jobs[0][4],
                item_count=len(domain_jobs),
            )
            batch_items = [
                MainDataPlaneBatchItem(
                    session=session,
                    request_id=request_id,
                    step_id=step_id,
                    dispatch_id=dispatch_id,
                    tokens_to_advance=tokens_to_advance,
                    is_generate_step=is_generate_step,
                    previous_event=previous_events.get(request_id),
                    finish_reason=terminal_finish_reasons.get(request_id, ""),
                    proposal_token_ids=proposal_token_ids,
                )
                for (
                    session,
                    _manager,
                    request_id,
                    step_id,
                    dispatch_id,
                    tokens_to_advance,
                    is_generate_step,
                    proposal_token_ids,
                ) in domain_jobs
            ]
            results.update((yield from advance_domain_batch_transaction(batch_items)))
            write_important_log(
                "async_domain_call_end",
                request_ids=",".join(job[2] for job in domain_jobs),
                step_id=domain_jobs[0][3],
                dispatch_id=domain_jobs[0][4],
                result_count=len(results),
            )
        _phase2_debug(
            "async_batch_domain_result",
            results={
                request_id: {
                    "error_code": result.error_code,
                    "has_diff": result.sparse_diff is not None,
                }
                for request_id, result in results.items()
            },
        )
        write_important_log(
            "async_batch_domain_result",
            request_ids=",".join(results),
            step_id=jobs[0][3],
            dispatch_id=jobs[0][4],
            result_summary=repr({
                rid: (getattr(result, "error_code", ""),
                      getattr(result, "sparse_diff", None) is not None)
                for rid, result in results.items()
            }),
        )

        for (
            _session,
            manager,
            request_id,
            step_id,
            dispatch_id,
            _tokens_to_advance,
            is_generate_step,
            _proposal_token_ids,
        ) in jobs:
            key = _async_diff_key(_session, request_id, step_id, dispatch_id)
            result = results[request_id]
            terminal_finish_reason = terminal_finish_reasons.get(request_id)
            if result.error_code is not None:
                if terminal_finish_reason is not None:
                    _complete_precommitted_terminal(
                        request_id,
                        error=(
                            f"{result.error_code}: {result.error_message}"
                        ).strip(),
                    )
                    continue
                if result.error_code == "DispatchCancelled":
                    accepted = runtime.store.publish_cancelled(key)
                    write_trace_event(
                        "versioned_async_batch_entry_result",
                        request_id=request_id,
                        step_id=step_id,
                        dispatch_id=dispatch_id,
                        dispatch_mode="async_versioned_batch",
                        is_generate_step=is_generate_step,
                        has_diff=False,
                        cancelled=True,
                        accepted=accepted,
                    )
                    continue
                error_message = (
                    f"AsyncRunStepError: {request_id}: "
                    f"{result.error_code}: {result.error_message}"
                )
                _abort_request_after_async_error(
                    manager=manager,
                    request_id=request_id,
                    step_id=step_id,
                    dispatch_id=dispatch_id,
                    error_code="AsyncRunStepError",
                    error_message=error_message,
                )
                accepted = runtime.store.publish_error(key, error_message)
                write_trace_event(
                    "versioned_async_batch_entry_error",
                    request_id=request_id,
                    step_id=step_id,
                    dispatch_id=dispatch_id,
                    dispatch_mode="async_versioned_batch",
                    error=error_message,
                    accepted=accepted,
                )
                write_important_log(
                    "error",
                    request_id=request_id,
                    step_id=step_id,
                    error_code="AsyncRunStepError",
                    error=error_message,
                )
                continue
            if terminal_finish_reason is not None:
                # Publish final cumulative work before lifecycle_finish emits its
                # request summary; the terminal result is otherwise lost.
                write_trace_event(
                    "versioned_async_batch_entry_result",
                    request_id=request_id,
                    step_id=step_id,
                    dispatch_id=dispatch_id,
                    dispatch_mode="async_versioned_batch",
                    is_generate_step=is_generate_step,
                    has_diff=False,
                    cancelled=True,
                    accepted=True,
                    terminal=True,
                    **_phase3_step_trace_fields(result),
                )
                _complete_precommitted_terminal(request_id)
                continue
            if is_generate_step:
                if result.sparse_diff is None:
                    raise RuntimeError(
                        f"{request_id}: DiffMissing: domain did not return sparse diff"
                    )
                accepted = runtime.store.publish_diff(
                    key,
                    result.sparse_diff,
                    result.verification_bundle,
                )
                # Native llama.cpp consumes the historical static provider at
                # the executor boundary. Mirror the versioned result there;
                # the canonical ledger and versioned store remain authoritative.
                _ASYNC_DIFF_PROVIDER.set_diff(request_id, result.sparse_diff)
            else:
                accepted = runtime.store.publish_complete(key)
            _phase2_debug(
                "async_batch_published",
                request_id=request_id,
                step_id=step_id,
                dispatch_id=dispatch_id,
                is_generate_step=is_generate_step,
                accepted=accepted,
                key=repr(key),
            )
            write_trace_event(
                "versioned_async_batch_entry_result",
                request_id=request_id,
                step_id=step_id,
                dispatch_id=dispatch_id,
                dispatch_mode="async_versioned_batch",
                is_generate_step=is_generate_step,
                has_diff=result.sparse_diff is not None,
                cancelled=False,
                accepted=accepted,
                **_phase3_step_trace_fields(result),
            )
        write_trace_event(
            "versioned_async_batch_result",
            request_ids=[job[2] for job in jobs],
            step_id=jobs[0][3],
            dispatch_id=jobs[0][4],
            domain_batch_count=len(grouped),
            async_duration_ms=(time.time() - started_s) * 1000.0,
        )
        recorder = performance_recorder()
        if recorder is not None:
            duration_ms = (time.perf_counter() - started_perf) * 1000.0
            for job in jobs:
                recorder.record_span(
                    "dispatch_cycle",
                    duration_ms,
                    request_id=job[2],
                    step_id=job[3],
                    dispatch_id=job[4],
                )
    except Exception as exc:
        error_message = f"AsyncRunStepError: {exc}"
        write_important_log(
            "async_batch_error",
            request_ids=",".join(job[2] for job in jobs),
            step_id=jobs[0][3],
            dispatch_id=jobs[0][4],
            error=error_message,
        )
        _phase2_debug(
            "async_batch_exception",
            error=error_message,
            jobs=[job[2] for job in jobs],
        )
        for job in jobs:
            _discard_worker_proposal((job[3], job[4], job[2]))
            if job[2] in terminal_finish_reasons:
                _complete_precommitted_terminal(
                    job[2], error=error_message
                )
                continue
            _abort_request_after_async_error(
                manager=job[1],
                request_id=job[2],
                step_id=job[3],
                dispatch_id=job[4],
                error_code="AsyncRunStepError",
                error_message=error_message,
            )
        write_trace_event(
            "versioned_async_batch_error",
            request_ids=[job[2] for job in jobs],
            step_id=jobs[0][3],
            dispatch_id=jobs[0][4],
            dispatch_mode="async_versioned_batch",
            error=error_message,
            async_duration_ms=(time.time() - started_s) * 1000.0,
        )
        # The native caller drains this transaction. Preserve the actual
        # exception/traceback instead of completing a failed future normally.
        raise


def _async_diff_key(
    session: object,
    request_id: str,
    step_id: int,
    dispatch_id: int,
) -> AsyncDiffKey:
    build_key = getattr(session, "async_diff_key", None)
    if callable(build_key):
        return build_key(request_id, step_id, dispatch_id)
    return AsyncDiffKey(request_id, step_id, dispatch_id)


def _complete_precommitted_terminal(
    request_id: str,
    *,
    error: str = "",
) -> None:
    with _COORDINATOR_LOCK:
        marker = _COORDINATOR_PRECOMMITTED.get(request_id)
        if marker is None:
            return
        marker["error"] = error
        marker["done"].set()


def _queue_versioned_batch(
    *,
    runtime: object,
    jobs: list[_AsyncJob],
) -> None:
    previous_events: dict[str, MainTokenCommitEvent] = {}
    expected_commits: dict[str, tuple[int, int]] = {}
    missing: set[str] = set()
    idle_commits: list[
        tuple[object, str, MainTokenCommitEvent, dict[str, Any], bool]
    ] = []
    batch_key = (jobs[0][3], jobs[0][4])
    with _COORDINATOR_LOCK:
        current_request_ids = {job[2] for job in jobs}
        manager = jobs[0][1]
        for idle_request_id in list(_COORDINATOR_COMMITS):
            if (
                idle_request_id in current_request_ids
                or not _COORDINATOR_LAST_EXPECTS_COMMIT.get(idle_request_id, False)
            ):
                continue
            idle_session = manager.session_for(idle_request_id)
            if idle_session is None:
                continue
            idle_event = _COORDINATOR_COMMITS.pop(idle_request_id)
            terminal = idle_session.commit_reaches_completion_limit(idle_event)
            marker = {
                "done": threading.Event(),
                "error": "",
                "terminal": terminal,
            }
            _COORDINATOR_PRECOMMITTED[idle_request_id] = marker
            _COORDINATOR_LAST_EXPECTS_COMMIT[idle_request_id] = False
            idle_commits.append(
                (idle_session, idle_request_id, idle_event, marker, terminal)
            )
        for job in jobs:
            request_id, step_id, dispatch_id, is_generate_step = (
                job[2], job[3], job[4], job[6]
            )
            marker = _COORDINATOR_PRECOMMITTED.get(request_id)
            if marker is not None and marker["done"].is_set():
                _COORDINATOR_PRECOMMITTED.pop(request_id, None)
            if _COORDINATOR_LAST_EXPECTS_COMMIT.get(request_id, False):
                expected = _COORDINATOR_LAST_KEY[request_id]
                expected_commits[request_id] = expected
                event = _COORDINATOR_COMMITS.pop(request_id, None)
                if event is None:
                    missing.add(request_id)
                else:
                    received = (int(event.step_id or 0), int(event.dispatch_id or 0))
                    if received != expected:
                        raise RuntimeError(
                            f"commit key mismatch for {request_id}: expected={expected} received={received}"
                        )
                    previous_events[request_id] = event
            _COORDINATOR_LAST_EXPECTS_COMMIT[request_id] = is_generate_step
            _COORDINATOR_LAST_KEY[request_id] = (step_id, dispatch_id)
        if missing:
            _COORDINATOR_BATCHES[batch_key] = {
                "jobs": jobs,
                "missing": missing,
                "previous_events": previous_events,
                "expected_commits": expected_commits,
                "terminal_finish_reasons": {},
            }
    for idle_session, idle_request_id, idle_event, marker, terminal in idle_commits:
        try:
            result = (
                idle_session.finish_with_commit(idle_event, finish_reason="length")
                if terminal
                else idle_session.commit_without_next(idle_event)
            )
            if result.error_code is not None:
                marker["error"] = (
                    f"{result.error_code}: {result.error_message}".strip()
                )
        except Exception as exc:
            marker["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            marker["done"].set()
        write_trace_event(
            "coordinator_idle_commit",
            request_id=idle_request_id,
            step_id=idle_event.step_id,
            dispatch_id=idle_event.dispatch_id,
            error=marker["error"],
            terminal=terminal,
        )
        if marker["error"]:
            raise RuntimeError(
                f"idle commit failed for {idle_request_id}: {marker['error']}"
            )
    if not missing:
        runtime.submit(_versioned_async_run_batch, jobs, previous_events,
                       request_ids=[job[2] for job in jobs])
    write_important_log(
        "async_batch_queued",
        request_ids=",".join(job[2] for job in jobs),
        step_id=batch_key[0],
        dispatch_id=batch_key[1],
        dispatched=str(not missing).lower(),
    )
    write_trace_event(
        "coordinator_batch",
        request_ids=[job[2] for job in jobs],
        step_id=batch_key[0],
        dispatch_id=batch_key[1],
        dispatched=not missing,
        waiting_for_commit_request_ids=sorted(missing),
    )


def record_coordinated_commit(
    event: MainTokenCommitEvent,
    *,
    terminal: bool = False,
    finish_reason: str = "",
) -> bool:
    ready: tuple[
        list[_AsyncJob],
        dict[str, MainTokenCommitEvent],
        dict[str, str],
    ] | None = None
    terminal_job: _AsyncJob | None = None
    matched = False
    with _COORDINATOR_LOCK:
        if not _COORDINATOR_LAST_EXPECTS_COMMIT.get(event.request_id, False):
            write_trace_event(
                "coordinator_commit_ignored",
                request_id=event.request_id,
                step_id=event.step_id,
                dispatch_id=event.dispatch_id,
                reason="step_does_not_expect_commit",
            )
            return False
        if event.request_id in _COORDINATOR_COMMITS:
            raise RuntimeError(
                f"duplicate coordinated commit for request {event.request_id}"
            )
        if event.request_id in _COORDINATOR_LEGACY_REQUESTS:
            expected = _COORDINATOR_LAST_KEY[event.request_id]
            received = (int(event.step_id or 0), int(event.dispatch_id or 0))
            if received != expected:
                raise RuntimeError(
                    f"commit key mismatch for {event.request_id}: "
                    f"expected={expected} received={received}"
                )
            _COORDINATOR_COMMITS[event.request_id] = event
            latency.mark("main.sample", request_id=event.request_id, step_id=event.step_id, dispatch_id=event.dispatch_id, terminal=terminal)
            write_trace_event(
                "coordinator_commit",
                request_id=event.request_id,
                step_id=event.step_id,
                dispatch_id=event.dispatch_id,
                joined_slice=False,
                terminal=terminal,
            )
            return True
        matched_key: tuple[int, int] | None = None
        for batch_key, pending in _COORDINATOR_BATCHES.items():
            if event.request_id in pending["missing"]:
                matched = True
                expected = pending["expected_commits"].get(event.request_id)
                received = (int(event.step_id or 0), int(event.dispatch_id or 0))
                if expected is not None and received != expected:
                    raise RuntimeError(
                        f"commit key mismatch for {event.request_id}: expected={expected} received={received}"
                    )
                pending["missing"].remove(event.request_id)
                pending["previous_events"][event.request_id] = event
                if terminal:
                    terminal_job = next(
                        job
                        for job in pending["jobs"]
                        if job[2] == event.request_id
                    )
                    pending["terminal_finish_reasons"][event.request_id] = (
                        finish_reason or "finished"
                    )
                    _COORDINATOR_PRECOMMITTED[event.request_id] = {
                        "done": threading.Event(),
                        "error": "",
                        "terminal": True,
                    }
                    _COORDINATOR_LAST_EXPECTS_COMMIT[event.request_id] = False
                if not pending["missing"]:
                    matched_key = batch_key
                    ready = (
                        pending["jobs"],
                        pending["previous_events"],
                        pending["terminal_finish_reasons"],
                    )
                break
        if matched_key is not None:
            _COORDINATOR_BATCHES.pop(matched_key, None)
        elif not matched:
            _COORDINATOR_COMMITS[event.request_id] = event
    runtime = versioned_async_runtime()
    if terminal_job is not None:
        accepted = runtime.store.publish_cancelled(
            _async_diff_key(
                terminal_job[0],
                terminal_job[2],
                terminal_job[3],
                terminal_job[4],
            )
        )
        write_trace_event(
            "coordinator_terminal_slice_cancelled",
            request_id=event.request_id,
            step_id=terminal_job[3],
            dispatch_id=terminal_job[4],
            accepted=accepted,
        )
    if ready is not None:
        runtime.submit(
            _versioned_async_run_batch,
            ready[0],
            ready[1],
            ready[2],
            request_ids=[job[2] for job in ready[0]],
        )
        write_trace_event(
            "coordinator_commit",
            request_id=event.request_id,
            step_id=event.step_id,
            dispatch_id=event.dispatch_id,
            joined_slice=True,
        )
        return True
    write_trace_event(
        "coordinator_commit",
        request_id=event.request_id,
        step_id=event.step_id,
        dispatch_id=event.dispatch_id,
        joined_slice=matched,
        terminal=terminal,
    )
    return matched


def require_legacy_terminal_commit(request_id: str) -> None:
    with _COORDINATOR_LOCK:
        if request_id in _COORDINATOR_LEGACY_COMMIT_FAILURES:
            raise RuntimeError(_COORDINATOR_LEGACY_COMMIT_FAILURES[request_id])
        if (
            request_id in _COORDINATOR_LEGACY_REQUESTS
            and _COORDINATOR_LAST_EXPECTS_COMMIT.get(request_id, False)
            and request_id not in _COORDINATOR_COMMITS
        ):
            raise RuntimeError(
                f"final Main commit missing for Domain request {request_id}"
            )


def take_terminal_commit(request_id: str) -> MainTokenCommitEvent | None:
    with _COORDINATOR_LOCK:
        event = _COORDINATOR_COMMITS.pop(request_id, None)
        if event is not None and request_id in _COORDINATOR_LEGACY_REQUESTS:
            _COORDINATOR_LAST_EXPECTS_COMMIT[request_id] = False
        return event


def wait_for_pending_dispatch(
    request_id: str,
    timeout_s: float = 10.0,
) -> bool:
    with _COORDINATOR_LOCK:
        key = (
            _COORDINATOR_LAST_KEY.get(request_id)
            if _COORDINATOR_LAST_EXPECTS_COMMIT.get(request_id, False)
            else None
        )
    if key is None:
        return False
    provider = versioned_async_runtime().store.bound(
        step_id=key[0],
        dispatch_id=key[1],
    )
    settled = provider.wait_until_settled(request_id, timeout_s)
    write_trace_event(
        "coordinator_terminal_dispatch_wait",
        request_id=request_id,
        step_id=key[0],
        dispatch_id=key[1],
        settled=settled,
    )
    return settled


def take_precommitted_terminal(
    request_id: str,
    timeout_s: float = 10.0,
) -> str | None:
    with _COORDINATOR_LOCK:
        marker = _COORDINATOR_PRECOMMITTED.get(request_id)
    if marker is None:
        return None
    versioned_async_runtime().drain_request(request_id, timeout_s)
    if not marker["done"].wait(timeout_s):
        raise TimeoutError(f"timed out waiting for idle commit: {request_id}")
    with _COORDINATOR_LOCK:
        marker = _COORDINATOR_PRECOMMITTED.pop(request_id, marker)
    if marker["error"]:
        raise RuntimeError(
            f"idle commit failed for {request_id}: {marker['error']}"
        )
    return "finished" if marker.get("terminal") else "committed"


def cleanup_coordinated_request(request_id: str) -> None:
    with _COORDINATOR_LOCK:
        _FAILED_REQUESTS.pop(request_id, None)
        _COORDINATOR_LAST_EXPECTS_COMMIT.pop(request_id, None)
        _COORDINATOR_LAST_KEY.pop(request_id, None)
        _COORDINATOR_COMMITS.pop(request_id, None)
        _COORDINATOR_LEGACY_REQUESTS.discard(request_id)
        _COORDINATOR_LEGACY_COMMIT_FAILURES.pop(request_id, None)
        _COORDINATOR_PRECOMMITTED.pop(request_id, None)
        for batch_key, pending in list(_COORDINATOR_BATCHES.items()):
            if any(job[2] == request_id for job in pending["jobs"]):
                _COORDINATOR_BATCHES.pop(batch_key, None)


def _abort_request_after_async_error(
    *, manager: object, request_id: str, step_id: int,
    dispatch_id: int | None, error_code: str, error_message: str,
) -> None:
    from functools import partial
    _queue_failed_request(request_id, partial(
        manager.abort_request, request_id,
        error_code=error_code, error_message=error_message,
    ))
    write_important_log("error", request_id=request_id, step_id=step_id,
                        error_code=error_code, error=error_message)


def _update_session_cache_observation_from_scheduler_output(
    *,
    session: object,
    scheduler_output: object,
    request_id: str,
) -> None:
    protocol_version = int(getattr(session, "protocol_version", 3))
    forced_external = _read_forced_external_cached_tokens_for_request(
        request_id=request_id
    )
    for request in getattr(scheduler_output, "scheduled_new_reqs", []) or []:
        if getattr(request, "req_id", None) != request_id:
            continue
        num_local_cached_tokens = int(getattr(request, "num_local_cached_tokens", 0))
        num_external_cached_tokens = int(
            getattr(request, "num_external_cached_tokens", 0)
        )
        if forced_external is not None:
            num_external_cached_tokens = forced_external
        if num_external_cached_tokens:
            write_trace_event(
                "prefix_cache_external_tokens_observed",
                request_id=request_id,
                num_external_cached_tokens=num_external_cached_tokens,
                reason="guardrail_currently_tracks_local_cache_only",
            )
        if hasattr(session, "update_main_cache_observation"):
            session.update_main_cache_observation(
                num_local_cached_tokens=num_local_cached_tokens,
                num_external_cached_tokens=num_external_cached_tokens,
            )
        _phase2_debug(
            "main_cache_observation",
            request_id=request_id,
            protocol_version=protocol_version,
            num_local_cached_tokens=num_local_cached_tokens,
            num_external_cached_tokens=num_external_cached_tokens,
        )
        return
    if forced_external is not None and hasattr(session, "update_main_cache_observation"):
        session.update_main_cache_observation(num_external_cached_tokens=forced_external)
        write_trace_event(
            "prefix_cache_external_tokens_observed",
            request_id=request_id,
            num_external_cached_tokens=forced_external,
            reason="test_injected_external_cache_tokens",
        )


def _read_forced_external_cached_tokens_for_request(*, request_id: str) -> int | None:
    raw = os.getenv("MM_INFER_PHASE1_FORCE_EXTERNAL_CACHED_TOKENS", "").strip()
    if raw:
        request_map: dict[str, int] = {}
        for part in raw.split(","):
            token = part.strip()
            if not token or ":" not in token:
                continue
            req, value = token.split(":", 1)
            req = req.strip()
            value = value.strip()
            if not req or not value:
                continue
            try:
                request_map[req] = max(0, int(value))
            except ValueError:
                continue
        if request_id in request_map:
            return request_map[request_id]
    default_raw = os.getenv(
        "MM_INFER_PHASE1_FORCE_EXTERNAL_CACHED_TOKENS_DEFAULT", ""
    ).strip()
    if not default_raw:
        return None
    try:
        return max(0, int(default_raw))
    except ValueError:
        return None
