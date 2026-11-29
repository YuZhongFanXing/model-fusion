from __future__ import annotations

import os
import time
import json
from functools import partial

import torch

from mm_infer.main import (
    FusionTimeoutError,
    StaticSparseDiffProvider,
    apply_sparse_diffs_to_logits,
    build_verification_fusion_contexts,
)
from mm_infer.observability import speed_span
from mm_infer.observability import (
    performance_recorder,
    write_important_log,
    write_trace_event,
)
from mm_infer.protocol import SparseDiff
from mm_infer.utils.env import (
    read_float_list_env,
    read_int_list_env,
    read_nonnegative_int_env,
)
from mm_infer.vllm_bridge.dispatch_hook import (
    get_async_diff_provider,
    get_main_dispatch_registry,
    publish_worker_proposals,
    _queue_failed_request,
)
from mm_infer.vllm_bridge.lifecycle_hook import current_main_request_lifecycle_manager
from mm_infer.vllm_bridge.gpu_fusion import (
    apply_sparse_diffs_to_tensor,
    top_logits_by_request,
)
from mm_infer.main.async_diff import versioned_async_runtime


def _phase2_debug(event: str, **fields: object) -> None:
    if os.getenv("MM_INFER_PHASE2_TARGET_DEBUG") != "1":
        return
    print(
        json.dumps(
            {"event": event, "monotonic_s": time.monotonic(), **fields},
            ensure_ascii=True,
            sort_keys=True,
        ),
        flush=True,
    )


def _exact_proposals_from_vllm(
    *,
    scheduler_output: object,
    request_ids: list[str],
    spec_decode_metadata: object | None,
) -> dict[str, tuple[int, ...]]:
    """Resolve exact proposals after the ngram-gpu worker trims placeholders."""

    if spec_decode_metadata is None:
        scheduled = (
            getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
        )
        proposals = {
            request_id: tuple(
                int(token_id) for token_id in scheduled.get(request_id, ())
            )
            for request_id in request_ids
        }
        invalid = [
            request_id
            for request_id, proposal in proposals.items()
            if any(token_id < 0 for token_id in proposal)
        ]
        if invalid:
            raise RuntimeError(
                "speculative proposal placeholders reached fusion without "
                f"SpecDecodeMetadata: request_ids={invalid}"
            )
        return proposals

    counts = [
        int(value) for value in getattr(spec_decode_metadata, "num_draft_tokens")
    ]
    if len(counts) != len(request_ids) or any(count < 0 for count in counts):
        raise RuntimeError(
            "invalid speculative metadata request/count alignment: "
            f"requests={len(request_ids)} counts={counts}"
        )
    draft_token_ids = getattr(spec_decode_metadata, "draft_token_ids")
    if isinstance(draft_token_ids, torch.Tensor):
        flat_ids = [
            int(value)
            for value in draft_token_ids.detach().reshape(-1).cpu().tolist()
        ]
    else:
        flat_ids = [int(value) for value in draft_token_ids]
    if len(flat_ids) != sum(counts):
        raise RuntimeError(
            "speculative metadata draft tensor width mismatch: "
            f"tokens={len(flat_ids)} expected={sum(counts)}"
        )
    if any(token_id < 0 for token_id in flat_ids):
        raise RuntimeError("GPU speculative metadata contains a negative token ID")

    proposals: dict[str, tuple[int, ...]] = {}
    offset = 0
    for request_id, count in zip(request_ids, counts):
        proposals[request_id] = tuple(flat_ids[offset : offset + count])
        offset += count
    return proposals


def apply_from_vllm(
    *,
    scheduler_output: object,
    input_batch: object,
    logits: torch.Tensor,
    spec_decode_metadata: object | None = None,
) -> torch.Tensor:
    req_ids = list(getattr(input_batch, "req_ids", []) or [])
    num_scheduled_tokens = getattr(scheduler_output, "num_scheduled_tokens", {}) or {}
    proposals = _exact_proposals_from_vllm(
        scheduler_output=scheduler_output,
        request_ids=req_ids,
        spec_decode_metadata=spec_decode_metadata,
    )
    registry = get_main_dispatch_registry()
    metadata = registry.metadata_for(scheduler_output)
    step_id = metadata.step_id
    dispatch_id = metadata.dispatch_id
    if step_id is not None and dispatch_id is not None:
        publish_worker_proposals(
            step_id=int(step_id),
            dispatch_id=int(dispatch_id),
            proposals_by_request=proposals,
        )
    contexts = build_verification_fusion_contexts(
        request_ids=req_ids,
        tokens_to_advance_by_request={
            request_id: int(num_scheduled_tokens.get(request_id, 0))
            for request_id in req_ids
        },
        proposals_by_request={
            request_id: proposals.get(request_id, ())
            for request_id in req_ids
        },
        num_draft_tokens=(
            list(getattr(spec_decode_metadata, "num_draft_tokens"))
            if spec_decode_metadata is not None
            else None
        ),
        row_count=int(logits.shape[0]),
    )
    request_filter = os.getenv("MM_INFER_PHASE1_FAKE_DIFF_REQUEST_ID")
    if request_filter:
        contexts = [ctx for ctx in contexts if ctx.request_id == request_filter]
    # The native executor calls this function directly from score_batch and
    # therefore needs to fuse Gateway request IDs as well.  The old vLLM hook
    # path filters these IDs because that path applies fusion in its own hook;
    # applying that filter globally silently turned native Gateway requests
    # into pure Main decoding.
    if os.getenv("MM_INFER_LLAMA_TRANSPORT") != "native":
        contexts = [
            context
            for context in contexts
            if not str(context.request_id).startswith(
                ("chatcmpl-mm-main-", "cmpl-mm-main-")
            )
        ]
    if not contexts:
        return logits

    registry_provider = registry.provider_for(scheduler_output)
    timeout_s = float(os.getenv("MM_INFER_PHASE1_DIFF_TIMEOUT_MS", "50")) / 1000.0
    weight = float(os.getenv("MM_INFER_PHASE1_FUSION_WEIGHT", "1.0"))
    _phase2_debug(
        "fusion_dispatch_metadata",
        scheduler_output_id=id(scheduler_output),
        step_id=step_id,
        dispatch_id=dispatch_id,
        request_ids=[context.request_id for context in contexts],
    )

    async_provider = get_async_diff_provider()
    if os.getenv("MM_INFER_ACCELERATION_MODE") == "optimized":
        manager = current_main_request_lifecycle_manager()
        if step_id is None or dispatch_id is None:
            active_request_ids = [
                context.request_id
                for context in contexts
                if manager is None or manager.session_for(context.request_id) is not None
            ]
            if not active_request_ids:
                write_trace_event(
                    "main_fusion_finished_batch_skipped",
                    request_ids=[context.request_id for context in contexts],
                    reason="missing_dispatch_metadata",
                )
                return logits
            raise RuntimeError("optimized fusion is missing scheduler dispatch metadata")
        registry.pop(int(dispatch_id))
        versioned_provider = versioned_async_runtime().store.bound(
            step_id=int(step_id),
            dispatch_id=int(dispatch_id),
        )
        unreserved_contexts = [
            context
            for context in contexts
            if not versioned_provider.contains(context.request_id)
        ]
        if unreserved_contexts:
            active_request_ids = [
                context.request_id
                for context in unreserved_contexts
                if manager is None or manager.session_for(context.request_id) is not None
            ]
            if active_request_ids:
                raise RuntimeError(
                    "optimized fusion is missing reserved dispatch keys for active requests: "
                    f"{active_request_ids}"
                )
            write_trace_event(
                "main_fusion_finished_contexts_skipped",
                request_ids=[context.request_id for context in unreserved_contexts],
                step_id=step_id,
                dispatch_id=dispatch_id,
            )
            contexts = [
                context
                for context in contexts
                if versioned_provider.contains(context.request_id)
            ]
            if not contexts:
                return logits
        cancelled_contexts = []
        failed_contexts = []
        for context in contexts:
            try:
                _phase2_debug(
                    "fusion_wait_start",
                    request_id=context.request_id,
                    step_id=step_id,
                    dispatch_id=dispatch_id,
                    key=repr(versioned_provider.key(context.request_id)),
                )
                if versioned_provider.wait_was_cancelled(
                    context.request_id, timeout_s
                ):
                    cancelled_contexts.append(context)
                _phase2_debug(
                    "fusion_wait_finish",
                    request_id=context.request_id,
                    step_id=step_id,
                    dispatch_id=dispatch_id,
                    has_diff=versioned_provider.has_diff(context.request_id),
                )
            except FusionTimeoutError as exc:
                # The fixed wheel consumes this queue before scheduler output
                # processing, so this row can never commit an unfused sample.
                # Remote cleanup must not block the GPU worker on a stalled RPC.
                _queue_failed_request(context.request_id)
                if manager is not None:
                    _queue_failed_request(context.request_id, partial(
                        manager.abort_request, context.request_id,
                        error_code="FusionTimeout", error_message=str(exc),
                    ))
                write_trace_event(
                    "main_fusion_request_timeout",
                    request_id=context.request_id,
                    step_id=step_id,
                    dispatch_id=dispatch_id,
                    error=str(exc),
                )
                failed_contexts.append(context)
            except RuntimeError:
                if (
                    manager is not None
                    and manager.session_for(context.request_id) is None
                ):
                    failed_contexts.append(context)
                    continue
                raise
        if failed_contexts:
            write_trace_event(
                "main_fusion_failed_contexts_skipped",
                request_ids=[context.request_id for context in failed_contexts],
                step_id=step_id,
                dispatch_id=dispatch_id,
            )
        if cancelled_contexts:
            write_trace_event(
                "main_fusion_cancelled_contexts_skipped",
                request_ids=[context.request_id for context in cancelled_contexts],
                step_id=step_id,
                dispatch_id=dispatch_id,
            )
        settled_request_ids = {
            context.request_id
            for context in cancelled_contexts + failed_contexts
        }
        if settled_request_ids:
            versioned_provider.close(sorted(settled_request_ids))
            contexts = [
                context
                for context in contexts
                if context.request_id not in settled_request_ids
            ]
            if not contexts:
                return logits
        prefill_contexts = [
            context
            for context in contexts
            if not versioned_provider.is_generate_step(context.request_id)
        ]
        generate_contexts = [
            context
            for context in contexts
            if versioned_provider.is_generate_step(context.request_id)
        ]
        try:
            for context in prefill_contexts:
                versioned_provider.wait_for_completion(context.request_id, timeout_s)
            if not generate_contexts:
                return logits
            _phase2_debug(
                "fusion_apply_start",
                request_ids=[context.request_id for context in generate_contexts],
                step_id=step_id,
                dispatch_id=dispatch_id,
            )
            result = _apply_provider(
                logits=logits,
                contexts=generate_contexts,
                provider=versioned_provider,
                source="async_versioned_provider",
                timeout_s=timeout_s,
                weight=weight,
                step_id=step_id,
                dispatch_id=dispatch_id,
                dispatch_mode="async_versioned",
            )
            _phase2_debug(
                "fusion_apply_finish",
                request_ids=[context.request_id for context in generate_contexts],
                step_id=step_id,
                dispatch_id=dispatch_id,
            )
            return result
        finally:
            versioned_provider.close(
                [context.request_id for context in contexts]
            )
    _debug_assert_async_diff(
        contexts=contexts,
        async_provider=async_provider,
        step_id=step_id,
        dispatch_id=dispatch_id,
    )
    if os.getenv("MM_INFER_PHASE1_ASYNC_DISPATCH") == "1" and dispatch_id is not None:
        return _apply_provider(
            logits=logits,
            contexts=contexts,
            provider=async_provider,
            source="async_provider",
            timeout_s=timeout_s,
            weight=weight,
            step_id=step_id,
            dispatch_id=dispatch_id,
            dispatch_mode="async",
        )

    if registry_provider is not None:
        return _apply_provider(
            logits=logits,
            contexts=contexts,
            provider=registry_provider,
            source="registry",
            timeout_s=timeout_s,
            weight=weight,
            step_id=step_id,
            dispatch_id=dispatch_id,
            dispatch_mode="sync",
        )

    diff = _env_sparse_diff()
    if diff is None:
        return logits

    provider = StaticSparseDiffProvider({ctx.request_id: diff for ctx in contexts})
    return _apply_provider(
        logits=logits,
        contexts=contexts,
        provider=provider,
        source="env_fake",
        timeout_s=timeout_s,
        weight=weight,
        step_id=step_id,
        dispatch_id=dispatch_id,
        dispatch_mode="env_fake",
    )


def _apply_provider(
    *,
    logits: torch.Tensor,
    contexts: list[object],
    provider: object,
    source: str,
    timeout_s: float,
    weight: float,
    step_id: object,
    dispatch_id: object,
    dispatch_mode: str,
) -> torch.Tensor:
    gpu_fusion = os.getenv("MM_INFER_PHASE1_GPU_FUSION") == "1"
    capture_values = (
        os.getenv("MM_INFER_PHASE1_TRACE_DETAIL", "summary") == "debug"
        and os.getenv("MM_INFER_PHASE1_TRACE_LOGIT_VALUES", "1") != "0"
    )
    logits_rows = None if gpu_fusion else logits.detach().cpu().tolist()
    main_tops = (
        top_logits_by_request(logits=logits, contexts=contexts)
        if gpu_fusion and capture_values
        else _top_logits_by_request(logits_rows=logits_rows, contexts=contexts)
        if logits_rows is not None
        else {}
    )
    fusion_started = time.perf_counter()
    wait_start_ts_s = time.time()
    _write_wait_start_traces(
        contexts=contexts,
        provider=provider,
        source=source,
        timeout_s=timeout_s,
        step_id=step_id,
        dispatch_id=dispatch_id,
        dispatch_mode=dispatch_mode,
        wait_start_ts_s=wait_start_ts_s,
    )
    try:
        if gpu_fusion:
            traces = apply_sparse_diffs_to_tensor(
                logits=logits,
                contexts=contexts,
                diff_provider=provider,
                timeout_s=timeout_s,
                weight=weight,
                excluded_token_ids=_excluded_token_ids_from_env(),
                capture_values=capture_values,
            )
        else:
            assert logits_rows is not None
            traces = apply_sparse_diffs_to_logits(
                logits=logits_rows,
                contexts=contexts,
                diff_provider=provider,
                timeout_s=timeout_s,
                weight=weight,
                excluded_token_ids=_excluded_token_ids_from_env(),
            )
    except FusionTimeoutError as exc:
        _write_fusion_error(
            event="main_fusion_diff_wait_timeout",
            contexts=contexts,
            source=source,
            timeout_s=timeout_s,
            step_id=step_id,
            dispatch_id=dispatch_id,
            dispatch_mode=dispatch_mode,
            error=str(exc),
        )
        raise
    except KeyError as exc:
        _write_fusion_error(
            event="main_fusion_diff_missing",
            contexts=contexts,
            source=source,
            timeout_s=timeout_s,
            step_id=step_id,
            dispatch_id=dispatch_id,
            dispatch_mode=dispatch_mode,
            error=str(exc),
        )
        raise RuntimeError(f"missing domain sparse diff before main fusion: {exc}") from exc
    except Exception as exc:
        _write_fusion_error(
            event="main_fusion_diff_error",
            contexts=contexts,
            source=source,
            timeout_s=timeout_s,
            step_id=step_id,
            dispatch_id=dispatch_id,
            dispatch_mode=dispatch_mode,
            error=str(exc),
        )
        raise

    wait_done_ts_s = time.time()
    if gpu_fusion:
        fused_tops = (
            top_logits_by_request(logits=logits, contexts=contexts)
            if capture_values
            else {}
        )
    else:
        assert logits_rows is not None
        fused_tops = _top_logits_by_request(logits_rows=logits_rows, contexts=contexts)
        _write_back_logits_optimized(logits=logits, logits_rows=logits_rows)
    _write_wait_done_traces(
        traces=traces,
        source=source,
        timeout_s=timeout_s,
        step_id=step_id,
        dispatch_id=dispatch_id,
        dispatch_mode=dispatch_mode,
        wait_start_ts_s=wait_start_ts_s,
        wait_done_ts_s=wait_done_ts_s,
        provider=provider,
    )
    _write_fusion_traces(
        traces=traces,
        source=source,
        weight=weight,
        timeout_s=timeout_s,
        step_id=step_id,
        dispatch_id=dispatch_id,
        dispatch_mode=dispatch_mode,
        wait_start_ts_s=wait_start_ts_s,
        wait_done_ts_s=wait_done_ts_s,
        provider=provider,
        main_tops=main_tops,
        fused_tops=fused_tops,
    )
    _write_compare_traces(
        traces=traces,
        source=source,
        step_id=step_id,
        dispatch_id=dispatch_id,
        main_tops=main_tops,
        fused_tops=fused_tops,
    )
    recorder = performance_recorder()
    if recorder is not None:
        fusion_duration_ms = (time.perf_counter() - fusion_started) * 1000.0
        for context, trace in zip(contexts, traces):
            recorder.record_span(
                "main_diff_wait",
                float(trace.wait_ms),
                request_id=str(context.request_id),
                step_id=int(step_id or 0),
                dispatch_id=int(dispatch_id or 0),
            )
            recorder.record_span(
                "main_fusion_total",
                fusion_duration_ms,
                request_id=str(context.request_id),
                step_id=int(step_id or 0),
                dispatch_id=int(dispatch_id or 0),
            )
    speed_span(
        str(contexts[0].request_id) if contexts else "",
        "main_fusion_apply",
        (time.perf_counter() - fusion_started) * 1000.0,
    )
    return logits


def _debug_assert_async_diff(
    *,
    contexts: list[object],
    async_provider: object,
    step_id: object,
    dispatch_id: object,
) -> None:
    if os.getenv("MM_INFER_PHASE1_ASYNC_DISPATCH") != "1":
        return
    if step_id is None or dispatch_id is None:
        return
    if not contexts:
        return

    if float(os.getenv("MM_INFER_PHASE1_DEBUG_SLEEP_BEFORE_DIFF_MS", "0")) > 0:
        raise RuntimeError("debug sleeps in the fusion protocol are unsupported")

    if os.getenv("MM_INFER_PHASE1_DEBUG_RAISE_ON_MISSING_DIFF") != "1":
        return

    request_ids = [str(getattr(context, "request_id")) for context in contexts]
    missing_request_ids = [
        request_id
        for request_id in request_ids
        if not async_provider.has_diff(request_id)
    ]
    if not missing_request_ids:
        return

    write_trace_event(
        "main_fusion_missing_async_diff",
        request_ids=request_ids,
        missing_request_ids=missing_request_ids,
        step_id=step_id,
        dispatch_id=dispatch_id,
    )
    raise RuntimeError(
        "missing async domain diff before main fusion: "
        f"request_ids={missing_request_ids}"
    )


def _env_sparse_diff() -> SparseDiff | None:
    token_ids = read_int_list_env("MM_INFER_PHASE1_FAKE_DIFF_TOKEN_IDS")
    deltas = read_float_list_env("MM_INFER_PHASE1_FAKE_DIFF_DELTAS")
    if not token_ids and (single_token := os.getenv("MM_INFER_PHASE1_FAKE_DIFF_TOKEN_ID")):
        token_ids = [int(single_token)]
    if not deltas and (single_delta := os.getenv("MM_INFER_PHASE1_FAKE_DIFF_DELTA")):
        deltas = [float(single_delta)]
    if not token_ids and not deltas:
        return None
    if len(token_ids) != len(deltas):
        raise ValueError(
            "MM_INFER_PHASE1 fake diff token/delta length mismatch: "
            f"token_ids={len(token_ids)} deltas={len(deltas)}"
        )
    return SparseDiff(
        mode="tfs_corrected_delta",
        score_space="log_probs",
        token_ids=token_ids,
        deltas=deltas,
        mask_token_count=len(token_ids),
        payload_bytes=len(token_ids) * 8,
    )


def _excluded_token_ids_from_env() -> set[int]:
    return set(read_int_list_env("MM_INFER_PHASE1_EXCLUDED_TOKEN_IDS"))


def _write_back_logits_optimized(*, logits: torch.Tensor, logits_rows: list[list[float]]) -> None:
    logits.copy_(torch.tensor(logits_rows, dtype=logits.dtype, device=logits.device))


def _write_fusion_traces(
    *,
    traces: list[object],
    source: str,
    weight: float,
    timeout_s: float,
    step_id: object,
    dispatch_id: object,
    dispatch_mode: str,
    wait_start_ts_s: float,
    wait_done_ts_s: float,
    provider: object,
    main_tops: dict[str, tuple[int, float]],
    fused_tops: dict[str, tuple[int, float]],
) -> None:
    for trace in traces:
        main_top = main_tops.get(trace.request_id)
        fused_top = fused_tops.get(trace.request_id)
        diff_token_count = len(trace.token_ids)
        payload_bytes = int(getattr(trace, "payload_bytes", diff_token_count * 8))
        late_diff_waited = _late_diff_waited(
            provider=provider,
            request_id=trace.request_id,
            wait_start_ts_s=wait_start_ts_s,
        )
        sample_limit = read_nonnegative_int_env(
            "MM_INFER_PHASE1_TRACE_TOKEN_SAMPLE_LIMIT",
            32,
        )
        write_trace_event(
            "main_fusion_applied",
            request_id=trace.request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            dispatch_mode=dispatch_mode,
            batch_index=trace.batch_index,
            position_index=getattr(trace, "position_index", 0),
            source=source,
            weight=weight,
            wait_start_ts_s=wait_start_ts_s,
            wait_done_ts_s=wait_done_ts_s,
            wait_budget_ms=timeout_s * 1000.0,
            late_diff_waited=late_diff_waited,
            wait_ms=trace.wait_ms,
            diff_token_count=diff_token_count,
            mask_token_count=getattr(trace, "mask_token_count", diff_token_count),
            payload_bytes=payload_bytes,
            filtered_token_count=getattr(trace, "filtered_token_count", 0),
            special_filtered_count=getattr(trace, "special_filtered_count", 0),
            control_filtered_count=getattr(trace, "control_filtered_count", 0),
            early_exit_reason=getattr(trace, "early_exit_reason", ""),
            effective_vocab_size=getattr(trace, "effective_vocab_size", None),
            main_top_token_id=main_top[0] if main_top is not None else None,
            main_top_logit=main_top[1] if main_top is not None else None,
            fused_top_token_id=fused_top[0] if fused_top is not None else None,
            fused_top_logit=fused_top[1] if fused_top is not None else None,
            changed_top_token=(
                main_top[0] != fused_top[0]
                if main_top is not None and fused_top is not None
                else None
            ),
            token_ids=trace.token_ids,
            applied_token_ids=trace.token_ids,
            domain_returned_token_ids_sample=getattr(
                trace,
                "domain_returned_token_ids",
                trace.token_ids,
            )[:sample_limit],
            filtered_out_token_ids_sample=getattr(
                trace,
                "filtered_out_token_ids",
                [],
            )[:sample_limit],
            sample_limit=sample_limit,
            deltas=trace.deltas,
            before_logits=trace.before_logits,
            after_logits=trace.after_logits,
        )
        write_important_log(
            "merge_applied",
            request_id=trace.request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            dispatch_mode=dispatch_mode,
            source=source,
            diff_tokens=diff_token_count,
            payload_bytes=payload_bytes,
            filtered_tokens=getattr(trace, "filtered_token_count", 0),
            early_exit_reason=getattr(trace, "early_exit_reason", ""),
            weight=weight,
            wait_ms=round(float(trace.wait_ms), 3),
            main_top=main_top[0] if main_top is not None else "",
            fused_top=fused_top[0] if fused_top is not None else "",
            changed=(
                str(main_top[0] != fused_top[0]).lower()
                if main_top is not None and fused_top is not None
                else ""
            ),
        )


def _write_wait_start_traces(
    *,
    contexts: list[object],
    provider: object,
    source: str,
    timeout_s: float,
    step_id: object,
    dispatch_id: object,
    dispatch_mode: str,
    wait_start_ts_s: float,
) -> None:
    for context in contexts:
        request_id = str(getattr(context, "request_id"))
        write_trace_event(
            "main_fusion_wait_start",
            request_id=request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            dispatch_mode=dispatch_mode,
            batch_index=getattr(context, "batch_index", None),
            position_index=getattr(context, "position_index", 0),
            source=source,
            timeout_ms=timeout_s * 1000.0,
            wait_budget_ms=timeout_s * 1000.0,
            wait_start_ts_s=wait_start_ts_s,
            diff_available_before_wait=(
                provider.has_diff(request_id) if hasattr(provider, "has_diff") else None
            ),
            tokens_to_advance=getattr(context, "tokens_to_advance", None),
        )
        write_important_log(
            "domain_wait_start",
            request_id=request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            dispatch_mode=dispatch_mode,
            source=source,
            timeout_ms=round(timeout_s * 1000.0, 3),
            tokens_to_advance=getattr(context, "tokens_to_advance", None),
        )


def _write_wait_done_traces(
    *,
    traces: list[object],
    source: str,
    timeout_s: float,
    step_id: object,
    dispatch_id: object,
    dispatch_mode: str,
    wait_start_ts_s: float,
    wait_done_ts_s: float,
    provider: object,
) -> None:
    for trace in traces:
        late_diff_waited = _late_diff_waited(
            provider=provider,
            request_id=trace.request_id,
            wait_start_ts_s=wait_start_ts_s,
        )
        write_trace_event(
            "main_fusion_wait_done",
            request_id=trace.request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            dispatch_mode=dispatch_mode,
            batch_index=trace.batch_index,
            position_index=getattr(trace, "position_index", 0),
            source=source,
            timeout_ms=timeout_s * 1000.0,
            wait_budget_ms=timeout_s * 1000.0,
            wait_start_ts_s=wait_start_ts_s,
            wait_done_ts_s=wait_done_ts_s,
            late_diff_waited=late_diff_waited,
            wait_ms=trace.wait_ms,
            diff_token_count=len(trace.token_ids),
        )
        write_important_log(
            "domain_wait_done",
            request_id=trace.request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            dispatch_mode=dispatch_mode,
            source=source,
            wait_ms=round(float(trace.wait_ms), 3),
            timeout_ms=round(timeout_s * 1000.0, 3),
            diff_tokens=len(trace.token_ids),
        )


def _write_fusion_error(
    *,
    event: str,
    contexts: list[object],
    source: str,
    timeout_s: float,
    step_id: object,
    dispatch_id: object,
    dispatch_mode: str,
    error: str,
) -> None:
    request_ids = [str(getattr(context, "request_id")) for context in contexts]
    write_trace_event(
        event,
        request_ids=request_ids,
        step_id=step_id,
        dispatch_id=dispatch_id,
        dispatch_mode=dispatch_mode,
        source=source,
        timeout_ms=timeout_s * 1000.0,
        wait_budget_ms=timeout_s * 1000.0,
        fatal=True,
        phase="main_fusion_wait",
        expected_behavior="abort_request",
        error_code=event,
        error_message=error,
        error=error,
    )
    for request_id in request_ids:
        write_important_log(
            "error",
            request_id=request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            dispatch_mode=dispatch_mode,
            source=source,
            error_code=event,
            timeout_ms=round(timeout_s * 1000.0, 3),
            error=error,
        )


def _late_diff_waited(
    *,
    provider: object,
    request_id: str,
    wait_start_ts_s: float,
) -> bool | None:
    if not hasattr(provider, "diff_arrival_ts_s"):
        return False if hasattr(provider, "has_diff") else None
    arrival_ts_s = provider.diff_arrival_ts_s(request_id)
    if arrival_ts_s is None:
        return None
    return float(arrival_ts_s) > float(wait_start_ts_s)


def _top_logits_by_request(
    *,
    logits_rows: list[list[float]],
    contexts: list[object],
) -> dict[str, tuple[int, float]]:
    tops: dict[str, tuple[int, float]] = {}
    for context in contexts:
        batch_index = int(getattr(context, "batch_index"))
        if not 0 <= batch_index < len(logits_rows):
            continue
        row = logits_rows[batch_index]
        if not row:
            continue
        token_id, value = max(enumerate(row), key=lambda item: item[1])
        tops[str(getattr(context, "request_id"))] = (int(token_id), float(value))
    return tops


def _write_compare_traces(
    *,
    traces: list[object],
    source: str,
    step_id: object,
    dispatch_id: object,
    main_tops: dict[str, tuple[int, float]],
    fused_tops: dict[str, tuple[int, float]],
) -> None:
    request_prefix = os.getenv("MM_INFER_PHASE1_COMPARE_REQUEST_PREFIX", "chatcmpl-mmcmp-")
    for trace in traces:
        if request_prefix and not str(trace.request_id).startswith(request_prefix):
            continue
        main_top = main_tops.get(trace.request_id)
        fused_top = fused_tops.get(trace.request_id)
        if main_top is None or fused_top is None:
            continue
        write_trace_event(
            "main_fusion_compare",
            request_id=trace.request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            batch_index=trace.batch_index,
            position_index=getattr(trace, "position_index", 0),
            source=source,
            main_top_token_id=main_top[0],
            main_top_logit=main_top[1],
            fused_top_token_id=fused_top[0],
            fused_top_logit=fused_top[1],
            changed_top_token=main_top[0] != fused_top[0],
            sparse_token_ids=trace.token_ids,
            deltas=trace.deltas,
            before_logits=trace.before_logits,
            after_logits=trace.after_logits,
        )
