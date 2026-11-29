from __future__ import annotations

import json
import os
import time

from mm_infer.main.commit import make_token_commit_event
from mm_infer.observability import write_important_log, write_trace_event
from mm_infer.vllm_bridge.dispatch_hook import (
    get_main_dispatch_registry,
    record_coordinated_commit,
)
from mm_infer.vllm_bridge.lifecycle_hook import current_main_request_lifecycle_manager


def publish_final_from_vllm(
    *,
    scheduler_output: object,
    engine_core_outputs: object,
) -> None:
    """Publish only scheduler-final tokens as canonical Domain commits."""

    outputs = list(getattr(engine_core_outputs, "outputs", []) or [])
    req_ids = [str(getattr(output, "request_id")) for output in outputs]
    if os.getenv("MM_INFER_PHASE2_TARGET_DEBUG") == "1":
        print(
            json.dumps(
                {
                    "event": "final_commit_hook_entry",
                    "monotonic_s": time.monotonic(),
                    "request_ids": req_ids,
                },
                sort_keys=True,
            ),
            flush=True,
        )
    num_scheduled_tokens = getattr(scheduler_output, "num_scheduled_tokens", {}) or {}
    dispatch_metadata = get_main_dispatch_registry().metadata_for(scheduler_output)
    events = []
    finished_by_request: dict[str, bool] = {}
    finish_reasons_by_request: dict[str, str] = {}
    token_rows: dict[str, list[int]] = {}
    seen_request_ids: set[str] = set()
    for output in outputs:
        request_id = str(getattr(output, "request_id"))
        if request_id in seen_request_ids:
            raise RuntimeError(
                f"scheduler final output contains duplicate request {request_id}"
            )
        seen_request_ids.add(request_id)
        request_filter = os.getenv("MM_INFER_PHASE1_FAKE_DIFF_REQUEST_ID")
        if request_filter is not None and request_id != request_filter:
            continue
        tokens_to_advance = int(num_scheduled_tokens.get(request_id, 0))
        if tokens_to_advance <= 0:
            continue
        token_ids = [int(token_id) for token_id in getattr(output, "new_token_ids", [])]
        if any(token_id < 0 for token_id in token_ids):
            raise RuntimeError(
                f"scheduler final output contains invalid token ID for {request_id}"
            )
        token_rows[request_id] = token_ids
        finished = bool(getattr(output, "finished", False))
        finish_reason = getattr(output, "finish_reason", None)
        finished_by_request[request_id] = finished
        finish_reasons_by_request[request_id] = (
            "" if finish_reason is None else str(finish_reason)
        )
        events.append(
            make_token_commit_event(
                request_id=request_id,
                token_ids=token_ids,
                step_id=dispatch_metadata.step_id,
                dispatch_id=dispatch_metadata.dispatch_id,
                tokens_to_advance=tokens_to_advance,
            )
        )

    manager = current_main_request_lifecycle_manager()
    committed_request_ids: list[str] = []
    if manager is not None:
        for event in events:
            session = manager.session_for(event.request_id)
            if session is not None:
                record_coordinated_commit(
                    event,
                    terminal=finished_by_request[event.request_id],
                    finish_reason=finish_reasons_by_request[event.request_id],
                )
                committed_request_ids.append(event.request_id)
                write_important_log(
                    "commit",
                    request_id=event.request_id,
                    step_id=event.step_id,
                    dispatch_id=event.dispatch_id,
                    token_ids=",".join(str(token_id) for token_id in event.token_ids),
                )

    write_trace_event(
        "commit_events",
        event_count=len(events),
        request_ids=[event.request_id for event in events],
        committed_request_ids=committed_request_ids,
        token_ids_by_request={event.request_id: event.token_ids for event in events},
        step_ids_by_request={event.request_id: event.step_id for event in events},
        dispatch_ids_by_request={event.request_id: event.dispatch_id for event in events},
        manager_present=manager is not None,
        input_request_ids=req_ids,
        final_token_rows=token_rows,
        finished_by_request=finished_by_request,
        finish_reasons_by_request=finish_reasons_by_request,
        num_scheduled_tokens={
            str(request_id): int(count)
            for request_id, count in num_scheduled_tokens.items()
        },
    )


def publish_from_vllm(
    *,
    scheduler_output: object,
    input_batch: object,
    sampled_token_ids: object,
) -> None:
    """Legacy worker-hook target retained as raw, non-canonical diagnostics."""

    req_ids = list(getattr(input_batch, "req_ids", []) or [])
    write_trace_event(
        "raw_sample_events",
        request_ids=req_ids,
        sampled_token_rows=_sampled_token_rows(sampled_token_ids),
        num_scheduled_tokens={
            str(request_id): int(count)
            for request_id, count in (
                getattr(scheduler_output, "num_scheduled_tokens", {}) or {}
            ).items()
        },
        canonical=False,
    )


def _sampled_token_rows(sampled_token_ids: object) -> list[list[int]]:
    if hasattr(sampled_token_ids, "detach"):
        values = sampled_token_ids.detach().cpu().tolist()
    else:
        values = sampled_token_ids
    if not values:
        return []
    first = values[0]
    if isinstance(first, list):
        return [[int(token_id) for token_id in row] for row in values]
    return [[int(token_id)] for token_id in values]
