from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .important_log_writer import write_important_log
from .log_policy import should_write_trace_event
from .work_accounting import WorkAccounting


@dataclass
class RequestAggregate:
    request_id: str
    route_type: str = "unknown"
    status: str = "running"
    first_ts_s: float | None = None
    last_ts_s: float | None = None
    dispatch_mode_counts: dict[str, int] = field(default_factory=dict)
    dispatch_count: int = 0
    fusion_count: int = 0
    commit_count: int = 0
    timeout_count: int = 0
    missing_count: int = 0
    fusion_error_count: int = 0
    async_result_count: int = 0
    async_error_count: int = 0
    abort_count: int = 0
    finish_count: int = 0
    wait_ms_total: float = 0.0
    wait_ms_max: float = 0.0
    wait_observation_count: int = 0
    late_diff_waited_count: int = 0
    changed_top_count: int = 0
    filtered_token_count: int = 0
    committed_token_count: int = 0
    work_accounting: WorkAccounting = field(default_factory=WorkAccounting)
    final_error_code: str = ""


_AGGREGATES: dict[str, RequestAggregate] = {}


def observe_trace_event(event: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    request_ids = _request_ids_for_event(event, payload)
    if not request_ids:
        return []
    emitted: list[dict[str, Any]] = []
    ts_s = _float_or_none(payload.get("ts_s")) or time.time()
    for request_id in request_ids:
        aggregate = _AGGREGATES.setdefault(
            request_id,
            RequestAggregate(request_id=request_id),
        )
        if aggregate.first_ts_s is None:
            aggregate.first_ts_s = ts_s
        aggregate.last_ts_s = ts_s
        _apply_event(aggregate, event, payload, request_id=request_id)
        if event in {"lifecycle_abort", "lifecycle_finish"}:
            emitted.append(_build_summary(aggregate))
            _AGGREGATES.pop(request_id, None)
    return emitted


def _apply_event(
    aggregate: RequestAggregate,
    event: str,
    payload: dict[str, Any],
    *,
    request_id: str,
) -> None:
    if event == "lifecycle_open":
        accepted = payload.get("accepted")
        aggregate.route_type = "domain" if accepted is True else "general"
        _set_error(aggregate, payload.get("error_code"))

    elif event == "lifecycle_route_skipped":
        aggregate.route_type = "general"
        _set_error(aggregate, payload.get("reason"))

    elif event in {"dispatch_lifecycle_sessions", "dispatch_lifecycle_sessions_async"}:
        aggregate.dispatch_count += 1
        mode = str(payload.get("dispatch_mode") or _mode_from_dispatch_event(event))
        aggregate.dispatch_mode_counts[mode] = aggregate.dispatch_mode_counts.get(mode, 0) + 1
        step_traces = payload.get("step_traces_by_request") or {}
        if isinstance(step_traces, dict):
            step_trace = step_traces.get(request_id)
            if isinstance(step_trace, dict):
                _set_error(aggregate, step_trace.get("error_code"))
                _observe_step_work(aggregate, step_trace)

    elif event in {"async_run_step_result", "versioned_async_batch_entry_result"}:
        aggregate.async_result_count += 1
        _set_error(aggregate, payload.get("error_code"))
        _observe_step_work(aggregate, payload)

    elif event in {"async_run_step_error", "versioned_async_batch_entry_error"}:
        aggregate.async_error_count += 1
        _set_error(aggregate, payload.get("error_code") or payload.get("error"))

    elif event == "main_fusion_applied":
        aggregate.fusion_count += 1
        wait_ms = _float_or_none(payload.get("wait_ms"))
        if wait_ms is not None:
            aggregate.wait_ms_total += wait_ms
            aggregate.wait_ms_max = max(aggregate.wait_ms_max, wait_ms)
            aggregate.wait_observation_count += 1
        if payload.get("late_diff_waited") is True:
            aggregate.late_diff_waited_count += 1
        if payload.get("changed_top_token") is True:
            aggregate.changed_top_count += 1
        aggregate.filtered_token_count += _int_or_zero(payload.get("filtered_token_count"))

    elif event == "commit_events":
        token_ids_by_request = payload.get("token_ids_by_request") or {}
        committed_request_ids = set(str(item) for item in payload.get("committed_request_ids") or [])
        if request_id in committed_request_ids:
            aggregate.commit_count += 1
            if isinstance(token_ids_by_request, dict):
                aggregate.committed_token_count += len(token_ids_by_request.get(request_id, []))

    elif event == "main_fusion_diff_wait_timeout":
        aggregate.timeout_count += 1
        aggregate.final_error_code = "main_fusion_diff_wait_timeout"

    elif event == "main_fusion_diff_missing":
        aggregate.missing_count += 1
        aggregate.final_error_code = "main_fusion_diff_missing"

    elif event == "main_fusion_diff_error":
        aggregate.fusion_error_count += 1
        aggregate.final_error_code = "main_fusion_diff_error"

    elif event in {"dispatch_lifecycle_abort", "lifecycle_abort"}:
        aggregate.abort_count += 1
        aggregate.status = "aborted"
        _set_error(aggregate, payload.get("error_code"))

    elif event == "lifecycle_finish":
        aggregate.finish_count += 1
        aggregate.status = "finished"
        _set_error(aggregate, payload.get("error_code"))


def _observe_step_work(aggregate: RequestAggregate, step: dict[str, Any]) -> None:
    metrics = step.get("phase3_metrics")
    if isinstance(metrics, dict):
        aggregate.work_accounting.observe(metrics.get("work"))
    elif step.get("error_code") is None and not step.get("cancelled"):
        # A successful step without Phase 3 metrics is incomplete for Domain
        # traffic; non-Domain inference must never be counted as missing work.
        if aggregate.route_type == "domain" or aggregate.work_accounting.snapshot is not None:
            aggregate.work_accounting.observe(None)


def _build_summary(aggregate: RequestAggregate) -> dict[str, Any]:
    avg_wait_ms = (
        aggregate.wait_ms_total / aggregate.wait_observation_count
        if aggregate.wait_observation_count
        else 0.0
    )
    duration_ms = (
        (aggregate.last_ts_s - aggregate.first_ts_s) * 1000.0
        if aggregate.first_ts_s is not None and aggregate.last_ts_s is not None
        else 0.0
    )
    summary = {
        "event": "request_summary",
        "ts_s": time.time(),
        "pid": os.getpid(),
        "request_id": aggregate.request_id,
        "route_type": aggregate.route_type,
        "status": aggregate.status,
        "dispatch_modes": dict(aggregate.dispatch_mode_counts),
        "dispatch_count": aggregate.dispatch_count,
        "fusion_count": aggregate.fusion_count,
        "commit_count": aggregate.commit_count,
        "committed_token_count": aggregate.committed_token_count,
        **aggregate.work_accounting.summary(aggregate.committed_token_count),
        "timeout_count": aggregate.timeout_count,
        "missing_count": aggregate.missing_count,
        "fusion_error_count": aggregate.fusion_error_count,
        "async_result_count": aggregate.async_result_count,
        "async_error_count": aggregate.async_error_count,
        "abort_count": aggregate.abort_count,
        "finish_count": aggregate.finish_count,
        "late_diff_waited_count": aggregate.late_diff_waited_count,
        "avg_wait_ms": round(avg_wait_ms, 3),
        "max_wait_ms": round(aggregate.wait_ms_max, 3),
        "changed_top_count": aggregate.changed_top_count,
        "filtered_token_count": aggregate.filtered_token_count,
        "final_error_code": aggregate.final_error_code,
        "duration_ms": round(duration_ms, 3),
    }
    _write_summary_outputs(summary)
    return summary


def _write_summary_outputs(summary: dict[str, Any]) -> None:
    path = os.getenv("MM_INFER_PHASE1_TRACE_PATH")
    if path and should_write_trace_event("request_summary"):
        import json

        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(summary, ensure_ascii=True, sort_keys=True) + "\n")
    write_important_log(
        "request_summary",
        request_id=summary["request_id"],
        status=summary["status"],
        route_type=summary["route_type"],
        dispatch_count=summary["dispatch_count"],
        fusion_count=summary["fusion_count"],
        commit_count=summary["commit_count"],
        committed_token_count=summary["committed_token_count"],
        model_work=summary["model_work"],
        work_accounting_complete=summary["work_accounting_complete"],
        work_accounting_missing=summary["work_accounting_missing"],
        work_accounting_invalid=summary["work_accounting_invalid"],
        **{key: value for key, value in summary.items()
           if key.endswith(("_per_main_token", "_forwards", "_slots"))},
        timeout_count=summary["timeout_count"],
        missing_count=summary["missing_count"],
        fusion_error_count=summary["fusion_error_count"],
        async_error_count=summary["async_error_count"],
        avg_wait_ms=summary["avg_wait_ms"],
        max_wait_ms=summary["max_wait_ms"],
        changed_top_count=summary["changed_top_count"],
        filtered_token_count=summary["filtered_token_count"],
        final_error_code=summary["final_error_code"],
        duration_ms=summary["duration_ms"],
    )


def _request_ids_for_event(event: str, payload: dict[str, Any]) -> list[str]:
    if event in {
        "dispatch_lifecycle_sessions",
        "dispatch_lifecycle_sessions_async",
        "main_fusion_diff_wait_timeout",
        "main_fusion_diff_missing",
        "main_fusion_diff_error",
        "commit_events",
    }:
        request_ids = payload.get("request_ids") or []
        if event == "commit_events":
            request_ids = payload.get("committed_request_ids") or request_ids
        return [str(item) for item in request_ids]
    request_id = payload.get("request_id")
    if request_id is None:
        return []
    return [str(request_id)]


def _mode_from_dispatch_event(event: str) -> str:
    if event == "dispatch_lifecycle_sessions_async":
        return "async"
    return "sync"


def _set_error(aggregate: RequestAggregate, value: Any) -> None:
    if value:
        aggregate.final_error_code = str(value)


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int_or_zero(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0
