from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

DISPATCH_EVENTS = {
    "dispatch_lifecycle_sessions": "sync",
    "dispatch_lifecycle_sessions_async": "async",
}


@dataclass(frozen=True)
class RequestStepKey:
    request_id: str
    step_id: int | None
    dispatch_id: int | None


@dataclass
class RequestStepEvidence:
    key: RequestStepKey
    dispatch_mode: str | None = None
    dispatched: bool = False
    async_started: bool = False
    async_done: bool = False
    async_error: bool = False
    has_diff: bool | None = None
    wait_started: bool = False
    wait_done: bool = False
    fusion_applied: bool = False
    fusion_timeout: bool = False
    fusion_missing: bool = False
    fusion_error: bool = False
    committed: bool = False
    aborted: bool = False
    finished: bool = False
    committed_tokens: list[int] = field(default_factory=list)
    error_codes: list[str] = field(default_factory=list)
    late_diff_waited: bool | None = None


def collect_request_step_evidence(
    events: list[dict[str, Any]],
) -> dict[RequestStepKey, RequestStepEvidence]:
    evidence_by_key: dict[RequestStepKey, RequestStepEvidence] = {}

    def evidence_for(
        request_id: str,
        *,
        step_id: Any = None,
        dispatch_id: Any = None,
    ) -> RequestStepEvidence:
        key = RequestStepKey(
            request_id=str(request_id),
            step_id=_to_int(step_id),
            dispatch_id=_to_int(dispatch_id),
        )
        evidence = evidence_by_key.get(key)
        if evidence is None:
            evidence = RequestStepEvidence(key=key)
            evidence_by_key[key] = evidence
        return evidence

    for event in events:
        event_name = str(event.get("event"))

        if event_name == "request_summary":
            request_id = str(event.get("request_id"))
            dispatch_count = _int_or_zero(event.get("dispatch_count"))
            fusion_count = _int_or_zero(event.get("fusion_count"))
            commit_count = _int_or_zero(event.get("commit_count"))
            step_count = max(dispatch_count, fusion_count, commit_count, 1)
            dispatch_modes = dict(event.get("dispatch_modes") or {})
            dispatch_mode = next(iter(dispatch_modes), None)
            for index in range(step_count):
                evidence = evidence_for(request_id, step_id=index + 1, dispatch_id=None)
                if index < dispatch_count:
                    evidence.dispatched = True
                    evidence.dispatch_mode = str(dispatch_mode) if dispatch_mode else None
                if index < fusion_count:
                    evidence.fusion_applied = True
                if index < commit_count:
                    evidence.committed = True
            if _int_or_zero(event.get("timeout_count")) > 0:
                evidence_for(request_id).fusion_timeout = True
            if _int_or_zero(event.get("missing_count")) > 0:
                evidence_for(request_id).fusion_missing = True
            if _int_or_zero(event.get("fusion_error_count")) > 0:
                evidence_for(request_id).fusion_error = True
            if event.get("status") == "aborted":
                evidence_for(request_id).aborted = True
            if event.get("status") == "finished":
                evidence_for(request_id).finished = True

        elif event_name in DISPATCH_EVENTS:
            step_id = event.get("step_id")
            dispatch_id = event.get("dispatch_id")
            mode = DISPATCH_EVENTS[event_name]
            for request_id in _str_list(event.get("request_ids")):
                evidence = evidence_for(
                    request_id,
                    step_id=step_id,
                    dispatch_id=dispatch_id,
                )
                evidence.dispatched = True
                evidence.dispatch_mode = str(event.get("dispatch_mode") or mode)

        elif event_name == "async_run_step_start":
            evidence = evidence_for(
                str(event.get("request_id")),
                step_id=event.get("step_id"),
                dispatch_id=event.get("dispatch_id"),
            )
            evidence.async_started = True
            evidence.dispatch_mode = "async"

        elif event_name == "async_run_step_result":
            evidence = evidence_for(
                str(event.get("request_id")),
                step_id=event.get("step_id"),
                dispatch_id=event.get("dispatch_id"),
            )
            evidence.async_done = True
            evidence.dispatch_mode = "async"
            if "has_diff" in event:
                evidence.has_diff = bool(event.get("has_diff"))
            error_code = event.get("error_code")
            if error_code:
                evidence.error_codes.append(str(error_code))

        elif event_name == "async_run_step_error":
            evidence = evidence_for(
                str(event.get("request_id")),
                step_id=event.get("step_id"),
                dispatch_id=event.get("dispatch_id"),
            )
            evidence.async_error = True
            evidence.dispatch_mode = "async"
            error_code = event.get("error_code") or event.get("error")
            if error_code:
                evidence.error_codes.append(str(error_code))

        elif event_name == "main_fusion_wait_start":
            evidence_for(
                str(event.get("request_id")),
                step_id=event.get("step_id"),
                dispatch_id=event.get("dispatch_id"),
            ).wait_started = True

        elif event_name == "main_fusion_wait_done":
            evidence = evidence_for(
                str(event.get("request_id")),
                step_id=event.get("step_id"),
                dispatch_id=event.get("dispatch_id"),
            )
            evidence.wait_done = True
            if "late_diff_waited" in event:
                value = event.get("late_diff_waited")
                evidence.late_diff_waited = value if isinstance(value, bool) else None

        elif event_name == "main_fusion_applied":
            evidence = evidence_for(
                str(event.get("request_id")),
                step_id=event.get("step_id"),
                dispatch_id=event.get("dispatch_id"),
            )
            evidence.fusion_applied = True
            if "late_diff_waited" in event:
                value = event.get("late_diff_waited")
                evidence.late_diff_waited = value if isinstance(value, bool) else None

        elif event_name in {
            "main_fusion_diff_wait_timeout",
            "main_fusion_diff_missing",
            "main_fusion_diff_error",
        }:
            request_ids = _request_ids_for_event(event)
            for request_id in request_ids:
                evidence = evidence_for(
                    request_id,
                    step_id=event.get("step_id"),
                    dispatch_id=event.get("dispatch_id"),
                )
                if event_name == "main_fusion_diff_wait_timeout":
                    evidence.fusion_timeout = True
                elif event_name == "main_fusion_diff_missing":
                    evidence.fusion_missing = True
                else:
                    evidence.fusion_error = True
                error_code = event.get("error_code") or event_name
                evidence.error_codes.append(str(error_code))

        elif event_name == "commit_events":
            token_ids_by_request = dict(event.get("token_ids_by_request") or {})
            step_ids_by_request = dict(event.get("step_ids_by_request") or {})
            dispatch_ids_by_request = dict(event.get("dispatch_ids_by_request") or {})
            for request_id in _str_list(event.get("committed_request_ids")):
                evidence = evidence_for(
                    request_id,
                    step_id=step_ids_by_request.get(request_id),
                    dispatch_id=dispatch_ids_by_request.get(request_id),
                )
                evidence.committed = True
                evidence.committed_tokens.extend(
                    [int(token_id) for token_id in token_ids_by_request.get(request_id, [])]
                )

        elif event_name in {"dispatch_lifecycle_abort", "lifecycle_abort"}:
            evidence = evidence_for(
                str(event.get("request_id")),
                step_id=event.get("step_id"),
                dispatch_id=event.get("dispatch_id"),
            )
            evidence.aborted = True
            error_code = event.get("error_code")
            if error_code:
                evidence.error_codes.append(str(error_code))

        elif event_name == "lifecycle_finish":
            evidence_for(str(event.get("request_id"))).finished = True

    return evidence_by_key


def summarize_requests(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    step_evidence = collect_request_step_evidence(events)

    domain_request_ids = {
        str(event.get("request_id"))
        for event in events
        if event.get("event") == "lifecycle_open" and event.get("accepted") is True
    }
    domain_open_attempt_ids = {
        str(event.get("request_id"))
        for event in events
        if event.get("event") == "lifecycle_open"
    }
    route_skipped_ids = {
        str(event.get("request_id"))
        for event in events
        if event.get("event") == "lifecycle_route_skipped"
    }

    per_request_step_ids: dict[str, set[int]] = defaultdict(set)
    per_request_fusion_steps: dict[str, set[int]] = defaultdict(set)
    per_request_commit_tokens: dict[str, list[int]] = defaultdict(list)
    per_request_errors: dict[str, list[str]] = defaultdict(list)
    per_request_aborts: Counter[str] = Counter()
    per_request_finishes: Counter[str] = Counter()
    per_request_cache_mismatch_steps: dict[str, set[int]] = defaultdict(set)
    per_request_dispatch_modes: dict[str, Counter[str]] = defaultdict(Counter)
    per_request_async_results: Counter[str] = Counter()
    per_request_async_errors: Counter[str] = Counter()
    per_request_timeouts: Counter[str] = Counter()
    per_request_missing: Counter[str] = Counter()
    per_request_fusion_errors: Counter[str] = Counter()

    for event in events:
        event_name = str(event.get("event"))

        if event_name == "request_summary":
            request_id = str(event.get("request_id"))
            for mode, count in dict(event.get("dispatch_modes") or {}).items():
                per_request_dispatch_modes[request_id][str(mode)] += _int_or_zero(count)
            for step_id in range(_int_or_zero(event.get("dispatch_count"))):
                per_request_step_ids[request_id].add(step_id + 1)
            for step_id in range(_int_or_zero(event.get("fusion_count"))):
                per_request_fusion_steps[request_id].add(step_id + 1)
            per_request_commit_tokens[request_id].extend(
                [0] * _int_or_zero(event.get("committed_token_count"))
            )
            per_request_async_results[request_id] += _int_or_zero(
                event.get("async_result_count")
            )
            per_request_async_errors[request_id] += _int_or_zero(
                event.get("async_error_count")
            )
            per_request_timeouts[request_id] += _int_or_zero(event.get("timeout_count"))
            per_request_missing[request_id] += _int_or_zero(event.get("missing_count"))
            per_request_fusion_errors[request_id] += _int_or_zero(
                event.get("fusion_error_count")
            )
            if event.get("status") == "aborted":
                per_request_aborts[request_id] += 1
            if event.get("status") == "finished":
                per_request_finishes[request_id] += 1
            _append_error(per_request_errors[request_id], event.get("final_error_code"))

        elif event_name in DISPATCH_EVENTS:
            step_id = _to_int(event.get("step_id"))
            mode = str(event.get("dispatch_mode") or DISPATCH_EVENTS[event_name])
            for request_id in _str_list(event.get("request_ids")):
                if step_id is not None:
                    per_request_step_ids[request_id].add(step_id)
                per_request_dispatch_modes[request_id][mode] += 1
            for request_id, step_trace in dict(
                event.get("step_traces_by_request") or {}
            ).items():
                if not isinstance(step_trace, dict):
                    continue
                error_code = step_trace.get("error_code")
                if error_code:
                    per_request_errors[str(request_id)].append(str(error_code))
                if error_code == "CacheMismatch":
                    trace_step_id = _to_int(step_trace.get("step_id"))
                    if trace_step_id is not None:
                        per_request_cache_mismatch_steps[str(request_id)].add(trace_step_id)

        elif event_name == "main_fusion_applied":
            request_id = str(event.get("request_id"))
            step_id = _to_int(event.get("step_id"))
            if step_id is not None:
                per_request_fusion_steps[request_id].add(step_id)

        elif event_name == "async_run_step_result":
            request_id = str(event.get("request_id"))
            per_request_async_results[request_id] += 1
            error_code = event.get("error_code")
            if error_code:
                per_request_errors[request_id].append(str(error_code))

        elif event_name == "async_run_step_error":
            request_id = str(event.get("request_id"))
            per_request_async_errors[request_id] += 1
            error_code = event.get("error_code") or event.get("error")
            if error_code:
                per_request_errors[request_id].append(str(error_code))

        elif event_name in {
            "main_fusion_diff_wait_timeout",
            "main_fusion_diff_missing",
            "main_fusion_diff_error",
        }:
            for request_id in _request_ids_for_event(event):
                if event_name == "main_fusion_diff_wait_timeout":
                    per_request_timeouts[request_id] += 1
                elif event_name == "main_fusion_diff_missing":
                    per_request_missing[request_id] += 1
                else:
                    per_request_fusion_errors[request_id] += 1
                _append_error(per_request_errors[request_id], event.get("error_code") or event_name)

        elif event_name == "commit_events":
            token_ids_by_request = dict(event.get("token_ids_by_request") or {})
            for request_id, token_ids in token_ids_by_request.items():
                per_request_commit_tokens[str(request_id)].extend(
                    [int(token_id) for token_id in token_ids]
                )

        elif event_name == "dispatch_lifecycle_abort":
            request_id = str(event.get("request_id"))
            per_request_aborts[request_id] += 1
            error_code = event.get("error_code")
            if error_code:
                per_request_errors[request_id].append(str(error_code))

        elif event_name == "lifecycle_abort":
            request_id = str(event.get("request_id"))
            per_request_aborts[request_id] += 1
            error_code = event.get("error_code")
            if error_code:
                per_request_errors[request_id].append(str(error_code))

        elif event_name == "lifecycle_open":
            request_id = str(event.get("request_id"))
            error_code = event.get("error_code")
            if error_code:
                per_request_errors[request_id].append(str(error_code))

        elif event_name == "lifecycle_finish":
            request_id = str(event.get("request_id"))
            per_request_finishes[request_id] += 1

    all_request_ids = (
        domain_request_ids
        | route_skipped_ids
        | set(per_request_step_ids)
        | set(per_request_fusion_steps)
        | set(per_request_commit_tokens)
        | set(per_request_errors)
        | set(per_request_aborts)
        | set(per_request_finishes)
        | {key.request_id for key in step_evidence}
    )

    for request_id in sorted(all_request_ids):
        route_type = "domain" if request_id in domain_open_attempt_ids else "general"
        if request_id in route_skipped_ids:
            route_type = "general"
        error_codes = per_request_errors.get(request_id, [])
        final_error_code = error_codes[-1] if error_codes else None
        summaries[request_id] = {
            "request_id": request_id,
            "route_type": route_type,
            "dispatch_count": len(per_request_step_ids.get(request_id, set())),
            "dispatch_modes": dict(per_request_dispatch_modes.get(request_id, Counter())),
            "fusion_step_count": len(per_request_fusion_steps.get(request_id, set())),
            "async_result_count": int(per_request_async_results.get(request_id, 0)),
            "async_error_count": int(per_request_async_errors.get(request_id, 0)),
            "timeout_count": int(per_request_timeouts.get(request_id, 0)),
            "missing_count": int(per_request_missing.get(request_id, 0)),
            "fusion_error_count": int(per_request_fusion_errors.get(request_id, 0)),
            "committed_token_count": len(per_request_commit_tokens.get(request_id, [])),
            "committed_tokens": list(per_request_commit_tokens.get(request_id, [])),
            "abort_count": int(per_request_aborts.get(request_id, 0)),
            "finish_count": int(per_request_finishes.get(request_id, 0)),
            "cache_mismatch_steps": sorted(
                per_request_cache_mismatch_steps.get(request_id, set())
            ),
            "error_codes": list(error_codes),
            "final_error_code": final_error_code,
        }
    return summaries


def _request_ids_for_event(event: dict[str, Any]) -> list[str]:
    request_ids = _str_list(event.get("request_ids"))
    if request_ids:
        return request_ids
    request_id = event.get("request_id")
    if request_id is None:
        return []
    return [str(request_id)]


def _str_list(value: Any) -> list[str]:
    if value is None:
        return []
    return [str(item) for item in value]


def _to_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _int_or_zero(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _append_error(errors: list[str], value: Any) -> None:
    if value:
        errors.append(str(value))
