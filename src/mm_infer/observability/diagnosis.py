from __future__ import annotations

from collections import Counter
from typing import Any

from .trace_summary import RequestStepEvidence, collect_request_step_evidence, summarize_requests


def diagnose_trace(
    main_events: list[dict[str, Any]],
    *,
    request_id: str | None = None,
) -> dict[str, Any]:
    summaries = summarize_requests(main_events)
    target_request_id = request_id or _pick_request_id(summaries)
    if target_request_id is None:
        return {
            "ok": False,
            "error": "no requests found in trace",
            "request_summaries": summaries,
        }
    return diagnose_request(main_events, request_id=target_request_id)


def diagnose_request(
    main_events: list[dict[str, Any]],
    *,
    request_id: str,
) -> dict[str, Any]:
    summaries = summarize_requests(main_events)
    summary = summaries.get(request_id)
    if summary is None:
        return {
            "ok": False,
            "error": f"request_id not found: {request_id}",
            "request_summaries": summaries,
        }

    dispatches = []
    fusions = []
    commit_events = []
    aborts = []
    finishes = []
    async_results = []
    async_errors = []
    fusion_errors = []

    for event in main_events:
        event_name = str(event.get("event"))
        if event_name in {"dispatch_lifecycle_sessions", "dispatch_lifecycle_sessions_async"}:
            if request_id in _str_list(event.get("request_ids")):
                dispatches.append(event)
        elif event_name == "main_fusion_applied" and str(event.get("request_id")) == request_id:
            fusions.append(event)
        elif event_name == "async_run_step_result" and str(event.get("request_id")) == request_id:
            async_results.append(event)
        elif event_name == "async_run_step_error" and str(event.get("request_id")) == request_id:
            async_errors.append(event)
        elif event_name in {
            "main_fusion_diff_wait_timeout",
            "main_fusion_diff_missing",
            "main_fusion_diff_error",
        }:
            if request_id in _request_ids_for_event(event):
                fusion_errors.append(event)
        elif event_name == "commit_events":
            if request_id in _commit_request_ids(event):
                commit_events.append(event)
        elif event_name in {"dispatch_lifecycle_abort", "lifecycle_abort"}:
            if str(event.get("request_id")) == request_id:
                aborts.append(event)
        elif event_name == "lifecycle_finish" and str(event.get("request_id")) == request_id:
            finishes.append(event)

    request_evidence = [
        evidence
        for evidence in collect_request_step_evidence(main_events).values()
        if evidence.key.request_id == request_id
    ]
    issues = _issues_for_request(request_evidence)
    late_diff_waited_count = sum(
        1 for evidence in request_evidence if evidence.late_diff_waited is True
    )
    late_diff_unknown_count = sum(
        1
        for evidence in request_evidence
        if evidence.dispatch_mode == "async"
        and evidence.fusion_applied
        and evidence.late_diff_waited is None
    )
    dispatch_modes: Counter[str] = Counter()
    for evidence in request_evidence:
        if evidence.dispatched and evidence.dispatch_mode:
            dispatch_modes[evidence.dispatch_mode] += 1

    return {
        "ok": not any(issue["severity"] == "critical" for issue in issues),
        "request_id": request_id,
        "summary": summary,
        "diagnosis": {
            "route_type": summary["route_type"],
            "status": _status_from_summary(summary),
            "failure_reason": summary["final_error_code"],
            "dispatch_steps": [int(event["step_id"]) for event in dispatches if "step_id" in event],
            "dispatch_modes": dict(dispatch_modes),
            "fusion_steps": [int(event["step_id"]) for event in fusions if "step_id" in event],
            "async_result_events": len(async_results),
            "async_error_events": len(async_errors),
            "fusion_error_events": len(fusion_errors),
            "late_diff_waited_count": late_diff_waited_count,
            "late_diff_unknown_count": late_diff_unknown_count,
            "abort_events": len(aborts),
            "finish_events": len(finishes),
            "committed_token_count": summary["committed_token_count"],
            "committed_tokens": summary["committed_tokens"],
            "cache_mismatch_steps": summary["cache_mismatch_steps"],
        },
        "expected_behavior": _expected_behavior(summary),
        "issues": issues,
    }


def _issues_for_request(
    evidence_items: list[RequestStepEvidence],
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for evidence in sorted(
        evidence_items,
        key=lambda item: (
            item.key.step_id if item.key.step_id is not None else -1,
            item.key.dispatch_id if item.key.dispatch_id is not None else -1,
        ),
    ):
        key_fields = {
            "request_id": evidence.key.request_id,
            "step_id": evidence.key.step_id,
            "dispatch_id": evidence.key.dispatch_id,
        }
        if evidence.dispatch_mode == "async" and evidence.dispatched:
            if not evidence.async_done and not evidence.async_error:
                issues.append(
                    {
                        "severity": "warning",
                        "code": "AsyncDispatchMissingResult",
                        **key_fields,
                        "message": "async dispatch has no async result or error event",
                    }
                )
            if evidence.async_done and evidence.has_diff is False and not evidence.async_error:
                issues.append(
                    {
                        "severity": "warning",
                        "code": "AsyncResultMissingDiff",
                        **key_fields,
                        "message": "async run_step completed without sparse diff",
                    }
                )
            if evidence.fusion_applied and evidence.late_diff_waited is None:
                issues.append(
                    {
                        "severity": "info",
                        "code": "LateDiffNotObservable",
                        **key_fields,
                        "message": "async fusion succeeded but late diff timing fields are unavailable",
                    }
                )
        if evidence.async_error:
            issues.append(
                {
                    "severity": "warning",
                    "code": "AsyncRunStepError",
                    **key_fields,
                    "message": "async run_step emitted an error",
                }
            )
        if evidence.fusion_timeout and evidence.committed:
            issues.append(
                {
                    "severity": "critical",
                    "code": "TimeoutButMainOnlyCommitted",
                    **key_fields,
                    "message": "diff timed out but request committed Main-only token",
                }
            )
        if (evidence.fusion_timeout or evidence.fusion_missing or evidence.fusion_error) and (
            not evidence.aborted and not evidence.committed
        ):
            issues.append(
                {
                    "severity": "warning",
                    "code": "FusionErrorWithoutTerminalEvidence",
                    **key_fields,
                    "message": "fusion error has no abort or commit terminal evidence",
                }
            )
        if evidence.dispatched and evidence.committed and not evidence.fusion_applied:
            issues.append(
                {
                    "severity": "critical",
                    "code": "CommitWithoutFusion",
                    **key_fields,
                    "message": "request committed a token without a matching fusion-applied event",
                }
            )
    return issues


def _pick_request_id(summaries: dict[str, dict[str, Any]]) -> str | None:
    if not summaries:
        return None
    failing = [
        request_id
        for request_id, summary in summaries.items()
        if summary["final_error_code"] is not None
    ]
    if failing:
        return sorted(failing)[0]
    return sorted(summaries)[0]


def _status_from_summary(summary: dict[str, Any]) -> str:
    if summary["final_error_code"] is not None or summary["abort_count"] > 0:
        return "aborted"
    if (
        summary["route_type"] == "general"
        and summary["fusion_step_count"] == 0
        and summary["committed_token_count"] > 0
    ):
        return "finished"
    if summary["finish_count"] > 0:
        return "finished"
    return "running"


def _expected_behavior(summary: dict[str, Any]) -> dict[str, Any]:
    if summary["final_error_code"] == "CacheMismatch":
        return {
            "no_sparse_diff": True,
            "no_fusion": True,
            "no_domain_commit": True,
            "accepted_abort_expected": True,
        }
    if summary["route_type"] == "general":
        return {
            "no_domain_session": True,
            "no_domain_commit": True,
        }
    return {
        "fusion_expected": True,
        "commit_expected": True,
    }


def _str_list(value: Any) -> list[str]:
    if value is None:
        return []
    return [str(item) for item in value]


def _request_ids_for_event(event: dict[str, Any]) -> list[str]:
    request_ids = _str_list(event.get("request_ids"))
    if request_ids:
        return request_ids
    request_id = event.get("request_id")
    if request_id is None:
        return []
    return [str(request_id)]


def _commit_request_ids(event: dict[str, Any]) -> list[str]:
    request_ids = set(_str_list(event.get("request_ids")))
    request_ids.update(_str_list(event.get("committed_request_ids")))
    token_ids_by_request = event.get("token_ids_by_request") or {}
    if isinstance(token_ids_by_request, dict):
        request_ids.update(str(request_id) for request_id in token_ids_by_request)
    return sorted(request_ids)
