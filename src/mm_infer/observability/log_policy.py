from __future__ import annotations

import os

DETAIL_OFF = "off"
DETAIL_SUMMARY = "summary"
DETAIL_DEBUG = "debug"

_VALID_DETAILS = {DETAIL_OFF, DETAIL_SUMMARY, DETAIL_DEBUG}

_SUMMARY_TRACE_EVENTS = {
    "lifecycle_open",
    "lifecycle_route_skipped",
    "lifecycle_abort",
    "lifecycle_finish",
    "request_summary",
    "request_identity",
    "canonical_commit",
    "prompt_view_built",
    "prompt_view_build_decision",
    "subquery_rollover",
}

_ERROR_TRACE_EVENTS = {
    "versioned_async_batch_entry_error",
    "versioned_async_batch_error",
    "async_run_step_error",
    "dispatch_lifecycle_abort",
    "lifecycle_abort",
    "main_fusion_diff_wait_timeout",
    "main_fusion_diff_missing",
    "main_fusion_diff_error",
    "main_fusion_missing_async_diff",
    "request_error",
}

_SUMMARY_IMPORTANT_EVENTS = {
    "startup",
    "lifecycle_open",
    "lifecycle_route_skipped",
    "lifecycle_abort",
    "lifecycle_finish",
    "request_summary",
}

_ERROR_IMPORTANT_EVENTS = {
    "error",
    "request_error",
    "lifecycle_abort",
}


def trace_detail() -> str:
    return _detail_from_env(
        "MM_INFER_PHASE1_TRACE_DETAIL",
        fallback_env="MM_INFER_PHASE1_LOG_LEVEL",
    )


def important_detail() -> str:
    return _detail_from_env(
        "MM_INFER_PHASE1_IMPORTANT_DETAIL",
        fallback_env="MM_INFER_PHASE1_LOG_LEVEL",
    )


def should_write_trace_event(event: str) -> bool:
    detail = trace_detail()
    if detail == DETAIL_DEBUG:
        return True
    if detail == DETAIL_OFF:
        return event in _ERROR_TRACE_EVENTS
    return event in _SUMMARY_TRACE_EVENTS or event in _ERROR_TRACE_EVENTS


def should_write_important_event(event: str) -> bool:
    detail = important_detail()
    if detail == DETAIL_DEBUG:
        return True
    if detail == DETAIL_OFF:
        return event in _ERROR_IMPORTANT_EVENTS
    return event in _SUMMARY_IMPORTANT_EVENTS or event in _ERROR_IMPORTANT_EVENTS


def _detail_from_env(name: str, *, fallback_env: str) -> str:
    value = os.getenv(name) or os.getenv(fallback_env) or DETAIL_SUMMARY
    normalized = value.strip().lower()
    if normalized not in _VALID_DETAILS:
        return DETAIL_SUMMARY
    return normalized
