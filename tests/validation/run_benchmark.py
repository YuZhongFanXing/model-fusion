#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time
from urllib import error, request


PROMPT_UNIT = "天然气安全巡检需要记录压力温度和阀门状态。"
PROMPT_REPEATS = {
    "short": (20, 40, 60, 80),
    "mixed": (80, 260, 500, 820),
    "long": (700, 740, 780, 820),
}

MODES = (
    "main-only-spec-off",
    "main-only-spec-on",
    "collab-subquery-off-spec-off",
    "collab-subquery-off-spec-on",
    "collab-subquery-on-spec-off",
    "collab-subquery-on-spec-on",
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark an already-configured stack through streaming HTTP"
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        required=True,
        help="Result label only; configure and restart the stack before running.",
    )
    parser.add_argument("--url", default="http://127.0.0.1:8100/v1/chat/completions")
    parser.add_argument("--model", required=True)
    parser.add_argument("--requests", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260901)
    parser.add_argument("--timeout-s", type=float, default=300.0)
    parser.add_argument(
        "--prompt-profile", choices=tuple(PROMPT_REPEATS), default="mixed"
    )
    parser.add_argument("--force-length", action="store_true")
    parser.add_argument("--main-trace", type=Path, default=Path("var/trace/main-trace.jsonl"))
    parser.add_argument(
        "--performance-log",
        type=Path,
        default=None,
        help="Optional MM_INFER_PHASE1_PERFORMANCE_PATH JSONL file",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if min(args.requests, args.concurrency, args.max_tokens) <= 0:
        raise SystemExit("requests, concurrency, and max-tokens must be positive")

    for index in range(args.warmup):
        _call(args, index)
    trace_offset = args.main_trace.stat().st_size if args.main_trace.exists() else 0
    performance_offset = (
        args.performance_log.stat().st_size
        if args.performance_log is not None and args.performance_log.exists()
        else 0
    )
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    samples: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {
            executor.submit(_call, args, index + args.warmup): index
            for index in range(args.requests)
        }
        for future in as_completed(futures):
            samples.append(future.result())
    wall_s = time.perf_counter() - started
    samples.sort(key=lambda sample: int(sample["request_index"]))
    request_ids = {str(sample["request_id"]) for sample in samples}
    summaries = _read_request_summaries(args.main_trace, trace_offset, request_ids)
    trace_metrics = _read_trace_metrics(
        args.main_trace,
        trace_offset,
        request_ids,
        samples=samples,
    )
    # HTTP success alone is not collaborative correctness. Wait briefly for the
    # terminal trace writer, then require one ledger check per successful request.
    if args.mode.startswith("collab-"):
        trace_deadline = time.monotonic() + 5.0
        while len(trace_metrics["canonical_checks"]) < len(samples) and time.monotonic() < trace_deadline:
            time.sleep(0.1)
            trace_metrics = _read_trace_metrics(args.main_trace, trace_offset, request_ids, samples=samples)
        summaries = _read_request_summaries(args.main_trace, trace_offset, request_ids)
    validation_errors = _validation_errors(args.mode, samples, trace_metrics)
    performance_metrics = (
        _read_performance_metrics(
            args.performance_log,
            performance_offset,
            request_ids,
        )
        if args.performance_log is not None
        else {}
    )
    from mm_infer.observability.work_accounting import aggregate_request_work

    model_work = aggregate_request_work(summaries)
    if len(summaries) != len(samples):
        model_work["work_accounting_complete"] = False
    for sample in samples:
        matched = [summary for summary in summaries if
                   str(summary.get("request_id")) == str(sample.get("request_id")) or
                   str(summary.get("request_id")).startswith(str(sample.get("request_id")) + "-")]
        if len(matched) != 1 or matched[0].get("committed_token_count") != sample.get("completion_tokens"):
            model_work["work_accounting_complete"] = False
    if not model_work["work_accounting_complete"]:
        for key in model_work:
            if key.endswith("_per_main_token"):
                model_work[key] = None
    completion_tokens = sum(int(sample["completion_tokens"]) for sample in samples)
    failed_samples = [sample for sample in samples if not bool(sample["success"])]
    ttft_values = [float(sample["ttft_ms"]) for sample in samples]
    tpot_values = [
        float(sample["tpot_ms"])
        for sample in samples
        if sample["tpot_ms"] is not None
    ]
    payload = {
        "schema_version": 1,
        "started_at": started_at,
        "mode": args.mode,
        "url": args.url,
        "model": args.model,
        "prompt_profile": args.prompt_profile,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "force_length": args.force_length,
        "request_count": args.requests,
        "concurrency": args.concurrency,
        "warmup_count": args.warmup,
        "completion_tokens": completion_tokens,
        "failed_request_count": len(failed_samples),
        "validation_errors": validation_errors,
        "wall_s": wall_s,
        "tokens_per_second": completion_tokens / wall_s,
        "ttft_ms": _distribution(ttft_values),
        "tpot_ms": _distribution(tpot_values),
        "request_latency_ms": _distribution(
            [float(sample["latency_ms"]) for sample in samples]
        ),
        "request_summaries": summaries,
        "model_work_accounting": model_work,
        "trace_metrics": trace_metrics,
        "performance_metrics": performance_metrics,
        "samples": samples,
    }
    output = args.output or Path("var/results") / (
        f"benchmark-{args.mode}-"
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), **payload}, ensure_ascii=True, sort_keys=True))
    return 0 if not failed_samples and not validation_errors else 1


def _validation_errors(mode: str, samples: list[dict], metrics: dict) -> list[str]:
    errors = []
    if mode.startswith("collab-"):
        expected = {sample["request_id"] for sample in samples if sample["success"]}
        observed = {item["request_id"] for item in metrics["canonical_checks"]}
        if expected - observed:
            errors.append("missing canonical evidence for successful requests")
        if metrics["canonical_mismatch_count"]:
            errors.append("canonical token count mismatch")
    if metrics["errors"]:
        errors.append("unexpected collaboration error events")
    return errors


def _call(args: argparse.Namespace, index: int) -> dict[str, object]:
    repeats = PROMPT_REPEATS[args.prompt_profile]
    prompt = PROMPT_UNIT * repeats[index % len(repeats)] + "请简短总结。"
    payload: dict[str, object] = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": args.seed + index,
        "max_tokens": args.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if args.force_length:
        payload.update({"min_tokens": args.max_tokens, "ignore_eos": True})
    http_request = request.Request(
        args.url,
        data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    first_token_at: float | None = None
    completion_tokens = 0
    prompt_tokens = 0
    request_id = ""
    finish_reason = ""
    contract_error = ""
    try:
        with request.urlopen(http_request, timeout=args.timeout_s) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                request_id = str(chunk.get("id") or request_id)
                if chunk.get("error"):
                    contract_error = json.dumps(
                        chunk["error"], ensure_ascii=True, sort_keys=True
                    )
                    break
                if "model" in chunk and chunk["model"] != args.model:
                    contract_error = f"response model mismatch: {chunk['model']!r} != {args.model!r}"
                    break
                usage = chunk.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                completion_tokens = int(
                    usage.get("completion_tokens", completion_tokens)
                )
                choices = chunk.get("choices") or []
                if choices:
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    if first_token_at is None and (
                        delta.get("content") or delta.get("tool_calls")
                    ):
                        first_token_at = time.perf_counter()
                    finish_reason = str(choice.get("finish_reason") or finish_reason)
    except error.URLError as exc:
        contract_error = f"{type(exc).__name__}: {exc}"
    finished = time.perf_counter()
    if first_token_at is None:
        first_token_at = finished
    latency_ms = (finished - started) * 1000.0
    ttft_ms = (first_token_at - started) * 1000.0
    tpot_ms = (
        (finished - first_token_at) * 1000.0 / (completion_tokens - 1)
        if completion_tokens > 1
        else None
    )
    if not contract_error and not request_id:
        contract_error = "stream completed without a request ID"
    if not contract_error and not finish_reason:
        contract_error = "stream completed without a finish reason"
    if (
        not contract_error
        and args.force_length
        and completion_tokens != args.max_tokens
    ):
        contract_error = (
            "forced-length token mismatch: "
            f"{completion_tokens} != {args.max_tokens}"
        )
    return {
        "request_index": index - args.warmup,
        "request_id": request_id,
        "latency_ms": latency_ms,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "contract_error": contract_error,
        "success": not contract_error,
    }


def _read_request_summaries(
    path: Path, offset: int, request_ids: set[str]
) -> list[dict[str, object]]:
    if not path.exists():
        return []
    summaries = []
    with path.open("r", encoding="utf-8") as handle:
        handle.seek(offset)
        for line in handle:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            event_request_id = str(event.get("request_id") or "")
            if event.get("event") == "request_summary" and any(
                event_request_id == request_id
                or event_request_id.startswith(request_id + "-")
                for request_id in request_ids
            ):
                summaries.append(event)
    return summaries


def _read_trace_metrics(
    path: Path,
    offset: int,
    request_ids: set[str],
    *,
    samples: list[dict[str, object]],
) -> dict[str, object]:
    events = _read_matching_jsonl(path, offset, request_ids)
    summaries = [event for event in events if event.get("event") == "request_summary"]
    rollovers = [event for event in events if event.get("event") == "subquery_rollover"]
    fusions = [event for event in events if event.get("event") == "main_fusion_applied"]
    commits = [event for event in events if event.get("event") == "commit_events"]
    domain_cycles = [
        event
        for event in events
        if event.get("event") == "versioned_async_batch_result"
    ]

    positions_by_step: dict[tuple[str, int], set[int]] = {}
    payload_bytes = 0
    wait_values: list[float] = []
    for event in fusions:
        request_id = str(event.get("request_id") or "")
        dispatch_id = _int_or_zero(event.get("dispatch_id"))
        positions_by_step.setdefault((request_id, dispatch_id), set()).add(
            _int_or_zero(event.get("position_index"))
        )
        payload_bytes += _int_or_zero(event.get("payload_bytes"))
        wait_ms = _float_or_none(event.get("wait_ms"))
        if wait_ms is not None:
            wait_values.append(wait_ms)

    proposal_by_step = {
        key: max(0, len(positions) - 1)
        for key, positions in positions_by_step.items()
    }
    proposal_counts = list(proposal_by_step.values())
    commit_counts: list[int] = []
    commit_histogram: dict[str, int] = {}
    accepted_drafts = 0
    recovered_steps = 0
    bonus_steps = 0
    for event in commits:
        token_rows = event.get("token_ids_by_request") or {}
        dispatch_ids = event.get("dispatch_ids_by_request") or {}
        if not isinstance(token_rows, dict):
            continue
        for request_id, token_ids in token_rows.items():
            if not _matches_request(str(request_id), request_ids):
                continue
            commit_count = len(token_ids) if isinstance(token_ids, list) else 0
            commit_counts.append(commit_count)
            commit_histogram[str(commit_count)] = (
                commit_histogram.get(str(commit_count), 0) + 1
            )
            dispatch_id = _int_or_zero(
                dispatch_ids.get(request_id) if isinstance(dispatch_ids, dict) else 0
            )
            proposal_count = proposal_by_step.get((str(request_id), dispatch_id), 0)
            if proposal_count <= 0 or commit_count <= 0:
                continue
            accepted_drafts += max(0, commit_count - 1)
            if commit_count == proposal_count + 1:
                bonus_steps += 1
            else:
                recovered_steps += 1

    canonical_checks: list[dict[str, object]] = []
    for sample in samples:
        external_request_id = str(sample.get("request_id") or "")
        matching = [
            summary
            for summary in summaries
            if _matches_request(
                str(summary.get("request_id") or ""),
                {external_request_id},
            )
        ]
        if not matching:
            continue
        committed = sum(_int_or_zero(item.get("committed_token_count")) for item in matching)
        completion = _int_or_zero(sample.get("completion_tokens"))
        canonical_checks.append(
            {
                "request_id": external_request_id,
                "gateway_completion_tokens": completion,
                "main_committed_tokens": committed,
                "matched": completion == committed,
            }
        )

    error_event_names = {
        "async_run_step_error",
        "dispatch_lifecycle_abort",
        "lifecycle_abort",
        "main_fusion_diff_wait_timeout",
        "main_fusion_diff_missing",
        "main_fusion_diff_error",
        "main_fusion_missing_async_diff",
        "request_error",
        "versioned_async_batch_entry_error",
    }
    error_counts: dict[str, int] = {}
    for event in events:
        name = str(event.get("event") or "")
        if name in error_event_names:
            error_counts[name] = error_counts.get(name, 0) + 1

    proposal_total = sum(proposal_counts)
    return {
        "matching_event_count": len(events),
        "has_debug_position_trace": bool(fusions),
        "request_summary_count": len(summaries),
        "canonical_checks": canonical_checks,
        "canonical_match_count": sum(bool(item["matched"]) for item in canonical_checks),
        "canonical_mismatch_count": sum(
            not bool(item["matched"]) for item in canonical_checks
        ),
        "subquery": {
            "rollover_count": len(rollovers),
            "subquery_count": len(rollovers) + len(summaries),
            "duration_ms": _distribution(
                [
                    value
                    for event in rollovers
                    if (value := _float_or_none(event.get("duration_ms"))) is not None
                ]
            ),
            "canonical_indices": [
                _int_or_zero(event.get("canonical_index")) for event in rollovers
            ],
        },
        "speculative": {
            "verification_step_count": len(positions_by_step),
            "proposal_token_count": proposal_total,
            "proposal_tokens_per_step": _distribution(proposal_counts),
            "accepted_draft_token_count_inferred": accepted_drafts,
            "accepted_draft_rate_inferred": (
                accepted_drafts / proposal_total if proposal_total else 0.0
            ),
            "recovered_step_count_inferred": recovered_steps,
            "bonus_step_count_inferred": bonus_steps,
            "committed_tokens_per_step": _distribution(commit_counts),
            "commit_size_histogram": commit_histogram,
        },
        "verification_bundle": {
            "position_count": len(fusions),
            "positions_per_step": _distribution(
                [len(positions) for positions in positions_by_step.values()]
            ),
            "sparse_payload_bytes": payload_bytes,
        },
        "domain_cycle_ms": _distribution(
            [
                value
                for event in domain_cycles
                if (value := _float_or_none(event.get("async_duration_ms"))) is not None
            ]
        ),
        "main_fusion_wait_ms": _distribution(wait_values),
        "errors": error_counts,
        "lifecycle": {
            "finish_count": sum(event.get("event") == "lifecycle_finish" for event in events),
            "abort_count": sum(event.get("event") == "lifecycle_abort" for event in events),
        },
    }


def _read_performance_metrics(
    path: Path,
    offset: int,
    request_ids: set[str],
) -> dict[str, object]:
    records = _read_matching_jsonl(path, offset, request_ids)
    values_by_role_and_span: dict[str, dict[str, list[float]]] = {}
    record_counts: dict[str, int] = {}
    for record in records:
        role = str(record.get("role") or "unknown")
        record_counts[role] = record_counts.get(role, 0) + 1
        raw_spans = ((record.get("summary") or {}).get("raw_spans") or [])
        if not isinstance(raw_spans, list):
            continue
        for span in raw_spans:
            if not isinstance(span, dict):
                continue
            name = str(span.get("name") or "")
            duration_ms = _float_or_none(span.get("duration_ms"))
            if name and duration_ms is not None:
                values_by_role_and_span.setdefault(role, {}).setdefault(name, []).append(
                    duration_ms
                )
    return {
        "record_counts": record_counts,
        "spans": {
            role: {
                name: _distribution(values)
                for name, values in sorted(spans.items())
            }
            for role, spans in sorted(values_by_role_and_span.items())
        },
    }


def _read_matching_jsonl(
    path: Path,
    offset: int,
    request_ids: set[str],
) -> list[dict[str, object]]:
    if not path.exists():
        return []
    events: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        handle.seek(offset)
        for line in handle:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            event_request_ids = _event_request_ids(event)
            if any(
                _matches_request(event_request_id, request_ids)
                for event_request_id in event_request_ids
            ):
                events.append(event)
    return events


def _event_request_ids(event: dict[str, object]) -> list[str]:
    values: list[str] = []
    request_id = event.get("request_id")
    if request_id:
        values.append(str(request_id))
    request_ids = event.get("request_ids") or []
    if isinstance(request_ids, list):
        values.extend(str(item) for item in request_ids)
    committed = event.get("committed_request_ids") or []
    if isinstance(committed, list):
        values.extend(str(item) for item in committed)
    return values


def _matches_request(candidate: str, request_ids: set[str]) -> bool:
    return any(
        candidate == request_id
        or candidate.startswith(request_id + "-")
        or request_id.startswith(candidate + "-")
        for request_id in request_ids
        if request_id
    )


def _float_or_none(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _int_or_zero(value: object) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


def _distribution(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "mean": statistics.fmean(ordered),
        "p50": _nearest_rank(ordered, 0.50),
        "p95": _nearest_rank(ordered, 0.95),
        "p99": _nearest_rank(ordered, 0.99),
        "max": ordered[-1],
    }


def _nearest_rank(values: list[float], quantile: float) -> float:
    index = max(0, min(len(values) - 1, int(quantile * len(values) + 0.999999) - 1))
    return values[index]


if __name__ == "__main__":
    raise SystemExit(main())
