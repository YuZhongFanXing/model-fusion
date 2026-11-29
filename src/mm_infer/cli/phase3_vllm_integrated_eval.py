"""Run and summarize the formal Section 4.4 integrated Phase3 metric replay."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import random
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from mm_infer.observability.work_accounting import aggregate_request_work


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18102/v1/completions")
    parser.add_argument("--model", default="qwen3-8b-domain-gas")
    parser.add_argument("--seeds", default="17,23,41")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument(
        "--stagger-ms",
        type=float,
        default=0.0,
        help="Delay consecutive concurrent submissions to exercise staggered streams.",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=None,
        help="Deterministically shuffle prompts before dispatch for mixed traffic.",
    )
    parser.add_argument("--timeout-seconds", type=float, default=900.0)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summarize-only", action="store_true")
    return parser


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def _request_one(
    *, endpoint: str, model: str, prompt: dict, seed: int, temperature: float,
    max_tokens: int, timeout_seconds: float,
) -> dict:
    body = json.dumps({
        "model": model,
        "prompt": prompt["prompt"],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }).encode()
    request = Request(
        endpoint,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    error = ""
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            payload = json.loads(response.read())
            status = int(response.status)
    except HTTPError as exc:
        status = int(exc.code)
        payload = {}
        error = f"HTTPError: {exc.reason}"
    except URLError as exc:
        status = 0
        payload = {}
        error = f"URLError: {exc.reason}"
    except Exception as exc:
        # A concurrent request must not abort the whole benchmark when the
        # server rejects it (or a transport wrapper raises a non-urllib error).
        # Keep the failed request in the response ledger so the summary can
        # report the concurrency limit explicitly.
        status = 0
        payload = {}
        error = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - started
    return {
        "item_id": prompt["item_id"],
        "category": prompt["category"],
        "prompt_sha256": prompt["prompt_sha256"],
        "seed": seed,
        "response_id": str(payload.get("id", "")),
        "http_status": status,
        "completion_tokens": int(payload.get("usage", {}).get("completion_tokens", 0)),
        "elapsed_seconds": elapsed,
        "finish_reason": (
            payload.get("choices", [{}])[0].get("finish_reason")
            if payload.get("choices") else None
        ),
        "error": error,
    }


def run_requests(args: argparse.Namespace) -> None:
    prompts = _read_jsonl(args.dataset)
    if args.concurrency <= 0:
        raise ValueError("concurrency must be positive")
    if args.stagger_ms < 0:
        raise ValueError("stagger-ms must be non-negative")
    if args.shuffle_seed is not None:
        random.Random(args.shuffle_seed).shuffle(prompts)
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    completed = {
        (row["item_id"], int(row["seed"])) for row in _read_jsonl(args.responses)
        if row.get("http_status") == 200
    }
    total = len(prompts) * len(seeds)
    done = len(completed)
    pending = [
        (prompt, seed)
        for prompt in prompts
        for seed in seeds
        if (prompt["item_id"], seed) not in completed
    ]
    write_lock = threading.Lock()

    def record(row: dict) -> None:
        nonlocal done
        with write_lock:
            _append_jsonl(args.responses, row)
            done += 1
            print(
                f"[{done}/{total}] {row['item_id']} seed={row['seed']} "
                f"tokens={row['completion_tokens']} seconds={row['elapsed_seconds']:.3f}",
                flush=True,
            )

    if args.concurrency == 1:
        for prompt, seed in pending:
            record(_request_one(
                endpoint=args.endpoint, model=args.model, prompt=prompt, seed=seed,
                temperature=args.temperature, max_tokens=args.max_tokens,
                timeout_seconds=args.timeout_seconds,
            ))
        return

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = []
        for index, (prompt, seed) in enumerate(pending):
            if index and args.stagger_ms:
                time.sleep(args.stagger_ms / 1000.0)
            futures.append(executor.submit(
                _request_one,
                endpoint=args.endpoint, model=args.model, prompt=prompt, seed=seed,
                temperature=args.temperature, max_tokens=args.max_tokens,
                timeout_seconds=args.timeout_seconds,
            ))
        for future in as_completed(futures):
            record(future.result())


def _internal_request_matches(response_id: str, request_id: str) -> bool:
    return request_id == response_id or request_id.startswith(response_id + "-")


def summarize(args: argparse.Namespace) -> dict:
    responses = _read_jsonl(args.responses)
    events = _read_jsonl(args.trace)
    response_by_internal: dict[str, dict] = {}
    internal_ids = {
        str(event.get("request_id"))
        for event in events
        if event.get("request_id")
    }
    for response in responses:
        if response.get("http_status") != 200:
            continue
        matches = [
            request_id for request_id in internal_ids
            if _internal_request_matches(response["response_id"], request_id)
        ]
        if len(matches) > 1:
            raise RuntimeError(
                f"expected at most one internal request for {response['response_id']}, got {matches}"
            )
        # A successful HTTP response without any trace still appears in the
        # cohort, with absent work and incomplete coverage rather than a crash.
        response_by_internal[matches[0] if matches else response['response_id']] = response

    buckets: dict[str, dict] = defaultdict(lambda: {
        "request_ids": set(),
        "phase3_event_count": 0,
        "logical_converter_calls": 0,
        "observed_commit_events": 0,
        "wasted_forwards": 0,
        "rebuild_events": 0,
        "zero_forward_steps": 0,
        "max_depth_steps": 0,
        "depths": Counter(),
        "committer_seconds": [],
        "assigner_seconds": [],
        "tree_forward_seconds": [],
        "payload_ready_seconds": [],
        "domain": defaultdict(float),
        "base": defaultdict(float),
    })

    for event in events:
        if event.get("event") == "dispatch_lifecycle_sessions":
            traces = event.get("step_traces_by_request", {})
            for request_id, step in traces.items():
                response = response_by_internal.get(request_id)
                metrics = step.get("phase3_metrics")
                if response is None or metrics is None:
                    continue
                for name in (response["category"], "overall"):
                    bucket = buckets[name]
                    bucket["request_ids"].add(request_id)
                    forward_count = int(metrics["forward_count"])
                    depth = int(metrics["round_depth"])
                    bucket["phase3_event_count"] += 1
                    bucket["logical_converter_calls"] += forward_count
                    bucket["wasted_forwards"] += int(
                        step.get("wasted_forwards", 0)
                    )
                    bucket["rebuild_events"] += int(
                        step.get("rebuild_events", 0)
                    )
                    bucket["zero_forward_steps"] += int(forward_count == 0)
                    bucket["max_depth_steps"] += int(metrics["reached_max_depth"])
                    bucket["depths"][str(depth)] += 1
                    for timing in (
                        "committer_seconds", "assigner_seconds",
                        "tree_forward_seconds", "payload_ready_seconds",
                    ):
                        bucket[timing].append(float(metrics[timing]))
                    for model in ("domain", "base"):
                        for field in ("S_c", "S_u", "S_i", "S_n", "D", "N"):
                            bucket[model][field] += float(metrics[model][field])
        elif event.get("event") in (
            "versioned_async_batch_entry_result", "async_run_step_result"
        ):
            request_id = str(event.get("request_id", ""))
            response = response_by_internal.get(request_id)
            metrics = event.get("phase3_metrics")
            if response is None or metrics is None:
                continue
            for name in (response["category"], "overall"):
                bucket = buckets[name]
                bucket["request_ids"].add(request_id)
                forward_count = int(metrics["forward_count"])
                depth = int(metrics["round_depth"])
                bucket["phase3_event_count"] += 1
                bucket["logical_converter_calls"] += forward_count
                bucket["wasted_forwards"] += int(event.get("wasted_forwards", 0))
                bucket["rebuild_events"] += int(event.get("rebuild_events", 0))
                bucket["zero_forward_steps"] += int(forward_count == 0)
                bucket["max_depth_steps"] += int(metrics["reached_max_depth"])
                bucket["depths"][str(depth)] += 1
                for timing in (
                    "committer_seconds", "assigner_seconds",
                    "tree_forward_seconds", "payload_ready_seconds",
                ):
                    bucket[timing].append(float(metrics[timing]))
                for model in ("domain", "base"):
                    for field in ("S_c", "S_u", "S_i", "S_n", "D", "N"):
                        bucket[model][field] += float(metrics[model][field])
        elif event.get("event") == "commit_events":
            for request_id, metrics in event.get("metrics_by_request", {}).items():
                response = response_by_internal.get(request_id)
                if response is None:
                    continue
                for name in (response["category"], "overall"):
                    buckets[name]["wasted_forwards"] += int(
                        metrics.get("wasted_forwards", 0)
                    )
            for request_id in event.get("committed_request_ids", []):
                response = response_by_internal.get(request_id)
                if response is not None:
                    for name in (response["category"], "overall"):
                        buckets[name]["observed_commit_events"] += 1

    def percentile(values: list[float], q: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
        return ordered[index]

    summaries_by_request: dict[str, list[dict]] = defaultdict(list)
    for event in events:
        if event.get("event") == "request_summary":
            request_id = str(event.get("request_id", ""))
            if request_id in response_by_internal:
                summaries_by_request[request_id].append(event)
    for request_id, response in response_by_internal.items():
        for name in (response["category"], "overall"):
            buckets[name]["request_ids"].add(request_id)

    output_buckets = {}
    for name, bucket in sorted(buckets.items()):
        tokens = bucket["phase3_event_count"]
        forwards = bucket["logical_converter_calls"]
        request_summaries = [rows[0] for request_id in bucket["request_ids"]
                             if len(rows := summaries_by_request[request_id]) == 1]
        work = aggregate_request_work(request_summaries)
        if len(request_summaries) != len(bucket["request_ids"]):
            work["work_accounting_complete"] = False
            for key in work:
                if key.endswith("_per_main_token"):
                    work[key] = None
        mismatched = [request_id for request_id in bucket["request_ids"]
                      if request_id in summaries_by_request and
                      len(summaries_by_request[request_id]) == 1 and
                      summaries_by_request[request_id][0].get("committed_token_count") !=
                      response_by_internal[request_id].get("completion_tokens")]
        if mismatched:
            work["work_accounting_complete"] = False
            for key in work:
                if key.endswith("_per_main_token"):
                    work[key] = None
        observed_commits = bucket["observed_commit_events"]
        record = {
            "requests": len(bucket["request_ids"]),
            "phase3_event_count": tokens,
            "logical_converter_calls": forwards,
            "canonical_token_count_mismatch_requests": mismatched,
            "duplicate_request_summaries": sum(
                len(summaries_by_request[request_id]) > 1
                for request_id in bucket["request_ids"]
            ),
            **work,
            "wasted_logical_converter_call_rate": (
                bucket["wasted_forwards"] / forwards if forwards else 0.0
            ),
            "rebuild_events": bucket["rebuild_events"],
            "observed_commit_count": observed_commits,
            "tree_hits": max(0, observed_commits - bucket["rebuild_events"]),
            "rebuild_rate": (
                bucket["rebuild_events"] / observed_commits
                if observed_commits else 0.0
            ),
            "zero_logical_converter_call_event_rate": bucket["zero_forward_steps"] / tokens if tokens else 0.0,
            "reached_max_depth_event_rate": bucket["max_depth_steps"] / tokens if tokens else 0.0,
            "round_depth_histogram": dict(sorted(bucket["depths"].items())),
        }
        request_latencies = [
            float(response_by_internal[request_id]["elapsed_seconds"])
            for request_id in bucket["request_ids"]
            if request_id in response_by_internal
        ]
        record["request_latency_seconds_mean"] = (
            sum(request_latencies) / len(request_latencies)
            if request_latencies else 0.0
        )
        record["request_latency_seconds_p90"] = percentile(request_latencies, 0.90)
        record["request_latency_seconds_p99"] = percentile(request_latencies, 0.99)
        for timing in (
            "committer_seconds", "assigner_seconds",
            "tree_forward_seconds", "payload_ready_seconds",
        ):
            values = bucket[timing]
            record[timing + "_mean"] = sum(values) / len(values) if values else 0.0
            record[timing + "_p90"] = percentile(values, 0.90)
        for model in ("domain", "base"):
            ledger = bucket[model]
            output_mass = ledger["S_c"] + ledger["S_n"]
            record[model] = {
                "mean_" + field: ledger[field] / tokens if tokens else 0.0
                for field in ("S_c", "S_u", "S_i", "S_n", "D", "N")
            }
            record[model]["aggregate_assigner_output_share"] = (
                ledger["S_n"] / output_mass if output_mass else 0.0
            )
        output_buckets[name] = record

    expected = len(responses)
    observed = output_buckets.get("overall", {}).get("requests", 0)
    status_counts = Counter(str(response.get("http_status", 0)) for response in responses)
    failed_response_count = sum(
        1 for response in responses if response.get("http_status") != 200
    )
    return {
        "schema": "phase3.vllm_integrated.section3_metrics.v2",
        "dataset": str(args.dataset),
        "dataset_sha256": _sha256(args.dataset),
        "seeds": [int(value) for value in args.seeds.split(",") if value.strip()],
        "temperature": args.temperature,
        "concurrency": args.concurrency,
        "stagger_ms": args.stagger_ms,
        "max_tokens": args.max_tokens,
        "response_count": expected,
        "failed_response_count": failed_response_count,
        "http_status_counts": dict(sorted(status_counts.items())),
        "traced_request_count": observed,
        "complete": expected > 0 and observed == expected and
        output_buckets.get("overall", {}).get("work_accounting_complete") is True,
        "buckets": output_buckets,
    }


def _sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = build_parser().parse_args()
    if not args.summarize_only:
        run_requests(args)
    result = summarize(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "complete": result["complete"],
        "response_count": result["response_count"],
        "traced_request_count": result["traced_request_count"],
    }, sort_keys=True))
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
