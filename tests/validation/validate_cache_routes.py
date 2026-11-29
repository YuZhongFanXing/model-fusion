#!/usr/bin/env python3
"""Explicit live check of cache reuse/isolation, routes, and API errors."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib import error, request
from uuid import uuid4


def call(url: str, payload: dict | None = None) -> tuple[int, dict]:
    req = request.Request(
        url,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with request.urlopen(req, timeout=120) as response:
            return response.status, json.load(response)
    except error.HTTPError as exc:
        return exc.code, json.load(exc)


def metrics(url: str) -> dict[str, float]:
    with request.urlopen(url, timeout=10) as response:
        lines = response.read().decode().splitlines()
    return {
        key: sum(float(line.rsplit(" ", 1)[1]) for line in lines
                 if line.startswith(f"vllm:prefix_cache_{key}_total{{"))
        for key in ("hits", "queries")
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8100")
    parser.add_argument("--metrics-url", default="http://127.0.0.1:8102/metrics")
    parser.add_argument("--model", default="qwen3-8b-domain-gas")
    parser.add_argument("--main-model", default="qwen3-30b-a3b-instruct-main")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = []
    salt = str(uuid4())
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": "记录天然气压力和温度。" * 100}],
        "max_tokens": 8, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "cache_salt": salt,
    }
    for name, cache_salt, expected_hit in (
        ("cache_cold", salt, False), ("cache_warm", salt, True),
        ("cache_salt_isolation", salt + "-isolated", False),
    ):
        before = metrics(args.metrics_url)
        status, result = call(args.url + "/v1/chat/completions",
                              {**payload, "cache_salt": cache_salt})
        deadline = time.monotonic() + 20
        after = metrics(args.metrics_url)
        while after["queries"] <= before["queries"] and time.monotonic() < deadline:
            time.sleep(0.5)
            after = metrics(args.metrics_url)
        delta = {key: after[key] - before[key] for key in before}
        checks.append({"name": name, "http_status": status, "request_id": result.get("id"),
                       "usage": result.get("usage"), "metric_delta": delta,
                       "passed": status == 200 and bool(result.get("choices"))
                       and delta["queries"] > 0
                       and (delta["hits"] > 0 if expected_hit else delta["hits"] == 0)})
    for name, path, body, expected in (
        ("main_only_chat", "/v1/chat/completions", {**payload, "model": args.main_model}, 200),
        ("text_completion", "/v1/completions",
         {"model": args.model, "prompt": "天然气巡检记录：", "max_tokens": 8}, 200),
        ("unknown_model", "/v1/chat/completions", {**payload, "model": "missing-validation-model"}, 404),
        ("invalid_max_tokens", "/v1/chat/completions", {**payload, "max_tokens": -1}, 400),
    ):
        status, result = call(args.url + path, body)
        checks.append({"name": name, "http_status": status, "response": result,
                       "passed": status == expected and (
                           bool(result.get("choices")) and result.get("model") == body["model"]
                           if expected == 200 else bool(result.get("error")))})
    status, result = call(args.url + "/health")
    checks.append({"name": "health_after_errors", "http_status": status,
                   "passed": status == 200 and result.get("status") == "healthy"})
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "checks": checks,
              "status": "passed" if all(check["passed"] for check in checks) else "failed"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
