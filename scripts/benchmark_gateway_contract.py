#!/usr/bin/env python3
"""Run the fixed single-request Gateway throughput contract."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib import request


PROMPT = "请用中文连续说明页岩气开发的关键步骤。"
SEED = 20260815


def _request_once(url: str, model: str, tokens: int, timeout: float) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0.0,
        "seed": SEED,
        "max_tokens": tokens,
        "min_tokens": tokens,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = request.Request(
        url,
        data=json.dumps(payload, separators=(",", ":")).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    first_token_at: float | None = None
    completion_tokens = 0
    request_id = ""
    finish_reason = ""
    with request.urlopen(req, timeout=timeout) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                continue
            try:
                event = json.loads(body)
            except json.JSONDecodeError:
                continue
            request_id = request_id or str(event.get("id") or "")
            for choice in event.get("choices") or []:
                if choice.get("delta", {}).get("content") is not None:
                    first_token_at = first_token_at or time.perf_counter()
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])
            usage = event.get("usage") or {}
            if usage.get("completion_tokens") is not None:
                completion_tokens = int(usage["completion_tokens"])
    finished = time.perf_counter()
    return {
        "request_id": request_id,
        "completion_tokens": completion_tokens,
        "seconds": finished - started,
        "ttft_seconds": None if first_token_at is None else first_token_at - started,
        "finish_reason": finish_reason,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18130/v1/chat/completions")
    parser.add_argument("--model", default="dsx-fusion")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.runs, args.tokens) <= 0 or args.warmup < 0:
        parser.error("runs/tokens must be positive and warmup must be non-negative")

    warmup = [_request_once(args.url, args.model, args.tokens, args.timeout)
              for _ in range(args.warmup)]
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    runs = [_request_once(args.url, args.model, args.tokens, args.timeout)
            for _ in range(args.runs)]
    wall = time.perf_counter() - started
    total_tokens = sum(int(item["completion_tokens"]) for item in runs)
    result = {
        "schema_version": 1,
        "started_at": started_at,
        "interface": "Gateway streaming HTTP/SSE",
        "url": args.url,
        "model": args.model,
        "prompt": PROMPT,
        "seed": SEED,
        "temperature": 0.0,
        "enable_thinking": False,
        "warmup": args.warmup,
        "runs": args.runs,
        "tokens_per_request": args.tokens,
        "completion_tokens": total_tokens,
        "wall_seconds": wall,
        "tokens_per_second": total_tokens / wall,
        "warmup_results": warmup,
        "runs_results": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "tokens_per_second": result["tokens_per_second"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
