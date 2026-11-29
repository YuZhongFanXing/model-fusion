"""Validate the running DSX Gateway and its fixed single-request benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request, urlopen


def generate(base: str, model: str, stream: bool, tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "请用中文连续说明页岩气开发的关键步骤。"}],
        "temperature": 0, "seed": 20260815, "max_tokens": tokens,
        "min_tokens": tokens, "ignore_eos": True, "stream": stream,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    request = Request(base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    text, response_id, usage, finish, ttft, done = "", "", {}, None, None, False
    with urlopen(request, timeout=300) as response:
        assert response.status == 200
        public_id = response.headers.get("X-Request-Id")
        assert public_id, "Missing public request ID"
        if not stream:
            body = json.load(response)
            assert body["model"] == model
            response_id, usage = body["id"], body["usage"]
            choice = body["choices"][0]
            text, finish, done = choice["message"].get("content") or "", choice["finish_reason"], True
        else:
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    continue
                event = json.loads(data)
                assert not event.get("error") and event.get("model") == model, event
                response_id = event.get("id", response_id)
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    fragment = choice.get("delta", {}).get("content") or ""
                    if fragment and ttft is None:
                        ttft = time.perf_counter() - started
                    text += fragment
                    finish = choice.get("finish_reason") or finish
    assert done and finish == "length", (done, finish)
    assert usage.get("completion_tokens") == tokens, usage
    assert text.strip(), "Empty generated content"
    return dict(request_id=response_id, public_request_id=public_id, text=text,
                usage=usage, finish_reason=finish, seconds=time.perf_counter()-started,
                ttft_seconds=ttft)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18130")
    parser.add_argument("--model", default="dsx-fusion")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--api-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    base = args.url.rstrip("/")
    report = dict(model=args.model, checks=[])

    def check(name, operation):
        try:
            value = operation()
            report["checks"].append(dict(name=name, passed=True, result=value))
            return value
        except Exception as exc:
            report["checks"].append(dict(name=name, passed=False, error=str(exc)))
            return None
        finally:
            (args.output_dir / "api-validation.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            print(name, report["checks"][-1]["passed"], flush=True)

    def get(path):
        with urlopen(base + path, timeout=30) as response:
            return json.load(response)

    check("health", lambda: get("/health"))
    check("models", lambda: get("/v1/models"))
    first = check("json_16", lambda: generate(base, args.model, False, 16))
    second = check("sse_16", lambda: generate(base, args.model, True, 16))
    report["checks"].append(dict(name="json_sse_repeat_equal",
                                  passed=bool(first and second and first["text"] == second["text"])))
    check("sse_128", lambda: generate(base, args.model, True, 128))
    check("health_after", lambda: get("/health"))
    report["passed"] = all(item["passed"] for item in report["checks"])
    (args.output_dir / "api-validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if not report["passed"]:
        return 1
    if not args.api_only:
        benchmark = Path(__file__).resolve().parents[2] / "scripts/benchmark_gateway_contract.py"
        for index in (1, 2):
            output = args.output_dir / f"benchmark-{index}.json"
            subprocess.run([sys.executable, str(benchmark), "--url", base + "/v1/chat/completions",
                            "--model", args.model, "--runs", "10", "--warmup", "1", "--tokens", "64",
                            "--output", str(output)], check=True)
            measured = json.loads(output.read_text())
            assert measured["completion_tokens"] == 640
            assert all(row["finish_reason"] == "length" and row["completion_tokens"] == 64
                       for row in measured["warmup_results"] + measured["runs_results"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
