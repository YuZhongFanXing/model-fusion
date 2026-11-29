#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib import error, request


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate live stop/tool/structured/cancel/recovery API behavior"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--url", default="http://127.0.0.1:8100/v1/chat/completions"
    )
    parser.add_argument(
        "--health-url", default="http://127.0.0.1:8100/health"
    )
    parser.add_argument(
        "--main-trace", type=Path, default=Path("var/trace/main-trace.jsonl")
    )
    parser.add_argument("--seed", type=int, default=20260903)
    parser.add_argument("--timeout-s", type=float, default=300.0)
    parser.add_argument("--cancel-wait-s", type=float, default=20.0)
    parser.add_argument(
        "--output", type=Path, default=Path("var/results/openai-feature-checks.json")
    )
    args = parser.parse_args()

    trace_offset = args.main_trace.stat().st_size if args.main_trace.exists() else 0
    checks = [
        _check_stop(args),
        _check_structured_output(args),
        _check_tool_call(args),
        _check_tool_call(args, stream=True),
        _check_tool_call(args, required=True),
    ]
    cancelled = _check_stream_cancel(args)
    checks.append(cancelled)
    checks.append(_check_recovery(args))
    cancel_request_id = str(cancelled.get("request_id") or "")
    cancel_terminal = _wait_for_cancel_terminal(
        args.main_trace,
        trace_offset,
        cancel_request_id,
        timeout_s=args.cancel_wait_s,
    )
    cancelled["terminal_event"] = cancel_terminal
    cancelled["passed"] = bool(cancel_request_id) and cancel_terminal == "lifecycle_abort"

    passed_count = sum(bool(check.get("passed")) for check in checks)
    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "seed": args.seed,
        "check_count": len(checks),
        "passed_count": passed_count,
        "status": "passed" if passed_count == len(checks) else "failed",
        "checks": checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), **payload}, ensure_ascii=False))
    return 0 if payload["status"] == "passed" else 1


def _base_payload(args: argparse.Namespace, prompt: str, *, max_tokens: int) -> dict:
    return {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": args.seed,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def _check_stop(args: argparse.Namespace) -> dict[str, object]:
    payload = _base_payload(
        args,
        "请只输出两个字：安全。不要补充其他内容。",
        max_tokens=64,
    )
    payload["stop"] = ["。"]
    result, contract_error = _post_json(args.url, payload, args.timeout_s)
    choice = _choice(result)
    content = str((choice.get("message") or {}).get("content") or "")
    finish_reason = str(choice.get("finish_reason") or "")
    return {
        "name": "stop_string",
        "passed": not contract_error and finish_reason == "stop" and "。" not in content,
        "contract_error": contract_error,
        "finish_reason": finish_reason,
        "content": content,
        "completion_tokens": _usage_value(result, "completion_tokens"),
    }


def _check_structured_output(args: argparse.Namespace) -> dict[str, object]:
    payload = _base_payload(
        args,
        "入口压力为 6.4MPa，状态正常。按给定 JSON schema 输出。",
        max_tokens=64,
    )
    payload["response_format"] = {
        "type": "json_schema",
        "json_schema": {
            "name": "gas_status",
            "schema": {
                "type": "object",
                "properties": {
                    "pressure": {"type": "number"},
                    "status": {"type": "string"},
                },
                "required": ["pressure", "status"],
                "additionalProperties": False,
            },
        },
    }
    result, contract_error = _post_json(args.url, payload, args.timeout_s)
    choice = _choice(result)
    content = str((choice.get("message") or {}).get("content") or "")
    parsed: object = None
    parse_error = ""
    try:
        parsed = json.loads(content)
    except (TypeError, json.JSONDecodeError) as exc:
        parse_error = f"{type(exc).__name__}: {exc}"
    valid = (
        isinstance(parsed, dict)
        and isinstance(parsed.get("pressure"), (int, float))
        and isinstance(parsed.get("status"), str)
        and set(parsed) == {"pressure", "status"}
    )
    return {
        "name": "structured_output",
        "passed": not contract_error and not parse_error and valid,
        "contract_error": contract_error,
        "parse_error": parse_error,
        "finish_reason": str(choice.get("finish_reason") or ""),
        "content": content,
    }


def _check_tool_call(
    args: argparse.Namespace, *, stream: bool = False, required: bool = False,
) -> dict[str, object]:
    payload = _base_payload(
        args,
        "请调用工具记录入口压力 6.4MPa 和设备 GAS-2048。",
        max_tokens=128,
    )
    payload["tools"] = [
        {
            "type": "function",
            "function": {
                "name": "record_gas_pressure",
                "description": "记录设备入口压力",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "device": {"type": "string"},
                        "pressure_mpa": {"type": "number"},
                    },
                    "required": ["device", "pressure_mpa"],
                },
            },
        }
    ]
    payload["tool_choice"] = {
        "type": "function",
        "function": {"name": "record_gas_pressure"},
    }
    if required:
        payload["tool_choice"] = "required"
    if stream:
        payload["stream"] = True
        result, contract_error = _post_tool_stream(args.url, payload, args.timeout_s)
    else:
        result, contract_error = _post_json(args.url, payload, args.timeout_s)
    choice = _choice(result)
    tool_calls = (choice.get("message") or {}).get("tool_calls") or []
    names = [
        str((item.get("function") or {}).get("name") or "")
        for item in tool_calls
        if isinstance(item, dict)
    ]
    arguments_valid = False
    try:
        arguments = json.loads(tool_calls[0]["function"]["arguments"])
        arguments_valid = (
            isinstance(arguments, dict)
            and arguments.get("device") == "GAS-2048"
            and arguments.get("pressure_mpa") == 6.4
        )
    except (IndexError, KeyError, TypeError, json.JSONDecodeError):
        pass
    return {
        "name": "required_tool_call" if required else "forced_tool_call_stream" if stream else "forced_tool_call",
        "passed": (
            not contract_error
            and names == ["record_gas_pressure"]
            and choice.get("finish_reason") == "tool_calls"
            and arguments_valid
        ),
        "contract_error": contract_error,
        "finish_reason": str(choice.get("finish_reason") or ""),
        "tool_names": names,
        "tool_calls": tool_calls,
        "arguments_valid": arguments_valid,
    }


def _post_tool_stream(url: str, payload: dict, timeout_s: float) -> tuple[dict, str]:
    http_request = request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    calls: dict[int, dict] = {}
    finish = None
    done = False
    try:
        with request.urlopen(http_request, timeout=timeout_s) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                chunk = json.loads(data)
                if chunk.get("error"):
                    return {}, json.dumps(chunk["error"])
                if chunk.get("model", payload["model"]) != payload["model"]:
                    return {}, "stream model alias mismatch"
                for choice in chunk.get("choices") or []:
                    finish = choice.get("finish_reason") or finish
                    for delta in (choice.get("delta") or {}).get("tool_calls") or []:
                        call = calls.setdefault(delta["index"], {"function": {"name": "", "arguments": ""}})
                        for field in ("name", "arguments"):
                            call["function"][field] += (delta.get("function") or {}).get(field) or ""
    except (OSError, error.URLError, ValueError, KeyError) as exc:
        return {}, f"{type(exc).__name__}: {exc}"
    if not done or not finish:
        return {}, "tool stream missing finish or DONE"
    return {"choices": [{"message": {"tool_calls": [calls[i] for i in sorted(calls)]}, "finish_reason": finish}]}, ""


def _check_stream_cancel(args: argparse.Namespace) -> dict[str, object]:
    payload = _base_payload(
        args,
        "持续输出天然气巡检清单，每行一项，直到达到输出上限。",
        max_tokens=512,
    )
    payload.update({"stream": True, "min_tokens": 512, "ignore_eos": True})
    http_request = request.Request(
        args.url,
        data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    request_id = ""
    contract_error = ""
    started = time.perf_counter()
    try:
        response = request.urlopen(http_request, timeout=args.timeout_s)
        try:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                chunk = json.loads(data)
                request_id = str(chunk.get("id") or "")
                break
        finally:
            response.close()
    except (error.URLError, json.JSONDecodeError) as exc:
        contract_error = f"{type(exc).__name__}: {exc}"
    return {
        "name": "stream_cancel",
        "passed": False,
        "contract_error": contract_error,
        "request_id": request_id,
        "client_close_latency_ms": (time.perf_counter() - started) * 1000.0,
    }


def _check_recovery(args: argparse.Namespace) -> dict[str, object]:
    result, contract_error = _post_json(
        args.url,
        _base_payload(args, "请回答：天然气巡检是否需要记录压力？", max_tokens=16),
        args.timeout_s,
    )
    choice = _choice(result)
    content = str((choice.get("message") or {}).get("content") or "")
    health, health_error = _get_json(args.health_url, min(args.timeout_s, 10.0))
    return {
        "name": "post_cancel_recovery",
        "passed": not contract_error and bool(content) and not health_error,
        "contract_error": contract_error,
        "health_error": health_error,
        "health": health,
        "finish_reason": str(choice.get("finish_reason") or ""),
        "content": content,
    }


def _post_json(
    url: str, payload: dict, timeout_s: float
) -> tuple[dict, str]:
    http_request = request.Request(
        url,
        data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(http_request, timeout=timeout_s) as response:
            return json.loads(response.read().decode("utf-8")), ""
    except (error.URLError, json.JSONDecodeError) as exc:
        return {}, f"{type(exc).__name__}: {exc}"


def _get_json(url: str, timeout_s: float) -> tuple[dict, str]:
    try:
        with request.urlopen(url, timeout=timeout_s) as response:
            return json.loads(response.read().decode("utf-8")), ""
    except (error.URLError, json.JSONDecodeError) as exc:
        return {}, f"{type(exc).__name__}: {exc}"


def _choice(result: dict) -> dict:
    choices = result.get("choices") or []
    return choices[0] if choices and isinstance(choices[0], dict) else {}


def _usage_value(result: dict, field: str) -> int:
    try:
        return int((result.get("usage") or {}).get(field) or 0)
    except (TypeError, ValueError):
        return 0


def _wait_for_cancel_terminal(
    path: Path,
    offset: int,
    request_id: str,
    *,
    timeout_s: float,
) -> str:
    if not request_id:
        return ""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        terminal = _cancel_terminal(path, offset, request_id)
        if terminal:
            return terminal
        time.sleep(0.25)
    return ""


def _cancel_terminal(path: Path, offset: int, request_id: str) -> str:
    if not path.exists():
        return ""
    with path.open("r", encoding="utf-8") as handle:
        handle.seek(offset)
        for line in handle:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            candidate = str(event.get("request_id") or "")
            if candidate != request_id and not candidate.startswith(request_id + "-"):
                continue
            name = str(event.get("event") or "")
            if name in {"lifecycle_abort", "lifecycle_finish"}:
                return name
    return ""


if __name__ == "__main__":
    raise SystemExit(main())
