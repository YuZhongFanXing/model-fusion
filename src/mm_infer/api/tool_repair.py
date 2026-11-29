from __future__ import annotations

import json
import re
from typing import Any


TOOL_CALL_START = "<tool_call>"
TOOL_CALL_END = "</tool_call>"


def repair_raw_tool_calls_in_chat_response(
    *,
    body: bytes,
    content_type: str,
    request_payload: dict[str, Any],
) -> bytes:
    if "application/json" not in content_type.lower():
        return body
    if not request_payload.get("tools"):
        return body
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return body
    if not isinstance(payload, dict):
        return body

    repaired = False
    for choice in _choices(payload):
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        if message.get("tool_calls"):
            continue
        content = message.get("content")
        if not isinstance(content, str) or TOOL_CALL_START not in content:
            continue
        tool_calls, remaining_content = extract_openai_tool_calls(
            content,
            tools=request_payload.get("tools"),
        )
        if not tool_calls:
            continue
        message["tool_calls"] = tool_calls
        message["content"] = remaining_content or None
        if choice.get("finish_reason") in {None, "stop"}:
            choice["finish_reason"] = "tool_calls"
        repaired = True

    if not repaired:
        return body
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def extract_openai_tool_calls(
    text: str,
    *,
    tools: Any,
) -> tuple[list[dict[str, Any]], str]:
    allowed_names = _allowed_tool_names(tools)
    tool_calls: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    for index, match in enumerate(_tool_call_matches(text)):
        parsed = _parse_tool_call_json(match["raw"])
        if parsed is None:
            continue
        name = parsed.get("name")
        arguments = parsed.get("arguments", {})
        if not isinstance(name, str) or not name:
            continue
        if allowed_names and name not in allowed_names:
            continue
        if not isinstance(arguments, dict):
            continue
        tool_calls.append(
            {
                "id": f"chatcmpl-tool-repair-{index}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        )
        spans.append((int(match["start"]), int(match["end"])))

    remaining = _remove_spans(text, spans).strip()
    return tool_calls, remaining


def _choices(payload: dict[str, Any]) -> list[dict[str, Any]]:
    value = payload.get("choices")
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _tool_call_matches(text: str) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    pattern = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
    for match in pattern.finditer(text):
        matches.append(
            {
                "raw": match.group(1),
                "start": match.start(),
                "end": match.end(),
            }
        )
    if matches:
        return matches

    start = text.find(TOOL_CALL_START)
    if start < 0:
        return []
    raw_start = start + len(TOOL_CALL_START)
    raw = text[raw_start:]
    raw = re.split(r"</(?:ws|answer|think)>", raw, maxsplit=1)[0]
    return [
        {
            "raw": raw,
            "start": start,
            "end": len(text),
        }
    ]


def _parse_tool_call_json(raw: str) -> dict[str, Any] | None:
    cleaned = raw.strip()
    candidates = [cleaned]
    repaired = _repair_json_object(cleaned)
    if repaired != cleaned:
        candidates.append(repaired)
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _repair_json_object(value: str) -> str:
    repaired = value.strip()
    repaired = re.sub(r"</(?:ws|answer|think|tool_call)>.*$", "", repaired, flags=re.DOTALL)
    repaired = repaired.rstrip("` \n\r\t")
    if not repaired.startswith("{"):
        return repaired

    json_end = _find_json_end(repaired)
    truncated = repaired[:json_end]

    stack: list[str] = []
    in_string = False
    escaped = False
    for char in truncated:
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_string:
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            stack.append("}")
        elif char == "[":
            stack.append("]")
        elif char in {"}", "]"} and stack and stack[-1] == char:
            stack.pop()
    if in_string:
        truncated += '"'
    if stack:
        truncated += "".join(reversed(stack))
    return truncated


def _find_json_end(text: str) -> int:
    depth = 0
    in_string = False
    escaped = False
    for i, char in enumerate(text):
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_string:
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char in ("{", "["):
            depth += 1
        elif char in ("}", "]"):
            depth -= 1
            if depth == 0:
                return i + 1
    return len(text)


def _allowed_tool_names(tools: Any) -> set[str]:
    if not isinstance(tools, list):
        return set()
    names: set[str] = set()
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if isinstance(name, str) and name:
            names.add(name)
    return names


def _remove_spans(text: str, spans: list[tuple[int, int]]) -> str:
    if not spans:
        return text
    parts: list[str] = []
    cursor = 0
    for start, end in sorted(spans):
        parts.append(text[cursor:start])
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)
