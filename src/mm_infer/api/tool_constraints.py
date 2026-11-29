from __future__ import annotations

import json
from typing import Any


def hermes_tool_structural_tag(payload: dict[str, Any]) -> str | None:
    tools = payload.get("tools")
    tool_choice = payload.get("tool_choice", "auto")
    if not isinstance(tools, list) or not tools or tool_choice == "none":
        return None

    selected_name = _selected_tool_name(tool_choice)
    variants = []
    seen_names: set[str] = set()
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not name or name in seen_names:
            continue
        if selected_name is not None and name != selected_name:
            continue
        parameters = function.get("parameters")
        if not isinstance(parameters, dict):
            parameters = {"type": "object"}
        variants.append(
            _tool_call_variant(
                name=name, parameters=_normalize_json_schema(parameters)
            )
        )
        seen_names.add(name)

    if not variants:
        return None

    schema = variants[0] if len(variants) == 1 else {"oneOf": variants}
    required = tool_choice == "required" or selected_name is not None
    structural_tag = {
        "type": "structural_tag",
        "format": {
            "type": "triggered_tags",
            "triggers": ["<tool_call>"],
            "tags": [
                {
                    "type": "tag",
                    "begin": "<tool_call>\n",
                    "content": {"type": "json_schema", "json_schema": schema},
                    "end": "\n</tool_call>",
                }
            ],
            "at_least_one": required,
            "stop_after_first": payload.get("parallel_tool_calls") is False,
            "excludes": [],
        },
    }
    return json.dumps(structural_tag, ensure_ascii=False, separators=(",", ":"))


def _selected_tool_name(tool_choice: Any) -> str | None:
    if not isinstance(tool_choice, dict):
        return None
    function = tool_choice.get("function")
    if not isinstance(function, dict):
        return None
    name = function.get("name")
    return name if isinstance(name, str) and name else None


def _tool_call_variant(*, name: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "name": {"const": name},
            "arguments": parameters,
        },
        "required": ["name", "arguments"],
        "additionalProperties": False,
    }


def _normalize_json_schema(value: Any) -> Any:
    """Normalize common Python-style aliases found in function registries."""
    if isinstance(value, list):
        return [_normalize_json_schema(item) for item in value]
    if not isinstance(value, dict):
        return value
    normalized = {
        key: _normalize_json_schema(item) for key, item in value.items()
    }
    schema_type = normalized.get("type")
    if isinstance(schema_type, str):
        normalized["type"] = {
            "dict": "object",
            "float": "number",
            "int": "integer",
            "tuple": "array",
            "str": "string",
        }.get(schema_type, schema_type)
        if normalized["type"] == "any":
            normalized.pop("type", None)
    return normalized
