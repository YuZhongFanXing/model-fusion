from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from .log_policy import should_write_important_event


def write_important_log(event: str, *, path: str | Path | None = None, **fields: object) -> None:
    resolved_path = path if path is not None else os.getenv("MM_INFER_PHASE1_IMPORTANT_LOG_PATH")
    if not resolved_path:
        return
    if not should_write_important_event(event):
        return

    output_path = Path(resolved_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    parts = [_timestamp(), f"event={_format_value(event)}"]
    for key in sorted(fields):
        value = fields[key]
        if value is None:
            continue
        parts.append(f"{key}={_format_value(value)}")
    with output_path.open("a", encoding="utf-8") as file:
        file.write(" ".join(parts) + "\n")
        file.flush()


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _format_value(value: object) -> str:
    text = str(value).replace("\n", "\\n").replace("\r", "\\r")
    if not text:
        return '""'
    if any(char.isspace() for char in text):
        return '"' + text.replace('"', '\\"') + '"'
    return text
