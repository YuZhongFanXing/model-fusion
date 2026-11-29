from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .log_policy import should_write_trace_event
from .request_aggregator import observe_trace_event


def write_trace_event(
    event: str,
    *,
    path: str | Path | None = None,
    **fields: object,
) -> None:
    resolved_path = path if path is not None else os.getenv("MM_INFER_PHASE1_TRACE_PATH")

    payload = {
        "ts_s": time.time(),
        "pid": os.getpid(),
        "event": event,
        **fields,
    }
    observe_trace_event(event, payload)
    if not resolved_path:
        return
    if not should_write_trace_event(event):
        return

    output_path = Path(resolved_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=True, sort_keys=True) + "\n")
