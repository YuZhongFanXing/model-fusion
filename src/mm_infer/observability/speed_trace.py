from __future__ import annotations
import json
import os
import threading
import time
from pathlib import Path

_LOCK = threading.Lock()
_ACTIVE: dict[str, float] = {}

def speed_span(request_id: str, name: str, duration_ms: float) -> None:
    path = os.getenv("MM_INFER_PHASE3_SPEED_TRACE_PATH", "").strip()
    if not path or not request_id:
        return
    payload = {"ts_s": time.time(), "pid": os.getpid(), "request_id": str(request_id), "event": "speed_span", "name": name, "duration_ms": float(duration_ms)}
    with _LOCK, Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")

def speed_finish(request_id: str) -> None:
    return
