"""Content-free request diagnostics. All durations are local monotonic intervals."""
from collections import OrderedDict
from contextvars import ContextVar
from functools import wraps
import json
import logging
import os
from pathlib import Path
import re
import threading
import time

attempt = ContextVar("fusion_attempt", default=None)
_route = re.compile(r"mm-(?:main|domain)-([a-f0-9]{32})")
_lock = threading.Lock()
_totals = OrderedDict()
_last_warning = 0.


def elapsed_ms(start):
    return round((time.monotonic() - start) * 1000, 3)


def event(name, *, engine_id=None, **fields):
    directory = os.getenv("MM_INFER_LOG_RUN_DIR")
    if not directory:
        return
    match = _route.search(engine_id) if isinstance(engine_id, str) else None
    row = dict(schema_version=1, run_id=Path(directory).name, ts_s=time.time(), pid=os.getpid(),
               event=name, attempt_id=match[1] if match else attempt.get())
    if engine_id:
        row["engine_request_id"] = engine_id
    row.update(fields)
    try:
        with (Path(directory) / f"events-{os.getpid()}.jsonl").open("ab", buffering=0) as stream:
            stream.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
    except OSError:
        global _last_warning
        if time.monotonic() - _last_warning > 60:
            logging.getLogger(__name__).warning("Run log unavailable")
            _last_warning = time.monotonic()


def sample(engine_id, stage, duration_ms):
    directory = os.getenv("MM_INFER_LOG_RUN_DIR")
    if not directory or not engine_id:
        return
    with _lock:
        if engine_id not in _totals:
            match = _route.search(engine_id)
            detailed = bool(match and (Path(directory) / ("detail-" + match[1])).is_file())
            if len(_totals) >= 1024:
                evicted, _ = _totals.popitem(last=False)
                event("stage_summary_evicted", engine_id=evicted)
            _totals[engine_id] = ({}, detailed)
        stages, detailed = _totals[engine_id]
        item = stages.setdefault(stage, {"calls": 0, "total_ms": 0., "max_ms": 0.})
        item["calls"] += 1
        item["total_ms"] += duration_ms
        item["max_ms"] = max(duration_ms, item["max_ms"])
    if detailed:
        event("stage_sample", engine_id=engine_id, stage=stage, duration_ms=duration_ms)


def finish_stages(engine_id):
    with _lock:
        record = _totals.pop(engine_id, None)
    if record:
        event("native_stages", engine_id=engine_id, stages=record[0])


def worker_ipc(role):
    def decorate(fn):
        @wraps(fn)
        def timed(self, payload):
            rid = payload.get("request_id")
            if not os.getenv("MM_INFER_LOG_RUN_DIR"):
                return fn(self, payload)
            stage = f"{role or self.role}.{payload.get('op', 'forward')}"
            record_calls = os.getenv("MM_INFER_LOG_NATIVE_CALLS") == "1"
            process = self.process
            fields = {"stage": stage, "worker_pid": process.pid, "stderr_file": self.log_path.name}
            if record_calls:
                for key in ("prefix", "paths", "tokens", "token_ids", "candidate_ids", "entries"):
                    if isinstance(payload.get(key), (list, tuple)):
                        fields[key + "_count"] = len(payload[key])
                if isinstance(payload.get("paths"), (list, tuple)):
                    fields["max_path_tokens"] = max(map(len, payload["paths"]), default=0)
                event("worker_call_started", engine_id=rid, **fields)
            start = time.monotonic()
            try:
                result = fn(self, payload)
            except Exception as exc:
                event("worker_error", engine_id=rid, **fields, error_code=type(exc).__name__,
                      worker_returncode=process.poll(), duration_ms=elapsed_ms(start))
                raise
            else:
                if record_calls:
                    event("worker_call_finished", engine_id=rid, stage=stage, worker_pid=process.pid,
                          duration_ms=elapsed_ms(start))
                return result
            finally:
                sample(rid, stage, elapsed_ms(start))
        return timed
    return decorate
