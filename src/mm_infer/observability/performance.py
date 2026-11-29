from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import statistics
import threading
import time
from typing import Iterator


@dataclass(frozen=True)
class PerformanceSample:
    name: str
    duration_ms: float
    request_id: str = ""
    step_id: int = 0
    dispatch_id: int = 0


@dataclass(frozen=True)
class SparseDiffSample:
    request_id: str
    step_id: int
    dispatch_id: int
    mask_size: int
    payload_bytes: int
    empty_diff: bool
    early_exit_reason: str | None


class PerformanceRecorder:
    """In-memory performance samples; callers choose when to export or drain."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spans: list[PerformanceSample] = []
        self._diffs: list[SparseDiffSample] = []

    def record_span(
        self,
        name: str,
        duration_ms: float,
        *,
        request_id: str = "",
        step_id: int = 0,
        dispatch_id: int = 0,
    ) -> None:
        if not name or duration_ms < 0.0:
            raise ValueError("performance span requires a name and non-negative duration")
        sample = PerformanceSample(
            name=name,
            duration_ms=float(duration_ms),
            request_id=request_id,
            step_id=int(step_id),
            dispatch_id=int(dispatch_id),
        )
        with self._lock:
            self._spans.append(sample)

    def record_diff(
        self,
        *,
        request_id: str,
        step_id: int,
        dispatch_id: int,
        mask_size: int,
        payload_bytes: int,
        empty_diff: bool,
        early_exit_reason: str | None,
    ) -> None:
        if mask_size < 0 or payload_bytes < 0:
            raise ValueError("sparse diff metrics must be non-negative")
        sample = SparseDiffSample(
            request_id=request_id,
            step_id=int(step_id),
            dispatch_id=int(dispatch_id),
            mask_size=int(mask_size),
            payload_bytes=int(payload_bytes),
            empty_diff=bool(empty_diff),
            early_exit_reason=early_exit_reason,
        )
        with self._lock:
            self._diffs.append(sample)

    @contextmanager
    def span(
        self,
        name: str,
        *,
        request_id: str = "",
        step_id: int = 0,
        dispatch_id: int = 0,
    ) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.record_span(
                name,
                (time.perf_counter() - started) * 1000.0,
                request_id=request_id,
                step_id=step_id,
                dispatch_id=dispatch_id,
            )

    def snapshot(self, *, request_id: str | None = None) -> dict[str, object]:
        with self._lock:
            spans = [
                sample
                for sample in self._spans
                if request_id is None or sample.request_id == request_id
            ]
            diffs = [
                sample
                for sample in self._diffs
                if request_id is None or sample.request_id == request_id
            ]
        grouped: dict[str, list[float]] = {}
        for sample in spans:
            grouped.setdefault(sample.name, []).append(sample.duration_ms)
        mask_sizes = [sample.mask_size for sample in diffs]
        payload_sizes = [sample.payload_bytes for sample in diffs]
        early_exits: dict[str, int] = {}
        for sample in diffs:
            if sample.early_exit_reason:
                early_exits[sample.early_exit_reason] = (
                    early_exits.get(sample.early_exit_reason, 0) + 1
                )
        return {
            "span_sample_count": len(spans),
            "diff_sample_count": len(diffs),
            "spans": {
                name: _distribution(values) for name, values in sorted(grouped.items())
            },
            "diff": {
                "mask_size": _distribution(mask_sizes),
                "payload_bytes": _distribution(payload_sizes),
                "empty_count": sum(sample.empty_diff for sample in diffs),
                "empty_ratio": (
                    sum(sample.empty_diff for sample in diffs) / len(diffs)
                    if diffs
                    else 0.0
                ),
                "early_exit_reasons": early_exits,
            },
            "raw_spans": [asdict(sample) for sample in spans],
            "raw_diffs": [asdict(sample) for sample in diffs],
        }

    def drain_request(self, request_id: str) -> dict[str, object]:
        snapshot = self.snapshot(request_id=request_id)
        with self._lock:
            self._spans = [sample for sample in self._spans if sample.request_id != request_id]
            self._diffs = [sample for sample in self._diffs if sample.request_id != request_id]
        return snapshot

    def reset(self) -> None:
        with self._lock:
            self._spans.clear()
            self._diffs.clear()


_RECORDER = PerformanceRecorder()
_EXPORT_LOCK = threading.Lock()


def performance_recorder() -> PerformanceRecorder | None:
    return _RECORDER if os.getenv("MM_INFER_PHASE1_PERFORMANCE") == "1" else None


def export_request_performance(request_id: str, *, role: str) -> None:
    output = os.getenv("MM_INFER_PHASE1_PERFORMANCE_PATH", "").strip()
    recorder = performance_recorder()
    if recorder is None or not output:
        return
    payload = {
        "request_id": request_id,
        "role": role,
        "summary": recorder.drain_request(request_id),
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True) + "\n"
    with _EXPORT_LOCK, path.open("a", encoding="utf-8") as handle:
        handle.write(encoded)


def _distribution(values: list[float] | list[int]) -> dict[str, float | int]:
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    ordered = sorted(float(value) for value in values)
    return {
        "count": len(ordered),
        "mean": statistics.fmean(ordered),
        "p50": _nearest_rank(ordered, 0.50),
        "p95": _nearest_rank(ordered, 0.95),
        "max": ordered[-1],
    }


def _nearest_rank(ordered: list[float], quantile: float) -> float:
    index = max(0, min(len(ordered) - 1, int(quantile * len(ordered) + 0.999999) - 1))
    return ordered[index]
