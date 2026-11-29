from __future__ import annotations

import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

from mm_infer.observability import performance as performance_module
from mm_infer.observability.performance import (
    PerformanceRecorder,
    export_request_performance,
)


class PerformanceRecorderTest(unittest.TestCase):
    def test_summary_reports_distribution_and_sparse_diff_shape(self) -> None:
        recorder = PerformanceRecorder()
        for duration in (1.0, 2.0, 10.0):
            recorder.record_span(
                "grpc_round_trip", duration, request_id="req", step_id=1
            )
        recorder.record_diff(
            request_id="req",
            step_id=1,
            dispatch_id=2,
            mask_size=80,
            payload_bytes=960,
            empty_diff=False,
            early_exit_reason=None,
        )
        recorder.record_diff(
            request_id="req",
            step_id=2,
            dispatch_id=3,
            mask_size=0,
            payload_bytes=0,
            empty_diff=True,
            early_exit_reason="normalized_logprob_match",
        )

        summary = recorder.snapshot(request_id="req")

        self.assertEqual(summary["spans"]["grpc_round_trip"]["p50"], 2.0)
        self.assertEqual(summary["spans"]["grpc_round_trip"]["p95"], 10.0)
        self.assertEqual(summary["diff"]["empty_ratio"], 0.5)
        self.assertEqual(
            summary["diff"]["early_exit_reasons"],
            {"normalized_logprob_match": 1},
        )

    def test_span_closes_on_error_and_drain_removes_only_one_request(self) -> None:
        recorder = PerformanceRecorder()
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with recorder.span("domain_forward", request_id="req-a"):
                raise RuntimeError("boom")
        recorder.record_span("domain_forward", 2.0, request_id="req-b")

        drained = recorder.drain_request("req-a")

        self.assertEqual(drained["span_sample_count"], 1)
        self.assertEqual(recorder.snapshot()["span_sample_count"], 1)

    def test_request_export_writes_once_at_terminal_boundary(self) -> None:
        performance_module._RECORDER.reset()
        performance_module._RECORDER.record_span(
            "dispatch_cycle", 3.0, request_id="req"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "performance.jsonl"
            with patch.dict(
                "os.environ",
                {
                    "MM_INFER_PHASE1_PERFORMANCE": "1",
                    "MM_INFER_PHASE1_PERFORMANCE_PATH": str(output),
                },
            ):
                export_request_performance("req", role="main")

            content = output.read_text(encoding="utf-8")

        self.assertIn('"role": "main"', content)
        self.assertEqual(performance_module._RECORDER.snapshot()["span_sample_count"], 0)


if __name__ == "__main__":
    unittest.main()
