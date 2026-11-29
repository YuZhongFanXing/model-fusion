from __future__ import annotations

import unittest


from mm_infer.observability.diagnosis import diagnose_request, diagnose_trace
from mm_infer.observability.trace_summary import summarize_requests
from mm_infer.protocol import (
    SparseDiff,
)


class TraceDiagnosisIntegrationTest(unittest.TestCase):
    def test_sync_summary_backward_compatible(self) -> None:
        request_id = "req-sync-compat"
        events = [
            {
                "event": "dispatch_lifecycle_sessions",
                "request_ids": [request_id],
                "step_id": 1,
                "dispatch_id": 3,
            },
            {
                "event": "main_fusion_applied",
                "request_id": request_id,
                "step_id": 1,
                "dispatch_id": 3,
            },
            {
                "event": "commit_events",
                "committed_request_ids": [request_id],
                "token_ids_by_request": {request_id: [5]},
                "step_ids_by_request": {request_id: 1},
                "dispatch_ids_by_request": {request_id: 3},
            },
        ]
        summary = summarize_requests(events)[request_id]
        self.assertEqual(summary["dispatch_count"], 1)
        self.assertEqual(summary["dispatch_modes"], {"sync": 1})
        self.assertEqual(summary["fusion_step_count"], 1)
        self.assertEqual(summary["committed_token_count"], 1)
        self.assertEqual(summary["async_result_count"], 0)
        self.assertEqual(summary["async_error_count"], 0)
        self.assertEqual(summary["timeout_count"], 0)
    def test_summary_counts_per_event_type(self) -> None:
        request_id = "req-error-counts"
        events = [
            {
                "event": "dispatch_lifecycle_sessions_async",
                "request_ids": [request_id],
                "step_id": 2,
                "dispatch_id": 5,
            },
            {
                "event": "async_run_step_result",
                "request_id": request_id,
                "step_id": 2,
                "dispatch_id": 5,
                "has_diff": False,
                "error_code": "DomainTimeout",
            },
            {
                "event": "async_run_step_error",
                "request_id": request_id,
                "step_id": 2,
                "dispatch_id": 5,
                "error_code": "GRPC_RESOURCE_EXHAUSTED",
            },
            {
                "event": "main_fusion_diff_wait_timeout",
                "request_ids": [request_id],
                "step_id": 2,
                "dispatch_id": 5,
            },
            {
                "event": "main_fusion_diff_missing",
                "request_ids": [request_id],
                "step_id": 2,
                "dispatch_id": 5,
            },
            {
                "event": "main_fusion_diff_error",
                "request_ids": [request_id],
                "step_id": 2,
                "dispatch_id": 5,
            },
        ]
        summary = summarize_requests(events)[request_id]
        self.assertEqual(summary["dispatch_count"], 1)
        self.assertEqual(summary["dispatch_modes"], {"async": 1})
        self.assertEqual(summary["async_result_count"], 1)
        self.assertEqual(summary["async_error_count"], 1)
        self.assertEqual(summary["timeout_count"], 1)
        self.assertEqual(summary["missing_count"], 1)
        self.assertEqual(summary["fusion_error_count"], 1)
        self.assertEqual(len(summary["error_codes"]), 5)
    def test_diagnosis_async_dispatch_missing_result(self) -> None:
        request_id = "req-async-orphan"
        events = [
            {
                "event": "dispatch_lifecycle_sessions_async",
                "request_ids": [request_id],
                "step_id": 1,
                "dispatch_id": 1,
            },
        ]
        result = diagnose_request(events, request_id=request_id)
        codes = [issue["code"] for issue in result["issues"]]
        self.assertIn("AsyncDispatchMissingResult", codes)
        self.assertTrue(result["ok"])
    def test_diagnosis_async_result_missing_diff(self) -> None:
        request_id = "req-async-nodiff"
        events = [
            {
                "event": "dispatch_lifecycle_sessions_async",
                "request_ids": [request_id],
                "step_id": 1,
                "dispatch_id": 1,
            },
            {
                "event": "async_run_step_result",
                "request_id": request_id,
                "step_id": 1,
                "dispatch_id": 1,
                "has_diff": False,
            },
        ]
        result = diagnose_request(events, request_id=request_id)
        codes = [issue["code"] for issue in result["issues"]]
        self.assertIn("AsyncResultMissingDiff", codes)
    def test_diagnosis_async_run_step_error(self) -> None:
        request_id = "req-async-error"
        events = [
            {
                "event": "dispatch_lifecycle_sessions_async",
                "request_ids": [request_id],
                "step_id": 1,
                "dispatch_id": 1,
            },
            {
                "event": "async_run_step_error",
                "request_id": request_id,
                "step_id": 1,
                "dispatch_id": 1,
                "error_code": "MODEL_CRASH",
            },
        ]
        result = diagnose_request(events, request_id=request_id)
        codes = [issue["code"] for issue in result["issues"]]
        self.assertIn("AsyncRunStepError", codes)
        self.assertTrue(result["ok"])
    def test_diagnosis_fusion_error_without_terminal(self) -> None:
        request_id = "req-fusionerr-orphan"
        events = [
            {
                "event": "dispatch_lifecycle_sessions_async",
                "request_ids": [request_id],
                "step_id": 1,
                "dispatch_id": 1,
            },
            {
                "event": "main_fusion_diff_wait_timeout",
                "request_ids": [request_id],
                "step_id": 1,
                "dispatch_id": 1,
            },
        ]
        result = diagnose_request(events, request_id=request_id)
        codes = [issue["code"] for issue in result["issues"]]
        self.assertIn("FusionErrorWithoutTerminalEvidence", codes)
        self.assertIn("AsyncDispatchMissingResult", codes)
    def test_diagnosis_commit_without_fusion(self) -> None:
        request_id = "req-commit-nofusion"
        events = [
            {
                "event": "dispatch_lifecycle_sessions",
                "request_ids": [request_id],
                "step_id": 2,
                "dispatch_id": 6,
            },
            {
                "event": "commit_events",
                "committed_request_ids": [request_id],
                "token_ids_by_request": {request_id: [99]},
                "step_ids_by_request": {request_id: 2},
                "dispatch_ids_by_request": {request_id: 6},
            },
        ]
        result = diagnose_request(events, request_id=request_id)
        codes = [issue["code"] for issue in result["issues"]]
        self.assertIn("CommitWithoutFusion", codes)
        self.assertFalse(result["ok"])
    def test_diagnosis_late_diff_not_observable(self) -> None:
        request_id = "req-latediff-unknown"
        events = [
            {
                "event": "dispatch_lifecycle_sessions_async",
                "request_ids": [request_id],
                "step_id": 1,
                "dispatch_id": 1,
            },
            {
                "event": "async_run_step_result",
                "request_id": request_id,
                "step_id": 1,
                "dispatch_id": 1,
                "has_diff": True,
            },
            {
                "event": "main_fusion_applied",
                "request_id": request_id,
                "step_id": 1,
                "dispatch_id": 1,
            },
        ]
        result = diagnose_request(events, request_id=request_id)
        codes = [issue["code"] for issue in result["issues"]]
        self.assertIn("LateDiffNotObservable", codes)
        self.assertTrue(result["ok"])
    def test_diagnose_trace_auto_detect_and_empty(self) -> None:
        result = diagnose_trace([], request_id=None)
        self.assertFalse(result["ok"])
        self.assertIn("no requests found", result["error"])

        request_id = "req-auto"
        events = [
            {
                "event": "dispatch_lifecycle_sessions",
                "request_ids": [request_id],
                "step_id": 1,
                "dispatch_id": 1,
            },
            {
                "event": "main_fusion_applied",
                "request_id": request_id,
                "step_id": 1,
                "dispatch_id": 1,
            },
            {
                "event": "commit_events",
                "committed_request_ids": [request_id],
                "token_ids_by_request": {request_id: [7]},
                "step_ids_by_request": {request_id: 1},
                "dispatch_ids_by_request": {request_id: 1},
            },
        ]
        result = diagnose_trace(events, request_id=None)
        self.assertTrue(result["ok"])
        self.assertEqual(result["request_id"], request_id)
    def test_diagnose_trace_request_not_found(self) -> None:
        events = [
            {
                "event": "dispatch_lifecycle_sessions",
                "request_ids": ["other-req"],
                "step_id": 1,
            },
        ]
        result = diagnose_trace(events, request_id="nonexistent")
        self.assertFalse(result["ok"])
        self.assertIn("not found", result["error"])
    def test_fusion_trace_tfs_vocab_fields(self) -> None:
        from mm_infer.main import MainFusionTrace

        trace = MainFusionTrace(
            request_id="req-tfs",
            batch_index=0,
            wait_ms=5.0,
            token_ids=[10, 20],
            deltas=[1.0, -2.0],
            before_logits=[0.5, 1.0],
            after_logits=[1.5, -1.0],
            mask_token_count=2,
            filtered_token_count=0,
            effective_vocab_size=151936,
            domain_returned_token_ids=[10, 20, 99],
            filtered_out_token_ids=[99],
        )
        self.assertEqual(trace.effective_vocab_size, 151936)
        self.assertEqual(trace.domain_returned_token_ids, [10, 20, 99])
        self.assertEqual(trace.filtered_out_token_ids, [99])
        self.assertEqual(trace.token_ids, [10, 20])
    def test_fusion_trace_defaults_domain_returned_from_token_ids(self) -> None:
        from mm_infer.main import MainFusionTrace

        trace = MainFusionTrace(
            request_id="req-defaults",
            batch_index=0,
            wait_ms=0,
            token_ids=[7, 8],
            deltas=[0.1, 0.2],
            before_logits=[],
            after_logits=[],
            mask_token_count=2,
        )
        self.assertEqual(trace.domain_returned_token_ids, [7, 8])
        self.assertEqual(trace.filtered_out_token_ids, [])
    def test_diff_arrival_timestamp(self) -> None:
        from mm_infer.main import StaticSparseDiffProvider

        provider = StaticSparseDiffProvider({})
        self.assertIsNone(provider.diff_arrival_ts_s("req-ts"))

        provider.set_diff(
            "req-ts",
            SparseDiff(
                mode="tfs_corrected_delta",
                score_space="log_probs",
                token_ids=[1],
                deltas=[0.5],
                mask_token_count=1,
                payload_bytes=8,
            ),
        )
        arrival = provider.diff_arrival_ts_s("req-ts")
        self.assertIsNotNone(arrival)
        self.assertGreater(arrival, 0)
        self.assertTrue(provider.has_diff("req-ts"))
if __name__ == "__main__":
    unittest.main()
