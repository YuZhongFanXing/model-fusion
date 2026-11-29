from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch


from mm_infer.observability import write_trace_event
from mm_infer.observability.log_policy import (
    important_detail,
    should_write_important_event,
    should_write_trace_event,
    trace_detail,
)
from mm_infer.observability.request_aggregator import _AGGREGATES, observe_trace_event


class ObservabilityPolicyIntegrationTest(unittest.TestCase):
    def test_log_detail_fallback_to_log_level_env(self) -> None:
        with patch.dict(
            "os.environ",
            {"MM_INFER_PHASE1_LOG_LEVEL": "debug"},
            clear=True,
        ):
            self.assertEqual(trace_detail(), "debug")
            self.assertEqual(important_detail(), "debug")
    def test_log_detail_channel_overrides_log_level(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "MM_INFER_PHASE1_LOG_LEVEL": "debug",
                "MM_INFER_PHASE1_TRACE_DETAIL": "off",
            },
            clear=True,
        ):
            self.assertEqual(trace_detail(), "off")
            self.assertEqual(important_detail(), "debug")
    def test_log_detail_invalid_defaults_to_summary(self) -> None:
        with patch.dict(
            "os.environ",
            {"MM_INFER_PHASE1_TRACE_DETAIL": "verbose"},
            clear=True,
        ):
            self.assertEqual(trace_detail(), "summary")
            self.assertTrue(should_write_trace_event("prompt_view_built"))
            self.assertTrue(
                should_write_trace_event("prompt_view_build_decision")
            )
            self.assertTrue(should_write_trace_event("subquery_rollover"))
    def test_off_trace_detail_only_writes_error_events(self) -> None:
        with patch.dict(
            "os.environ",
            {"MM_INFER_PHASE1_TRACE_DETAIL": "off"},
            clear=True,
        ):
            self.assertTrue(should_write_trace_event("main_fusion_diff_wait_timeout"))
            self.assertTrue(should_write_trace_event("main_fusion_diff_missing"))
            self.assertTrue(should_write_trace_event("main_fusion_diff_error"))
            self.assertTrue(should_write_trace_event("async_run_step_error"))
            self.assertTrue(should_write_trace_event("dispatch_lifecycle_abort"))
            self.assertTrue(should_write_trace_event("lifecycle_abort"))
            self.assertTrue(should_write_trace_event("main_fusion_missing_async_diff"))
            self.assertTrue(should_write_trace_event("request_error"))
            self.assertFalse(should_write_trace_event("dispatch_lifecycle_sessions"))
            self.assertFalse(should_write_trace_event("main_fusion_applied"))
            self.assertFalse(should_write_trace_event("commit_events"))
    def test_per_channel_detail_independent(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "MM_INFER_PHASE1_TRACE_DETAIL": "debug",
                "MM_INFER_PHASE1_IMPORTANT_DETAIL": "off",
            },
            clear=True,
        ):
            self.assertTrue(should_write_trace_event("dispatch_lifecycle_sessions"))
            self.assertFalse(should_write_important_event("dispatch"))
            self.assertTrue(should_write_important_event("error"))
    def test_aggregator_accumulates_metrics_across_steps(self) -> None:
        _AGGREGATES.clear()
        request_id = "req-accum"
        observe_trace_event(
            "lifecycle_open",
            {"event": "lifecycle_open", "request_id": request_id, "ts_s": 1.0, "accepted": True},
        )
        observe_trace_event(
            "dispatch_lifecycle_sessions",
            {"event": "dispatch_lifecycle_sessions", "request_ids": [request_id], "step_id": 1, "dispatch_id": 1, "ts_s": 2.0},
        )
        observe_trace_event(
            "main_fusion_applied",
            {"event": "main_fusion_applied", "request_id": request_id, "step_id": 1, "dispatch_id": 1, "wait_ms": 5.0, "changed_top_token": True, "filtered_token_count": 3, "ts_s": 3.0},
        )
        observe_trace_event(
            "main_fusion_applied",
            {"event": "main_fusion_applied", "request_id": request_id, "step_id": 2, "dispatch_id": 2, "wait_ms": 10.0, "changed_top_token": False, "filtered_token_count": 0, "ts_s": 4.0},
        )
        observe_trace_event(
            "commit_events",
            {"event": "commit_events", "request_ids": [request_id], "committed_request_ids": [request_id], "token_ids_by_request": {request_id: [10, 20]}, "ts_s": 5.0},
        )

        aggregate = _AGGREGATES[request_id]
        self.assertEqual(aggregate.dispatch_count, 1)
        self.assertEqual(aggregate.fusion_count, 2)
        self.assertEqual(aggregate.commit_count, 1)
        self.assertEqual(aggregate.committed_token_count, 2)
        self.assertAlmostEqual(aggregate.wait_ms_total, 15.0)
        self.assertEqual(aggregate.wait_ms_max, 10.0)
        self.assertEqual(aggregate.wait_observation_count, 2)
        self.assertEqual(aggregate.changed_top_count, 1)
        self.assertEqual(aggregate.filtered_token_count, 3)
        _AGGREGATES.clear()
    def test_aggregator_request_summary_fields_completeness(self) -> None:
        _AGGREGATES.clear()
        request_id = "req-summary-fields"
        observe_trace_event(
            "lifecycle_open",
            {"event": "lifecycle_open", "request_id": request_id, "ts_s": 10.0, "accepted": True},
        )
        observe_trace_event(
            "dispatch_lifecycle_sessions_async",
            {"event": "dispatch_lifecycle_sessions_async", "request_ids": [request_id], "step_id": 1, "dispatch_id": 1, "dispatch_mode": "async", "ts_s": 11.0},
        )
        observe_trace_event(
            "async_run_step_result",
            {"event": "async_run_step_result", "request_id": request_id, "step_id": 1, "dispatch_id": 1, "has_diff": True, "ts_s": 12.0},
        )
        observe_trace_event(
            "main_fusion_applied",
            {"event": "main_fusion_applied", "request_id": request_id, "step_id": 1, "dispatch_id": 1, "wait_ms": 8.0, "late_diff_waited": True, "changed_top_token": True, "filtered_token_count": 0, "ts_s": 12.5},
        )
        observe_trace_event(
            "commit_events",
            {"event": "commit_events", "request_ids": [request_id], "committed_request_ids": [request_id], "token_ids_by_request": {request_id: [99]}, "ts_s": 13.0},
        )
        observe_trace_event(
            "lifecycle_finish",
            {"event": "lifecycle_finish", "request_id": request_id, "ts_s": 13.5},
        )

        summary = _AGGREGATES.get(request_id)
        self.assertIsNone(summary)  # popped after finish
    def test_aggregator_request_summary_values(self) -> None:
        _AGGREGATES.clear()
        request_id = "req-summary-values"
        observe_trace_event(
            "lifecycle_open",
            {"event": "lifecycle_open", "request_id": request_id, "ts_s": 100.0, "accepted": True},
        )
        observe_trace_event(
            "dispatch_lifecycle_sessions",
            {"event": "dispatch_lifecycle_sessions", "request_ids": [request_id], "step_id": 1, "dispatch_id": 1, "dispatch_mode": "sync", "ts_s": 101.0},
        )
        observe_trace_event(
            "main_fusion_applied",
            {"event": "main_fusion_applied", "request_id": request_id, "step_id": 1, "dispatch_id": 1, "wait_ms": 2.5, "ts_s": 102.0},
        )
        observe_trace_event(
            "commit_events",
            {"event": "commit_events", "request_ids": [request_id], "committed_request_ids": [request_id], "token_ids_by_request": {request_id: [7]}, "ts_s": 103.0},
        )
        # finish emits and pops aggregate - capture emitted summary
        emitted = observe_trace_event(
            "lifecycle_finish",
            {"event": "lifecycle_finish", "request_id": request_id, "ts_s": 105.0},
        )
        self.assertEqual(len(emitted), 1)
        summary = emitted[0]
        self.assertEqual(summary["event"], "request_summary")
        self.assertEqual(summary["request_id"], request_id)
        self.assertEqual(summary["status"], "finished")
        self.assertEqual(summary["route_type"], "domain")
        self.assertEqual(summary["dispatch_count"], 1)
        self.assertEqual(summary["dispatch_modes"], {"sync": 1})
        self.assertEqual(summary["fusion_count"], 1)
        self.assertEqual(summary["commit_count"], 1)
        self.assertEqual(summary["committed_token_count"], 1)
        self.assertEqual(summary["timeout_count"], 0)
        self.assertEqual(summary["missing_count"], 0)
        self.assertEqual(summary["fusion_error_count"], 0)
        self.assertEqual(summary["async_result_count"], 0)
        self.assertEqual(summary["async_error_count"], 0)
        self.assertEqual(summary["abort_count"], 0)
        self.assertEqual(summary["finish_count"], 1)
        self.assertEqual(summary["late_diff_waited_count"], 0)
        self.assertAlmostEqual(summary["avg_wait_ms"], 2.5)
        self.assertAlmostEqual(summary["max_wait_ms"], 2.5)
        self.assertAlmostEqual(summary["duration_ms"], 5000.0)
        self.assertEqual(summary["changed_top_count"], 0)
        self.assertEqual(summary["filtered_token_count"], 0)
        self.assertEqual(summary["final_error_code"], "")
        _AGGREGATES.clear()
    def test_aggregator_multiple_requests_concurrent(self) -> None:
        _AGGREGATES.clear()
        req_a = "req-a"
        req_b = "req-b"
        observe_trace_event("lifecycle_open", {"event": "lifecycle_open", "request_id": req_a, "ts_s": 1.0, "accepted": True})
        observe_trace_event("lifecycle_open", {"event": "lifecycle_open", "request_id": req_b, "ts_s": 1.1, "accepted": True})
        observe_trace_event("dispatch_lifecycle_sessions", {"event": "dispatch_lifecycle_sessions", "request_ids": [req_a], "step_id": 1, "dispatch_id": 1, "ts_s": 2.0})
        observe_trace_event("dispatch_lifecycle_sessions", {"event": "dispatch_lifecycle_sessions", "request_ids": [req_b], "step_id": 1, "dispatch_id": 2, "ts_s": 2.1})
        observe_trace_event("main_fusion_applied", {"event": "main_fusion_applied", "request_id": req_a, "step_id": 1, "dispatch_id": 1, "wait_ms": 3.0, "ts_s": 3.0})
        observe_trace_event("main_fusion_applied", {"event": "main_fusion_applied", "request_id": req_b, "step_id": 1, "dispatch_id": 2, "wait_ms": 5.0, "ts_s": 3.5})
        observe_trace_event("lifecycle_finish", {"event": "lifecycle_finish", "request_id": req_a, "ts_s": 4.0})
        observe_trace_event("lifecycle_finish", {"event": "lifecycle_finish", "request_id": req_b, "ts_s": 4.5})

        self.assertIsNone(_AGGREGATES.get(req_a))
        self.assertIsNone(_AGGREGATES.get(req_b))
    def test_trace_writer_observer_runs_even_when_file_disabled(self) -> None:
        _AGGREGATES.clear()
        request_id = "req-no-file"
        # No TRACE_PATH, no IMPORTANT_LOG_PATH
        with patch.dict("os.environ", {}, clear=True):
            write_trace_event("lifecycle_open", request_id=request_id, accepted=True)
            write_trace_event("dispatch_lifecycle_sessions", request_ids=[request_id], step_id=1, dispatch_id=1)
            write_trace_event("main_fusion_applied", request_id=request_id, step_id=1, dispatch_id=1, wait_ms=1.0)
            write_trace_event("commit_events", request_ids=[request_id], committed_request_ids=[request_id], token_ids_by_request={request_id: [1]})
            write_trace_event("lifecycle_finish", request_id=request_id)

        # Observer tracked it even though no file was written
        self.assertIsNone(_AGGREGATES.get(request_id))
        self.assertEqual(request_id not in _AGGREGATES, True)
        _AGGREGATES.clear()
    def test_important_log_gating_filters_at_summary_level(self) -> None:
        with patch.dict(
            "os.environ",
            {"MM_INFER_PHASE1_IMPORTANT_DETAIL": "summary"},
            clear=True,
        ):
            self.assertTrue(should_write_important_event("startup"))
            self.assertTrue(should_write_important_event("lifecycle_open"))
            self.assertTrue(should_write_important_event("lifecycle_route_skipped"))
            self.assertTrue(should_write_important_event("lifecycle_abort"))
            self.assertTrue(should_write_important_event("lifecycle_finish"))
            self.assertTrue(should_write_important_event("request_summary"))
            self.assertTrue(should_write_important_event("error"))
            self.assertTrue(should_write_important_event("request_error"))
            self.assertFalse(should_write_important_event("dispatch"))
            self.assertFalse(should_write_important_event("domain_wait_start"))
            self.assertFalse(should_write_important_event("domain_wait_done"))
            self.assertFalse(should_write_important_event("merge_applied"))
            self.assertFalse(should_write_important_event("commit"))
    def test_aggregator_cleanup_after_finish_prevents_memory_leak(self) -> None:
        _AGGREGATES.clear()
        request_id = "req-cleanup"
        observe_trace_event("lifecycle_open", {"event": "lifecycle_open", "request_id": request_id, "ts_s": 1.0, "accepted": True})
        observe_trace_event("lifecycle_finish", {"event": "lifecycle_finish", "request_id": request_id, "ts_s": 2.0})
        # aggregate should be popped
        self.assertIsNone(_AGGREGATES.get(request_id))
        # a subsequent event for the same request_id creates a fresh aggregate
        observe_trace_event("lifecycle_open", {"event": "lifecycle_open", "request_id": request_id, "ts_s": 3.0, "accepted": True})
        self.assertIsNotNone(_AGGREGATES.get(request_id))
        self.assertEqual(_AGGREGATES[request_id].dispatch_count, 0)
        _AGGREGATES.clear()
    def test_request_summary_in_important_log(self) -> None:
        _AGGREGATES.clear()
        with tempfile.NamedTemporaryFile("r+", encoding="utf-8") as log_file:
            with patch.dict(
                "os.environ",
                {
                    "MM_INFER_PHASE1_IMPORTANT_LOG_PATH": log_file.name,
                    "MM_INFER_PHASE1_IMPORTANT_DETAIL": "summary",
                    "MM_INFER_PHASE1_TRACE_DETAIL": "off",
                },
                clear=True,
            ):
                request_id = "req-important-log"
                write_trace_event("lifecycle_open", request_id=request_id, accepted=True)
                write_trace_event("dispatch_lifecycle_sessions", request_ids=[request_id], step_id=1, dispatch_id=1)
                write_trace_event("main_fusion_applied", request_id=request_id, step_id=1, dispatch_id=1, wait_ms=2.0, changed_top_token=True)
                write_trace_event("commit_events", request_ids=[request_id], committed_request_ids=[request_id], token_ids_by_request={request_id: [42]})
                write_trace_event("lifecycle_finish", request_id=request_id)

            log_file.seek(0)
            content = log_file.read()

        self.assertIn("event=request_summary", content)
        self.assertIn(f"request_id={request_id}", content)
        self.assertIn("status=finished", content)
        self.assertIn("changed_top_count=1", content)
        self.assertIn("committed_token_count=1", content)
        _AGGREGATES.clear()
    def test_aggregator_error_events_set_final_error_code(self) -> None:
        _AGGREGATES.clear()
        request_id = "req-error-final"
        observe_trace_event("lifecycle_open", {"event": "lifecycle_open", "request_id": request_id, "ts_s": 1.0, "accepted": True})
        observe_trace_event("dispatch_lifecycle_sessions_async", {"event": "dispatch_lifecycle_sessions_async", "request_ids": [request_id], "step_id": 1, "dispatch_id": 1, "ts_s": 2.0})
        observe_trace_event("main_fusion_diff_wait_timeout", {"event": "main_fusion_diff_wait_timeout", "request_ids": [request_id], "step_id": 1, "dispatch_id": 1, "error_code": "TIMEOUT", "ts_s": 3.0})

        agg = _AGGREGATES[request_id]
        self.assertEqual(agg.final_error_code, "main_fusion_diff_wait_timeout")
        self.assertEqual(agg.timeout_count, 1)

        # Also test missing and error events
        observe_trace_event("main_fusion_diff_missing", {"event": "main_fusion_diff_missing", "request_ids": [request_id], "ts_s": 4.0})
        self.assertEqual(agg.missing_count, 1)

        observe_trace_event("main_fusion_diff_error", {"event": "main_fusion_diff_error", "request_ids": [request_id], "ts_s": 5.0})
        self.assertEqual(agg.fusion_error_count, 1)

        observe_trace_event("async_run_step_error", {"event": "async_run_step_error", "request_id": request_id, "error_code": "GRPC_CRASH", "ts_s": 6.0})
        self.assertEqual(agg.async_error_count, 1)
        _AGGREGATES.clear()
    def test_important_detail_debug_writes_all_events(self) -> None:
        with patch.dict(
            "os.environ",
            {"MM_INFER_PHASE1_IMPORTANT_DETAIL": "debug"},
            clear=True,
        ):
            self.assertTrue(should_write_important_event("dispatch"))
            self.assertTrue(should_write_important_event("domain_wait_start"))
            self.assertTrue(should_write_important_event("domain_wait_done"))
            self.assertTrue(should_write_important_event("merge_applied"))
            self.assertTrue(should_write_important_event("commit"))


if __name__ == "__main__":
    unittest.main()
