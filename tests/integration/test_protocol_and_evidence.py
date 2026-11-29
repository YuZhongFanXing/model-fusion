from __future__ import annotations

import json
import tempfile
import unittest
from unittest.mock import patch


from mm_infer.observability import write_trace_event
from mm_infer.observability.diagnosis import diagnose_request
from mm_infer.observability.trace_summary import (
    collect_request_step_evidence,
    RequestStepKey,
    summarize_requests,
)


class ProtocolAndEvidenceIntegrationTest(unittest.TestCase):
    def test_evidence_sync_dispatch_complete_chain(self) -> None:
        request_id = "req-ev-sync"
        events = [
            {
                "event": "dispatch_lifecycle_sessions",
                "request_ids": [request_id],
                "step_id": 1,
                "dispatch_id": 5,
            },
            {
                "event": "main_fusion_wait_start",
                "request_id": request_id,
                "step_id": 1,
                "dispatch_id": 5,
            },
            {
                "event": "main_fusion_wait_done",
                "request_id": request_id,
                "step_id": 1,
                "dispatch_id": 5,
            },
            {
                "event": "main_fusion_applied",
                "request_id": request_id,
                "step_id": 1,
                "dispatch_id": 5,
            },
            {
                "event": "commit_events",
                "committed_request_ids": [request_id],
                "token_ids_by_request": {request_id: [42]},
                "step_ids_by_request": {request_id: 1},
                "dispatch_ids_by_request": {request_id: 5},
            },
            {
                "event": "lifecycle_finish",
                "request_id": request_id,
            },
        ]
        evidence_map = collect_request_step_evidence(events)
        key = RequestStepKey(request_id=request_id, step_id=1, dispatch_id=5)
        evidence = evidence_map[key]
        self.assertTrue(evidence.dispatched)
        self.assertEqual(evidence.dispatch_mode, "sync")
        self.assertTrue(evidence.wait_started)
        self.assertTrue(evidence.wait_done)
        self.assertTrue(evidence.fusion_applied)
        self.assertTrue(evidence.committed)
        self.assertEqual(evidence.committed_tokens, [42])
        self.assertFalse(evidence.fusion_timeout)
        finish_key = RequestStepKey(request_id=request_id, step_id=None, dispatch_id=None)
        self.assertTrue(evidence_map[finish_key].finished)
        self.assertIsNone(evidence.late_diff_waited)
    def test_evidence_async_late_diff_waited_true(self) -> None:
        request_id = "req-late-true"
        events = [
            {
                "event": "dispatch_lifecycle_sessions_async",
                "request_ids": [request_id],
                "step_id": 3,
                "dispatch_id": 7,
            },
            {
                "event": "async_run_step_start",
                "request_id": request_id,
                "step_id": 3,
                "dispatch_id": 7,
            },
            {
                "event": "async_run_step_result",
                "request_id": request_id,
                "step_id": 3,
                "dispatch_id": 7,
                "has_diff": True,
            },
            {
                "event": "main_fusion_applied",
                "request_id": request_id,
                "step_id": 3,
                "dispatch_id": 7,
                "late_diff_waited": True,
            },
        ]
        evidence_map = collect_request_step_evidence(events)
        key = RequestStepKey(request_id=request_id, step_id=3, dispatch_id=7)
        evidence = evidence_map[key]
        self.assertEqual(evidence.dispatch_mode, "async")
        self.assertTrue(evidence.async_started)
        self.assertTrue(evidence.async_done)
        self.assertTrue(evidence.has_diff)
        self.assertTrue(evidence.fusion_applied)
        self.assertTrue(evidence.late_diff_waited)
        self.assertFalse(evidence.async_error)
    def test_evidence_async_late_diff_waited_false(self) -> None:
        request_id = "req-late-false"
        events = [
            {
                "event": "dispatch_lifecycle_sessions_async",
                "request_ids": [request_id],
                "step_id": 3,
                "dispatch_id": 7,
            },
            {
                "event": "main_fusion_applied",
                "request_id": request_id,
                "step_id": 3,
                "dispatch_id": 7,
                "late_diff_waited": False,
            },
        ]
        evidence_map = collect_request_step_evidence(events)
        key = RequestStepKey(request_id=request_id, step_id=3, dispatch_id=7)
        evidence = evidence_map[key]
        self.assertFalse(evidence.late_diff_waited)
        self.assertTrue(evidence.fusion_applied)
    def test_summary_multiple_requests_in_single_dispatch(self) -> None:
        req_a = "req-batch-a"
        req_b = "req-batch-b"
        events = [
            {
                "event": "dispatch_lifecycle_sessions",
                "request_ids": [req_a, req_b],
                "step_id": 2,
                "dispatch_id": 3,
            },
            {
                "event": "main_fusion_applied",
                "request_id": req_a,
                "step_id": 2,
                "dispatch_id": 3,
            },
            {
                "event": "main_fusion_applied",
                "request_id": req_b,
                "step_id": 2,
                "dispatch_id": 3,
            },
            {
                "event": "commit_events",
                "committed_request_ids": [req_a, req_b],
                "token_ids_by_request": {req_a: [1], req_b: [2]},
                "step_ids_by_request": {req_a: 2, req_b: 2},
                "dispatch_ids_by_request": {req_a: 3, req_b: 3},
            },
        ]
        for req_id in (req_a, req_b):
            summary = summarize_requests(events)[req_id]
            self.assertEqual(summary["dispatch_count"], 1)
            self.assertEqual(summary["dispatch_modes"], {"sync": 1})
            self.assertEqual(summary["fusion_step_count"], 1)
            self.assertEqual(summary["committed_token_count"], 1)
    def test_summary_trace_detail_filters_step_events_and_emits_request_summary(self) -> None:
        with tempfile.NamedTemporaryFile("r+", encoding="utf-8") as trace_file:
            with patch.dict(
                "os.environ",
                {
                    "MM_INFER_PHASE1_TRACE_PATH": trace_file.name,
                    "MM_INFER_PHASE1_TRACE_DETAIL": "summary",
                    "MM_INFER_PHASE1_IMPORTANT_DETAIL": "off",
                },
                clear=True,
            ):
                request_id = "req-summary-detail"
                write_trace_event("lifecycle_open", request_id=request_id, accepted=True)
                write_trace_event(
                    "dispatch_lifecycle_sessions",
                    request_ids=[request_id],
                    step_id=1,
                    dispatch_id=1,
                    dispatch_mode="sync",
                )
                write_trace_event(
                    "main_fusion_applied",
                    request_id=request_id,
                    step_id=1,
                    dispatch_id=1,
                    wait_ms=1.5,
                    changed_top_token=True,
                    filtered_token_count=2,
                )
                write_trace_event(
                    "commit_events",
                    request_ids=[request_id],
                    committed_request_ids=[request_id],
                    token_ids_by_request={request_id: [42]},
                    step_ids_by_request={request_id: 1},
                    dispatch_ids_by_request={request_id: 1},
                )
                write_trace_event("lifecycle_finish", request_id=request_id)

            trace_file.seek(0)
            events = [json.loads(line) for line in trace_file if line.strip()]

        self.assertEqual(
            [event["event"] for event in events],
            ["lifecycle_open", "request_summary", "lifecycle_finish"],
        )
        summary = [event for event in events if event["event"] == "request_summary"][0]
        self.assertEqual(summary["dispatch_count"], 1)
        self.assertEqual(summary["fusion_count"], 1)
        self.assertEqual(summary["commit_count"], 1)
        self.assertEqual(summary["committed_token_count"], 1)
        self.assertEqual(summary["changed_top_count"], 1)
        self.assertEqual(summary["filtered_token_count"], 2)
    def test_debug_trace_detail_keeps_step_events(self) -> None:
        with tempfile.NamedTemporaryFile("r+", encoding="utf-8") as trace_file:
            with patch.dict(
                "os.environ",
                {
                    "MM_INFER_PHASE1_TRACE_PATH": trace_file.name,
                    "MM_INFER_PHASE1_TRACE_DETAIL": "debug",
                    "MM_INFER_PHASE1_IMPORTANT_DETAIL": "off",
                },
                clear=True,
            ):
                request_id = "req-debug-detail"
                write_trace_event("lifecycle_open", request_id=request_id, accepted=True)
                write_trace_event(
                    "dispatch_lifecycle_sessions",
                    request_ids=[request_id],
                    step_id=1,
                    dispatch_id=1,
                )
                write_trace_event("lifecycle_finish", request_id=request_id)

            trace_file.seek(0)
            event_names = [
                json.loads(line)["event"] for line in trace_file if line.strip()
            ]

        self.assertIn("dispatch_lifecycle_sessions", event_names)
        self.assertIn("request_summary", event_names)
    def test_diagnosis_reads_request_summary_trace(self) -> None:
        request_id = "req-summary-diagnosis"
        events = [
            {
                "event": "request_summary",
                "request_id": request_id,
                "route_type": "domain",
                "status": "finished",
                "dispatch_modes": {"sync": 2},
                "dispatch_count": 2,
                "fusion_count": 2,
                "commit_count": 2,
                "committed_token_count": 2,
                "timeout_count": 0,
                "missing_count": 0,
                "fusion_error_count": 0,
                "async_result_count": 0,
                "async_error_count": 0,
                "abort_count": 0,
                "finish_count": 1,
                "final_error_code": "",
            }
        ]

        result = diagnose_request(events, request_id=request_id)

        self.assertTrue(result["ok"])
        self.assertEqual(result["summary"]["dispatch_count"], 2)
        self.assertEqual(result["summary"]["fusion_step_count"], 2)
        self.assertEqual(result["summary"]["committed_token_count"], 2)


if __name__ == "__main__":
    unittest.main()
