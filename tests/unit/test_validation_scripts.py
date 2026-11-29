from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


def _load_benchmark_module():
    path = Path(__file__).parents[1] / "validation" / "run_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_benchmark", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_api_checks_module():
    path = Path(__file__).parents[1] / "validation" / "validate_openai_features.py"
    spec = importlib.util.spec_from_file_location("validate_openai_features", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ValidationScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.benchmark = _load_benchmark_module()
        cls.api_checks = _load_api_checks_module()

    def test_trace_metrics_join_gateway_and_internal_request_ids(self) -> None:
        external = "chatcmpl-case"
        internal = external + "-internal"
        events = [
            *[
                {
                    "event": "main_fusion_applied",
                    "request_id": internal,
                    "dispatch_id": 7,
                    "position_index": index,
                    "payload_bytes": 8,
                    "wait_ms": 0.5,
                }
                for index in range(4)
            ],
            {
                "event": "commit_events",
                "request_ids": [internal],
                "committed_request_ids": [internal],
                "dispatch_ids_by_request": {internal: 7},
                "token_ids_by_request": {internal: [10, 11]},
            },
            {
                "event": "subquery_rollover",
                "request_id": internal,
                "canonical_index": 2,
                "duration_ms": 12.0,
            },
            {
                "event": "request_summary",
                "request_id": internal,
                "committed_token_count": 2,
            },
            {"event": "lifecycle_finish", "request_id": internal},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            path.write_text(
                "".join(json.dumps(event) + "\n" for event in events),
                encoding="utf-8",
            )
            metrics = self.benchmark._read_trace_metrics(
                path,
                0,
                {external},
                samples=[{"request_id": external, "completion_tokens": 2}],
            )

        self.assertEqual(metrics["canonical_mismatch_count"], 0)
        self.assertEqual(metrics["subquery"]["rollover_count"], 1)
        self.assertEqual(metrics["speculative"]["proposal_token_count"], 3)
        self.assertEqual(
            metrics["speculative"]["accepted_draft_token_count_inferred"], 1
        )
        self.assertEqual(metrics["speculative"]["recovered_step_count_inferred"], 1)
        self.assertEqual(metrics["verification_bundle"]["position_count"], 4)
        self.assertEqual(metrics["lifecycle"]["finish_count"], 1)

    def test_performance_metrics_group_spans_by_role(self) -> None:
        record = {
            "request_id": "chatcmpl-case-internal",
            "role": "domain",
            "summary": {
                "raw_spans": [
                    {"name": "domain_candidate_total", "duration_ms": 7.0},
                    {"name": "domain_candidate_total", "duration_ms": 9.0},
                ]
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "performance.jsonl"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            metrics = self.benchmark._read_performance_metrics(
                path,
                0,
                {"chatcmpl-case"},
            )

        self.assertEqual(metrics["record_counts"], {"domain": 1})
        distribution = metrics["spans"]["domain"]["domain_candidate_total"]
        self.assertEqual(distribution["count"], 2)
        self.assertEqual(distribution["mean"], 8.0)
        self.assertEqual(distribution["p99"], 9.0)

    def test_cancel_terminal_ignores_other_requests(self) -> None:
        events = [
            {"event": "lifecycle_abort", "request_id": "other-request"},
            {"event": "lifecycle_abort", "request_id": "cancel-request-internal"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            path.write_text(
                "".join(json.dumps(event) + "\n" for event in events),
                encoding="utf-8",
            )
            terminal = self.api_checks._cancel_terminal(
                path,
                0,
                "cancel-request",
            )

        self.assertEqual(terminal, "lifecycle_abort")


if __name__ == "__main__":
    unittest.main()
