from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from mm_infer.domain.captured_logits import CapturedLogitsEntry
from mm_infer.domain.dual_delta_runner import (
    LogitsForwardResult,
    TraceFileLogitsForwardTrigger,
    _sparse_delta_from_sparse_logits,
)
from mm_infer.domain.passive_runner import PassiveExecutionError
from mm_infer.domain.dual_vllm_worker import _scheduler_local_cache_hits
from mm_infer.domain.trace_bridge_runner import TraceBridgeDomainRunner
from mm_infer.protocol import SparseDiff


class SparseDiffInputContractTest(unittest.TestCase):
    def test_scheduler_cache_hits_are_reported_per_request(self) -> None:
        requests = {
            "req-a": SimpleNamespace(
                prefill_stats=SimpleNamespace(num_local_cached_tokens=16)
            ),
            "req-b": SimpleNamespace(
                prefill_stats=SimpleNamespace(num_local_cached_tokens=32)
            ),
        }
        engine = SimpleNamespace(
            engine_core=SimpleNamespace(
                engine_core=SimpleNamespace(
                    scheduler=SimpleNamespace(requests=requests)
                )
            )
        )

        self.assertEqual(
            _scheduler_local_cache_hits(engine, ("req-a", "req-b")),
            {"req-a": 16, "req-b": 32},
        )

    def test_scheduler_cache_hits_fail_closed_without_stats(self) -> None:
        engine = SimpleNamespace(
            engine_core=SimpleNamespace(
                engine_core=SimpleNamespace(
                    scheduler=SimpleNamespace(
                        requests={"req-a": SimpleNamespace(prefill_stats=None)}
                    )
                )
            )
        )

        with self.assertRaisesRegex(RuntimeError, "cache stats unavailable"):
            _scheduler_local_cache_hits(engine, ("req-a",))

    def test_raw_captured_logits_cannot_masquerade_as_sparse_diff(self) -> None:
        entry = CapturedLogitsEntry(
            request_id="req-a",
            batch_index=0,
            tokens_to_advance=1,
            logits_index=0,
            step_id=1,
            dispatch_id=2,
            vocab_size=4,
            token_ids=[1],
            logits=[3.0],
        )

        with self.assertRaisesRegex(PassiveExecutionError, "raw captured logits"):
            entry.to_sparse_diff()

    def test_explicit_canonical_sparse_diff_is_replayed_unchanged(self) -> None:
        sparse_diff = SparseDiff(
            mode="tfs_corrected_delta",
            score_space="log_probs",
            token_ids=[1],
            deltas=[0.25],
            mask_token_count=1,
            payload_bytes=8,
        )
        entry = CapturedLogitsEntry(
            request_id="req-a",
            batch_index=0,
            tokens_to_advance=1,
            logits_index=0,
            step_id=1,
            dispatch_id=2,
            vocab_size=4,
            token_ids=[1],
            logits=[],
            canonical_sparse_diff=sparse_diff,
        )

        self.assertIs(entry.to_sparse_diff(), sparse_diff)

    def test_dual_delta_rejects_non_normalized_scores(self) -> None:
        raw = LogitsForwardResult(
            token_ids=[1],
            logits=[3.0],
            vocab_size=4,
            score_space="raw_logits",
        )
        normalized = LogitsForwardResult(
            token_ids=[1],
            logits=[-0.5],
            vocab_size=4,
        )

        with self.assertRaisesRegex(PassiveExecutionError, "normalized log_probs"):
            _sparse_delta_from_sparse_logits(base=raw, domain=normalized)

    def test_trace_trigger_rejects_legacy_top_logits(self) -> None:
        event = {
            "event": "logits_capture",
            "vocab_size": 4,
            "summaries": [
                {
                    "request_id": "req-a",
                    "top_token_ids": [1],
                    "top_logits": [3.0],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "trace.jsonl"
            path.write_text(json.dumps(event) + "\n", encoding="utf-8")
            trigger = TraceFileLogitsForwardTrigger(trace_path=path)

            with self.assertRaisesRegex(PassiveExecutionError, "legacy top_logits"):
                trigger.run_forward(
                    request_id="req-a",
                    step_id=1,
                    dispatch_id=2,
                    context_token_ids=[1],
                )

    def test_trace_trigger_accepts_explicit_top_logprobs(self) -> None:
        event = {
            "event": "logits_capture",
            "vocab_size": 4,
            "summaries": [
                {
                    "request_id": "req-a",
                    "step_id": 1,
                    "dispatch_id": 2,
                    "score_space": "log_probs",
                    "top_token_ids": [1],
                    "top_logprobs": [-0.5],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "trace.jsonl"
            path.write_text(json.dumps(event) + "\n", encoding="utf-8")
            trigger = TraceFileLogitsForwardTrigger(trace_path=path)

            result = trigger.run_forward(
                request_id="req-a",
                step_id=1,
                dispatch_id=2,
                context_token_ids=[1],
            )

        self.assertEqual(result.score_space, "log_probs")
        self.assertEqual(result.logits, [-0.5])

    def test_single_trace_runner_rejects_raw_logits(self) -> None:
        event = {
            "event": "logits_capture",
            "vocab_size": 4,
            "summaries": [
                {
                    "request_id": "req-a",
                    "top_token_ids": [1],
                    "top_logits": [3.0],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "trace.jsonl"
            path.write_text(json.dumps(event) + "\n", encoding="utf-8")
            runner = TraceBridgeDomainRunner(trace_path=path)
            runner.add_request("req-a", [1])

            with self.assertRaisesRegex(PassiveExecutionError, "raw captured logits"):
                runner.forward_capture_logits("req-a", step_id=1, dispatch_id=2)

    def test_single_trace_runner_accepts_canonical_sparse_diff(self) -> None:
        event = {
            "event": "logits_capture",
            "vocab_size": 4,
            "summaries": [
                {
                    "request_id": "req-a",
                    "step_id": 1,
                    "dispatch_id": 2,
                    "sparse_diff": {
                        "mode": "tfs_corrected_delta",
                        "score_space": "log_probs",
                        "token_ids": [1],
                        "deltas": [0.25],
                    },
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "trace.jsonl"
            path.write_text(json.dumps(event) + "\n", encoding="utf-8")
            runner = TraceBridgeDomainRunner(trace_path=path)
            runner.add_request("req-a", [1])

            result = runner.forward_capture_logits(
                "req-a",
                step_id=1,
                dispatch_id=2,
            )

        self.assertEqual(result.sparse_diff.token_ids, [1])
        self.assertEqual(result.sparse_diff.deltas, [0.25])


if __name__ == "__main__":
    unittest.main()
