from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from mm_infer.config import load_config
from mm_infer.domain import DualVllmDomainRunner
from mm_infer.domain.dual_vllm_runner import _positive_int_env
from mm_infer.observability import write_important_log
from mm_infer.observability.diagnosis import diagnose_request
from mm_infer.observability.trace_summary import summarize_requests
from mm_infer.protocol import (
    SparseDiff,
)
from mm_infer.vllm_bridge.dispatch_hook import get_async_diff_provider, get_main_dispatch_registry
from mm_infer.vllm_bridge.fusion_hook import apply_from_vllm


from tests.integration.fakes import FakeDualVllmTrigger, FakeSchedulerOutput, FakeInputBatch


class DomainRunnerAndFusionIntegrationTest(unittest.TestCase):
    def test_dual_vllm_runner_delegates_performance_snapshot(self) -> None:
        expected = {
            "base": [{"request_ids": ["req-a"], "duration_ms": 1.0}],
            "domain": [{"request_ids": ["req-a"], "duration_ms": 2.0}],
        }
        trigger = SimpleNamespace(performance_snapshot=lambda: expected)
        runner = DualVllmDomainRunner(trigger=trigger, max_model_len=16)

        self.assertEqual(runner.performance_snapshot(), expected)

    def test_dual_vllm_diff_maps_candidate_indices_to_token_ids(self) -> None:
        result = FakeDualVllmTrigger().run_forward(
            request_id="req-a",
            step_id=1,
            dispatch_id=1,
            context_token_ids=[1, 2],
        )
        self.assertEqual(result.candidate_token_ids, [10, 20, 30])
        deltas = dict(zip(result.sparse_diff.token_ids, result.sparse_diff.deltas))
        self.assertAlmostEqual(deltas[10], -3.292907203996398)
        self.assertAlmostEqual(deltas[20], 1.207092796003602)
        self.assertAlmostEqual(deltas[30], 5.707092796003602)
    def test_dual_vllm_tfs_mode_maps_candidate_token_ids(self) -> None:
        trigger = FakeDualVllmTrigger()
        result = trigger.run_forward(
            request_id="req-a",
            step_id=1,
            dispatch_id=1,
            context_token_ids=[1, 2],
        )
        self.assertEqual(result.candidate_token_ids, [10, 20, 30])
        self.assertEqual(set(result.sparse_diff.token_ids), {10, 20, 30})
    def test_positive_int_env_falls_back_for_invalid_values(self) -> None:
        with patch.dict(
            "os.environ",
            {"MM_INFER_TEST_POSITIVE_INT": "invalid"},
        ):
            self.assertEqual(_positive_int_env("MM_INFER_TEST_POSITIVE_INT", 20), 20)
        with patch.dict(
            "os.environ",
            {"MM_INFER_TEST_POSITIVE_INT": "-3"},
        ):
            self.assertEqual(_positive_int_env("MM_INFER_TEST_POSITIVE_INT", 20), 1)
    def test_important_log_writer_appends_key_value_lines(self) -> None:
        with tempfile.NamedTemporaryFile("r+", encoding="utf-8") as log_file:
            with patch.dict(
                "os.environ",
                {"MM_INFER_PHASE1_IMPORTANT_LOG_PATH": log_file.name},
                clear=True,
            ):
                write_important_log(
                    "startup",
                    mode="main",
                    async_dispatch=0,
                    trace_path="/tmp/main trace.jsonl",
                )
            log_file.seek(0)
            line = log_file.read()

        self.assertIn("event=startup", line)
        self.assertIn("mode=main", line)
        self.assertIn("async_dispatch=0", line)
        self.assertIn('trace_path="/tmp/main trace.jsonl"', line)
    def test_trace_summary_counts_async_dispatch_and_fusion_errors(self) -> None:
        request_id = "req-async-summary"
        events = [
            {
                "event": "dispatch_lifecycle_sessions_async",
                "request_ids": [request_id],
                "step_id": 3,
                "dispatch_id": 9,
            },
            {
                "event": "async_run_step_result",
                "request_id": request_id,
                "step_id": 3,
                "dispatch_id": 9,
                "has_diff": True,
            },
            {
                "event": "main_fusion_applied",
                "request_id": request_id,
                "step_id": 3,
                "dispatch_id": 9,
            },
            {
                "event": "commit_events",
                "committed_request_ids": [request_id],
                "token_ids_by_request": {request_id: [11]},
                "step_ids_by_request": {request_id: 3},
                "dispatch_ids_by_request": {request_id: 9},
            },
        ]

        summary = summarize_requests(events)[request_id]

        self.assertEqual(summary["dispatch_count"], 1)
        self.assertEqual(summary["dispatch_modes"], {"async": 1})
        self.assertEqual(summary["async_result_count"], 1)
        self.assertEqual(summary["fusion_step_count"], 1)
        self.assertEqual(summary["committed_token_count"], 1)
    def test_diagnosis_reports_timeout_but_committed_violation(self) -> None:
        request_id = "req-timeout-commit"
        events = [
            {
                "event": "dispatch_lifecycle_sessions_async",
                "request_ids": [request_id],
                "step_id": 4,
                "dispatch_id": 10,
            },
            {
                "event": "main_fusion_diff_wait_timeout",
                "request_ids": [request_id],
                "step_id": 4,
                "dispatch_id": 10,
            },
            {
                "event": "commit_events",
                "committed_request_ids": [request_id],
                "token_ids_by_request": {request_id: [12]},
                "step_ids_by_request": {request_id: 4},
                "dispatch_ids_by_request": {request_id: 10},
            },
        ]

        result = diagnose_request(events, request_id=request_id)

        self.assertFalse(result["ok"])
        self.assertIn(
            "TimeoutButMainOnlyCommitted",
            [issue["code"] for issue in result["issues"]],
        )
    def test_fusion_missing_diff_default_fails_fast(self) -> None:
        get_main_dispatch_registry().clear()
        request_id = "req-default-missing"
        scheduler_output = FakeSchedulerOutput(request_id)
        get_main_dispatch_registry().register(
            scheduler_output=scheduler_output,
            request_ids=[request_id],
            diffs_by_request_id={},
            step_id=7,
        )
        logits = torch.tensor([[1.0, 2.0, 3.0]])

        with patch.dict("os.environ", {}, clear=True), patch(
            "mm_infer.vllm_bridge.fusion_hook.write_trace_event"
        ) as write_trace, patch(
            "mm_infer.vllm_bridge.fusion_hook.write_important_log"
        ) as write_log:
            with self.assertRaisesRegex(RuntimeError, "missing domain sparse diff"):
                apply_from_vllm(
                    scheduler_output=scheduler_output,
                    input_batch=FakeInputBatch(request_id),
                    logits=logits,
                )

        self.assertEqual(write_trace.call_args.args[0], "main_fusion_diff_missing")
        self.assertEqual(write_trace.call_args.kwargs["request_ids"], [request_id])
        self.assertTrue(
            any(call.args[0] == "error" for call in write_log.call_args_list)
        )
        self.assertTrue(torch.equal(logits, torch.tensor([[1.0, 2.0, 3.0]])))
    def test_optimized_fusion_skips_unreserved_finished_context(self) -> None:
        from mm_infer.main.async_diff import reset_versioned_async_runtime

        get_main_dispatch_registry().clear()
        request_id = "req-finished-structured-output"
        scheduler_output = FakeSchedulerOutput(request_id)
        get_main_dispatch_registry().register(
            scheduler_output=scheduler_output,
            request_ids=[request_id],
            diffs_by_request_id={},
            step_id=7,
        )
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        manager = SimpleNamespace(session_for=lambda _: None)

        try:
            with patch.dict(
                "os.environ",
                {"MM_INFER_ACCELERATION_MODE": "optimized"},
                clear=True,
            ), patch(
                "mm_infer.vllm_bridge.fusion_hook.current_main_request_lifecycle_manager",
                return_value=manager,
            ), patch(
                "mm_infer.vllm_bridge.fusion_hook.write_trace_event"
            ) as write_trace:
                result = apply_from_vllm(
                    scheduler_output=scheduler_output,
                    input_batch=FakeInputBatch(request_id),
                    logits=logits,
                )
        finally:
            reset_versioned_async_runtime()

        self.assertIs(result, logits)
        self.assertTrue(torch.equal(logits, torch.tensor([[1.0, 2.0, 3.0]])))
        self.assertEqual(
            write_trace.call_args.args[0],
            "main_fusion_finished_contexts_skipped",
        )
        self.assertEqual(write_trace.call_args.kwargs["request_ids"], [request_id])
    def test_optimized_fusion_still_rejects_unreserved_active_context(self) -> None:
        from mm_infer.main.async_diff import reset_versioned_async_runtime

        get_main_dispatch_registry().clear()
        request_id = "req-active-missing-reservation"
        scheduler_output = FakeSchedulerOutput(request_id)
        get_main_dispatch_registry().register(
            scheduler_output=scheduler_output,
            request_ids=[request_id],
            diffs_by_request_id={},
            step_id=7,
        )
        manager = SimpleNamespace(session_for=lambda _: object())

        try:
            with patch.dict(
                "os.environ",
                {"MM_INFER_ACCELERATION_MODE": "optimized"},
                clear=True,
            ), patch(
                "mm_infer.vllm_bridge.fusion_hook.current_main_request_lifecycle_manager",
                return_value=manager,
            ):
                with self.assertRaisesRegex(RuntimeError, "active requests"):
                    apply_from_vllm(
                        scheduler_output=scheduler_output,
                        input_batch=FakeInputBatch(request_id),
                        logits=torch.tensor([[1.0, 2.0, 3.0]]),
                    )
        finally:
            reset_versioned_async_runtime()

    def test_optimized_fusion_skips_finished_batch_without_metadata(self) -> None:
        from mm_infer.main.async_diff import reset_versioned_async_runtime

        get_main_dispatch_registry().clear()
        request_id = "req-finished-no-metadata"
        scheduler_output = FakeSchedulerOutput(request_id)
        manager = SimpleNamespace(session_for=lambda _: None)
        logits = torch.tensor([[1.0, 2.0, 3.0]])

        try:
            with patch.dict(
                "os.environ",
                {"MM_INFER_ACCELERATION_MODE": "optimized"},
                clear=True,
            ), patch(
                "mm_infer.vllm_bridge.fusion_hook.current_main_request_lifecycle_manager",
                return_value=manager,
            ), patch(
                "mm_infer.vllm_bridge.fusion_hook.write_trace_event"
            ) as write_trace:
                result = apply_from_vllm(
                    scheduler_output=scheduler_output,
                    input_batch=FakeInputBatch(request_id),
                    logits=logits,
                )
        finally:
            reset_versioned_async_runtime()

        self.assertIs(result, logits)
        self.assertEqual(
            write_trace.call_args.args[0],
            "main_fusion_finished_batch_skipped",
        )

    def test_optimized_fusion_skips_cancelled_context_only(self) -> None:
        from mm_infer.main.async_diff import (
            AsyncDiffKey,
            reset_versioned_async_runtime,
            versioned_async_runtime,
        )

        get_main_dispatch_registry().clear()
        request_ids = ["req-cancelled", "req-active"]
        scheduler_output = SimpleNamespace(
            num_scheduled_tokens={request_id: 1 for request_id in request_ids}
        )
        record = get_main_dispatch_registry().register(
            scheduler_output=scheduler_output,
            request_ids=request_ids,
            diffs_by_request_id={},
            step_id=7,
        )
        self.assertIsNotNone(record)
        runtime = versioned_async_runtime()
        cancelled_key = AsyncDiffKey("req-cancelled", 7, record.dispatch_id)
        active_key = AsyncDiffKey("req-active", 7, record.dispatch_id)
        runtime.store.reserve(cancelled_key, is_generate_step=True)
        runtime.store.reserve(active_key, is_generate_step=True)
        runtime.store.publish_cancelled(cancelled_key)
        runtime.store.publish_diff(
            active_key,
            SparseDiff(
                mode="tfs_corrected_delta",
                score_space="log_probs",
                token_ids=[1],
                deltas=[2.0],
                mask_token_count=1,
                payload_bytes=8,
            ),
        )
        logits = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])

        try:
            with patch.dict(
                "os.environ",
                {
                    "MM_INFER_ACCELERATION_MODE": "optimized",
                    "MM_INFER_PHASE1_GPU_FUSION": "1",
                },
                clear=True,
            ), patch(
                "mm_infer.vllm_bridge.fusion_hook.write_trace_event"
            ) as write_trace:
                result = apply_from_vllm(
                    scheduler_output=scheduler_output,
                    input_batch=SimpleNamespace(req_ids=request_ids),
                    logits=logits,
                )
        finally:
            reset_versioned_async_runtime()

        self.assertIs(result, logits)
        self.assertEqual(logits.tolist(), [[1.0, 2.0, 3.0], [1.0, 4.0, 3.0]])
        self.assertTrue(
            any(
                call.args[0] == "main_fusion_cancelled_contexts_skipped"
                for call in write_trace.call_args_list
            )
        )

    def test_optimized_fusion_skips_aborted_failed_context_only(self) -> None:
        from mm_infer.main.async_diff import (
            AsyncDiffKey,
            reset_versioned_async_runtime,
            versioned_async_runtime,
        )

        get_main_dispatch_registry().clear()
        request_ids = ["req-error", "req-active"]
        scheduler_output = SimpleNamespace(
            num_scheduled_tokens={request_id: 1 for request_id in request_ids}
        )
        record = get_main_dispatch_registry().register(
            scheduler_output=scheduler_output,
            request_ids=request_ids,
            diffs_by_request_id={},
            step_id=8,
        )
        self.assertIsNotNone(record)
        runtime = versioned_async_runtime()
        failed_key = AsyncDiffKey("req-error", 8, record.dispatch_id)
        active_key = AsyncDiffKey("req-active", 8, record.dispatch_id)
        runtime.store.reserve(failed_key, is_generate_step=True)
        runtime.store.reserve(active_key, is_generate_step=True)
        runtime.store.publish_error(failed_key, "CacheMismatch: cached prefix differs")
        runtime.store.publish_diff(
            active_key,
            SparseDiff(
                mode="tfs_corrected_delta",
                score_space="log_probs",
                token_ids=[1],
                deltas=[2.0],
                mask_token_count=1,
                payload_bytes=8,
            ),
        )
        manager = SimpleNamespace(
            session_for=lambda request_id: (
                None if request_id == "req-error" else object()
            )
        )
        logits = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])

        try:
            with patch.dict(
                "os.environ",
                {
                    "MM_INFER_ACCELERATION_MODE": "optimized",
                    "MM_INFER_PHASE1_GPU_FUSION": "1",
                },
                clear=True,
            ), patch(
                "mm_infer.vllm_bridge.fusion_hook.current_main_request_lifecycle_manager",
                return_value=manager,
            ), patch(
                "mm_infer.vllm_bridge.fusion_hook.write_trace_event"
            ) as write_trace:
                result = apply_from_vllm(
                    scheduler_output=scheduler_output,
                    input_batch=SimpleNamespace(req_ids=request_ids),
                    logits=logits,
                )
        finally:
            reset_versioned_async_runtime()

        self.assertIs(result, logits)
        self.assertEqual(logits.tolist(), [[1.0, 2.0, 3.0], [1.0, 4.0, 3.0]])
        self.assertTrue(
            any(
                call.args[0] == "main_fusion_failed_contexts_skipped"
                for call in write_trace.call_args_list
            )
        )

    def test_optimized_fusion_rejects_error_for_active_context(self) -> None:
        from mm_infer.main.async_diff import (
            AsyncDiffKey,
            reset_versioned_async_runtime,
            versioned_async_runtime,
        )

        get_main_dispatch_registry().clear()
        request_id = "req-active-error"
        scheduler_output = SimpleNamespace(
            num_scheduled_tokens={request_id: 1}
        )
        record = get_main_dispatch_registry().register(
            scheduler_output=scheduler_output,
            request_ids=[request_id],
            diffs_by_request_id={},
            step_id=9,
        )
        self.assertIsNotNone(record)
        runtime = versioned_async_runtime()
        key = AsyncDiffKey(request_id, 9, record.dispatch_id)
        runtime.store.reserve(key, is_generate_step=True)
        runtime.store.publish_error(key, "DomainUnavailable: connection failed")
        manager = SimpleNamespace(session_for=lambda _: object())

        try:
            with patch.dict(
                "os.environ",
                {"MM_INFER_ACCELERATION_MODE": "optimized"},
                clear=True,
            ), patch(
                "mm_infer.vllm_bridge.fusion_hook.current_main_request_lifecycle_manager",
                return_value=manager,
            ):
                with self.assertRaisesRegex(RuntimeError, "DomainUnavailable"):
                    apply_from_vllm(
                        scheduler_output=scheduler_output,
                        input_batch=SimpleNamespace(req_ids=[request_id]),
                        logits=torch.tensor([[1.0, 2.0, 3.0]]),
                    )
        finally:
            reset_versioned_async_runtime()

    def test_fusion_missing_async_diff_debug_raise_fails_fast(self) -> None:
        get_main_dispatch_registry().clear()
        request_id = "req-debug-missing"
        scheduler_output = FakeSchedulerOutput(request_id)
        get_main_dispatch_registry().register(
            scheduler_output=scheduler_output,
            request_ids=[request_id],
            diffs_by_request_id={},
            step_id=7,
        )
        logits = torch.tensor([[1.0, 2.0, 3.0]])

        with patch.dict(
            "os.environ",
            {
                "MM_INFER_PHASE1_ASYNC_DISPATCH": "1",
                "MM_INFER_PHASE1_DEBUG_RAISE_ON_MISSING_DIFF": "1",
            },
            clear=True,
        ), patch("mm_infer.vllm_bridge.fusion_hook.write_trace_event") as write_trace:
            with self.assertRaisesRegex(RuntimeError, "missing async domain diff"):
                apply_from_vllm(
                    scheduler_output=scheduler_output,
                    input_batch=FakeInputBatch(request_id),
                    logits=logits,
                )

        self.assertEqual(write_trace.call_args.args[0], "main_fusion_missing_async_diff")
        self.assertEqual(write_trace.call_args.kwargs["missing_request_ids"], [request_id])
        self.assertEqual(write_trace.call_args.kwargs["step_id"], 7)
    def test_fusion_debug_sleep_before_async_diff_query(self) -> None:
        get_main_dispatch_registry().clear()
        async_provider = get_async_diff_provider()
        request_id = "req-debug-sleep"
        scheduler_output = FakeSchedulerOutput(request_id)
        get_main_dispatch_registry().register(
            scheduler_output=scheduler_output,
            request_ids=[request_id],
            diffs_by_request_id={},
            step_id=7,
        )
        async_provider.set_diff(
            request_id,
            SparseDiff(
                mode="tfs_corrected_delta",
                score_space="log_probs",
                token_ids=[1],
                deltas=[5.0],
                mask_token_count=1,
                payload_bytes=8,
            ),
        )
        logits = torch.tensor([[1.0, 2.0, 3.0]])

        with patch.dict(
            "os.environ",
            {
                "MM_INFER_PHASE1_ASYNC_DISPATCH": "1",
                "MM_INFER_PHASE1_DEBUG_SLEEP_BEFORE_DIFF_MS": "1000",
            },
            clear=True,
        ), patch("mm_infer.vllm_bridge.fusion_hook.time.sleep") as sleep:
            # 4fa46c8 removed the debug-sleep hook from the fusion protocol:
            # a sleep inside apply_from_vllm stalls the live decode loop, so
            # the env flag now fails fast before the async diff query and
            # before any logits merge can happen.
            with self.assertRaisesRegex(
                RuntimeError,
                "debug sleeps in the fusion protocol are unsupported",
            ):
                apply_from_vllm(
                    scheduler_output=scheduler_output,
                    input_batch=FakeInputBatch(request_id),
                    logits=logits,
                )

        sleep.assert_not_called()
        self.assertTrue(torch.equal(logits, torch.tensor([[1.0, 2.0, 3.0]])))
    def test_main_fusion_accepts_tfs_corrected_delta_and_filters_tokens(self) -> None:
        from mm_infer.main import (
            MainFusionContext,
            StaticSparseDiffProvider,
            apply_sparse_diffs_to_logits,
        )

        logits = [[1.0, 2.0, 3.0]]
        provider = StaticSparseDiffProvider(
            {
                "req-a": SparseDiff(
                    mode="tfs_corrected_delta",
                    score_space="log_probs",
                    token_ids=[1, 2],
                    deltas=[5.0, 7.0],
                    mask_token_count=2,
                    payload_bytes=16,
                )
            }
        )
        traces = apply_sparse_diffs_to_logits(
            logits=logits,
            contexts=[MainFusionContext(request_id="req-a", batch_index=0)],
            diff_provider=provider,
            timeout_s=0,
            excluded_token_ids={2},
        )
        self.assertEqual(logits, [[1.0, 7.0, 3.0]])
        self.assertEqual(traces[0].token_ids, [1])
        self.assertEqual(traces[0].domain_returned_token_ids, [1, 2])
        self.assertEqual(traces[0].filtered_out_token_ids, [2])
        self.assertEqual(traces[0].filtered_token_count, 1)
    def test_union_strategy_fails_fast_when_tokenizer_guardrail_fails(self) -> None:
        from mm_infer.cli import domain as domain_cli

        config = load_config("tests/fixtures/configs/local.yaml")
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base = root / "base"
            domain = root / "domain"
            base.mkdir()
            domain.mkdir()
            for name in ("tokenizer.json", "vocab.json", "merges.txt"):
                (base / name).write_text("same", encoding="utf-8")
                (domain / name).write_text("same", encoding="utf-8")
            (base / "tokenizer.json").write_text("base", encoding="utf-8")
            (domain / "tokenizer.json").write_text("domain", encoding="utf-8")
            fake_domain = SimpleNamespace(
                base_model_path=base,
                domain_model_path=domain,
            )
            args = SimpleNamespace(
                runner="dual-trace-delta",
                trace_path="",
                base_trace_path="/tmp/base.jsonl",
                domain_trace_path="/tmp/domain.jsonl",
            )

            with self.assertRaisesRegex(SystemExit, "tokenizer.json mismatch"):
                domain_cli._build_runner(
                    args=args,
                    config=config,
                    domain=fake_domain,
                )


if __name__ == "__main__":
    unittest.main()
