from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import gpu_sparse_fusion
from mm_infer.main import MainFusionContext, StaticSparseDiffProvider
from mm_infer.vllm_bridge.dispatch_hook import get_main_dispatch_registry
from mm_infer.protocol import SparseDiff


reference_hook = importlib.import_module("mm_infer.vllm_bridge.fusion_hook")


def _diff(
    token_ids: list[int],
    deltas: list[float],
    **kwargs: object,
) -> SparseDiff:
    return SparseDiff(
        mode="tfs_corrected_delta",
        score_space="raw_logits",
        token_ids=token_ids,
        deltas=deltas,
        mask_token_count=len(token_ids),
        payload_bytes=len(token_ids) * 8,
        **kwargs,
    )


class _ImmediateMissingProvider:
    """Matches the registry provider's immediate missing-diff behavior."""

    def __init__(self, diffs: dict[str, SparseDiff]) -> None:
        self._diffs = diffs

    def has_diff(self, request_id: str) -> bool:
        return request_id in self._diffs

    def wait_for_sparse_diff(self, request_id: str, timeout_s: float) -> SparseDiff:
        _ = timeout_s
        try:
            return self._diffs[request_id]
        except KeyError as exc:
            raise KeyError(f"no registered sparse diff for request={request_id}") from exc


class _SchedulerOutput:
    def __init__(self, request_id: str) -> None:
        self.num_scheduled_tokens = {request_id: 1}


class _InputBatch:
    def __init__(self, request_id: str) -> None:
        self.req_ids = [request_id]


class GpuSparseFusionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._old_apply = reference_hook.apply_from_vllm
        self._old_provider = reference_hook._apply_provider
        get_main_dispatch_registry().clear()

    def tearDown(self) -> None:
        reference_hook.apply_from_vllm = self._old_apply
        reference_hook._apply_provider = self._old_provider
        bridge = importlib.import_module("mm_infer.vllm_bridge")
        bridge.apply_from_vllm = self._old_apply
        get_main_dispatch_registry().clear()

    def test_sparse_gpu_update_matches_reference_with_duplicates_and_filtering(self) -> None:
        contexts = [
            MainFusionContext(request_id="req-a", batch_index=0),
            MainFusionContext(request_id="req-b", batch_index=1),
        ]
        diffs = {
            "req-a": _diff([1, 1, 3, 0], [0.1, -0.2, 1.5, 8.0]),
            "req-b": _diff([2, 4], [-0.125, 0.333]),
        }
        reference_logits = torch.tensor(
            [[0.0, 1.0, -2.0, 3.0, 4.0], [2.0, -1.0, 0.5, 7.0, 1.5]],
            dtype=torch.float32,
        )
        gpu_logits = reference_logits.clone()

        reference_hook._apply_provider(
            logits=reference_logits,
            contexts=contexts,
            provider=StaticSparseDiffProvider(diffs),
            source="test",
            timeout_s=0.1,
            weight=0.75,
            step_id=1,
            dispatch_id=1,
            dispatch_mode="sync",
        )
        gpu_sparse_fusion._apply_provider_gpu(
            logits=gpu_logits,
            contexts=contexts,
            provider=StaticSparseDiffProvider(diffs),
            source="test",
            timeout_s=0.1,
            weight=0.75,
            step_id=1,
            dispatch_id=1,
            dispatch_mode="sync",
        )

        self.assertTrue(torch.equal(reference_logits, gpu_logits))

    def test_sparse_gpu_update_matches_reference_for_main_logit_dtypes(self) -> None:
        contexts = [MainFusionContext(request_id="req-a", batch_index=0)]
        diffs = {"req-a": _diff([0, 1, 1, 3], [0.125, -0.25, 0.5, 1.75])}
        values = [[-1.25, 0.5, 2.0, 3.25]]

        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                reference_logits = torch.tensor(values, dtype=dtype)
                gpu_logits = reference_logits.clone()
                reference_hook._apply_provider(
                    logits=reference_logits,
                    contexts=contexts,
                    provider=StaticSparseDiffProvider(diffs),
                    source="test",
                    timeout_s=0.1,
                    weight=0.75,
                    step_id=1,
                    dispatch_id=1,
                    dispatch_mode="sync",
                )
                gpu_sparse_fusion._apply_provider_gpu(
                    logits=gpu_logits,
                    contexts=contexts,
                    provider=StaticSparseDiffProvider(diffs),
                    source="test",
                    timeout_s=0.1,
                    weight=0.75,
                    step_id=1,
                    dispatch_id=1,
                    dispatch_mode="sync",
                )
                self.assertTrue(torch.equal(reference_logits, gpu_logits))

    def test_provider_error_leaves_logits_unchanged(self) -> None:
        contexts = [
            MainFusionContext(request_id="req-present", batch_index=0),
            MainFusionContext(request_id="req-missing", batch_index=1),
        ]
        logits = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        original = logits.clone()

        with self.assertRaisesRegex(RuntimeError, "missing domain sparse diff"):
            gpu_sparse_fusion._apply_provider_gpu(
                logits=logits,
                contexts=contexts,
                provider=_ImmediateMissingProvider({"req-present": _diff([1], [5.0])}),
                source="test",
                timeout_s=0.01,
                weight=1.0,
                step_id=1,
                dispatch_id=1,
                dispatch_mode="sync",
            )

        self.assertTrue(torch.equal(logits, original))

    def test_summary_path_never_calls_tensor_cpu(self) -> None:
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        contexts = [MainFusionContext(request_id="req-a", batch_index=0)]
        original_cpu = torch.Tensor.cpu

        def fail_cpu(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            raise AssertionError("summary path must not materialize logits on CPU")

        with patch.dict(
            os.environ,
            {"MM_INFER_PHASE1_TRACE_DETAIL": "summary"},
            clear=True,
        ), patch.object(torch.Tensor, "cpu", fail_cpu):
            gpu_sparse_fusion._apply_provider_gpu(
                logits=logits,
                contexts=contexts,
                provider=StaticSparseDiffProvider({"req-a": _diff([1], [5.0])}),
                source="test",
                timeout_s=0.1,
                weight=1.0,
                step_id=1,
                dispatch_id=1,
                dispatch_mode="sync",
            )

        self.assertIsNotNone(original_cpu)
        self.assertTrue(torch.equal(logits, torch.tensor([[1.0, 7.0, 3.0]])))

    def test_reference_oracle_matches_source_with_duplicates_and_filtering(self) -> None:
        contexts = [MainFusionContext(request_id="req-oracle", batch_index=0)]
        diff = _diff([1, 1, 3, 0], [0.1, -0.2, 1.5, 8.0])
        reference_logits = torch.tensor([[0.0, 1.0, -2.0, 3.0, 4.0]])
        gpu_logits = reference_logits.clone()

        with tempfile.TemporaryDirectory() as temporary_dir:
            oracle_path = Path(temporary_dir) / "oracle.jsonl"
            with patch.dict(
                os.environ,
                {
                    "JMUSE_FUSION_SPEEDUP_REFERENCE_ORACLE_PATH": str(oracle_path),
                    "MM_INFER_PHASE1_EXCLUDED_TOKEN_IDS": "0",
                    "MM_INFER_PHASE1_TRACE_DETAIL": "summary",
                },
                clear=True,
            ):
                reference_hook._apply_provider(
                    logits=reference_logits,
                    contexts=contexts,
                    provider=StaticSparseDiffProvider({"req-oracle": diff}),
                    source="test",
                    timeout_s=0.1,
                    weight=0.75,
                    step_id=13,
                    dispatch_id=17,
                    dispatch_mode="sync",
                )
                gpu_sparse_fusion._apply_provider_gpu(
                    logits=gpu_logits,
                    contexts=contexts,
                    provider=StaticSparseDiffProvider({"req-oracle": diff}),
                    source="test",
                    timeout_s=0.1,
                    weight=0.75,
                    step_id=13,
                    dispatch_id=17,
                    dispatch_mode="sync",
                )

            events = [
                json.loads(line)
                for line in oracle_path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertTrue(torch.equal(reference_logits, gpu_logits))
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event["event"], "gpu_sparse_fusion_reference_oracle")
        self.assertEqual(event["request_id"], "req-oracle")
        self.assertEqual(event["step_id"], 13)
        self.assertEqual(event["dispatch_id"], 17)
        self.assertTrue(event["equal"])
        self.assertEqual(event["dtype"], "torch.float32")
        self.assertEqual(event["device"], "cpu")
        self.assertEqual(event["shape"], [5])
        self.assertEqual(event["reference_argmax_token_id"], 3)
        self.assertEqual(event["actual_argmax_token_id"], 3)
        self.assertNotIn("first_mismatch", event)
        self.assertEqual(float(gpu_logits[0, 0]), 0.0)

    def test_reference_oracle_reports_full_row_first_mismatch(self) -> None:
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
        contexts = [MainFusionContext(request_id="req-oracle-mismatch", batch_index=0)]
        original_apply = gpu_sparse_fusion._apply_single_update

        def corrupting_apply(*, logits: torch.Tensor, update: object) -> None:
            original_apply(logits=logits, update=update)  # type: ignore[arg-type]
            logits[0, 0].add_(10.0)

        with tempfile.TemporaryDirectory() as temporary_dir:
            oracle_path = Path(temporary_dir) / "oracle.jsonl"
            with patch.dict(
                os.environ,
                {
                    "JMUSE_FUSION_SPEEDUP_REFERENCE_ORACLE_PATH": str(oracle_path),
                    "MM_INFER_PHASE1_TRACE_DETAIL": "summary",
                },
                clear=True,
            ), patch.object(
                gpu_sparse_fusion,
                "_apply_single_update",
                side_effect=corrupting_apply,
            ):
                gpu_sparse_fusion._apply_provider_gpu(
                    logits=logits,
                    contexts=contexts,
                    provider=StaticSparseDiffProvider(
                        {"req-oracle-mismatch": _diff([1], [0.25])}
                    ),
                    source="test",
                    timeout_s=0.1,
                    weight=1.0,
                    step_id=19,
                    dispatch_id=23,
                    dispatch_mode="sync",
                )

            event = json.loads(oracle_path.read_text(encoding="utf-8").strip())

        self.assertFalse(event["equal"])
        self.assertEqual(event["first_mismatch"]["token_id"], 0)
        self.assertEqual(event["first_mismatch"]["actual"], 11.0)
        self.assertEqual(event["first_mismatch"]["reference"], 1.0)
        self.assertEqual(event["reference_argmax_token_id"], 4)
        self.assertEqual(event["actual_argmax_token_id"], 0)

    def test_reference_oracle_writes_one_event_per_context(self) -> None:
        logits = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        contexts = [
            MainFusionContext(request_id="req-oracle-a", batch_index=0),
            MainFusionContext(request_id="req-oracle-b", batch_index=1),
        ]

        with tempfile.TemporaryDirectory() as temporary_dir:
            oracle_path = Path(temporary_dir) / "oracle.jsonl"
            with patch.dict(
                os.environ,
                {
                    "JMUSE_FUSION_SPEEDUP_REFERENCE_ORACLE_PATH": str(oracle_path),
                    "MM_INFER_PHASE1_TRACE_DETAIL": "summary",
                },
                clear=True,
            ):
                gpu_sparse_fusion._apply_provider_gpu(
                    logits=logits,
                    contexts=contexts,
                    provider=StaticSparseDiffProvider(
                        {
                            "req-oracle-a": _diff([0], [0.5]),
                            "req-oracle-b": _diff([2], [-0.5]),
                        }
                    ),
                    source="test",
                    timeout_s=0.1,
                    weight=1.0,
                    step_id=29,
                    dispatch_id=31,
                    dispatch_mode="sync",
                )

            events = [
                json.loads(line)
                for line in oracle_path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(
            [event["request_id"] for event in events],
            ["req-oracle-a", "req-oracle-b"],
        )
        self.assertTrue(all(event["equal"] for event in events))
        self.assertTrue(
            torch.equal(logits, torch.tensor([[1.5, 2.0, 3.0], [4.0, 5.0, 5.5]]))
        )

    def test_reference_oracle_is_inactive_without_path(self) -> None:
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        contexts = [MainFusionContext(request_id="req-no-oracle", batch_index=0)]

        def fail_cpu(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            raise AssertionError("oracle must not materialize a full row when disabled")

        with patch.dict(
            os.environ,
            {"MM_INFER_PHASE1_TRACE_DETAIL": "summary"},
            clear=True,
        ), patch.object(
            gpu_sparse_fusion,
            "_source_equivalent_reference_row",
        ) as build_reference, patch.object(torch.Tensor, "cpu", fail_cpu):
            gpu_sparse_fusion._apply_provider_gpu(
                logits=logits,
                contexts=contexts,
                provider=StaticSparseDiffProvider({"req-no-oracle": _diff([1], [5.0])}),
                source="test",
                timeout_s=0.1,
                weight=1.0,
                step_id=1,
                dispatch_id=1,
                dispatch_mode="sync",
            )

        build_reference.assert_not_called()
        self.assertTrue(torch.equal(logits, torch.tensor([[1.0, 7.0, 3.0]])))

    def test_reference_oracle_write_failure_does_not_change_result(self) -> None:
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        contexts = [MainFusionContext(request_id="req-oracle-write-failure", batch_index=0)]

        with patch.dict(
            os.environ,
            {
                "JMUSE_FUSION_SPEEDUP_REFERENCE_ORACLE_PATH": "/tmp/oracle-will-not-write.jsonl",
                "MM_INFER_PHASE1_TRACE_DETAIL": "summary",
            },
            clear=True,
        ), patch.object(Path, "open", side_effect=OSError("diagnostic storage unavailable")):
            gpu_sparse_fusion._apply_provider_gpu(
                logits=logits,
                contexts=contexts,
                provider=StaticSparseDiffProvider(
                    {"req-oracle-write-failure": _diff([1], [5.0])}
                ),
                source="test",
                timeout_s=0.1,
                weight=1.0,
                step_id=1,
                dispatch_id=1,
                dispatch_mode="sync",
            )

        self.assertTrue(torch.equal(logits, torch.tensor([[1.0, 7.0, 3.0]])))

    def test_debug_trace_records_sparse_values_and_tops(self) -> None:
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        contexts = [MainFusionContext(request_id="req-a", batch_index=0)]
        with patch.dict(
            os.environ,
            {"MM_INFER_PHASE1_TRACE_DETAIL": "debug"},
            clear=True,
        ), patch.object(reference_hook, "write_trace_event") as write_trace, patch.object(
            reference_hook,
            "write_important_log",
        ):
            gpu_sparse_fusion._apply_provider_gpu(
                logits=logits,
                contexts=contexts,
                provider=StaticSparseDiffProvider({"req-a": _diff([1], [5.0])}),
                source="test",
                timeout_s=0.1,
                weight=1.0,
                step_id=1,
                dispatch_id=1,
                dispatch_mode="sync",
            )

        applied = [
            call for call in write_trace.call_args_list if call.args[0] == "main_fusion_applied"
        ]
        self.assertEqual(len(applied), 1)
        fields = applied[0].kwargs
        self.assertEqual(fields["before_logits"], [2.0])
        self.assertEqual(fields["after_logits"], [7.0])
        self.assertEqual(fields["main_top_token_id"], 2)
        self.assertEqual(fields["fused_top_token_id"], 1)
        self.assertTrue(fields["changed_top_token"])

    def test_install_replaces_worker_import_target(self) -> None:
        gpu_sparse_fusion.install()
        bridge = importlib.import_module("mm_infer.vllm_bridge")
        self.assertIs(reference_hook.apply_from_vllm, gpu_sparse_fusion.apply_from_vllm)
        self.assertIs(reference_hook._apply_provider, gpu_sparse_fusion._apply_provider_gpu)
        self.assertIs(bridge.apply_from_vllm, gpu_sparse_fusion.apply_from_vllm)

    def test_installed_hook_keeps_registry_control_flow(self) -> None:
        request_id = "req-installed"
        scheduler_output = _SchedulerOutput(request_id)
        get_main_dispatch_registry().register(
            scheduler_output=scheduler_output,
            request_ids=[request_id],
            diffs_by_request_id={request_id: _diff([1], [5.0])},
            step_id=11,
        )
        logits = torch.tensor([[1.0, 2.0, 3.0]])

        gpu_sparse_fusion.install()
        with patch.dict(
            os.environ,
            {"MM_INFER_PHASE1_TRACE_DETAIL": "summary"},
            clear=True,
        ):
            result = reference_hook.apply_from_vllm(
                scheduler_output=scheduler_output,
                input_batch=_InputBatch(request_id),
                logits=logits,
            )

        self.assertIs(result, logits)
        self.assertTrue(torch.equal(logits, torch.tensor([[1.0, 7.0, 3.0]])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
