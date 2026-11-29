from __future__ import annotations

from dataclasses import replace
import os
import json
import socket
import struct
import shutil
import tempfile
import threading
import unittest
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from mm_infer.config import load_config
from mm_infer.domain.dual_vllm_worker import (
    WorkerConfig,
    _configure_worker_environment,
    _domain_llm_kwargs,
    _validate_domain_scheduler,
)
from mm_infer.domain.resident_candidate_runner import (
    ResidentCandidateTrigger,
)
from mm_infer.domain.runner import DomainTargetBatchItem
from mm_infer.domain.rescore_integrity import require_complete_rescore
from mm_infer.main.async_diff import AsyncDiffKey, VersionedAsyncDiffStore
from mm_infer.main.fusion import (
    FusionTimeoutError,
    MainFusionContext,
    StaticSparseDiffProvider,
    build_verification_fusion_contexts,
)
from mm_infer.protocol import (
    CanonicalIdentity,
    PromptViewIdentity,
    RequestTarget,
    SparseDiff,
    TargetPhase,
    VerificationDiffBundle,
    VerificationDiffPosition,
    VerificationPositionKind,
    stable_token_sequence_hash,
)
from mm_infer.vllm_bridge.gpu_fusion import apply_sparse_diffs_to_tensor
from mm_infer.vllm_bridge.fusion_hook import apply_from_vllm
from mm_infer.vllm_bridge.dispatch_hook import (
    _update_session_cache_observation_from_scheduler_output,
)
from mm_infer.vllm_bridge import resident_logits_hook


def _diff(token_ids: list[int], deltas: list[float]) -> SparseDiff:
    return SparseDiff(
        mode="tfs_corrected_delta",
        score_space="log_probs",
        token_ids=token_ids,
        deltas=deltas,
        mask_token_count=len(token_ids),
        payload_bytes=len(token_ids) * 8,
    )


class _Provider:
    def __init__(self, values: dict[str, SparseDiff | Exception]) -> None:
        self.values = values

    def wait_for_sparse_diff(self, request_id: str, timeout_s: float) -> SparseDiff:
        del timeout_s
        value = self.values[request_id]
        if isinstance(value, Exception):
            raise value
        return value


class AccelerationConfigTest(unittest.TestCase):
    def test_local_and_remote_template_use_current_optimized_runtime(self) -> None:
        self.assertEqual(load_config("tests/fixtures/configs/local.yaml").runtime.acceleration_mode, "optimized")
        self.assertEqual(
            load_config("tests/fixtures/configs/remote.example.yaml").runtime.acceleration_mode,
            "optimized",
        )

    def test_invalid_acceleration_mode_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_root = Path(temp_dir) / "configs"
            shutil.copytree("tests/fixtures/configs", config_root)
            payload = yaml.safe_load(
                (config_root / "local.yaml").read_text(encoding="utf-8")
            )
            payload["common"]["collaboration"]["acceleration_mode"] = "fast"
            (config_root / "local.yaml").write_text(
                yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "acceleration_mode"):
                load_config(config_root / "local.yaml")


class MainCacheObservationTest(unittest.TestCase):
    def test_v3_observes_scheduler_cache_without_legacy_gate(self) -> None:
        session = SimpleNamespace(
            protocol_version=3,
            update_main_cache_observation=mock.Mock(),
        )
        scheduler_output = SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id="req",
                    num_local_cached_tokens=96,
                    num_external_cached_tokens=7,
                )
            ]
        )

        with mock.patch.dict(
            os.environ,
            {},
            clear=True,
        ):
            _update_session_cache_observation_from_scheduler_output(
                session=session,
                scheduler_output=scheduler_output,
                request_id="req",
            )

        session.update_main_cache_observation.assert_called_once_with(
            num_local_cached_tokens=96,
            num_external_cached_tokens=7,
        )

class GpuFusionTest(unittest.TestCase):
    @staticmethod
    def _bundle(
        request_id: str,
        proposal: tuple[int, ...],
        diffs: list[SparseDiff],
    ) -> VerificationDiffBundle:
        return VerificationDiffBundle(
            canonical=CanonicalIdentity(
                PromptViewIdentity(request_id, 0, 0, f"view-{request_id}"), 0
            ),
            dispatch_id=7,
            proposal_token_ids=proposal,
            proposal_hash=stable_token_sequence_hash(proposal),
            positions=tuple(
                VerificationDiffPosition(
                    position_index=index,
                    position_kind=(
                        VerificationPositionKind.BONUS
                        if index == len(proposal)
                        else VerificationPositionKind.TARGET
                    ),
                    prefix_hash=stable_token_sequence_hash(proposal[:index]),
                    sparse_diff=diff,
                )
                for index, diff in enumerate(diffs)
            ),
        )

    def test_position_aware_fusion_maps_each_diff_to_its_physical_row(self) -> None:
        proposal = (1, 2)
        contexts = build_verification_fusion_contexts(
            request_ids=["spec", "normal"],
            tokens_to_advance_by_request={"spec": 3, "normal": 1},
            proposals_by_request={"spec": proposal, "normal": ()},
            num_draft_tokens=[2, 0],
            row_count=4,
        )
        provider = StaticSparseDiffProvider(
            bundles={
                "spec": self._bundle(
                    "spec",
                    proposal,
                    [_diff([0], [1.0]), _diff([1], [2.0]), _diff([2], [3.0])],
                ),
                "normal": self._bundle("normal", (), [_diff([3], [4.0])]),
            }
        )
        logits = torch.zeros((4, 5), dtype=torch.float32)

        traces = apply_sparse_diffs_to_tensor(
            logits=logits,
            contexts=contexts,
            diff_provider=provider,
            timeout_s=0.1,
        )

        self.assertEqual(
            logits.tolist(),
            [
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 2.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 3.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 4.0, 0.0],
            ],
        )
        self.assertEqual([trace.batch_index for trace in traces], [0, 1, 2, 3])

    def test_position_aware_fusion_validates_all_rows_before_mutation(self) -> None:
        proposal = (1,)
        contexts = build_verification_fusion_contexts(
            request_ids=["spec"],
            tokens_to_advance_by_request={"spec": 2},
            proposals_by_request={"spec": proposal},
            num_draft_tokens=[1],
            row_count=2,
        )
        provider = StaticSparseDiffProvider(
            bundles={
                "spec": self._bundle(
                    "spec", proposal, [_diff([0], [1.0]), _diff([99], [2.0])]
                )
            }
        )
        logits = torch.zeros((2, 4), dtype=torch.float32)

        with self.assertRaises(IndexError):
            apply_sparse_diffs_to_tensor(
                logits=logits,
                contexts=contexts,
                diff_provider=provider,
                timeout_s=0.1,
            )

        self.assertTrue(torch.equal(logits, torch.zeros_like(logits)))
    def test_optimized_main_only_batch_is_an_explicit_noop(self) -> None:
        logits = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
        request_id = "chatcmpl-mm-main-test"

        with mock.patch.dict(
            os.environ,
            {"MM_INFER_ACCELERATION_MODE": "optimized"},
            clear=False,
        ):
            result = apply_from_vllm(
                scheduler_output=SimpleNamespace(
                    num_scheduled_tokens={request_id: 1}
                ),
                input_batch=SimpleNamespace(req_ids=[request_id]),
                logits=logits,
            )

        self.assertIs(result, logits)
        self.assertEqual(result.tolist(), [[1.0, 2.0, 3.0]])

    def test_sparse_update_preserves_duplicate_order_and_exclusions(self) -> None:
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
        traces = apply_sparse_diffs_to_tensor(
            logits=logits,
            contexts=[MainFusionContext(request_id="req", batch_index=0)],
            diff_provider=_Provider({"req": _diff([1, 1, 2], [0.5, 1.25, 9.0])}),
            timeout_s=0.1,
            weight=2.0,
            excluded_token_ids={2},
            capture_values=True,
        )

        self.assertEqual(logits.tolist(), [[1.0, 5.5, 3.0, 4.0]])
        self.assertEqual(traces[0].token_ids, [1, 1])
        self.assertEqual(traces[0].filtered_out_token_ids, [2])

    def test_all_updates_are_validated_before_tensor_mutation(self) -> None:
        logits = torch.zeros((2, 4), dtype=torch.float32)
        original = logits.clone()
        provider = _Provider(
            {
                "first": _diff([1], [2.0]),
                "second": _diff([99], [3.0]),
            }
        )
        with self.assertRaises(IndexError):
            apply_sparse_diffs_to_tensor(
                logits=logits,
                contexts=[
                    MainFusionContext(request_id="first", batch_index=0),
                    MainFusionContext(request_id="second", batch_index=1),
                ],
                diff_provider=provider,
                timeout_s=0.1,
            )
        self.assertTrue(torch.equal(logits, original))


class VersionedAsyncDiffStoreTest(unittest.TestCase):
    def test_verification_bundle_is_bound_to_exact_dispatch(self) -> None:
        store = VersionedAsyncDiffStore()
        key = AsyncDiffKey("req", 2, 7)
        proposal = (1,)
        bundle = GpuFusionTest._bundle(
            "req", proposal, [_diff([0], [1.0]), _diff([1], [2.0])]
        )
        store.reserve(key, is_generate_step=True)
        store.publish_diff(key, bundle.positions[0].sparse_diff, bundle)

        received = store.bound(
            step_id=2, dispatch_id=7
        ).wait_for_verification_bundle("req", 0.1)

        self.assertEqual(received.proposal_token_ids, proposal)
    def test_exact_step_key_is_required_and_result_is_closed(self) -> None:
        store = VersionedAsyncDiffStore()
        key = AsyncDiffKey("req", 1, 10)
        store.reserve(key, is_generate_step=True)
        store.publish_diff(key, _diff([3], [1.0]))
        provider = store.bound(step_id=1, dispatch_id=10)

        self.assertTrue(provider.contains("req"))
        self.assertEqual(provider.wait_for_sparse_diff("req", 0.1).token_ids, [3])
        with self.assertRaises(RuntimeError):
            store.bound(step_id=2, dispatch_id=10).wait_for_sparse_diff("req", 0.0)
        provider.close(["req"])
        self.assertFalse(provider.contains("req"))
        self.assertFalse(store.publish_diff(key, _diff([4], [1.0])))

    def test_prefill_completion_is_distinct_from_generate_diff(self) -> None:
        store = VersionedAsyncDiffStore()
        key = AsyncDiffKey("req", 1, 1)
        store.reserve(key, is_generate_step=False)
        store.publish_complete(key)
        provider = store.bound(step_id=1, dispatch_id=1)

        provider.wait_for_completion("req", 0.1)
        with self.assertRaises(RuntimeError):
            provider.wait_for_sparse_diff("req", 0.1)

    def test_unpublished_result_times_out(self) -> None:
        store = VersionedAsyncDiffStore()
        store.reserve(AsyncDiffKey("req", 1, 1), is_generate_step=True)
        with self.assertRaises(FusionTimeoutError):
            store.bound(step_id=1, dispatch_id=1).wait_for_sparse_diff("req", 0.0)

    def test_cancelled_result_is_distinct_from_error(self) -> None:
        store = VersionedAsyncDiffStore()
        key = AsyncDiffKey("req", 1, 1)
        store.reserve(key, is_generate_step=True)

        self.assertTrue(store.publish_cancelled(key))
        provider = store.bound(step_id=1, dispatch_id=1)
        self.assertTrue(provider.wait_was_cancelled("req", 0.1))
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            provider.wait_for_sparse_diff("req", 0.1)


class DirectGateCoverageTest(unittest.TestCase):
    def _gate(self):
        left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        return resident_logits_hook.DirectExternalGate(left), left, right

    def test_capture_serializes_selected_concrete_rows(self) -> None:
        gate, left, right = self._gate()
        try:
            gate.active = True
            gate.generation = 7
            gate.request_ids = ("rid-a",)
            gate.request_positions = {"rid-a": frozenset({2})}
            gate.top_k = 2
            gate.capture_enabled = True
            gate.capture(row_keys=[("rid-a", 0), ("rid-a", 1), ("rid-a", 2)], logits=torch.tensor([[1., 0.], [0., 1.], [3., 2.]]))
            header = right.recv(4); size = struct.unpack("!I", header)[0]
            payload = json.loads(right.recv(size).decode())
            self.assertEqual(payload["generation"], 7)
            self.assertEqual([(r["request_id"], r["position_index"]) for r in payload["rows"]], [("rid-a", 2)])
        finally:
            left.close(); right.close()

    def test_query_rejects_unknown_row(self) -> None:
        gate, left, right = self._gate()
        try:
            gate.active = True; gate.generation = 9; gate.request_ids = ("rid-a",)
            gate.rows = (("rid-a", 0),); gate.logits = torch.tensor([[1., 0.]])
            gate.log_z = gate.logits.logsumexp(dim=-1)
            with self.assertRaisesRegex(RuntimeError, "row missing"):
                gate.query({"generation": gate.generation, "operation": "topk", "request_id": "rid-a", "position_index": 3, "k": 1})
        finally:
            left.close(); right.close()

    def test_warm_resolution_is_local(self) -> None:
        gate, left, right = self._gate()
        try:
            gate.active = True; gate.capture_enabled = False
            sampled = torch.tensor([4], dtype=torch.long)
            self.assertTrue(torch.equal(gate.wait_resolution(sampled), sampled))
            self.assertFalse(gate.active)
        finally:
            left.close(); right.close()

    def test_variable_length_resolution_replaces_rows(self) -> None:
        sampled = torch.tensor([[5], [6]], dtype=torch.long)
        out = resident_logits_hook._replace_sampled_tokens(sampled, [(7, 8), None])
        self.assertEqual(out.tolist(), [[7, 8], [6, -1]])

    def test_warm_resolution_does_not_consume_next_boundary_arm(self) -> None:
        gate, left, right = self._gate()
        try:
            frame = {"type": "arm", "generation": 4, "request_ids": ["rid"], "top_k": 2, "capture": False}
            encoded = json.dumps(frame, separators=(",", ":")).encode()
            right.sendall(struct.pack("!I", len(encoded)) + encoded)
            sampled = torch.tensor([9], dtype=torch.long)
            self.assertEqual(gate.wait_resolution(sampled).tolist(), [9])
            self.assertFalse(gate.active)
            self.assertEqual(gate.generation, 0)
            gate._await_arm()
            self.assertEqual(gate.generation, 4)
        finally:
            left.close(); right.close()

    def test_duplicate_capture_fails_loudly(self) -> None:
        gate, left, right = self._gate()
        try:
            gate.active = True; gate.capture_enabled = True; gate.generation = 1
            gate.request_ids = ("rid",); gate.top_k = 1
            logits = torch.tensor([[2., 1.]])
            gate.capture(row_keys=[("rid", 0)], logits=logits)
            with self.assertRaisesRegex(RuntimeError, "more than once"):
                gate.capture(row_keys=[("rid", 0)], logits=logits)
        finally:
            left.close(); right.close()

    def test_capture_row_count_mismatch_fails_loudly(self) -> None:
        gate, left, right = self._gate()
        try:
            gate.active = True; gate.capture_enabled = True; gate.generation = 1
            gate.request_ids = ("rid",); gate.top_k = 1
            with self.assertRaisesRegex(RuntimeError, "row mismatch"):
                gate.capture(row_keys=[("rid", 0), ("rid", 1)], logits=torch.zeros((1, 3)))
        finally:
            left.close(); right.close()

    def test_query_topk_and_gather_use_concrete_position(self) -> None:
        gate, left, right = self._gate()
        try:
            gate.active = True; gate.generation = 11; gate.request_ids = ("rid",)
            gate.rows = (("rid", 2),); gate.logits = torch.tensor([[1., 4., 2.]])
            gate.log_z = gate.logits.logsumexp(dim=-1)
            top = gate.query({"generation": gate.generation, "operation": "topk", "request_id": "rid", "position_index": 2, "k": 2})
            self.assertEqual(top["token_ids"], [1, 2])
            gathered = gate.query({"generation": gate.generation, "operation": "gather", "request_id": "rid", "position_index": 2, "token_ids": [1, 0]})
            self.assertEqual(set(gathered["logprobs"]), {"0", "1"})
        finally:
            left.close(); right.close()

    def test_resolution_generation_mismatch_fails_loudly(self) -> None:
        gate, left, right = self._gate()
        try:
            gate.active = True; gate.capture_enabled = True; gate.generation = 7
            gate.request_ids = ("rid",); gate.rows = (("rid", 0),)
            gate.logits = torch.tensor([[1., 2.]]); gate.log_z = gate.logits.logsumexp(dim=-1)
            gate.captured = True
            encoded = json.dumps({"type": "resolve", "generation": 6, "tokens_by_request": {"rid": [1]}}).encode()
            right.sendall(struct.pack("!I", len(encoded)) + encoded)
            with self.assertRaisesRegex(RuntimeError, "generation mismatch"):
                gate.wait_resolution(torch.tensor([0], dtype=torch.long))
        finally:
            left.close(); right.close()

    def test_resolution_accepts_partial_batch_frames_then_completes(self) -> None:
        gate, left, right = self._gate()
        try:
            gate.active = True; gate.capture_enabled = True; gate.generation = 5
            gate.request_ids = ("a", "b"); gate.rows = (("a", 0), ("b", 0))
            gate.sampler_request_ids = ("a", "b")
            gate.logits = torch.tensor([[1., 2.], [3., 4.]]); gate.log_z = gate.logits.logsumexp(dim=-1)
            gate.captured = True
            result = []
            def wait():
                result.append(gate.wait_resolution(torch.tensor([[0], [0]], dtype=torch.long)))
            thread = threading.Thread(target=wait); thread.start()
            first = json.dumps({"type": "resolve", "generation": 5, "tokens_by_request": {"a": [1]}}).encode()
            right.sendall(struct.pack("!I", len(first)) + first)
            self.assertTrue(thread.is_alive())
            second = json.dumps({"type": "resolve", "generation": 5, "tokens_by_request": {"b": [0]}}).encode()
            right.sendall(struct.pack("!I", len(second)) + second)
            thread.join(timeout=1)
            self.assertFalse(thread.is_alive())
            self.assertEqual(result[0].tolist(), [[1], [0]])
        finally:
            left.close(); right.close()


class DirectGateContractTest(unittest.TestCase):
    def test_gate_replacement_contract_is_explicit(self) -> None:
        self.assertTrue(hasattr(resident_logits_hook, "override_with_external_tokens"))
        self.assertTrue(hasattr(resident_logits_hook, "capture_verification_logits"))

    def test_gate_token_replacement_preserves_local_rows(self) -> None:
        sampled = torch.tensor([[5], [6]], dtype=torch.long)
        replaced = resident_logits_hook._replace_sampled_tokens(
            sampled, [(7, 8), None]
        )
        self.assertEqual(replaced.tolist(), [[7, 8], [6, -1]])

    def test_verification_hook_rejects_row_layout_mismatch(self) -> None:
        resident_logits_hook.configure_external_gate(None)
        with mock.patch.dict(os.environ, {"MM_INFER_PHASE1_RESIDENT_LOGITS_HOOK": "1", "MM_INFER_PHASE1_EXTERNAL_TOKEN_GATE": "1"}):
            with self.assertRaises(RuntimeError):
                resident_logits_hook.capture_verification_logits(
                    scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={"req": [1, 2]}),
                    input_batch=SimpleNamespace(req_ids=["req"]),
                    logits=torch.zeros((2, 8)),
                )

class RescoreIntegrityTest(unittest.TestCase):
    def test_requires_exact_base_and_domain_candidate_sets(self) -> None:
        require_complete_rescore([1, 2], {1: -1.0, 2: -2.0}, {1: -1.5, 2: -2.5})
        with self.assertRaisesRegex(RuntimeError, "do not exactly match"):
            require_complete_rescore([1, 2], {1: -1.0}, {1: -1.5, 2: -2.5})


class DualVllmWorkerEnvironmentTest(unittest.TestCase):
    @staticmethod
    def _config() -> WorkerConfig:
        return WorkerConfig(
            name="base",
            model="models/Qwen3-8B",
            device_selector="1",
            max_model_len=16,
            max_num_seqs=1,
            max_num_batched_tokens=8,
            gpu_memory_utilization=0.5,
            tensor_parallel_size=1,
            max_logprobs=20,
            enable_prefix_caching=False,
            enforce_eager=True,
            project_root="/project",
        )

    def test_worker_forces_spawn_before_vllm_initialization(self) -> None:
        config = self._config()
        with mock.patch.dict(
            "os.environ",
            {"VLLM_WORKER_MULTIPROC_METHOD": "fork"},
            clear=False,
        ):
            _configure_worker_environment(config)
            self.assertEqual(os.environ["VLLM_WORKER_MULTIPROC_METHOD"], "spawn")
            self.assertEqual(
                os.environ["VLLM_DISABLE_REQUEST_ID_RANDOMIZATION"], "1"
            )
            self.assertEqual(os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"], "0")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "1")
            self.assertNotIn("MM_INFER_PHASE1_RESIDENT_LOGITS_SOCKET", os.environ)
            self.assertEqual(os.environ["MM_INFER_PHASE1_EXTERNAL_TOKEN_GATE"], "1")

    def test_domain_llm_disables_vllm_async_scheduling(self) -> None:
        kwargs = _domain_llm_kwargs(self._config())
        self.assertIs(kwargs["async_scheduling"], False)
        self.assertEqual(kwargs["max_num_batched_tokens"], 8)

        scheduler = mock.Mock(async_scheduling=False)
        inproc_client = type("InprocClient", (), {})()
        llm = mock.Mock()
        llm.llm_engine.vllm_config.scheduler_config = scheduler
        llm.llm_engine.engine_core = inproc_client
        _validate_domain_scheduler(llm)
        scheduler.async_scheduling = True
        with self.assertRaisesRegex(RuntimeError, "async_scheduling=False"):
            _validate_domain_scheduler(llm)
        scheduler.async_scheduling = False
        llm.llm_engine.engine_core = object()
        with self.assertRaisesRegex(RuntimeError, "requires vLLM InprocClient"):
            _validate_domain_scheduler(llm)

    def test_domain_llm_uses_matching_ngram_gpu_speculative_config(self) -> None:
        config = replace(
            self._config(),
            speculative_enabled=True,
            num_speculative_tokens=4,
            prompt_lookup_min=3,
            prompt_lookup_max=7,
        )

        kwargs = _domain_llm_kwargs(config)

        self.assertEqual(
            kwargs["speculative_config"],
            {
                "method": "ngram_gpu",
                "num_speculative_tokens": 4,
                "prompt_lookup_min": 3,
                "prompt_lookup_max": 7,
            },
        )


class ResidentCandidateCommitTest(unittest.TestCase):
    def test_target_builds_every_proposal_and_bonus_position_once(self) -> None:
        trigger = ResidentCandidateTrigger.__new__(ResidentCandidateTrigger)
        trigger._pending_generations = {}
        proposal = (31, 32, 33)
        canonical = CanonicalIdentity(
            PromptViewIdentity("req-a", 0, 0, "view-a"), 8
        )
        item = DomainTargetBatchItem(
            request_id="req-a",
            target=RequestTarget(
                canonical=canonical,
                phase=TargetPhase.DECODE,
                max_computed_tokens=12,
                target_epoch=4,
                proposal_token_ids=proposal,
            ),
            step_id=9,
            dispatch_id=17,
        )
        calls: list[int] = []

        def sparse_diff(
            request_id: str,
            base_generation: int,
            domain_generation: int,
            *,
            position_index: int,
            step_id: int,
            dispatch_id: int,
        ) -> SparseDiff:
            self.assertEqual((step_id, dispatch_id), (9, 17))
            self.assertEqual(request_id, "req-a")
            self.assertEqual((base_generation, domain_generation), (41, 42))
            calls.append(position_index)
            return _diff([position_index], [float(position_index + 1)])

        trigger._target_sparse_diff = sparse_diff

        bundle = trigger._target_verification_bundle(
            item,
            base_generation=41,
            domain_generation=42,
        )

        self.assertEqual(calls, [0, 1, 2, 3])
        self.assertEqual(bundle.canonical, canonical)
        self.assertEqual(bundle.dispatch_id, 17)
        self.assertEqual(bundle.proposal_token_ids, proposal)
        self.assertEqual(
            [position.position_kind for position in bundle.positions],
            [
                VerificationPositionKind.TARGET,
                VerificationPositionKind.TARGET,
                VerificationPositionKind.TARGET,
                VerificationPositionKind.BONUS,
            ],
        )
        self.assertEqual(trigger._pending_generations["req-a"], (41, 42))

    def _resolution_trigger(self):
        from mm_infer.domain.worker_process import DualVllmWorker
        import multiprocessing as mp
        trigger = ResidentCandidateTrigger.__new__(ResidentCandidateTrigger)
        trigger._pending_generations = {"req-a": (11, 12)}
        trigger._initial_cached_tokens = {"req-a": 4}
        trigger._pending_batch_request_ids = ("req-a",)
        trigger._pending_batch_resolved = set()
        calls = []
        workers = {}
        for role, generation in (("base", 11), ("domain", 12)):
            parent, engine = mp.Pipe()
            hub, peer = socket.socketpair()
            for endpoint in (parent, engine, hub, peer):
                self.addCleanup(endpoint.close)
            worker = DualVllmWorker(role, None, parent, hub, threading.Lock(), 100, 0)
            worker._inflight = True
            worker._gate_generation = generation
            engine.send({"type": "result", "has_logits": True, "generation": generation})
            def send(payload, *, peer=peer, worker=worker, role=role):
                DualVllmWorker.gate_send(worker, payload)
                calls.append((role, resident_logits_hook.DirectExternalGate(peer)._recv()))
            worker.gate_send = send
            worker.request = lambda payload, role=role: calls.append((role, payload)) or {"type": "result"}
            workers[role] = worker
        trigger._worker = workers.__getitem__
        return trigger, calls

    def test_trigger_sends_the_same_canonical_list_to_both_engines(self) -> None:
        trigger, calls = self._resolution_trigger()
        trigger.apply_external_tokens("req-a", [20, 21, 22], finished=False)
        self.assertEqual([role for role, _ in calls], ["base", "domain"])
        self.assertEqual([frame["generation"] for _, frame in calls], [11, 12])
        self.assertTrue(all(frame["tokens_by_request"] == {"req-a": [20, 21, 22]}
                            for _, frame in calls))
        self.assertEqual(trigger._pending_batch_request_ids, ())

    def test_pending_abort_resolves_both_gates_without_fake_token(self) -> None:
        trigger, calls = self._resolution_trigger()
        trigger.abort_request("req-a")
        resolutions = [frame for _, frame in calls if frame.get("type") == "resolve"]
        self.assertEqual([frame["tokens_by_request"] for frame in resolutions],
                         [{"req-a": []}, {"req-a": []}])
        self.assertTrue(all(frame["finished_by_request"] == {"req-a": True}
                            for frame in resolutions))
        aborts = [(role, frame) for role, frame in calls if frame.get("operation") == "abort_request"]
        self.assertEqual({role for role, _ in aborts}, {"base", "domain"})
        self.assertNotIn("req-a", trigger._pending_generations)
        self.assertNotIn("req-a", trigger._initial_cached_tokens)


if __name__ == "__main__":
    unittest.main()
