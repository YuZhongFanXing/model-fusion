import os
import unittest
from collections import Counter
from concurrent.futures import Future
from unittest.mock import Mock, patch
from types import SimpleNamespace

from mm_infer.llama_cpp.native_backend import NativePhase23Backend
from mm_infer.main.fusion import StaticSparseDiffProvider
from mm_infer.protocol import SparseDiff
from mm_infer.vllm_bridge import lifecycle_hook


class NativeBackendTest(unittest.TestCase):
    def test_configured_weight_changes_sparse_and_grammar_fallback_winner(self):
        import numpy as np
        backend = object.__new__(NativePhase23Backend)
        backend.main = Mock()
        backend.manager = None
        backend.consume_main_prefetch = Mock()
        backend.timings = Counter()
        backend.steps = backend.biased_steps = 0
        backend.main.candidate_scores.return_value = dict(
            next_token_id=0, main_argmax_logit=5.0, candidate_ids=[2], candidate_logits=[1.0])
        backend.main.resident_logits.return_value = np.array([5., 4., 1.])
        provider = Mock()
        provider.wait_for_sparse_diff.return_value = SimpleNamespace(token_ids=[2], deltas=[6.0])
        schedule = SimpleNamespace(num_scheduled_tokens={'r': 1})
        for weight, sparse, masked in [(0, 0, 1), (.5, 0, 1), (1, 2, 2)]:
            with patch.dict(os.environ, {'MM_INFER_LLAMA_SPARSE_MAIN': '1',
                                         'MM_INFER_PHASE1_FUSION_WEIGHT': str(weight)}), patch(
                    'mm_infer.vllm_bridge.dispatch_hook.get_async_diff_provider', return_value=provider):
                for masks, expected in [(None, sparse), ({'r': np.array([False, True, True])}, masked)]:
                    result = backend.score_batch({'r': [3]}, schedule, allowed_masks=masks)
                    self.assertEqual(result['r']['completion_probabilities'], [{'id': expected}])

    def test_missing_compiled_committer_fails_instead_of_silent_python_fallback(self):
        main = Mock()
        setup = SimpleNamespace(main_committer=SimpleNamespace(using_fast_core=False),
                                domain_committer=SimpleNamespace(using_fast_core=False))
        env = {'MM_INFER_LLAMA_BASE_TOKENIZER': 'unused',
               'MM_INFER_LLAMA_DOMAIN_TOKENIZER': 'unused',
               'MM_INFER_PHASE3_ASSIGNER_INDEX': 'unused'}
        with patch.dict(os.environ, env), \
             patch('transformers.AutoTokenizer.from_pretrained'), \
             patch('mm_infer.llama_cpp.native_backend.Phase3ServiceSetup', return_value=setup), \
             patch('mm_infer.llama_cpp.native_backend.NativeLlamaWorker') as worker:
            with self.assertRaisesRegex(RuntimeError, 'fastcommit extension is missing'):
                NativePhase23Backend(main, SimpleNamespace(tokenizer='unused', max_model_len=512))
        worker.assert_not_called()
        main.close.assert_called_once_with()

    def test_terminal_only_scheduler_batch_does_not_run_models(self):
        backend = NativePhase23Backend.__new__(NativePhase23Backend)
        backend.main = Mock()
        self.assertEqual(backend.score_batch({}, Mock()), {})
        backend.main.assert_not_called()

    def test_async_sparse_provider_clear_starts_a_new_generation(self):
        provider = StaticSparseDiffProvider()
        provider.set_diff("r", SparseDiff(
            mode="tfs_corrected_delta", score_space="log_probs",
            token_ids=[1], deltas=[0.25], mask_token_count=1,
            payload_bytes=8))
        self.assertTrue(provider.has_diff("r"))
        provider.clear_diff("r")
        self.assertFalse(provider.has_diff("r"))

    def test_cleanup_visits_all_workers_and_restores_owner_after_abort_failure(self):
        backend = NativePhase23Backend.__new__(NativePhase23Backend)
        backend.manager = Mock(sessions={"r": Mock()})
        backend.manager.abort_request.side_effect = RuntimeError("Domain unavailable")
        backend.runtime = Mock()
        backend.workers = [Mock(), Mock(), Mock()]
        backend.saved_env = {"MM_INFER_PHASE1_LIFECYCLE_HOOK": "previous"}
        with patch.dict(os.environ, {"MM_INFER_PHASE1_LIFECYCLE_HOOK": "1"}):
            with patch.object(lifecycle_hook, "_GLOBAL_MANAGER", backend.manager):
                with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
                    backend.close()
                self.assertIsNone(lifecycle_hook.current_main_request_lifecycle_manager())
                self.assertEqual(os.environ["MM_INFER_PHASE1_LIFECYCLE_HOOK"], "previous")
        for worker in backend.workers:
            worker.close.assert_called_once_with()
        backend.runtime.rpc_pool.shutdown.assert_called_once_with(wait=True, cancel_futures=True)

    def test_abort_drains_prefetch_before_resetting_main(self):
        backend = NativePhase23Backend.__new__(NativePhase23Backend)
        backend.main = Mock()
        future = Future()
        future.set_result(None)
        backend._main_prefetch_futures = {"r": future}
        backend.abort("r")
        self.assertEqual(backend._main_prefetch_futures, {})
        backend.main.abort.assert_called_once_with("r")

    def test_consume_prefetch_records_prepare_wall_time(self):
        backend = NativePhase23Backend.__new__(NativePhase23Backend)
        future = Future()
        future.set_result(None)
        backend._main_prefetch_futures = {"r": future}
        backend._main_prefetch_started = {"r": 10.0}
        backend.timings = {"main_prefetch_wall": 0.0}
        with patch("mm_infer.llama_cpp.native_backend.time.perf_counter", return_value=10.25):
            backend.consume_main_prefetch("r")
        self.assertAlmostEqual(backend.timings["main_prefetch_wall"], 0.25)
        self.assertEqual(backend._main_prefetch_started, {})
