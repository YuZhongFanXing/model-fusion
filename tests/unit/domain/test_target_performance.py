from types import SimpleNamespace
import unittest
from unittest import mock

from mm_infer.domain import resident_candidate_runner as module
from mm_infer.observability.performance import PerformanceRecorder
from mm_infer.protocol import TargetPhase


class TargetPerformanceTests(unittest.TestCase):
    def test_v3_target_exports_request_scoped_model_timings(self):
        trigger = object.__new__(module.ResidentCandidateTrigger)
        trigger._pending_generations = {}
        trigger._pending_batch_resolved = set()
        trigger._ensure_vllm = mock.Mock()
        trigger._target_worker_payload = mock.Mock(return_value={'operation': 'target'})
        trigger._target_phase = mock.Mock(return_value=TargetPhase.WARM)
        trigger._run_pair = lambda first, second: (first(), second())
        response = {
            'progress_by_request': {'req': {'num_computed_tokens': 2, 'progress_epoch': 1}},
            'cache_stats_by_request': {'req': {'prefix_cache_enabled': True,
                                             'num_local_cached_tokens': 0,
                                             'num_external_cached_tokens': 0}},
            'logits_request_ids': [],
        }
        worker = mock.Mock()
        worker.request.return_value = response
        trigger._worker = mock.Mock(return_value=worker)
        recorder = PerformanceRecorder()
        item = SimpleNamespace(request_id='req', step_id=3, dispatch_id=4,
                               target=SimpleNamespace(phase=TargetPhase.WARM,
                                                      target_epoch=1, max_computed_tokens=2))
        def receive(workers, *, captures, on_ready):
            self.assertFalse(captures)
            for label in workers:
                on_ready(label)
            return {label: response for label in workers}
        with mock.patch.object(module, 'performance_recorder', return_value=recorder), \
             mock.patch.object(module, 'receive_worker_frames', side_effect=receive):
            result = trigger.prepare_target_batch([item])
        self.assertEqual(result['req'].base_num_computed_tokens, 2)
        summary = recorder.drain_request('req')
        self.assertIn('base_target_forward', summary['spans'])
        self.assertIn('domain_target_forward', summary['spans'])
        self.assertTrue(all(s['step_id'] == 3 and s['dispatch_id'] == 4
                            for s in summary['raw_spans']))
        self.assertEqual(recorder.drain_request('req')['span_sample_count'], 0)

    def test_v3_diff_records_stages_with_dispatch_identity(self):
        trigger = object.__new__(module.ResidentCandidateTrigger)
        trigger._run_pair = lambda first, second: (first(), second())
        trigger._tfs_mask = mock.Mock(return_value={1, 2})
        trigger._gather = mock.Mock(return_value={1: -1.0, 2: -2.0})
        trigger._effective_vocab_size = 3
        trigger.excluded_special_token_ids = set()
        trigger.excluded_control_token_ids = set()
        trigger.tfs_z = .99
        trigger.entropy_guardrail_log_ratio = 1.0
        trigger.tokenizer_compatible = True
        diff = SimpleNamespace(mask_token_count=2, payload_bytes=16)
        recorder = PerformanceRecorder()
        with mock.patch.object(module, 'performance_recorder', return_value=recorder), \
             mock.patch.object(module, 'tfs_corrected_sparse_diff', return_value=diff):
            result = trigger._target_sparse_diff('req', 1, 2, step_id=3, dispatch_id=4)
        self.assertIs(result, diff)
        summary = recorder.drain_request('req')
        self.assertEqual(set(summary['spans']),
                         {'tfs_masks', 'candidate_merge', 'candidate_gather', 'sparse_diff'})
        self.assertTrue(all(s['step_id'] == 3 and s['dispatch_id'] == 4
                            for s in summary['raw_spans']))
