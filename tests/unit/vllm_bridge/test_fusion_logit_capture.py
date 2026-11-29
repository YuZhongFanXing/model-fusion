import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from mm_infer.main.fusion import StaticSparseDiffProvider
from mm_infer.observability.trace_writer import write_trace_event
from mm_infer.protocol import SparseDiff
from mm_infer.vllm_bridge import fusion_hook


class FusionLogitCaptureTest(unittest.TestCase):
    def _apply(self, flag):
        diff = SparseDiff(mode='tfs_corrected_delta', score_space='log_probs',
                          token_ids=[1, 3], deltas=[2.0, -1.0],
                          mask_token_count=2, payload_bytes=16)
        context = SimpleNamespace(request_id='r', batch_index=0, position_index=0,
                                  proposal_token_ids=())
        logits = torch.tensor([[1.0, 0.0, 0.5, 2.0]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.jsonl'
            env = {'MM_INFER_PHASE1_GPU_FUSION': '1',
                   'MM_INFER_PHASE1_TRACE_DETAIL': 'debug',
                   'MM_INFER_PHASE1_TRACE_PATH': str(path)}
            if flag is not None:
                env['MM_INFER_PHASE1_TRACE_LOGIT_VALUES'] = flag
            with (
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch.object(fusion_hook, 'top_logits_by_request',
                                  wraps=fusion_hook.top_logits_by_request) as tops,
                mock.patch.object(fusion_hook, 'write_important_log'),
            ):
                fusion_hook._apply_provider(
                    logits=logits, contexts=[context],
                    provider=StaticSparseDiffProvider({'r': diff}),
                    source='registry', timeout_s=1.0, weight=1.0,
                    step_id=1, dispatch_id=1, dispatch_mode='sync')
                metrics = {'forward_count': 2, 'work': {'snapshot_index': 0,
                    'complete': True, 'base': {'verification_slots': 3},
                    'domain': {'verification_slots': 5}}}
                write_trace_event('dispatch_lifecycle_sessions',
                                  step_traces_by_request={'r': {'phase3_metrics': metrics}})
                write_trace_event('canonical_commit', request_id='r', canonical_index=0,
                                  canonical_end_index=1)
                calls = tops.call_count
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        fusion = next(row for row in rows if row['event'] == 'main_fusion_applied')
        dispatch = next(row for row in rows if row['event'] == 'dispatch_lifecycle_sessions')
        self.assertEqual(dispatch['step_traces_by_request']['r']['phase3_metrics'], metrics)
        self.assertTrue(any(row['event'] == 'canonical_commit' for row in rows))
        self.assertEqual(fusion['diff_token_count'], 2)
        self.assertEqual(fusion['token_ids'], [1, 3])
        self.assertEqual(fusion['deltas'], [2.0, -1.0])
        return logits, fusion, calls

    def test_opt_out_keeps_logits_and_debug_metrics_without_snapshots(self):
        captured, enabled, calls = self._apply('1')
        uncaptured, disabled, no_calls = self._apply('0')
        self.assertTrue(torch.equal(captured, uncaptured))
        self.assertEqual(uncaptured.tolist(), [[1.0, 2.0, 0.5, 1.0]])
        self.assertEqual(calls, 2)
        self.assertEqual(no_calls, 0)
        self.assertTrue(enabled['before_logits'])
        self.assertTrue(enabled['after_logits'])
        self.assertIsNotNone(enabled['main_top_token_id'])
        self.assertEqual(disabled['before_logits'], [])
        self.assertEqual(disabled['after_logits'], [])
        self.assertIsNone(disabled['main_top_token_id'])
        self.assertIsNone(disabled['fused_top_token_id'])

    def test_default_preserves_enabled_snapshots(self):
        default, default_trace, default_calls = self._apply(None)
        enabled, enabled_trace, enabled_calls = self._apply('1')
        self.assertTrue(torch.equal(default, enabled))
        self.assertEqual(default_calls, enabled_calls)
        for field in ('before_logits', 'after_logits', 'main_top_token_id', 'fused_top_token_id'):
            self.assertEqual(default_trace[field], enabled_trace[field])
