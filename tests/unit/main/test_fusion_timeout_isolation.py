from types import SimpleNamespace
import os
import unittest
from unittest import mock

import torch

from mm_infer.main.async_diff import AsyncDiffKey, VersionedAsyncDiffStore
from mm_infer.vllm_bridge import dispatch_hook, fusion_hook


class FusionTimeoutIsolationTests(unittest.TestCase):
    def test_timeout_fails_only_affected_row_without_waiting_for_remote_cleanup(self):
        store = VersionedAsyncDiffStore()
        key = AsyncDiffKey('timed-out', 1, 2)
        healthy = AsyncDiffKey('healthy-prefill', 1, 2)
        store.reserve(key, is_generate_step=True)
        store.reserve(healthy, is_generate_step=False)
        store.publish_complete(healthy)
        runtime = SimpleNamespace(store=store, submit=mock.Mock())
        registry = mock.Mock()
        registry.metadata_for.return_value = SimpleNamespace(step_id=1, dispatch_id=2)
        manager = mock.Mock()
        request_ids = ['timed-out', 'healthy-prefill', 'chatcmpl-mm-main-control']
        logits = torch.zeros((3, 5))
        dispatch_hook.take_failed_request_ids()
        with mock.patch.dict(os.environ, {'MM_INFER_ACCELERATION_MODE': 'optimized',
                                          'MM_INFER_PHASE1_DIFF_TIMEOUT_MS': '1'}), \
             mock.patch.object(fusion_hook, 'get_main_dispatch_registry', return_value=registry), \
             mock.patch.object(fusion_hook, 'publish_worker_proposals'), \
             mock.patch.object(fusion_hook, 'versioned_async_runtime', return_value=runtime), \
             mock.patch.object(fusion_hook, 'current_main_request_lifecycle_manager', return_value=manager):
            result = fusion_hook.apply_from_vllm(
                scheduler_output=SimpleNamespace(num_scheduled_tokens=dict.fromkeys(request_ids, 1)),
                input_batch=SimpleNamespace(req_ids=request_ids), logits=logits)
        self.assertIs(result, logits)
        manager.abort_request.assert_not_called()
        runtime.submit.assert_not_called()
        self.assertEqual(dispatch_hook.take_failed_request_ids(), ['timed-out'])
        manager.abort_request.assert_called_once()
        self.assertEqual(manager.abort_request.call_args.args, ('timed-out',))
        self.assertFalse(store.publish_complete(key))
        self.assertTrue(torch.equal(logits, torch.zeros_like(logits)))
