from types import SimpleNamespace
import unittest
from unittest import mock
from mm_infer.vllm_bridge import dispatch_hook


class PaddedDraftTests(unittest.TestCase):
    def _register(self, proposal):
        session = SimpleNamespace(infer_is_generate_step=lambda **_: True,
                                  update_main_cache_observation=mock.Mock())
        manager = SimpleNamespace(session_for=lambda _: session)
        scheduler = SimpleNamespace(num_scheduled_tokens={'req': len(proposal)+1},
                                    scheduled_spec_decode_tokens={'req': proposal},
                                    scheduled_new_reqs=[],
                                    scheduled_cached_reqs=SimpleNamespace(req_ids=[]))
        with mock.patch.object(dispatch_hook, 'current_main_request_lifecycle_manager', return_value=manager), \
             mock.patch.dict('os.environ', {'MM_INFER_ACCELERATION_MODE': 'optimized'}), \
             mock.patch.object(dispatch_hook, 'versioned_async_runtime'), \
             mock.patch.object(dispatch_hook, '_reserve_worker_proposal') as reserve, \
             mock.patch.object(dispatch_hook, '_queue_versioned_batch') as queue:
            try:
                self.assertTrue(dispatch_hook._register_from_lifecycle_sessions(scheduler_output=scheduler))
                reserve.assert_called_once()
                self.assertEqual(reserve.call_args.kwargs['capacity'], len(proposal))
                self.assertIsNone(queue.call_args.kwargs['jobs'][0][-1])
            finally:
                dispatch_hook.get_main_dispatch_registry().clear()

    def test_partially_padded_drafts_wait_for_exact_worker_metadata(self):
        for proposal in ([71, -1, -1], [71, 72, -1], [-1, -1, -1]):
            with self.subTest(proposal=proposal):self._register(proposal)

    def test_invalid_padding_is_still_rejected(self):
        for proposal in ([71, -2, -1], [-1, 72, -1]):
            with self.subTest(proposal=proposal):
                with self.assertRaisesRegex(RuntimeError, 'invalid speculative proposal'):
                    self._register(proposal)
