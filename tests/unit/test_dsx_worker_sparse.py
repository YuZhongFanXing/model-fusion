import os
import unittest
from unittest.mock import Mock
from unittest.mock import patch

from mm_infer.llama_cpp.dsx_worker import DsxMainWorker, choose_sparse_token, SparseSelectionNeedsFullScores


class DsxSparseSelectionTest(unittest.TestCase):
    def test_negative_argmax_requires_full_reference_and_can_expose_outside_winner(self):
        response = dict(next_token_id=0, main_argmax_logit=5.0,
                        candidate_ids=[0, 2], candidate_logits=[5.0, 1.0])
        with self.assertRaises(SparseSelectionNeedsFullScores):
            choose_sparse_token(response, token_ids=[0, 2], deltas=[-4.0, 1.0])
        self.assertEqual(choose_sparse_token(response, token_ids=[0, 2], deltas=[-4.0, 1.0],
                                            full_logits=[5.0, 4.0, 1.0]), 1)

    def test_candidate_above_original_argmax_needs_no_fallback(self):
        response = dict(next_token_id=0, main_argmax_logit=5.0,
                        candidate_ids=[0, 2], candidate_logits=[5.0, 1.0])
        self.assertEqual(choose_sparse_token(response, token_ids=[0, 2], deltas=[-4.0, 6.0]), 2)

    def test_duplicate_ids_and_truncated_scores_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unique'):
            choose_sparse_token({}, token_ids=[1, 1], deltas=[1., 2.])
        response = dict(next_token_id=0, main_argmax_logit=5.0,
                        candidate_ids=[1], candidate_logits=[])
        with self.assertRaisesRegex(ValueError, 'invalid candidate logits'):
            choose_sparse_token(response, token_ids=[1], deltas=[1.])

    def test_empty_diff_uses_device_main_argmax(self):
        response = {
            "next_token_id": 853,
            "main_argmax_logit": 4.25,
            "candidate_ids": [0],
            "candidate_logits": [0.1],
        }
        self.assertEqual(
            choose_sparse_token(response, token_ids=[], deltas=[]),
            853,
        )

    def test_sparse_delta_can_replace_main_argmax(self):
        response = {
            "next_token_id": 853,
            "main_argmax_logit": 4.25,
            "candidate_ids": [12, 853],
            "candidate_logits": [4.5, 4.25],
        }
        self.assertEqual(
            choose_sparse_token(response, token_ids=[12, 853], deltas=[0.0, 0.0]),
            12,
        )


class DsxPreparedPrefixProtocolTest(unittest.TestCase):
    def test_resident_full_gather_reuses_lineage_without_abort_or_prepare(self):
        worker = self._worker()
        worker._health = {'vocab_size': 3}
        worker._resident_scores = ('r', (1, 2))
        import numpy as np
        worker._request.return_value = {'logits': np.array([[5., 4., 3.]], dtype=np.float32)}
        self.assertEqual(worker.resident_logits('r', [1, 2]).tolist(), [5., 4., 3.])
        worker.abort.assert_not_called()
        worker._request.assert_called_once_with({'op': 'resident_logits', 'request_id': 'r', 'token_ids': [1, 2]})
        worker._request.return_value = {'logits': np.ones((3, 1))}
        with self.assertRaisesRegex(RuntimeError, 'invalid resident'):
            worker.resident_logits('r', [1, 2])
        with self.assertRaisesRegex(RuntimeError, 'do not match'):
            worker.resident_logits('other', [1, 2])

    def _worker(self):
        worker = object.__new__(DsxMainWorker)
        worker._prepared_prefixes = {}
        worker.abort = Mock()
        worker._request = Mock(return_value={
            "ok": True,
            "token_count": 3,
            "candidate_ids": [7],
            "candidate_logits": [1.25],
            "next_token_id": 7,
            "main_argmax_logit": 1.25,
        })
        return worker

    def test_prepare_requests_atomic_reset_when_incremental_disabled(self):
        worker = self._worker()
        with patch.dict(os.environ, {"DSX_CANDIDATE_INCREMENTAL_PREPARE": "0"}):
            worker.prepare_prefix("r", [1, 2, 3])
        worker.abort.assert_not_called()
        self.assertEqual(worker._prepared_prefixes["r"], (1, 2, 3))
        worker._request.assert_called_once()
        payload = worker._request.call_args.args[0]
        self.assertEqual(payload["op"], "prepare_prefix")
        self.assertTrue(payload["force_reset"])

    def test_prepare_can_extend_same_request_by_default(self):
        worker = self._worker()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DSX_CANDIDATE_INCREMENTAL_PREPARE", None)
            worker.prepare_prefix("r", [1, 2, 3])
        payload = worker._request.call_args.args[0]
        self.assertFalse(payload["force_reset"])

    def test_exact_prepared_prefix_is_consumed_without_second_reset(self):
        worker = self._worker()
        worker._prepared_prefixes["r"] = (1, 2, 3)
        result = worker.candidate_scores("r", [1, 2, 3], [7])
        worker.abort.assert_not_called()
        self.assertEqual(result["candidate_ids"], [7])
        self.assertNotIn("r", worker._prepared_prefixes)

    def test_mismatched_prefix_falls_back_to_reset(self):
        worker = self._worker()
        worker._prepared_prefixes["r"] = (1, 2, 3)
        worker.candidate_scores("r", [1, 2, 4], [7])
        worker.abort.assert_called_once_with("r")
        self.assertNotIn("r", worker._prepared_prefixes)


if __name__ == "__main__":
    unittest.main()
