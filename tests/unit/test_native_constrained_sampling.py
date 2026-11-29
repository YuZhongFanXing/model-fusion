import unittest
from types import SimpleNamespace
import numpy as np

from mm_infer.llama_cpp.sampling import grammar_masks, constrained_scores
from mm_infer.llama_cpp.dsx_worker import choose_sparse_token


class ConstrainedSamplingTest(unittest.TestCase):
    def test_grammar_little_endian_signed_words_and_request_isolation(self):
        result = grammar_masks(SimpleNamespace(
            structured_output_request_ids=['a', 'b'],
            grammar_bitmask=np.array([[-2147483647, 1], [2, 0]], dtype=np.int32)))
        self.assertEqual(np.flatnonzero(result['a']).tolist(), [0, 31, 32])
        self.assertEqual(np.flatnonzero(result['b']).tolist(), [1])

    def test_final_mask_applies_after_negative_and_positive_fusion(self):
        response = dict(next_token_id=0, main_argmax_logit=10,
                        candidate_ids=[0, 1], candidate_logits=[10, 9])
        masked = constrained_scores([10, 9, 8], [False, True, True])
        self.assertEqual(choose_sparse_token(response, token_ids=[0, 1],
                         deltas=[100, -10], full_logits=masked), 2)

    def test_empty_diff_still_honors_grammar(self):
        response = dict(next_token_id=0, main_argmax_logit=10,
                        candidate_ids=[0], candidate_logits=[10])
        self.assertEqual(choose_sparse_token(response, token_ids=[], deltas=[],
                         full_logits=constrained_scores([10, 9], [False, True])), 1)

    def test_empty_or_misaligned_grammar_fails_closed(self):
        for allowed in ([False, False], [True]):
            with self.assertRaises(ValueError):
                constrained_scores([1, 2], allowed)
