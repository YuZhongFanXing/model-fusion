import unittest

from mm_infer.cli.phase3_native_base_eval import (
    _aggregate,
    _offset_index_at_or_before,
)


class NativeBaseEvalTests(unittest.TestCase):
    def test_offset_index_stops_before_partial_token(self):
        self.assertEqual(
            _offset_index_at_or_before([1, 2, 3], {1: b"a", 2: b"bc", 3: b"d"}, 2),
            (1, 1),
        )

    def test_aggregate_weights_tokens_and_bytes(self):
        cases = [
            {
                "native_base_tokens": 2,
                "native_base_bytes": 4,
                "native_nll_sum": 3.0,
                "native_topk_hits": 1,
                "forward_seconds": 0.1,
            },
            {
                "native_base_tokens": 1,
                "native_base_bytes": 2,
                "native_nll_sum": 3.0,
                "native_topk_hits": 1,
                "forward_seconds": 0.2,
            },
        ]
        result = _aggregate(cases)
        self.assertEqual(result["native_cross_entropy_per_base_token"], 2.0)
        self.assertEqual(result["native_nll_per_byte"], 1.0)
        self.assertAlmostEqual(result["native_topk_support_rate"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
