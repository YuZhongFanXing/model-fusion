import unittest
from unittest.mock import Mock
from mm_infer.llama_cpp.tree_rounds import LlamaCppTreeRounds


class TreeRoundsTest(unittest.TestCase):
    def test_columns_use_canonical_prefix_and_feed_protocol_probabilities(self):
        base, domain = Mock(), Mock()
        for worker in (base, domain):
            worker.candidates.return_value = [{"candidates": [
                {"token_id": 7, "logprob": -1.0}]}]
        rounds = LlamaCppTreeRounds(base=base, domain=domain, width=2, depth=2)
        rounds.open("r", [100, 200])
        d, b = rounds.round_topks("r", 0, domain_paths=[(), (5,)], base_paths=[(), (5,)])
        self.assertEqual(d.token_ids, ((7,), (7,)))
        self.assertAlmostEqual(b.probability_rows()[0][7], 0.36787944117)
        base.score_tokens.assert_any_call([100, 200, 5], top_k=64)
        rounds.commit("r", (5,))
        self.assertEqual(rounds.prefixes["r"], [100, 200, 5])
        rounds.commit("r", (9, 10))
        base.generate.assert_called_with([100, 200, 5, 9, 10], max_tokens=0)
        domain.generate.assert_called_with([100, 200, 5, 9, 10], max_tokens=0)
        self.assertEqual(rounds.prefixes["r"], [100, 200, 5, 9, 10])

    def test_failed_canonical_prefill_does_not_advance_logical_prefix(self):
        base, domain = Mock(), Mock()
        domain.generate.side_effect = TimeoutError("prefill failed")
        rounds = LlamaCppTreeRounds(base=base, domain=domain)
        rounds.open("r", [100])
        with self.assertRaises(TimeoutError):
            rounds.commit("r", (9, 10))
        self.assertEqual(rounds.prefixes["r"], [100])
