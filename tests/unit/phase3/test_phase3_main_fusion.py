import math
import unittest
from mm_infer.main import phase3_dist_to_sparse_diff
from mm_infer.protocol import Phase3MassLedger, SparseMainVocabDist


def _ledger():
    return Phase3MassLedger(1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


class Phase3MainFusionTest(unittest.TestCase):
    def test_normalized_dual_rows_enter_existing_sparse_fusion(self):
        payload = SparseMainVocabDist(
            token_ids=[3, 7],
            domain_logprobs=[math.log(0.8), math.log(0.2)],
            base_logprobs=[math.log(0.4), math.log(0.6)],
            domain_ledger=_ledger(),
            base_ledger=_ledger(),
            forward_count=1,
        )

        diff = phase3_dist_to_sparse_diff(
            payload,
            top_k=64,
            enable_tfs_candidate_mask=False,
            enable_probability_mass_correction=True,
            enable_entropy_guardrail=False,
        )

        deltas = dict(zip(diff.token_ids, diff.deltas, strict=True))
        self.assertAlmostEqual(deltas[3], math.log(0.8) - math.log(0.4))
        self.assertAlmostEqual(deltas[7], math.log(0.2) - math.log(0.6))
        self.assertEqual(diff.mode, "tfs_corrected_delta")
        self.assertEqual(diff.score_space, "log_probs")

    def test_malformed_dual_rows_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique and non-negative"):
            SparseMainVocabDist(
                token_ids=[3, 3],
                domain_logprobs=[0.0, 0.0],
                base_logprobs=[0.0, 0.0],
                domain_ledger=_ledger(),
                base_ledger=_ledger(),
                forward_count=1,
            )

    def test_zero_probability_in_one_row_is_neutral_outside_common_support(self):
        payload = SparseMainVocabDist(
            token_ids=[3, 7],
            domain_logprobs=[0.0, -math.inf],
            base_logprobs=[0.0, -math.inf],
            domain_ledger=_ledger(),
            base_ledger=_ledger(),
            forward_count=1,
        )

        diff = phase3_dist_to_sparse_diff(
            payload,
            enable_tfs_candidate_mask=False,
            enable_entropy_guardrail=False,
        )

        self.assertEqual(diff.token_ids, [])
        self.assertEqual(diff.early_exit_reason, "weak_domain_advantage")


if __name__ == "__main__":
    unittest.main()
