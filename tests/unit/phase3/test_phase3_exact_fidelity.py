import unittest

from mm_infer.cli.phase3_exact_fidelity import run_fixture
from mm_infer.phase3_validation import (
    ClosedPrefixCommitter,
    LookupModel,
    enumerate_first_main_token_distribution,
)


class ExactByteFidelityTest(unittest.TestCase):
    def test_converter_matches_independent_exhaustive_oracle(self):
        comparison, result = run_fixture()

        self.assertEqual(
            comparison.oracle, {100: 0.12, 101: 0.43, 102: 0.39, 103: 0.06}
        )
        self.assertEqual(comparison.unresolved_mass, 0.0)
        self.assertAlmostEqual(comparison.total_variation, 0.0, places=12)
        self.assertAlmostEqual(comparison.max_absolute_error, 0.0, places=12)
        self.assertAlmostEqual(result.ledgers[0].committed, 1.0)
        self.assertAlmostEqual(result.ledgers[0].ngram, 0.0)
        self.assertAlmostEqual(result.ledgers[0].dropped, 0.0)

    def test_oracle_reports_depth_insufficient_mass(self):
        model = LookupModel(
            tables=({(): {1: 1.0}},),
            pieces={1: b"a"},
        )
        oracle, unresolved, _ = enumerate_first_main_token_distribution(
            model,
            ClosedPrefixCommitter({b"aa": 10, b"ab": 11}),
            max_depth=1,
        )

        self.assertEqual(oracle, {})
        self.assertEqual(unresolved, 1.0)


if __name__ == "__main__":
    unittest.main()
