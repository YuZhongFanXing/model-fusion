import math
import unittest

from mm_infer.phase3_validation import compare_sparse_distributions
from mm_infer.phase3_validation.types import SparseDistribution


def _distribution(values):
    return SparseDistribution(
        tuple(values), tuple(math.log(probability) for probability in values.values())
    )


class DistributionFidelityTest(unittest.TestCase):
    def test_identical_distributions_have_perfect_fidelity(self):
        distribution = _distribution({1: 0.7, 2: 0.3})

        result = compare_sparse_distributions(distribution, distribution, top_k=2)

        self.assertAlmostEqual(result.reference_coverage, 1.0)
        self.assertAlmostEqual(result.total_variation, 0.0)
        self.assertAlmostEqual(result.jensen_shannon, 0.0)
        self.assertTrue(result.top1_match)
        self.assertAlmostEqual(result.top_k_overlap, 1.0)

    def test_partial_overlap_reports_coverage_and_distance(self):
        reference = _distribution({1: 0.75, 2: 0.25})
        candidate = _distribution({1: 0.5, 3: 0.5})

        result = compare_sparse_distributions(reference, candidate, top_k=2)

        self.assertAlmostEqual(result.reference_coverage, 0.75)
        self.assertAlmostEqual(result.total_variation, 0.5)
        self.assertGreater(result.jensen_shannon, 0.0)
        self.assertLessEqual(result.jensen_shannon, math.log(2.0))
        self.assertTrue(result.top1_match)
        self.assertAlmostEqual(result.top_k_overlap, 0.5)

    def test_disjoint_distributions_reach_maximum_distance(self):
        result = compare_sparse_distributions(
            _distribution({1: 1.0}), _distribution({2: 1.0})
        )

        self.assertEqual(result.reference_coverage, 0.0)
        self.assertAlmostEqual(result.total_variation, 1.0)
        self.assertAlmostEqual(result.jensen_shannon, math.log(2.0))
        self.assertFalse(result.top1_match)
        self.assertEqual(result.top_k_overlap, 0.0)

    def test_rejects_malformed_or_empty_distributions(self):
        valid = _distribution({1: 1.0})
        cases = (
            SparseDistribution((1,), ()),
            SparseDistribution((1, 1), (0.0, 0.0)),
            SparseDistribution((1,), (math.nan,)),
            SparseDistribution((1,), (-math.inf,)),
        )
        for malformed in cases:
            with self.subTest(malformed=malformed):
                with self.assertRaises(ValueError):
                    compare_sparse_distributions(valid, malformed)


if __name__ == "__main__":
    unittest.main()
