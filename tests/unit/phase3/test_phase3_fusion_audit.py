import unittest
import math

import torch

from mm_infer.phase3_validation.fusion_audit import (
    audit_sparse_correction,
    audit_sparse_correction_torch,
    kl_trust_region_scale_torch,
)


class Phase3FusionAuditTest(unittest.TestCase):
    def test_exact_common_delta_matches_oracle(self):
        domain = {0: -0.2, 1: -2.0}
        base = {0: -1.2, 1: -1.0}
        correction = math.log(
            sum(math.exp(value) for value in base.values())
            / sum(math.exp(value) for value in domain.values())
        )
        result = audit_sparse_correction(
            [0.0, 0.2, -0.1],
            domain,
            base,
            {0: 1.0 + correction, 1: -1.0 + correction},
        )

        self.assertAlmostEqual(result["sparse_vs_common_oracle_kl"], 0.0)
        self.assertAlmostEqual(
            result["sparse_vs_common_oracle_total_variation"], 0.0
        )
        self.assertTrue(result["sparse_oracle_top1_agree"])

    def test_filtered_common_token_reports_nonzero_error(self):
        result = audit_sparse_correction(
            [0.0, 0.2, -0.1],
            {0: -0.2, 1: -2.0},
            {0: -1.2, 1: -1.0},
            {0: 1.0},
        )

        self.assertEqual(result["omitted_common_candidate_count"], 1)
        self.assertGreater(result["sparse_vs_common_oracle_kl"], 0.0)
        self.assertGreater(result["sparse_vs_common_oracle_js"], 0.0)

    def test_no_common_support_leaves_main_unchanged(self):
        result = audit_sparse_correction(
            [0.0, 0.2], {0: -0.1}, {1: -0.1}, {}
        )

        self.assertEqual(result["common_candidate_count"], 0)
        self.assertAlmostEqual(result["sparse_vs_main_kl"], 0.0)
        self.assertTrue(result["sparse_oracle_top1_agree"])

    def test_torch_audit_matches_small_exact_audit(self):
        inputs = ([0.0, 0.2, -0.1], {0: -0.2, 1: -2.0}, {0: -1.2, 1: -1.0}, {0: 1.0})
        exact = audit_sparse_correction(*inputs)
        actual = audit_sparse_correction_torch(torch.tensor(inputs[0]), *inputs[1:])

        for field in (
            "sparse_vs_main_kl",
            "sparse_vs_main_total_variation",
            "sparse_vs_common_oracle_kl",
            "sparse_vs_common_oracle_js",
            "sparse_vs_common_oracle_total_variation",
        ):
            self.assertAlmostEqual(actual[field], exact[field], places=6)

    def test_kl_trust_region_leaves_small_correction_unchanged(self):
        scale, divergence = kl_trust_region_scale_torch(
            torch.tensor([0.0, 0.0]), [0], [0.1],
            weight=1.0, temperature=1.0, max_kl=0.1,
        )
        self.assertEqual(scale, 1.0)
        self.assertLess(divergence, 0.1)

    def test_kl_trust_region_limits_large_correction(self):
        scale, divergence = kl_trust_region_scale_torch(
            torch.tensor([0.0, 0.0]), [0], [10.0],
            weight=1.0, temperature=1.0, max_kl=0.01,
        )
        self.assertGreater(scale, 0.0)
        self.assertLess(scale, 1.0)
        self.assertLessEqual(divergence, 0.010001)

    def test_kl_trust_region_zero_disables_correction(self):
        scale, divergence = kl_trust_region_scale_torch(
            torch.tensor([0.0, 0.0]), [0], [10.0],
            weight=1.0, temperature=1.0, max_kl=0.0,
        )
        self.assertEqual((scale, divergence), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
