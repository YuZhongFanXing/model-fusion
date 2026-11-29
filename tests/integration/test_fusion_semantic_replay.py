from __future__ import annotations

import json
import math
from pathlib import Path
import unittest

from tests.reference.fusion_semantics import compare_replay_case, reference_fusion


FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "fusion_semantics.json"


class FusionSemanticReplayIntegrationTest(unittest.TestCase):
    def test_checked_in_full_logits_fixtures_match_production(self) -> None:
        payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        for case in payload["cases"]:
            with self.subTest(case=case["name"]):
                comparison = compare_replay_case(case)
                self.assertTrue(comparison.ok, comparison)
                self.assertLessEqual(comparison.max_abs_delta, 1e-6)
                self.assertLessEqual(comparison.max_abs_fused_logit, 1e-6)

    def test_reference_is_invariant_to_independent_logit_offsets(self) -> None:
        common = {
            "base_logits": [3.0, 1.0, -1.0, -2.0],
            "domain_logits": [2.0, 4.0, 0.0, -3.0],
            "main_logits": [0.0, 0.0, 0.0, 0.0],
            "tfs_z": 1.0,
            "entropy_guardrail_log_ratio": 10.0,
            "base_tfs_token_ids": {0, 1, 2, 3},
            "domain_tfs_token_ids": {0, 1, 2, 3},
        }
        original = reference_fusion(**common)
        shifted = reference_fusion(
            **{
                **common,
                "base_logits": [value + 100.0 for value in common["base_logits"]],
                "domain_logits": [value - 70.0 for value in common["domain_logits"]],
            }
        )

        self.assertEqual(original.token_ids, shifted.token_ids)
        self.assertEqual(original.early_exit_reason, shifted.early_exit_reason)
        for left, right in zip(original.deltas, shifted.deltas):
            self.assertAlmostEqual(left, right, places=12)

    def test_mask_larger_than_64_is_not_truncated(self) -> None:
        count = 100
        case = {
            "base_logits": [0.0] * count,
            "domain_logits": [math.log(2.0), *([0.0] * (count - 1))],
            "main_logits": [0.0] * count,
            "tfs_z": 0.99,
            "entropy_guardrail_log_ratio": 10.0,
            "base_tfs_token_ids": list(range(count)),
            "domain_tfs_token_ids": list(range(count)),
        }

        comparison = compare_replay_case(case)

        self.assertTrue(comparison.ok, comparison)
        reference = reference_fusion(
            base_logits=case["base_logits"],
            domain_logits=case["domain_logits"],
            main_logits=case["main_logits"],
            tfs_z=case["tfs_z"],
            entropy_guardrail_log_ratio=case["entropy_guardrail_log_ratio"],
            base_tfs_token_ids=set(case["base_tfs_token_ids"]),
            domain_tfs_token_ids=set(case["domain_tfs_token_ids"]),
        )
        self.assertEqual(len(reference.token_ids), count)

    def test_other_bucket_changes_entropy_guardrail_decision(self) -> None:
        base_probabilities = [0.20, 0.10]
        domain_probabilities = [0.30, 0.15]
        base_logits = [math.log(value) for value in [*base_probabilities, 0.70]]
        domain_logits = [math.log(value) for value in [*domain_probabilities, 0.55]]

        result = reference_fusion(
            base_logits=base_logits,
            domain_logits=domain_logits,
            main_logits=[0.0, 0.0, 0.0],
            tfs_z=1.0,
            entropy_guardrail_log_ratio=10.0,
            base_tfs_token_ids={0, 1},
            domain_tfs_token_ids={0, 1},
        )

        expected_base = -sum(value * math.log(value) for value in [0.20, 0.10, 0.70])
        expected_domain = -sum(value * math.log(value) for value in [0.30, 0.15, 0.55])
        self.assertAlmostEqual(result.entropy_base, expected_base, places=12)
        self.assertAlmostEqual(result.entropy_domain, expected_domain, places=12)


if __name__ == "__main__":
    unittest.main()
