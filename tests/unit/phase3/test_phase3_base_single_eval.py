import math
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from mm_infer.cli.phase3_base_single_eval import (
    _aggregate_cases,
    _common_boundary,
    _load_dataset,
    _select_rows,
)


def _step(probability, *, forwards=1, ngram=0.1, scored=True):
    return {
        "step": 1,
        "main_token_id": 7,
        "text": "x",
        "scored": scored,
        "probability": probability,
        "logical_forwards": forwards,
        "wasted_forwards": 0,
        "reached_max_depth": False,
        "round_depth": forwards,
        "rebuild_events": 0,
        "output_mass": 0.8,
        "committed": 0.7,
        "ngram": ngram,
        "dropped": 0.05,
        "dropped_topk": 0.02,
        "dropped_theta": 0.03,
        "impossible": 0.15,
        "unknown": 0.0,
        "committer_seconds": 0.001,
        "assigner_seconds": 0.002,
        "model_forward_seconds": 0.01,
    }


class BaseSingleEvalTests(unittest.TestCase):
    def test_selects_balanced_category_subset(self):
        rows = [
            {"category": category, "item_id": f"{category}-{index}"}
            for category in ("code", "gas")
            for index in range(3)
        ]
        selected = _select_rows(rows, limit=0, per_category_limit=2)
        self.assertEqual(
            [row["item_id"] for row in selected],
            ["code-0", "code-1", "gas-0", "gas-1"],
        )
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            _select_rows(rows, limit=1, per_category_limit=1)

    def test_loads_teacher_forced_text_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            text = "held out text"
            path = Path(directory) / "texts.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "item_id": "x",
                        "category": "prose",
                        "text": text,
                        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            rows, _ = _load_dataset(path)

            self.assertEqual(rows[0]["evaluation_text"], text)
            self.assertEqual(
                rows[0]["evaluation_text_sha256"],
                hashlib.sha256(text.encode()).hexdigest(),
            )

    def test_common_boundary_uses_byte_offsets(self):
        boundary = _common_boundary(
            [1, 2], {1: b"ab", 2: b"c"},
            [3, 4], {3: b"a", 4: b"bc"},
            1,
        )
        self.assertEqual(boundary, (3, 2, 2))

    def test_zero_probability_keeps_strict_ce_infinite(self):
        cases = [{
            "name": "x",
            "category": "gas",
            "steps": [_step(0.5), _step(0.0)],
            "zero_probability_steps": [],
            "highest_assigner_mass_steps": [],
            "highest_cpu_steps": [],
            "highest_forward_steps": [],
        }]
        result = _aggregate_cases(cases)
        self.assertTrue(result["strict_cross_entropy_infinite"])
        self.assertIsNone(result["strict_cross_entropy"])
        self.assertAlmostEqual(result["covered_token_cross_entropy"], -math.log(0.5))
        self.assertEqual(result["support_rate"], 0.5)
        self.assertAlmostEqual(result["aggregate_assigner_output_share"], 0.125)
        self.assertEqual(result["assigner_majority_step_rate"], 0.0)
        self.assertEqual(result["most_common_zero_probability_tokens"][0]["count"], 1)
        self.assertAlmostEqual(
            result["zero_probability_step_mean_masses"]["S_i"], 0.15
        )

    def test_special_token_is_excluded_from_ce(self):
        cases = [{
            "name": "x",
            "category": "code",
            "steps": [_step(0.25), _step(0.0, scored=False)],
            "zero_probability_steps": [],
            "highest_assigner_mass_steps": [],
            "highest_cpu_steps": [],
            "highest_forward_steps": [],
        }]
        result = _aggregate_cases(cases)
        self.assertFalse(result["strict_cross_entropy_infinite"])
        self.assertAlmostEqual(result["strict_cross_entropy"], -math.log(0.25))
        self.assertEqual(result["special_excluded_tokens"], 1)


if __name__ == "__main__":
    unittest.main()
