import json
from pathlib import Path
import tempfile
import unittest

from mm_infer.cli.phase3_compare_results import summarize


class Phase3CompareResultsTest(unittest.TestCase):
    def _result(self, weight):
        step = {
            "step": 1,
            "sampled_text": "x",
            "sampled_token_id": 1,
            "raw_main_sample": 1 if weight == 0 else 2,
            "logical_forwards": 2,
            "wasted_forwards": 1,
            "reached_max_depth": False,
            "round_depth": 2,
            "domain_sample_probability": 0.4,
            "base_sample_probability": 0.5,
            "joint_sample_support": True,
            "diff_token_count": 2,
            "rebuild_events": 1,
            "committed_domain_tokens": 1,
            "fusion_early_exit_reason": "",
            "main_forward_seconds": 0.1,
            "domain_forward_seconds": 0.2,
            "base_forward_seconds": 0.3,
            "tree_forward_seconds": 0.3,
            "cpu_seconds": 0.05,
            "step_seconds": 0.5,
        }
        for index in (0, 1):
            prefix = f"model_{index}_"
            step.update(
                {
                    prefix + "committed": 0.6,
                    prefix + "ngram": 0.2,
                    prefix + "dropped": 0.1,
                    prefix + "dropped_topk": 0.05,
                    prefix + "dropped_theta": 0.05,
                    prefix + "impossible": 0.1,
                    prefix + "unknown": 0.0,
                    prefix + "output_mass": 0.8,
                }
            )
        result = {
            field: value
            for field, value in {
                "main_model": "main",
                "domain_model": "domain",
                "base_model": "base",
                "domain_base_tokenizer_sha256": "tok",
                "main_cuda_visible_device": "gpu",
                "domain_device": "mig0",
                "base_device": "mig1",
                "top_k": 64,
                "theta": 0.05,
                "tau": 0.05,
                "tree_width": 4,
                "beam_limit": 8,
                "max_depth": 4,
                "seed": 17,
                "temperature": 0.8,
                "dataset_sha256": "data",
                "fusion_weight": weight,
                "elapsed_seconds": 1.0,
            }.items()
        }
        result["cases"] = [
            {
                "name": "case",
                "category": "prose",
                "mode": "greedy",
                "generated_main_tokens": 1,
                "generated_main_token_ids": [1 if weight == 0 else 2],
                "logical_forwards_per_main_token": 2.0,
                "max_zero_domain_commit_streak": 0,
                "steps": [step],
            }
        ]
        return result

    def test_summarizes_section_three_metrics_and_pairing(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = (Path(directory) / "w0.json", Path(directory) / "w1.json")
            inputs = (self._result(0), self._result(1))
            for path, value in zip(paths, inputs, strict=True):
                path.write_text(json.dumps(value), encoding="utf-8")

            output = summarize(inputs[0], inputs[1], paths)

        overall = output["runs"]["weight1"]["overall"]
        self.assertEqual(overall["logical_forwards_per_main_token"], 2.0)
        self.assertEqual(overall["wasted_forward_rate"], 0.5)
        self.assertEqual(
            overall["models"]["domain"]["aggregate_assigner_output_share"],
            0.25,
        )
        self.assertEqual(overall["cpu_risk_rates"]["over_main_forward"], 0.0)
        self.assertEqual(overall["domain_assigner_majority_step_rate"], 0.0)
        self.assertEqual(output["paired"]["same_generated_token_sequence_cases"], 0)


if __name__ == "__main__":
    unittest.main()
