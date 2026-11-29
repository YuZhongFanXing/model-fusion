import hashlib
import json
import math
import os
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from mm_infer.cli.phase3_fused_pytorch import (
    _append_checkpoint_case,
    _checkpoint_signature,
    _configure_main_cuda_visibility,
    _distribution_maps,
    _load_dataset,
    _open_checkpoint,
    _shutdown_model_workers,
    _summarize_case,
    _validate_parallel_model_contract,
    _write_json_atomic,
)
from mm_infer.phase3_validation.types import SparseDistribution


class Phase3FormalDatasetTest(unittest.TestCase):

    def test_shutdown_workers_requires_release_ack_and_clean_exit(self):
        connection = mock.Mock()
        connection.poll.return_value = True
        connection.recv.return_value = {"status": "closed"}
        process = mock.Mock()
        process.is_alive.return_value = False
        process.exitcode = 0

        failures = _shutdown_model_workers(
            (("Domain", connection, process),),
            ack_timeout=0.0,
            join_timeout=0.0,
        )

        self.assertEqual(failures, [])
        connection.send.assert_called_once_with({"command": "close"})
        connection.close.assert_called_once_with()
        process.join.assert_called_once_with(timeout=0.0)
        process.terminate.assert_not_called()

    def test_shutdown_workers_forces_unacknowledged_live_worker(self):
        connection = mock.Mock()
        connection.poll.return_value = False
        process = mock.Mock()
        process.is_alive.side_effect = [True, False, False]
        process.exitcode = -15

        failures = _shutdown_model_workers(
            (("Base", connection, process),),
            ack_timeout=0.0,
            join_timeout=0.0,
        )

        self.assertIn("did not acknowledge CUDA release", failures[0])
        self.assertTrue(any("exited with code -15" in item for item in failures))
        process.terminate.assert_called_once_with()

    def test_parallel_contract_requires_distinct_devices_and_shared_tokenizer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            domain = root / "domain"
            base = root / "base"
            domain.mkdir()
            base.mkdir()
            (domain / "tokenizer.json").write_text("same", encoding="utf-8")
            (base / "tokenizer.json").write_text("same", encoding="utf-8")
            args = SimpleNamespace(
                domain_device="MIG-domain",
                base_device="MIG-base",
                domain_model=str(domain),
                base_model=str(base),
            )

            self.assertEqual(
                _validate_parallel_model_contract(args),
                hashlib.sha256(b"same").hexdigest(),
            )

            args.base_device = "MIG-domain"
            with self.assertRaisesRegex(ValueError, "different CUDA/MIG"):
                _validate_parallel_model_contract(args)
            args.base_device = "MIG-base"
            (base / "tokenizer.json").write_text("different", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "identical tokenizer.json"):
                _validate_parallel_model_contract(args)

    def test_main_cuda_visibility_must_be_explicit(self):
        args = SimpleNamespace(
            main_device="cuda:0",
            main_cuda_visible_device="GPU-main",
        )
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_configure_main_cuda_visibility(args), "GPU-main")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-main")

        args.main_cuda_visible_device = ""
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "CUDA Main requires"):
                _configure_main_cuda_visibility(args)

    def test_checkpoint_round_trip_and_signature_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.checkpoint.jsonl"
            signature = {"dataset": "hash", "weight": 1.0}
            expected = [("a", "greedy"), ("a", "sampling")]
            cases, elapsed = _open_checkpoint(
                path, signature, expected, resume=False
            )
            self.assertEqual((cases, elapsed), ([], 0.0))
            case = {"name": "a", "mode": "greedy", "steps": []}
            _append_checkpoint_case(path, case, 12.5)

            cases, elapsed = _open_checkpoint(
                path, signature, expected, resume=True
            )

            self.assertEqual(cases, [case])
            self.assertEqual(elapsed, 12.5)
            with self.assertRaisesRegex(ValueError, "signature"):
                _open_checkpoint(
                    path, {"dataset": "other"}, expected, resume=True
                )

    def test_atomic_json_write_replaces_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text("old", encoding="utf-8")

            _write_json_atomic(path, {"complete": True})

            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")),
                {"complete": True},
            )
            self.assertFalse(Path(str(path) + ".tmp").exists())

    def test_distribution_maps_keep_individual_and_joint_support_separate(self):
        class Result:
            distributions = (
                SparseDistribution((1, 2, 3), (0.0, -math.inf, -1.0)),
                SparseDistribution((1, 2, 3), (-math.inf, 0.0, -2.0)),
            )

        domain, base, common_domain, common_base = _distribution_maps(Result())

        self.assertEqual(set(domain), {1, 3})
        self.assertEqual(set(base), {2, 3})
        self.assertEqual(set(common_domain), {3})
        self.assertEqual(set(common_base), {3})

    def test_case_summary_reports_aggregate_assigner_share(self):
        steps = []
        for committed, ngram in ((0.0, 0.01), (0.9, 0.1)):
            step = {
                "logical_forwards": 1,
                "wasted_forwards": 0,
                "round_depth": 1,
                "reached_max_depth": False,
                "rebuild_events": 0,
                "tree_hits": 0,
                "committed_domain_tokens": 0,
                "diff_token_count": 0,
                "fusion_early_exit_reason": "",
                "sampled_token_id": 1,
                "raw_main_sample": 1,
                "domain_sample_probability": 1.0,
                "base_sample_probability": 1.0,
                "joint_sample_support": True,
                "main_forward_seconds": 0.0,
                "tree_forward_seconds": 0.0,
                "payload_ready_seconds": 0.04,
                "payload_uncovered_seconds": 0.01,
                "domain_forward_seconds": 0.0,
                "base_forward_seconds": 0.0,
                "cpu_seconds": 0.0,
                "step_seconds": 0.0,
            }
            for index in (0, 1):
                prefix = f"model_{index}_"
                output_mass = committed + ngram
                step.update(
                    {
                        prefix + "committed": committed,
                        prefix + "ngram": ngram,
                        prefix + "dropped": 0.0,
                        prefix + "dropped_topk": 0.0,
                        prefix + "dropped_theta": 0.0,
                        prefix + "impossible": 0.0,
                        prefix + "unknown": 0.0,
                        prefix + "output_mass": output_mass,
                        prefix + "assigner_output_share": ngram / output_mass,
                    }
                )
            steps.append(step)

        result = _summarize_case("x", "code", "greedy", "", [], "", steps)

        self.assertAlmostEqual(
            result["models"]["domain"]["mean_assigner_output_share"],
            0.55,
        )
        self.assertAlmostEqual(
            result["models"]["domain"]["aggregate_assigner_output_share"],
            0.11 / 1.01,
        )
        self.assertEqual(result["joint_sample_support_rate"], 1.0)
        self.assertAlmostEqual(result["payload_ready_seconds_p50"], 0.04)
        self.assertAlmostEqual(result["payload_uncovered_seconds_p90"], 0.01)
        self.assertAlmostEqual(result["aggregate_payload_uncovered_rate"], 0.25)

    def _write(self, rows):
        temporary = tempfile.TemporaryDirectory()
        path = Path(temporary.name) / "prompts.jsonl"
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        return temporary, path

    def test_loads_and_filters_hash_checked_rows(self):
        prompt = "A stable prompt"
        rows = [
            {
                "item_id": "p1",
                "category": "prose",
                "prompt": prompt,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            }
        ]
        temporary, path = self._write(rows)
        self.addCleanup(temporary.cleanup)
        loaded, dataset_hash = _load_dataset(str(path), ["prose"])
        self.assertEqual(rows, loaded)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), dataset_hash)

    def test_rejects_prompt_hash_mismatch(self):
        rows = [
            {
                "item_id": "p1",
                "category": "prose",
                "prompt": "changed",
                "prompt_sha256": "0" * 64,
            }
        ]
        temporary, path = self._write(rows)
        self.addCleanup(temporary.cleanup)
        with self.assertRaisesRegex(ValueError, "prompt hash mismatch"):
            _load_dataset(str(path), ["prose"])

    def test_rejects_duplicate_normalized_prompt_hash(self):
        prompt = "same"
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        rows = [
            {"item_id": "p1", "category": "prose", "prompt": prompt, "prompt_sha256": digest},
            {"item_id": "p2", "category": "prose", "prompt": prompt, "prompt_sha256": digest},
        ]
        temporary, path = self._write(rows)
        self.addCleanup(temporary.cleanup)
        with self.assertRaisesRegex(ValueError, "duplicate prompt"):
            _load_dataset(str(path), ["prose"])


if __name__ == "__main__":
    unittest.main()
