from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from mm_infer.config import load_config, select_domain
from mm_infer.domain import build_candidate_ids, tfs_corrected_sparse_diff
from mm_infer.domain.tokenizer_guardrails import (
    check_tokenizer_compatibility,
    infer_vocab_size,
    load_special_token_ids,
)


class ConfigAndSparseDiffIntegrationTest(unittest.TestCase):
    def test_config_contains_domain_catalog_and_manual_selection(self) -> None:
        config = load_config("tests/fixtures/configs/local.yaml")
        self.assertEqual(config.main.served_model_name, "qwen3-30b-a3b-instruct-main")
        self.assertIn("qwen3-8b-domain-gas", config.main.served_model_names)
        self.assertEqual(config.deployment.active_domain, "gas")
        self.assertEqual(len(config.domains), 1)
        self.assertEqual(config.domains[0].key, "gas")
        self.assertEqual(config.domains[0].model_name, "qwen3-8b-domain-gas")
        self.assertEqual(config.domains[0].model_version, "local-qwen")
        self.assertEqual(config.domains[0].main_model, "qwen3-30b-a3b-instruct-main")
        self.assertEqual(config.domains[0].diff_base_model, "qwen3-8b-base")
        self.assertEqual(str(config.domains[0].base_model_path), "models/Qwen3-8B")
        self.assertIsNotNone(config.vllm.local_domain)
        local_vllm = config.vllm.local_domain
        assert local_vllm is not None
        self.assertEqual(
            local_vllm.base.cuda_visible_devices,
            "1",
        )
        self.assertEqual(
            local_vllm.model.cuda_visible_devices,
            "1",
        )
        self.assertEqual(local_vllm.base.gpu_memory_utilization, 0.275)
        self.assertEqual(local_vllm.model.gpu_memory_utilization, 0.275)
        self.assertEqual(local_vllm.runner, "dual-vllm")
        self.assertEqual(config.vllm.main.max_model_len, 16384)
        self.assertEqual(local_vllm.base.max_model_len, 8192)
        self.assertEqual(local_vllm.model.max_model_len, 8192)
        self.assertEqual(config.vllm.main.max_num_batched_tokens, 1024)
        self.assertTrue(config.domains[0].active_by_default)
        selected = select_domain(config, active_domain="gas")
        self.assertEqual(selected.service_id, "domain-gas-local")
        remote_config = load_config("tests/fixtures/configs/remote.example.yaml")
        selected = select_domain(remote_config, domain_model_name="qwen3-8b-domain-gas")
        self.assertEqual(selected.key, "gas")
        self.assertEqual(selected.mode, "remote")
        self.assertIsNone(remote_config.vllm.local_domain)
        self.assertAlmostEqual(config.runtime.tfs_z, 0.99)
        self.assertFalse(hasattr(config.runtime, "sparse_diff_top_k"))
        self.assertFalse(hasattr(config.runtime, "tfs_mask_strategy"))
        self.assertFalse(config.runtime.exclude_special_tokens)
        self.assertFalse(config.runtime.exclude_control_tokens)
        self.assertEqual(config.runtime.control_token_ids, [])
        self.assertTrue(config.main.enable_auto_tool_choice)
        self.assertEqual(config.main.tool_call_parser, "hermes")
    def test_main_api_once_exports_diff_timeout_and_fusion_weight(self) -> None:
        completed = subprocess.run(
            [
                str(Path(sys.executable).with_name("mm-infer-main")),
                "--config", "tests/fixtures/configs/local.yaml",
                "--once",
            ],
            check=True,
            cwd=".",
            env={**os.environ, "PYTHONPATH": os.pathsep.join(["src", *sys.path])},
            text=True,
            capture_output=True,
        )
        payload = json.loads(completed.stdout)
        env = payload["env"]
        self.assertEqual(env["MM_INFER_PHASE1_DIFF_TIMEOUT_MS"], "5000")
        self.assertEqual(env["MM_INFER_PHASE1_FUSION_WEIGHT"], "1.0")
    def test_speculative_main_launch_explicitly_disables_async_scheduling(self) -> None:
        payload = yaml.safe_load(Path("tests/fixtures/configs/local.yaml").read_text())
        payload["main"]["vllm"]["async_scheduling"] = False
        payload["main"]["vllm"]["speculative"]["enabled"] = True
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "sync.yaml"
            config_path.write_text(yaml.safe_dump(payload))
            completed = subprocess.run(
                [str(Path(sys.executable).with_name("mm-infer-main")),
                 "--config", str(config_path), "--once"],
                check=True, capture_output=True, text=True,
                env={**os.environ, "PYTHONPATH": os.pathsep.join(["src", *sys.path])},
            )
        result = json.loads(completed.stdout)
        self.assertIn("--no-async-scheduling", result["command"])
        self.assertNotIn("--async-scheduling", result["command"])
        self.assertFalse(result["runtime_identity"]["async_scheduling"])

    def test_tfs_mask_union_keeps_tokens_from_either_model(self) -> None:
        result = build_candidate_ids(
            base_logprobs_by_token={184: -0.1, 9942: -0.2},
            domain_logprobs_by_token={6431: -0.2, 184: -0.1},
            tfs_z=1.0,
            tokenizer_compatible=True,
            base_tfs_token_ids={184, 9942},
            domain_tfs_token_ids={184, 6431},
        )
        self.assertEqual(result.token_ids, [184, 6431, 9942])
    def test_vocab_intersection_filters_tokens_outside_effective_vocab(self) -> None:
        result = build_candidate_ids(
            base_logprobs_by_token={130999: -0.1, 131000: -0.2},
            domain_logprobs_by_token={130999: -0.2, 131000: -0.1},
            tfs_z=1.0,
            tokenizer_compatible=True,
            base_tfs_token_ids={130999, 131000},
            domain_tfs_token_ids={130999, 131000},
            effective_vocab_size=131000,
        )
        self.assertEqual(result.token_ids, [130999])
    def test_union_candidate_requires_tokenizer_compatibility(self) -> None:
        with self.assertRaisesRegex(ValueError, "compatible tokenizer"):
            build_candidate_ids(
                base_logprobs_by_token={1: -0.1},
                domain_logprobs_by_token={2: -0.2},
                tfs_z=1.0,
                tokenizer_compatible=False,
            )
    def test_tfs_corrected_sparse_diff_filters_and_corrects_mass(self) -> None:
        diff = tfs_corrected_sparse_diff(
            base_logprobs_by_token={1: -1.0, 2: -2.0, 99: -0.1},
            domain_logprobs_by_token={1: -0.5, 2: -3.0, 99: -0.2},
            tfs_z=1.0,
            base_tfs_token_ids={1, 2, 99},
            domain_tfs_token_ids={1, 2, 99},
            excluded_special_token_ids={99},
        )
        deltas = dict(zip(diff.token_ids, diff.deltas))
        base_mass = torch.exp(torch.tensor(-1.0)) + torch.exp(torch.tensor(-2.0))
        domain_mass = torch.exp(torch.tensor(-0.5)) + torch.exp(torch.tensor(-3.0))
        correction = torch.log(base_mass / domain_mass).item()
        self.assertNotIn(99, diff.token_ids)
        self.assertEqual(diff.special_filtered_count, 1)
        self.assertAlmostEqual(deltas[1], 0.5 + correction, places=6)
        self.assertAlmostEqual(deltas[2], -1.0 + correction, places=6)
    def test_tfs_corrected_sparse_diff_entropy_guardrail_noops(self) -> None:
        diff = tfs_corrected_sparse_diff(
            base_logprobs_by_token={
                1: math.log(0.97),
                2: math.log(0.02),
                3: math.log(0.01),
            },
            domain_logprobs_by_token={
                1: math.log(0.34),
                2: math.log(0.35),
                3: math.log(0.31),
            },
            tfs_z=1.0,
            base_tfs_token_ids={1, 2, 3},
            domain_tfs_token_ids={1, 2, 3},
            entropy_guardrail_log_ratio=0.1,
        )
        self.assertEqual(diff.token_ids, [])
        self.assertEqual(diff.early_exit_reason, "high_domain_entropy")
    def test_tfs_corrected_sparse_diff_does_not_truncate_payload(self) -> None:
        base = {token: math.log(0.01) for token in range(100)}
        domain_weights = [2.0, *([1.0] * 99)]
        domain_total = sum(domain_weights)
        domain = {
            token: math.log(weight / domain_total)
            for token, weight in enumerate(domain_weights)
        }
        mask = set(range(100))
        diff = tfs_corrected_sparse_diff(
            base_logprobs_by_token=base,
            domain_logprobs_by_token=domain,
            tfs_z=0.99,
            base_tfs_token_ids=mask,
            domain_tfs_token_ids=mask,
        )
        self.assertEqual(diff.token_ids, list(range(100)))
        self.assertEqual(diff.mask_token_count, 100)
    def test_tokenizer_guardrail_detects_file_and_vocab_mismatch(self) -> None:
        config = load_config("tests/fixtures/configs/local.yaml")
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base = root / "base"
            domain = root / "domain"
            base.mkdir()
            domain.mkdir()
            for name in ("tokenizer.json", "vocab.json", "merges.txt"):
                (base / name).write_text("same", encoding="utf-8")
                (domain / name).write_text("same", encoding="utf-8")
            (base / "config.json").write_text('{"vocab_size": 10}', encoding="utf-8")
            (domain / "config.json").write_text('{"vocab_size": 11}', encoding="utf-8")
            (domain / "vocab.json").write_text("different", encoding="utf-8")

            result = check_tokenizer_compatibility(
                base_model_path=base,
                domain_model_path=domain,
                guardrails=config.guardrails,
            )

        self.assertFalse(result.compatible)
        self.assertIn("vocab.json mismatch", result.reasons)
        self.assertFalse(
            any(reason.startswith("vocab_size mismatch") for reason in result.reasons)
        )
    def test_load_special_token_ids_and_vocab_size_from_tokenizer_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model = Path(temp_dir)
            tokenizer_json = {
                "model": {"vocab": {"a": 0, "b": 1}},
                "added_tokens": [
                    {"id": 2, "content": "<s>", "special": True},
                    {"id": 3, "content": "regular", "special": False},
                ],
            }
            (model / "tokenizer.json").write_text(
                json.dumps(tokenizer_json),
                encoding="utf-8",
            )

            self.assertEqual(load_special_token_ids(model), {2})
            self.assertEqual(infer_vocab_size(model), 4)


if __name__ == "__main__":
    unittest.main()
