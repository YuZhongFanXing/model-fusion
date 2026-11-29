from __future__ import annotations

import shutil
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import yaml

from mm_infer.cli.start_plan import build_plan
from mm_infer.config import load_config, select_domain


class ConfigFlowTest(unittest.TestCase):
    def test_config_rejects_nonfinite_fusion_weight(self) -> None:
        for value in (float('nan'), float('inf'), float('-inf')):
            with self.subTest(value=value), self._profile_copy() as root:
                path = root / 'local.yaml'
                payload = self._read(path)
                payload['common']['collaboration']['fusion_weight'] = value
                self._write(path, payload)
                with self.assertRaisesRegex(ValueError, 'finite'):
                    load_config(path)

    def test_config_v4_rejects_old_version(self) -> None:
        with self._profile_copy() as config_root:
            config_path = config_root / "local.yaml"
            payload = self._read(config_path)
            payload["version"] = 3
            self._write(config_path, payload)

            with self.assertRaisesRegex(ValueError, "unsupported config version 3"):
                load_config(config_path)

    def test_config_rejects_removed_manifest_fields(self) -> None:
        with self._profile_copy() as config_root:
            config_path = config_root / "local.yaml"
            payload = self._read(config_path)
            payload["files"] = {"main": "../outside.yaml"}
            self._write(config_path, payload)

            with self.assertRaisesRegex(ValueError, "unknown configuration field.*files"):
                load_config(config_path)

    def test_config_rejects_unknown_vllm_fields(self) -> None:
        with self._profile_copy() as config_root:
            config_path = config_root / "local.yaml"
            payload = self._read(config_path)
            payload["main"]["vllm"]["unknown_scheduler_knob"] = 4
            self._write(config_path, payload)

            with self.assertRaisesRegex(
                ValueError,
                "unknown configuration field.*unknown_scheduler_knob",
            ):
                load_config(config_root / "local.yaml")

    def test_main_and_domain_context_limits_are_independent(self) -> None:
        with self._profile_copy() as config_root:
            config_path = config_root / "local.yaml"
            payload = self._read(config_path)
            payload["main"]["vllm"]["max_model_len"] = 12288
            self._write(config_path, payload)

            config = load_config(config_root / "local.yaml")

        local = config.vllm.local_domain
        assert local is not None
        self.assertEqual(config.vllm.main.max_model_len, 12288)
        self.assertEqual(local.base.max_model_len, 8192)
        self.assertEqual(local.model.max_model_len, 8192)

    def test_domain_base_and_model_context_limits_must_match(self) -> None:
        with self._profile_copy() as config_root:
            config_path = config_root / "local.yaml"
            payload = self._read(config_path)
            payload["domain"]["domains"][0]["vllm"]["max_model_len"] = 4096
            self._write(config_path, payload)

            with self.assertRaisesRegex(ValueError, "max_model_len.*must match"):
                load_config(config_root / "local.yaml")

    def test_shared_domain_gpu_memory_budget_is_aggregated(self) -> None:
        config = load_config("tests/fixtures/configs/local.yaml")
        local = config.vllm.local_domain
        assert local is not None

        self.assertEqual(local.base.cuda_visible_devices, "1")
        self.assertEqual(local.model.cuda_visible_devices, "1")
        self.assertAlmostEqual(
            local.base.gpu_memory_utilization
            + local.model.gpu_memory_utilization,
            0.55,
        )

    def test_shared_domain_gpu_rejects_memory_overcommit(self) -> None:
        with self._profile_copy() as config_root:
            config_path = config_root / "local.yaml"
            payload = self._read(config_path)
            payload["domain"]["base"]["vllm"]["gpu_memory_utilization"] = 0.55
            payload["domain"]["domains"][0]["vllm"][
                "gpu_memory_utilization"
            ] = 0.55
            self._write(config_path, payload)

            with self.assertRaisesRegex(
                ValueError,
                "share a device.*sum to more than 1.0",
            ):
                load_config(config_path)

    def test_main_and_domain_accept_matching_multi_request_capacity(self) -> None:
        with self._profile_copy() as config_root:
            config_path = config_root / "local.yaml"
            payload = self._read(config_path)
            payload["main"]["vllm"]["max_num_seqs"] = 4
            payload["domain"]["base"]["vllm"]["max_num_seqs"] = 4
            payload["domain"]["domains"][0]["vllm"]["max_num_seqs"] = 4
            self._write(config_path, payload)

            config = load_config(config_root / "local.yaml")

        local = config.vllm.local_domain
        assert local is not None
        self.assertEqual(config.vllm.main.max_num_seqs, 4)
        self.assertEqual(local.base.max_num_seqs, 4)
        self.assertEqual(local.model.max_num_seqs, 4)

    def test_optimized_mode_requires_async_main_scheduling(self) -> None:
        with self._profile_copy() as config_root:
            config_path = config_root / "local.yaml"
            payload = self._read(config_path)
            payload["main"]["vllm"]["async_scheduling"] = False
            self._write(config_path, payload)

            with self.assertRaisesRegex(
                ValueError, "optimized acceleration requires.*async_scheduling"
            ):
                load_config(config_root / "local.yaml")

    def test_speculative_main_accepts_explicit_synchronous_scheduling(self) -> None:
        with self._profile_copy() as config_root:
            config_path = config_root / "local.yaml"
            payload = self._read(config_path)
            payload["main"]["vllm"]["async_scheduling"] = False
            payload["main"]["vllm"]["speculative"]["enabled"] = True
            self._write(config_path, payload)
            config = load_config(config_path)
            self.assertFalse(config.vllm.main.async_scheduling)

    def test_runtime_policy_is_loaded_from_common_config_and_visible(self) -> None:
        config = load_config("tests/fixtures/configs/local.yaml")
        domain = select_domain(config, active_domain="gas")

        plan = build_plan(config, domain)

        self.assertEqual(plan["config_path"], "tests/fixtures/configs/local.yaml")
        self.assertTrue(plan["environment"]["HF_HOME"].endswith(".cache/huggingface"))
        self.assertEqual(plan["vllm"]["main"]["max_model_len"], 16384)
        self.assertEqual(
            plan["vllm"]["local_domain"]["model"]["max_model_len"],
            8192,
        )
        self.assertEqual(plan["vllm"]["main"]["max_num_seqs"], 4)
        self.assertTrue(plan["vllm"]["main"]["enable_prefix_caching"])
        self.assertTrue(
            plan["vllm"]["local_domain"]["base"]["enable_prefix_caching"]
        )
        self.assertTrue(
            plan["vllm"]["local_domain"]["model"]["enable_prefix_caching"]
        )
        self.assertEqual(
            plan["vllm"]["local_domain"]["model"]["max_logprobs"],
            1,
        )
        self.assertTrue(plan["runtime_policy"]["vllm"]["use_v1"])
        self.assertEqual(plan["collaboration"]["protocol_version"], 3)
        self.assertTrue(plan["prompt_view"]["enabled"])
        self.assertTrue(plan["subquery"]["enabled"])

    def test_unsupported_speculative_method_fails_with_clear_error(self) -> None:
        with self._profile_copy() as config_root:
            config_path = config_root / "local.yaml"
            payload = self._read(config_path)
            payload["main"]["vllm"]["speculative"]["method"] = "ngram"
            self._write(config_path, payload)

            with self.assertRaisesRegex(ValueError, "speculative.method must be ngram_gpu"):
                load_config(config_root / "local.yaml")

    def test_async_speculative_is_rejected_before_model_loading(self) -> None:
        with self._profile_copy() as config_root:
            path = config_root / "local.yaml"
            payload = self._read(path)
            payload["main"]["vllm"]["speculative"]["enabled"] = True
            self._write(path, payload)
            with self.assertRaisesRegex(ValueError, "async_scheduling=false"):
                load_config(path)

    def test_enabled_ngram_gpu_speculative_config_is_structured(self) -> None:
        with self._profile_copy() as config_root:
            config_path = config_root / "local.yaml"
            payload = self._read(config_path)
            payload["main"]["vllm"]["speculative"]["enabled"] = True
            payload["main"]["vllm"]["async_scheduling"] = False
            self._write(config_path, payload)

            config = load_config(config_path)
            plan = build_plan(config, select_domain(config, active_domain="gas"))

        speculative = config.vllm.main.speculative
        self.assertTrue(speculative.enabled)
        self.assertEqual(speculative.method, "ngram_gpu")
        self.assertEqual(speculative.num_speculative_tokens, 3)
        self.assertEqual(plan["vllm"]["main"]["speculative"]["prompt_lookup_max"], 5)

    def test_enabled_speculative_requires_domain_capability(self) -> None:
        with self._profile_copy() as config_root:
            config_path = config_root / "local.yaml"
            payload = self._read(config_path)
            payload["main"]["vllm"]["speculative"]["enabled"] = True
            payload["domain"]["domains"][0]["capabilities"].remove(
                "speculative_fusion_v1"
            )
            self._write(config_path, payload)

            with self.assertRaisesRegex(ValueError, "speculative_fusion_v1"):
                load_config(config_path)

    def test_enabled_speculative_requires_single_rank_engines(self) -> None:
        with self._profile_copy() as config_root:
            config_path = config_root / "local.yaml"
            payload = self._read(config_path)
            payload["main"]["vllm"]["speculative"]["enabled"] = True
            payload["main"]["vllm"]["tensor_parallel_size"] = 2
            self._write(config_path, payload)

            with self.assertRaisesRegex(ValueError, "tensor_parallel_size=1"):
                load_config(config_path)

    def test_remote_config_has_no_unused_local_domain_vllm(self) -> None:
        config = load_config("tests/fixtures/configs/remote.example.yaml")

        self.assertIsNone(config.vllm.local_domain)

    def test_default_config_loads_strict_v3_contract(self) -> None:
        config = load_config("tests/fixtures/configs/local.yaml")
        domain = select_domain(config, active_domain="gas")
        plan = build_plan(config, domain)

        self.assertEqual(config.policy.protocol_version, 3)
        self.assertTrue(config.prompt_view.enabled)
        self.assertEqual(config.policy.prefill_alignment.mode, "target_fence")
        self.assertEqual(config.vllm.main.max_model_len, 16384)
        self.assertEqual(domain.context_limit, 8192)
        self.assertEqual(domain.tokenizer_id, config.runtime.tokenizer_id)
        self.assertIn("prompt_view_v1", domain.capabilities)
        self.assertTrue(plan["prompt_view"]["enabled"])

    def test_protocol_v3_rejects_disabled_prompt_view(self) -> None:
        with self._profile_copy() as config_root:
            config_path = config_root / "local.yaml"
            payload = self._read(config_path)
            payload["domain"]["prompt_view"]["enabled"] = False
            self._write(config_path, payload)

            with self.assertRaisesRegex(
                ValueError, "protocol v3 requires prompt_view.enabled=true"
            ):
                load_config(config_root / "local.yaml")

    def test_default_config_rejects_missing_domain_capability(self) -> None:
        with self._profile_copy() as config_root:
            config_path = config_root / "local.yaml"
            payload = self._read(config_path)
            payload["domain"]["domains"][0]["capabilities"].remove(
                "prompt_view_v1"
            )
            self._write(config_path, payload)

            with self.assertRaisesRegex(
                ValueError, "capabilities missing: prompt_view_v1"
            ):
                load_config(config_path)

    def test_enabled_subquery_requires_rollover_capability(self) -> None:
        with self._profile_copy() as config_root:
            config_path = config_root / "local.yaml"
            payload = self._read(config_path)
            payload["domain"]["subquery"]["enabled"] = True
            payload["domain"]["domains"][0]["capabilities"].remove(
                "subquery_rollover_v1"
            )
            self._write(config_path, payload)

            with self.assertRaisesRegex(
                ValueError, "capabilities missing: subquery_rollover_v1"
            ):
                load_config(config_path)

    def test_enabled_subquery_loads_structured_window_policy(self) -> None:
        with self._profile_copy() as config_root:
            config_path = config_root / "local.yaml"
            payload = self._read(config_path)
            payload["domain"]["subquery"]["enabled"] = True
            payload["domain"]["subquery"]["window_tokens"] = 512
            self._write(config_path, payload)

            config = load_config(config_path)

        self.assertTrue(config.subquery.enabled)
        self.assertEqual(config.subquery.window_tokens, 512)
        self.assertEqual(config.subquery.max_subqueries, 64)

    def test_dual_vllm_runner_uses_local_config(self) -> None:
        from mm_infer.cli import domain as domain_cli

        config = load_config("tests/fixtures/configs/local.yaml")
        domain = select_domain(config, active_domain="gas")
        captured: dict[str, object] = {}

        class FakeTrigger:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        class FakeRunner:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        args = SimpleNamespace(
            runner="dual-vllm",
            trace_path="",
            base_model="",
            domain_model="",
            domain_capture_top_k=0,
        )
        compatible = SimpleNamespace(compatible=True, reasons=[])
        with mock.patch.object(
            domain_cli, "_validate_sparse_diff_token_spaces"
        ), mock.patch.object(
            domain_cli, "_tokenizer_compatibility", return_value=compatible
        ), mock.patch.object(
            domain_cli, "ResidentCandidateTrigger", FakeTrigger
        ), mock.patch.object(
            domain_cli, "DualVllmDomainRunner", FakeRunner
        ):
            domain_cli._build_runner(args=args, config=config, domain=domain)

        local = config.vllm.local_domain
        assert local is not None
        self.assertEqual(captured["max_model_len"], local.model.max_model_len)
        self.assertEqual(captured["max_num_seqs"], local.model.max_num_seqs)
        self.assertEqual(captured["capture_logprob_count"], 128)
        self.assertNotIn("top_k", captured)
        self.assertEqual(
            captured["base_cuda_devices"], local.base.cuda_visible_devices
        )
        self.assertEqual(
            captured["domain_cuda_devices"], local.model.cuda_visible_devices
        )
        self.assertEqual(
            captured["base_gpu_memory_utilization"],
            local.base.gpu_memory_utilization,
        )
        self.assertEqual(
            captured["domain_gpu_memory_utilization"],
            local.model.gpu_memory_utilization,
        )
        self.assertEqual(
            captured["max_logprobs"], local.model.max_logprobs
        )

    def test_runtime_configuration_lives_under_configs(self) -> None:
        payload = self._read(Path("tests/fixtures/configs/local.yaml"))
        self.assertEqual(set(payload), {"version", "common", "main", "domain"})
        self.assertFalse(Path("src/mm_infer/config/policy.py").exists())
        self.assertFalse(Path(".env.example").exists())
        self.assertEqual(
            payload["common"]["environment"]["hf_home"],
            ".cache/huggingface",
        )

    @contextmanager
    def _profile_copy(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "configs"
            shutil.copytree("tests/fixtures/configs", destination)
            yield destination

    @staticmethod
    def _read(path: Path) -> dict:
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    @staticmethod
    def _write(path: Path, payload: dict) -> None:
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
