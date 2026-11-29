from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mm_infer.vllm_bridge.install_contract import (
    ENGINE_CORE_PATH,
    ENGINE_HOOK_PATH,
    GPU_MODEL_RUNNER_PATH,
    REQUIRED_SOURCE_PATHS,
    RESIDENT_SOURCE_PATHS,
    SCHEDULER_PATH,
    SCHEDULER_OUTPUT_PATH,
    VllmInstallContractError,
    validate_vllm_install_contract,
    validate_vllm_source_contracts,
)


class VllmInstallContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        distribution = importlib.metadata.distribution("vllm")
        cls.sources = {
            relative_path: distribution.locate_file(relative_path).read_text(
                encoding="utf-8"
            )
            for relative_path in REQUIRED_SOURCE_PATHS
        }

    def test_installed_wheel_satisfies_full_contract(self) -> None:
        report = validate_vllm_install_contract()
        manifest = json.loads(
            Path("configs/locks/vllm-runtime.json").read_text(encoding="utf-8")
        )

        self.assertEqual(report.version, manifest["packages"]["vllm"])
        self.assertEqual(
            report.distribution_root.resolve(),
            Path(importlib.metadata.distribution("vllm").locate_file("")).resolve(),
        )
        self.assertTrue(set(REQUIRED_SOURCE_PATHS).issubset(report.checked_files))
        self.assertIn("vllm/model_executor/models/registry.py", report.checked_files)

    def test_installed_wheel_satisfies_resident_logits_contract(self) -> None:
        report = validate_vllm_install_contract(require_resident_logits_hook=True)

        self.assertIn("vllm/v1/sample/sampler.py", report.checked_files)
        self.assertIn(
            "vllm/v1/sample/mm_infer_phase1_hook.py",
            report.checked_files,
        )

    def test_engine_core_injection_point_is_required(self) -> None:
        sources = dict(self.sources)
        sources[ENGINE_CORE_PATH] = sources[ENGINE_CORE_PATH].replace(
            "maybe_register_phase1_step_dispatch(scheduler_output=scheduler_output)",
            "None",
        )

        errors = validate_vllm_source_contracts(sources)

        self.assertTrue(
            any(
                "EngineCore Phase 1 injection points" in error
                and "maybe_register_phase1_step_dispatch" in error
                for error in errors
            ),
            errors,
        )

    def test_engine_final_commit_injection_point_is_required(self) -> None:
        sources = dict(self.sources)
        sources[ENGINE_CORE_PATH] = sources[ENGINE_CORE_PATH].replace(
            "maybe_publish_phase1_canonical_commits(",
            "removed_phase1_canonical_commits(",
        )

        errors = validate_vllm_source_contracts(sources)

        self.assertTrue(
            any(
                "EngineCore Phase 1 injection points" in error
                and "maybe_publish_phase1_canonical_commits" in error
                for error in errors
            ),
            errors,
        )

    def test_async_batch_queue_drain_injection_point_is_required(self) -> None:
        sources = dict(self.sources)
        sources[ENGINE_CORE_PATH] = sources[ENGINE_CORE_PATH].replace(
            "maybe_require_phase1_batch_queue_drain(",
            "removed_phase1_batch_queue_drain(",
        )

        errors = validate_vllm_source_contracts(sources)

        self.assertTrue(
            any(
                "EngineCore Phase 1 injection points" in error
                and "maybe_require_phase1_batch_queue_drain" in error
                for error in errors
            ),
            errors,
        )

    def test_engine_core_request_failure_hook_is_required(self) -> None:
        sources = dict(self.sources)
        sources[ENGINE_CORE_PATH] = sources[ENGINE_CORE_PATH].replace(
            "maybe_fail_phase1_requests(engine_core=self)",
            "None",
        )

        errors = validate_vllm_source_contracts(sources)

        self.assertTrue(
            any(
                "EngineCore Phase 1 injection points" in error
                and "maybe_fail_phase1_requests" in error
                for error in errors
            ),
            errors,
        )

    def test_engine_core_request_failure_hook_finishes_only_failed_request(self) -> None:
        from vllm.v1.engine.mm_infer_phase1_hook import (
            maybe_fail_phase1_requests,
        )

        calls = []
        scheduler = SimpleNamespace(
            finish_requests=lambda request_ids, status: (
                calls.append((request_ids, status)) or [("req-error", 3)]
            )
        )
        outputs = []
        engine_core = SimpleNamespace(
            scheduler=scheduler,
            _send_error_outputs_to_client=lambda request_ids, client_index: (
                outputs.append((request_ids, client_index))
            ),
        )
        with patch.dict(
            os.environ,
            {"MM_INFER_PHASE1_DISPATCH_HOOK": "1"},
        ), patch(
            "mm_infer.vllm_bridge.dispatch_hook.take_failed_request_ids",
            return_value=["req-error"],
        ):
            maybe_fail_phase1_requests(engine_core=engine_core)

        self.assertEqual(calls[0][0], ["req-error"])
        self.assertEqual(calls[0][1].name, "FINISHED_ERROR")
        self.assertEqual(outputs, [(["req-error"], 3)])

    def test_engine_core_hook_order_is_required(self) -> None:
        sources = dict(self.sources)
        sources[ENGINE_CORE_PATH] = self._swap_call_names(
            sources[ENGINE_CORE_PATH],
            "maybe_register_phase1_step_dispatch",
            "maybe_finish_phase1_request_sessions",
        )

        errors = validate_vllm_source_contracts(sources)

        self.assertTrue(any("EngineCore.step Phase 1 order" in error for error in errors), errors)

    def test_gpu_model_runner_hook_order_is_required(self) -> None:
        sources = dict(self.sources)
        sources[GPU_MODEL_RUNNER_PATH] = self._swap_call_names(
            sources[GPU_MODEL_RUNNER_PATH],
            "maybe_capture_phase1_raw_logits",
            "maybe_apply_phase1_pre_sampling_fusion",
        )

        errors = validate_vllm_source_contracts(sources)

        self.assertTrue(
            any("GPUModelRunner.sample_tokens Phase 1 order" in error for error in errors),
            errors,
        )

    def test_final_external_token_hook_order_is_required(self) -> None:
        distribution = importlib.metadata.distribution("vllm")
        sources = dict(self.sources)
        for relative_path in RESIDENT_SOURCE_PATHS:
            sources[relative_path] = distribution.locate_file(relative_path).read_text(
                encoding="utf-8"
            )
        sources[GPU_MODEL_RUNNER_PATH] = self._swap_call_names(
            sources[GPU_MODEL_RUNNER_PATH],
            "maybe_bind_phase1_batch_rows",
            "maybe_override_phase1_sampled_tokens",
        )

        errors = validate_vllm_source_contracts(
            sources, require_resident_logits_hook=True
        )

        self.assertTrue(
            any("GPUModelRunner.sample_tokens Phase 1 order" in error for error in errors),
            errors,
        )

    def test_scheduler_cache_fields_and_assignments_are_required(self) -> None:
        sources = dict(self.sources)
        sources[SCHEDULER_OUTPUT_PATH] = sources[SCHEDULER_OUTPUT_PATH].replace(
            "    num_external_cached_tokens: int = 0\n",
            "",
        ).replace(
            "            num_local_cached_tokens=(\n",
            "            removed_local_cached_tokens=(\n",
        )

        errors = validate_vllm_source_contracts(sources)

        self.assertTrue(
            any("num_external_cached_tokens" in error for error in errors),
            errors,
        )
        self.assertTrue(
            any("num_local_cached_tokens" in error for error in errors),
            errors,
        )

    def test_scheduler_dispatch_fields_survive_ngram_gpu_replace(self) -> None:
        sources = dict(self.sources)
        sources[SCHEDULER_OUTPUT_PATH] = sources[SCHEDULER_OUTPUT_PATH].replace(
            "    mm_infer_external_draft_request_ids: tuple[str, ...] = ()\n",
            "",
        )

        errors = validate_vllm_source_contracts(sources)

        self.assertTrue(
            any("SchedulerOutput dispatch fields" in error for error in errors),
            errors,
        )

    def test_external_drafts_are_protected_from_ngram_trimming(self) -> None:
        sources = dict(self.sources)
        sources[GPU_MODEL_RUNNER_PATH] = sources[GPU_MODEL_RUNNER_PATH].replace(
            "scheduler_output.mm_infer_external_draft_request_ids",
            "scheduler_output.removed_external_draft_request_ids",
        )

        errors = validate_vllm_source_contracts(sources)

        self.assertTrue(
            any("external draft ngram trim protection" in error for error in errors),
            errors,
        )

    def test_scheduler_target_fence_methods_are_required(self) -> None:
        distribution = importlib.metadata.distribution("vllm")
        sources = dict(self.sources)
        for relative_path in RESIDENT_SOURCE_PATHS:
            sources[relative_path] = distribution.locate_file(relative_path).read_text(
                encoding="utf-8"
            )
        sources[SCHEDULER_PATH] = sources[SCHEDULER_PATH].replace(
            "    def set_request_target(\n",
            "    def removed_request_target(\n",
        )

        errors = validate_vllm_source_contracts(
            sources, require_resident_logits_hook=True
        )

        self.assertTrue(
            any("set_request_target" in error for error in errors),
            errors,
        )

    def test_phase1_hook_module_exports_are_required(self) -> None:
        sources = dict(self.sources)
        sources[ENGINE_HOOK_PATH] = sources[ENGINE_HOOK_PATH].replace(
            "def maybe_open_phase1_request_session(",
            "def removed_open_phase1_request_session(",
        )

        errors = validate_vllm_source_contracts(sources)

        self.assertTrue(
            any(
                "Engine Phase 1 Hook functions" in error
                and "maybe_open_phase1_request_session" in error
                for error in errors
            ),
            errors,
        )

    def test_main_startup_rejects_version_mismatch_before_vllm_launch(self) -> None:
        manifest = json.loads(
            Path("configs/locks/vllm-runtime.json").read_text(encoding="utf-8")
        )
        manifest["packages"]["vllm"] = "0.0.0+incompatible"
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = Path(temp_dir) / "vllm-runtime-lock.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            completed = subprocess.run(
                [str(Path(sys.executable).with_name("mm-infer-main")), "--once"],
                cwd=".",
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join(["src", *sys.path]),
                    "MM_INFER_VLLM_RUNTIME_LOCK": str(manifest_path),
                },
                text=True,
                capture_output=True,
                check=False,
            )

        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Main startup rejected", completed.stderr)
        self.assertIn("vLLM version mismatch", completed.stderr)
        self.assertNotIn('"command"', completed.stdout)

    def test_domain_contract_gate_only_applies_to_vllm_runners(self) -> None:
        from mm_infer.cli import domain as domain_cli

        with patch.object(
            domain_cli,
            "validate_vllm_install_contract",
            side_effect=VllmInstallContractError("broken contract"),
        ):
            domain_cli._validate_vllm_contract_for_runner("passive")
            with self.assertRaisesRegex(SystemExit, "Domain startup rejected"):
                domain_cli._validate_vllm_contract_for_runner("dual-vllm")

    @staticmethod
    def _swap_call_names(source: str, first: str, second: str) -> str:
        marker = "temporarily_swapped_phase1_call"
        return source.replace(first, marker).replace(second, first).replace(marker, second)


if __name__ == "__main__":
    unittest.main()
