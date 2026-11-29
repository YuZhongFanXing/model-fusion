from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path


class RuntimeScriptsTest(unittest.TestCase):
    def test_console_scripts_are_the_only_service_entrypoints(self) -> None:
        project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(
            project["project"]["scripts"],
            {
                "mm-infer-main": "mm_infer.cli.main:main",
                "mm-infer-domain": "mm_infer.cli.domain:main",
                "mm-infer-gateway": "mm_infer.cli.gateway:main",
                "mm-infer-control-plane": "mm_infer.cli.control_plane:main",
                "mm-infer-diagnose": "mm_infer.cli.diagnose:main",
                "mm-infer-generate-proto": "mm_infer.maintenance.proto_codegen:main",
                "mm-infer-verify-vllm-patches": (
                    "mm_infer.maintenance.vllm_patch_manifest:main"
                ),
            },
        )
        start_script = Path("scripts/start.sh").read_text(encoding="utf-8")
        for command in (
            "mm-infer-main",
            "mm-infer-domain",
            "mm-infer-gateway",
            "mm-infer-control-plane",
        ):
            self.assertIn(f".venv/bin/{command}", start_script)
        self.assertNotIn("apps/", start_script)

    def test_stop_sweep_checks_process_working_directory(self) -> None:
        script = Path("scripts/stop.sh").read_text(encoding="utf-8")

        self.assertIn('readlink -f "/proc/$pid/cwd"', script)
        self.assertIn('[[ "$process_cwd" == "$PROJECT_ROOT" ]]', script)

    def test_stop_handles_nvidia_smi_query_failure_text(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            fake_bin = temp_path / "bin"
            fake_bin.mkdir()
            runtime_dir = temp_path / "runtime"
            runtime_dir.mkdir()

            nvidia_smi = fake_bin / "nvidia-smi"
            nvidia_smi.write_text(
                "#!/usr/bin/env bash\n"
                "echo \"NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\"\n"
                "exit 9\n",
                encoding="utf-8",
            )
            nvidia_smi.chmod(nvidia_smi.stat().st_mode | stat.S_IXUSR)

            ss = fake_bin / "ss"
            ss.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            ss.chmod(ss.stat().st_mode | stat.S_IXUSR)

            completed = subprocess.run(
                ["bash", "scripts/stop.sh"],
                cwd=".",
                env={
                    **os.environ,
                    "PATH": f"{fake_bin}:{os.environ['PATH']}",
                    "PYTHONPATH": "src",
                    "RUNTIME_DIR": str(runtime_dir),
                    "GPU_RELEASE_TIMEOUT_S": "1",
                    "MM_INFER_STOP_SWEEP_PROJECT_PROCESSES": "1",
                },
                text=True,
                capture_output=True,
                check=False,
            )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("skipped GPU memory verification", completed.stderr)
        self.assertNotIn("/proc/NVIDIA-SMI", completed.stderr)

    def test_stop_ignores_gpu_pids_that_exit_before_proc_read(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            fake_bin = temp_path / "bin"
            fake_bin.mkdir()
            runtime_dir = temp_path / "runtime"
            runtime_dir.mkdir()

            nvidia_smi = fake_bin / "nvidia-smi"
            nvidia_smi.write_text("#!/usr/bin/env bash\necho 999999999\n", encoding="utf-8")
            nvidia_smi.chmod(nvidia_smi.stat().st_mode | stat.S_IXUSR)

            ss = fake_bin / "ss"
            ss.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            ss.chmod(ss.stat().st_mode | stat.S_IXUSR)

            completed = subprocess.run(
                ["bash", "scripts/stop.sh"],
                cwd=".",
                env={
                    **os.environ,
                    "PATH": f"{fake_bin}:{os.environ['PATH']}",
                    "PYTHONPATH": "src",
                    "RUNTIME_DIR": str(runtime_dir),
                    "GPU_RELEASE_TIMEOUT_S": "1",
                    "MM_INFER_STOP_SWEEP_PROJECT_PROCESSES": "1",
                },
                text=True,
                capture_output=True,
                check=False,
            )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertNotIn("No such file or directory", completed.stderr)

    def test_start_launches_services_in_dedicated_process_groups(self) -> None:
        script = Path("scripts/start.sh").read_text(encoding="utf-8")

        self.assertIn('mm_infer.maintenance.process_registry launch', script)
        registry = Path('src/mm_infer/maintenance/process_registry.py').read_text()
        self.assertIn('start_new_session=True', registry)

    def test_start_launches_main_and_domain_before_waiting_for_models(self) -> None:
        script = Path("scripts/start.sh").read_text(encoding="utf-8")

        # dc5a6e2 serialized the shared-GPU preload: Main and Domain share
        # GPU 0, so Domain's Base+Domain preload must finish before Main
        # launches and CUDA graph capture cannot overlap KV-cache profiling
        # at allocator peak.  The invariant the test guards still holds:
        # every service is launched before its own readiness wait, and the
        # Gateway only starts after Main and Domain are up.
        domain_start = script.index(
            'start_if_missing "$RUNTIME_DIR/domain-$DOMAIN_KEY.pid"'
        )
        domain_preload_wait = script.index(
            'echo "waiting for Domain model preload before starting Main..."'
        )
        main_start = script.index('start_if_missing "$RUNTIME_DIR/main.pid"')
        main_wait = script.index('echo "waiting for Main model to load..."')
        gateway_start = script.index('start_if_missing "$RUNTIME_DIR/gateway.pid"')

        self.assertLess(domain_start, domain_preload_wait)
        self.assertLess(domain_preload_wait, main_start)
        self.assertLess(main_start, main_wait)
        self.assertLess(main_wait, gateway_start)

    def test_start_cleans_up_only_new_processes_after_incomplete_start(self) -> None:
        script = Path("scripts/start.sh").read_text(encoding="utf-8")

        self.assertIn("LAST_START_WAS_NEW=1", script)
        self.assertIn("cleanup_incomplete_start", script)
        self.assertIn("trap cleanup_incomplete_start EXIT", script)
        self.assertIn('if (( STARTED_MAIN )); then', script)
        self.assertIn('if (( STARTED_DOMAIN )); then', script)

    def test_start_runs_gpu_preflight_before_starting_services(self) -> None:
        script = Path("scripts/start.sh").read_text(encoding="utf-8")

        preflight_index = script.index("mm_infer.maintenance.gpu_preflight")
        first_service_index = script.index(
            'start_if_missing "$RUNTIME_DIR/control-plane.pid"'
        )
        self.assertLess(preflight_index, first_service_index)
        self.assertNotIn("MM_INFER_GPU_MAX_EXISTING_USED_GIB", script)
        self.assertNotIn("--max-existing-used-gib", script)

    def test_start_supports_config_check_and_dry_run(self) -> None:
        script = Path("scripts/start.sh").read_text(encoding="utf-8")

        self.assertIn("--check)", script)
        self.assertIn("--dry-run)", script)
        self.assertIn('--format json', script)

    def test_start_does_not_override_inference_configuration(self) -> None:
        script = Path("scripts/start.sh").read_text(encoding="utf-8")

        self.assertNotIn('DOMAIN_RUNNER="${DOMAIN_RUNNER', script)
        self.assertNotIn("--base-cuda-devices", script)
        self.assertNotIn("--domain-cuda-devices", script)
        self.assertNotIn("--domain-rpc-timeout-ms", script)
        self.assertNotIn("--enable-auto-tool-choice", script)
        self.assertIn('--public-base-url "$PUBLIC_BASE_URL"', script)
        self.assertIn('if [[ "$RUNTIME_DIR" != /* ]]', script)
        self.assertIn('if [[ "$TRACE_DIR" != /* ]]', script)

    def test_stop_does_not_scan_gpu_processes_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            fake_bin = temp_path / "bin"
            fake_bin.mkdir()
            runtime_dir = temp_path / "runtime"
            runtime_dir.mkdir()

            nvidia_smi = fake_bin / "nvidia-smi"
            nvidia_smi.write_text(
                "#!/usr/bin/env bash\n"
                "echo 'unexpected nvidia-smi call' >&2\n"
                "exit 99\n",
                encoding="utf-8",
            )
            nvidia_smi.chmod(nvidia_smi.stat().st_mode | stat.S_IXUSR)

            ss = fake_bin / "ss"
            ss.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            ss.chmod(ss.stat().st_mode | stat.S_IXUSR)

            completed = subprocess.run(
                ["bash", "scripts/stop.sh"],
                cwd=".",
                env={
                    **os.environ,
                    "PATH": f"{fake_bin}:{os.environ['PATH']}",
                    "PYTHONPATH": "src",
                    "RUNTIME_DIR": str(runtime_dir),
                },
                text=True,
                capture_output=True,
                check=False,
            )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertNotIn("unexpected nvidia-smi call", completed.stderr)

    def test_stop_preserves_runtime_directory_override(self) -> None:
        script = Path("scripts/stop.sh").read_text(encoding="utf-8")

        save_index = script.index('RUNTIME_DIR_OVERRIDE="${RUNTIME_DIR:-}"')
        plan_index = script.index("mm_infer.cli.start_plan")
        restore_index = script.index('RUNTIME_DIR="${RUNTIME_DIR_OVERRIDE:-$RUNTIME_DIR}"')
        self.assertLess(save_index, plan_index)
        self.assertLess(plan_index, restore_index)

    def test_status_reports_configured_gpu_mapping(self) -> None:
        script = Path("scripts/status.sh").read_text(encoding="utf-8")

        self.assertIn('echo "main_cuda=$MAIN_CUDA"', script)
        self.assertIn('echo "domain_base_cuda=$DOMAIN_BASE_CUDA"', script)
        self.assertIn('echo "domain_cuda=$DOMAIN_CUDA"', script)

    def test_status_hides_stale_worker_status_and_preserves_runtime_override(self) -> None:
        script = Path("scripts/status.sh").read_text(encoding="utf-8")

        save_index = script.index('RUNTIME_DIR_OVERRIDE="${RUNTIME_DIR:-}"')
        plan_index = script.index("mm_infer.cli.start_plan")
        restore_index = script.index(
            'RUNTIME_DIR="${RUNTIME_DIR_OVERRIDE:-$RUNTIME_DIR}"'
        )
        self.assertLess(save_index, plan_index)
        self.assertLess(plan_index, restore_index)
        self.assertIn('domain_pid_file="$RUNTIME_DIR/domain-$DOMAIN_KEY.pid"', script)
        self.assertIn('owned_service_running "$domain_pid_file"', script)


if __name__ == "__main__":
    unittest.main()
