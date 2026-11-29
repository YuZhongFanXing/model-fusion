import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import tarfile

from fastapi.testclient import TestClient

from mm_infer.api.gateway import GatewaySettings, create_app
from mm_infer.cli.request_log import timeline
from mm_infer.maintenance.host_log import kernel_faults
from mm_infer.maintenance.run_archive import snapshot
from mm_infer.observability import run_log


class RunLogTest(unittest.TestCase):
    def test_failed_worker_retains_shape_and_host_fault_time_without_payload(self):
        aid = "a" * 32
        with TemporaryDirectory() as directory, patch.dict(os.environ, {
                "MM_INFER_LOG_RUN_DIR": directory, "MM_INFER_LOG_NATIVE_CALLS": "1"}):
            run = Path(directory)
            worker = Mock(role="domain", log_path=run / "domain.log")
            worker.process.pid = 17
            worker.process.poll.return_value = -6

            @run_log.worker_ipc(None)
            def failing(worker, payload):
                raise RuntimeError("payload-canary")

            with self.assertRaises(RuntimeError):
                failing(worker, {"request_id": f"mm-domain-{aid}", "op": "tree",
                                 "prefix": [8223412], "paths": [[1], [1, 2]]})
            events = timeline(run, aid)
            stamp = events[0]["ts_s"]
            self.assertEqual([r["event"] for r in events], ["worker_call_started", "worker_error"])
            self.assertEqual(events[-1]["worker_returncode"], -6)
            self.assertEqual(events[-1]["max_path_tokens"], 2)
            self.assertNotIn("8223412", json.dumps(events))
            self.assertNotIn("payload-canary", json.dumps(events))
            # A later collector read can report an earlier device fault.
            fault = dict(event="kernel_fault", ts_s=stamp+12, occurred_ts_s=stamp)
            (run / "host.jsonl").write_text(json.dumps(fault) + "\n")
            self.assertIn(fault, timeline(run, aid, with_host=True))

    def test_snapshot_preserves_old_export_and_excludes_external_links(self):
        with TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            run.mkdir()
            (run / "manifest.json").write_text("{}")
            (run / "main.log").write_text("first\n")
            (run / "external.log").symlink_to(Path(directory) / "secret")
            output = run.parent / "logs.tar.gz"
            snapshot(run, output)
            (run / "main.log").write_text("second\n")
            with self.assertRaises(FileExistsError):
                snapshot(run, output)
            with tarfile.open(output) as bundle:
                self.assertEqual(bundle.getnames(), ["run/main.log", "run/manifest.json"])
                self.assertEqual(bundle.extractfile("run/main.log").read(), b"first\n")
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)

    def test_kernel_window_preserves_all_faults_with_equal_timestamps(self):
        output = "[ 1.0] NVRM: Xid old\n[ 2.1] NVRM: Xid first\n[ 2.1] NVRM: second\n[ 2.2] unrelated\n"
        self.assertEqual(kernel_faults(output, 2.), (2.2, [(2.1, "NVRM: Xid first"), (2.1, "NVRM: second")]))

    def test_rejected_attempts_share_a_public_id_but_never_a_trace(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"MM_INFER_LOG_RUN_DIR": directory}):
            client = TestClient(create_app(GatewaySettings(greedy_only=True)))
            ids = []
            for expected in (400, 409):
                reply = client.post("/v1/completions", headers={"X-Request-Id": "case",
                                    "Authorization": "Bearer secret-canary"},
                                    json={"temperature": 1, "prompt": "prompt-canary"})
                self.assertEqual(reply.status_code, expected)
                ids.append(reply.headers["x-mm-infer-attempt-id"])
            self.assertNotEqual(*ids)
            rows = timeline(Path(directory), "case")
            self.assertEqual({r["attempt_id"] for r in rows}, set(ids))
            self.assertNotIn("canary", json.dumps(rows))
            self.assertEqual([r["event"] for r in timeline(Path(directory), ids[0])],
                             ["gateway_received", "gateway_rejected", "gateway_headers", "gateway_closed"])

    def test_detailed_request_and_sibling_keep_independent_stage_totals(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"MM_INFER_LOG_RUN_DIR": directory}):
            aid = "1" * 32
            (Path(directory) / ("detail-" + aid)).touch()
            for child, ms in [(0, 3), (1, 7)]:
                rid = f"cmpl-mm-main-{aid}-batch2-{child}"
                run_log.sample(rid, "main.prepare_prefix", ms)
                run_log.finish_stages(rid)
            rows = timeline(Path(directory), aid)
            self.assertEqual(sum(r["event"] == "stage_sample" for r in rows), 2)
            totals = [r["stages"]["main.prepare_prefix"]["total_ms"] for r in rows if r["event"] == "native_stages"]
            self.assertEqual(totals, [3, 7])
