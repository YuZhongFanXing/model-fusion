from dataclasses import asdict, replace
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from mm_infer.maintenance import process_registry as registry


class ProcessRegistryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pid_file = self.root / 'main.pid'
        self.config = self.root / 'config.yaml'
        self.config.write_text('version: 4\n')

    def test_launch_validate_and_stop_owned_service(self):
        process = registry.launch(self.pid_file, self.config, self.root / 'main.log',
                                  [sys.executable, '-c', 'import time; time.sleep(60)'])
        self.addCleanup(process.wait, 5)
        record = registry.read_record(self.pid_file)
        self.addCleanup(registry.stop, self.pid_file, 0.1)
        self.assertTrue(registry.matches(record['leader']))
        registry.validate_runtime(self.root, self.config)
        self.config.write_text('version: 5\n')
        with self.assertRaisesRegex(RuntimeError, 'configuration changed'):
            registry.validate_runtime(self.root, self.config)
        registry.stop(self.pid_file, 0.1)
        self.assertIsNone(registry.identity(record['leader']['pid']))
        self.assertFalse(self.pid_file.exists())

    def test_reused_pid_is_not_signalled(self):
        current = registry.identity(os.getpid())
        stale = asdict(replace(current, start_ticks=current.start_ticks - 1))
        self.pid_file.write_text(str(current.pid))
        registry.save(self.pid_file, {'leader': stale, 'members': [stale],
                                     'config_fingerprint': registry.fingerprint(self.config)})
        with patch.object(registry, 'signal_owned') as send:
            registry.stop(self.pid_file, 0)
        send.assert_not_called()
        self.assertIsNotNone(registry.identity(current.pid))

    def test_unowned_live_pid_refused(self):
        self.pid_file.write_text(str(os.getpid()))
        with self.assertRaisesRegex(RuntimeError, 'without ownership metadata'):
            registry.stop(self.pid_file, 0)

    def test_orphan_cleanup_uses_recorded_members_only(self):
        leader = {'pid': 900001, 'start_ticks': 1, 'pgid': 900001, 'sid': 900001, 'boot_id': 'boot'}
        worker = {**leader, 'pid': 900002, 'start_ticks': 2}
        record = {'leader': leader, 'members': [leader, worker]}
        with patch.object(registry, 'matches', side_effect=lambda raw: raw == worker):
            self.assertEqual(registry.members(record), [worker])

    def test_pidfd_is_not_signalled_if_identity_changes(self):
        raw = {'pid': 123, 'start_ticks': 1, 'pgid': 123, 'sid': 123, 'boot_id': 'old'}
        with patch.object(registry, 'open_pidfd', return_value=99), \
             patch.object(registry.os, 'close'), \
             patch.object(registry, 'matches', side_effect=[True, False]), \
             patch.object(registry, 'send_pidfd') as send:
            registry.signal_owned(raw, signal.SIGTERM)
        send.assert_not_called()

    def test_exit_during_pidfd_open_does_not_fail_stop(self):
        with patch.object(registry, 'matches', side_effect=[True, False]), \
             patch.object(registry, 'open_pidfd', side_effect=OSError(22, 'Invalid argument')):
            registry.signal_owned({'pid': 123}, signal.SIGTERM)

    def test_live_pidfd_failure_is_not_suppressed(self):
        with patch.object(registry, 'matches', return_value=True), \
             patch.object(registry, 'open_pidfd', side_effect=OSError(22, 'Invalid argument')):
            with self.assertRaisesRegex(RuntimeError, 'pidfd_open failed for owned PID 123'):
                registry.signal_owned({'pid': 123}, signal.SIGTERM)

    def test_repeated_start_keeps_existing_trace(self):
        from mm_infer.maintenance.run_archive import prepare
        trace_dir = self.root / "trace"
        trace_dir.mkdir()
        trace = trace_dir / 'main-trace.jsonl'
        trace.write_text('legacy evidence\n')
        run = prepare(trace_dir, self.root, self.config)
        trace.write_text('previous evidence\n')
        self.assertEqual(prepare(trace_dir, self.root, self.config, reuse=True), run)
        self.assertEqual(trace.read_text(), 'previous evidence\n')
        next_run = prepare(trace_dir, self.root, self.config)
        self.assertNotEqual(run, next_run)
        self.assertEqual(trace.read_text(), '')
        self.assertEqual((run / trace.name).read_text(), 'previous evidence\n')
        self.assertEqual((run.parent / ('legacy-' + run.name) / trace.name).read_text(), 'legacy evidence\n')
