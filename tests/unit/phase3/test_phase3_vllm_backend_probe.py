import json
import os
import unittest
from unittest import mock
from pathlib import Path
import tempfile

from mm_infer.cli.phase3_vllm_backend_probe import (
    _atomic_json,
    _configure_mig_vllm,
    _percentile,
    _shutdown_llm,
)


class Phase3VllmBackendProbeTest(unittest.TestCase):
    def test_percentile_interpolates(self):
        self.assertEqual(_percentile([], 0.5), 0.0)
        self.assertAlmostEqual(_percentile([4.0, 1.0, 3.0, 2.0], 0.5), 2.5)
        self.assertAlmostEqual(_percentile([1.0, 2.0, 3.0], 0.9), 2.8)

    def test_atomic_json_creates_parent_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "result.json"
            _atomic_json(path, {"ok": True})
            self.assertEqual(json.loads(path.read_text()), {"ok": True})

    def test_mig_configuration_reuses_phase1_overlay(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(_configure_mig_vllm("0"))
            self.assertTrue(_configure_mig_vllm("MIG-example"))
            self.assertEqual(os.environ["JMUSE_FUSION_MIG_VLLM_PATCH"], "1")
            self.assertIn("fusion_speedup_v1", os.environ["PYTHONPATH"])

    @mock.patch("torch.distributed.destroy_process_group")
    @mock.patch("torch.distributed.is_initialized", return_value=True)
    @mock.patch("torch.distributed.is_available", return_value=True)
    def test_shutdown_releases_engine_and_process_group(
        self, _available, _initialized, destroy
    ):
        engine = mock.Mock()
        _shutdown_llm(engine)
        engine.llm_engine.engine_core.shutdown.assert_called_once_with()
        destroy.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
