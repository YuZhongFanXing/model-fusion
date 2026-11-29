from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from mm_infer.vllm_bridge.mig_compat import (
    _MIG_PARENT_MAP_ENV,
    _mig_uuids,
    _resolve_mig_parent_indices,
    vllm_mig_uuid_plugin,
)


class FakeNvml:
    def __init__(self) -> None:
        self.initialized = False
        self.shutdown = False

    def nvmlInit(self) -> None:
        self.initialized = True

    def nvmlShutdown(self) -> None:
        self.shutdown = True

    def nvmlDeviceGetCount(self) -> int:
        return 2

    def nvmlDeviceGetHandleByIndex(self, index: int) -> str:
        return f"gpu-{index}"

    def nvmlDeviceGetHandleByUUID(self, uuid: str) -> str:
        return f"mig:{uuid}"

    def nvmlDeviceGetDeviceHandleFromMigDeviceHandle(self, handle: str) -> str:
        del handle
        return "gpu-1"

    def nvmlDeviceGetUUID(self, handle: str) -> str:
        return {
            "gpu-0": "GPU-0000",
            "gpu-1": "GPU-1111",
        }[handle]


class MigCompatTest(unittest.TestCase):
    def test_mig_uuids_extracts_only_mig_devices(self) -> None:
        self.assertEqual(
            _mig_uuids(("0", "MIG-alpha, MIG-beta", "GPU-full")),
            ("MIG-alpha", "MIG-beta"),
        )

    def test_resolve_mig_parent_indices_uses_parent_physical_gpu(self) -> None:
        pynvml = FakeNvml()

        result = _resolve_mig_parent_indices(
            pynvml,
            ("MIG-alpha", "MIG-beta"),
        )

        self.assertEqual(result, {"MIG-alpha": 1, "MIG-beta": 1})
        self.assertTrue(pynvml.initialized)
        self.assertTrue(pynvml.shutdown)

    def test_plugin_installs_mapping_from_environment(self) -> None:
        mapping = {"MIG-alpha": 1}
        with patch.dict(
            os.environ,
            {_MIG_PARENT_MAP_ENV: json.dumps(mapping)},
        ), patch(
            "mm_infer.vllm_bridge.mig_compat._install_parent_indices"
        ) as install:
            vllm_mig_uuid_plugin()

        install.assert_called_once_with(mapping)


if __name__ == "__main__":
    unittest.main()
