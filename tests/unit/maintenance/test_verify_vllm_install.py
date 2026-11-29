from __future__ import annotations

import unittest

from mm_infer.maintenance.verify_vllm_install import (
    _direct_url_references_wheel,
)


class VerifyVllmInstallTest(unittest.TestCase):
    def test_direct_url_decodes_wheel_filename(self) -> None:
        filename = "vllm-1.0.0+mm-cp312-cp312-linux_x86_64.whl"

        self.assertTrue(
            _direct_url_references_wheel(
                f"file:///tmp/{filename.replace('+', '%2B')}",
                filename,
            )
        )

    def test_direct_url_rejects_different_wheel(self) -> None:
        self.assertFalse(
            _direct_url_references_wheel(
                "file:///tmp/vllm-1.0.0%2Bwrong.whl",
                "vllm-1.0.0+expected.whl",
            )
        )


if __name__ == "__main__":
    unittest.main()
