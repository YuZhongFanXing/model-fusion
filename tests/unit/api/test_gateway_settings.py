from __future__ import annotations

import unittest

from mm_infer.api.gateway import GatewaySettings


class GatewaySettingsTest(unittest.TestCase):
    def test_default_main_trace_path_matches_repo_trace_dir(self) -> None:
        self.assertEqual(
            GatewaySettings().main_trace_path,
            "var/trace/main-trace.jsonl",
        )


if __name__ == "__main__":
    unittest.main()
