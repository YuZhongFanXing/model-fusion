import tempfile
import unittest
from pathlib import Path

import yaml

from mm_infer.config import load_config
from mm_infer.cli.domain import build_parser


class Phase3ConfigTest(unittest.TestCase):
    def test_phase3_profile_selects_dual_vllm_runner(self) -> None:
        # Phase 3 mode is dual-vllm + MM_INFER_PHASE3_CROSSTOKEN=1 on the
        # domain service; the retired phase3-vllm runner type is gone.
        config = load_config("tests/fixtures/configs/phase3-local.yaml")

        self.assertEqual(config.vllm.local_domain.runner, "dual-vllm")
        self.assertIs(config.vllm.local_domain.phase3_kv_commit_write, False)

    def test_typed_config_accepts_boolean_and_rejects_inert_legacy_knob(self) -> None:
        source = Path("tests/fixtures/configs/phase3-local.yaml")
        payload = yaml.safe_load(source.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "phase3.yaml"
            for value in (True, False, 1, "true", None):
                with self.subTest(value=value):
                    payload["domain"]["runner"]["phase3_kv_commit_write"] = value
                    destination.write_text(yaml.safe_dump(payload), encoding="utf-8")
                    if type(value) is bool:
                        self.assertIs(
                            load_config(destination).vllm.local_domain.phase3_kv_commit_write,
                            value,
                        )
                    else:
                        with self.assertRaisesRegex(ValueError, "phase3_kv_commit_write"):
                            load_config(destination)
            payload["domain"]["runner"].pop("phase3_kv_commit_write")
            payload["domain"]["runner"]["enable_kv_accept"] = True
            destination.write_text(yaml.safe_dump(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "enable_kv_accept"):
                load_config(destination)

    def test_cli_flag_is_explicit_tristate(self) -> None:
        parser = build_parser()
        self.assertIsNone(parser.parse_args([]).phase3_kv_commit_write)
        self.assertIs(parser.parse_args(["--phase3-kv-commit-write"]).phase3_kv_commit_write, True)
        self.assertIs(parser.parse_args(["--no-phase3-kv-commit-write"]).phase3_kv_commit_write, False)


if __name__ == "__main__":
    unittest.main()
