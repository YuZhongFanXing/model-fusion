from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from mm_infer.config import load_config
from mm_infer.domain.tokenizer_guardrails import (
    check_sparse_diff_tokenizer_compatibility,
)


class SparseDiffTokenizerCompatibilityTest(unittest.TestCase):
    def test_accepts_matching_main_base_and_domain_tokenizers(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            main = self._write_model(root / "main", token="shared", vocab_size=32)
            base = self._write_model(root / "base", token="shared", vocab_size=32)
            domain = self._write_model(root / "domain", token="shared", vocab_size=32)

            result = check_sparse_diff_tokenizer_compatibility(
                main_model_path=main,
                base_model_path=base,
                domain_model_path=domain,
                guardrails=load_config("tests/fixtures/configs/local.yaml").guardrails,
            )

        self.assertTrue(result.compatible)
        self.assertEqual(result.reasons, ())

    def test_rejects_main_tokenizer_that_differs_from_domain_token_space(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            main = self._write_model(root / "main", token="main", vocab_size=64)
            base = self._write_model(root / "base", token="domain", vocab_size=32)
            domain = self._write_model(root / "domain", token="domain", vocab_size=32)

            result = check_sparse_diff_tokenizer_compatibility(
                main_model_path=main,
                base_model_path=base,
                domain_model_path=domain,
                guardrails=load_config("tests/fixtures/configs/local.yaml").guardrails,
            )

        self.assertFalse(result.compatible)
        self.assertIn("main/base tokenizer.json mismatch", result.reasons)
        self.assertIn("main/domain tokenizer.json mismatch", result.reasons)
        self.assertIn("main/base vocab_size mismatch: base=64 domain=32", result.reasons)
        self.assertIn("main/domain vocab_size mismatch: base=64 domain=32", result.reasons)

    def test_sparse_diff_identity_check_cannot_be_disabled_by_soft_guardrails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            main = self._write_model(root / "main", token="main", vocab_size=32)
            base = self._write_model(root / "base", token="domain", vocab_size=32)
            domain = self._write_model(root / "domain", token="domain", vocab_size=32)
            guardrails = replace(
                load_config("tests/fixtures/configs/local.yaml").guardrails,
                require_same_tokenizer_json=False,
                require_same_vocab_json=False,
                require_same_merges_txt=False,
                require_same_vocab_size=False,
            )

            result = check_sparse_diff_tokenizer_compatibility(
                main_model_path=main,
                base_model_path=base,
                domain_model_path=domain,
                guardrails=guardrails,
            )

        self.assertFalse(result.compatible)
        self.assertIn("main/base tokenizer.json mismatch", result.reasons)

    @staticmethod
    def _write_model(path: Path, *, token: str, vocab_size: int) -> Path:
        path.mkdir()
        tokenizer = {
            "model": {"vocab": {token: 0}},
            "added_tokens": [],
        }
        (path / "tokenizer.json").write_text(
            json.dumps(tokenizer, sort_keys=True), encoding="utf-8"
        )
        (path / "vocab.json").write_text(
            json.dumps({token: 0}, sort_keys=True), encoding="utf-8"
        )
        (path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
        (path / "config.json").write_text(
            json.dumps({"vocab_size": vocab_size}), encoding="utf-8"
        )
        return path


if __name__ == "__main__":
    unittest.main()
