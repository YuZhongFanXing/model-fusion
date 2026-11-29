from pathlib import Path
import tempfile
import unittest

from mm_infer.cli.phase3_independent_main_replay import _prompt_bytes
from mm_infer.phase3_validation import (
    AttachmentCommitter,
    AttachmentCorpusAssigner,
    validate_cross_tokenizer_boundaries,
    validate_tokenizer_boundaries,
)


class _PromptTokenizer:
    all_special_ids = [3]

    @staticmethod
    def convert_ids_to_tokens(token_id):
        return {1: "user", 2: "text", 3: "<eos>", 4: "<think>"}[token_id]


class _PromptCommitter:
    tokenizer = _PromptTokenizer()
    id_bytes = {1: b"user", 2: b"text", 3: b"<eos>", 4: b"<think>"}


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        del text, add_special_tokens
        return [1, 2]


class _FakeCommitter:
    tokenizer = _FakeTokenizer()
    id_bytes = {1: b"a", 2: b"b"}
    using_fast_core = False

    @staticmethod
    def pretoken_tail(history):
        del history
        return b""

    @staticmethod
    def first_token(pending, prefix=b""):
        del prefix
        if pending.startswith(b"a") and len(pending) >= 2:
            return 1
        if pending.startswith(b"b"):
            return 2
        return None

    @staticmethod
    def first_token_closed(pending, prefix=b""):
        del prefix
        return 1 if pending.startswith(b"a") else 2


class _StaticTokenizer:
    def __init__(self, token_ids):
        self._token_ids = token_ids

    def encode(self, text, add_special_tokens=False):
        del text, add_special_tokens
        return list(self._token_ids)


class _CrossCommitter:
    using_fast_core = False

    def __init__(self, token_ids, id_bytes, *, main=False):
        self.tokenizer = _StaticTokenizer(token_ids)
        self.id_bytes = id_bytes
        self._main = main

    @staticmethod
    def pretoken_tail(history):
        del history
        return b""

    def first_token(self, pending, prefix=b""):
        del prefix
        if not self._main:
            raise AssertionError("domain committer must not be queried")
        if pending.startswith(b"ab"):
            return 10
        if pending.startswith(b"c"):
            return 11
        return None

    def first_token_closed(self, pending, prefix=b""):
        del prefix
        return 10 if pending.startswith(b"a") else 11


class Phase3RealAdapterTest(unittest.TestCase):
    def test_prompt_bytes_exclude_registered_and_named_atomic_specials(self):
        self.assertEqual(_prompt_bytes(_PromptCommitter(), (1, 3, 2, 4)), b"usertext")

    def test_boundary_validator_tracks_wait_and_exact_commits(self):
        result = validate_tokenizer_boundaries(_FakeCommitter(), "ignored")

        self.assertEqual(result.boundaries, 2)
        self.assertEqual(result.stable_commits, 2)
        self.assertEqual(result.closed_only, 0)
        self.assertEqual(result.failures, ())
        self.assertEqual(result.calls, 3)
        self.assertEqual(result.mean_calls_per_boundary, 1.5)
        self.assertEqual(result.max_domain_tokens_waited, 2)

    def test_boundary_limit_keeps_later_tokens_as_lookahead(self):
        result = validate_tokenizer_boundaries(
            _FakeCommitter(), "ignored", max_boundaries=1
        )

        self.assertEqual(result.boundaries, 1)
        self.assertEqual(result.stable_commits, 1)
        self.assertEqual(result.closed_only, 0)
        self.assertEqual(result.calls, 2)

    def test_attachment_adapter_loads_a_standalone_script(self):
        source = """
import fastcommit

class _Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return [7]

class Committer:
    def __init__(self, tokenizer_path, fast=False):
        self.tok = _Tokenizer()
        self.id_bytes = {7: b'x'}
        self.core = object() if fast else None
        self.calls = 0

    def first_token(self, pending, prefix=b''):
        self.calls += 1
        return 7 if pending else None

    def first_token_closed(self, pending, prefix=b''):
        return 7

    def guess(self, pending, prefix=b''):
        return 7

    def pretoken_tail(self, history):
        return history[-1:]
"""
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "committer.py"
            script.write_text(source, encoding="utf-8")
            extension = Path(directory) / "fastcommit.py"
            extension.write_text("loaded = True\n", encoding="utf-8")

            adapter = AttachmentCommitter(script, "unused", fast=True)

        self.assertTrue(adapter.using_fast_core)
        self.assertEqual(adapter.first_token(b"x"), 7)
        self.assertEqual(adapter.first_token_closed(b"x"), 7)
        self.assertEqual(adapter.guess(b"x"), 7)
        self.assertEqual(adapter.pretoken_tail(b"yx"), b"x")

        adapter.first_token(b"x")
        adapter.first_token(b"x")
        self.assertEqual(adapter._implementation.calls, 1)

    def test_corpus_assigner_loads_index_once_and_delegates(self):
        source = """
class _Index:
    def size(self):
        return 12
    def index_bytes(self):
        return 34

class _FmGate:
    def open(self, module, path):
        return _Index()

fmgate = _FmGate()

def assign(index, committer, context, pending, **kwargs):
    return {7: 1.0}
"""
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "assigner.py"
            script.write_text(source, encoding="utf-8")
            index = Path(directory) / "sample.fm"
            index.write_bytes(b"index")
            committer = _FakeCommitter()

            adapter = AttachmentCorpusAssigner(script, index, committer)
            distribution = adapter.assign(b"context", b"pending")

        self.assertEqual(adapter.index_size, 12)
        self.assertEqual(adapter.index_bytes, 34)
        self.assertEqual(distribution, {7: 1.0})

    def test_cross_tokenizer_handles_main_boundary_inside_domain_token(self):
        domain = _CrossCommitter([1, 2], {1: b"a", 2: b"bc"})
        main = _CrossCommitter(
            [10, 11], {10: b"ab", 11: b"c"}, main=True
        )

        result = validate_cross_tokenizer_boundaries(domain, main, "ignored")

        self.assertEqual(result.boundaries, 2)
        self.assertEqual(result.failures, ())
        self.assertEqual(result.mean_domain_tokens_observed, 1.5)
        self.assertEqual(result.max_domain_tokens_observed, 2)
        self.assertEqual(result.main_committer_calls, 3)
        self.assertFalse(result.tokenizers_identical)

    def test_cross_tokenizer_rejects_different_canonical_bytes(self):
        domain = _CrossCommitter([1], {1: b"a"})
        main = _CrossCommitter([10], {10: b"b"}, main=True)

        with self.assertRaisesRegex(ValueError, "canonical byte stream"):
            validate_cross_tokenizer_boundaries(domain, main, "ignored")


if __name__ == "__main__":
    unittest.main()
