from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
ASSIGNER = ROOT / "tokenizer_assets/phase3_scripts/revfm/assigner.py"


def _load_assigner():
    previous = sys.modules.get("fmgate")
    sys.modules["fmgate"] = types.ModuleType("fmgate")
    try:
        spec = importlib.util.spec_from_file_location("phase3_test_assigner", ASSIGNER)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module
    finally:
        if previous is None:
            sys.modules.pop("fmgate", None)
        else:
            sys.modules["fmgate"] = previous


class _EodIndex:
    def rollout_segment(self, *args):
        return b"", 0, True, 1

    def next_byte(self, *args):
        return 0, 12, {ord("a"): 9, ord("b"): 3, 0xFF: 7, 0x01: 5}


class _Committer:
    @staticmethod
    def pretoken_tail(context):
        return context

    @staticmethod
    def first_token(pending, prefix=b""):
        return None

    @staticmethod
    def first_token_closed(pending, prefix=b""):
        return {b"a": 10, b"b": 20}.get(pending)

    @staticmethod
    def guess(pending, prefix=b""):
        return None


class AssignerContractTests(unittest.TestCase):
    def test_empty_pending_eod_returns_normalized_global_fallback(self):
        assigner = _load_assigner()
        result = assigner.assign(_EodIndex(), _Committer(), b"ctx", b"")
        self.assertEqual(result, {10: 0.75, 20: 0.25})
        self.assertAlmostEqual(sum(result.values()), 1.0)

    def test_seeded_rollout_is_repeatable_and_interleaving_independent(self):
        assigner = _load_assigner()

        class SeededIndex:
            def __init__(self):
                self.calls = []

            def rollout_segment(self, ctx, min_count, max_ctx, hint, seed,
                                step0, max_bytes, check_every):
                self.calls.append((seed, step0, hint))
                return (b"a" if seed % 3 == 0 else b"b"), 0, True, 1

        index = SeededIndex()
        cm = _Committer()
        first = assigner.assign(index, cm, b"ctx", b"", n_samples=4, seed=0)
        self.assertEqual(index.calls, [(i, 0, 0) for i in range(4)])
        different = assigner.assign(index, cm, b"other", b"", n_samples=4, seed=1)
        repeated = assigner.assign(index, cm, b"ctx", b"", n_samples=4, seed=0)
        self.assertEqual(first, repeated)
        self.assertNotEqual(first, different)
        self.assertEqual(first, {10: .5, 20: .5})
        self.assertEqual(index.calls[-4:], [(i, 0, 0) for i in range(4)])

    def test_global_fallback_is_deterministic(self):
        assigner = _load_assigner()
        first = assigner.assign(_EodIndex(), _Committer(), b"ctx", b"")
        second = assigner.assign(_EodIndex(), _Committer(), b"ctx", b"")
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
