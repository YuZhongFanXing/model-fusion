"""Causal M-RoPE steps must not be mistaken for external-tree verification."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from mm_infer.vllm_bridge.external_tree_state import apply_tree_positions


class HybridTreePositionGuardTests(unittest.TestCase):
    def test_causal_hybrid_step_preserves_native_positions(self):
        runner = SimpleNamespace(uses_mrope=True, uses_xdrope_dim=0)
        for gate in (None, SimpleNamespace(active=False),
                     SimpleNamespace(active=True, external_tree=True, tree_descriptors={})):
            with self.subTest(gate=gate), patch(
                'mm_infer.vllm_bridge.resident_logits_hook._ensure_direct_gate',
                return_value=gate,
            ):
                apply_tree_positions(runner, object())

    def test_active_hybrid_tree_still_fails_closed(self):
        gate = SimpleNamespace(active=True, external_tree=True,
                               tree_descriptors={'r': {}})
        for runner in (SimpleNamespace(uses_mrope=True, uses_xdrope_dim=0),
                       SimpleNamespace(uses_mrope=False, uses_xdrope_dim=4)):
            with self.subTest(runner=runner), patch(
                'mm_infer.vllm_bridge.resident_logits_hook._ensure_direct_gate',
                return_value=gate,
            ), self.assertRaisesRegex(RuntimeError, 'ordinary RoPE'):
                apply_tree_positions(runner, object())
