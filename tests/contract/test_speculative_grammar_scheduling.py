"""Pinned-wheel grammar masks require exact draft tokens, not capacities."""
from types import SimpleNamespace
import unittest

import torch
from vllm.v1.structured_output import StructuredOutputManager


class _SequentialGrammar:
    def __init__(self):
        self.position = 0

    def is_terminated(self):
        return False

    def fill_bitmask(self, mask, index):
        mask[index, 0] = 1 << (self.position + 1)

    def accept_tokens(self, request_id, tokens):
        if tokens != [self.position + 1]:
            return False
        self.position += 1
        return True

    def rollback(self, count):
        self.position -= count


class SpeculativeGrammarSchedulingTest(unittest.TestCase):
    def test_exact_drafts_constrain_every_position_but_placeholders_do_not(self):
        manager = object.__new__(StructuredOutputManager)
        manager.vllm_config = SimpleNamespace(
            speculative_config=SimpleNamespace(num_speculative_tokens=3),
        )
        manager._grammar_bitmask = torch.zeros((4, 1), dtype=torch.int32, device='cpu')
        manager._full_mask = -1
        manager.fill_bitmask_parallel_threshold = 128
        manager.should_fill_bitmask = lambda request: True
        grammar = _SequentialGrammar()
        requests = {'r': SimpleNamespace(structured_output_request=SimpleNamespace(grammar=grammar))}
        exact = manager.grammar_bitmask(requests, ['r'], {'r': [1, 2, 3]}).copy()
        self.assertEqual(exact[:, 0].tolist(), [2, 4, 8, 16])
        self.assertEqual(grammar.position, 0)
        placeholders = manager.grammar_bitmask(requests, ['r'], {'r': [-1, -1, -1]})
        self.assertEqual(placeholders[:, 0].tolist(), [2, -1, -1, -1])
        self.assertEqual(grammar.position, 0)
