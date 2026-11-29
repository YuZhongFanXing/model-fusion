"""Canonical-state isolation for native hybrid tree recurrence."""
import unittest
from types import SimpleNamespace as NS

import torch

from mm_infer.vllm_bridge.qwen35_gdn_tree import (
    commit_replay, evaluate_rows, tree_row_parents,
)


class Qwen35GdnTreeTest(unittest.TestCase):
    def test_siblings_and_descendants_match_independent_recurrence(self):
        initial = (torch.tensor([2.]), torch.tensor([7.]))
        inputs = [3., 5., 11., 13., 17.]
        parents = (-1, 0, 1, 0, 3)

        def step(row, state):
            state[0].mul_(2).add_(inputs[row])
            state[1].mul_(state[0]).add_(inputs[row])
            return state[1].clone()

        actual = evaluate_rows(parents, initial, step)
        for row in range(len(parents)):
            path, node = [], row
            while node >= 0:
                path.append(node)
                node = parents[node]
            state = tuple(t.clone() for t in initial)
            for ancestor in reversed(path):
                expected = step(ancestor, state)
            torch.testing.assert_close(actual[row], expected)
        torch.testing.assert_close(initial[0], torch.tensor([2.]))
        torch.testing.assert_close(initial[1], torch.tensor([7.]))

    def test_invalid_parent_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_rows((0,), (torch.zeros(1),), lambda *_: None)

    def test_shared_tree_has_branch_depth_not_physical_row_position(self):
        descriptor = dict(paths=[[3, 4], [3, 5], [6]], width=3, depth=2,
                          shared_prefixes=True, prefix_length=10, computed_length=8)
        tree, parents = tree_row_parents(descriptor)
        self.assertEqual(parents[:2], (-1, 0))
        self.assertEqual(parents[2:], tuple(1 + parent for parent in tree.parent_rows))
        self.assertEqual(len(parents), 2 + tree.node_count)

    def test_commit_appends_tokens_without_promoting_speculative_cache(self):
        request = NS(num_tokens=4, num_computed_tokens=3, spec_token_ids=[9])
        accepted = []
        request.append_output_token_ids = lambda tokens: accepted.extend(tokens)
        cached = NS(num_tokens=4, output_token_ids=[], num_computed_tokens=3,
                    prev_num_draft_len=2)
        batch = NS(vocab_size=32, req_id_to_index={})
        runner = NS(requests={'r': cached}, input_batch=batch, max_model_len=16,
                    _mm_hybrid_tree_identities={'r': (7, 4)})
        core = NS(requests={'r': request})
        engine_core = NS(scheduler=core, model_executor=NS(
            driver_worker=NS(worker=NS(model_runner=runner))))
        engine = NS(engine_core=NS(engine_core=engine_core))
        self.assertEqual(commit_replay(engine, 'r', 7, 4, [5, 6]), 3)
        self.assertEqual(accepted, [5, 6])
        self.assertEqual(cached.output_token_ids, [5, 6])
        self.assertEqual(request.num_computed_tokens, 3)
        self.assertEqual(runner._external_tree_commit_diagnostics['r']['copied_rows'], 0)
        with self.assertRaises(RuntimeError):
            commit_replay(engine, 'r', 8, 4, [5])


if __name__ == '__main__':
    unittest.main()
