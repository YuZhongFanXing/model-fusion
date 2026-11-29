"""Logical retained paths omit stale verification and rebase without copied KV."""
import unittest

from mm_infer.vllm_bridge.evolving_tree_kv import EvolvingTreeKV


class RetainedPrefixTest(unittest.TestCase):
    def test_columns_independent_but_omitted_paths_do_not_survive(self):
        state = EvolvingTreeKV()
        state.update_metadata(identity=(1, 4), paths=[(7, 8), (7, 9)], width=2,
                              tree_slots=range(5), include_root=True)
        self.assertEqual(state.nodes, {(), (0, 7), (0, 7, 8), (1, 7), (1, 7, 9)})
        state.update_metadata(identity=(2, 4), paths=[(3,)], width=2,
                              tree_slots=range(2), include_root=True)
        self.assertEqual(state.nodes, {(), (0, 3)})
        state.rebase(identity=(2, 4), tokens=(7,))
        self.assertFalse(state.nodes)

    def test_rebase_keeps_only_strict_descendants_in_original_columns(self):
        state = EvolvingTreeKV()
        state.update_metadata(identity=(1, 4), paths=[(7, 8, 9), (5, 6)], width=2,
                              tree_slots=range(6), include_root=True)
        state.rebase(identity=(2, 4), tokens=(7,))
        self.assertEqual(state.identity, (2, 5))
        self.assertEqual(state.nodes, {(0, 8), (0, 8, 9)})
        state.rebase(identity=(2, 5), tokens=(8,))
        self.assertEqual(state.nodes, {(0, 9)})
        state.rebase(identity=(3, 6), tokens=(9, 10))
        self.assertFalse(state.nodes)
        self.assertEqual(state.identity, (3, 8))

    def test_invalid_identity_is_atomic(self):
        state = EvolvingTreeKV()
        state.update_metadata(identity=(2, 4), paths=[(7,)], width=1,
                              tree_slots=(3, 4), include_root=True)
        for identity, tokens in (((1, 4), (7,)), ((2, 5), (7,)), ((2, 4), ())):
            with self.subTest(identity=identity, tokens=tokens):
                with self.assertRaises(RuntimeError):
                    state.rebase(identity=identity, tokens=tokens)
                self.assertEqual(state.identity, (2, 4))
                self.assertEqual(state.nodes, {(), (0, 7)})


if __name__ == "__main__":
    unittest.main()
