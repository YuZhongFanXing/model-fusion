"""Sparse verification owns only current logical column-qualified identities."""
import unittest
from unittest.mock import patch

from mm_infer.vllm_bridge.evolving_tree_kv import EvolvingTreeKV


class SparseSurvivorTest(unittest.TestCase):
    def test_ragged_update_drops_omitted_columns_before_rebase(self):
        state = EvolvingTreeKV()
        state.update_metadata(identity=(1, 8), paths=[(11, 12, 13), (21,)],
                              width=3, tree_slots=range(5), include_root=True)
        state.update_metadata(identity=(2, 8), paths=[(), (21, 22)], width=3,
                              tree_slots=range(3), include_root=True)
        self.assertEqual(state.nodes, {(), (1, 21), (1, 21, 22)})
        state.rebase(identity=(2, 8), tokens=(11, 12))
        self.assertFalse(state.nodes)

    def test_no_tensor_gather_or_copy_in_metadata_transition(self):
        import torch
        state = EvolvingTreeKV()
        with (patch.object(torch.Tensor, 'index_select', side_effect=AssertionError('gather')),
              patch.object(torch.Tensor, 'copy_', side_effect=AssertionError('copy'))):
            state.update_metadata(identity=(1, 4), paths=[(1, 2)], width=1,
                                  tree_slots=(7, 8, 9), include_root=True)
            state.rebase(identity=(2, 4), tokens=(1,))
        self.assertEqual(state.nodes, {(0, 2)})


if __name__ == "__main__":
    unittest.main()
