import unittest

from mm_infer.cli.phase3_vllm_tree_cost_probe import _tree_choices
from mm_infer.phase3_vllm_tree_position_patch import logical_position_offsets


class Phase3VllmTreePositionPatchTest(unittest.TestCase):
    def test_breadth_first_slots_reuse_depth_positions(self):
        self.assertEqual(
            logical_position_offsets(_tree_choices(4, 4)),
            [0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4],
        )


if __name__ == "__main__":
    unittest.main()
