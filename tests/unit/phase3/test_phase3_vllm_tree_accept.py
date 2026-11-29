import unittest

import torch

from mm_infer.cli.phase3_vllm_tree_cost_probe import _tree_choices
from mm_infer.phase3_vllm_tree_accept import (
    build_accept_plan,
    copy_physical_kv_rows_,
    remap_flat_kv_cache_,
    tree_attention_kv_slot_views,
)


class Phase3VllmTreeAcceptTest(unittest.TestCase):
    def setUp(self):
        self.choices = _tree_choices(4, 4)

    def test_zero_accept_moves_nothing(self):
        plan = build_accept_plan(
            self.choices, width=4, depth=4, column=3, count=0
        )
        cache = torch.arange(20)
        before = cache.clone()
        remap_flat_kv_cache_([cache], tree_slots=list(range(2, 19)), plan=plan)
        self.assertTrue(torch.equal(cache, before))

    def test_first_token_from_nonfirst_column(self):
        plan = build_accept_plan(
            self.choices, width=4, depth=4, column=2, count=1
        )
        self.assertEqual(plan.source_offsets, (3,))
        self.assertEqual(plan.destination_offsets, (1,))

    def test_multiple_tokens_from_nonfirst_column_preserve_source_values(self):
        plan = build_accept_plan(
            self.choices, width=4, depth=4, column=1, count=4
        )
        self.assertEqual(plan.source_offsets, (2, 6, 10, 14))
        cache = torch.arange(64).reshape(32, 2)
        tree_slots = [3, 4, 17, 18, 19, 8, 21, 22, 23, 12, 25, 26, 27, 16, 29, 30, 31]
        expected = cache[[17, 21, 25, 29]].clone()
        remap_flat_kv_cache_([cache], tree_slots=tree_slots, plan=plan)
        self.assertTrue(torch.equal(cache[[4, 17, 18, 19]], expected))

    def test_rejects_noncanonical_layout(self):
        choices = list(self.choices)
        choices[0], choices[1] = choices[1], choices[0]
        with self.assertRaisesRegex(ValueError, "breadth-first"):
            build_accept_plan(choices, width=4, depth=4, column=0, count=1)

    def test_rejects_out_of_range_acceptance(self):
        with self.assertRaisesRegex(ValueError, "depth"):
            build_accept_plan(
                self.choices, width=4, depth=4, column=0, count=5
            )

    def test_tree_attention_cache_views_flatten_blocks_into_slots(self):
        cache = torch.arange(2 * 3 * 4 * 2 * 2).reshape(2, 3, 4, 2, 2)
        views = tree_attention_kv_slot_views([cache])
        self.assertEqual([tuple(view.shape) for view in views], [(12, 2, 2)] * 2)
        views[0][5].fill_(-1)
        self.assertTrue(torch.equal(cache[0, 1, 1], torch.full((2, 2), -1)))

    def test_physical_copy_gathers_overlap_before_writes(self):
        cache = torch.arange(2 * 2 * 4, dtype=torch.float32).reshape(2, 2, 4, 1, 1)
        before = cache.clone()
        copied = copy_physical_kv_rows_([cache], source_slots=(4, 5),
            destination_slots=(5, 6), owned_blocks=(0, 1), block_size=4)
        self.assertEqual(copied, 2 * 2 * 4)
        self.assertTrue(torch.equal(cache.flatten(1, 2)[:, 5:7],
                                    before.flatten(1, 2)[:, 4:6]))

    def test_physical_copy_validates_all_views_before_mutation(self):
        good = torch.arange(2 * 2 * 4, dtype=torch.float32).reshape(2, 2, 4, 1, 1)
        bad = torch.zeros((2, 1, 4, 1, 1))
        before = good.clone()
        with self.assertRaisesRegex(ValueError, 'outside a KV layer'):
            copy_physical_kv_rows_([good, bad], source_slots=(4,),
                destination_slots=(1,), owned_blocks=(0, 1), block_size=4)
        self.assertTrue(torch.equal(good, before))
        with self.assertRaisesRegex(RuntimeError, 'unowned'):
            copy_physical_kv_rows_([good], source_slots=(4,),
                destination_slots=(1,), owned_blocks=(0,), block_size=4)

    def test_tree_attention_cache_views_reject_wrong_backend_layout(self):
        with self.assertRaisesRegex(ValueError, "TREE_ATTN"):
            tree_attention_kv_slot_views([torch.zeros(2, 8, 4)])


if __name__ == "__main__":
    unittest.main()
