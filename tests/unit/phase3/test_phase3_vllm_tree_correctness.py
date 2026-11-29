import unittest

import torch

from mm_infer.cli.phase3_vllm_tree_cost_probe import _tree_choices
from mm_infer.protocol.compact_tree_layout import build_compact_tree
from vllm.v1.attention.backends.tree_attn import (
    _get_depth_counts,
    _prepare_tree_attn_bias,
)


def _attention(query, key, value, bias):
    weights = torch.softmax(query @ key.T + bias, dim=-1)
    return weights @ value


class Phase3VllmTreeCorrectnessTest(unittest.TestCase):
    def setUp(self):
        self.width = 4
        self.depth = 4
        self.choices = _tree_choices(self.width, self.depth)
        self.bias = _prepare_tree_attn_bias(
            self.choices,
            _get_depth_counts(self.choices),
            dtype=torch.float64,
            device=torch.device("cpu"),
        )

    def test_each_slot_sees_only_root_self_and_same_column_ancestors(self):
        for slot, choice in enumerate(self.choices, start=1):
            expected = {0, slot}
            expected.update(
                self.choices.index(choice[:ancestor_depth]) + 1
                for ancestor_depth in range(1, len(choice))
            )
            visible = set(torch.isfinite(self.bias[slot]).nonzero().flatten().tolist())
            self.assertEqual(visible, expected)

    def test_other_columns_cannot_change_selected_column_attention(self):
        generator = torch.Generator().manual_seed(20260901)
        tree_length = 1 + len(self.choices)
        query = torch.randn(tree_length, 8, generator=generator, dtype=torch.float64)
        key = torch.randn(tree_length, 8, generator=generator, dtype=torch.float64)
        value = torch.randn(tree_length, 8, generator=generator, dtype=torch.float64)
        reference = _attention(query, key, value, self.bias)

        selected_column = 2
        selected_slots = [
            index + 1
            for index, choice in enumerate(self.choices)
            if choice[0] == selected_column
        ]
        other_slots = [
            index + 1
            for index, choice in enumerate(self.choices)
            if choice[0] != selected_column
        ]
        changed_key = key.clone()
        changed_value = value.clone()
        changed_key[other_slots] = torch.randn(
            len(other_slots), 8, generator=generator, dtype=torch.float64
        ) * 1000
        changed_value[other_slots] = torch.randn(
            len(other_slots), 8, generator=generator, dtype=torch.float64
        ) * 1000
        perturbed = _attention(query, changed_key, changed_value, self.bias)
        torch.testing.assert_close(
            perturbed[selected_slots], reference[selected_slots], rtol=0, atol=0
        )

    def test_each_column_matches_standalone_causal_attention(self):
        generator = torch.Generator().manual_seed(20260901)
        tree_length = 1 + len(self.choices)
        query = torch.randn(tree_length, 8, generator=generator, dtype=torch.float64)
        key = torch.randn(tree_length, 8, generator=generator, dtype=torch.float64)
        value = torch.randn(tree_length, 8, generator=generator, dtype=torch.float64)
        tree_output = _attention(query, key, value, self.bias)

        for column in range(self.width):
            slots = [0] + [
                index + 1
                for index, choice in enumerate(self.choices)
                if choice[0] == column
            ]
            standalone_bias = torch.full(
                (len(slots), len(slots)),
                -torch.inf,
                dtype=torch.float64,
            ).triu(diagonal=1)
            standalone = _attention(
                query[slots], key[slots], value[slots], standalone_bias
            )
            torch.testing.assert_close(
                tree_output[slots], standalone, rtol=1e-14, atol=1e-14
            )

    def test_shared_prefix_rows_match_standalone_causal_attention(self):
        paths = ((5, 6, 8), (5, 6, 9), (5, 7), (5, 6, 8))
        layout = build_compact_tree(paths, width=4, depth=3, shared_prefixes=True)
        self.assertEqual(layout.node_count, 5)
        size = 1 + layout.node_count
        bias = torch.full((size, size), -torch.inf, dtype=torch.float64)
        bias[0, 0] = 0
        for row, parent in enumerate(layout.parent_rows, start=1):
            bias[row, 0] = bias[row, row] = 0
            while parent:
                bias[row, parent] = 0
                parent = layout.parent_rows[parent - 1]

        generator = torch.Generator().manual_seed(20261016)
        query = torch.randn(size, 8, generator=generator, dtype=torch.float64)
        key = torch.randn(size, 8, generator=generator, dtype=torch.float64)
        value = torch.randn(size, 8, generator=generator, dtype=torch.float64)
        shared = _attention(query, key, value, bias)
        for path, rows in zip(paths, layout.column_rows):
            slots = (0,) + rows
            standalone_bias = torch.full(
                (len(slots), len(slots)), -torch.inf, dtype=torch.float64
            ).triu(diagonal=1)
            standalone = _attention(query[list(slots)], key[list(slots)],
                                    value[list(slots)], standalone_bias)
            torch.testing.assert_close(shared[list(slots)], standalone,
                                       rtol=1e-14, atol=1e-14)
        self.assertEqual(layout.terminal_rows[0], layout.terminal_rows[3])
        self.assertFalse(torch.isfinite(bias[4, 3]))
        self.assertFalse(torch.isfinite(bias[3, 4]))


if __name__ == "__main__":
    unittest.main()
