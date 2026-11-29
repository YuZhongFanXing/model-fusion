import dataclasses
import unittest

from mm_infer.protocol.compact_tree_layout import CompactTreeLayout, build_compact_tree


class CompactTreeLayoutTests(unittest.TestCase):
    def test_ragged_columns(self):
        layout = build_compact_tree([(5, 6), (), (5, 7)], width=3, depth=4)
        self.assertEqual(layout.token_ids, (5, 6, 5, 7))
        self.assertEqual(layout.choices, ((0,), (0, 0), (2,), (2, 0)))
        self.assertEqual(layout.parent_rows, (0, 1, 0, 3))
        self.assertEqual(layout.depths, (1, 2, 1, 2))
        self.assertEqual(layout.column_rows, ((1, 2), (), (3, 4)))
        self.assertEqual(layout.terminal_rows, (2, 0, 4))
        self.assertEqual(layout.lengths, (2, 0, 2))
        self.assertEqual(layout.node_count, 4)
        self.assertEqual(layout.position_offsets, (0, 1, 2, 1, 2))

    def test_missing_columns_allocate_no_nodes(self):
        layout = build_compact_tree([[0]], width=4, depth=4)
        self.assertEqual(layout.paths, ((0,), (), (), ()))
        self.assertEqual(layout.token_ids, (0,))
        self.assertEqual(layout.terminal_rows, (1, 0, 0, 0))
        self.assertEqual(layout.column_rows, ((1,), (), (), ()))

    def test_root_only(self):
        for paths in ([], [()], [(), (), (), ()]):
            with self.subTest(paths=paths):
                layout = build_compact_tree(paths, width=4, depth=4)
                self.assertEqual(layout.node_count, 0)
                self.assertEqual(layout.token_ids, ())
                self.assertEqual(layout.choices, ())
                self.assertEqual(layout.parent_rows, ())
                self.assertEqual(layout.depths, ())
                self.assertEqual(layout.column_rows, ((),) * 4)
                self.assertEqual(layout.terminal_rows, (0,) * 4)
                self.assertEqual(layout.position_offsets, (0,))
                layout.validate_against(token_ids=[], choices=[], parent_rows=[])

    def test_full_capacity(self):
        paths = tuple(tuple(10 * column + level for level in range(4))
                      for column in range(4))
        layout = build_compact_tree(paths, width=4, depth=4)
        self.assertEqual(layout.node_count, 16)
        self.assertEqual(layout.token_ids, tuple(token for path in paths
                                                 for token in path))
        self.assertEqual(layout.terminal_rows, (4, 8, 12, 16))
        self.assertEqual(layout.parent_rows, (0, 1, 2, 3, 0, 5, 6, 7,
                                              0, 9, 10, 11, 0, 13, 14, 15))

    def test_duplicate_paths_remain_independent(self):
        layout = build_compact_tree([(5, 6), (5, 6)], width=2, depth=2)
        self.assertEqual(layout.token_ids, (5, 6, 5, 6))
        self.assertEqual(layout.column_rows, ((1, 2), (3, 4)))
        self.assertEqual(layout.parent_rows, (0, 1, 0, 3))
        self.assertEqual(len(set(layout.choices)), 4)

    def test_shared_prefixes_preserve_first_column_alignment(self):
        layout = build_compact_tree([(5, 6, 8), (5, 6, 9), (5, 7),
                                     (5, 6, 8), (), (10,)], width=6,
                                    depth=3, shared_prefixes=True)
        self.assertEqual(layout.token_ids, (5, 6, 8, 9, 7, 10))
        self.assertEqual(layout.parent_rows, (0, 1, 2, 2, 1, 0))
        self.assertEqual(layout.depths, (1, 2, 3, 3, 2, 1))
        self.assertEqual(layout.column_rows,
                         ((1, 2, 3), (1, 2, 4), (1, 5), (1, 2, 3), (), (6,)))
        self.assertEqual(layout.terminal_rows, (3, 4, 5, 3, 0, 6))
        self.assertEqual(layout.position_offsets, (0, 1, 2, 3, 3, 2, 1))
        layout.validate_against(token_ids=list(layout.token_ids),
                                parent_rows=list(layout.parent_rows),
                                column_rows=[list(rows) for rows in layout.column_rows])
        with self.assertRaisesRegex(ValueError, "column_rows differs"):
            layout.validate_against(token_ids=layout.token_ids,
                                    column_rows=[(1, 2, 3), (1, 2, 3)]
                                                + list(layout.column_rows[2:]))
        self.assertEqual(layout.node_count, 6)

    def test_shared_prefix_path_can_be_terminal_and_ancestor(self):
        layout = build_compact_tree([(5, 6), (5,), (5, 7), (5, 6)],
                                    width=4, depth=2, shared_prefixes=True)
        self.assertEqual(layout.token_ids, (5, 6, 7))
        self.assertEqual(layout.parent_rows, (0, 1, 1))
        self.assertEqual(layout.terminal_rows, (2, 1, 3, 2))

    def test_inputs_are_snapshotted(self):
        paths = [[5], []]
        layout = build_compact_tree(paths, width=2, depth=2)
        paths[0].append(9)
        paths.append([7])
        self.assertEqual(layout.paths, ((5,), ()))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            layout.token_ids = (9,)

    def test_reject_invalid_capacity(self):
        for width, depth in ((0, 1), (-1, 1), (1, 0), (1, -1),
                             (True, 1), (1, False), (1.5, 1), (1, "2")):
            with self.subTest(width=width, depth=depth), self.assertRaises(ValueError):
                build_compact_tree([], width=width, depth=depth)

    def test_reject_paths_exceeding_capacity_without_truncation(self):
        for paths in ([[1], [2], [3]], [[1, 2, 3]], [(), (), ()]):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                build_compact_tree(paths, width=2, depth=2)

    def test_capacity_is_checked_before_token_traversal(self):
        class UnreadableList(list):
            def __iter__(self):
                raise AssertionError("oversized input was traversed")

        with self.assertRaisesRegex(ValueError, "path count"):
            build_compact_tree(UnreadableList([[], [], []]), width=2, depth=2)
        with self.assertRaisesRegex(ValueError, "path length"):
            build_compact_tree([UnreadableList([1, 2, 3])], width=2, depth=2)

    def test_reject_malformed_tokens_and_containers(self):
        for paths in ([[True]], [[False]], [[-1]], [[1.0]], [["1"]],
                      [[None]], "12", ["12"], None, {0: [1]}):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                build_compact_tree(paths, width=2, depth=2)

    def test_constructor_uses_same_validation(self):
        with self.assertRaises(ValueError):
            CompactTreeLayout(width=1, depth=1, paths=((False,),))

    def test_reject_non_list_tuple_sequences(self):
        for paths in (range(2), [range(2)], ((i for i in (1, 2)),)):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                build_compact_tree(paths, width=2, depth=2)
        layout = build_compact_tree([(1,)], width=1, depth=1)
        with self.assertRaises(ValueError):
            layout.validate_against(token_ids=range(1))

    def test_validate_matching_lists(self):
        layout = build_compact_tree([(5, 6), (), (5, 7)], width=3, depth=4)
        layout.validate_against(token_ids=[5, 6, 5, 7],
                                choices=[[0], [0, 0], [2], [2, 0]],
                                parent_rows=[0, 1, 0, 3], depths=[1, 2, 1, 2],
                                column_rows=[[1, 2], [], [3, 4]],
                                terminal_rows=[2, 0, 4])

    def test_validate_rejects_bad_tokens(self):
        layout = build_compact_tree([(5, 6)], width=2, depth=2)
        for tokens in (None, [5], [5, 6, 0], [6, 5], [5, True], [5, 6.0]):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                layout.validate_against(token_ids=tokens)

    def test_validate_rejects_bad_topology(self):
        layout = build_compact_tree([(5, 6), (7,)], width=2, depth=2)
        bad = {
            "choices": [((0,), (1,), (1, 0)), ((0,), (0,), (0, 0)),
                        ((1,), (0,), (0, 0)), ((0,), (0, 0), (1, True))],
            "parent_rows": [(0, 0, 2), (0, 1, 3), (0, 1, -1), (False, 1, 0)],
            "depths": [(1, 1, 1), (1, 1, 2), (1, 2, 1.0)],
            "column_rows": [((1, 3), (2,)), ((1, 2), ()), ((1, 2), (3,), ())],
            "terminal_rows": [(3, 0), (2,), (2, 2.0)],
        }
        for name, cases in bad.items():
            for value in cases:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    layout.validate_against(token_ids=layout.token_ids, **{name: value})

    def test_all_small_ragged_shapes_have_consistent_indices(self):
        import itertools
        for lengths in itertools.product(range(4), repeat=3):
            paths = tuple(tuple(10 * c + level for level in range(length))
                          for c, length in enumerate(lengths))
            layout = build_compact_tree(paths, width=3, depth=3)
            with self.subTest(lengths=lengths):
                self.assertEqual(layout.node_count, sum(lengths))
                self.assertEqual(layout.lengths, lengths)
                visited = []
                next_row = 1
                for path, rows, terminal in zip(paths, layout.column_rows,
                                                 layout.terminal_rows):
                    self.assertEqual(rows, tuple(range(next_row, next_row + len(path))))
                    next_row += len(path)
                    self.assertEqual(tuple(layout.token_ids[r - 1] for r in rows), path)
                    self.assertEqual(terminal, rows[-1] if rows else 0)
                    for depth, row in enumerate(rows, 1):
                        self.assertEqual(layout.depths[row - 1], depth)
                        self.assertEqual(layout.parent_rows[row - 1],
                                         rows[depth - 2] if depth > 1 else 0)
                        self.assertLess(layout.parent_rows[row - 1], row)
                    visited.extend(rows)
                self.assertEqual(sorted(visited), list(range(1, sum(lengths) + 1)))

    def test_root_logit_offset_for_extended_trunk(self):
        layout = build_compact_tree([(5, 6), (), (5, 7)], width=3, depth=3)
        for trunk in (1, 2, 7):
            with self.subTest(trunk=trunk):
                physical_rows = tuple(trunk - 1 + row
                                      for row in range(layout.node_count + 1))
                self.assertEqual(physical_rows[0], trunk - 1)
                self.assertEqual(physical_rows[-1], trunk + layout.node_count - 1)
                self.assertEqual(
                    tuple(physical_rows[parent] for parent in layout.parent_rows),
                    (trunk - 1, trunk, trunk - 1, trunk + 2))
                self.assertEqual(
                    tuple(physical_rows[row] for row in layout.terminal_rows),
                    (trunk + 1, trunk - 1, trunk + 3))
                self.assertEqual(trunk + layout.node_count, trunk + 4)

    def test_variable_width_option_is_opt_in(self):
        # Default off: padded to fixed width (unchanged behaviour).
        padded = build_compact_tree([(7, 8), (9,)], width=4, depth=2)
        self.assertEqual(padded.width, 4)
        self.assertEqual(padded.terminal_rows[-1], 0)  # padded empty column -> root sentinel
        # Opt-in: rectangle is exactly the real beams, no empty columns, no row-0.
        var = build_compact_tree([(7, 8), (9,)], width=4, depth=2, variable_width=True)
        self.assertEqual(var.width, 2)
        self.assertEqual(var.node_count, padded.node_count)
        self.assertNotIn(0, var.terminal_rows)
        # A trunk-only forward is the empty path list.
        self.assertEqual(build_compact_tree([], width=4, depth=2, variable_width=True).node_count, 0)
        # Depth-0 beams are dropped, not made into empty columns (no row-0 forced).
        mixed = build_compact_tree([(7,), ()], width=4, depth=2, variable_width=True)
        self.assertEqual(mixed.width, 1)
        self.assertEqual(mixed.node_count, 1)
        self.assertNotIn(0, mixed.terminal_rows)
        self.assertEqual(build_compact_tree([(), ()], width=4, depth=2, variable_width=True).node_count, 0)


if __name__ == "__main__":
    unittest.main()
