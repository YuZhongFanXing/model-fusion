"""Compact tree identity, mask, positions, and no-copy native commit contracts."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from mm_infer.protocol.compact_tree_layout import build_compact_tree
from mm_infer.vllm_bridge.evolving_tree_kv import EvolvingTreeKV
from mm_infer.vllm_bridge.external_tree_state import (
    apply_tree_positions, commit_diagnostics, commit_retained_tree,
    invalidate_tree_kv, prepare_tree_attention, retire_tree_step,
)


class TreeStateTest(unittest.TestCase):
    def test_logical_omission_invalidates_old_paths_without_kv_copy(self):
        cache = torch.arange(16).reshape(16, 1)
        before = cache.clone()
        state = EvolvingTreeKV()
        state.update_metadata(identity=(1, 4), paths=[(5, 6), (7, 8)], width=2,
                              tree_slots=range(5), include_root=True)
        state.update_metadata(identity=(2, 4), paths=[(9, 10)], width=2,
                              tree_slots=range(3), include_root=True)
        self.assertEqual(state.nodes, {(), (0, 9), (0, 9, 10)})
        state.rebase(identity=(2, 4), tokens=(7,))
        self.assertFalse(state.nodes)
        self.assertTrue(torch.equal(cache, before))
        state.clear()
        self.assertIsNone(state.identity)
        self.assertFalse(state.nodes)

    def test_real_node_slot_count_and_token_guards_are_atomic(self):
        state = EvolvingTreeKV()
        state.update_metadata(identity=(1, 4), paths=[(5,)], width=1,
                              tree_slots=(3, 4), include_root=True)
        for kwargs in ({'paths': [(5, 6)], 'width': 1, 'tree_slots': [3, 4]},
                       {'paths': [(True,)], 'width': 1, 'tree_slots': [3, 4]},
                       {'paths': [(5,), (6,)], 'width': 1, 'tree_slots': [3, 4, 5]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                state.update_metadata(identity=(2, 4), include_root=True, **kwargs)
            self.assertEqual(state.identity, (1, 4))
            self.assertEqual(state.nodes, {(), (0, 5)})

    def test_compact_ragged_layout_has_independent_columns(self):
        layout = build_compact_tree([(5, 6), (), (5, 7)], width=3, depth=2)
        self.assertEqual(layout.paths, ((5, 6), (), (5, 7)))
        self.assertEqual(layout.token_ids, (5, 6, 5, 7))
        self.assertEqual(layout.parent_rows, (0, 1, 0, 3))
        self.assertEqual(layout.terminal_rows, (2, 0, 4))
        self.assertEqual(layout.position_offsets, (0, 1, 2, 1, 2))
        layout.validate_against(token_ids=[5, 6, 5, 7], terminal_rows=[2, 0, 4])
        with self.assertRaisesRegex(ValueError, 'token_ids differs'):
            layout.validate_against(token_ids=[5, 0, 6, 7])
        self.assertEqual(build_compact_tree([], width=2, depth=2).terminal_rows, (0, 0))

    def test_extended_trunk_mask_and_positions_use_real_rows(self):
        from mm_infer.vllm_bridge import resident_logits_hook

        class TreeAttentionMetadataBuilder:
            def __init__(self):
                self.tree_attn_bias = torch.zeros((5, 5))
                self.reorder_batch_threshold = 5
            def get_metadata_builder(self, index):
                return self

        builder = TreeAttentionMetadataBuilder()
        descriptor = {'determination': 1, 'prefix_length': 5, 'computed_length': 3,
                      'width': 2, 'depth': 2, 'paths': [[5, 6], [7]]}
        gate = SimpleNamespace(step_enabled=True, active=True, external_tree=True,
            tree_descriptors={'r': descriptor}, _await_arm=lambda: None)
        runner = SimpleNamespace(max_num_tokens=32, device=torch.device('cpu'),
            speculative_config=SimpleNamespace(speculative_token_tree=
                '[(0,), (1,), (0, 0), (1, 0)]'),
            reorder_batch_threshold=5, attn_groups=[[builder]],
            input_batch=SimpleNamespace(req_ids=['r'], num_computed_tokens_cpu=[3]),
            positions=torch.arange(3, 8), uses_mrope=False, uses_xdrope_dim=0)
        output = SimpleNamespace(num_scheduled_tokens={'r': 5},
            scheduled_spec_decode_tokens={'r': [5, 6, 7]},
            scheduled_cached_reqs=SimpleNamespace(req_ids=['r'], num_computed_tokens=[3]),
            scheduled_new_reqs=[])
        with patch.object(resident_logits_hook, '_ensure_direct_gate', return_value=gate):
            prepare_tree_attention(runner, output)
            mask = builder.tree_attn_bias
            self.assertEqual(mask.shape, (32, 32))
            self.assertTrue(torch.isfinite(mask[1, :2]).all())
            self.assertTrue(torch.isfinite(mask[3, [0, 1, 3]]).all())
            self.assertFalse(torch.isfinite(mask[2, 3]))
            self.assertFalse(torch.isfinite(mask[3, 4]))
            apply_tree_positions(runner, output)
            self.assertEqual(runner.positions.tolist(), [3, 4, 5, 6, 5])
            output.scheduled_cached_reqs.num_computed_tokens = [2]
            with self.assertRaisesRegex(RuntimeError, 'scheduled topology differs'):
                prepare_tree_attention(runner, output)
            gate.step_enabled = False
            prepare_tree_attention(runner, output)
            self.assertIs(builder.tree_attn_bias, runner._external_tree_original[0])

    def test_shared_prefix_mask_positions_and_descriptor_rejection(self):
        from mm_infer.vllm_bridge import resident_logits_hook

        class TreeAttentionMetadataBuilder:
            def __init__(self):
                self.tree_attn_bias = torch.zeros((6, 6))
                self.reorder_batch_threshold = 6
            def get_metadata_builder(self, index):
                return self

        builder = TreeAttentionMetadataBuilder()
        layout = build_compact_tree([(5, 6), (5, 7), (5, 6)], width=3,
                                    depth=2, shared_prefixes=True)
        descriptor = {'determination': 1, 'prefix_length': 5, 'computed_length': 3,
                      'width': 3, 'depth': 2, 'shared_prefixes': True,
                      'paths': [[5, 6], [5, 7], [5, 6]],
                      'token_ids': list(layout.token_ids),
                      'parent_rows': list(layout.parent_rows),
                      'column_rows': [list(rows) for rows in layout.column_rows],
                      'terminal_rows': list(layout.terminal_rows)}
        gate = SimpleNamespace(step_enabled=True, active=True, external_tree=True,
            tree_descriptors={'r': descriptor}, _await_arm=lambda: None)
        runner = SimpleNamespace(max_num_tokens=32, device=torch.device('cpu'),
            reorder_batch_threshold=6, attn_groups=[[builder]],
            input_batch=SimpleNamespace(req_ids=['r'], num_computed_tokens_cpu=[3]),
            positions=torch.arange(5), uses_mrope=False, uses_xdrope_dim=0)
        output = SimpleNamespace(num_scheduled_tokens={'r': 5},
            scheduled_spec_decode_tokens={'r': [5, 6, 7]},
            scheduled_cached_reqs=SimpleNamespace(req_ids=['r'], num_computed_tokens=[3]),
            scheduled_new_reqs=[])
        with patch.object(resident_logits_hook, '_ensure_direct_gate', return_value=gate):
            prepare_tree_attention(runner, output)
            mask = builder.tree_attn_bias
            self.assertTrue(torch.isfinite(mask[3, [0, 1, 2, 3]]).all())
            self.assertTrue(torch.isfinite(mask[4, [0, 1, 2, 4]]).all())
            self.assertFalse(torch.isfinite(mask[3, 4]))
            self.assertFalse(torch.isfinite(mask[4, 3]))
            apply_tree_positions(runner, output)
            self.assertEqual(runner.positions.tolist(), [3, 4, 5, 6, 6])
            descriptor['column_rows'][1][-1] = 2
            with self.assertRaisesRegex(ValueError, 'column_rows differs'):
                prepare_tree_attention(runner, output)

    def test_shared_prefix_physical_provenance_one_row_per_node(self):
        layout = build_compact_tree([(5, 6), (5, 7), (5, 6), ()],
                                    width=4, depth=2, shared_prefixes=True)
        state = EvolvingTreeKV()
        state.update_metadata(identity=(1, 4), paths=layout.paths,
            width=layout.width, tree_slots=(3, 4, 5, 6), include_root=True,
            request_id='r', blocks=(0, 1), block_size=4,
            root_position=3, column_rows=layout.column_rows,
            canonical_tokens=(1, 2, 3, 4), node_count=layout.node_count)
        self.assertEqual(layout.token_ids, (5, 6, 7))
        self.assertEqual(tuple(row.tokens for row in state.rows),
                         ((5,), (5, 6), (5, 7)))
        self.assertEqual(tuple(row.slot for row in state.rows), (4, 5, 6))
        state.update_metadata(identity=(1, 4), paths=layout.paths,
            width=layout.width, tree_slots=(4, 5, 6), include_root=False,
            request_id='r', blocks=(0, 1), block_size=4,
            root_position=3, column_rows=layout.column_rows,
            canonical_tokens=(1, 2, 3, 4), node_count=layout.node_count)
        self.assertEqual(len(state.rows), 3)
        with self.assertRaisesRegex(ValueError, 'shared row has different tokens'):
            state.update_metadata(identity=(1, 4), paths=layout.paths,
                width=layout.width, tree_slots=(3, 4, 5, 6), include_root=True,
                request_id='r', blocks=(0, 1), block_size=4,
                root_position=3, column_rows=((1, 2), (1, 2), (1, 2), ()),
                canonical_tokens=(1, 2, 3, 4), node_count=3)

    def test_retirement_does_not_schedule_and_preserves_frontier(self):
        from mm_infer.vllm_bridge import resident_logits_hook
        request = SimpleNamespace(num_tokens=7, num_computed_tokens=9, spec_token_ids=[1, 2])
        cached = SimpleNamespace(num_computed_tokens=9, prev_num_draft_len=2)
        batch = SimpleNamespace(req_id_to_index={'r': 0}, num_computed_tokens_cpu=[9],
                                spec_token_ids=[[1, 2]])
        runner = SimpleNamespace(requests={'r': cached}, input_batch=batch)
        executor = type('UniProcExecutor', (), {})()
        executor.driver_worker = SimpleNamespace(worker=SimpleNamespace(model_runner=runner))
        core = SimpleNamespace(model_executor=executor,
                               scheduler=SimpleNamespace(requests={'r': request}))
        engine = SimpleNamespace(engine_core=SimpleNamespace(engine_core=core))
        gate = SimpleNamespace(active=False, step_enabled=False, resolved_tokens={'r': ()})
        with patch.object(resident_logits_hook, '_ensure_direct_gate', return_value=gate):
            self.assertEqual(retire_tree_step(engine, ('r',), {'r': 4}), {'r': 6})
        self.assertEqual(cached.num_computed_tokens, 6)
        self.assertEqual(batch.spec_token_ids, [[]])
        self.assertEqual(request.spec_token_ids, [])

    def test_between_step_commit_updates_identity_without_copy(self):
        class Request:
            num_tokens = 4
            num_computed_tokens = 3
            spec_token_ids = []
            all_token_ids = [1, 2, 3, 4]
            def append_output_token_ids(self, tokens):
                self.num_tokens += len(tokens)
                self.all_token_ids = self.all_token_ids + list(tokens)
                self.tokens = list(tokens)

        request = Request()
        cache = torch.arange(32, dtype=torch.float32).reshape(2, 1, 16, 1, 1)
        state = EvolvingTreeKV()
        state.update_metadata(identity=(1, 4), paths=[(7, 8, 9)], width=1,
                              tree_slots=range(4), include_root=True)
        before = cache.clone()
        cached = SimpleNamespace(num_tokens=4, output_token_ids=[], num_computed_tokens=3,
                                 prev_num_draft_len=0, block_ids=([0],))
        batch = SimpleNamespace(vocab_size=100, req_id_to_index={'r': 0},
            token_ids_cpu=np.zeros((1, 16), dtype=np.int32),
            is_token_ids=np.zeros((1, 16), dtype=bool),
            num_tokens_no_spec=[4], num_computed_tokens_cpu=[3], spec_token_ids=[[]])
        runner = SimpleNamespace(requests={'r': cached}, input_batch=batch,
                                 max_model_len=16, _external_tree_kv={'r': state})
        executor = type('UniProcExecutor', (), {})()
        executor.driver_worker = SimpleNamespace(worker=SimpleNamespace(model_runner=runner))
        scheduler = SimpleNamespace(requests={'r': request}, kv_cache_manager=SimpleNamespace(
            get_block_ids=lambda rid: ([0],)))
        engine = SimpleNamespace(engine_core=SimpleNamespace(engine_core=SimpleNamespace(
            scheduler=scheduler, model_executor=executor)))
        with self.assertRaisesRegex(RuntimeError, 'prefix changed'):
            commit_retained_tree(engine, 'r', 1, 5, [7, 8])
        self.assertEqual(commit_retained_tree(engine, 'r', 1, 4, [7, 8]), 3)
        self.assertEqual(state.identity, (1, 6))
        self.assertEqual(state.nodes, {(0, 9)})
        self.assertEqual(cached.output_token_ids, [7, 8])
        self.assertEqual(batch.token_ids_cpu[0, 4:6].tolist(), [7, 8])
        self.assertTrue(torch.equal(cache, before))
        self.assertEqual(request.num_computed_tokens, 3)


class PhysicalCommitTest(unittest.TestCase):
    def fixture(self, *, paths=((7, 8, 9), (5, 6, 10)), prefix=4,
                block_size=4, old=None):
        layout = build_compact_tree(paths, width=2, depth=3)
        if old is None:
            old = prefix - 1
        class Request:
            def __init__(self):
                self.num_tokens = prefix
                self.num_computed_tokens = old
                self.spec_token_ids = []
                self.all_token_ids = list(range(1, prefix + 1))
            def append_output_token_ids(self, tokens):
                self.num_tokens += len(tokens)
                self.all_token_ids += list(tokens)
        request = Request()
        blocks = list(range(2, 2 + (prefix + 1 + layout.node_count + block_size - 2) // block_size))
        cache = torch.arange(2 * 32 * block_size, dtype=torch.float32).reshape(
            2, 32, block_size, 1, 1)
        class Cached:
            def __init__(self):
                self.output_token_ids = []
                self.num_computed_tokens = old
                self.prev_num_draft_len = 0
                self.block_ids = [blocks]
            @property
            def num_tokens(self):
                return prefix + len(self.output_token_ids)
        cached = Cached()
        batch = SimpleNamespace(vocab_size=100, req_id_to_index={'r': 0},
            token_ids_cpu=np.zeros((1, 64), dtype=np.int32),
            is_token_ids=np.zeros((1, 64), dtype=bool),
            num_tokens_no_spec=[prefix], num_computed_tokens_cpu=[old],
            spec_token_ids=[[]])
        batch.token_ids_cpu[0, :prefix] = range(1, prefix + 1)
        runner = SimpleNamespace(requests={'r': cached}, input_batch=batch,
            max_model_len=64, kv_caches=[cache], _external_tree_kv={})
        slots = [blocks[pos // block_size] * block_size + pos % block_size
                 for pos in range(prefix - 1, prefix + layout.node_count)]
        state = EvolvingTreeKV()
        state.update_metadata(identity=(1, prefix), paths=layout.paths,
            width=layout.width, tree_slots=slots, include_root=True,
            request_id='r', blocks=blocks, block_size=block_size,
            root_position=prefix - 1, column_rows=layout.column_rows,
            canonical_tokens=tuple(batch.token_ids_cpu[0, :prefix]))
        runner._external_tree_kv['r'] = state
        live = [SimpleNamespace(block_id=block, ref_cnt=1) for block in blocks]
        group = SimpleNamespace(req_to_blocks={'r': live})
        manager = SimpleNamespace(get_block_ids=lambda rid: ([*blocks],),
                                  coordinator=SimpleNamespace(single_type_managers=[group]))
        scheduler = SimpleNamespace(requests={'r': request}, kv_cache_manager=manager)
        executor = type('UniProcExecutor', (), {})()
        executor.driver_worker = SimpleNamespace(worker=SimpleNamespace(model_runner=runner))
        engine = SimpleNamespace(engine_core=SimpleNamespace(engine_core=SimpleNamespace(
            scheduler=scheduler, model_executor=executor)))
        return engine, runner, request, state, blocks, live

    def test_commit_works_when_request_absent_from_last_batch(self):
        # Regression for batch>1: the committing request may not be the last
        # scheduled forward, so it can be missing from the transient input_batch.
        engine_a, _, _, _, _, _ = self.fixture()
        frontier_a = commit_retained_tree(engine_a, 'r', 1, 4, [7, 8])
        engine_b, runner_b, _, _, _, _ = self.fixture()
        runner_b.input_batch.req_id_to_index = {}
        frontier_b = commit_retained_tree(engine_b, 'r', 1, 4, [7, 8])
        self.assertEqual(frontier_a, frontier_b)

    def test_first_branch_partial_and_bonus_boundary(self):
        engine, runner, request, state, _, _ = self.fixture()
        before = runner.kv_caches[0].clone()
        self.assertEqual(commit_retained_tree(engine, 'r', 1, 4, [7, 8, 9, 42]), 7)
        self.assertEqual(commit_diagnostics(runner, 'r')['zero_copy_rows'], 3)
        self.assertEqual(commit_diagnostics(runner, 'r')['copied_rows'], 0)
        self.assertEqual(request.num_computed_tokens, 7)
        self.assertTrue(torch.equal(before, runner.kv_caches[0]))
        self.assertEqual(state.canonical_extent, 7)
        self.assertEqual(state.identity, (1, 8))

    def test_partial_match_and_repeated_appends_without_stale_rows(self):
        engine, runner, _, state, _, _ = self.fixture()
        self.assertEqual(commit_retained_tree(engine, 'r', 1, 4, [7, 8]), 5)
        self.assertEqual(state.canonical_extent, 6)
        self.assertEqual(commit_retained_tree(engine, 'r', 2, 6, [9, 42]), 7)
        self.assertEqual(commit_diagnostics(runner, 'r')['zero_copy_rows'], 1)
        self.assertEqual(state.canonical_extent, 7)
        self.assertEqual(state.identity, (2, 8))

    def test_two_one_token_appends_reuse_original_branch(self):
        engine, runner, _, state, _, _ = self.fixture(paths=((7, 8, 9), (5,)))
        self.assertEqual(commit_retained_tree(engine, 'r', 1, 4, [7]), 4)
        self.assertEqual(state.canonical_extent, 5)
        self.assertEqual(commit_diagnostics(runner, 'r')['zero_copy_rows'], 1)
        self.assertEqual(commit_retained_tree(engine, 'r', 2, 5, [8]), 5)
        self.assertEqual(state.canonical_extent, 6)
        self.assertEqual(commit_retained_tree(engine, 'r', 3, 6, [9]), 6)
        self.assertEqual(state.canonical_extent, 7)

    def test_offbranch_copy_flag_off_and_on(self):
        engine, runner, _, _, _, _ = self.fixture()
        before = runner.kv_caches[0].clone()
        self.assertEqual(commit_retained_tree(engine, 'r', 1, 4, [5, 6, 42]), 4)
        self.assertEqual(commit_diagnostics(runner, 'r')['reason'], 'write_disabled')
        self.assertTrue(torch.equal(before, runner.kv_caches[0]))
        engine, runner, _, _, _, _ = self.fixture()
        before = runner.kv_caches[0].clone()
        self.assertEqual(commit_retained_tree(engine, 'r', 1, 4, [5, 6, 42],
                                               kv_commit_write=True), 6)
        diag = commit_diagnostics(runner, 'r')
        self.assertEqual((diag['copied_rows'], diag['zero_copy_rows']), (2, 0))
        self.assertEqual(diag['copied_bytes'], 2 * 2 * 4)
        self.assertTrue(torch.equal(
            runner.kv_caches[0].flatten(1, 2)[:, 12:14, 0, 0],
            before.flatten(1, 2)[:, 15:17, 0, 0]))

    def test_ownership_and_invalidation_fail_closed(self):
        engine, runner, _, state, blocks, live = self.fixture()
        live[0].ref_cnt = 0
        with self.assertRaisesRegex(RuntimeError, 'allocator block ownership'):
            commit_retained_tree(engine, 'r', 1, 4, [7, 8])
        self.assertEqual(state.identity, (1, 4))
        live[0].ref_cnt = 1
        blocks[0] = 22
        with self.assertRaisesRegex(RuntimeError, 'block ownership'):
            commit_retained_tree(engine, 'r', 1, 4, [7, 8])
        blocks[0] = 2
        runner.input_batch.block_table = SimpleNamespace(block_tables=[
            SimpleNamespace(block_size=4, num_blocks_per_row=[len(blocks)],
                block_table=SimpleNamespace(np=np.array([blocks], dtype=np.int32)))])
        invalidate_tree_kv(runner, 'r')
        self.assertEqual(commit_retained_tree(engine, 'r', 1, 4, [7, 8]), 3)
        self.assertEqual(commit_diagnostics(runner, 'r')['reason'], 'missing_physical_provenance')


if __name__ == '__main__':
    unittest.main()
