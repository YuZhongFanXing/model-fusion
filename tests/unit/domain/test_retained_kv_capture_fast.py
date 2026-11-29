"""Capture validates physical ownership while retaining only logical paths."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from mm_infer.protocol.compact_tree_layout import build_compact_tree
from mm_infer.vllm_bridge.external_tree_state import _capture_slots, _tree_mapping, capture_tree_kv


def runner_fixture():
    mapping = torch.tensor([7, 16, 17, 18, 19, 12, 13, 14])
    table = SimpleNamespace(block_size=4, use_hybrid_blocks=False,
        pcp_world_size=1, dcp_world_size=1, num_blocks_per_row=[2, 1],
        block_table=SimpleNamespace(np=np.array([[1, 4], [3, 0]])),
        slot_mapping=SimpleNamespace(gpu=mapping))
    batch = SimpleNamespace(req_ids=['b', 'a'], req_id_to_index={'b': 0, 'a': 1},
        num_computed_tokens_cpu=[3, 0], num_tokens_no_spec=[4, 1],
        block_table=SimpleNamespace(block_tables=[table]))
    runner = SimpleNamespace(input_batch=batch,
        kv_caches=[torch.arange(2 * 6 * 4 * 2).reshape(2, 6, 4, 1, 2)],
        max_model_len=16, parallel_config=SimpleNamespace(tensor_parallel_size=1,
            prefill_context_parallel_size=1, decode_context_parallel_size=1),
        requests={'b': SimpleNamespace(block_ids=[[1, 4]]),
                  'a': SimpleNamespace(block_ids=[[3]])})
    paths = {'b': [[5, 6], [7, 8]], 'a': [[9, 10]]}
    scheduled = SimpleNamespace(num_scheduled_tokens={'b': 5, 'a': 3},
        scheduled_spec_decode_tokens={rid: list(build_compact_tree(p, width=2 if rid == 'b' else 1,
            depth=2).token_ids) for rid, p in paths.items()})
    descriptor = {rid: {'determination': 1, 'prefix_length': 4 if rid == 'b' else 1,
                        'computed_length': 3 if rid == 'b' else 0,
                        'width': 2 if rid == 'b' else 1, 'depth': 2, 'paths': p}
                  for rid, p in paths.items()}
    runner._external_tree_step_layouts = scheduled, {
        rid: (build_compact_tree(p, width=descriptor[rid]['width'], depth=2), 1)
        for rid, p in paths.items()}
    return runner, mapping, scheduled, descriptor


class CaptureFastTest(unittest.TestCase):
    def test_shared_mapping_skips_redundant_tensor_equality(self):
        mapping = torch.arange(17)
        with patch.object(torch, 'equal', side_effect=AssertionError('redundant compare')):
            self.assertIs(_tree_mapping({str(i): mapping for i in range(32)}), mapping)
        self.assertIs(_tree_mapping({'a': mapping, 'b': mapping.clone()}), mapping)
        with self.assertRaisesRegex(RuntimeError, 'shared physical'):
            _tree_mapping({'a': mapping, 'b': mapping + 1})

    def test_capture_uses_cpu_blocks_without_kv_gathers(self):
        runner, mapping, scheduled, descriptors = runner_fixture()
        before = runner.kv_caches[0].clone()
        self.assertEqual(_capture_slots(runner, 'b', 0, 3, 5, mapping), [7, 16, 17, 18, 19])
        self.assertEqual(_capture_slots(runner, 'a', 1, 0, 3, mapping), [12, 13, 14])
        with (patch.object(torch.Tensor, 'tolist', side_effect=AssertionError('GPU readback')),
              patch.object(torch.Tensor, 'index_select', side_effect=AssertionError('KV gather'))):
            capture_tree_kv(runner, scheduled, {'k': mapping, 'v': mapping}, descriptors)
        self.assertEqual(runner._external_tree_kv['b'].nodes,
                         {(), (0, 5), (0, 5, 6), (1, 7), (1, 7, 8)})
        self.assertEqual(runner._external_tree_kv['a'].nodes, {(), (0, 9), (0, 9, 10)})
        self.assertTrue(torch.equal(runner.kv_caches[0], before))

    def test_physical_and_step_owned_guards(self):
        for broken in ('tp', 'position', 'ownership', 'allocation', 'mapping', 'proposal', 'step'):
            with self.subTest(broken=broken):
                runner, mapping, scheduled, descriptors = runner_fixture()
                if broken == 'tp': runner.parallel_config.tensor_parallel_size = 2
                elif broken == 'position': runner.input_batch.num_computed_tokens_cpu[0] = 2
                elif broken == 'ownership': runner.requests['b'].block_ids = [[0, 4]]
                elif broken == 'allocation':
                    runner.input_batch.block_table.block_tables[0].block_table.np[0, 1] = 6
                    runner.requests['b'].block_ids = [[1, 6]]
                elif broken == 'mapping': mapping = mapping.clone()
                elif broken == 'proposal': scheduled.scheduled_spec_decode_tokens['b'][0] = 2
                elif broken == 'step': runner._external_tree_step_layouts = None
                with self.assertRaises((RuntimeError, ValueError)):
                    capture_tree_kv(runner, scheduled, {'k': mapping}, descriptors)

    def test_root_only_capture_requires_explicit_empty_proposal(self):
        runner, mapping, scheduled, descriptors = runner_fixture()
        scheduled.num_scheduled_tokens = {'a': 1}
        scheduled.scheduled_spec_decode_tokens = {'a': []}
        runner.input_batch.req_ids = ['a']
        runner.input_batch.req_id_to_index = {'a': 0}
        runner.input_batch.num_computed_tokens_cpu = [0]
        runner.input_batch.num_tokens_no_spec = [1]
        runner.input_batch.block_table.block_tables[0].num_blocks_per_row = [1]
        runner.input_batch.block_table.block_tables[0].block_table.np[0, 0] = 3
        runner.input_batch.block_table.block_tables[0].slot_mapping.gpu = mapping[:1]
        mapping = mapping[:1]
        descriptors = {'a': {**descriptors['a'], 'paths': [()]}}
        runner._external_tree_step_layouts = scheduled, {
            'a': (build_compact_tree([()], width=1, depth=2), 1)}
        capture_tree_kv(runner, scheduled, {'layer': mapping}, descriptors)
        self.assertEqual(runner._external_tree_kv['a'].nodes, {()})
        scheduled.scheduled_spec_decode_tokens.clear()
        with self.assertRaisesRegex(RuntimeError, 'explicit verification marker'):
            capture_tree_kv(runner, scheduled, {'layer': mapping}, descriptors)


if __name__ == '__main__':
    unittest.main()
