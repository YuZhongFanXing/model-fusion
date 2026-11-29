"""CPU reference for branch-specific Qwen3.5 hybrid tree state."""
import unittest
from unittest.mock import patch

import torch
from transformers import DynamicCache, Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from mm_infer.phase3_validation import TorchCausalModelAdapter
from mm_infer.phase3_validation.qwen35_tree_forward import (
    forward_qwen35_selected, forward_qwen35_tree,
)


class Qwen35TreeForwardTest(unittest.TestCase):
    def setUp(self):
        config = Qwen3_5TextConfig(
            vocab_size=32, hidden_size=32, intermediate_size=64,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, linear_key_head_dim=8, linear_value_head_dim=8,
            linear_num_key_heads=2, linear_num_value_heads=4,
            layer_types=['linear_attention'] * 3 + ['full_attention'],
            rope_parameters={'rope_type': 'default', 'mrope_interleaved': True,
                             'mrope_section': [1, 1, 2], 'rope_theta': 10000.0,
                             'partial_rotary_factor': 1.0})
        torch.manual_seed(16)
        self.model = Qwen3_5ForCausalLM(config).eval()
        self.cache_factory = lambda: DynamicCache(config=config)

    def test_shared_prefix_and_divergent_siblings_match_causal_logits(self):
        prefix = (1, 2, 11, 12)
        paths = ((3, 4), (3, 5), (6,), (), (3, 4), (3,))
        rows = forward_qwen35_tree(self.model, prefix, paths,
                                   cache_factory=self.cache_factory)
        self.assertEqual(len(rows), len(paths))
        for path, logits in zip(paths, rows):
            with self.subTest(path=path), torch.inference_mode():
                tokens = torch.tensor([prefix + path])
                causal = self.model(input_ids=tokens, use_cache=False,
                                    logits_to_keep=1).logits[0, -1].float()
                torch.testing.assert_close(logits, causal, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(rows[0], rows[4], atol=0, rtol=0)

    def test_shared_prefix_only_forwards_each_distinct_node(self):
        prefix = (1, 2, 11, 12)
        paths = ((3, 4), (3, 5), (3, 4), ())
        with patch.object(self.model, 'forward', wraps=self.model.forward) as forward:
            forward_qwen35_tree(self.model, prefix, paths,
                                cache_factory=self.cache_factory)
        self.assertEqual(forward.call_count, 4)  # root + nodes 3, 3-4, 3-5

    def test_selected_branch_continuation_matches_causal_logits(self):
        prefix = (1, 2, 11, 12)
        paths = ((3, 4), (3, 5))
        rows = forward_qwen35_tree(self.model, prefix, paths,
                                   cache_factory=self.cache_factory)
        continuation = forward_qwen35_selected(
            self.model, prefix, paths, selected=1,
            cache_factory=self.cache_factory, continuation=(7, 8))
        with torch.inference_mode():
            causal = self.model(input_ids=torch.tensor([prefix + paths[1] + (7, 8)]),
                                use_cache=False, logits_to_keep=1).logits[0, -1].float()
        torch.testing.assert_close(continuation, causal, atol=1e-5, rtol=1e-5)
        self.assertFalse(torch.equal(rows[0], rows[1]))
        empty_terminal = forward_qwen35_selected(
            self.model, prefix, ((), (3,)), selected=0,
            cache_factory=self.cache_factory, continuation=(7,))
        with torch.inference_mode():
            causal_empty = self.model(input_ids=torch.tensor([prefix + (7,)]),
                                      use_cache=False, logits_to_keep=1).logits[0, -1].float()
        torch.testing.assert_close(empty_terminal, causal_empty, atol=1e-5, rtol=1e-5)

    def test_offline_adapter_matches_causal_branches_after_prefix_advance(self):
        prefix = (1, 2, 11, 12)
        paths = ((3, 4), (3, 5), (6,), (), (3, 4))
        adapter = TorchCausalModelAdapter(
            self.model, prefix_ids=prefix, token_pieces={}, top_k=2,
            max_batch_rows=5, tree_attention=True, tree_depth=2,
            hybrid_cache_factory=self.cache_factory)
        pools = ((7,), (8,), (9,), (10,), (11,))

        rows = adapter.next_distributions(
            paths, candidate_token_ids=pools, candidate_top_k=1)
        self.assertEqual(len(rows), len(paths))
        self.assertEqual(adapter.forward_calls, 5)  # root and four distinct nodes
        self.assertEqual(adapter.forward_rows, 5)
        for path, pool, row in zip(paths, pools, rows, strict=True):
            with self.subTest(path=path), torch.inference_mode():
                causal = self.model(input_ids=torch.tensor([prefix + path]),
                                    use_cache=False, logits_to_keep=1).logits[0, -1]
                probabilities = torch.softmax(causal.float(), dim=-1)
                expected = set(probabilities.topk(2).indices.tolist()) | set(pool)
                self.assertEqual(set(row[0]), expected)
                for token, probability in row[0].items():
                    self.assertAlmostEqual(probability, probabilities[token].item(), places=5)
        self.assertEqual(
            {token: value for token, value in rows[0][0].items() if token not in pools[0]},
            {token: value for token, value in rows[4][0].items() if token not in pools[4]},
        )

        adapter.advance_prefix((7,))
        advanced = adapter.next_distributions(((7, 3), (7,)),
                                              candidate_token_ids=((8,), (9,)),
                                              candidate_top_k=1)
        for path, row in zip(((3,), ()), advanced, strict=True):
            with self.subTest(advanced_path=path), torch.inference_mode():
                causal = self.model(input_ids=torch.tensor([prefix + (7,) + path]),
                                    use_cache=False, logits_to_keep=1).logits[0, -1]
                probabilities = torch.softmax(causal.float(), dim=-1)
                for token, probability in row[0].items():
                    self.assertAlmostEqual(probability, probabilities[token].item(), places=5)
        self.assertEqual(adapter.forward_calls, 7)  # next root and node 3
        self.assertEqual(adapter.forward_rows, 7)

    def test_rejects_missing_prefix(self):
        with self.assertRaisesRegex(ValueError, 'nonempty canonical prefix'):
            forward_qwen35_tree(self.model, (), ((3,),),
                                cache_factory=self.cache_factory)
        self.assertEqual(forward_qwen35_tree(self.model, (1,), (),
                                            cache_factory=self.cache_factory), ())
