import unittest

import torch

from mm_infer.phase3_validation import (
    ClosedPrefixCommitter,
    ConversionConfig,
    DeterministicAssigner,
    Phase3Converter,
    Phase3StreamState,
    SpecialSymbol,
    TorchCausalModelAdapter,
)


class _Output:
    def __init__(self, logits):
        self.logits = logits


class _FakeModel:
    device = torch.device("cpu")

    def __call__(self, input_ids, attention_mask, **kwargs):
        self.call_count = getattr(self, "call_count", 0) + 1
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.kwargs = kwargs
        logits = torch.zeros((input_ids.shape[0], input_ids.shape[1], 4))
        logits[:, :, 2] = 2.0
        logits[:, :, 3] = 1.0
        return _Output(logits)


class TorchCausalModelAdapterTest(unittest.TestCase):
    def test_batches_left_padded_paths_and_returns_top_k(self):
        model = _FakeModel()
        adapter = TorchCausalModelAdapter(
            model,
            prefix_ids=(8, 9),
            token_pieces={2: b"a", 3: b"b"},
            top_k=2,
            pad_token_id=7,
        )

        rows = adapter.next_distributions([(), (4, 5)])

        self.assertEqual(model.input_ids.tolist(), [[7, 7, 8, 9], [8, 9, 4, 5]])
        self.assertEqual(model.attention_mask.tolist(), [[0, 0, 1, 1], [1, 1, 1, 1]])
        self.assertEqual(model.kwargs["use_cache"], False)
        self.assertEqual(model.kwargs["logits_to_keep"], 1)
        self.assertEqual(
            model.kwargs["position_ids"].tolist(), [[0, 0, 0, 1], [0, 1, 2, 3]]
        )
        self.assertEqual(tuple(rows[0][0]), (2, 3))
        self.assertGreater(rows[0][0][2], rows[0][0][3])
        self.assertLess(sum(rows[0][0].values()), 1.0)

    def test_token_piece_distinguishes_bytes_and_specials(self):
        adapter = TorchCausalModelAdapter(
            _FakeModel(),
            prefix_ids=(1,),
            token_pieces={2: b"x"},
            special_tokens={3: "eos"},
        )

        self.assertEqual(adapter.token_piece(2), b"x")
        self.assertEqual(adapter.token_piece(3), SpecialSymbol("eos"))
        self.assertEqual(adapter.token_piece(4), SpecialSymbol("UNMAPPED_TOKEN_4"))

    def test_prefix_pool_rescues_candidate_outside_global_top_k(self):
        adapter = TorchCausalModelAdapter(
            _FakeModel(),
            prefix_ids=(1,),
            token_pieces={0: b"x", 1: b"y", 2: b"a", 3: b"bc"},
            top_k=1,
        )

        rows = adapter.next_distributions(
            [()], candidate_token_ids=[(3,)], candidate_top_k=1
        )

        self.assertEqual(set(rows[0][0]), {2, 3})
        self.assertGreater(rows[0][0][2], rows[0][0][3])
        self.assertLess(sum(rows[0][0].values()), 1.0)

    def test_rescued_candidate_survives_converter_top_k(self):
        adapter = TorchCausalModelAdapter(
            _FakeModel(),
            prefix_ids=(1,),
            token_pieces={0: b"x", 1: b"y", 2: b"a", 3: b"bc"},
            top_k=1,
        )
        stream = Phase3StreamState(
            adapter, ClosedPrefixCommitter({b"bc": 3})
        )
        stream.append_main(b"b")
        converter = Phase3Converter(
            adapter,
            ClosedPrefixCommitter({b"c": 10}),
            DeterministicAssigner({99: 1.0}),
            ConversionConfig(
                theta=0.0,
                tree_width=2,
                beam_limit=2,
                top_k=1,
                prefix_rescue_top_k=1,
            ),
            stream.resolve_status,
        )

        result = converter.convert(stream.roots())

        self.assertIn(10, result.distributions[0].token_ids)
        self.assertGreater(result.ledgers[0].impossible, 0.0)

    def test_main_prefix_change_invalidates_unconstrained_cached_children(self):
        adapter = TorchCausalModelAdapter(
            _FakeModel(),
            prefix_ids=(1,),
            token_pieces={0: b"x", 1: b"y", 2: b"a", 3: b"bc"},
            top_k=1,
        )
        stream = Phase3StreamState(adapter, ClosedPrefixCommitter({b"bc": 3}))
        converter = Phase3Converter(
            adapter,
            ClosedPrefixCommitter({b"c": 10}),
            DeterministicAssigner({99: 1.0}),
            ConversionConfig(
                theta=0.0,
                tree_width=2,
                beam_limit=2,
                top_k=1,
                prefix_rescue_top_k=1,
            ),
            stream.resolve_status,
        )
        converter.convert(stream.roots())
        calls_before = adapter.forward_calls

        stream.append_main(b"b")
        result = converter.convert(stream.roots())

        self.assertGreater(adapter.forward_calls, calls_before)
        self.assertIn(10, result.distributions[0].token_ids)

    def test_limits_rows_per_real_forward(self):
        model = _FakeModel()
        adapter = TorchCausalModelAdapter(
            model,
            prefix_ids=(1,),
            token_pieces={2: b"a", 3: b"b"},
            top_k=2,
            max_batch_rows=2,
        )

        rows = adapter.next_distributions([(), (2,), (3,), (2, 3), (3, 2)])

        self.assertEqual(len(rows), 5)
        self.assertEqual(model.call_count, 3)
        self.assertEqual(adapter.forward_calls, 3)
        self.assertEqual(adapter.forward_rows, 5)

    def test_tree_attention_isolates_columns_and_reuses_depth_positions(self):
        model = _FakeModel()
        adapter = TorchCausalModelAdapter(
            model,
            prefix_ids=(8, 9),
            token_pieces={2: b"a", 3: b"b"},
            top_k=2,
            max_batch_rows=2,
            tree_attention=True,
            tree_depth=3,
        )

        rows = adapter.next_distributions([(4, 5), (6,)])

        self.assertEqual(len(rows), 2)
        self.assertEqual(model.input_ids.tolist(), [[8, 9, 4, 5, 0, 6, 0, 0]])
        self.assertEqual(
            model.kwargs["position_ids"].tolist(), [[0, 1, 2, 3, 4, 2, 3, 4]]
        )
        allowed = model.attention_mask.eq(0)[0, 0]
        self.assertEqual(
            allowed.tolist(),
            [
                [True, False, False, False, False, False, False, False],
                [True, True, False, False, False, False, False, False],
                [True, True, True, False, False, False, False, False],
                [True, True, True, True, False, False, False, False],
                [True, True, True, True, True, False, False, False],
                [True, True, False, False, False, True, False, False],
                [True, True, False, False, False, True, True, False],
                [True, True, False, False, False, True, True, True],
            ],
        )
        self.assertEqual(model.call_count, 1)
        self.assertEqual(adapter.forward_calls, 1)
        self.assertEqual(adapter.forward_rows, 2)

    def test_tree_attention_empty_path_reads_prefix_endpoint(self):
        model = _FakeModel()
        adapter = TorchCausalModelAdapter(
            model,
            prefix_ids=(8, 9),
            token_pieces={2: b"a", 3: b"b"},
            top_k=2,
            max_batch_rows=2,
            tree_attention=True,
            tree_depth=3,
        )

        rows = adapter.next_distributions([()])

        self.assertEqual(len(rows), 1)
        self.assertEqual(model.input_ids.tolist(), [[8, 9, 0, 0, 0, 0, 0, 0]])
        self.assertEqual(adapter.forward_calls, 1)

    def test_hybrid_cache_requires_tree_attention(self):
        with self.assertRaisesRegex(ValueError, "requires tree_attention"):
            TorchCausalModelAdapter(
                _FakeModel(), prefix_ids=(1,), token_pieces={},
                hybrid_cache_factory=lambda: object(),
            )

    def test_tree_attention_requires_a_fixed_shape(self):
        with self.assertRaisesRegex(ValueError, "fixed max_batch_rows"):
            TorchCausalModelAdapter(
                _FakeModel(),
                prefix_ids=(1,),
                token_pieces={},
                tree_attention=True,
            )

    def test_tree_attention_moves_committed_tokens_into_real_prefix(self):
        model = _FakeModel()
        adapter = TorchCausalModelAdapter(
            model,
            prefix_ids=(8, 9),
            token_pieces={2: b"a", 3: b"b"},
            top_k=2,
            max_batch_rows=2,
            tree_attention=True,
            tree_depth=2,
        )
        adapter.advance_prefix((4, 5, 6))

        rows = adapter.next_distributions([(4, 5, 6, 7), (4, 5, 6)])

        self.assertEqual(len(rows), 2)
        self.assertEqual(
            model.input_ids.tolist(), [[8, 9, 4, 5, 6, 7, 0, 0, 0]]
        )


if __name__ == "__main__":
    unittest.main()
