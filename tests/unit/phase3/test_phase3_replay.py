import math
import unittest

from mm_infer.phase3_validation import (
    BeamStatus,
    ClosedPrefixCommitter,
    ConversionConfig,
    DeterministicAssigner,
    LookupModel,
    Phase3Converter,
    Phase3StreamState,
    SpecialSymbol,
    generate_top1_main_tokens,
    replay_main_tokens,
)


class Phase3ReplayTest(unittest.TestCase):
    def test_replay_can_anchor_an_online_main_token_boundary(self):
        class PrefixSensitiveCommitter:
            def first_token(self, pending, prefix=b""):
                return 10 if pending.startswith(b"a") and prefix == b"" else None

            def first_token_closed(self, pending, prefix=b""):
                return self.first_token(pending, prefix)

            def pretoken_tail(self, history):
                return history[-1:]

        model = LookupModel(tables=({(): {1: 1.0}},), pieces={1: b"a"})
        stream = Phase3StreamState(model, ClosedPrefixCommitter({b"a": 1}))
        converter = Phase3Converter(
            model,
            PrefixSensitiveCommitter(),
            DeterministicAssigner({99: 1.0}),
            ConversionConfig(tree_width=2, beam_limit=2, max_depth=1),
            stream.resolve_status,
        )

        result = replay_main_tokens(
            converter,
            stream,
            [(10, b"a")],
            initial_context=b".",
            fixed_main_boundary=True,
        )

        self.assertEqual(result.reconstructed_count, 1)

    def test_fixed_main_boundary_retains_only_generated_segment_context(self):
        class PrefixSensitiveCommitter:
            def first_token(self, pending, prefix=b""):
                if pending.startswith(b"a") and prefix == b"":
                    return 10
                if pending.startswith(b"b") and prefix == b"a":
                    return 11
                return None

            def first_token_closed(self, pending, prefix=b""):
                return self.first_token(pending, prefix)

            def pretoken_tail(self, history):
                return history

        model = LookupModel(
            tables=({(): {1: 1.0}, (1,): {2: 1.0}},),
            pieces={1: b"a", 2: b"b"},
        )
        stream = Phase3StreamState(
            model,
            ClosedPrefixCommitter({b"a": 1, b"b": 2}),
        )
        converter = Phase3Converter(
            model,
            PrefixSensitiveCommitter(),
            DeterministicAssigner({99: 1.0}),
            ConversionConfig(tree_width=2, beam_limit=2, max_depth=1),
            stream.resolve_status,
        )

        result = replay_main_tokens(
            converter,
            stream,
            [(10, b"a"), (11, b"b")],
            initial_context=b"prompt.",
            fixed_main_boundary=True,
        )

        self.assertEqual(result.reconstructed_count, 2)

    def test_replay_reports_reconstruction_and_mass(self):
        model = LookupModel(
            tables=({(): {1: 0.7, 2: 0.3}},),
            pieces={1: b"a", 2: b"b"},
        )
        domain_committer = ClosedPrefixCommitter({b"a": 1, b"b": 2})
        main_committer = ClosedPrefixCommitter({b"a": 10, b"b": 11})
        stream = Phase3StreamState(model, domain_committer)
        converter = Phase3Converter(
            model,
            main_committer,
            DeterministicAssigner({99: 1.0}),
            ConversionConfig(theta=0.0, tree_width=2, beam_limit=2, max_depth=1),
            stream.resolve_status,
        )

        result = replay_main_tokens(converter, stream, [(10, b"a")])

        self.assertEqual(result.token_count, 1)
        self.assertEqual(result.reconstructed_count, 1)
        self.assertEqual(result.top1_count, 1)
        self.assertAlmostEqual(result.steps[0].probability, 0.7)
        self.assertAlmostEqual(result.cross_entropy, -math.log(0.7))
        self.assertAlmostEqual(result.covered_token_cross_entropy, -math.log(0.7))
        self.assertEqual(result.scored_token_count, 1)
        self.assertEqual(result.zero_probability_token_count, 0)
        self.assertEqual(result.logical_forward_rows, 1)
        self.assertEqual(result.wasted_forward_rows, 0)
        self.assertAlmostEqual(result.mean_committed, 1.0)
        self.assertEqual(result.aggregate_assigner_output_share, 0.0)
        self.assertEqual(result.forward_seconds_p50, 0.0)
        self.assertEqual(stream.domain_prefix, (1,))
        self.assertEqual(result.committed_domain_token_count, 1)
        self.assertEqual(result.steps[0].committed_domain_tokens, (1,))
        self.assertEqual(result.rebuild_step_count, 0)
        self.assertEqual(result.rebuild_count, 0)
        self.assertAlmostEqual(
            result.to_dict()["main_tokens_per_committed_domain_token"], 1.0
        )

    def test_replay_distinguishes_rebuild_steps_from_events(self):
        model = LookupModel(
            tables=({(): {1: 1.0}, (1,): {2: 1.0}},),
            pieces={1: b"a", 2: b"b"},
        )
        stream = Phase3StreamState(
            model,
            ClosedPrefixCommitter({b"a": 1, b"b": 2}),
        )
        converter = Phase3Converter(
            model,
            ClosedPrefixCommitter({b"ab": 10}),
            DeterministicAssigner({99: 1.0}),
            ConversionConfig(theta=0.0, tree_width=2, beam_limit=2, max_depth=1),
            stream.resolve_status,
        )

        result = replay_main_tokens(converter, stream, [(10, b"ab")])

        self.assertEqual(result.rebuild_step_count, 1)
        self.assertEqual(result.rebuild_count, 1)
        self.assertEqual(result.committed_domain_token_count, 2)
        self.assertEqual(result.steps[0].rebuild_events, 1)
        self.assertEqual(result.steps[0].committed_domain_tokens, (1, 2))
        self.assertAlmostEqual(
            result.to_dict()["committed_domain_tokens_per_main_token"], 2.0
        )

    def test_replay_reports_infinite_cross_entropy_for_missing_true_token(self):
        model = LookupModel(
            tables=({(): {1: 1.0}, (1,): {1: 1.0}},),
            pieces={1: b"a", 2: b"b"},
        )
        stream = Phase3StreamState(model, ClosedPrefixCommitter({b"b": 2}))
        converter = Phase3Converter(
            model,
            ClosedPrefixCommitter({b"aaa": 10}),
            DeterministicAssigner({99: 1.0}),
            ConversionConfig(
                theta=0.0, tau=0.0, tree_width=2, beam_limit=2, max_depth=2
            ),
            stream.resolve_status,
        )

        result = replay_main_tokens(converter, stream, [(11, b"b")])

        self.assertEqual(result.cross_entropy, float("inf"))
        self.assertEqual(result.covered_token_cross_entropy, float("inf"))
        self.assertEqual(result.zero_probability_token_count, 1)
        self.assertEqual(result.wasted_forward_rows, 1)
        self.assertEqual(result.logical_forward_rows, 2)
        self.assertEqual(result.wasted_forwards, 1)
        self.assertEqual(result.to_dict()["wasted_forward_rate"], 0.5)
        self.assertEqual(result.round_depth_histogram, {"2": 1})
        self.assertEqual(result.max_depth_step_count, 1)
        self.assertEqual(result.to_dict()["wasted_forward_row_rate"], 0.5)
        self.assertEqual(
            result.to_dict()["zero_probability_steps"],
            [
                {
                    "step": 1,
                    "main_token_id": 11,
                    "dropped_topk": 0.0,
                    "dropped_theta": 0.0,
                    "impossible": 0.0,
                    "unknown": 0.0,
                    "ngram": 1.0,
                    "output_mass": 1.0,
                }
            ],
        )

    def test_wasted_forward_uses_pending_bytes_before_domain_commit(self):
        model = LookupModel(
            tables=({(): {1: 1.0}, (1,): {1: 1.0}},),
            pieces={1: b"z", 2: b"ab"},
        )
        stream = Phase3StreamState(
            model,
            ClosedPrefixCommitter({b"ab": 2}),
        )
        converter = Phase3Converter(
            model,
            ClosedPrefixCommitter({b"zz": 10}),
            DeterministicAssigner({99: 1.0}),
            ConversionConfig(
                theta=0.0,
                tau=0.0,
                tree_width=2,
                beam_limit=2,
                max_depth=2,
            ),
            stream.resolve_status,
        )

        result = replay_main_tokens(converter, stream, [(11, b"a")])

        self.assertEqual(stream.domain_prefix, ())
        self.assertEqual(result.logical_forwards, 2)
        self.assertEqual(result.wasted_forwards, 1)
        self.assertEqual(result.wasted_forward_rows, 1)

    def test_top1_generation_feeds_selected_main_tokens_back(self):
        model = LookupModel(
            tables=({(): {1: 1.0}, (1,): {2: 1.0}},),
            pieces={1: b"a", 2: b"b"},
        )
        domain_committer = ClosedPrefixCommitter({b"a": 1, b"b": 2})
        main_committer = ClosedPrefixCommitter({b"a": 10, b"b": 11})
        stream = Phase3StreamState(model, domain_committer)
        converter = Phase3Converter(
            model,
            main_committer,
            DeterministicAssigner({99: 1.0}),
            ConversionConfig(theta=0.0, tree_width=2, beam_limit=2, max_depth=1),
            stream.resolve_status,
        )

        result, token_ids, generated = generate_top1_main_tokens(
            converter,
            stream,
            {10: b"a", 11: b"b"},
            max_tokens=2,
        )

        self.assertEqual(token_ids, (10, 11))
        self.assertEqual(generated, b"ab")
        self.assertEqual(result.reconstructed_count, 2)
        self.assertEqual(result.top1_count, 2)
        self.assertEqual(stream.domain_prefix, (1, 2))

    def test_top1_generation_stops_on_mapped_special_token(self):
        end = SpecialSymbol("eos")
        model = LookupModel(tables=({(): {9: 1.0}},), pieces={9: end})
        stream = Phase3StreamState(
            model,
            ClosedPrefixCommitter({}),
            special_to_domain={end: 9},
        )
        converter = Phase3Converter(
            model,
            ClosedPrefixCommitter({}),
            DeterministicAssigner({99: 1.0}),
            ConversionConfig(tree_width=2, beam_limit=2, max_depth=1),
            stream.resolve_status,
            special_to_main={end: 9},
        )

        result, token_ids, generated = generate_top1_main_tokens(
            converter, stream, {9: end}, max_tokens=4
        )

        self.assertEqual(token_ids, (9,))
        self.assertEqual(generated, b"")
        self.assertEqual(result.token_count, 1)

    def test_seeded_generation_can_sample_mapped_special_token(self):
        end = SpecialSymbol("eos")
        model = LookupModel(
            tables=({(): {1: 0.1, 2: 0.9}},),
            pieces={1: b"a", 2: end},
        )
        stream = Phase3StreamState(
            model,
            ClosedPrefixCommitter({b"a": 1}),
            special_to_domain={end: 2},
        )
        converter = Phase3Converter(
            model,
            ClosedPrefixCommitter({b"a": 10}),
            DeterministicAssigner({99: 1.0}),
            ConversionConfig(theta=0.0, tree_width=2, beam_limit=2, max_depth=1),
            stream.resolve_status,
            special_to_main={end: 20},
        )

        result, token_ids, generated = generate_top1_main_tokens(
            converter,
            stream,
            {10: b"a", 20: end},
            max_tokens=4,
            sampling_seed=0,
            sampling_temperature=1.0,
        )

        self.assertEqual(token_ids, (20,))
        self.assertEqual(generated, b"")
        self.assertEqual(result.termination_reason, "special_token")
        self.assertEqual(result.scored_token_count, 0)

    def test_replay_summarizes_conditional_output_mass_thresholds(self):
        model = LookupModel(
            tables=({(): {1: 0.7, 2: 0.3}},), pieces={1: b"a", 2: b"b"}
        )
        stream = Phase3StreamState(model, ClosedPrefixCommitter({b"a": 1}))
        converter = Phase3Converter(
            model,
            ClosedPrefixCommitter({b"a": 10}),
            DeterministicAssigner({99: 1.0}),
            ConversionConfig(
                theta=0.0,
                tree_width=2,
                beam_limit=2,
                max_depth=1,
                top_k=1,
            ),
            stream.resolve_status,
        )

        result = replay_main_tokens(converter, stream, [(10, b"a")])

        self.assertAlmostEqual(result.min_conditional_output_mass, 0.7)
        self.assertAlmostEqual(result.conditional_output_mass_p10, 0.7)
        self.assertEqual(
            result.conditional_output_mass_below,
            {"0.5": 0, "0.6": 0, "0.7": 0, "0.8": 1},
        )
        self.assertEqual(
            result.first_below_conditional_output_mass,
            {"0.5": None, "0.6": None, "0.7": None, "0.8": 1},
        )

    def test_generation_retries_low_mass_with_fallback_converter(self):
        model = LookupModel(
            tables=({(): {1: 0.6, 2: 0.4}},), pieces={1: b"a", 2: b"b"}
        )
        stream = Phase3StreamState(
            model, ClosedPrefixCommitter({b"a": 1, b"b": 2})
        )
        primary = Phase3Converter(
            model,
            ClosedPrefixCommitter({b"a": 10, b"b": 11}),
            DeterministicAssigner({99: 1.0}),
            ConversionConfig(
                theta=0.0, tree_width=2, beam_limit=2, max_depth=1, top_k=1
            ),
            stream.resolve_status,
        )
        fallback = Phase3Converter(
            model,
            primary.committer,
            primary.assigner,
            ConversionConfig(
                theta=0.0, tree_width=2, beam_limit=2, max_depth=1, top_k=2
            ),
            stream.resolve_status,
        )

        result, token_ids, _ = generate_top1_main_tokens(
            primary,
            stream,
            {10: b"a", 11: b"b"},
            max_tokens=1,
            fallback_converter=fallback,
            fallback_threshold=0.7,
        )

        self.assertEqual(token_ids, (10,))
        self.assertEqual(result.fallback_count, 1)
        self.assertAlmostEqual(result.steps[0].primary_conditional_output_mass, 0.6)
        self.assertAlmostEqual(result.steps[0].conditional_output_mass, 1.0)
        self.assertEqual(result.steps[0].logical_forwards, 2)

    def test_generation_retries_empty_distribution_even_with_zero_threshold(self):
        model = LookupModel(
            tables=({(): {1: 0.6, 2: 0.4}},), pieces={1: b"a", 2: b"b"}
        )
        stream = Phase3StreamState(
            model, ClosedPrefixCommitter({b"a": 1, b"b": 2})
        )
        primary = Phase3Converter(
            model,
            ClosedPrefixCommitter({b"a": 10}),
            DeterministicAssigner({99: 1.0}),
            ConversionConfig(
                theta=0.0, tree_width=2, beam_limit=2, max_depth=1, top_k=1
            ),
            lambda beam: BeamStatus.IMPOSSIBLE,
        )
        fallback = Phase3Converter(
            model,
            primary.committer,
            primary.assigner,
            ConversionConfig(
                theta=0.0, tree_width=2, beam_limit=2, max_depth=1, top_k=2
            ),
            lambda beam: (
                BeamStatus.SELECTED if beam.pending == b"a" else BeamStatus.IMPOSSIBLE
            ),
        )

        result, token_ids, _ = generate_top1_main_tokens(
            primary,
            stream,
            {10: b"a"},
            max_tokens=1,
            fallback_converter=fallback,
        )

        self.assertEqual(token_ids, (10,))
        self.assertEqual(result.fallback_count, 1)
        self.assertEqual(result.termination_reason, "max_tokens")

    def test_generation_reports_empty_candidates_after_fallback(self):
        model = LookupModel(tables=({(): {1: 1.0}},), pieces={1: b"a"})
        stream = Phase3StreamState(model, ClosedPrefixCommitter({b"a": 1}))
        converter = Phase3Converter(
            model,
            ClosedPrefixCommitter({b"a": 10}),
            DeterministicAssigner({99: 1.0}),
            ConversionConfig(
                theta=0.0, tree_width=2, beam_limit=2, max_depth=1, top_k=1
            ),
            lambda beam: BeamStatus.IMPOSSIBLE,
        )

        result, token_ids, _ = generate_top1_main_tokens(
            converter,
            stream,
            {10: b"a"},
            max_tokens=1,
            fallback_converter=converter,
        )

        self.assertEqual(token_ids, ())
        self.assertEqual(result.termination_reason, "empty_candidates")


if __name__ == "__main__":
    unittest.main()
