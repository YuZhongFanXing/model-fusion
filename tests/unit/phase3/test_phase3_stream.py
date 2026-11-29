import unittest

from mm_infer.phase3_validation import (
    Beam,
    BeamStatus,
    ClosedPrefixCommitter,
    ConversionConfig,
    DeterministicAssigner,
    LookupModel,
    Phase3Converter,
    Phase3StreamState,
    SpecialSymbol,
)


class Phase3StreamStateTest(unittest.TestCase):
    def test_fixed_token_boundary_does_not_retokenize_prompt_tail(self):
        class PrefixSensitiveCommitter:
            def first_token(self, pending, prefix=b""):
                return 1 if pending.startswith(b"x") and prefix == b"" else None

            def first_token_closed(self, pending, prefix=b""):
                return self.first_token(pending, prefix)

            def pretoken_tail(self, history):
                return history[-1:]

        model = LookupModel(tables=({(): {1: 1.0}},), pieces={1: b"x"})
        stream = Phase3StreamState(
            model,
            PrefixSensitiveCommitter(),
            initial_history=b".",
            fixed_token_boundary=True,
        )

        update = stream.append_main(b"x")

        self.assertEqual(update.committed_domain_tokens, (1,))
        self.assertEqual(stream.committed_symbols, ())

    def test_fixed_boundary_retains_generated_tail_for_split_utf8_token(self):
        class SplitUtf8Committer:
            def first_token(self, pending, prefix=b""):
                if pending.startswith(b" \xe8\xbf") and prefix == b"":
                    return 1
                if (
                    pending.startswith(b"\xb7\xe4\xbda0")
                    and prefix == b" \xe8\xbf"
                ):
                    return 2
                return None

            def first_token_closed(self, pending, prefix=b""):
                return self.first_token(pending, prefix)

            def pretoken_tail(self, history):
                return history

        model = LookupModel(
            tables=({(): {1: 1.0}, (1,): {2: 1.0}},),
            pieces={1: b" \xe8\xbf", 2: b"\xb7"},
        )
        stream = Phase3StreamState(
            model,
            SplitUtf8Committer(),
            initial_history=b"prompt.",
            fixed_token_boundary=True,
        )

        first = stream.append_main(b" \xe8\xbf\xb7")
        update = stream.append_main(b"\xe4\xbda0")

        self.assertEqual(first.committed_domain_tokens, (1,))
        self.assertEqual(update.committed_domain_tokens, (2,))
        self.assertEqual(stream.domain_prefix, (1, 2))
        self.assertEqual(stream.domain_history, b" \xe8\xbf\xb7")
        self.assertEqual(stream.committed_symbols, tuple(b"\xe4\xbda0"))

    @staticmethod
    def _tree_model(two_models=False):
        domain = {
            (): {1: 0.6, 2: 0.4},
            (1,): {3: 1.0},
            (2,): {4: 1.0},
        }
        tables = (domain, domain) if two_models else (domain,)
        return LookupModel(
            tables=tables,
            pieces={1: b"a", 2: b"b", 3: b"x", 4: b"y"},
        )

    @staticmethod
    def _converter(model, stream, *, top_k=8):
        return Phase3Converter(
            model=model,
            committer=ClosedPrefixCommitter({b"ax": 100, b"by": 101}),
            assigner=DeterministicAssigner({999: 1.0}),
            status_resolver=stream.resolve_status,
            config=ConversionConfig(
                theta=0.0,
                tau=0.0,
                tree_width=2,
                beam_limit=2,
                max_depth=2,
                top_k=top_k,
            ),
        )

    def test_partial_main_commit_marks_and_prunes_divergent_branch(self):
        model = self._tree_model()
        stream = Phase3StreamState(
            model,
            ClosedPrefixCommitter({b"ax": 5}),
        )
        converter = self._converter(model, stream)
        converter.convert(stream.roots())

        update = stream.append_main(b"a")

        children = {beam.path[-1]: beam for beam in stream.root.children}
        self.assertEqual(update.committed_domain_tokens, ())
        self.assertEqual(children[1].status, BeamStatus.SELECTED)
        self.assertEqual(children[2].status, BeamStatus.IMPOSSIBLE)
        self.assertIsNone(children[2].children)
        self.assertEqual(update.invalidated_cached_nodes, 1)

    def test_compatible_token_ids_follow_observed_main_prefix(self):
        model = self._tree_model()
        stream = Phase3StreamState(
            model,
            ClosedPrefixCommitter({b"ax": 5}),
        )
        stream.append_main(b"a")

        self.assertEqual(stream.compatible_token_ids(stream.root), (1,))
        selected = Beam(
            path=(1,), pending=b"", mass=(0.6,), symbols=(ord("a"),)
        )
        self.assertEqual(stream.compatible_token_ids(selected), ())

    def test_one_main_token_can_commit_two_cached_domain_tokens(self):
        model = self._tree_model()
        stream = Phase3StreamState(
            model,
            ClosedPrefixCommitter(
                {b"a": 1, b"b": 2, b"x": 3, b"y": 4}
            ),
        )
        converter = self._converter(model, stream)
        converter.convert(stream.roots())

        update = stream.append_main(b"ax")

        self.assertEqual(update.committed_domain_tokens, (1, 3))
        self.assertFalse(update.rebuilt)
        self.assertEqual(stream.domain_prefix, (1, 3))
        self.assertEqual(stream.committed_symbols, ())
        self.assertEqual(stream.root.path, (1, 3))
        self.assertEqual(stream.root.mass, (1.0,))

    def test_dual_model_rebase_normalizes_each_model_mass(self):
        model = self._tree_model(two_models=True)
        stream = Phase3StreamState(
            model,
            ClosedPrefixCommitter({b"a": 1}),
        )
        converter = self._converter(model, stream)
        converter.convert(stream.roots())

        update = stream.append_main(b"a")

        self.assertEqual(update.committed_domain_tokens, (1,))
        self.assertEqual(stream.root.mass, (1.0, 1.0))
        self.assertEqual(stream.root.children[0].mass, (1.0, 1.0))

    def test_dual_model_zero_mass_branch_is_counted_as_rebuild(self):
        model = LookupModel(
            tables=({(): {1: 1.0}}, {(): {2: 1.0}}),
            pieces={1: b"a", 2: b"b"},
        )
        stream = Phase3StreamState(
            model,
            ClosedPrefixCommitter({b"a": 1}),
        )
        converter = Phase3Converter(
            model,
            ClosedPrefixCommitter({b"aa": 100, b"bb": 101}),
            DeterministicAssigner({999: 1.0}),
            ConversionConfig(
                theta=0.0,
                tau=0.0,
                tree_width=2,
                beam_limit=2,
                max_depth=1,
                top_k=2,
            ),
            stream.resolve_status,
        )
        converter.convert(stream.roots())

        update = stream.append_main(b"a")

        self.assertEqual(update.committed_domain_tokens, (1,))
        self.assertEqual(update.rebuild_events, 1)
        self.assertTrue(update.rebuilt)
        self.assertIsNone(stream.root.children)

    def test_missing_canonical_branch_rebuilds_tree(self):
        model = LookupModel(
            tables=({(): {1: 0.9, 2: 0.1}},),
            pieces={1: b"a", 2: b"b"},
        )
        stream = Phase3StreamState(
            model,
            ClosedPrefixCommitter({b"b": 2}),
        )
        converter = Phase3Converter(
            model=model,
            committer=ClosedPrefixCommitter({b"a": 100, b"b": 101}),
            assigner=DeterministicAssigner({999: 1.0}),
            status_resolver=stream.resolve_status,
            config=ConversionConfig(
                theta=0.0,
                tree_width=2,
                beam_limit=2,
                max_depth=1,
                top_k=1,
            ),
        )
        converter.convert(stream.roots())

        update = stream.append_main(b"b")

        self.assertTrue(update.rebuilt)
        self.assertEqual(update.rebuild_events, 1)
        self.assertEqual(stream.rebuild_count, 1)
        self.assertEqual(stream.domain_prefix, (2,))
        self.assertEqual(stream.committed_symbols, ())
        self.assertEqual(update.committed_domain_tokens, (2,))
        self.assertIsNone(stream.root.children)

    def test_rebuild_is_independent_of_prior_forward_history(self):
        model = LookupModel(
            tables=({(): {1: 1.0}},),
            pieces={1: b"a", 2: b"b"},
        )
        committer = ClosedPrefixCommitter({b"b": 2})
        with_history = Phase3StreamState(model, committer)
        without_history = Phase3StreamState(model, committer)
        converter = Phase3Converter(
            model=model,
            committer=ClosedPrefixCommitter({b"a": 100}),
            assigner=DeterministicAssigner({999: 1.0}),
            status_resolver=with_history.resolve_status,
            config=ConversionConfig(
                theta=0.0,
                tree_width=2,
                beam_limit=2,
                max_depth=1,
                top_k=1,
            ),
        )
        converter.convert(with_history.roots())

        first = with_history.append_main(b"b")
        second = without_history.append_main(b"b")

        self.assertTrue(first.rebuilt)
        self.assertTrue(second.rebuilt)
        self.assertEqual(with_history.domain_prefix, without_history.domain_prefix)
        self.assertEqual(with_history.committed_symbols, without_history.committed_symbols)
        self.assertEqual(with_history.root.path, without_history.root.path)
        self.assertEqual(with_history.root.mass, without_history.root.mass)
        self.assertIsNone(with_history.root.children)
        self.assertIsNone(without_history.root.children)

    def test_one_main_append_reports_each_rebuild_event(self):
        model = LookupModel(
            tables=({(): {1: 1.0}, (1,): {2: 1.0}},),
            pieces={1: b"a", 2: b"b"},
        )
        stream = Phase3StreamState(
            model,
            ClosedPrefixCommitter({b"a": 1, b"b": 2}),
        )

        update = stream.append_main(b"ab")

        self.assertEqual(update.committed_domain_tokens, (1, 2))
        self.assertEqual(update.rebuild_events, 2)
        self.assertEqual(stream.rebuild_count, 2)

    def test_shared_special_symbol_commits_mapped_domain_token(self):
        end = SpecialSymbol("END_OF_TURN")
        model = LookupModel(
            tables=({(): {9: 1.0}},),
            pieces={9: end},
        )
        stream = Phase3StreamState(
            model,
            ClosedPrefixCommitter({}),
            special_to_domain={end: 9},
        )
        converter = Phase3Converter(
            model=model,
            committer=ClosedPrefixCommitter({}),
            assigner=DeterministicAssigner({999: 1.0}),
            status_resolver=stream.resolve_status,
            config=ConversionConfig(tree_width=2, beam_limit=2, max_depth=1),
        )
        converter.convert(stream.roots())

        update = stream.append_main(end)

        self.assertEqual(update.committed_domain_tokens, (9,))
        self.assertEqual(stream.domain_prefix, (9,))
        self.assertEqual(stream.committed_symbols, ())

    def test_unmapped_special_symbol_is_consumed_and_rebuilds_at_boundary(self):
        end = SpecialSymbol("UNMAPPED_END")
        model = LookupModel(
            tables=({(): {1: 1.0}},),
            pieces={1: b"a"},
        )
        stream = Phase3StreamState(
            model,
            ClosedPrefixCommitter({b"a": 1}),
            initial_history=b"old context",
        )

        update = stream.append_main(end)

        self.assertEqual(update.committed_domain_tokens, ())
        self.assertTrue(update.rebuilt)
        self.assertEqual(stream.committed_symbols, ())
        self.assertEqual(stream.domain_history, b"")

    def test_mapped_special_symbol_resets_domain_byte_history(self):
        end = SpecialSymbol("END_OF_TURN")
        model = LookupModel(
            tables=({(): {9: 1.0}},),
            pieces={9: end},
        )
        stream = Phase3StreamState(
            model,
            ClosedPrefixCommitter({}),
            special_to_domain={end: 9},
            initial_history=b"old context",
        )

        update = stream.append_main(end)

        self.assertEqual(update.committed_domain_tokens, (9,))
        self.assertEqual(stream.domain_history, b"")

    def test_special_symbol_closes_bytes_before_domain_special_commit(self):
        end = SpecialSymbol("END_OF_TURN")
        model = LookupModel(
            tables=({(): {1: 1.0}, (1,): {9: 1.0}},),
            pieces={1: b"x", 9: end},
        )
        stream = Phase3StreamState(
            model,
            ClosedPrefixCommitter({b"xy": 1}),
            special_to_domain={end: 9},
        )
        converter = Phase3Converter(
            model=model,
            committer=ClosedPrefixCommitter({b"xy": 100}),
            assigner=DeterministicAssigner({999: 1.0}),
            status_resolver=stream.resolve_status,
            config=ConversionConfig(
                theta=0.0,
                tau=0.0,
                tree_width=2,
                beam_limit=2,
                max_depth=2,
            ),
        )
        converter.convert(stream.roots())
        first = stream.append_main(b"x")

        update = stream.append_main(end)

        self.assertEqual(first.committed_domain_tokens, ())
        self.assertEqual(update.committed_domain_tokens, (1, 9))
        self.assertEqual(stream.domain_prefix, (1, 9))
        self.assertEqual(stream.committed_symbols, ())
