from __future__ import annotations
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mm_infer.domain.phase3_hub import (
    DualTreeVerifyAdapter,
    Phase3HubSession,
    TreeProposal,
)
from mm_infer.protocol.phase3 import ColumnTopKResult
from mm_infer.protocol.compact_tree_layout import build_compact_tree


def make_result(rid, round_id, first_token):
    return ColumnTopKResult(
        request_id=rid,
        round_id=round_id,
        token_ids=((first_token, 4), (first_token + 1, 5)),
        logits=((-0.5, -1.5), (-0.6, -1.6)),
        log_normalizers=(1.0, 1.0),
    )


class FakeRounds:
    width = 2
    depth = 2

    def __init__(self):
        self.calls = []

    def build_tree(self, paths):
        return build_compact_tree(paths, width=max(1, len(paths)), depth=self.depth)

    def round_topks(self, rid, round_id, *, domain_paths, base_paths):
        self.calls.append((rid, round_id, domain_paths, base_paths))
        return make_result(rid, round_id, 10), make_result(rid, round_id, 20)

    def commit(self, rid, tokens, *, finished=False):
        self.calls.append(("commit", rid, tokens))


class FakeStream:
    def __init__(self):
        self.domain_prefix = ()


class DualTreeVerifyAdapterTest(unittest.TestCase):
    def make(self):
        rounds = FakeRounds()
        adapter = DualTreeVerifyAdapter(
            rounds=rounds, token_pieces={}, request_id="r1"
        )
        stream = FakeStream()
        adapter.bind_stream(stream)
        return adapter, rounds, stream

    def test_row_pairing_follows_path_order(self):
        adapter, rounds, stream = self.make()
        out = adapter.next_distributions([(1, 2), (3,)])
        self.assertEqual(len(out), 2)
        for row in out:
            self.assertEqual(len(row), 2)  # (domain, base)
        dom0 = dict(out[0][0])
        dom1 = dict(out[1][0])
        self.assertIn(10, dom0)  # domain rows come from first result set
        self.assertIn(11, dom1)

    def test_preferred_path_occupies_last_forward_first_column(self):
        adapter, rounds, _ = self.make()
        calls = []

        def verify(rid, round_id, *, domain_paths, base_paths, **kwargs):
            calls.append((domain_paths, base_paths, kwargs))
            result = lambda offset: ColumnTopKResult(
                request_id=rid, round_id=round_id,
                token_ids=tuple(((path[0] if path else 0) + offset,) for path in domain_paths),
                logits=tuple((0.0,) for _ in domain_paths),
                log_normalizers=tuple(0.0 for _ in domain_paths),
            )
            if "on_inflight" in kwargs:
                kwargs["on_inflight"]()
            return result(0), result(100)
        rounds.round_topks = verify
        fired = []
        paths = [(1,), (), (3,), (4,), (5,)]
        masses = [(0.8, 0.9), (1.0, 1.0), (0.2, 0.2),
                  (0.1, 0.1), (0.3, 0.3)]
        with patch("mm_infer.domain.phase3_hub.advanced_tree_compression_enabled", return_value=True):
            out = adapter.next_distributions(
                paths, beam_masses=masses, on_inflight=lambda: fired.append(1))
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[-1][0], ((1,), (5,)))
        self.assertTrue(all(domain == base for domain, base, _ in calls))
        self.assertEqual(fired, [1])
        self.assertEqual([next(iter(row[0])) for row in out], [1, 0, 3, 4, 5])
        self.assertEqual([next(iter(row[1])) for row in out], [101, 100, 103, 104, 105])

    def test_preferred_path_preserves_nonempty_alignment_with_empty_beam(self):
        adapter, rounds, _ = self.make()
        batches = []

        def verify(rid, round_id, *, domain_paths, base_paths):
            batches.append(domain_paths)
            return make_result(rid, round_id, 10), make_result(rid, round_id, 20)
        rounds.round_topks = verify
        with patch("mm_infer.domain.phase3_hub.advanced_tree_compression_enabled", return_value=True):
            adapter.next_distributions(
                [(), (1,), (2,), (3,)],
                beam_masses=[(1.0, 1.0), (0.8, 0.9), (0.2, 0.2), (0.1, 0.1)])
        self.assertEqual(batches[-1][0], (1,))

    def test_ancestry_groups_before_chunking_and_restores_converter_rows(self):
        adapter, rounds, _ = self.make()
        rounds.depth = 3
        calls = []
        inflight = []
        paths = [(9, 1), (4, 1), (9, 2), (4, 2),
                 (9, 3), (4, 3), (9, 4)]
        masses = [(0.1, 0.1), (0.2, 0.2), (0.3, 0.3),
                  (0.4, 0.4), (0.5, 0.5), (0.6, 0.6), (1.0, 1.0)]

        def verify(rid, round_id, *, domain_paths, base_paths, **kwargs):
            calls.append((domain_paths, base_paths, "on_inflight" in kwargs))
            if "on_inflight" in kwargs:
                kwargs["on_inflight"]()
                inflight.append(round_id)
            def result(offset):
                return ColumnTopKResult(
                    request_id=rid, round_id=round_id,
                    token_ids=tuple((paths.index(path) + offset,) for path in domain_paths),
                    logits=tuple((0.0,) for _ in domain_paths),
                    log_normalizers=tuple(0.0 for _ in domain_paths),
                )
            return result(0), result(100)

        rounds.round_topks = verify
        with patch("mm_infer.domain.phase3_hub.advanced_tree_compression_enabled", return_value=True):
            out = adapter.next_distributions(
                paths, beam_masses=masses, on_inflight=lambda: None)
        self.assertEqual([batch[0] for batch in calls],
                         [((9, 2), (9, 1)), ((4, 3), (4, 2)),
                          ((4, 1),), ((9, 4), (9, 3))])
        self.assertEqual(inflight, [0])
        self.assertTrue(all(domain == base for domain, base, _ in calls))
        self.assertEqual([next(iter(row[0])) for row in out], list(range(len(paths))))
        self.assertEqual([next(iter(row[1])) for row in out],
                         list(range(100, 100 + len(paths))))

    def test_ancestor_terminal_does_not_displace_preferred_descendant(self):
        adapter, rounds, _ = self.make()
        rounds.depth = 3
        batches = []
        def verify(rid, round_id, *, domain_paths, base_paths):
            batches.append(domain_paths)
            return make_result(rid, round_id, 10), make_result(rid, round_id, 20)
        rounds.round_topks = verify
        with patch("mm_infer.domain.phase3_hub.advanced_tree_compression_enabled", return_value=True):
            adapter.next_distributions(
                [(7,), (7, 3), (2,), (8,)],
                beam_masses=[(0.1, 0.1), (1.0, 1.0),
                             (0.8, 0.8), (0.3, 0.3)])
        self.assertEqual(batches[-1][0], (7, 3))

    def test_flag_off_keeps_original_chunk_and_column_order(self):
        adapter, rounds, _ = self.make()
        paths = [(1,), (2,), (3,), (4,)]
        with patch("mm_infer.domain.phase3_hub.advanced_tree_compression_enabled", return_value=False):
            adapter.next_distributions(
                paths, beam_masses=[(1.0, 1.0), (0.1, 0.1),
                                    (0.2, 0.2), (0.3, 0.3)])
        self.assertEqual([call[2] for call in rounds.calls],
                         [((1,), (2,)), ((3,), (4,))])

    def test_no_verification_is_shared_between_engines(self):
        adapter, rounds, _ = self.make()
        adapter.next_distributions([(1,), (2,)])
        rid, round_id, dp, bp = rounds.calls[0]
        self.assertEqual(dp, bp)  # same domain-path tree verified on both
        self.assertEqual(round_id, 0)

    def test_second_propose_requires_verification(self):
        adapter, rounds, _ = self.make()
        adapter.propose([(1,)])
        with self.assertRaises(RuntimeError):
            adapter.propose([(2,)])

    def test_matching_column_deterministic_and_prefix_exact(self):
        adapter, _, _ = self.make()
        proposal = adapter.propose([(5, 6), (5, 7)])
        self.assertEqual(adapter.matching_column((5, 6)), 0)
        self.assertEqual(adapter.matching_column((5,)), 0)  # shared first token
        self.assertEqual(adapter.matching_column((5, 7)), 1)
        self.assertIsNone(adapter.matching_column((9,)))

    def test_payload_gen_protocol_ordering(self):
        """build_payload drives plan->distributions in coroutine order."""
        adapter, rounds, _ = self.make()

        class FakeConverter:
            class model:  # noqa: N801
                forward_seconds = 0.0
                forward_calls = 0

            def convert_gen(self, roots, *, context, prefix):
                plan = yield  # prime
                self.model  # noqa: B018
                distributions = yield plan
                distributions = yield plan
                return object()

        conv = FakeConverter()
        hub = Phase3HubSession(
            converter=conv, stream=None, rounds=rounds, adapter=adapter
        )
        sent = []

        def gen_stub(*, context, prefix):
            def g():
                beams = [SimpleNamespace(mass=(0.5, 0.5)) for _ in range(2)]
                yield (1, beams, [(1,), (2,)], None, None)  # plan
                yield (1, beams, [(3,), (4,)], None, None)
                return "DONE"
            return g()

        hub.payload_gen = gen_stub
        result = hub.build_payload()
        self.assertEqual(result, "DONE")
        self.assertEqual(len(rounds.calls), 2)


if __name__ == "__main__":
    unittest.main()
