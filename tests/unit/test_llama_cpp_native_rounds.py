import unittest
from unittest.mock import Mock

from mm_infer.llama_cpp.native_rounds import NativeLlamaTreeRounds


class NativeTreeRoundsTest(unittest.TestCase):
    def make_rounds(self):
        base, domain = Mock(), Mock()
        row = {"token_ids": [7, 8], "logits": [2.0, 1.0], "log_normalizer": 3.0}
        for worker in (base, domain):
            worker.score_tree.return_value = {"rows": [row, row]}
        rounds = NativeLlamaTreeRounds(base=base, domain=domain)
        rounds.open("r", [100, 200])
        return rounds, base, domain

    def test_tree_columns_and_commit_use_resident_request_state(self):
        rounds, base, domain = self.make_rounds()
        d, b = rounds.round_topks("r", 3, domain_paths=[(), (5,)], base_paths=[(), (5,)])
        self.assertEqual(d.token_ids, ((7, 8), (7, 8)))
        self.assertEqual(b.log_normalizers, (3.0, 3.0))
        for worker in (base, domain):
            worker.score_tree.assert_called_once_with("r", [100, 200], [(), (5,)], 64)
        rounds.commit("r", [5])
        self.assertEqual(rounds.prefixes["r"], [100, 200, 5])
        for worker in (base, domain):
            worker.commit.assert_called_once_with("r", [5])
            worker.generate.assert_not_called()
        rounds.abort_request("r")
        self.assertNotIn("r", rounds.prefixes)
        base.abort.assert_called_once_with("r")
        domain.abort.assert_called_once_with("r")

    def test_failed_physical_commit_does_not_publish_logical_progress(self):
        rounds, base, domain = self.make_rounds()
        domain.commit.side_effect = RuntimeError("worker lost")
        with self.assertRaisesRegex(RuntimeError, "worker lost"):
            rounds.commit("r", [5])
        self.assertEqual(rounds.prefixes["r"], [100, 200])
        with self.assertRaisesRegex(RuntimeError, 'fenced'):
            rounds.round_topks('r', 1, domain_paths=[()], base_paths=[()])
        rounds.abort_request("r")
        base.abort.assert_called_once_with("r")
        domain.abort.assert_called_once_with("r")

    def test_path_identity_mismatch_fails_before_either_worker(self):
        rounds, base, domain = self.make_rounds()
        with self.assertRaisesRegex(ValueError, "path mismatch"):
            rounds.round_topks("r", 0, domain_paths=[(5,)], base_paths=[(6,)])
        base.score_tree.assert_not_called()
        domain.score_tree.assert_not_called()

    def test_physical_budget_uses_auxiliary_tokens_before_tree_and_commit(self):
        rounds, base, domain = self.make_rounds()
        rounds.auxiliary_context = 3
        with self.assertRaisesRegex(ValueError, 'tree exceeds physical context'):
            rounds.round_topks('r', 0, domain_paths=[(5,)], base_paths=[(5,)])
        base.score_tree.assert_not_called()
        domain.score_tree.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'commit exceeds physical context'):
            rounds.commit('r', [5])
        self.assertEqual(rounds.prefixes['r'], [100, 200])
        base.commit.assert_not_called()
        domain.commit.assert_not_called()

    def test_inflight_callback_runs_after_both_forwards_are_submitted(self):
        rounds, base, domain = self.make_rounds()
        events = []
        base.score_tree.side_effect = lambda *args: (
            events.append("base"), {"rows": [
                {"token_ids": [7, 8], "logits": [2.0, 1.0], "log_normalizer": 3.0},
                {"token_ids": [7, 8], "logits": [2.0, 1.0], "log_normalizer": 3.0},
            ]}
        )[1]
        domain.score_tree.side_effect = lambda *args: (
            events.append("domain"), {"rows": [
                {"token_ids": [7, 8], "logits": [2.0, 1.0], "log_normalizer": 3.0},
                {"token_ids": [7, 8], "logits": [2.0, 1.0], "log_normalizer": 3.0},
            ]}
        )[1]

        rounds.round_topks(
            "r", 0, domain_paths=[(), (5,)], base_paths=[(), (5,)],
            on_inflight=lambda: events.append("inflight"))
        self.assertIn("inflight", events)
        self.assertIn("base", events)
        self.assertIn("domain", events)
