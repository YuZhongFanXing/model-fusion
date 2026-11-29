import unittest
from unittest.mock import Mock

from mm_infer.llama_cpp import BranchStateStore, build_candidate_fusion, LlamaCppPhase3Session


def response(*scores):
    return {"completion_probabilities": [
        {"id": 1, "logprob": -1.0,
         "top_logprobs": [{"id": 1, "logprob": value}]}
        for value in scores
    ]}


class LlamaCppIntegrityTest(unittest.TestCase):
    def test_session_keeps_main_and_domain_token_spaces_separate(self):
        main, base, domain = Mock(), Mock(), Mock()
        for worker in (main, base, domain):
            worker.score_tokens.return_value = response(-1)
        session = LlamaCppPhase3Session.create(main, base, domain)
        session.open([100], domain_prompt_token_ids=[200])
        main.score_tokens.assert_called_once_with([100], top_k=32)
        base.score_tokens.assert_called_once_with([200], top_k=32)
        domain.score_tokens.assert_called_once_with([200], top_k=32)
        session.commit("root", [100, 101], accepted_domain_token_ids=[200, 201, 202])
        main.score_tokens.assert_called_with([100, 101], top_k=32)
        base.score_tokens.assert_called_with([200, 201, 202], top_k=32)
        domain.score_tokens.assert_called_with([200, 201, 202], top_k=32)

    def test_session_requires_explicit_domain_prefix(self):
        session = LlamaCppPhase3Session.create(Mock(), Mock(), Mock())
        with self.assertRaises(TypeError):
            session.open([100])

    def test_rejects_distributions_from_different_generation_steps(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            build_candidate_fusion(response(-1), response(-1, -2), response(-3))

    def test_single_position_delta(self):
        result = build_candidate_fusion(response(-1), response(-2), response(-0.5))
        self.assertEqual(result.sparse_diff_by_token, {1: 1.5})

    def test_child_snapshot_is_materialized_before_restore(self):
        worker = Mock()
        worker.restore_state.return_value = {}
        store = BranchStateStore(worker)
        store.save(0, "root")
        store.fork(0, "root", "child")
        worker.save_state.assert_called_with(0, "phase3-child.bin")
        store.restore(0, "child")
        worker.restore_state.assert_called_with(0, "phase3-child.bin")

    def test_failed_save_does_not_register_child(self):
        worker = Mock()
        store = BranchStateStore(worker, {"root"})
        worker.save_state.side_effect = RuntimeError("disk failure")
        with self.assertRaises(RuntimeError):
            store.fork(0, "root", "child")
        self.assertNotIn("child", store.snapshots)
