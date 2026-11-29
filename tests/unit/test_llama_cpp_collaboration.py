import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mm_infer.llama_cpp.collaboration import LlamaCppCollaboration


class CollaborationTest(unittest.TestCase):
    def make_controller(self):
        main, runner = Mock(), Mock()
        session = Mock()
        runner.sessions = {"r": session}
        runner.context_for.return_value = [1, 2]
        main.candidates.return_value = [{"token_id": 7}]
        return LlamaCppCollaboration(main, runner, weight=0.5)

    @patch("mm_infer.main.fusion.phase3_dist_to_sparse_diff")
    def test_canonical_diff_is_applied_before_sampling_and_commit(self, convert):
        convert.return_value = SimpleNamespace(token_ids=[7, 8], deltas=[2.0, -4.0])
        controller = self.make_controller()
        controller.score("r", [1, 2])
        convert.assert_called_once_with(
            controller.runner.sessions["r"].build_payload.return_value.to_protocol.return_value)
        controller.main.generate.assert_called_once_with(
            [1, 2], max_tokens=1, n_probs=1, logit_bias=[[7, 1.0], [8, -2.0]])
        controller.runner.commit_tokens.assert_called_once_with("r", (7,))
        self.assertEqual((controller.steps, controller.biased_steps), (1, 1))

    def test_divergent_prefix_fails_before_model_execution(self):
        controller = self.make_controller()
        with self.assertRaisesRegex(RuntimeError, "diverged"):
            controller.score("r", [9])
        controller.main.generate.assert_not_called()
        controller.runner.commit_tokens.assert_not_called()

    @patch("mm_infer.main.fusion.phase3_dist_to_sparse_diff")
    def test_http_failure_does_not_commit(self, convert):
        convert.return_value = SimpleNamespace(token_ids=[7], deltas=[1.0])
        controller = self.make_controller()
        controller.main.generate.side_effect = TimeoutError("server unavailable")
        with self.assertRaises(TimeoutError):
            controller.score("r", [1, 2])
        controller.runner.commit_tokens.assert_not_called()
        self.assertEqual(controller.steps, 0)
