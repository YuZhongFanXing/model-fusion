import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from mm_infer.llama_cpp.domain_runner import create_domain_runner
from mm_infer.llama_cpp.tree_rounds import LlamaCppTreeRounds


class DomainRunnerTest(unittest.TestCase):
    def test_formal_runner_uses_injected_rounds_and_cleans_request(self):
        setup = Mock(width=2, depth=2)
        setup.main_pieces = {1: b"a"}
        def make_session(request_id, main_ids, rounds):
            self.assertIsInstance(rounds, LlamaCppTreeRounds)
            rounds.open(request_id, [99])
            return SimpleNamespace(rounds=rounds)
        setup.make_session.side_effect = make_session
        base, domain = Mock(), Mock()
        runner = create_domain_runner(setup=setup, base=base, domain=domain,
                                      max_model_len=100)
        runner.add_request("r", [1])
        rounds = runner.sessions["r"].rounds
        self.assertEqual(rounds.prefixes["r"], [99])
        runner.abort_request("r")
        self.assertNotIn("r", rounds.prefixes)
        base.request.assert_not_called()
        domain.request.assert_not_called()
