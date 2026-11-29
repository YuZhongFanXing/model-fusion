from __future__ import annotations

import unittest

from mm_infer.domain.passive_runner import PassiveDomainRunner, PassiveExecutionError


class PassiveDomainRunnerTest(unittest.TestCase):
    def make_runner(self, vocab_size: int = 100, max_model_len: int = 64) -> PassiveDomainRunner:
        return PassiveDomainRunner(
            vocab_size=vocab_size,
            argmax_offset=1,
            max_model_len=max_model_len,
        )

    def test_add_request_creates_state(self) -> None:
        runner = self.make_runner()
        runner.add_request("req-1", [1, 2, 3])
        self.assertTrue(runner.has_request("req-1"))

    def test_add_duplicate_request_raises(self) -> None:
        runner = self.make_runner()
        runner.add_request("req-1", [1, 2])
        with self.assertRaises(PassiveExecutionError):
            runner.add_request("req-1", [3, 4])

    def test_add_empty_prompt_raises(self) -> None:
        runner = self.make_runner()
        with self.assertRaises(PassiveExecutionError):
            runner.add_request("req-1", [])

    def test_add_exceeds_max_model_len_raises(self) -> None:
        runner = self.make_runner(max_model_len=4)
        with self.assertRaises(PassiveExecutionError):
            runner.add_request("req-1", [1, 2, 3, 4, 5])

    def test_forward_capture_logits_returns_logits(self) -> None:
        runner = self.make_runner(vocab_size=50)
        runner.add_request("req-1", [10, 20])
        trace = runner.forward_capture_logits("req-1")
        self.assertEqual(trace.request_id, "req-1")
        self.assertEqual(len(trace.captured_logits), 50)
        self.assertIsNotNone(trace.local_argmax_token_id)

    def test_forward_unknown_request_raises(self) -> None:
        runner = self.make_runner()
        with self.assertRaises(PassiveExecutionError):
            runner.forward_capture_logits("nonexistent")

    def test_advance_with_external_tokens(self) -> None:
        runner = self.make_runner()
        runner.add_request("req-1", [1, 2])
        trace = runner.advance_with_external_tokens("req-1", [3, 4], finished=False)
        self.assertEqual(trace.request_id, "req-1")
        self.assertEqual(trace.committed_token_ids, [3, 4])
        self.assertFalse(trace.finished)
        self.assertEqual(runner.context_for("req-1"), [1, 2, 3, 4])

    def test_advance_empty_token_ids_raises(self) -> None:
        runner = self.make_runner()
        runner.add_request("req-1", [1, 2])
        with self.assertRaises(PassiveExecutionError):
            runner.advance_with_external_tokens("req-1", [], finished=False)

    def test_advance_exceeds_max_model_len_raises(self) -> None:
        runner = self.make_runner(max_model_len=4)
        runner.add_request("req-1", [1, 2])
        with self.assertRaises(PassiveExecutionError):
            runner.advance_with_external_tokens("req-1", [3, 4, 5], finished=False)

    def test_advance_finished_removes_request(self) -> None:
        runner = self.make_runner()
        runner.add_request("req-1", [1, 2])
        trace = runner.advance_with_external_tokens("req-1", [3], finished=True)
        self.assertTrue(trace.finished)
        self.assertFalse(runner.has_request("req-1"))

    def test_abort_removes_request(self) -> None:
        runner = self.make_runner()
        runner.add_request("req-1", [1, 2])
        runner.abort_request("req-1")
        self.assertFalse(runner.has_request("req-1"))

    def test_abort_nonexistent_request_noop(self) -> None:
        runner = self.make_runner()
        runner.abort_request("nonexistent")

    def test_close_clears_all_requests(self) -> None:
        runner = self.make_runner()
        runner.add_request("req-1", [1])
        runner.add_request("req-2", [2])
        runner.close()
        self.assertFalse(runner.has_request("req-1"))
        self.assertFalse(runner.has_request("req-2"))

    def test_logits_deterministic_for_same_context(self) -> None:
        runner = self.make_runner(vocab_size=50)
        runner.add_request("req-1", [10, 20])
        trace1 = runner.forward_capture_logits("req-1")
        trace2 = runner.forward_capture_logits("req-1")
        self.assertEqual(trace1.captured_logits, trace2.captured_logits)

    def test_context_returns_copy(self) -> None:
        runner = self.make_runner()
        runner.add_request("req-1", [1, 2])
        ctx = runner.context_for("req-1")
        ctx.append(999)
        self.assertEqual(runner.context_for("req-1"), [1, 2])


if __name__ == "__main__":
    unittest.main()
