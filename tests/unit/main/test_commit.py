from __future__ import annotations

import unittest

from mm_infer.main.commit import MainTokenCommitEvent, make_token_commit_event


class CommitEventTest(unittest.TestCase):
    def test_make_token_commit_event_fields(self) -> None:
        event = make_token_commit_event(
            request_id="req-1",
            token_ids=[10, 20, 30],
            step_id=5,
            dispatch_id=2,
            tokens_to_advance=3,
        )
        self.assertEqual(event.request_id, "req-1")
        self.assertEqual(event.token_ids, [10, 20, 30])
        self.assertEqual(event.step_id, 5)
        self.assertEqual(event.dispatch_id, 2)
        self.assertEqual(event.tokens_to_advance, 3)
        self.assertGreater(event.created_at_s, 0)

    def test_make_token_commit_event_empty_tokens(self) -> None:
        event = make_token_commit_event(
            request_id="req-2",
            token_ids=[],
            step_id=1,
            dispatch_id=1,
            tokens_to_advance=0,
        )
        self.assertEqual(event.token_ids, [])
        self.assertEqual(event.tokens_to_advance, 0)

    def test_event_is_frozen(self) -> None:
        event = make_token_commit_event(
            request_id="req-1",
            token_ids=[1, 2],
            step_id=1,
            dispatch_id=1,
            tokens_to_advance=2,
        )
        with self.assertRaises(AttributeError):
            event.request_id = "changed"

    def test_event_token_ids_are_immutable(self) -> None:
        event = make_token_commit_event(
            request_id="req-1",
            token_ids=[1, 2],
            step_id=1,
            dispatch_id=1,
            tokens_to_advance=2,
        )
        with self.assertRaises((TypeError, AttributeError)):
            event.token_ids.append(3)

    def test_none_step_and_dispatch_ids(self) -> None:
        event = make_token_commit_event(
            request_id="req-1",
            token_ids=[1],
            step_id=None,
            dispatch_id=None,
            tokens_to_advance=1,
        )
        self.assertIsNone(event.step_id)
        self.assertIsNone(event.dispatch_id)

    def test_negative_token_id_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative"):
            make_token_commit_event(
                request_id="req-1",
                token_ids=[1, -1],
                step_id=1,
                dispatch_id=1,
                tokens_to_advance=1,
            )


if __name__ == "__main__":
    unittest.main()
