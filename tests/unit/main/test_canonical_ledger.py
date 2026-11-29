from __future__ import annotations

import unittest

from mm_infer.main.canonical_ledger import CanonicalLedger
from mm_infer.main.commit import make_token_commit_event
from mm_infer.protocol import stable_token_sequence_hash


class CanonicalLedgerTest(unittest.TestCase):
    def test_request_wide_append_and_idempotent_retry(self) -> None:
        ledger = CanonicalLedger()
        first = make_token_commit_event(
            request_id="req-a",
            token_ids=[7, 8],
            step_id=1,
            dispatch_id=10,
            tokens_to_advance=1,
        )
        second = make_token_commit_event(
            request_id="req-a",
            token_ids=[9],
            step_id=2,
            dispatch_id=11,
            tokens_to_advance=1,
        )

        self.assertFalse(ledger.append(first).duplicate)
        duplicate = ledger.append(first)
        self.assertTrue(duplicate.duplicate)
        self.assertEqual(duplicate.canonical_index_before, 0)
        self.assertEqual(duplicate.canonical_index_after, 2)
        append = ledger.append(second)
        late_duplicate = ledger.append(first)

        self.assertEqual(append.canonical_index_before, 2)
        self.assertEqual(append.canonical_index_after, 3)
        self.assertEqual(late_duplicate.canonical_index_before, 0)
        self.assertEqual(late_duplicate.canonical_index_after, 2)
        self.assertEqual(ledger.token_ids, (7, 8, 9))
        self.assertEqual(
            ledger.output_hash, stable_token_sequence_hash((7, 8, 9))
        )

    def test_retry_with_changed_payload_fails_closed(self) -> None:
        ledger = CanonicalLedger()
        original = make_token_commit_event(
            request_id="req-a",
            token_ids=[7],
            step_id=1,
            dispatch_id=10,
            tokens_to_advance=1,
        )
        changed = make_token_commit_event(
            request_id="req-a",
            token_ids=[8],
            step_id=1,
            dispatch_id=10,
            tokens_to_advance=1,
        )
        ledger.append(original)

        with self.assertRaisesRegex(ValueError, "payload changed"):
            ledger.append(changed)


if __name__ == "__main__":
    unittest.main()
