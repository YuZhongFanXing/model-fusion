import math
import unittest

from mm_infer.grpc.codec import phase3_dist_from_wire, phase3_dist_to_wire
from mm_infer.grpc.generated import domain_data_plane_pb2 as dpb
from mm_infer.protocol import Phase3MassLedger, SparseMainVocabDist
from mm_infer.protocol.phase3 import Phase3RoleWork, Phase3WorkSnapshot


class Phase3ProtocolTest(unittest.TestCase):
    def test_sparse_main_vocab_dist_round_trips_two_rows_and_ledgers(self):
        domain = Phase3MassLedger(1.0, 0.7, 0.01, 0.02, 0.2, 0.07, 0.03, 0.03, 0.01)
        base = Phase3MassLedger(1.0, 0.8, 0.0, 0.04, 0.1, 0.06, 0.02, 0.03, 0.01)
        original = SparseMainVocabDist(
            token_ids=[10, 20],
            domain_logprobs=[math.log(0.75), math.log(0.25)],
            base_logprobs=[math.log(0.4), math.log(0.6)],
            domain_ledger=domain,
            base_ledger=base,
            forward_count=3,
            round_depth=2,
            reached_max_depth=True,
            committer_seconds=0.001,
            assigner_seconds=0.004,
            tree_forward_seconds=0.006,
            payload_ready_seconds=0.007,
            work=Phase3WorkSnapshot(snapshot_index=0, complete=True,
                base=Phase3RoleWork(verification_forwards=1, verification_slots=3),
                domain=Phase3RoleWork(verification_forwards=2, verification_slots=7)),
        )

        restored = phase3_dist_from_wire(phase3_dist_to_wire(original))

        self.assertEqual(restored.token_ids, [10, 20])
        self.assertEqual(restored.forward_count, 3)
        self.assertEqual(restored.round_depth, 2)
        self.assertTrue(restored.reached_max_depth)
        self.assertAlmostEqual(restored.committer_seconds, 0.001)
        self.assertAlmostEqual(restored.assigner_seconds, 0.004)
        self.assertAlmostEqual(restored.tree_forward_seconds, 0.006)
        self.assertAlmostEqual(restored.payload_ready_seconds, 0.007)
        self.assertEqual(restored.work, original.work)
        for actual, expected in zip(
            restored.domain_logprobs, original.domain_logprobs, strict=True
        ):
            self.assertAlmostEqual(actual, expected, places=6)
        for actual, expected in zip(
            restored.base_logprobs, original.base_logprobs, strict=True
        ):
            self.assertAlmostEqual(actual, expected, places=6)
        self.assertEqual(restored.domain_ledger, domain)
        self.assertEqual(restored.base_ledger, base)

    def test_phase1_wire_may_omit_phase3_payload(self):
        result = dpb.DomainStepResult(request_id="req")

        self.assertFalse(result.HasField("sparse_main_vocab_dist"))

    def test_rejects_mismatched_model_rows(self):
        ledger = Phase3MassLedger(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        with self.assertRaisesRegex(ValueError, "equal length"):
            SparseMainVocabDist(
                token_ids=[10, 20],
                domain_logprobs=[0.0],
                base_logprobs=[0.0, 0.0],
                domain_ledger=ledger,
                base_ledger=ledger,
                forward_count=0,
            )

    def test_rejects_invalid_mass_ledger(self):
        with self.assertRaisesRegex(ValueError, "finite and non-negative"):
            Phase3MassLedger(
                1.0, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            )
        with self.assertRaisesRegex(ValueError, "breakdown"):
            Phase3MassLedger(
                1.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.08, 0.04, 0.0
            )


if __name__ == "__main__":
    unittest.main()
