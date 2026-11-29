from __future__ import annotations

import unittest

from mm_infer.protocol import (
    CanonicalCommit,
    CanonicalIdentity,
    ContractViolation,
    EnginePhase,
    EngineProgress,
    EngineRole,
    OperationKind,
    Phase2RequestOracle,
    PromptViewIdentity,
    RequestTarget,
    SparseDiff,
    SubQueryHandoff,
    TargetPhase,
    VerificationDiffBundle,
    VerificationDiffPosition,
    VerificationPositionKind,
    stable_token_sequence_hash,
)


class Phase2ContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.view = PromptViewIdentity(
            request_id="req-a",
            subquery_id=0,
            revision=1,
            view_id="view-a",
        )
        self.oracle = Phase2RequestOracle(self.view)
        self.oracle.record_open_or_ack(OperationKind.OPEN, payload_hash="open")
        self.oracle.record_open_or_ack(OperationKind.ACK, payload_hash="ack")

    def canonical(self, index: int = 0) -> CanonicalIdentity:
        return CanonicalIdentity(self.view, index)

    def progress(
        self,
        role: EngineRole,
        phase: EnginePhase,
        tokens: int,
        epoch: int = 0,
    ) -> EngineProgress:
        return EngineProgress(
            canonical=self.canonical(),
            engine_role=role,
            phase=phase,
            num_computed_tokens=tokens,
            progress_epoch=epoch,
        )

    @staticmethod
    def diff() -> SparseDiff:
        return SparseDiff(
            mode="tfs_corrected_delta",
            score_space="log_probs",
            token_ids=[3],
            deltas=[0.5],
            mask_token_count=1,
            payload_bytes=8,
        )

    def ready_for_diff(self, *, canonical_index: int = 0) -> CanonicalIdentity:
        canonical = self.canonical(canonical_index)
        for role in EngineRole:
            self.oracle.observe_progress(
                EngineProgress(
                    canonical=canonical,
                    engine_role=role,
                    phase=EnginePhase.WARMING,
                    num_computed_tokens=10,
                    progress_epoch=0,
                ),
                payload_hash=f"{role.value}-warming-{canonical_index}",
            )
            self.oracle.observe_progress(
                EngineProgress(
                    canonical=canonical,
                    engine_role=role,
                    phase=EnginePhase.LOGITS_READY,
                    num_computed_tokens=100,
                    progress_epoch=0,
                ),
                payload_hash=f"{role.value}-ready-{canonical_index}",
            )
        return canonical

    def test_canonical_commit_advances_by_final_token_list_length(self) -> None:
        commit = CanonicalCommit(
            canonical_before=self.canonical(7),
            dispatch_id=4,
            token_ids=(11, 12, 13),
            payload_hash="commit-payload",
        )

        self.assertEqual(commit.canonical_after, self.canonical(10))
        with self.assertRaisesRegex(ValueError, "empty canonical commit"):
            CanonicalCommit(
                canonical_before=self.canonical(10),
                dispatch_id=5,
                token_ids=(),
                payload_hash="empty-active",
            )
        terminal = CanonicalCommit(
            canonical_before=self.canonical(10),
            dispatch_id=5,
            token_ids=(),
            payload_hash="empty-terminal",
            finished=True,
        )
        self.assertEqual(terminal.canonical_after, self.canonical(10))

    def test_subquery_handoff_preserves_request_wide_canonical_index(self) -> None:
        next_view = PromptViewIdentity("req-a", 1, 1, "view-b")
        handoff = SubQueryHandoff(
            previous_view=self.view,
            next_view=next_view,
            canonical_index=128,
            source_output_token_count=128,
            source_output_hash="output-hash",
        )
        self.assertEqual(handoff.next_view.subquery_id, 1)
        with self.assertRaisesRegex(ValueError, "global canonical index"):
            SubQueryHandoff(
                previous_view=self.view,
                next_view=next_view,
                canonical_index=128,
                source_output_token_count=127,
                source_output_hash="output-hash",
            )

    def test_verification_bundle_requires_k_targets_and_one_bonus(self) -> None:
        proposal = (10, 20)
        positions = (
            VerificationDiffPosition(
                0,
                VerificationPositionKind.TARGET,
                stable_token_sequence_hash(()),
                self.diff(),
            ),
            VerificationDiffPosition(
                1,
                VerificationPositionKind.TARGET,
                stable_token_sequence_hash(proposal[:1]),
                self.diff(),
            ),
            VerificationDiffPosition(
                2,
                VerificationPositionKind.BONUS,
                stable_token_sequence_hash(proposal),
                self.diff(),
            ),
        )
        bundle = VerificationDiffBundle(
            canonical=self.canonical(),
            dispatch_id=9,
            proposal_token_ids=proposal,
            proposal_hash=stable_token_sequence_hash(proposal),
            positions=positions,
        )
        self.assertEqual(len(bundle.positions), 3)
        with self.assertRaisesRegex(ValueError, "every target and bonus"):
            VerificationDiffBundle(
                canonical=self.canonical(),
                dispatch_id=9,
                proposal_token_ids=proposal,
                proposal_hash=stable_token_sequence_hash(proposal),
                positions=positions[:-1],
            )

    def test_normal_decode_is_a_bonus_only_verification_bundle(self) -> None:
        bundle = VerificationDiffBundle(
            canonical=self.canonical(),
            dispatch_id=1,
            proposal_token_ids=(),
            proposal_hash=stable_token_sequence_hash(()),
            positions=(
                VerificationDiffPosition(
                    0,
                    VerificationPositionKind.BONUS,
                    stable_token_sequence_hash(()),
                    self.diff(),
                ),
            ),
        )
        self.assertEqual(bundle.positions[0].position_kind, VerificationPositionKind.BONUS)

    def test_open_and_ack_are_idempotent(self) -> None:
        oracle = Phase2RequestOracle(self.view)
        self.assertTrue(
            oracle.record_open_or_ack(OperationKind.OPEN, payload_hash="open")
        )
        self.assertFalse(
            oracle.record_open_or_ack(OperationKind.OPEN, payload_hash="open")
        )
        with self.assertRaisesRegex(ContractViolation, "payload changed") as raised:
            oracle.record_open_or_ack(OperationKind.OPEN, payload_hash="other")
        self.assertEqual(raised.exception.error_code, "IdempotencyConflict")

    def test_ack_before_open_is_rejected(self) -> None:
        oracle = Phase2RequestOracle(self.view)
        with self.assertRaises(ContractViolation) as raised:
            oracle.record_open_or_ack(OperationKind.ACK, payload_hash="ack")
        self.assertEqual(raised.exception.error_code, "AckBeforeOpen")

    def test_progress_allows_monotonic_phase_and_tokens(self) -> None:
        self.assertTrue(
            self.oracle.observe_progress(
                self.progress(EngineRole.BASE, EnginePhase.WARMING, 10),
                payload_hash="base-warming",
            )
        )
        self.assertTrue(
            self.oracle.observe_progress(
                self.progress(EngineRole.BASE, EnginePhase.WARM_READY, 100),
                payload_hash="base-ready",
            )
        )

    def test_progress_rejects_stale_epoch_and_allows_preempt_restart(self) -> None:
        self.oracle.observe_progress(
            self.progress(EngineRole.BASE, EnginePhase.WARMING, 10, epoch=1),
            payload_hash="warming-1",
        )
        self.oracle.observe_progress(
            self.progress(EngineRole.BASE, EnginePhase.LOGITS_READY, 100, epoch=1),
            payload_hash="ready-1",
        )
        with self.assertRaises(ContractViolation) as raised:
            self.oracle.observe_progress(
                self.progress(EngineRole.BASE, EnginePhase.WARMING, 0, epoch=0),
                payload_hash="stale",
            )
        self.assertEqual(raised.exception.error_code, "StaleProgressEpoch")
        self.assertTrue(
            self.oracle.observe_progress(
                self.progress(EngineRole.BASE, EnginePhase.WARMING, 0, epoch=2),
                payload_hash="preempt-2",
            )
        )

    def test_new_epoch_cannot_claim_ready_without_rewarming(self) -> None:
        self.oracle.observe_progress(
            self.progress(EngineRole.BASE, EnginePhase.WARMING, 10),
            payload_hash="warming",
        )
        self.oracle.observe_progress(
            self.progress(EngineRole.BASE, EnginePhase.WARM_READY, 100),
            payload_hash="ready",
        )
        with self.assertRaises(ContractViolation) as raised:
            self.oracle.observe_progress(
                self.progress(EngineRole.BASE, EnginePhase.LOGITS_READY, 10, epoch=1),
                payload_hash="invalid-preempt",
            )
        self.assertEqual(raised.exception.error_code, "InvalidPreemptProgress")

    def test_old_revision_is_rejected(self) -> None:
        old_view = PromptViewIdentity("req-a", 0, 0, "view-old")
        progress = EngineProgress(
            canonical=CanonicalIdentity(old_view, 0),
            engine_role=EngineRole.BASE,
            phase=EnginePhase.WARMING,
            num_computed_tokens=1,
            progress_epoch=0,
        )
        with self.assertRaises(ContractViolation) as raised:
            self.oracle.observe_progress(progress, payload_hash="old")
        self.assertEqual(raised.exception.error_code, "StalePromptViewRevision")

    def test_target_rejects_stale_and_conflicting_epochs(self) -> None:
        target = RequestTarget(self.canonical(), TargetPhase.WARM, 100, 2)
        self.assertTrue(self.oracle.set_target(target, payload_hash="target-2"))
        self.assertFalse(self.oracle.set_target(target, payload_hash="target-2"))
        with self.assertRaises(ContractViolation) as stale:
            self.oracle.set_target(
                RequestTarget(self.canonical(), TargetPhase.WARM, 50, 1),
                payload_hash="target-1",
            )
        self.assertEqual(stale.exception.error_code, "StaleTargetEpoch")
        with self.assertRaises(ContractViolation) as conflict:
            self.oracle.set_target(
                RequestTarget(self.canonical(), TargetPhase.DECODE, 101, 2),
                payload_hash="changed",
            )
        self.assertEqual(conflict.exception.error_code, "IdempotencyConflict")

    def test_diff_requires_both_engines_logits_ready(self) -> None:
        self.oracle.observe_progress(
            self.progress(EngineRole.BASE, EnginePhase.WARMING, 10),
            payload_hash="base-warming",
        )
        self.oracle.observe_progress(
            self.progress(EngineRole.BASE, EnginePhase.LOGITS_READY, 100),
            payload_hash="base",
        )
        with self.assertRaises(ContractViolation) as raised:
            self.oracle.accept_diff(
                canonical=self.canonical(), dispatch_id=1, payload_hash="diff"
            )
        self.assertEqual(raised.exception.error_code, "DiffBeforeLogitsReady")
        self.oracle.observe_progress(
            self.progress(EngineRole.DOMAIN_MODEL, EnginePhase.WARMING, 10),
            payload_hash="domain-warming",
        )
        self.oracle.observe_progress(
            self.progress(EngineRole.DOMAIN_MODEL, EnginePhase.LOGITS_READY, 100),
            payload_hash="domain",
        )
        self.assertTrue(
            self.oracle.accept_diff(
                canonical=self.canonical(), dispatch_id=1, payload_hash="diff"
            )
        )
        self.assertEqual(
            self.oracle.progress_by_engine[EngineRole.BASE].phase,
            EnginePhase.WAITING_COMMIT,
        )
        self.assertFalse(
            self.oracle.accept_diff(
                canonical=self.canonical(), dispatch_id=1, payload_hash="diff"
            )
        )

    def test_commit_is_idempotent_and_rejects_index_gap(self) -> None:
        for role in EngineRole:
            self.oracle.observe_progress(
                self.progress(role, EnginePhase.WARMING, 10),
                payload_hash=f"{role.value}-warming",
            )
            self.oracle.observe_progress(
                self.progress(role, EnginePhase.LOGITS_READY, 100),
                payload_hash=f"{role.value}-ready",
            )
        canonical = self.canonical()
        self.oracle.accept_diff(
            canonical=canonical,
            dispatch_id=1,
            payload_hash="diff-1",
        )
        self.assertTrue(
            self.oracle.commit(
                canonical=canonical,
                dispatch_id=1,
                token_ids=(42,),
                payload_hash="commit-42",
            )
        )
        self.assertFalse(
            self.oracle.commit(
                canonical=canonical,
                dispatch_id=1,
                token_ids=(42,),
                payload_hash="commit-42",
            )
        )
        self.assertFalse(
            self.oracle.accept_diff(
                canonical=canonical,
                dispatch_id=1,
                payload_hash="diff-1",
            )
        )
        with self.assertRaises(ContractViolation) as missing_diff:
            self.oracle.commit(
                canonical=self.canonical(1),
                dispatch_id=1,
                token_ids=(43,),
                payload_hash="reused-dispatch",
            )
        self.assertEqual(missing_diff.exception.error_code, "CommitBeforeDiff")
        self.assertFalse(
            self.oracle.record_open_or_ack(
                OperationKind.OPEN,
                payload_hash="open",
            )
        )
        with self.assertRaises(ContractViolation) as raised:
            self.oracle.commit(
                canonical=CanonicalIdentity(self.view, 2),
                dispatch_id=2,
                token_ids=(43,),
                payload_hash="gap",
            )
        self.assertEqual(raised.exception.error_code, "CanonicalIndexGap")

    def test_oracle_commits_multiple_tokens_as_one_idempotent_append(self) -> None:
        canonical = self.ready_for_diff()
        self.oracle.accept_diff(
            canonical=canonical,
            dispatch_id=3,
            payload_hash="diff-3",
        )
        self.assertTrue(
            self.oracle.commit(
                canonical=canonical,
                dispatch_id=3,
                token_ids=(41, 42, 43),
                payload_hash="commit-3",
            )
        )
        self.assertEqual(self.oracle.canonical_index, 3)
        self.assertFalse(
            self.oracle.commit(
                canonical=canonical,
                dispatch_id=3,
                token_ids=(41, 42, 43),
                payload_hash="commit-3",
            )
        )
        with self.assertRaises(ContractViolation) as conflict:
            self.oracle.commit(
                canonical=canonical,
                dispatch_id=3,
                token_ids=(41, 99, 43),
                payload_hash="commit-conflict",
            )
        self.assertEqual(conflict.exception.error_code, "IdempotencyConflict")

    def test_cancel_and_timeout_are_terminal(self) -> None:
        self.assertTrue(self.oracle.terminate("cancelled"))
        self.assertFalse(self.oracle.terminate("cancelled"))
        with self.assertRaises(ContractViolation) as conflict:
            self.oracle.terminate("timeout")
        self.assertEqual(conflict.exception.error_code, "TerminalConflict")
        with self.assertRaises(ContractViolation) as terminal:
            self.oracle.set_target(
                RequestTarget(self.canonical(), TargetPhase.WARM, 10, 1),
                payload_hash="late",
            )
        self.assertEqual(terminal.exception.error_code, "RequestTerminal")


if __name__ == "__main__":
    unittest.main()
