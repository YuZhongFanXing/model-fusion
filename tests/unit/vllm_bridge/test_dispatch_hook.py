from __future__ import annotations

from dataclasses import dataclass, replace
import unittest
from types import SimpleNamespace
from unittest import mock

from mm_infer.config.schema import PromptViewConfig
from mm_infer.domain.runtime import DomainRuntime
from mm_infer.main.lifecycle import MainRequestLifecycleManager, MainRequestOpenInfo
from mm_infer.main.async_diff import AsyncDiffKey
from mm_infer.main.commit import make_token_commit_event
from mm_infer.main.dispatch import MainDispatchRegistry
from mm_infer.protocol import AdvanceBatchResultMessage, SparseDiff
from mm_infer.vllm_bridge import commit_hook, dispatch_hook, fusion_hook, lifecycle_hook


@dataclass
class _ReplaceableSchedulerOutput:
    mm_infer_dispatch_id: int = 0
    mm_infer_step_id: int = 0


class DispatchHookTerminalCoordinationTest(unittest.TestCase):
    def setUp(self) -> None:
        self._clear_coordinator()

    def tearDown(self) -> None:
        self._clear_coordinator()

    def test_scheduler_terminal_cancels_reserved_next_slice(self) -> None:
        session = SimpleNamespace()
        manager = SimpleNamespace()
        job = (session, manager, "req-a", 2, 22, 1, True)
        dispatch_hook._COORDINATOR_LAST_EXPECTS_COMMIT["req-a"] = True
        dispatch_hook._COORDINATOR_LAST_KEY["req-a"] = (1, 11)
        dispatch_hook._COORDINATOR_BATCHES[(2, 22)] = {
            "jobs": [job],
            "missing": {"req-a"},
            "previous_events": {},
            "expected_commits": {"req-a": (1, 11)},
            "terminal_finish_reasons": {},
        }
        runtime = SimpleNamespace(
            store=SimpleNamespace(
                publish_cancelled=mock.Mock(return_value=True)
            ),
            submit=mock.Mock(),
        )
        event = make_token_commit_event(
            request_id="req-a",
            token_ids=[7],
            step_id=1,
            dispatch_id=11,
            tokens_to_advance=1,
        )

        with mock.patch.object(
            dispatch_hook, "versioned_async_runtime", return_value=runtime
        ):
            joined = dispatch_hook.record_coordinated_commit(
                event,
                terminal=True,
                finish_reason="stop",
            )

        self.assertTrue(joined)
        runtime.store.publish_cancelled.assert_called_once_with(
            AsyncDiffKey("req-a", 2, 22)
        )
        submitted = runtime.submit.call_args.args
        self.assertIs(submitted[0], dispatch_hook._versioned_async_run_batch)
        self.assertEqual(submitted[1], [job])
        self.assertEqual(submitted[2], {"req-a": event})
        self.assertEqual(submitted[3], {"req-a": "stop"})
        marker = dispatch_hook._COORDINATOR_PRECOMMITTED["req-a"]
        self.assertFalse(marker["done"].is_set())
        dispatch_hook._complete_precommitted_terminal("req-a")
        self.assertEqual(
            dispatch_hook.take_precommitted_terminal("req-a"), "finished"
        )

    def test_dispatch_identity_survives_ngram_gpu_dataclass_replace(self) -> None:
        registry = MainDispatchRegistry()
        scheduler_output = _ReplaceableSchedulerOutput()
        record = registry.register(
            scheduler_output=scheduler_output,
            request_ids=["req-a"],
            diffs_by_request_id={},
            step_id=13,
        )
        assert record is not None

        copied = replace(scheduler_output)
        metadata = registry.metadata_for(copied)

        self.assertEqual(metadata.dispatch_id, record.dispatch_id)
        self.assertEqual(metadata.step_id, 13)

    def test_domain_batch_requires_final_commit_drain(self) -> None:
        manager = SimpleNamespace(
            session_for=lambda request_id: object()
            if request_id == "domain-request"
            else None
        )
        scheduler_output = SimpleNamespace(
            num_scheduled_tokens={"main-request": 1, "domain-request": 1}
        )

        with mock.patch.object(
            dispatch_hook,
            "current_main_request_lifecycle_manager",
            return_value=manager,
        ):
            self.assertTrue(
                dispatch_hook.requires_scheduler_final_commit_drain(
                    scheduler_output=scheduler_output
                )
            )
            self.assertFalse(
                dispatch_hook.requires_scheduler_final_commit_drain(
                    scheduler_output=SimpleNamespace(
                        num_scheduled_tokens={"main-request": 1}
                    )
                )
            )

    def test_scheduler_proposal_is_forwarded_without_reconstruction(self) -> None:
        diff = SparseDiff(
            mode="tfs_corrected_delta",
            score_space="log_probs",
            token_ids=[1],
            deltas=[0.5],
            mask_token_count=1,
            payload_bytes=8,
        )
        result = SimpleNamespace(
            sparse_diff=diff,
            verification_bundle=None,
            main_cache_report=None,
            domain_cache_report=None,
            error_code=None,
            error_message="",
        )
        session = SimpleNamespace(
            infer_is_generate_step=mock.Mock(return_value=True),
            run_step=mock.Mock(return_value=result),
            update_main_cache_observation=mock.Mock(),
        )
        manager = SimpleNamespace(
            session_for=lambda request_id: session
            if request_id == "req-a"
            else None,
            abort_request=mock.Mock(),
        )
        scheduler_output = SimpleNamespace(
            num_scheduled_tokens={"req-a": 4},
            scheduled_spec_decode_tokens={"req-a": [71, 72, 73]},
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[],
                num_computed_tokens=[],
            ),
        )

        with (
            mock.patch.object(
                dispatch_hook,
                "current_main_request_lifecycle_manager",
                return_value=manager,
            ),
            mock.patch.dict(
                "os.environ",
                {
                    "MM_INFER_ACCELERATION_MODE": "reference",
                    "MM_INFER_PHASE1_ASYNC_DISPATCH": "0",
                },
                clear=False,
            ),
        ):
            self.assertTrue(
                dispatch_hook._register_from_lifecycle_sessions(
                    scheduler_output=scheduler_output
                )
            )

        self.assertEqual(
            session.run_step.call_args.kwargs["proposal_token_ids"],
            (71, 72, 73),
        )
        dispatch_hook.get_main_dispatch_registry().clear()

    def test_scheduler_proposal_requires_k_plus_one_scheduled_tokens(self) -> None:
        session = SimpleNamespace(
            infer_is_generate_step=mock.Mock(return_value=True),
            update_main_cache_observation=mock.Mock(),
        )
        manager = SimpleNamespace(session_for=lambda _request_id: session)
        scheduler_output = SimpleNamespace(
            num_scheduled_tokens={"req-a": 3},
            scheduled_spec_decode_tokens={"req-a": [71, 72, 73]},
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[],
                num_computed_tokens=[],
            ),
        )

        with (
            mock.patch.object(
                dispatch_hook,
                "current_main_request_lifecycle_manager",
                return_value=manager,
            ),
            mock.patch.dict(
                "os.environ",
                {
                    "MM_INFER_ACCELERATION_MODE": "reference",
                    "MM_INFER_PHASE1_ASYNC_DISPATCH": "0",
                },
                clear=False,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "schedule width mismatch"):
                dispatch_hook._register_from_lifecycle_sessions(
                    scheduler_output=scheduler_output
                )

    def test_gpu_worker_proposal_rendezvous_uses_trimmed_exact_width(self) -> None:
        result = SimpleNamespace(
            sparse_diff=SparseDiff(
                mode="tfs_corrected_delta",
                score_space="log_probs",
                token_ids=[1],
                deltas=[0.5],
                mask_token_count=1,
                payload_bytes=8,
            ),
            verification_bundle=object(),
            error_code=None,
        )
        session = SimpleNamespace(domain_client=object(), domain_id="gas")
        manager = SimpleNamespace()
        runtime = SimpleNamespace(
            store=SimpleNamespace(publish_diff=mock.Mock(return_value=True))
        )
        job = (session, manager, "req-a", 7, 9, 4, True, None)
        dispatch_hook._reserve_worker_proposal(
            step_id=7,
            dispatch_id=9,
            request_id="req-a",
            capacity=3,
        )
        dispatch_hook.publish_worker_proposals(
            step_id=7,
            dispatch_id=9,
            proposals_by_request={"req-a": (71, 72)},
        )

        with (
            mock.patch.object(
                dispatch_hook, "versioned_async_runtime", return_value=runtime
            ),
            mock.patch.object(
                dispatch_hook,
                "advance_domain_batch_transaction",
                side_effect=lambda items: _completed_transaction({"req-a": result}),
            ) as advance_batch,
        ):
            transaction = dispatch_hook._versioned_async_run_batch([job], {})
            operation = next(transaction)
            try:
                transaction.send(operation.result(timeout=1))
            except StopIteration:
                pass
            else:
                self.fail("dispatch did not complete")

        item = advance_batch.call_args.args[0][0]
        self.assertEqual(item.proposal_token_ids, (71, 72))
        self.assertEqual(item.tokens_to_advance, 3)

    def test_fusion_extracts_real_tokens_from_gpu_metadata(self) -> None:
        scheduler_output = SimpleNamespace(
            scheduled_spec_decode_tokens={
                "req-a": [-1, -1, -1],
                "req-b": [],
            }
        )
        metadata = SimpleNamespace(
            num_draft_tokens=[2, 0],
            draft_token_ids=[71, 72],
        )

        proposals = fusion_hook._exact_proposals_from_vllm(
            scheduler_output=scheduler_output,
            request_ids=["req-a", "req-b"],
            spec_decode_metadata=metadata,
        )

        self.assertEqual(proposals, {"req-a": (71, 72), "req-b": ()})

    @staticmethod
    def _clear_coordinator() -> None:
        dispatch_hook._COORDINATOR_LAST_EXPECTS_COMMIT.clear()
        dispatch_hook._COORDINATOR_LAST_KEY.clear()
        dispatch_hook._COORDINATOR_BATCHES.clear()
        dispatch_hook._COORDINATOR_COMMITS.clear()
        dispatch_hook._COORDINATOR_LEGACY_REQUESTS.clear()
        dispatch_hook._COORDINATOR_LEGACY_COMMIT_FAILURES.clear()
        dispatch_hook._COORDINATOR_PRECOMMITTED.clear()
        dispatch_hook._FAILED_REQUESTS.clear()
        dispatch_hook._WORKER_PROPOSAL_CAPACITIES.clear()
        dispatch_hook._WORKER_PROPOSAL_EVENTS.clear()
        dispatch_hook._WORKER_PROPOSALS.clear()


if __name__ == "__main__":
    unittest.main()


def _completed_transaction(value):
    if False:
        yield
    return value


class _RecordingDomainRuntime(DomainRuntime):
    def __init__(self) -> None:
        super().__init__(domain_id="domain-a", tokenizer_id="tok", max_model_len=32)
        self.advance_entries = []

    def advance_batch(self, batch):
        self.advance_entries.extend(batch.entries)
        return super().advance_batch(batch)


class LegacyCanonicalCommitIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        DispatchHookTerminalCoordinationTest._clear_coordinator()
        dispatch_hook.get_main_dispatch_registry().clear()
        self.runtime = _RecordingDomainRuntime()
        self.manager = MainRequestLifecycleManager(
            domain_client=self.runtime,
            domain_id="domain-a",
            block_size=4,
            protocol_version=3,
            domain_context_limit=32,
            prompt_view_config=PromptViewConfig(
                enabled=True,
                policy="head_tail_v1",
                policy_version=1,
                head_tokens=8,
                generation_reserve_cap=8,
                safety_margin_tokens=1,
                omission_marker="[omitted]",
                overflow_behavior="strict_error",
            ),
            omission_marker_token_ids=(99,),
        )
        for request_id in ("req-a", "req-b"):
            event = self.manager.open_request(MainRequestOpenInfo(
                request_id=request_id,
                model_name="domain-model",
                tokenizer_id="tok",
                prompt_token_ids=[1, 2, 3],
                max_completion_tokens=8,
            ))
            self.assertTrue(event.accepted)

    def tearDown(self) -> None:
        DispatchHookTerminalCoordinationTest._clear_coordinator()
        dispatch_hook.get_main_dispatch_registry().clear()
        self.runtime.close()

    def _schedule(self, request_ids):
        return SimpleNamespace(
            num_scheduled_tokens={rid: 3 for rid in request_ids},
            scheduled_spec_decode_tokens={},
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
        )

    def _commit(self, scheduler_output, request_id, token, *, finished=False):
        output = SimpleNamespace(
            request_id=request_id,
            new_token_ids=[token],
            finished=finished,
            finish_reason="stop" if finished else None,
        )
        commit_hook.publish_final_from_vllm(
            scheduler_output=scheduler_output,
            engine_core_outputs=SimpleNamespace(outputs=[output]),
        )
        return output

    def _run_route(self, *, async_dispatch):
        with (
            mock.patch.object(dispatch_hook, "current_main_request_lifecycle_manager", return_value=self.manager),
            mock.patch.object(commit_hook, "current_main_request_lifecycle_manager", return_value=self.manager),
            mock.patch.object(lifecycle_hook, "current_main_request_lifecycle_manager", return_value=self.manager),
            mock.patch.object(lifecycle_hook, "_control_plane_client_from_env", return_value=None),
            mock.patch.dict("os.environ", {
                "MM_INFER_ACCELERATION_MODE": "reference",
                "MM_INFER_PHASE1_ASYNC_DISPATCH": "1" if async_dispatch else "0",
            }),
        ):
            first = self._schedule(("req-a", "req-b"))
            dispatch_hook.register_from_vllm(scheduler_output=first)
            for rid in ("req-a", "req-b"):
                self.assertEqual(self.runtime.v3_requests[rid].canonical_index, 0)
                self.assertEqual(len(self.runtime.advance_entries), 2)
            first_key = self.runtime.v3_requests["req-a"].pending_dispatch
            self.assertIsNotNone(first_key)
            self.assertGreater(first_key[1], 0)
            self._commit(first, "req-a", 7)
            self._commit(first, "req-b", 8)
            self.assertEqual(self.runtime.v3_requests["req-a"].pending_dispatch, first_key)
            self.assertEqual(self.runtime.v3_requests["req-a"].canonical_index, 0)
            with self.assertRaisesRegex(RuntimeError, "duplicate coordinated commit"):
                self._commit(first, "req-a", 7)
            second = self._schedule(("req-a", "req-b"))
            dispatch_hook.register_from_vllm(scheduler_output=second)
            self.assertEqual(self.runtime.v3_requests["req-a"].canonical_index, 1)
            self.assertEqual(self.runtime.v3_requests["req-b"].canonical_index, 1)
            self.assertEqual(self.runtime.runner.context_for("req-a")[-1], 7)
            self.assertEqual(self.runtime.runner.context_for("req-b")[-1], 8)
            self.assertEqual([entry.next_step is not None for entry in self.runtime.advance_entries],
                             [True, True, True, True])
            for rid, expected in (("req-a", (7,)), ("req-b", (8,))):
                self.assertEqual(self.manager.session_for(rid).canonical_output_token_ids, expected)
                self.assertEqual(self.manager.session_for(rid).canonical_index, 1)
            self.assertEqual(tuple(self.runtime.advance_entries[2].committed_token_ids), (7,))
            self.assertEqual(tuple(self.runtime.advance_entries[3].committed_token_ids), (8,))
            for rid, token in (("req-a", 9), ("req-b", 10)):
                output = self._commit(second, rid, token, finished=True)
                before = len(self.runtime.advance_entries)
                lifecycle_hook.finish_from_vllm(engine_core_outputs=SimpleNamespace(
                    outputs=[output], finished_requests={rid},
                ))
                self.assertEqual(len(self.runtime.advance_entries), before + 1)
                self.assertTrue(self.runtime.advance_entries[-1].finished)
                self.assertIsNone(self.runtime.advance_entries[-1].next_step)
                self.assertEqual(self.runtime.terminal_requests[rid].canonical_output_token_ids,
                                 (7, 9) if rid == "req-a" else (8, 10))
                self.assertIsNone(self.manager.session_for(rid))
            self.assertEqual(sum(entry.next_step is not None for entry in self.runtime.advance_entries), 4)

    def test_sync_commit_before_next_advance_and_terminal_drain(self):
        self._run_route(async_dispatch=False)

    def test_async_commit_before_next_advance_and_terminal_drain(self):
        self._run_route(async_dispatch=True)

    def test_failed_commit_remains_pending_and_blocks_next_forward(self):
        with (
            mock.patch.object(dispatch_hook, "current_main_request_lifecycle_manager", return_value=self.manager),
            mock.patch.object(commit_hook, "current_main_request_lifecycle_manager", return_value=self.manager),
            mock.patch.dict("os.environ", {
                "MM_INFER_ACCELERATION_MODE": "reference",
                "MM_INFER_PHASE1_ASYNC_DISPATCH": "0",
            }),
        ):
            first = self._schedule(("req-a",))
            dispatch_hook.register_from_vllm(scheduler_output=first)
            self._commit(first, "req-a", 7)
            before = len(self.runtime.advance_entries)
            original = self.runtime.advance_batch

            def reject_commit(batch):
                if batch.entries[0].committed_token_ids:
                    return AdvanceBatchResultMessage(
                        protocol_version=3, domain_id="domain-a",
                        batch_id=batch.batch_id, step_results=[],
                        error_code="CommitRejected", error_message="simulated failure",
                    )
                return original(batch)

            with mock.patch.object(self.runtime, "advance_batch", side_effect=reject_commit):
                with self.assertRaisesRegex(RuntimeError, "CommitRejected"):
                    dispatch_hook.register_from_vllm(scheduler_output=self._schedule(("req-a",)))
            self.assertEqual(len(self.runtime.advance_entries), before)
            self.assertEqual(self.runtime.v3_requests["req-a"].canonical_index, 0)
            self.assertIn("req-a", dispatch_hook._COORDINATOR_COMMITS)
            self.assertTrue(dispatch_hook._COORDINATOR_LAST_EXPECTS_COMMIT["req-a"])
            self.assertIn("req-a", dispatch_hook._COORDINATOR_LEGACY_COMMIT_FAILURES)
            with self.assertRaisesRegex(RuntimeError, "CommitRejected"):
                dispatch_hook.register_from_vllm(scheduler_output=self._schedule(("req-a",)))
            self.assertEqual(len(self.runtime.advance_entries), before)
            self.assertEqual(self.runtime.v3_requests["req-a"].canonical_index, 0)

    def test_combined_ack_failure_poison_blocks_retry_and_terminal(self):
        from dataclasses import replace
        with (
            mock.patch.object(dispatch_hook, "current_main_request_lifecycle_manager", return_value=self.manager),
            mock.patch.object(commit_hook, "current_main_request_lifecycle_manager", return_value=self.manager),
            mock.patch.dict("os.environ", {
                "MM_INFER_ACCELERATION_MODE": "reference",
                "MM_INFER_PHASE1_ASYNC_DISPATCH": "0",
            }),
        ):
            first = self._schedule(("req-a",))
            dispatch_hook.register_from_vllm(scheduler_output=first)
            self._commit(first, "req-a", 7)
            original = self.runtime.advance_batch
            def wrong_ack(batch):
                result = original(batch)
                row = result.step_results[0]
                return replace(result, step_results=[replace(row, canonical=None)])
            with mock.patch.object(self.runtime, "advance_batch", side_effect=wrong_ack):
                with self.assertRaisesRegex(RuntimeError, "CanonicalMismatch"):
                    dispatch_hook.register_from_vllm(scheduler_output=self._schedule(("req-a",)))
            self.assertEqual(self.runtime.v3_requests["req-a"].canonical_index, 1)
            self.assertEqual(self.manager.session_for("req-a").canonical_output_token_ids, ())
            before = len(self.runtime.advance_entries)
            with self.assertRaisesRegex(RuntimeError, "CanonicalMismatch"):
                dispatch_hook.register_from_vllm(scheduler_output=self._schedule(("req-a",)))
            with self.assertRaisesRegex(RuntimeError, "CanonicalMismatch"):
                dispatch_hook.require_legacy_terminal_commit("req-a")
            self.assertEqual(len(self.runtime.advance_entries), before)

    def test_wrong_commit_key_rejected_before_domain_mutation(self):
        with (
            mock.patch.object(dispatch_hook, "current_main_request_lifecycle_manager", return_value=self.manager),
            mock.patch.dict("os.environ", {
                "MM_INFER_ACCELERATION_MODE": "reference",
                "MM_INFER_PHASE1_ASYNC_DISPATCH": "0",
            }),
        ):
            scheduler = self._schedule(("req-a",))
            dispatch_hook.register_from_vllm(scheduler_output=scheduler)
            before = len(self.runtime.advance_entries)
            with self.assertRaisesRegex(RuntimeError, "commit key mismatch"):
                dispatch_hook.record_coordinated_commit(make_token_commit_event(
                    request_id="req-a", token_ids=[7], step_id=999,
                    dispatch_id=999, tokens_to_advance=3,
                ))
            self.assertEqual(self.runtime.v3_requests["req-a"].canonical_index, 0)
            self.assertEqual(len(self.runtime.advance_entries), before)

    def test_missing_commit_blocks_next_forward(self):
        with (
            mock.patch.object(dispatch_hook, "current_main_request_lifecycle_manager", return_value=self.manager),
            mock.patch.dict("os.environ", {
                "MM_INFER_ACCELERATION_MODE": "reference",
                "MM_INFER_PHASE1_ASYNC_DISPATCH": "0",
            }),
        ):
            dispatch_hook.register_from_vllm(scheduler_output=self._schedule(("req-a",)))
            before = len(self.runtime.advance_entries)
            with self.assertRaisesRegex(RuntimeError, "Main commit missing"):
                dispatch_hook.register_from_vllm(scheduler_output=self._schedule(("req-a",)))
            self.assertEqual(len(self.runtime.advance_entries), before)
            self.assertEqual(self.runtime.v3_requests["req-a"].canonical_index, 0)

    def test_terminal_without_final_commit_fails_closed(self):
        with (
            mock.patch.object(dispatch_hook, "current_main_request_lifecycle_manager", return_value=self.manager),
            mock.patch.object(lifecycle_hook, "current_main_request_lifecycle_manager", return_value=self.manager),
            mock.patch.object(lifecycle_hook, "_control_plane_client_from_env", return_value=None),
            mock.patch.dict("os.environ", {
                "MM_INFER_ACCELERATION_MODE": "reference",
                "MM_INFER_PHASE1_ASYNC_DISPATCH": "0",
            }),
        ):
            dispatch_hook.register_from_vllm(scheduler_output=self._schedule(("req-a",)))
            before = len(self.runtime.advance_entries)
            with self.assertRaisesRegex(RuntimeError, "final Main commit missing"):
                lifecycle_hook.finish_from_vllm(engine_core_outputs=SimpleNamespace(
                    outputs=[SimpleNamespace(request_id="req-a", finished=True)],
                    finished_requests={"req-a"},
                ))
            self.assertEqual(len(self.runtime.advance_entries), before)
