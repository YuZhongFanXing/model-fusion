from __future__ import annotations

import unittest

from mm_infer.config.schema import PromptViewConfig, SubQueryConfig
from mm_infer.domain.passive_runner import PassiveDomainRunner
from mm_infer.domain.runner import DomainTargetExecution
from mm_infer.domain.runtime import DomainRuntime
from mm_infer.main.commit import make_token_commit_event
from mm_infer.main.lifecycle import MainRequestLifecycleManager, MainRequestOpenInfo
from mm_infer.main.session import MainDataPlaneBatchItem
from mm_infer.main.batch import advance_domain_batch
from mm_infer.protocol import (
    AdvanceBatchMessage,
    AdvanceEntryMessage,
    EnginePhase,
    OpenRequestResponseMessage,
    SparseDiff,
    TargetPhase,
)


def _prompt_view_config(
    *, overflow_behavior: str = "strict_error"
) -> PromptViewConfig:
    return PromptViewConfig(
        enabled=True,
        policy="head_tail_v1",
        policy_version=1,
        head_tokens=2,
        generation_reserve_cap=4,
        safety_margin_tokens=1,
        omission_marker="[omitted]",
        overflow_behavior=overflow_behavior,
    )


class IndependentProgressRunner(PassiveDomainRunner):
    def __init__(self) -> None:
        super().__init__(vocab_size=32, argmax_offset=2, max_model_len=32)
        self.calls: dict[str, int] = {}
        self.domain_epoch: dict[str, int] = {}
        self.force_stale = False
        self.fail_requests: set[str] = set()
        self.never_ready_requests: set[str] = set()
        self.target_batches: list[tuple[str, ...]] = []

    def prepare_target_batch(self, items):
        self.target_batches.append(tuple(item.request_id for item in items))
        results = {}
        for item in items:
            try:
                results[item.request_id] = self.prepare_target(
                    item.request_id,
                    item.target,
                    step_id=item.step_id,
                    dispatch_id=item.dispatch_id,
                )
            except Exception as exc:
                results[item.request_id] = exc
        return results

    def prepare_target(self, request_id, target, *, step_id, dispatch_id):
        if request_id in self.fail_requests:
            raise RuntimeError("target failed for this request")
        count = self.calls.get(request_id, 0) + 1
        self.calls[request_id] = count
        if target.phase == TargetPhase.WARM:
            # A WARM pass is the only legal carrier for a progress-epoch bump:
            # _validate_v3_progress requires a new epoch to restart from open
            # or warming, and WARM completes before the logits gate is checked.
            # Model the Domain engine restarting into its own new epoch while
            # the Base engine continues from the seeded epoch 0.
            self.domain_epoch[request_id] = self.domain_epoch.get(request_id, 0) + 1
            return DomainTargetExecution(
                base_phase=EnginePhase.WARM_READY,
                domain_phase=EnginePhase.WARMING,
                base_num_computed_tokens=target.max_computed_tokens,
                domain_num_computed_tokens=max(0, target.max_computed_tokens - 2),
                base_prefix_cache_enabled=True,
                base_num_local_cached_tokens=4,
                base_progress_epoch=0,
                domain_progress_epoch=self.domain_epoch[request_id],
            )
        if request_id in self.never_ready_requests:
            return DomainTargetExecution(
                base_phase=EnginePhase.WARMING,
                domain_phase=EnginePhase.WARMING,
                base_num_computed_tokens=0,
                domain_num_computed_tokens=0,
            )
        if self.force_stale:
            # Stale report: the Domain engine replays a pre-restart epoch 0
            # observation below the epoch the runtime already recorded, while
            # the Base report stays internally consistent so the rejection
            # comes from the epoch regression specifically.
            return DomainTargetExecution(
                base_phase=EnginePhase.WARM_READY,
                base_num_computed_tokens=target.max_computed_tokens,
                base_progress_epoch=0,
                domain_phase=EnginePhase.WARMING,
                domain_num_computed_tokens=0,
                domain_progress_epoch=0,
            )
        # Protocol v3 alignment is single-pass: _run_v3_target_batch calls
        # prepare_target_batch once and requires the logits boundary inside
        # that execution (canonical match, LOGITS_READY phase, and
        # num_computed_tokens >= target.max_computed_tokens).  A staged
        # WARMING->LOGITS_READY ramp is no longer possible per advance step,
        # so a ready request reports alignment immediately.
        return DomainTargetExecution(
            base_phase=EnginePhase.LOGITS_READY,
            domain_phase=EnginePhase.LOGITS_READY,
            base_num_computed_tokens=target.max_computed_tokens,
            domain_num_computed_tokens=target.max_computed_tokens,
            sparse_diff=SparseDiff(
                mode="tfs_corrected_delta",
                score_space="log_probs",
                token_ids=[3],
                deltas=[0.25],
                mask_token_count=1,
                payload_bytes=8,
            ),
            base_progress_epoch=0,
            domain_progress_epoch=self.domain_epoch.get(request_id, 0),
            base_prefix_cache_enabled=True,
            base_num_local_cached_tokens=4,
            domain_prefix_cache_enabled=False,
        )


class LostRolloverResponseClient:
    """Process both rollover RPCs, then lose their first responses."""

    def __init__(self, runtime: DomainRuntime) -> None:
        self.runtime = runtime
        self.lost_terminal_response = False
        self.lost_open_response = False
        self.terminal_batches: list[AdvanceBatchMessage] = []

    def open_request(self, request):
        response = self.runtime.open_request(request)
        descriptor = request.prompt_view
        if (
            descriptor is not None
            and descriptor.subquery_id > 0
            and not self.lost_open_response
        ):
            self.lost_open_response = True
            raise TimeoutError("simulated lost rollover Open response")
        return response

    def advance_batch(self, batch):
        response = self.runtime.advance_batch(batch)
        if any(
            entry.finished and entry.finish_reason == "subquery_rollover"
            for entry in batch.entries
        ):
            self.terminal_batches.append(batch)
            if not self.lost_terminal_response:
                self.lost_terminal_response = True
                raise TimeoutError("simulated lost terminal response")
        return response


class RejectRolloverOpenClient:
    def __init__(self, runtime: DomainRuntime) -> None:
        self.runtime = runtime
        self.abort_count = 0

    def open_request(self, request):
        descriptor = request.prompt_view
        if descriptor is not None and descriptor.subquery_id > 0:
            return OpenRequestResponseMessage(
                accepted=False,
                request_id=request.request_id,
                domain_id=request.domain_id,
                protocol_version=3,
                error_code="SubQueryRejected",
                error_message="simulated rollover Open rejection",
            )
        return self.runtime.open_request(request)

    def advance_batch(self, batch):
        return self.runtime.advance_batch(batch)

    def abort_request(self, request):
        self.abort_count += 1
        return self.runtime.abort_request(request)


class Phase2ContextRuntimeTest(unittest.TestCase):
    def make_stack(
        self,
        *,
        runner=None,
        overflow_behavior="strict_error",
        subquery_config: SubQueryConfig | None = None,
        client_wrapper=None,
    ):
        runtime = DomainRuntime(
            domain_id="domain-a",
            tokenizer_id="tok",
            protocol_version=3,
            max_model_len=32,
            block_size=4,
            runner=runner,
            target_alignment_timeout_ms=20,
        )
        domain_client = client_wrapper(runtime) if client_wrapper else runtime
        manager = MainRequestLifecycleManager(
            domain_client=domain_client,
            domain_id="domain-a",
            block_size=4,
            protocol_version=3,
            domain_context_limit=10,
            prompt_view_config=_prompt_view_config(
                overflow_behavior=overflow_behavior
            ),
            omission_marker_token_ids=(99,),
            subquery_config=subquery_config,
        )
        return runtime, manager

    def subquery_config(self) -> SubQueryConfig:
        return SubQueryConfig(
            enabled=True,
            window_tokens=2,
            min_recent_generated_tokens=2,
            rollover_margin_tokens=0,
            hard_next_token_guard=1,
            max_subqueries=8,
            rpc_retry_attempts=2,
        )

    def open_long_request(
        self, manager, request_id="req-a", max_completion_tokens=2
    ):
        event = manager.open_request(
            MainRequestOpenInfo(
                request_id=request_id,
                model_name="domain-model",
                prompt_token_ids=list(range(12)),
                tokenizer_id="tok",
                max_completion_tokens=max_completion_tokens,
            )
        )
        self.assertTrue(event.accepted)
        session = manager.session_for(request_id)
        self.assertIsNotNone(session)
        return session

    def test_divergent_prompt_warm_generate_commit_and_terminal(self) -> None:
        runtime, manager = self.make_stack()
        session = self.open_long_request(manager)
        view_tokens = list(session.domain_prompt_view.domain_prompt_token_ids)

        self.assertNotEqual(view_tokens, session.prompt_token_ids)
        self.assertEqual(
            runtime.v3_requests["req-a"].prompt_token_ids, tuple(view_tokens)
        )
        session.update_main_cache_observation(num_local_cached_tokens=4)
        self.assertEqual(session.num_tokens_advanced, 4)
        self.assertFalse(session.infer_is_generate_step(tokens_to_advance=7))
        self.assertTrue(session.infer_is_generate_step(tokens_to_advance=8))

        warm = advance_domain_batch(
            [MainDataPlaneBatchItem(session, "req-a", 1, 1, 4, False)]
        )["req-a"]
        self.assertIsNone(warm.error_code)
        self.assertIsNone(warm.sparse_diff)
        self.assertEqual(
            warm.domain_result.progress.base.num_computed_tokens,
            len(view_tokens) - 1,
        )

        boundary = advance_domain_batch(
            [MainDataPlaneBatchItem(session, "req-a", 2, 2, 8, True)]
        )["req-a"]
        self.assertIsNone(boundary.error_code)
        self.assertIsNotNone(boundary.sparse_diff)
        commit = make_token_commit_event(
            request_id="req-a",
            token_ids=[7],
            step_id=2,
            dispatch_id=2,
            tokens_to_advance=8,
        )
        decode = advance_domain_batch(
            [MainDataPlaneBatchItem(session, "req-a", 3, 3, 1, True, commit)]
        )["req-a"]

        self.assertIsNone(decode.error_code)
        self.assertEqual(session.canonical_index, 1)
        self.assertEqual(runtime.context_for("req-a"), view_tokens + [7])
        terminal = session.finish_without_commit(finish_reason="cancelled")
        self.assertTrue(terminal.completed)
        self.assertNotIn("req-a", runtime.v3_requests)
        self.assertFalse(runtime.runner.has_request("req-a"))

    def test_synchronous_steps_use_the_same_rollover_transaction(self) -> None:
        runtime, manager = self.make_stack(subquery_config=self.subquery_config())
        session = self.open_long_request(manager, max_completion_tokens=6)
        result = session.run_step(request_id='req-a', step_id=1, dispatch_id=1,
                                  tokens_to_advance=8, is_generate_step=True)
        self.assertIsNone(result.error_code)
        for offset in range(1, 6):
            event = make_token_commit_event(request_id='req-a', token_ids=[20 + offset],
                                            step_id=offset, dispatch_id=offset, tokens_to_advance=1)
            result = session.run_step(request_id='req-a', step_id=offset + 1,
                                      dispatch_id=offset + 1, tokens_to_advance=1,
                                      is_generate_step=True, previous_event=event)
            self.assertIsNone(result.error_code)
        self.assertEqual([r.canonical_index for r in session.rollover_records], [2, 4])
        self.assertEqual(session.canonical_output_token_ids, (21, 22, 23, 24, 25))
        self.assertEqual(session.canonical_index, 5)
        session.finish_without_commit(finish_reason='cancelled')
        self.assertNotIn('req-a', runtime.v3_requests)

    def test_three_rollovers_preserve_one_request_wide_canonical_ledger(self) -> None:
        runtime, manager = self.make_stack(
            subquery_config=self.subquery_config()
        )
        session = self.open_long_request(manager, max_completion_tokens=8)
        initial = advance_domain_batch(
            [MainDataPlaneBatchItem(session, "req-a", 1, 1, 8, True)]
        )["req-a"]
        self.assertIsNone(initial.error_code)

        canonical_tokens = [20, 21, 22, 23, 24, 25, 26, 27]
        for offset, token_id in enumerate(canonical_tokens[:-1], start=1):
            previous_step = offset
            event = make_token_commit_event(
                request_id="req-a",
                token_ids=[token_id],
                step_id=previous_step,
                dispatch_id=previous_step,
                tokens_to_advance=1,
            )
            result = advance_domain_batch(
                [
                    MainDataPlaneBatchItem(
                        session,
                        "req-a",
                        previous_step + 1,
                        previous_step + 1,
                        1,
                        True,
                        event,
                    )
                ]
            )["req-a"]
            self.assertIsNone(result.error_code)

        self.assertEqual(
            [record.canonical_index for record in session.rollover_records],
            [2, 4, 6],
        )
        self.assertIs(manager.session_for("req-a"), session)
        self.assertNotIn("req-a", manager.terminal_actions)
        self.assertEqual(
            session.domain_prompt_view.descriptor.canonical_start_index, 6
        )
        terminal_event = make_token_commit_event(
            request_id="req-a",
            token_ids=[canonical_tokens[-1]],
            step_id=8,
            dispatch_id=8,
            tokens_to_advance=1,
        )
        terminal = session.finish_with_commit(
            terminal_event, finish_reason="finished"
        )

        self.assertTrue(terminal.completed)
        self.assertEqual(session.subquery_state, "terminal")
        self.assertEqual(
            session.canonical_output_token_ids, tuple(canonical_tokens)
        )
        record = runtime.terminal_requests["req-a"]
        self.assertEqual(
            record.canonical_output_token_ids, tuple(canonical_tokens)
        )
        self.assertEqual(record.canonical_index, len(canonical_tokens))

    def test_terminal_next_slice_commits_without_opening_a_subquery(self) -> None:
        subquery = SubQueryConfig(
            enabled=True,
            window_tokens=1,
            min_recent_generated_tokens=1,
            rollover_margin_tokens=0,
            hard_next_token_guard=1,
            max_subqueries=4,
            rpc_retry_attempts=2,
        )
        runtime, manager = self.make_stack(subquery_config=subquery)
        session = self.open_long_request(manager, max_completion_tokens=3)
        first = advance_domain_batch(
            [MainDataPlaneBatchItem(session, "req-a", 1, 1, 8, True)]
        )["req-a"]
        self.assertIsNone(first.error_code)
        terminal_event = make_token_commit_event(
            request_id="req-a",
            token_ids=[29],
            step_id=1,
            dispatch_id=1,
            tokens_to_advance=1,
        )

        terminal = advance_domain_batch(
            [
                MainDataPlaneBatchItem(
                    session,
                    "req-a",
                    2,
                    2,
                    1,
                    True,
                    terminal_event,
                    finish_reason="stop",
                )
            ]
        )["req-a"]

        self.assertIsNone(terminal.error_code)
        self.assertEqual(session.subquery_state, "terminal")
        self.assertEqual(session.canonical_output_token_ids, (29,))
        self.assertEqual(session.rollover_records, [])
        self.assertNotIn("req-a", runtime.v3_requests)
        self.assertEqual(runtime.terminal_requests["req-a"].finish_reason, "stop")

    def test_rollover_recovers_lost_terminal_and_open_responses(self) -> None:
        runtime, manager = self.make_stack(
            subquery_config=self.subquery_config(),
            client_wrapper=LostRolloverResponseClient,
        )
        session = self.open_long_request(manager, max_completion_tokens=4)
        client = manager.domain_client
        advance_domain_batch(
            [MainDataPlaneBatchItem(session, "req-a", 1, 1, 8, True)]
        )
        for step_id, token_id in ((1, 30), (2, 31)):
            event = make_token_commit_event(
                request_id="req-a",
                token_ids=[token_id],
                step_id=step_id,
                dispatch_id=step_id,
                tokens_to_advance=1,
            )
            result = advance_domain_batch(
                [
                    MainDataPlaneBatchItem(
                        session,
                        "req-a",
                        step_id + 1,
                        step_id + 1,
                        1,
                        True,
                        event,
                    )
                ]
            )["req-a"]
            self.assertIsNone(result.error_code)

        self.assertTrue(client.lost_terminal_response)
        self.assertTrue(client.lost_open_response)
        self.assertEqual(len(session.rollover_records), 1)
        self.assertEqual(session.canonical_output_token_ids, (30, 31))
        active_view = runtime.v3_requests["req-a"].prompt_view.view_id

        stale_batch = client.terminal_batches[0]
        stale_entry = stale_batch.entries[0]
        conflict = runtime.advance_batch(
            AdvanceBatchMessage(
                protocol_version=3,
                domain_id="domain-a",
                batch_id=99,
                entries=[
                    AdvanceEntryMessage(
                        request_id=stale_entry.request_id,
                        previous_step_id=stale_entry.previous_step_id,
                        previous_dispatch_id=stale_entry.previous_dispatch_id,
                        committed_token_ids=[999],
                        finished=True,
                        finish_reason="subquery_rollover",
                        canonical=stale_entry.canonical,
                    )
                ],
            )
        )
        self.assertEqual(conflict.error_code, "IdempotencyConflict")
        self.assertEqual(
            runtime.v3_requests["req-a"].prompt_view.view_id, active_view
        )
        finished = session.finish_without_commit(finish_reason="finished")
        self.assertTrue(finished.completed)
        late_retry = runtime.advance_batch(stale_batch)
        self.assertEqual(late_retry.error_code, "")
        self.assertEqual(late_retry.step_results, [])

    def test_rejected_rollover_open_fails_closed_and_cleans_domain(self) -> None:
        subquery = SubQueryConfig(
            enabled=True,
            window_tokens=1,
            min_recent_generated_tokens=1,
            rollover_margin_tokens=0,
            hard_next_token_guard=1,
            max_subqueries=4,
            rpc_retry_attempts=2,
        )
        runtime, manager = self.make_stack(
            subquery_config=subquery,
            client_wrapper=RejectRolloverOpenClient,
        )
        session = self.open_long_request(manager, max_completion_tokens=3)
        first = advance_domain_batch(
            [MainDataPlaneBatchItem(session, "req-a", 1, 1, 8, True)]
        )["req-a"]
        self.assertIsNone(first.error_code)
        event = make_token_commit_event(
            request_id="req-a",
            token_ids=[40],
            step_id=1,
            dispatch_id=1,
            tokens_to_advance=1,
        )

        failed = advance_domain_batch(
            [
                MainDataPlaneBatchItem(
                    session,
                    "req-a",
                    2,
                    2,
                    1,
                    True,
                    event,
                )
            ]
        )["req-a"]

        self.assertEqual(failed.error_code, "SubQueryOpenFailed")
        self.assertIn("SubQueryRejected", failed.error_message)
        self.assertEqual(session.subquery_state, "rollover_failed_cleaned")
        self.assertEqual(session.canonical_output_token_ids, (40,))
        self.assertEqual(manager.domain_client.abort_count, 1)
        self.assertNotIn("req-a", runtime.v3_requests)
        self.assertFalse(runtime.runner.has_request("req-a"))
        aborted = manager.abort_request(
            "req-a",
            error_code="SubQueryOpenFailed",
            error_message=failed.error_message,
        )
        self.assertTrue(aborted.accepted)
        self.assertEqual(manager.domain_client.abort_count, 1)
        self.assertIsNone(manager.session_for("req-a"))

    def test_independent_cache_progress_and_preempt_epoch(self) -> None:
        runner = IndependentProgressRunner()
        _runtime, manager = self.make_stack(runner=runner)
        session = self.open_long_request(manager)

        warm = advance_domain_batch(
            [MainDataPlaneBatchItem(session, "req-a", 1, 1, 4, False)]
        )["req-a"]
        base = warm.domain_result.progress.base
        domain = warm.domain_result.progress.domain_model
        self.assertEqual(base.phase, EnginePhase.WARM_READY)
        self.assertEqual(domain.phase, EnginePhase.WARMING)
        self.assertEqual(base.cache_observation.num_local_cached_tokens, 4)
        self.assertEqual(domain.cache_observation.num_local_cached_tokens, 0)

        # WARM restarted only the Domain engine into a new progress epoch.
        self.assertEqual(base.progress_epoch, 0)
        self.assertEqual(domain.progress_epoch, 1)

        boundary = advance_domain_batch(
            [MainDataPlaneBatchItem(session, "req-a", 2, 2, 8, True)]
        )["req-a"]
        self.assertIsNone(boundary.error_code)
        # Each engine reports its own epoch: Base continues from the seeded
        # epoch 0, Domain aligns logits one preempt epoch ahead at epoch 1.
        self.assertEqual(boundary.domain_result.progress.base.progress_epoch, 0)
        self.assertEqual(
            boundary.domain_result.progress.domain_model.progress_epoch, 1
        )

    def test_target_failure_terminates_only_failed_request(self) -> None:
        runner = IndependentProgressRunner()
        runtime, manager = self.make_stack(runner=runner)
        first = self.open_long_request(manager, "req-a")
        second = self.open_long_request(manager, "req-b")
        runner.fail_requests.add("req-a")

        results = advance_domain_batch(
            [
                MainDataPlaneBatchItem(first, "req-a", 1, 1, 8, True),
                MainDataPlaneBatchItem(second, "req-b", 1, 1, 8, True),
            ]
        )

        self.assertEqual(results["req-a"].error_code, "TargetViolation")
        self.assertIsNone(results["req-b"].error_code)
        self.assertNotIn("req-a", runtime.v3_requests)
        self.assertIn("req-b", runtime.v3_requests)

    def test_four_request_target_batch_is_single_runner_operation(self) -> None:
        runner = IndependentProgressRunner()
        _runtime, manager = self.make_stack(runner=runner)
        sessions = [
            self.open_long_request(manager, f"req-{index}")
            for index in range(4)
        ]

        results = advance_domain_batch(
            [
                MainDataPlaneBatchItem(
                    session,
                    f"req-{index}",
                    1,
                    index + 1,
                    8,
                    True,
                )
                for index, session in enumerate(sessions)
            ]
        )

        self.assertEqual(set(results), {f"req-{index}" for index in range(4)})
        self.assertTrue(all(result.error_code is None for result in results.values()))
        expected_batch = ("req-0", "req-1", "req-2", "req-3")
        self.assertEqual(len(runner.target_batches), 1)
        self.assertTrue(
            all(batch == expected_batch for batch in runner.target_batches)
        )

    def test_stale_progress_epoch_is_rejected(self) -> None:
        runner = IndependentProgressRunner()
        runtime, manager = self.make_stack(runner=runner)
        session = self.open_long_request(manager)
        # Warm first: the WARM pass is the only legal carrier of a progress
        # epoch bump (a new epoch must restart from open or warming), so the
        # Domain engine now sits at epoch 1.
        warm = advance_domain_batch(
            [MainDataPlaneBatchItem(session, "req-a", 1, 1, 4, False)]
        )["req-a"]
        self.assertIsNone(warm.error_code)
        self.assertEqual(
            warm.domain_result.progress.domain_model.progress_epoch, 1
        )

        runner.force_stale = True
        stale = advance_domain_batch(
            [MainDataPlaneBatchItem(session, "req-a", 2, 2, 1, True)]
        )["req-a"]

        self.assertEqual(stale.error_code, "TargetViolation")
        self.assertIn("progress epoch regressed", stale.error_message)
        self.assertNotIn("req-a", runtime.v3_requests)

    def test_alignment_timeout_cleans_only_the_timed_out_request(self) -> None:
        runner = IndependentProgressRunner()
        runtime, manager = self.make_stack(runner=runner)
        session = self.open_long_request(manager)
        runner.never_ready_requests.add("req-a")

        result = advance_domain_batch(
            [MainDataPlaneBatchItem(session, "req-a", 1, 1, 8, True)]
        )["req-a"]

        self.assertEqual(result.error_code, "TargetTimeout")
        self.assertNotIn("req-a", runtime.v3_requests)
        self.assertFalse(runner.has_request("req-a"))

    def test_commit_without_next_is_a_valid_v3_operation(self) -> None:
        runtime, manager = self.make_stack()
        session = self.open_long_request(manager)
        boundary = advance_domain_batch(
            [MainDataPlaneBatchItem(session, "req-a", 1, 1, 8, True)]
        )["req-a"]
        self.assertIsNone(boundary.error_code)
        commit = make_token_commit_event(
            request_id="req-a",
            token_ids=[11],
            step_id=1,
            dispatch_id=1,
            tokens_to_advance=8,
        )

        result = session.commit_without_next(commit)

        self.assertTrue(result.completed)
        self.assertEqual(session.canonical_index, 1)
        self.assertEqual(runtime.context_for("req-a")[-1], 11)

    def test_multi_token_commit_advances_main_and_domain_once(self) -> None:
        runtime, manager = self.make_stack()
        session = self.open_long_request(manager)
        boundary = advance_domain_batch(
            [MainDataPlaneBatchItem(session, "req-a", 1, 1, 8, True)]
        )["req-a"]
        self.assertIsNone(boundary.error_code)
        commit = make_token_commit_event(
            request_id="req-a",
            token_ids=[11, 12, 13],
            step_id=1,
            dispatch_id=1,
            tokens_to_advance=8,
        )

        decode = advance_domain_batch(
            [MainDataPlaneBatchItem(session, "req-a", 2, 2, 1, True, commit)]
        )["req-a"]

        self.assertIsNone(decode.error_code)
        self.assertEqual(session.canonical_index, 3)
        self.assertEqual(runtime.v3_requests["req-a"].canonical_index, 3)
        self.assertEqual(runtime.context_for("req-a")[-3:], [11, 12, 13])

    def test_main_only_fallback_creates_no_domain_session(self) -> None:
        runtime, manager = self.make_stack(overflow_behavior="main_only_fallback")
        event = manager.open_request(
            MainRequestOpenInfo(
                request_id="fallback",
                model_name="domain-model",
                prompt_token_ids=list(range(20)),
                tokenizer_id="tok",
                max_completion_tokens=5,
            )
        )

        self.assertTrue(event.accepted)
        self.assertEqual(event.action, "main_only_fallback")
        self.assertTrue(manager.is_main_only("fallback"))
        self.assertIsNone(manager.session_for("fallback"))
        self.assertNotIn("fallback", runtime.v3_requests)
        self.assertTrue(manager.finish_request("fallback").accepted)


if __name__ == "__main__":
    unittest.main()
