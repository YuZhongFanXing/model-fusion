from __future__ import annotations

import unittest
from concurrent.futures import Future
from dataclasses import replace

import grpc

from mm_infer.config import PromptViewConfig
from mm_infer.grpc.client import (
    GrpcDomainDataPlaneClient,
    _advance_entry_to_wire,
    _step_result_from_wire,
)
from mm_infer.grpc.generated import domain_data_plane_pb2 as dpb
from mm_infer.grpc.servicer import (
    DomainDataPlaneServicer,
    _advance_entry_from_wire,
    _step_result_to_wire,
)
from mm_infer.main.prompt_view import build_prompt_view
from mm_infer.protocol import (
    AdvanceBatchMessage,
    AdvanceBatchResultMessage,
    AdvanceEntryMessage,
    CanonicalIdentity,
    DomainProgressBundle,
    DomainStepResultMessage,
    EnginePhase,
    EngineProgress,
    EngineRole,
    MainToDomainStepMessage,
    OpenRequestMessage,
    OpenRequestResponseMessage,
    PromptViewAck,
    PromptViewIdentity,
    RequestTarget,
    SparseDiff,
    TargetPhase,
    VerificationDiffBundle,
    VerificationDiffPosition,
    VerificationPositionKind,
    stable_token_sequence_hash,
)


class _Context:
    def set_code(self, code) -> None:
        self.code = code

    def set_details(self, details) -> None:
        self.details = details


class _FakeV3Runtime:
    def __init__(self) -> None:
        self.opened_prompt = ()
        self.opened_descriptor = None

    def open_request(self, request: OpenRequestMessage) -> OpenRequestResponseMessage:
        descriptor = request.prompt_view
        assert descriptor is not None
        self.opened_prompt = request.prompt_token_ids
        self.opened_descriptor = descriptor
        return OpenRequestResponseMessage(
            accepted=True,
            request_id=request.request_id,
            domain_id=request.domain_id,
            protocol_version=3,
            prompt_view_ack=PromptViewAck(
                request_id=request.request_id,
                subquery_id=descriptor.subquery_id,
                revision=descriptor.revision,
                view_id=descriptor.view_id,
                domain_prompt_hash=descriptor.domain_prompt_hash,
                domain_token_count=descriptor.domain_token_count,
            ),
        )

    def advance_batch(self, batch: AdvanceBatchMessage) -> AdvanceBatchResultMessage:
        entry = batch.entries[0]
        assert entry.canonical is not None
        progress = DomainProgressBundle(
            canonical=entry.canonical,
            base=EngineProgress(
                entry.canonical, EngineRole.BASE, EnginePhase.WARMING, 8, 1
            ),
            domain_model=EngineProgress(
                entry.canonical, EngineRole.DOMAIN_MODEL, EnginePhase.WARMING, 7, 2
            ),
        )
        return AdvanceBatchResultMessage(
            protocol_version=3,
            domain_id=batch.domain_id,
            batch_id=batch.batch_id,
            step_results=[
                DomainStepResultMessage(
                    protocol_version=3,
                    request_id=entry.request_id,
                    step_id=1,
                    domain_id=batch.domain_id,
                    sparse_diff=None,
                    sparse_diff_mode="",
                    score_space="",
                    mask_token_count=0,
                    payload_bytes=0,
                    diff_latency_ms=0.0,
                    dispatch_id=1,
                    canonical=entry.canonical,
                    progress=progress,
                )
            ],
        )


class _UnaryCall:
    def __init__(self, invoke):
        self.invoke = invoke

    def future(self, request, timeout):
        result = Future()
        try:
            result.set_result(self.invoke(request, timeout))
        except Exception as exc:
            result.set_exception(exc)
        return result


class _InProcessStub:
    def __init__(self, runtime: _FakeV3Runtime) -> None:
        self.servicer = DomainDataPlaneServicer(runtime)
        self.OpenRequest = _UnaryCall(lambda request, timeout: self.servicer.OpenRequest(request, _Context()))
        self.AdvanceBatch = _UnaryCall(lambda request, timeout: self.servicer.AdvanceBatch(request, _Context()))


class _DeadlineExceededStub:
    def __init__(self):
        self.AdvanceBatch = _UnaryCall(self._fail)

    def _fail(self, request, timeout):
        raise _FakeRpcError(grpc.StatusCode.DEADLINE_EXCEEDED)


class _FakeRpcError(grpc.RpcError):
    def __init__(self, status_code) -> None:
        super().__init__()
        self._status_code = status_code

    def code(self):
        return self._status_code


class ProtocolV3TransportTest(unittest.TestCase):
    def setUp(self) -> None:
        config = PromptViewConfig(
            enabled=True,
            policy="head_tail_v1",
            policy_version=1,
            head_tokens=2,
            generation_reserve_cap=8,
            safety_margin_tokens=1,
            omission_marker="[omitted]",
            overflow_behavior="strict_error",
        )
        built = build_prompt_view(
            range(20),
            tokenizer_id="tok-a",
            omission_marker_token_ids=(99,),
            domain_context_limit=10,
            max_completion_tokens=2,
            config=config,
        )
        assert built.view is not None
        self.view = built.view
        self.identity = CanonicalIdentity(
            PromptViewIdentity(
                request_id="req-a",
                subquery_id=self.view.descriptor.subquery_id,
                revision=self.view.descriptor.revision,
                view_id=self.view.descriptor.view_id,
            ),
            canonical_index=0,
        )

    def client(self, runtime: _FakeV3Runtime) -> GrpcDomainDataPlaneClient:
        client = GrpcDomainDataPlaneClient.__new__(GrpcDomainDataPlaneClient)
        client.target = "in-process"
        client.timeout_s = 1.0
        client.stub = _InProcessStub(runtime)
        return client

    def step(self) -> MainToDomainStepMessage:
        return MainToDomainStepMessage(
            protocol_version=3,
            request_id="req-a",
            step_id=1,
            domain_id="domain-a",
            is_generate_step=False,
            expects_diff=False,
            expects_commit=False,
            dispatch_id=1,
            request_target=RequestTarget(
                self.identity, TargetPhase.WARM, max_computed_tokens=8, target_epoch=1
            ),
        )

    def entry(self) -> AdvanceEntryMessage:
        return AdvanceEntryMessage(
            request_id="req-a",
            previous_step_id=0,
            previous_dispatch_id=0,
            committed_token_ids=[],
            finished=False,
            next_step=self.step(),
            canonical=self.identity,
        )

    def test_fake_transport_preserves_divergent_prompt_and_engine_progress(self) -> None:
        runtime = _FakeV3Runtime()
        client = self.client(runtime)
        response = client.open_request(
            OpenRequestMessage(
                protocol_version=3,
                request_id="req-a",
                domain_id="domain-a",
                model_name="model-a",
                prompt_token_ids=list(self.view.domain_prompt_token_ids),
                tokenizer_id="tok-a",
                prompt_hash=self.view.descriptor.source_prompt_hash,
                prompt_view=self.view.descriptor,
            )
        )
        self.assertTrue(response.accepted)
        self.assertEqual(response.prompt_view_ack.view_id, self.view.descriptor.view_id)
        self.assertNotEqual(runtime.opened_prompt, tuple(range(20)))
        self.assertEqual(runtime.opened_descriptor, self.view.descriptor)

        result = client.advance_batch(
            AdvanceBatchMessage(3, "domain-a", 1, [self.entry()])
        )
        progress = result.step_results[0].progress
        assert progress is not None
        self.assertEqual(progress.base.num_computed_tokens, 8)
        self.assertEqual(progress.domain_model.num_computed_tokens, 7)
        self.assertNotEqual(progress.base.progress_epoch, progress.domain_model.progress_epoch)

    def test_advance_deadline_is_exposed_as_retryable_timeout(self) -> None:
        client = self.client(_FakeV3Runtime())
        client.stub = _DeadlineExceededStub()

        with self.assertRaises(TimeoutError):
            client.advance_batch(
                AdvanceBatchMessage(3, "domain-a", 1, [self.entry()])
            )

    def test_v3_advance_wire_round_trip_preserves_all_identity_fields(self) -> None:
        entry = self.entry()
        round_trip = _advance_entry_from_wire(_advance_entry_to_wire(entry))
        self.assertEqual(round_trip, entry)

        runtime_result = _FakeV3Runtime().advance_batch(
            AdvanceBatchMessage(3, "domain-a", 1, [entry])
        ).step_results[0]
        result_round_trip = _step_result_from_wire(
            _step_result_to_wire(runtime_result)
        )
        self.assertEqual(result_round_trip, runtime_result)

    def test_v3_wire_preserves_proposal_and_k_plus_one_verification_bundle(
        self,
    ) -> None:
        proposal = (10, 11)
        entry = replace(
            self.entry(),
            next_step=replace(
                self.step(),
                is_generate_step=True,
                expects_diff=True,
                request_target=RequestTarget(
                    self.identity,
                    TargetPhase.DECODE,
                    max_computed_tokens=11,
                    target_epoch=2,
                    proposal_token_ids=proposal,
                ),
            ),
        )
        round_trip = _advance_entry_from_wire(_advance_entry_to_wire(entry))
        self.assertEqual(round_trip, entry)

        diff = SparseDiff(
            mode="tfs_corrected_delta",
            score_space="log_probs",
            token_ids=[1],
            deltas=[0.25],
            mask_token_count=1,
            payload_bytes=8,
        )
        bundle = VerificationDiffBundle(
            canonical=self.identity,
            dispatch_id=9,
            proposal_token_ids=proposal,
            proposal_hash=stable_token_sequence_hash(proposal),
            positions=tuple(
                VerificationDiffPosition(
                    position_index=index,
                    position_kind=(
                        VerificationPositionKind.BONUS
                        if index == len(proposal)
                        else VerificationPositionKind.TARGET
                    ),
                    prefix_hash=stable_token_sequence_hash(proposal[:index]),
                    sparse_diff=diff,
                )
                for index in range(len(proposal) + 1)
            ),
        )
        result = DomainStepResultMessage(
            protocol_version=3,
            request_id="req-a",
            step_id=3,
            domain_id="domain-a",
            sparse_diff=diff,
            sparse_diff_mode=diff.mode,
            score_space=diff.score_space,
            mask_token_count=1,
            payload_bytes=8,
            diff_latency_ms=1.0,
            dispatch_id=9,
            canonical=self.identity,
            verification_bundle=bundle,
        )

        self.assertEqual(
            _step_result_from_wire(_step_result_to_wire(result)),
            result,
        )

    def test_v3_wire_preserves_multi_token_terminal_commit(self) -> None:
        entry = AdvanceEntryMessage(
            request_id="req-a",
            previous_step_id=3,
            previous_dispatch_id=7,
            committed_token_ids=[10, 11, 12],
            finished=True,
            finish_reason="length",
            canonical=self.identity,
        )

        round_trip = _advance_entry_from_wire(_advance_entry_to_wire(entry))

        self.assertEqual(round_trip, entry)

    def test_client_rejects_prompt_view_ack_identity_mismatch(self) -> None:
        runtime = _FakeV3Runtime()
        original_open = runtime.open_request

        def mismatched_open(request):
            response = original_open(request)
            assert response.prompt_view_ack is not None
            return replace(
                response,
                prompt_view_ack=replace(
                    response.prompt_view_ack, view_id="wrong-view"
                ),
            )

        runtime.open_request = mismatched_open  # type: ignore[method-assign]
        with self.assertRaisesRegex(ValueError, "ack identity"):
            self.client(runtime).open_request(
                OpenRequestMessage(
                    protocol_version=3,
                    request_id="req-a",
                    domain_id="domain-a",
                    model_name="model-a",
                    prompt_token_ids=list(self.view.domain_prompt_token_ids),
                    tokenizer_id="tok-a",
                    prompt_hash=self.view.descriptor.source_prompt_hash,
                    prompt_view=self.view.descriptor,
                )
            )

    def test_invalid_v3_wire_maps_to_request_level_error(self) -> None:
        response = DomainDataPlaneServicer(_FakeV3Runtime()).OpenRequest(
            dpb.OpenDomainRequest(
                protocol_version=3,
                request_id="req-a",
                domain_id="domain-a",
                tokenizer_id="tok-a",
                prompt_token_ids=[1, 2],
            ),
            _Context(),
        )

        self.assertFalse(response.accepted)
        self.assertEqual(response.protocol_version, 3)
        self.assertEqual(response.error_code, "PayloadMismatch")

    def test_non_v3_protocol_is_rejected(self) -> None:
        entry = replace(
            self.entry(),
            canonical=None,
            next_step=replace(self.step(), protocol_version=2),
        )
        with self.assertRaisesRegex(ValueError, "unsupported data-plane protocol 2"):
            self.client(_FakeV3Runtime()).advance_batch(
                AdvanceBatchMessage(2, "domain-a", 1, [entry])
            )


if __name__ == "__main__":
    unittest.main()
