from __future__ import annotations

from mm_infer.observability import latency_trace as latency
import time

import logging

import grpc
from mm_infer.grpc.generated import domain_data_plane_pb2 as dpb
from mm_infer.grpc.generated import domain_data_plane_pb2_grpc as dpb_grpc

from mm_infer.protocol import (
    AdvanceBatchMessage,
    AdvanceEntryMessage,
    AbortRequestMessage,
    DomainStepResultMessage,
    MainToDomainStepMessage,
    OpenRequestMessage,
    OpenRequestResponseMessage,
    ContractViolation,
    validate_advance_batch_contract,
    validate_open_request_contract,
    validate_open_response_contract,
    validate_step_result_contract,
)
from mm_infer.grpc.codec import (
    canonical_identity_from_wire,
    canonical_identity_to_wire,
    progress_bundle_to_wire,
    prompt_view_ack_to_wire,
    prompt_view_descriptor_from_wire,
    request_target_from_wire,
    sparse_diff_to_wire,
    verification_bundle_to_wire,
    phase3_dist_to_wire,
    phase3_dist_from_wire,
)

logger = logging.getLogger(__name__)


class DomainDataPlaneServicer(dpb_grpc.DomainDataPlaneServicer):
    def __init__(self, runtime: object) -> None:
        self.runtime = runtime

    def OpenRequest(self, request, context):
        try:
            message = OpenRequestMessage(
                protocol_version=request.protocol_version,
                request_id=request.request_id,
                domain_id=request.domain_id,
                model_name=request.model_name,
                prompt_token_ids=list(request.prompt_token_ids),
                tokenizer_id=request.tokenizer_id,
                prompt_hash=request.prompt_hash,
                cache_salt=request.cache_salt,
                sampling_params_ref=request.sampling_params_ref,
                prompt_view=(
                    prompt_view_descriptor_from_wire(request.prompt_view)
                    if request.HasField("prompt_view")
                    else None
                ),
            )
            validate_open_request_contract(message)
        except ValueError as exc:
            logger.exception("OpenRequest contract rejection")
            return dpb.OpenDomainRequestResponse(
                accepted=False,
                request_id=request.request_id,
                domain_id=request.domain_id,
                error_code=_request_error_code(exc),
                error_message=str(exc),
                protocol_version=request.protocol_version,
            )
        try:
            result = self.runtime.open_request(message)
            validate_open_response_contract(
                result, expected_protocol_version=request.protocol_version
            )
            return _open_response_to_wire(result)
        except Exception:
            logger.exception("OpenRequest failed")
            raise

    def AdvanceBatch(self, request, context):
        received_ns = time.monotonic_ns() if latency.enabled() else None
        try:
            batch = AdvanceBatchMessage(
                protocol_version=request.protocol_version,
                domain_id=request.domain_id,
                batch_id=int(request.batch_id),
                entries=[
                    _advance_entry_from_wire(entry) for entry in request.entries
                ],
            )
            validate_advance_batch_contract(batch)
            latency.batch_mark("server.handler.enter", batch, at_ns=received_ns)
            latency.batch_mark("server.decode.end", batch)
        except ValueError as exc:
            logger.exception("AdvanceBatch contract rejection")
            return dpb.DomainBatchResult(
                protocol_version=request.protocol_version,
                domain_id=request.domain_id,
                batch_id=request.batch_id,
                error_code=_request_error_code(exc),
                error_message=str(exc),
            )
        try:
            latency.batch_mark("server.runtime.start", batch)
            result = self.runtime.advance_batch(batch)
            latency.batch_mark("server.runtime.end", batch)
            for item in result.step_results:
                validate_step_result_contract(item)
            response = dpb.DomainBatchResult(
                protocol_version=result.protocol_version,
                domain_id=result.domain_id,
                batch_id=result.batch_id,
                step_results=[_step_result_to_wire(item) for item in result.step_results],
                error_code=result.error_code,
                error_message=result.error_message,
            )
            latency.batch_mark("server.response.ready", batch)
            if any(entry.finished for entry in batch.entries):
                latency.flush()
            return response
        except Exception:
            latency.batch_mark("server.error", batch)
            latency.flush()
            logger.exception("AdvanceBatch failed")
            raise

    def AbortRequest(self, request, context):
        try:
            result = self.runtime.abort_request(
                AbortRequestMessage(
                    protocol_version=request.protocol_version,
                    request_id=request.request_id,
                    domain_id=request.domain_id,
                    error_code=request.error_code,
                    error_message=request.error_message,
                )
            )
            return dpb.DomainAbortAck(
                ok=result.ok,
                request_id=result.request_id,
                domain_id=result.domain_id,
            )
        except Exception as exc:
            logger.exception("AbortRequest failed")
            raise


def _open_response_to_wire(result: OpenRequestResponseMessage) -> dpb.OpenDomainRequestResponse:
    wire = dpb.OpenDomainRequestResponse(
        accepted=result.accepted,
        request_id=result.request_id,
        domain_id=result.domain_id,
        error_code=result.error_code,
        error_message=result.error_message,
        protocol_version=result.protocol_version,
    )
    if result.prompt_view_ack is not None:
        wire.prompt_view_ack.CopyFrom(
            prompt_view_ack_to_wire(result.prompt_view_ack)
        )
    return wire


def _advance_entry_from_wire(
    entry: dpb.MainToDomainAdvance,
) -> AdvanceEntryMessage:
    return AdvanceEntryMessage(
        request_id=entry.request_id,
        previous_step_id=int(entry.previous_step_id),
        previous_dispatch_id=int(entry.previous_dispatch_id),
        committed_token_ids=list(entry.committed_token_ids),
        finished=entry.finished,
        finish_reason=entry.finish_reason,
        cancel_dispatch_id=int(entry.cancel_dispatch_id),
        next_step=(
            _step_from_wire(entry.next_step) if entry.has_next_step else None
        ),
        canonical=(
            canonical_identity_from_wire(entry.canonical_identity)
            if entry.HasField("canonical_identity")
            else None
        ),
    )


def _step_from_wire(request: dpb.MainToDomainStep) -> MainToDomainStepMessage:
    return MainToDomainStepMessage(
        protocol_version=request.protocol_version,
        request_id=request.request_id,
        step_id=int(request.step_id),
        domain_id=request.domain_id,
        is_generate_step=request.is_generate_step,
        expects_diff=request.expects_diff,
        expects_commit=request.expects_commit,
        dispatch_id=int(request.dispatch_id),
        batch_index=request.batch_index,
        request_target=(
            request_target_from_wire(request.request_target)
            if request.HasField("request_target")
            else None
        ),
    )


def _step_result_to_wire(result: DomainStepResultMessage) -> dpb.DomainStepResult:
    wire = dpb.DomainStepResult(
        protocol_version=result.protocol_version,
        request_id=result.request_id,
        step_id=result.step_id,
        domain_id=result.domain_id,
        sparse_diff_mode=result.sparse_diff_mode,
        score_space=result.score_space,
        mask_token_count=result.mask_token_count,
        payload_bytes=result.payload_bytes,
        diff_latency_ms=result.diff_latency_ms,
        error_code=result.error_code,
        error_message=result.error_message,
        dispatch_id=result.dispatch_id,
        wasted_forwards=result.wasted_forwards,
        rebuild_events=result.rebuild_events,
    )
    if result.sparse_main_vocab_dist is not None:
        wire.sparse_main_vocab_dist.CopyFrom(
            phase3_dist_to_wire(result.sparse_main_vocab_dist)
        )
    if result.sparse_diff is not None:
        wire.sparse_diff.CopyFrom(sparse_diff_to_wire(result.sparse_diff))
    if result.canonical is not None:
        wire.canonical_identity.CopyFrom(
            canonical_identity_to_wire(result.canonical)
        )
    if result.progress is not None:
        wire.progress_bundle.CopyFrom(progress_bundle_to_wire(result.progress))
    if result.verification_bundle is not None:
        wire.verification_bundle.CopyFrom(
            verification_bundle_to_wire(result.verification_bundle)
        )
    return wire


def _request_error_code(exc: ValueError) -> str:
    if isinstance(exc, ContractViolation):
        return exc.error_code
    return "PayloadMismatch"
