from __future__ import annotations

from mm_infer.observability import latency_trace as latency

import time
from concurrent.futures import Future

import grpc
from mm_infer.grpc.generated import domain_data_plane_pb2 as dpb
from mm_infer.grpc.generated import domain_data_plane_pb2_grpc as dpb_grpc

from mm_infer.protocol import (
    AdvanceBatchMessage,
    AdvanceBatchResultMessage,
    AbortRequestMessage,
    AbortResponseMessage,
    DomainStepResultMessage,
    MainToDomainStepMessage,
    OpenRequestMessage,
    OpenRequestResponseMessage,
    validate_advance_batch_contract,
    validate_batch_result_contract,
    validate_open_request_contract,
    validate_open_response_contract,
    validate_prompt_view_ack,
)
from mm_infer.grpc.codec import (
    canonical_identity_from_wire,
    canonical_identity_to_wire,
    progress_bundle_from_wire,
    prompt_view_ack_from_wire,
    prompt_view_descriptor_to_wire,
    request_target_to_wire,
    sparse_diff_from_wire,
    verification_bundle_from_wire,
    phase3_dist_from_wire,
)
from mm_infer.observability import performance_recorder, speed_span


class GrpcDomainDataPlaneClient:
    def __init__(self, target: str, *, timeout_s: float = 5.0) -> None:
        self.target = target
        self.timeout_s = timeout_s
        self.channel = grpc.insecure_channel(target)
        self.stub = dpb_grpc.DomainDataPlaneStub(self.channel)

    def __enter__(self) -> GrpcDomainDataPlaneClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def open_request(self, request: OpenRequestMessage) -> OpenRequestResponseMessage:
        return self.open_request_future(request).result()

    def open_request_future(self, request: OpenRequestMessage):
        validate_open_request_contract(request)
        wire_request = dpb.OpenDomainRequest(
            protocol_version=request.protocol_version,
            request_id=request.request_id,
            domain_id=request.domain_id,
            model_name=request.model_name,
            prompt_token_ids=request.prompt_token_ids,
            tokenizer_id=request.tokenizer_id,
            prompt_hash=request.prompt_hash,
            cache_salt=request.cache_salt,
            sampling_params_ref=request.sampling_params_ref,
        )
        if request.prompt_view is not None:
            wire_request.prompt_view.CopyFrom(
                prompt_view_descriptor_to_wire(request.prompt_view)
            )
        call = self.stub.OpenRequest.future(wire_request, timeout=self.timeout_s)
        return _DecodedRpc(call, lambda response: self._decode_open(request, response))

    def _decode_open(self, request, response):
        result = OpenRequestResponseMessage(
            accepted=response.accepted,
            request_id=response.request_id,
            domain_id=response.domain_id,
            error_code=response.error_code,
            error_message=response.error_message,
            protocol_version=response.protocol_version,
            prompt_view_ack=(
                prompt_view_ack_from_wire(response.prompt_view_ack)
                if response.HasField("prompt_view_ack")
                else None
            ),
        )
        validate_open_response_contract(
            result, expected_protocol_version=request.protocol_version
        )
        validate_prompt_view_ack(request, result)
        return result

    def advance_batch(self, batch: AdvanceBatchMessage) -> AdvanceBatchResultMessage:
        return self.advance_batch_future(batch).result()

    def advance_batch_future(self, batch: AdvanceBatchMessage):
        latency.batch_mark("client.encode.start", batch)
        validate_advance_batch_contract(batch)
        started = time.perf_counter()
        wire_request = dpb.MainToDomainBatch(
                protocol_version=batch.protocol_version, domain_id=batch.domain_id,
                batch_id=batch.batch_id,
                entries=[_advance_entry_to_wire(entry) for entry in batch.entries],
            )
        latency.batch_mark("client.encode.end", batch)
        latency.batch_mark("client.rpc.submit", batch)
        call = self.stub.AdvanceBatch.future(wire_request, timeout=self.timeout_s)
        latency.batch_mark("client.rpc.submitted", batch)
        return _DecodedRpc(call, lambda response: self._decode_advance(batch, started, response))

    def _decode_advance(self, batch, started, response):
        latency.batch_mark("client.rpc.return", batch)
        speed_request_ids = tuple(entry.request_id for entry in batch.entries)
        for request_id in speed_request_ids:
            speed_span(request_id, "grpc_advance_batch", (time.perf_counter() - started) * 1000.0)
        recorder = performance_recorder()
        if recorder is not None:
            duration_ms = (time.perf_counter() - started) * 1000.0
            for entry in batch.entries:
                step = entry.next_step
                recorder.record_span(
                    "grpc_round_trip",
                    duration_ms,
                    request_id=entry.request_id,
                    step_id=step.step_id if step is not None else entry.previous_step_id,
                    dispatch_id=(
                        step.dispatch_id
                        if step is not None
                        else entry.previous_dispatch_id
                    ),
                )
        step_results = [
            _step_result_from_wire(item) for item in response.step_results
        ]
        result = AdvanceBatchResultMessage(
            protocol_version=response.protocol_version,
            domain_id=response.domain_id,
            batch_id=response.batch_id,
            step_results=step_results,
            error_code=response.error_code,
            error_message=response.error_message,
        )
        validate_batch_result_contract(batch, result)
        latency.batch_mark("client.decode.end", batch)
        return result

    def abort_request(self, request: AbortRequestMessage) -> AbortResponseMessage:
        return self.abort_request_future(request).result()

    def abort_request_future(self, request: AbortRequestMessage):
        call = self.stub.AbortRequest.future(
            dpb.DomainAbortRequest(
                protocol_version=request.protocol_version, request_id=request.request_id,
                domain_id=request.domain_id, error_code=request.error_code,
                error_message=request.error_message,
            ), timeout=self.timeout_s,
        )
        return _DecodedRpc(call, lambda response: AbortResponseMessage(
            ok=response.ok, request_id=response.request_id, domain_id=response.domain_id))

    def close(self) -> None:
        self.channel.close()


class _DecodedRpc:
    """Decode once on the waiting thread, never in a gRPC callback thread."""
    def __init__(self, call, decode):
        self.call = call
        self.decode = decode
        self.decoded = Future()

    def result(self, timeout=None):
        if self.decoded.done():
            return self.decoded.result()
        try:
            response = self.call.result(timeout=timeout)
        except grpc.FutureTimeoutError as exc:
            self.call.cancel()
            raise TimeoutError("timed out waiting for Domain RPC") from exc
        except grpc.RpcError as exc:
            latency.mark("client.rpc.error", error=type(exc).__name__)
            latency.flush()
            try:
                _raise_transport_error(exc)
                raise
            except Exception as error:
                self.decoded.set_exception(error)
                raise
        try:
            value = self.decode(response)
        except Exception as exc:
            self.decoded.set_exception(exc)
            raise
        self.decoded.set_result(value)
        return value

    def cancel(self):
        return self.call.cancel()


def _step_to_wire(step: MainToDomainStepMessage) -> dpb.MainToDomainStep:
    wire = dpb.MainToDomainStep(
        protocol_version=step.protocol_version,
        request_id=step.request_id,
        step_id=step.step_id,
        domain_id=step.domain_id,
        is_generate_step=step.is_generate_step,
        expects_diff=step.expects_diff,
        expects_commit=step.expects_commit,
        dispatch_id=step.dispatch_id,
        batch_index=step.batch_index,
    )
    if step.request_target is not None:
        wire.request_target.CopyFrom(request_target_to_wire(step.request_target))
    return wire


def _advance_entry_to_wire(entry: AdvanceEntryMessage) -> dpb.MainToDomainAdvance:
    wire = dpb.MainToDomainAdvance(
        request_id=entry.request_id,
        previous_step_id=entry.previous_step_id,
        previous_dispatch_id=entry.previous_dispatch_id,
        committed_token_ids=entry.committed_token_ids,
        finished=entry.finished,
        finish_reason=entry.finish_reason,
        cancel_dispatch_id=entry.cancel_dispatch_id,
        has_next_step=entry.next_step is not None,
    )
    if entry.next_step is not None:
        wire.next_step.CopyFrom(_step_to_wire(entry.next_step))
    if entry.canonical is not None:
        wire.canonical_identity.CopyFrom(
            canonical_identity_to_wire(entry.canonical)
        )
    return wire


def _step_result_from_wire(response: dpb.DomainStepResult) -> DomainStepResultMessage:
    return DomainStepResultMessage(
        protocol_version=response.protocol_version,
        request_id=response.request_id,
        step_id=response.step_id,
        domain_id=response.domain_id,
        sparse_diff=(
            sparse_diff_from_wire(response.sparse_diff)
            if response.HasField("sparse_diff")
            else None
        ),
        sparse_diff_mode=response.sparse_diff_mode,
        score_space=response.score_space,
        mask_token_count=response.mask_token_count,
        payload_bytes=response.payload_bytes,
        diff_latency_ms=response.diff_latency_ms,
        error_code=response.error_code,
        error_message=response.error_message,
        dispatch_id=int(response.dispatch_id),
        sparse_main_vocab_dist=(
            phase3_dist_from_wire(response.sparse_main_vocab_dist)
            if response.HasField("sparse_main_vocab_dist")
            else None
        ),
        wasted_forwards=int(response.wasted_forwards),
        rebuild_events=int(response.rebuild_events),
        canonical=(
            canonical_identity_from_wire(response.canonical_identity)
            if response.HasField("canonical_identity")
            else None
        ),
        progress=(
            progress_bundle_from_wire(response.progress_bundle)
            if response.HasField("progress_bundle")
            else None
        ),
        verification_bundle=(
            verification_bundle_from_wire(response.verification_bundle)
            if response.HasField("verification_bundle")
            else None
        ),
    )


def _raise_transport_error(exc: grpc.RpcError) -> None:
    if exc.code() == grpc.StatusCode.UNAVAILABLE:
        raise ConnectionError(str(exc)) from exc
    if exc.code() == grpc.StatusCode.DEADLINE_EXCEEDED:
        raise TimeoutError(str(exc)) from exc
