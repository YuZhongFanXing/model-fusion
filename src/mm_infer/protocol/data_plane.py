from __future__ import annotations

from dataclasses import dataclass

from mm_infer.utils.immutability import freeze_dataclass_containers

from .cache_report import stable_prompt_hash
from .phase2_contract import (
    CanonicalIdentity,
    DomainProgressBundle,
    RequestTarget,
    VerificationDiffBundle,
)
from .prompt_view import PromptViewAck, PromptViewDescriptor
from .phase3 import SparseMainVocabDist
from .sparse_diff import SparseDiff


@dataclass(frozen=True)
class OpenRequestMessage:
    protocol_version: int
    request_id: str
    domain_id: str
    model_name: str
    prompt_token_ids: list[int]
    tokenizer_id: str
    prompt_hash: str = ""
    cache_salt: str = ""
    sampling_params_ref: str = ""
    prompt_view: PromptViewDescriptor | None = None

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)


@dataclass(frozen=True)
class OpenRequestResponseMessage:
    accepted: bool
    request_id: str
    domain_id: str
    error_code: str = ""
    error_message: str = ""
    protocol_version: int = 3
    prompt_view_ack: PromptViewAck | None = None


@dataclass(frozen=True)
class MainToDomainStepMessage:
    protocol_version: int
    request_id: str
    step_id: int
    domain_id: str
    is_generate_step: bool
    expects_diff: bool
    expects_commit: bool
    dispatch_id: int = 0
    batch_index: int = 0
    request_target: RequestTarget | None = None


@dataclass(frozen=True)
class DomainStepResultMessage:
    protocol_version: int
    request_id: str
    step_id: int
    domain_id: str
    sparse_diff: SparseDiff | None
    sparse_diff_mode: str
    score_space: str
    mask_token_count: int
    payload_bytes: int
    diff_latency_ms: float
    error_code: str = ""
    error_message: str = ""
    dispatch_id: int = 0
    canonical: CanonicalIdentity | None = None
    progress: DomainProgressBundle | None = None
    verification_bundle: VerificationDiffBundle | None = None
    # Phase 3 cross-tokenizer payload (wire fields 20-22); None on Phase 1/2
    # rows.  main/session converts it into the Phase 1 SparseDiff contract.
    sparse_main_vocab_dist: SparseMainVocabDist | None = None
    wasted_forwards: int = 0
    rebuild_events: int = 0


@dataclass(frozen=True)
class AdvanceEntryMessage:
    request_id: str
    previous_step_id: int
    previous_dispatch_id: int
    committed_token_ids: list[int]
    finished: bool
    finish_reason: str = ""
    cancel_dispatch_id: int = 0
    next_step: MainToDomainStepMessage | None = None
    canonical: CanonicalIdentity | None = None

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)


@dataclass(frozen=True)
class AdvanceBatchMessage:
    protocol_version: int
    domain_id: str
    batch_id: int
    entries: list[AdvanceEntryMessage]

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)


@dataclass(frozen=True)
class AdvanceBatchResultMessage:
    protocol_version: int
    domain_id: str
    batch_id: int
    step_results: list[DomainStepResultMessage]
    error_code: str = ""
    error_message: str = ""

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)


@dataclass(frozen=True)
class AbortRequestMessage:
    protocol_version: int
    request_id: str
    domain_id: str
    error_code: str
    error_message: str


@dataclass(frozen=True)
class AbortResponseMessage:
    ok: bool
    request_id: str
    domain_id: str


def validate_open_request_contract(request: OpenRequestMessage) -> None:
    _require_v3(request.protocol_version)
    descriptor = request.prompt_view
    if descriptor is None:
        raise ValueError("protocol v3 OpenRequest requires PromptView descriptor")
    if descriptor.tokenizer_id != request.tokenizer_id:
        raise ValueError("PromptView tokenizer does not match OpenRequest")
    if descriptor.domain_token_count != len(request.prompt_token_ids):
        raise ValueError("PromptView token count does not match OpenRequest")
    domain_hash = stable_prompt_hash(
        list(request.prompt_token_ids), tokenizer_id=request.tokenizer_id
    )
    if descriptor.domain_prompt_hash != domain_hash:
        raise ValueError("PromptView hash does not match OpenRequest tokens")
    if request.prompt_hash and request.prompt_hash != descriptor.source_prompt_hash:
        raise ValueError("source prompt hash does not match PromptView descriptor")


def validate_open_response_contract(
    response: OpenRequestResponseMessage,
    *,
    expected_protocol_version: int,
) -> None:
    _require_v3(expected_protocol_version)
    if response.protocol_version != 3:
        raise ValueError("protocol v3 OpenResponse has the wrong version")
    if response.accepted and response.prompt_view_ack is None:
        raise ValueError("accepted protocol v3 OpenResponse requires PromptView ack")


def validate_prompt_view_ack(
    request: OpenRequestMessage,
    response: OpenRequestResponseMessage,
) -> None:
    _require_v3(request.protocol_version)
    if not response.accepted:
        return
    descriptor = request.prompt_view
    ack = response.prompt_view_ack
    if descriptor is None or ack is None:
        raise ValueError("accepted protocol v3 open requires PromptView identity")
    expected = (
        request.request_id,
        descriptor.subquery_id,
        descriptor.revision,
        descriptor.view_id,
        descriptor.domain_prompt_hash,
        descriptor.domain_token_count,
    )
    actual = (
        ack.request_id,
        ack.subquery_id,
        ack.revision,
        ack.view_id,
        ack.domain_prompt_hash,
        ack.domain_token_count,
    )
    if actual != expected:
        raise ValueError("PromptView ack identity does not match OpenRequest")


def validate_advance_entry_contract(
    entry: AdvanceEntryMessage,
    *,
    protocol_version: int,
) -> None:
    _require_v3(protocol_version)
    canonical = entry.canonical
    if canonical is None:
        raise ValueError("protocol v3 advance entry requires canonical identity")
    if canonical.prompt_view.request_id != entry.request_id:
        raise ValueError("advance entry request identity mismatch")
    if any(token_id < 0 for token_id in entry.committed_token_ids):
        raise ValueError("committed token IDs must be non-negative")
    if entry.next_step is not None:
        step = entry.next_step
        if step.request_target is None:
            raise ValueError("protocol v3 step requires RequestTarget")
        expected_canonical = CanonicalIdentity(
            prompt_view=canonical.prompt_view,
            canonical_index=(
                canonical.canonical_index + len(entry.committed_token_ids)
            ),
        )
        if step.request_target.canonical != expected_canonical:
            raise ValueError("RequestTarget canonical identity mismatch")
    elif not entry.finished and not entry.committed_token_ids:
        raise ValueError(
            "non-terminal protocol v3 entry requires commit tokens or RequestTarget"
        )


def validate_advance_batch_contract(batch: AdvanceBatchMessage) -> None:
    _require_v3(batch.protocol_version)
    seen_request_ids: set[str] = set()
    for entry in batch.entries:
        if entry.request_id in seen_request_ids:
            raise ValueError("AdvanceBatch contains duplicate request_id")
        seen_request_ids.add(entry.request_id)
        validate_advance_entry_contract(
            entry, protocol_version=batch.protocol_version
        )
        if entry.next_step is None:
            continue
        if entry.next_step.protocol_version != batch.protocol_version:
            raise ValueError("step protocol version does not match batch")
        if entry.next_step.request_id != entry.request_id:
            raise ValueError("step request identity does not match entry")
        if entry.next_step.domain_id != batch.domain_id:
            raise ValueError("step Domain identity does not match batch")


def validate_step_result_contract(result: DomainStepResultMessage) -> None:
    _require_v3(result.protocol_version)
    if result.canonical is None or result.progress is None:
        raise ValueError("protocol v3 result requires identity and progress")
    if result.progress.canonical != result.canonical:
        raise ValueError("result progress canonical identity mismatch")
    bundle = result.verification_bundle
    if bundle is not None:
        if bundle.canonical != result.canonical:
            raise ValueError("verification bundle canonical identity mismatch")
        if bundle.dispatch_id != result.dispatch_id:
            raise ValueError("verification bundle dispatch identity mismatch")


def validate_batch_result_contract(
    request: AdvanceBatchMessage,
    response: AdvanceBatchResultMessage,
) -> None:
    if response.protocol_version != request.protocol_version:
        raise ValueError("AdvanceBatch response protocol version mismatch")
    if response.domain_id != request.domain_id or response.batch_id != request.batch_id:
        raise ValueError("AdvanceBatch response identity mismatch")
    entries = {entry.request_id: entry for entry in request.entries}
    seen_results: set[str] = set()
    for result in response.step_results:
        validate_step_result_contract(result)
        if result.request_id in seen_results:
            raise ValueError("AdvanceBatch response contains duplicate request_id")
        seen_results.add(result.request_id)
        entry = entries.get(result.request_id)
        if entry is None or entry.next_step is None:
            raise ValueError("step result does not match a dispatched request")
        expected_step = entry.next_step
        if (
            result.step_id != expected_step.step_id
            or result.dispatch_id != expected_step.dispatch_id
            or result.domain_id != request.domain_id
        ):
            raise ValueError("step result dispatch identity mismatch")
        if result.canonical != expected_step.request_target.canonical:
            raise ValueError("step result canonical identity mismatch")
        target = expected_step.request_target
        bundle = result.verification_bundle
        if bundle is not None and (
            bundle.proposal_token_ids != target.proposal_token_ids
            or bundle.proposal_hash != target.proposal_hash
        ):
            raise ValueError("step result proposal identity mismatch")


def _require_v3(protocol_version: int) -> None:
    if protocol_version != 3:
        raise ValueError(
            f"unsupported data-plane protocol {protocol_version}; expected 3"
        )
