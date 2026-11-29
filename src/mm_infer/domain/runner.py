from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from mm_infer.protocol.phase3 import SparseMainVocabDist
from mm_infer.protocol import (
    EnginePhase,
    RequestTarget,
    SparseDiff,
    VerificationDiffBundle,
)
from mm_infer.utils.immutability import freeze_dataclass_containers


@dataclass(frozen=True)
class DomainForwardTrace:
    request_id: str
    context_token_ids: list[int]
    local_argmax_token_id: int
    captured_logits: list[float]
    sparse_diff: SparseDiff | None = None
    num_cached_tokens_total: int | None = None
    prefix_cache_enabled: bool | None = None
    num_local_cached_tokens: int | None = None
    num_external_cached_tokens: int | None = None

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)


@dataclass(frozen=True)
class DomainCommitTrace:
    request_id: str
    committed_token_ids: list[int]
    local_argmax_token_id: int
    finished: bool
    context_token_ids_after_commit: list[int]

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)


@dataclass(frozen=True)
class DomainTargetExecution:
    """One target attempt with independent Base and Domain model progress."""

    base_phase: EnginePhase
    domain_phase: EnginePhase
    base_num_computed_tokens: int
    domain_num_computed_tokens: int
    sparse_diff: SparseDiff | None = None
    verification_bundle: VerificationDiffBundle | None = None
    base_progress_epoch: int = 0
    domain_progress_epoch: int = 0
    base_prefix_cache_enabled: bool = False
    base_num_local_cached_tokens: int = 0
    base_num_external_cached_tokens: int = 0
    domain_prefix_cache_enabled: bool = False
    # Phase 3 payload carrier (mm_infer.domain.phase3_runner); None elsewhere.
    phase3_payload: "SparseMainVocabDist | None" = None
    wasted_forwards: int = 0
    rebuild_events: int = 0
    domain_num_local_cached_tokens: int = 0
    domain_num_external_cached_tokens: int = 0


@dataclass(frozen=True)
class DomainTargetBatchItem:
    request_id: str
    target: RequestTarget
    step_id: int
    dispatch_id: int


class DomainRunner(Protocol):
    def open_view(
        self,
        request_id: str,
        prompt_token_ids: tuple[int, ...],
        *,
        cache_salt: str = "",
    ) -> None:
        raise NotImplementedError

    def prepare_target(
        self,
        request_id: str,
        target: RequestTarget,
        *,
        step_id: int,
        dispatch_id: int,
    ) -> DomainTargetExecution:
        raise NotImplementedError

    def prepare_target_batch(
        self,
        items: list[DomainTargetBatchItem],
    ) -> dict[str, DomainTargetExecution | Exception]:
        raise NotImplementedError

    def commit_canonical(
        self,
        request_id: str,
        token_ids: tuple[int, ...],
        *,
        finished: bool,
    ) -> DomainCommitTrace:
        raise NotImplementedError

    def abort_view(self, request_id: str) -> None:
        raise NotImplementedError

    def context_for(self, request_id: str) -> list[int]:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError
