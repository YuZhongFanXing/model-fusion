from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum

from mm_infer.protocol.cache_report import PrefixCacheReport
from mm_infer.protocol.sparse_diff import SparseDiff
from mm_infer.utils.immutability import freeze_dataclass_containers


PHASE2_REQUIRED_CAPABILITIES = frozenset(
    {
        "data_plane_v3",
        "prompt_view_v1",
        "independent_cache_progress_v1",
        "scheduler_target_fence_v1",
        "multi_token_commit_v1",
    }
)

SUBQUERY_ROLLOVER_CAPABILITY = "subquery_rollover_v1"
SPECULATIVE_FUSION_CAPABILITY = "speculative_fusion_v1"


class EngineRole(str, Enum):
    BASE = "base"
    DOMAIN_MODEL = "domain_model"


class EnginePhase(str, Enum):
    OPEN = "open"
    WARMING = "warming"
    WARM_READY = "warm_ready"
    LOGITS_READY = "logits_ready"
    WAITING_COMMIT = "waiting_commit"
    TERMINAL = "terminal"


class TargetPhase(str, Enum):
    WARM = "warm"
    BOUNDARY_LOGITS = "boundary_logits"
    DECODE = "decode"
    TERMINAL = "terminal"


class OperationKind(str, Enum):
    OPEN = "open"
    ACK = "ack"
    PROGRESS = "progress"
    DIFF = "diff"
    COMMIT = "commit"


class VerificationPositionKind(str, Enum):
    TARGET = "target"
    BONUS = "bonus"


@dataclass(frozen=True)
class PromptViewIdentity:
    request_id: str
    subquery_id: int
    revision: int
    view_id: str

    def __post_init__(self) -> None:
        if not self.request_id or not self.view_id:
            raise ValueError("request_id and view_id are required")
        if self.subquery_id < 0 or self.revision < 0:
            raise ValueError("subquery_id and revision must be non-negative")


@dataclass(frozen=True)
class CanonicalIdentity:
    prompt_view: PromptViewIdentity
    canonical_index: int

    def __post_init__(self) -> None:
        if self.canonical_index < 0:
            raise ValueError("canonical_index must be non-negative")


@dataclass(frozen=True)
class CanonicalCommit:
    """A final Main-authored append to the request-wide canonical ledger."""

    canonical_before: CanonicalIdentity
    dispatch_id: int
    token_ids: tuple[int, ...]
    payload_hash: str
    finished: bool = False

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)
        if self.dispatch_id <= 0:
            raise ValueError("canonical commit dispatch_id must be positive")
        if not self.payload_hash:
            raise ValueError("canonical commit payload_hash is required")
        if any(token_id < 0 for token_id in self.token_ids):
            raise ValueError("canonical commit token IDs must be non-negative")
        if not self.token_ids and not self.finished:
            raise ValueError("an empty canonical commit must be terminal")

    @property
    def canonical_after(self) -> CanonicalIdentity:
        return CanonicalIdentity(
            prompt_view=self.canonical_before.prompt_view,
            canonical_index=(
                self.canonical_before.canonical_index + len(self.token_ids)
            ),
        )


@dataclass(frozen=True)
class SubQueryHandoff:
    """Proof that a new Domain view continues one client request ledger."""

    previous_view: PromptViewIdentity
    next_view: PromptViewIdentity
    canonical_index: int
    source_output_token_count: int
    source_output_hash: str

    def __post_init__(self) -> None:
        if self.previous_view.request_id != self.next_view.request_id:
            raise ValueError("SubQuery handoff cannot change request_id")
        if self.next_view.subquery_id != self.previous_view.subquery_id + 1:
            raise ValueError("SubQuery handoff must advance subquery_id by one")
        if self.next_view.view_id == self.previous_view.view_id:
            raise ValueError("SubQuery handoff requires a new view_id")
        if self.next_view.revision < self.previous_view.revision:
            raise ValueError("SubQuery handoff cannot regress revision")
        if self.canonical_index < 0:
            raise ValueError("handoff canonical_index must be non-negative")
        if self.source_output_token_count != self.canonical_index:
            raise ValueError(
                "handoff source output count must equal the global canonical index"
            )
        if not self.source_output_hash:
            raise ValueError("handoff source_output_hash is required")


@dataclass(frozen=True)
class VerificationDiffPosition:
    position_index: int
    position_kind: VerificationPositionKind
    prefix_hash: str
    sparse_diff: SparseDiff

    def __post_init__(self) -> None:
        if self.position_index < 0:
            raise ValueError("verification position_index must be non-negative")
        if not self.prefix_hash:
            raise ValueError("verification prefix_hash is required")


@dataclass(frozen=True)
class VerificationDiffBundle:
    """Position-complete Domain corrections for one speculative dispatch."""

    canonical: CanonicalIdentity
    dispatch_id: int
    proposal_token_ids: tuple[int, ...]
    proposal_hash: str
    positions: tuple[VerificationDiffPosition, ...]

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)
        if self.dispatch_id <= 0:
            raise ValueError("verification dispatch_id must be positive")
        if any(token_id < 0 for token_id in self.proposal_token_ids):
            raise ValueError("proposal token IDs must be non-negative")
        expected_hash = stable_token_sequence_hash(self.proposal_token_ids)
        if self.proposal_hash != expected_hash:
            raise ValueError("proposal_hash does not match proposal_token_ids")
        expected_count = len(self.proposal_token_ids) + 1
        if len(self.positions) != expected_count:
            raise ValueError(
                "verification bundle must contain every target and bonus position"
            )
        for index, position in enumerate(self.positions):
            if position.position_index != index:
                raise ValueError("verification positions must be contiguous and ordered")
            expected_kind = (
                VerificationPositionKind.BONUS
                if index == expected_count - 1
                else VerificationPositionKind.TARGET
            )
            if position.position_kind != expected_kind:
                raise ValueError("verification position kind does not match its index")
            expected_prefix_hash = stable_token_sequence_hash(
                self.proposal_token_ids[:index]
            )
            if position.prefix_hash != expected_prefix_hash:
                raise ValueError(
                    "verification prefix_hash does not match the proposal prefix"
                )


def stable_token_sequence_hash(token_ids: tuple[int, ...] | list[int]) -> str:
    normalized = [int(token_id) for token_id in token_ids]
    if any(token_id < 0 for token_id in normalized):
        raise ValueError("token sequence IDs must be non-negative")
    encoded = json.dumps(normalized, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class MessageIdentity:
    operation: OperationKind
    canonical: CanonicalIdentity
    dispatch_id: int = 0
    engine_role: EngineRole | None = None
    progress_epoch: int = 0
    target_epoch: int = 0

    def __post_init__(self) -> None:
        if self.dispatch_id < 0:
            raise ValueError("dispatch_id must be non-negative")
        if self.progress_epoch < 0 or self.target_epoch < 0:
            raise ValueError("epochs must be non-negative")

    @property
    def idempotency_key(self) -> tuple[object, ...]:
        view = self.canonical.prompt_view
        return (
            self.operation.value,
            view.request_id,
            view.subquery_id,
            view.revision,
            view.view_id,
            self.canonical.canonical_index,
            self.dispatch_id,
            self.engine_role.value if self.engine_role is not None else "",
            self.progress_epoch,
            self.target_epoch,
        )


@dataclass(frozen=True)
class EngineProgress:
    canonical: CanonicalIdentity
    engine_role: EngineRole
    phase: EnginePhase
    num_computed_tokens: int
    progress_epoch: int
    cache_observation: PrefixCacheReport | None = None

    def __post_init__(self) -> None:
        if self.num_computed_tokens < 0 or self.progress_epoch < 0:
            raise ValueError("progress values must be non-negative")

    @property
    def message_identity(self) -> MessageIdentity:
        return MessageIdentity(
            operation=OperationKind.PROGRESS,
            canonical=self.canonical,
            engine_role=self.engine_role,
            progress_epoch=self.progress_epoch,
        )


@dataclass(frozen=True)
class RequestTarget:
    canonical: CanonicalIdentity
    phase: TargetPhase
    max_computed_tokens: int
    target_epoch: int
    proposal_token_ids: tuple[int, ...] = ()
    proposal_hash: str = ""

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)
        if self.max_computed_tokens < 0 or self.target_epoch < 0:
            raise ValueError("target values must be non-negative")
        if any(token_id < 0 for token_id in self.proposal_token_ids):
            raise ValueError("proposal token IDs must be non-negative")
        expected_hash = stable_token_sequence_hash(self.proposal_token_ids)
        if not self.proposal_hash:
            object.__setattr__(self, "proposal_hash", expected_hash)
        elif self.proposal_hash != expected_hash:
            raise ValueError("proposal_hash does not match proposal_token_ids")

    @property
    def verification_width(self) -> int:
        return len(self.proposal_token_ids) + 1


@dataclass(frozen=True)
class DomainProgressBundle:
    canonical: CanonicalIdentity
    base: EngineProgress | None = None
    domain_model: EngineProgress | None = None

    def __post_init__(self) -> None:
        for expected_role, progress in (
            (EngineRole.BASE, self.base),
            (EngineRole.DOMAIN_MODEL, self.domain_model),
        ):
            if progress is None:
                continue
            if progress.engine_role != expected_role:
                raise ValueError(
                    f"{expected_role.value} progress has the wrong engine role"
                )
            if progress.canonical != self.canonical:
                raise ValueError("progress bundle contains mixed canonical identities")
        if self.base is None and self.domain_model is None:
            raise ValueError("progress bundle must contain at least one engine")


class ContractViolation(ValueError):
    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


class Phase2RequestOracle:
    """Pure-memory reference for protocol v3 identity and ordering rules."""

    _PHASE_ORDER = {
        EnginePhase.OPEN: 0,
        EnginePhase.WARMING: 1,
        EnginePhase.WARM_READY: 2,
        EnginePhase.LOGITS_READY: 3,
        EnginePhase.WAITING_COMMIT: 4,
        EnginePhase.TERMINAL: 5,
    }

    def __init__(self, prompt_view: PromptViewIdentity) -> None:
        self.prompt_view = prompt_view
        self.canonical_index = 0
        self.terminal_reason = ""
        self.progress_by_engine: dict[EngineRole, EngineProgress] = {}
        self.current_target: RequestTarget | None = None
        self._payload_by_key: dict[tuple[object, ...], str] = {}
        self._open_recorded = False
        self._ack_recorded = False
        self._accepted_diff_keys: set[tuple[object, ...]] = set()

    def record_open_or_ack(
        self,
        operation: OperationKind,
        *,
        payload_hash: str,
    ) -> bool:
        if operation not in {OperationKind.OPEN, OperationKind.ACK}:
            raise ValueError("operation must be open or ack")
        if operation == OperationKind.ACK and not self._open_recorded:
            raise ContractViolation("AckBeforeOpen", "ack requires an accepted open")
        identity = MessageIdentity(
            operation=operation,
            canonical=CanonicalIdentity(self.prompt_view, 0),
        )
        accepted = self._record_once(identity.idempotency_key, payload_hash)
        if operation == OperationKind.OPEN:
            self._open_recorded = True
        else:
            self._ack_recorded = True
        return accepted

    def observe_progress(
        self,
        progress: EngineProgress,
        *,
        payload_hash: str,
    ) -> bool:
        key = (
            *progress.message_identity.idempotency_key,
            progress.phase.value,
            progress.num_computed_tokens,
        )
        if self._is_duplicate(key, payload_hash):
            return False
        self._ensure_active()
        self._ensure_acknowledged()
        self._validate_canonical(progress.canonical)
        previous = self.progress_by_engine.get(progress.engine_role)
        if previous is None and progress.phase not in {
            EnginePhase.OPEN,
            EnginePhase.WARMING,
        }:
            raise ContractViolation(
                "InvalidInitialProgress",
                "initial engine progress must be open or warming",
            )
        if previous is not None:
            if progress.progress_epoch < previous.progress_epoch:
                raise ContractViolation(
                    "StaleProgressEpoch", "progress epoch is older than current"
                )
            if progress.progress_epoch == previous.progress_epoch:
                if progress.num_computed_tokens < previous.num_computed_tokens:
                    raise ContractViolation(
                        "ProgressRegression", "computed token count regressed"
                    )
                if self._PHASE_ORDER[progress.phase] < self._PHASE_ORDER[previous.phase]:
                    raise ContractViolation(
                        "ProgressPhaseRegression", "engine phase regressed"
                    )
            elif progress.phase not in {EnginePhase.OPEN, EnginePhase.WARMING}:
                raise ContractViolation(
                    "InvalidPreemptProgress",
                    "a new progress epoch must restart from open or warming",
                )
        accepted = self._record_once(key, payload_hash)
        if accepted:
            self.progress_by_engine[progress.engine_role] = progress
        return accepted

    def set_target(self, target: RequestTarget, *, payload_hash: str) -> bool:
        key = (
            "target",
            *self._canonical_key(target.canonical),
            target.target_epoch,
        )
        if self._is_duplicate(key, payload_hash):
            return False
        self._ensure_active()
        self._ensure_acknowledged()
        self._validate_canonical(target.canonical)
        previous = self.current_target
        if previous is not None:
            if target.target_epoch < previous.target_epoch:
                raise ContractViolation(
                    "StaleTargetEpoch", "target epoch is older than current"
                )
            if target.target_epoch == previous.target_epoch and target != previous:
                raise ContractViolation(
                    "IdempotencyConflict", "target payload changed within an epoch"
                )
        accepted = self._record_once(key, payload_hash)
        if accepted:
            self.current_target = target
        return accepted

    def accept_diff(
        self,
        *,
        canonical: CanonicalIdentity,
        dispatch_id: int,
        payload_hash: str,
    ) -> bool:
        identity = MessageIdentity(
            operation=OperationKind.DIFF,
            canonical=canonical,
            dispatch_id=dispatch_id,
        )
        if self._is_duplicate(identity.idempotency_key, payload_hash):
            return False
        self._ensure_active()
        self._ensure_acknowledged()
        self._validate_canonical(canonical)
        if dispatch_id <= 0:
            raise ContractViolation(
                "InvalidDispatchIdentity", "diff dispatch_id must be positive"
            )
        for role in EngineRole:
            progress = self.progress_by_engine.get(role)
            if progress is None or progress.phase != EnginePhase.LOGITS_READY:
                raise ContractViolation(
                    "DiffBeforeLogitsReady", f"{role.value} logits are not ready"
                )
        accepted = self._record_once(identity.idempotency_key, payload_hash)
        if accepted:
            self._accepted_diff_keys.add(identity.idempotency_key)
            for role, progress in tuple(self.progress_by_engine.items()):
                self.progress_by_engine[role] = EngineProgress(
                    canonical=progress.canonical,
                    engine_role=progress.engine_role,
                    phase=EnginePhase.WAITING_COMMIT,
                    num_computed_tokens=progress.num_computed_tokens,
                    progress_epoch=progress.progress_epoch,
                    cache_observation=progress.cache_observation,
                )
        return accepted

    def commit(
        self,
        *,
        canonical: CanonicalIdentity,
        dispatch_id: int,
        token_ids: tuple[int, ...],
        payload_hash: str,
    ) -> bool:
        identity = MessageIdentity(
            operation=OperationKind.COMMIT,
            canonical=canonical,
            dispatch_id=dispatch_id,
        )
        existing_payload = self._payload_by_key.get(identity.idempotency_key)
        if existing_payload is not None:
            if existing_payload != payload_hash:
                raise ContractViolation(
                    "IdempotencyConflict", "commit payload changed for the same key"
                )
            return False
        self._ensure_active()
        self._validate_canonical(canonical)
        if dispatch_id <= 0 or not token_ids:
            raise ContractViolation(
                "InvalidCommit", "commit requires dispatch_id and token_ids"
            )
        if any(token_id < 0 for token_id in token_ids):
            raise ContractViolation(
                "InvalidCommit", "commit token IDs must be non-negative"
            )
        diff_key = MessageIdentity(
            operation=OperationKind.DIFF,
            canonical=canonical,
            dispatch_id=dispatch_id,
        ).idempotency_key
        if diff_key not in self._accepted_diff_keys:
            raise ContractViolation(
                "CommitBeforeDiff", "commit requires an accepted diff identity"
            )
        self._payload_by_key[identity.idempotency_key] = payload_hash
        self.canonical_index += len(token_ids)
        return True

    def terminate(self, reason: str) -> bool:
        if not reason:
            raise ValueError("terminal reason is required")
        if self.terminal_reason:
            if self.terminal_reason != reason:
                raise ContractViolation(
                    "TerminalConflict", "request already has a terminal reason"
                )
            return False
        self.terminal_reason = reason
        return True

    def _canonical(self) -> CanonicalIdentity:
        return CanonicalIdentity(self.prompt_view, self.canonical_index)

    def _validate_canonical(self, canonical: CanonicalIdentity) -> None:
        if canonical.prompt_view != self.prompt_view:
            if canonical.prompt_view.revision < self.prompt_view.revision:
                code = "StalePromptViewRevision"
            else:
                code = "PromptViewIdentityMismatch"
            raise ContractViolation(code, "prompt view identity does not match")
        if canonical.canonical_index != self.canonical_index:
            raise ContractViolation(
                "CanonicalIndexGap",
                f"expected canonical index {self.canonical_index}",
            )

    def _ensure_active(self) -> None:
        if self.terminal_reason:
            raise ContractViolation("RequestTerminal", "request is terminal")

    def _ensure_acknowledged(self) -> None:
        if not self._ack_recorded:
            raise ContractViolation(
                "OpenNotAcknowledged", "runtime updates require an open ack"
            )

    def _record_once(self, key: tuple[object, ...], payload_hash: str) -> bool:
        if not payload_hash:
            raise ValueError("payload_hash is required")
        existing = self._payload_by_key.get(key)
        if existing is None:
            self._payload_by_key[key] = payload_hash
            return True
        if existing != payload_hash:
            raise ContractViolation(
                "IdempotencyConflict", "payload changed for the same identity"
            )
        return False

    def _is_duplicate(self, key: tuple[object, ...], payload_hash: str) -> bool:
        existing = self._payload_by_key.get(key)
        if existing is None:
            return False
        if existing != payload_hash:
            raise ContractViolation(
                "IdempotencyConflict", "payload changed for the same identity"
            )
        return True

    @staticmethod
    def _canonical_key(canonical: CanonicalIdentity) -> tuple[object, ...]:
        view = canonical.prompt_view
        return (
            view.request_id,
            view.subquery_id,
            view.revision,
            view.view_id,
            canonical.canonical_index,
        )
