from __future__ import annotations

from dataclasses import dataclass
import math

from mm_infer.utils.immutability import freeze_dataclass_containers


@dataclass(frozen=True)
class Phase3MassLedger:
    remaining: float
    committed: float
    unknown: float
    impossible: float
    ngram: float
    dropped: float
    dropped_topk: float
    dropped_theta: float
    dropped_numeric: float

    def __post_init__(self) -> None:
        values = (
            self.remaining,
            self.committed,
            self.unknown,
            self.impossible,
            self.ngram,
            self.dropped,
            self.dropped_topk,
            self.dropped_theta,
            self.dropped_numeric,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("Phase 3 mass ledger values must be finite and non-negative")
        breakdown = self.dropped_topk + self.dropped_theta + self.dropped_numeric
        if breakdown > self.dropped + 1e-9:
            raise ValueError("Phase 3 dropped-mass breakdown exceeds dropped mass")


@dataclass(frozen=True)
class Phase3RoleWork:
    initial_prefill_forwards: int = 0
    initial_prefill_slots: int = 0
    canonical_warm_forwards: int = 0
    canonical_warm_slots: int = 0
    verification_forwards: int = 0
    verification_slots: int = 0

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 0 for value in self.as_dict().values()):
            raise ValueError("model work counters must be non-negative integers")

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Phase3WorkSnapshot:
    snapshot_index: int
    complete: bool
    base: Phase3RoleWork
    domain: Phase3RoleWork

    def __post_init__(self) -> None:
        if type(self.snapshot_index) is not int or self.snapshot_index < 0:
            raise ValueError("work snapshot index must be non-negative")
        if type(self.complete) is not bool:
            raise ValueError("work snapshot completeness must be boolean")
        if not isinstance(self.base, Phase3RoleWork) or not isinstance(self.domain, Phase3RoleWork):
            raise ValueError("work snapshot must contain both model roles")

    def as_dict(self) -> dict:
        return {"snapshot_index": self.snapshot_index, "complete": self.complete,
                "base": self.base.as_dict(), "domain": self.domain.as_dict()}

    @classmethod
    def from_dict(cls, value: object) -> "Phase3WorkSnapshot":
        if not isinstance(value, dict) or set(value) != {"snapshot_index", "complete", "base", "domain"}:
            raise ValueError("invalid work snapshot fields")
        roles = {}
        for role in ("base", "domain"):
            counts = value[role]
            if not isinstance(counts, dict) or set(counts) != set(Phase3RoleWork.__dataclass_fields__):
                raise ValueError("incomplete model work counters")
            roles[role] = Phase3RoleWork(**counts)
        return cls(value["snapshot_index"], value["complete"], **roles)


@dataclass(frozen=True)
class SparseMainVocabDist:
    token_ids: list[int]
    domain_logprobs: list[float]
    base_logprobs: list[float]
    domain_ledger: Phase3MassLedger
    base_ledger: Phase3MassLedger
    forward_count: int
    round_depth: int = 0
    reached_max_depth: bool = False
    committer_seconds: float = 0.0
    assigner_seconds: float = 0.0
    tree_forward_seconds: float = 0.0
    payload_ready_seconds: float = 0.0
    work: Phase3WorkSnapshot | None = None

    def __post_init__(self) -> None:
        size = len(self.token_ids)
        if len(self.domain_logprobs) != size or len(self.base_logprobs) != size:
            raise ValueError(
                "Phase 3 token IDs and Domain/Base logprob rows must have equal length"
            )
        if len(set(self.token_ids)) != size or any(
            type(token_id) is not int or token_id < 0 for token_id in self.token_ids
        ):
            raise ValueError("Phase 3 token IDs must be unique and non-negative")
        if any(
            math.isnan(value) or value == math.inf
            for value in (*self.domain_logprobs, *self.base_logprobs)
        ):
            raise ValueError("Phase 3 logprobs must not contain NaN or positive infinity")
        if type(self.forward_count) is not int or self.forward_count < 0:
            raise ValueError("Phase 3 forward_count must be non-negative")
        if self.work is not None and not isinstance(self.work, Phase3WorkSnapshot):
            raise ValueError("Phase 3 work must be a typed snapshot or absent")
        if type(self.round_depth) is not int or self.round_depth < 0:
            raise ValueError("Phase 3 round_depth must be non-negative")
        timings = (
            self.committer_seconds,
            self.assigner_seconds,
            self.tree_forward_seconds,
            self.payload_ready_seconds,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in timings):
            raise ValueError("Phase 3 timings must be finite and non-negative")
        freeze_dataclass_containers(self)


@dataclass(frozen=True)
class ColumnTopKResult:
    request_id: str
    round_id: int
    token_ids: tuple[tuple[int, ...], ...]
    logits: tuple[tuple[float, ...], ...]
    log_normalizers: tuple[float, ...]
    forward_seconds: float = 0.0

    def __post_init__(self) -> None:
        if not self.request_id or self.round_id < 0:
            raise ValueError("invalid Top-K request or round")
        if not self.token_ids or len(self.token_ids) != len(self.logits):
            raise ValueError("Top-K rows are empty or misaligned")
        if len(self.log_normalizers) != len(self.token_ids):
            raise ValueError("Top-K normalizers are misaligned")
        for ids, values in zip(self.token_ids, self.logits, strict=True):
            if not ids or len(ids) != len(values):
                raise ValueError("Top-K token and logit rows are misaligned")
            if any(type(token_id) is not int or token_id < 0 for token_id in ids):
                raise ValueError("Top-K token IDs must be non-negative integers")
            if len(set(ids)) != len(ids):
                raise ValueError("Top-K token IDs must be unique within each row")
            if any(not math.isfinite(value) for value in values):
                raise ValueError("Top-K logits must be finite")
        if any(not math.isfinite(value) for value in self.log_normalizers):
            raise ValueError("Top-K normalizers must be finite")
        if not math.isfinite(self.forward_seconds) or self.forward_seconds < 0.0:
            raise ValueError("Top-K forward time must be finite and non-negative")

    def probability_rows(self) -> tuple[dict[int, float], ...]:
        """Return full-vocabulary-normalized sparse rows with implicit residual."""
        rows = []
        for ids, logits, normalizer in zip(
            self.token_ids, self.logits, self.log_normalizers, strict=True
        ):
            row = {
                token_id: math.exp(logit - normalizer)
                for token_id, logit in zip(ids, logits, strict=True)
            }
            # The transported float normalizer can round slightly below the
            # true logsumexp. A sparse subset cannot carry more than unit mass;
            # project only that numeric overshoot back to one while preserving
            # every Top-K relative weight.
            total = sum(row.values())
            if total > 1.0:
                row = {
                    token_id: probability / total
                    for token_id, probability in row.items()
                }
            rows.append(row)
        return tuple(rows)

    def as_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "round_id": self.round_id,
            "token_ids": [list(row) for row in self.token_ids],
            "logits": [list(row) for row in self.logits],
            "log_normalizers": list(self.log_normalizers),
            "forward_seconds": self.forward_seconds,
        }

    @classmethod
    def from_dict(cls, value: object) -> "ColumnTopKResult":
        required = {"request_id", "round_id", "token_ids", "logits", "log_normalizers"}
        if not isinstance(value, dict) or not required.issubset(value) or set(value) - (
            required | {"forward_seconds", "stale"}
        ):
            raise ValueError("invalid column Top-K payload")
        return cls(
            request_id=value["request_id"],
            round_id=value["round_id"],
            token_ids=tuple(tuple(row) for row in value["token_ids"]),
            logits=tuple(tuple(row) for row in value["logits"]),
            log_normalizers=tuple(value["log_normalizers"]),
            forward_seconds=float(value.get("forward_seconds", 0.0)),
        )




