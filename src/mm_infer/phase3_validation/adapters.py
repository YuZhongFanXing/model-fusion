"""Small deterministic adapters used by the Phase 3 validator and its tests."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Protocol, Sequence

from mm_infer.phase3_validation.types import SpecialSymbol, TokenPiece


class ModelAdapter(Protocol):
    @property
    def model_count(self) -> int: ...

    def next_distributions(
        self, paths: Sequence[tuple[int, ...]]
    ) -> Sequence[tuple[Mapping[int, float], ...]]: ...

    def token_piece(self, token_id: int) -> TokenPiece: ...


class CommitterAdapter(Protocol):
    def first_token(self, pending: bytes, prefix: bytes = b"") -> int | None: ...

    def first_token_closed(self, pending: bytes, prefix: bytes = b"") -> int | None: ...


class AssignerAdapter(Protocol):
    def assign(
        self, context: bytes, pending: bytes, prefix: bytes = b""
    ) -> Mapping[int, float]: ...


@dataclass
class LookupModel:
    """A shared-support lookup model with one distribution table per model."""

    tables: tuple[Mapping[tuple[int, ...], Mapping[int, float]], ...]
    pieces: Mapping[int, TokenPiece]

    @property
    def model_count(self) -> int:
        return len(self.tables)

    @property
    def token_pieces(self) -> Mapping[int, TokenPiece]:
        return self.pieces

    @property
    def special_tokens(self) -> Mapping[int, str]:
        return {
            token_id: piece.name
            for token_id, piece in self.pieces.items()
            if isinstance(piece, SpecialSymbol)
        }

    def next_distributions(
        self, paths: Sequence[tuple[int, ...]]
    ) -> Sequence[tuple[Mapping[int, float], ...]]:
        output = []
        for path in paths:
            distributions = tuple(table.get(path, {}) for table in self.tables)
            for distribution in distributions:
                total = sum(distribution.values())
                if distribution and (
                    not math.isfinite(total) or abs(total - 1.0) > 1e-9
                ):
                    raise ValueError(f"distribution at {path!r} sums to {total}")
                if any(
                    not math.isfinite(probability) or probability < 0.0
                    for probability in distribution.values()
                ):
                    raise ValueError(f"negative probability at {path!r}")
            output.append(distributions)
        return output

    def token_piece(self, token_id: int) -> TokenPiece:
        try:
            return self.pieces[token_id]
        except KeyError as exc:
            raise ValueError(f"missing token piece for id {token_id}") from exc


@dataclass(frozen=True)
class ClosedPrefixCommitter:
    """Test committer: a token closes once pending matches a configured prefix."""

    prefixes: Mapping[bytes, int]

    def first_token(self, pending: bytes, prefix: bytes = b"") -> int | None:
        del prefix
        matches = {
            token_id
            for value, token_id in self.prefixes.items()
            if pending.startswith(value)
        }
        return next(iter(matches)) if len(matches) == 1 else None

    def first_token_closed(self, pending: bytes, prefix: bytes = b"") -> int | None:
        token_id = self.first_token(pending, prefix)
        if token_id is not None:
            return token_id
        matches = [
            (len(value), token_id)
            for value, token_id in self.prefixes.items()
            if value.startswith(pending) or pending.startswith(value)
        ]
        return max(matches)[1] if matches else None


@dataclass(frozen=True)
class DeterministicAssigner:
    """A context-independent assigner suitable for state-machine tests."""

    distribution: Mapping[int, float]

    def __post_init__(self) -> None:
        total = sum(self.distribution.values())
        if (
            not self.distribution
            or not math.isfinite(total)
            or abs(total - 1.0) > 1e-9
            or any(
                not math.isfinite(probability) or probability < 0.0
                for probability in self.distribution.values()
            )
        ):
            raise ValueError("assigner distribution must sum to one")

    def assign(
        self, context: bytes, pending: bytes, prefix: bytes = b""
    ) -> Mapping[int, float]:
        del context, pending, prefix
        return dict(self.distribution)
