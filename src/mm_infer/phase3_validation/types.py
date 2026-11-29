"""Core types for the deterministic Phase 3 offline validator."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Mapping


class BeamStatus(str, Enum):
    SELECTED = "selected"
    PENDING = "pending"
    IMPOSSIBLE = "impossible"


@dataclass(frozen=True)
class SpecialSymbol:
    name: str


TokenPiece = bytes | SpecialSymbol
Symbol = int | SpecialSymbol


@dataclass
class Beam:
    """One shared path with one probability mass per driving model."""

    path: tuple[int, ...]
    pending: bytes
    mass: tuple[float, ...]
    symbols: tuple[Symbol, ...] = ()
    status: BeamStatus = BeamStatus.PENDING
    terminal_special: SpecialSymbol | None = None
    children: tuple["Beam", ...] | None = field(default=None, repr=False)
    expansion_constraint: tuple[Symbol, ...] | None = field(default=None, repr=False)


@dataclass(frozen=True)
class ConversionConfig:
    theta: float = 0.05
    tau: float = 0.05
    tree_width: int = 4
    beam_limit: int = 8
    max_depth: int = 4
    top_k: int = 256
    prefix_rescue_top_k: int = 0
    min_conditional_output_mass: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.theta) or not 0.0 <= self.theta < 1.0:
            raise ValueError("theta must be in [0, 1)")
        if not math.isfinite(self.tau) or not 0.0 <= self.tau < 1.0:
            raise ValueError("tau must be in [0, 1)")
        if self.tree_width <= 0:
            raise ValueError("tree_width must be positive")
        if self.beam_limit <= 0 or self.beam_limit % self.tree_width:
            raise ValueError("beam_limit must be a positive multiple of tree_width")
        if self.beam_limit % 2:
            raise ValueError("beam_limit must be even")
        if self.max_depth <= 0:
            raise ValueError("max_depth must be positive")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.prefix_rescue_top_k < 0:
            raise ValueError("prefix_rescue_top_k must be non-negative")
        if (
            not math.isfinite(self.min_conditional_output_mass)
            or not 0.0 <= self.min_conditional_output_mass <= 1.0
        ):
            raise ValueError("min_conditional_output_mass must be in [0, 1]")


@dataclass
class MassLedger:
    remaining: float = 1.0
    committed: float = 0.0
    unknown: float = 0.0
    impossible: float = 0.0
    ngram: float = 0.0
    dropped: float = 0.0
    dropped_topk: float = 0.0
    dropped_theta: float = 0.0
    dropped_numeric: float = 0.0

    @property
    def settled(self) -> float:
        return self.committed + self.unknown + self.impossible + self.ngram

    @property
    def active(self) -> float:
        return self.remaining - self.settled


@dataclass(frozen=True)
class BeamSnapshot:
    path: tuple[int, ...]
    pending: bytes
    mass: tuple[float, ...]
    status: BeamStatus
    terminal_special: str | None
    disposition: str


@dataclass(frozen=True)
class RoundTrace:
    depth: int
    candidate_count: int
    tail_count: int
    committed_count: int
    impossible_count: int
    ngram_count: int
    width_count: int
    forward_count: int
    ledgers: tuple[MassLedger, ...]
    width_paths: tuple[tuple[int, ...], ...] = ()
    tail_paths: tuple[tuple[int, ...], ...] = ()
    committed_paths: tuple[tuple[int, ...], ...] = ()
    unknown_paths: tuple[tuple[int, ...], ...] = ()
    impossible_paths: tuple[tuple[int, ...], ...] = ()
    ngram_paths: tuple[tuple[int, ...], ...] = ()
    # Terminal corpus-assigner leaves for each ngram path.  These are Main-vocab
    # outcomes, not candidates for the next tree round.
    ngram_assignments: tuple[
        tuple[tuple[int, ...], tuple[tuple[int, float], ...]], ...
    ] = ()
    # Auditable decision inputs captured at the instant theta/tau are applied.
    theta: float | None = None
    tau: float | None = None
    n_before: tuple[float, ...] = ()
    topk_dropped: tuple[float, ...] = ()
    theta_dropped: tuple[float, ...] = ()
    n_after: tuple[float, ...] = ()
    settled_at_decision: tuple[float, ...] = ()
    committed_at_decision: tuple[float, ...] = ()
    ngram_at_decision: tuple[float, ...] = ()
    impossible_at_decision: tuple[float, ...] = ()
    unknown_at_decision: tuple[float, ...] = ()
    active_at_decision: tuple[float, ...] = ()
    tau_satisfied: tuple[bool, ...] = ()
    termination_reason: str = "continue"
    width_selected_by_model: tuple[tuple[tuple[int, ...], ...], ...] = ()
    # path, resolved Main token id, resolution method, paired model mass.
    committed_outcomes: tuple[
        tuple[tuple[int, ...], int, str, tuple[float, ...]], ...
    ] = ()
    # Only populated when capture_visualization=True; immutable decision-time rows.
    visualization_roots: tuple[BeamSnapshot, ...] = ()
    visualization_beams: tuple[BeamSnapshot, ...] = ()


@dataclass(frozen=True)
class ConversionTrace:
    rounds: tuple[RoundTrace, ...]
    forward_count: int
    cache_hits: int
    forward_paths: tuple[tuple[int, ...], ...] = ()
    forward_groups: tuple[tuple[tuple[int, ...], ...], ...] = ()
    acceptance_paths: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class SparseDistribution:
    token_ids: tuple[int, ...]
    logprobs: tuple[float, ...]


@dataclass(frozen=True)
class ConversionResult:
    distributions: tuple[SparseDistribution, ...]
    ledgers: tuple[MassLedger, ...]
    trace: ConversionTrace
    entry_mass: tuple[Mapping[int, float], ...]
    output_mass: tuple[float, ...]
    conditional_output_mass: tuple[float, ...]
