"""Exact byte-distribution oracle for finite Phase 3 fixtures."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

from mm_infer.phase3_validation.adapters import CommitterAdapter, ModelAdapter
from mm_infer.phase3_validation.types import SpecialSymbol


@dataclass(frozen=True)
class ExactFidelityResult:
    oracle: Mapping[int, float]
    converted: Mapping[int, float]
    total_variation: float
    max_absolute_error: float
    unresolved_mass: float
    path_count: int


def enumerate_first_main_token_distribution(
    model: ModelAdapter,
    committer: CommitterAdapter,
    *,
    max_depth: int,
    prefix: bytes = b"",
) -> tuple[dict[int, float], float, int]:
    """Enumerate every finite Domain path and group mass by first Main token.

    This is deliberately independent of ``Phase3Converter``. It follows the
    model's complete token distribution, concatenates raw token bytes, and asks
    only the committer when the first Main token becomes unique.
    """
    if model.model_count != 1:
        raise ValueError("the exact oracle requires a single-model fixture")
    if max_depth <= 0:
        raise ValueError("max_depth must be positive")

    output: dict[int, float] = {}
    unresolved_mass = 0.0
    path_count = 0
    frontier = [((), b"", 1.0)]
    for depth in range(1, max_depth + 1):
        next_frontier = []
        for path, pending, path_mass in frontier:
            rows = model.next_distributions([path])
            if len(rows) != 1 or len(rows[0]) != 1:
                raise ValueError("model returned an invalid exact-oracle row")
            distribution = rows[0][0]
            _validate_distribution(distribution, path)
            for token_id, probability in distribution.items():
                if probability == 0.0:
                    continue
                mass = path_mass * probability
                piece = model.token_piece(token_id)
                path_count += 1
                if isinstance(piece, SpecialSymbol):
                    token = committer.first_token_closed(pending, prefix)
                    if token is None:
                        unresolved_mass += mass
                    else:
                        output[token] = output.get(token, 0.0) + mass
                    continue
                child_pending = pending + piece
                token = committer.first_token(child_pending, prefix)
                if token is not None:
                    output[token] = output.get(token, 0.0) + mass
                elif depth == max_depth:
                    unresolved_mass += mass
                else:
                    next_frontier.append((path + (token_id,), child_pending, mass))
        frontier = next_frontier
        if not frontier:
            break
    return output, unresolved_mass, path_count


def compare_exact_distribution(
    oracle: Mapping[int, float],
    converted: Mapping[int, float],
    *,
    unresolved_mass: float = 0.0,
    path_count: int = 0,
) -> ExactFidelityResult:
    support = set(oracle) | set(converted)
    differences = [
        abs(oracle.get(token_id, 0.0) - converted.get(token_id, 0.0))
        for token_id in support
    ]
    return ExactFidelityResult(
        oracle=dict(oracle),
        converted=dict(converted),
        total_variation=0.5 * sum(differences),
        max_absolute_error=max(differences, default=0.0),
        unresolved_mass=unresolved_mass,
        path_count=path_count,
    )


def _validate_distribution(
    distribution: Mapping[int, float], path: tuple[int, ...]
) -> None:
    total = sum(distribution.values())
    if not distribution or not math.isfinite(total) or abs(total - 1.0) > 1e-9:
        raise ValueError(f"distribution at {path!r} must sum to one")
    if any(not math.isfinite(value) or value < 0.0 for value in distribution.values()):
        raise ValueError(f"distribution at {path!r} contains invalid probability")
