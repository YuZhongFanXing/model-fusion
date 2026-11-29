"""Metrics for comparing sparse Main-token distributions."""

from __future__ import annotations

from dataclasses import dataclass
import math

from mm_infer.phase3_validation.types import SparseDistribution


@dataclass(frozen=True)
class DistributionFidelity:
    reference_coverage: float
    total_variation: float
    jensen_shannon: float
    top1_match: bool
    top_k_overlap: float
    reference_support_size: int
    candidate_support_size: int


def compare_sparse_distributions(
    reference: SparseDistribution,
    candidate: SparseDistribution,
    *,
    top_k: int = 10,
) -> DistributionFidelity:
    """Compare normalized sparse distributions using natural-log JS divergence."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    reference_probs = _probabilities(reference)
    candidate_probs = _probabilities(candidate)
    support = set(reference_probs) | set(candidate_probs)
    reference_coverage = sum(
        probability
        for token_id, probability in reference_probs.items()
        if candidate_probs.get(token_id, 0.0) > 0.0
    )
    total_variation = 0.5 * sum(
        abs(reference_probs.get(token_id, 0.0) - candidate_probs.get(token_id, 0.0))
        for token_id in support
    )
    midpoint = {
        token_id: (
            reference_probs.get(token_id, 0.0)
            + candidate_probs.get(token_id, 0.0)
        )
        / 2.0
        for token_id in support
    }
    jensen_shannon = 0.5 * (
        _kl_divergence(reference_probs, midpoint)
        + _kl_divergence(candidate_probs, midpoint)
    )
    reference_ranked = _ranked(reference_probs)
    candidate_ranked = _ranked(candidate_probs)
    reference_top = set(reference_ranked[:top_k])
    candidate_top = set(candidate_ranked[:top_k])
    denominator = max(1, min(top_k, len(reference_top), len(candidate_top)))
    return DistributionFidelity(
        reference_coverage=reference_coverage,
        total_variation=total_variation,
        jensen_shannon=jensen_shannon,
        top1_match=reference_ranked[0] == candidate_ranked[0],
        top_k_overlap=len(reference_top & candidate_top) / denominator,
        reference_support_size=len(reference_probs),
        candidate_support_size=len(candidate_probs),
    )


def _probabilities(distribution: SparseDistribution) -> dict[int, float]:
    if len(distribution.token_ids) != len(distribution.logprobs):
        raise ValueError("token_ids and logprobs must have equal length")
    if len(set(distribution.token_ids)) != len(distribution.token_ids):
        raise ValueError("distribution contains duplicate token ids")
    probabilities = {}
    for token_id, logprob in zip(
        distribution.token_ids, distribution.logprobs, strict=True
    ):
        if math.isnan(logprob) or logprob == math.inf:
            raise ValueError("distribution contains an invalid logprob")
        probability = 0.0 if logprob == -math.inf else math.exp(logprob)
        if probability > 0.0:
            probabilities[token_id] = probability
    total = sum(probabilities.values())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("distribution must contain positive finite mass")
    return {token_id: probability / total for token_id, probability in probabilities.items()}


def _ranked(probabilities: dict[int, float]) -> list[int]:
    return [
        token_id
        for token_id, _ in sorted(
            probabilities.items(), key=lambda item: (-item[1], item[0])
        )
    ]


def _kl_divergence(left: dict[int, float], right: dict[int, float]) -> float:
    return sum(
        probability * math.log(probability / right[token_id])
        for token_id, probability in left.items()
        if probability > 0.0
    )
