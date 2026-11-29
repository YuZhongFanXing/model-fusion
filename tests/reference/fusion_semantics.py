from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class ReferenceFusionResult:
    token_ids: tuple[int, ...]
    deltas: tuple[float, ...]
    fused_logits: tuple[float, ...]
    base_tfs_token_ids: frozenset[int]
    domain_tfs_token_ids: frozenset[int]
    early_exit_reason: str
    base_mass: float
    domain_mass: float
    entropy_base: float
    entropy_domain: float
    effective_vocab_size: int


@dataclass(frozen=True)
class ReplayComparison:
    ok: bool
    max_abs_delta: float
    max_abs_fused_logit: float
    reference_top_token_id: int
    production_top_token_id: int
    reasons: tuple[str, ...]


def reference_fusion(
    *,
    base_logits: list[float],
    domain_logits: list[float],
    main_logits: list[float],
    tfs_z: float,
    entropy_guardrail_log_ratio: float = math.log(3.0),
    fusion_weight: float = 1.0,
    excluded_special_token_ids: set[int] | None = None,
    excluded_control_token_ids: set[int] | None = None,
    base_tfs_token_ids: set[int] | None = None,
    domain_tfs_token_ids: set[int] | None = None,
) -> ReferenceFusionResult:
    """Literal implementation of the adjudicated fusion contract."""

    if not base_logits or not domain_logits or not main_logits:
        raise ValueError("reference fusion requires non-empty logits")
    if not 0.0 < tfs_z <= 1.0:
        raise ValueError(f"tfs_z must be in (0, 1]: {tfs_z}")

    effective_vocab_size = min(len(base_logits), len(domain_logits))
    base_logprobs = _log_softmax(base_logits[:effective_vocab_size])
    domain_logprobs = _log_softmax(domain_logits[:effective_vocab_size])
    base_mask = (
        set(base_tfs_token_ids)
        if base_tfs_token_ids is not None
        else _tail_free_ids(base_logprobs, z=tfs_z)
    )
    domain_mask = (
        set(domain_tfs_token_ids)
        if domain_tfs_token_ids is not None
        else _tail_free_ids(domain_logprobs, z=tfs_z)
    )
    candidate_ids = {
        token_id
        for token_id in base_mask | domain_mask
        if 0 <= token_id < effective_vocab_size
    }
    candidate_ids -= excluded_special_token_ids or set()
    candidate_ids -= excluded_control_token_ids or set()
    ordered_ids = sorted(candidate_ids)

    base_probs = [math.exp(base_logprobs[token_id]) for token_id in ordered_ids]
    domain_probs = [math.exp(domain_logprobs[token_id]) for token_id in ordered_ids]
    base_mass = sum(base_probs)
    domain_mass = sum(domain_probs)
    entropy_base = _entropy_with_other(base_probs)
    entropy_domain = _entropy_with_other(domain_probs)

    early_exit_reason = ""
    if not ordered_ids:
        early_exit_reason = "empty_candidate"
    else:
        domain_top = max(ordered_ids, key=lambda token_id: domain_logprobs[token_id])
        if domain_logprobs[domain_top] <= base_logprobs[domain_top]:
            early_exit_reason = "weak_domain_advantage"
        elif entropy_domain > entropy_base + entropy_guardrail_log_ratio:
            early_exit_reason = "high_domain_entropy"

    token_ids: tuple[int, ...] = ()
    deltas: tuple[float, ...] = ()
    if not early_exit_reason:
        correction = math.log((base_mass + 1e-12) / (domain_mass + 1e-12))
        token_ids = tuple(ordered_ids)
        deltas = tuple(
            domain_logprobs[token_id] - base_logprobs[token_id] + correction
            for token_id in ordered_ids
        )

    fused = list(main_logits)
    for token_id, delta in zip(token_ids, deltas):
        if token_id >= len(fused):
            raise IndexError(
                f"candidate token {token_id} outside Main vocabulary {len(fused)}"
            )
        fused[token_id] += fusion_weight * delta

    return ReferenceFusionResult(
        token_ids=token_ids,
        deltas=deltas,
        fused_logits=tuple(fused),
        base_tfs_token_ids=frozenset(base_mask),
        domain_tfs_token_ids=frozenset(domain_mask),
        early_exit_reason=early_exit_reason,
        base_mass=base_mass,
        domain_mass=domain_mass,
        entropy_base=entropy_base,
        entropy_domain=entropy_domain,
        effective_vocab_size=effective_vocab_size,
    )


def compare_replay_case(case: dict[str, Any], *, tolerance: float = 1e-6) -> ReplayComparison:
    """Compare one full-logits fixture against the production CPU path."""

    from mm_infer.domain.tfs_sparse_diff import tfs_corrected_sparse_diff
    from mm_infer.protocol import apply_sparse_diff

    base_logits = [float(value) for value in case["base_logits"]]
    domain_logits = [float(value) for value in case["domain_logits"]]
    main_logits = [float(value) for value in case["main_logits"]]
    base_mask = _optional_id_set(case, "base_tfs_token_ids")
    domain_mask = _optional_id_set(case, "domain_tfs_token_ids")
    special_ids = set(int(value) for value in case.get("excluded_special_token_ids", []))
    control_ids = set(int(value) for value in case.get("excluded_control_token_ids", []))
    tfs_z = float(case.get("tfs_z", 0.99))
    entropy_limit = float(case.get("entropy_guardrail_log_ratio", math.log(3.0)))
    weight = float(case.get("fusion_weight", 1.0))

    reference = reference_fusion(
        base_logits=base_logits,
        domain_logits=domain_logits,
        main_logits=main_logits,
        tfs_z=tfs_z,
        entropy_guardrail_log_ratio=entropy_limit,
        fusion_weight=weight,
        excluded_special_token_ids=special_ids,
        excluded_control_token_ids=control_ids,
        base_tfs_token_ids=base_mask,
        domain_tfs_token_ids=domain_mask,
    )
    effective_vocab = reference.effective_vocab_size
    base_logprobs = _log_softmax(base_logits[:effective_vocab])
    domain_logprobs = _log_softmax(domain_logits[:effective_vocab])
    production_base_mask = (
        None
        if base_mask is None
        else {token_id for token_id in base_mask if 0 <= token_id < effective_vocab}
    )
    production_domain_mask = (
        None
        if domain_mask is None
        else {token_id for token_id in domain_mask if 0 <= token_id < effective_vocab}
    )
    production = tfs_corrected_sparse_diff(
        base_logprobs_by_token=dict(enumerate(base_logprobs)),
        domain_logprobs_by_token=dict(enumerate(domain_logprobs)),
        tfs_z=tfs_z,
        entropy_guardrail_log_ratio=entropy_limit,
        excluded_special_token_ids=special_ids,
        excluded_control_token_ids=control_ids,
        base_tfs_token_ids=production_base_mask,
        domain_tfs_token_ids=production_domain_mask,
        effective_vocab_size=effective_vocab,
    )
    production_fused = apply_sparse_diff(main_logits, production, weight=weight)

    reasons: list[str] = []
    production_ids = tuple(production.token_ids)
    if production_ids != reference.token_ids:
        reference_set = set(reference.token_ids)
        production_set = set(production_ids)
        if production_set < reference_set:
            reasons.append("candidate_truncation_or_filtering")
        else:
            reasons.append("candidate_mask_mismatch")
    if production.early_exit_reason != reference.early_exit_reason:
        reasons.append("early_exit_mismatch")

    max_abs_delta = _max_abs_difference(reference.deltas, tuple(production.deltas))
    if max_abs_delta > tolerance:
        reasons.append("delta_mismatch")
    max_abs_fused = _max_abs_difference(
        reference.fused_logits,
        tuple(production_fused),
    )
    if max_abs_fused > tolerance:
        reasons.append("fused_distribution_mismatch")
    reference_top = _argmax(reference.fused_logits)
    production_top = _argmax(production_fused)
    if reference_top != production_top:
        reasons.append("top1_mismatch")

    return ReplayComparison(
        ok=not reasons,
        max_abs_delta=max_abs_delta,
        max_abs_fused_logit=max_abs_fused,
        reference_top_token_id=reference_top,
        production_top_token_id=production_top,
        reasons=tuple(reasons),
    )


def _optional_id_set(case: dict[str, Any], name: str) -> set[int] | None:
    values = case.get(name)
    if values is None:
        return None
    return {int(value) for value in values}


def _log_softmax(values: list[float]) -> list[float]:
    maximum = max(values)
    log_z = maximum + math.log(sum(math.exp(value - maximum) for value in values))
    return [value - log_z for value in values]


def _tail_free_ids(logprobs: list[float], *, z: float) -> set[int]:
    ranked = sorted(enumerate(logprobs), key=lambda item: item[1], reverse=True)
    if len(ranked) <= 2:
        return {token_id for token_id, _ in ranked}
    probabilities = [math.exp(logprob) for _, logprob in ranked]
    first = [
        probabilities[index + 1] - probabilities[index]
        for index in range(len(probabilities) - 1)
    ]
    second = [
        abs(first[index + 1] - first[index])
        for index in range(len(first) - 1)
    ]
    total = sum(second)
    if total <= 0.0 or not math.isfinite(total):
        return {ranked[0][0]}
    keep_count = 1
    cumulative = 0.0
    for value in second:
        cumulative += value / total
        if cumulative < z:
            keep_count += 1
        else:
            break
    return {token_id for token_id, _ in ranked[:keep_count]}


def _entropy_with_other(probabilities: list[float]) -> float:
    mass = sum(probabilities)
    other = max(0.0, 1.0 - min(1.0, mass))
    return -sum(
        probability * math.log(probability)
        for probability in [*probabilities, other]
        if probability > 0.0
    )


def _max_abs_difference(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right):
        return math.inf
    return max((abs(a - b) for a, b in zip(left, right)), default=0.0)


def _argmax(values: list[float] | tuple[float, ...]) -> int:
    return max(range(len(values)), key=lambda index: values[index])
