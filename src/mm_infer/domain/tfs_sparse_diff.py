from __future__ import annotations

import math
from dataclasses import dataclass

from mm_infer.protocol import SparseDiff
from mm_infer.utils.immutability import freeze_dataclass_containers


@dataclass(frozen=True)
class CandidateBuildResult:
    token_ids: list[int]
    base_tfs_count: int
    domain_tfs_count: int
    filtered_token_count: int
    special_filtered_count: int
    control_filtered_count: int
    intersection_count: int = 0
    union_count: int = 0
    vocab_filtered_count: int = 0
    tail_filtered_count: int = 0
    effective_vocab_size: int | None = None

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)


def tail_free_candidate_ids(
    logprobs_by_token: dict[int, float],
    *,
    z: float,
) -> set[int]:
    if not logprobs_by_token:
        return set()
    if not 0.0 < z <= 1.0:
        raise ValueError(f"tfs z must be in (0, 1]: {z}")

    ranked = sorted(
        logprobs_by_token.items(),
        key=lambda item: item[1],
        reverse=True,
    )
    if len(ranked) <= 2:
        return {token_id for token_id, _ in ranked}

    probs = _softmax_from_log_values([logprob for _, logprob in ranked])
    first_derivative = [
        probs[index + 1] - probs[index] for index in range(len(probs) - 1)
    ]
    second_derivative_abs = [
        abs(first_derivative[index + 1] - first_derivative[index])
        for index in range(len(first_derivative) - 1)
    ]
    total = sum(second_derivative_abs)
    if total <= 0.0 or not math.isfinite(total):
        return {ranked[0][0]}

    keep_count = 1
    cumulative = 0.0
    for value in second_derivative_abs:
        cumulative += value / total
        if cumulative < z:
            keep_count += 1
        else:
            break

    keep_count = max(1, min(keep_count, len(ranked)))
    return {token_id for token_id, _ in ranked[:keep_count]}


def build_candidate_ids(
    *,
    base_logprobs_by_token: dict[int, float],
    domain_logprobs_by_token: dict[int, float],
    tfs_z: float,
    excluded_special_token_ids: set[int] | None = None,
    excluded_control_token_ids: set[int] | None = None,
    tokenizer_compatible: bool = True,
    base_tfs_token_ids: set[int] | None = None,
    domain_tfs_token_ids: set[int] | None = None,
    effective_vocab_size: int | None = None,
) -> CandidateBuildResult:
    if not tokenizer_compatible:
        raise ValueError("TFS union requires compatible tokenizer/vocab")

    base_available = set(base_logprobs_by_token)
    domain_available = set(domain_logprobs_by_token)
    base_candidates = (
        set(base_tfs_token_ids)
        if base_tfs_token_ids is not None
        else tail_free_candidate_ids(base_logprobs_by_token, z=tfs_z)
    )
    domain_candidates = (
        set(domain_tfs_token_ids)
        if domain_tfs_token_ids is not None
        else tail_free_candidate_ids(domain_logprobs_by_token, z=tfs_z)
    )
    if not base_candidates <= base_available:
        raise ValueError("base TFS mask contains tokens without base log probabilities")
    if not domain_candidates <= domain_available:
        raise ValueError("domain TFS mask contains tokens without domain log probabilities")
    pre_vocab_candidates = set(base_candidates) | set(domain_candidates)

    if effective_vocab_size is not None and effective_vocab_size <= 0:
        raise ValueError(f"effective_vocab_size must be positive: {effective_vocab_size}")
    if effective_vocab_size is not None:
        base_candidates = {
            token_id for token_id in base_candidates if token_id < effective_vocab_size
        }
        domain_candidates = {
            token_id for token_id in domain_candidates if token_id < effective_vocab_size
        }

    candidate_ids = base_candidates | domain_candidates

    vocab_filtered_count = 0
    if effective_vocab_size is not None:
        before_vocab_filter = set(candidate_ids)
        candidate_ids = {
            token_id for token_id in candidate_ids if token_id < effective_vocab_size
        }
        vocab_filtered_count = len(before_vocab_filter) - len(candidate_ids)

    special_ids = excluded_special_token_ids or set()
    control_ids = excluded_control_token_ids or set()
    special_filtered = candidate_ids & special_ids
    candidate_ids -= special_filtered
    control_filtered = candidate_ids & control_ids
    candidate_ids -= control_filtered

    return CandidateBuildResult(
        token_ids=sorted(candidate_ids),
        base_tfs_count=len(base_candidates),
        domain_tfs_count=len(domain_candidates),
        intersection_count=len(base_candidates & domain_candidates),
        union_count=len(base_candidates | domain_candidates),
        vocab_filtered_count=vocab_filtered_count,
        tail_filtered_count=len(pre_vocab_candidates - candidate_ids),
        filtered_token_count=len(special_filtered) + len(control_filtered),
        special_filtered_count=len(special_filtered),
        control_filtered_count=len(control_filtered),
        effective_vocab_size=effective_vocab_size,
    )
def should_early_exit(
    *,
    base_logprobs_by_token: dict[int, float],
    domain_logprobs_by_token: dict[int, float],
    candidate_token_ids: list[int],
    entropy_guardrail_log_ratio: float,
    min_candidate_count: int = 1,
) -> tuple[bool, str, float, float]:
    if len(candidate_token_ids) < max(1, min_candidate_count):
        return True, "empty_candidate", 0.0, 0.0

    _require_comparable_logprobs(
        base_logprobs_by_token=base_logprobs_by_token,
        domain_logprobs_by_token=domain_logprobs_by_token,
        token_ids=candidate_token_ids,
    )
    base_values = [base_logprobs_by_token[token_id] for token_id in candidate_token_ids]
    domain_values = [
        domain_logprobs_by_token[token_id] for token_id in candidate_token_ids
    ]
    base_probs = [math.exp(value) for value in base_values]
    domain_probs = [math.exp(value) for value in domain_values]
    base_entropy = _masked_entropy_with_other(base_probs)
    domain_entropy = _masked_entropy_with_other(domain_probs)

    domain_top_token = max(
        candidate_token_ids,
        key=lambda token_id: domain_logprobs_by_token[token_id],
    )
    if (
        domain_logprobs_by_token[domain_top_token]
        <= base_logprobs_by_token[domain_top_token]
    ):
        return True, "weak_domain_advantage", base_entropy, domain_entropy

    if domain_entropy > base_entropy + entropy_guardrail_log_ratio:
        return True, "high_domain_entropy", base_entropy, domain_entropy

    return False, "", base_entropy, domain_entropy


def corrected_sparse_delta(
    *,
    base_logprobs_by_token: dict[int, float],
    domain_logprobs_by_token: dict[int, float],
    candidate_build: CandidateBuildResult,
    early_exit_reason: str = "",
    entropy_base: float = 0.0,
    entropy_domain: float = 0.0,
) -> SparseDiff:
    candidate_token_ids = list(candidate_build.token_ids)
    _require_comparable_logprobs(
        base_logprobs_by_token=base_logprobs_by_token,
        domain_logprobs_by_token=domain_logprobs_by_token,
        token_ids=candidate_token_ids,
    )
    base_mass = _probability_mass(base_logprobs_by_token, candidate_token_ids)
    domain_mass = _probability_mass(domain_logprobs_by_token, candidate_token_ids)

    if early_exit_reason or not candidate_token_ids:
        return SparseDiff(
            mode="tfs_corrected_delta",
            score_space="log_probs",
            token_ids=[],
            deltas=[],
            mask_token_count=0,
            payload_bytes=0,
            candidate_token_count=len(candidate_token_ids),
            filtered_token_count=candidate_build.filtered_token_count,
            special_filtered_count=candidate_build.special_filtered_count,
            control_filtered_count=candidate_build.control_filtered_count,
            base_mass=base_mass,
            domain_mass=domain_mass,
            entropy_base=entropy_base,
            entropy_domain=entropy_domain,
            early_exit_reason=early_exit_reason or "empty_candidate",
            effective_vocab_size=candidate_build.effective_vocab_size,
        )

    epsilon = 1e-12
    correction = math.log((base_mass + epsilon) / (domain_mass + epsilon))

    deltas_by_token = {
        token_id: (
            domain_logprobs_by_token[token_id]
            - base_logprobs_by_token[token_id]
            + correction
        )
        for token_id in candidate_token_ids
    }
    return SparseDiff(
        mode="tfs_corrected_delta",
        score_space="log_probs",
        token_ids=candidate_token_ids,
        deltas=[float(deltas_by_token[token_id]) for token_id in candidate_token_ids],
        mask_token_count=len(candidate_token_ids),
        payload_bytes=len(candidate_token_ids) * 8,
        candidate_token_count=len(candidate_token_ids),
        filtered_token_count=candidate_build.filtered_token_count,
        special_filtered_count=candidate_build.special_filtered_count,
        control_filtered_count=candidate_build.control_filtered_count,
        base_mass=base_mass,
        domain_mass=domain_mass,
        entropy_base=entropy_base,
        entropy_domain=entropy_domain,
        effective_vocab_size=candidate_build.effective_vocab_size,
    )


def tfs_corrected_sparse_diff(
    *,
    base_logprobs_by_token: dict[int, float],
    domain_logprobs_by_token: dict[int, float],
    tfs_z: float,
    entropy_guardrail_log_ratio: float = math.log(3.0),
    excluded_special_token_ids: set[int] | None = None,
    excluded_control_token_ids: set[int] | None = None,
    tokenizer_compatible: bool = True,
    base_tfs_token_ids: set[int] | None = None,
    domain_tfs_token_ids: set[int] | None = None,
    effective_vocab_size: int | None = None,
) -> SparseDiff:
    candidate_build = build_candidate_ids(
        base_logprobs_by_token=base_logprobs_by_token,
        domain_logprobs_by_token=domain_logprobs_by_token,
        tfs_z=tfs_z,
        excluded_special_token_ids=excluded_special_token_ids,
        excluded_control_token_ids=excluded_control_token_ids,
        tokenizer_compatible=tokenizer_compatible,
        base_tfs_token_ids=base_tfs_token_ids,
        domain_tfs_token_ids=domain_tfs_token_ids,
        effective_vocab_size=effective_vocab_size,
    )
    early_exit_reason = ""
    entropy_base = 0.0
    entropy_domain = 0.0
    should_exit, early_exit_reason, entropy_base, entropy_domain = should_early_exit(
        base_logprobs_by_token=base_logprobs_by_token,
        domain_logprobs_by_token=domain_logprobs_by_token,
        candidate_token_ids=candidate_build.token_ids,
        entropy_guardrail_log_ratio=entropy_guardrail_log_ratio,
    )
    if not should_exit:
        early_exit_reason = ""

    return corrected_sparse_delta(
        base_logprobs_by_token=base_logprobs_by_token,
        domain_logprobs_by_token=domain_logprobs_by_token,
        candidate_build=candidate_build,
        early_exit_reason=early_exit_reason,
        entropy_base=entropy_base,
        entropy_domain=entropy_domain,
    )


def _softmax_from_log_values(log_values: list[float]) -> list[float]:
    if not log_values:
        return []
    max_value = max(log_values)
    exp_values = [math.exp(value - max_value) for value in log_values]
    total = sum(exp_values)
    if total <= 0.0 or not math.isfinite(total):
        return [1.0 / len(log_values)] * len(log_values)
    return [value / total for value in exp_values]


def _masked_entropy_with_other(probs: list[float]) -> float:
    mass = sum(probs)
    if mass < -1e-6 or mass > 1.0 + 1e-5:
        raise ValueError(f"candidate probability mass must be in [0, 1], got {mass}")
    other = max(0.0, 1.0 - min(1.0, mass))
    outcomes = [*probs, other]
    return -sum(prob * math.log(prob) for prob in outcomes if prob > 0.0)


def _probability_mass(
    logprobs_by_token: dict[int, float],
    token_ids: list[int],
) -> float:
    return sum(math.exp(logprobs_by_token[token_id]) for token_id in token_ids)


def _require_comparable_logprobs(
    *,
    base_logprobs_by_token: dict[int, float],
    domain_logprobs_by_token: dict[int, float],
    token_ids: list[int],
) -> None:
    missing_base = [token_id for token_id in token_ids if token_id not in base_logprobs_by_token]
    missing_domain = [
        token_id for token_id in token_ids if token_id not in domain_logprobs_by_token
    ]
    if missing_base or missing_domain:
        raise ValueError(
            "missing comparable logprob for sparse diff candidate: "
            f"base_missing={missing_base} domain_missing={missing_domain}"
        )
