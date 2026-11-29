"""Distribution-level audit for sparse Phase 3 corrections."""

from __future__ import annotations

import math
from typing import Mapping, Sequence


def kl_trust_region_scale_torch(
    main_logits,
    token_ids: Sequence[int],
    deltas: Sequence[float],
    *,
    weight: float,
    temperature: float,
    max_kl: float | None,
    iterations: int = 24,
) -> tuple[float, float]:
    """Scale a sparse correction so KL(fused || Main) stays in a trust region."""
    import torch

    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if max_kl is not None and max_kl < 0.0:
        raise ValueError("max_kl must be non-negative")
    if not token_ids or weight == 0.0:
        return 0.0 if weight == 0.0 else 1.0, 0.0

    ids = torch.tensor(token_ids, dtype=torch.long, device=main_logits.device)
    values = torch.tensor(deltas, dtype=main_logits.dtype, device=main_logits.device)
    main_logprobs = torch.log_softmax(main_logits / temperature, dim=-1)

    def divergence(scale: float) -> float:
        fused = main_logits.clone()
        fused[ids] += weight * scale * values
        fused_logprobs = torch.log_softmax(fused / temperature, dim=-1)
        fused_probs = fused_logprobs.exp()
        return max(
            0.0,
            float((fused_probs * (fused_logprobs - main_logprobs)).sum().item()),
        )

    full_kl = divergence(1.0)
    if max_kl is None or full_kl <= max_kl:
        return 1.0, full_kl
    if max_kl == 0.0:
        return 0.0, 0.0

    low, high = 0.0, 1.0
    for _ in range(iterations):
        middle = (low + high) / 2.0
        if divergence(middle) <= max_kl:
            low = middle
        else:
            high = middle
    return low, divergence(low)


def audit_sparse_correction(
    main_logits: Sequence[float],
    domain_logprobs: Mapping[int, float],
    base_logprobs: Mapping[int, float],
    sparse_deltas: Mapping[int, float],
    *,
    weight: float = 1.0,
) -> dict[str, float | int | bool]:
    """Compare sparse TFS with a mass-corrected all-common-support ablation."""
    common = sorted(set(domain_logprobs) & set(base_logprobs))
    oracle = list(map(float, main_logits))
    sparse = list(map(float, main_logits))
    correction = _common_mass_correction(domain_logprobs, base_logprobs, common)
    for token_id in common:
        oracle[token_id] += weight * (
            domain_logprobs[token_id] - base_logprobs[token_id] + correction
        )
    for token_id, delta in sparse_deltas.items():
        sparse[token_id] += weight * delta
    main_probs = _softmax(main_logits)
    oracle_probs = _softmax(oracle)
    sparse_probs = _softmax(sparse)
    return {
        "common_candidate_count": len(common),
        "sparse_candidate_count": len(sparse_deltas),
        "omitted_common_candidate_count": len(set(common) - set(sparse_deltas)),
        "sparse_vs_main_kl": _kl(sparse_probs, main_probs),
        "sparse_vs_main_total_variation": _tv(sparse_probs, main_probs),
        "sparse_vs_common_oracle_kl": _kl(sparse_probs, oracle_probs),
        "sparse_vs_common_oracle_js": _js(sparse_probs, oracle_probs),
        "sparse_vs_common_oracle_total_variation": _tv(sparse_probs, oracle_probs),
        "sparse_oracle_top1_agree": _argmax(sparse) == _argmax(oracle),
        "main_top1": _argmax(main_logits),
        "sparse_top1": _argmax(sparse),
        "common_oracle_top1": _argmax(oracle),
    }


def audit_sparse_correction_torch(
    main_logits,
    domain_logprobs: Mapping[int, float],
    base_logprobs: Mapping[int, float],
    sparse_deltas: Mapping[int, float],
    *,
    weight: float = 1.0,
) -> dict[str, float | int | bool]:
    """GPU-friendly equivalent used by the real three-model evaluation."""
    import torch

    common = sorted(set(domain_logprobs) & set(base_logprobs))
    correction = _common_mass_correction(domain_logprobs, base_logprobs, common)
    oracle_logits = main_logits.clone()
    sparse_logits = main_logits.clone()
    if common:
        ids = torch.tensor(common, dtype=torch.long, device=main_logits.device)
        deltas = torch.tensor(
            [
                domain_logprobs[token_id]
                - base_logprobs[token_id]
                + correction
                for token_id in common
            ],
            dtype=main_logits.dtype,
            device=main_logits.device,
        )
        oracle_logits[ids] += weight * deltas
    if sparse_deltas:
        ids = torch.tensor(
            list(sparse_deltas), dtype=torch.long, device=main_logits.device
        )
        deltas = torch.tensor(
            list(sparse_deltas.values()),
            dtype=main_logits.dtype,
            device=main_logits.device,
        )
        sparse_logits[ids] += weight * deltas
    main_logprobs = torch.log_softmax(main_logits, dim=-1)
    oracle_logprobs = torch.log_softmax(oracle_logits, dim=-1)
    sparse_logprobs = torch.log_softmax(sparse_logits, dim=-1)
    main_probs = main_logprobs.exp()
    oracle_probs = oracle_logprobs.exp()
    sparse_probs = sparse_logprobs.exp()
    midpoint = (sparse_probs + oracle_probs) / 2.0
    midpoint_log = midpoint.log()
    return {
        "common_candidate_count": len(common),
        "sparse_candidate_count": len(sparse_deltas),
        "omitted_common_candidate_count": len(set(common) - set(sparse_deltas)),
        "sparse_vs_main_kl": max(0.0, float(
            (sparse_probs * (sparse_logprobs - main_logprobs)).sum().item()
        )),
        "sparse_vs_main_total_variation": float(
            (sparse_probs - main_probs).abs().sum().div(2).item()
        ),
        "sparse_vs_common_oracle_kl": max(0.0, float(
            (sparse_probs * (sparse_logprobs - oracle_logprobs)).sum().item()
        )),
        "sparse_vs_common_oracle_js": max(0.0, float(
            (
                sparse_probs * (sparse_logprobs - midpoint_log)
                + oracle_probs * (oracle_logprobs - midpoint_log)
            ).sum().div(2).item()
        )),
        "sparse_vs_common_oracle_total_variation": float(
            (sparse_probs - oracle_probs).abs().sum().div(2).item()
        ),
        "sparse_oracle_top1_agree": bool(
            sparse_logits.argmax().item() == oracle_logits.argmax().item()
        ),
        "main_top1": int(main_logits.argmax().item()),
        "sparse_top1": int(sparse_logits.argmax().item()),
        "common_oracle_top1": int(oracle_logits.argmax().item()),
    }


def _softmax(values: Sequence[float]) -> list[float]:
    if not values:
        raise ValueError("logits must not be empty")
    maximum = max(values)
    exponentials = [math.exp(float(value) - maximum) for value in values]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def _common_mass_correction(
    domain_logprobs: Mapping[int, float],
    base_logprobs: Mapping[int, float],
    token_ids: Sequence[int],
) -> float:
    if not token_ids:
        return 0.0
    domain_mass = sum(math.exp(domain_logprobs[token_id]) for token_id in token_ids)
    base_mass = sum(math.exp(base_logprobs[token_id]) for token_id in token_ids)
    epsilon = 1e-12
    return math.log((base_mass + epsilon) / (domain_mass + epsilon))


def _kl(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(
        x * math.log(x / y)
        for x, y in zip(left, right, strict=True)
        if x > 0.0 and y > 0.0
    )


def _js(left: Sequence[float], right: Sequence[float]) -> float:
    midpoint = [(x + y) / 2.0 for x, y in zip(left, right, strict=True)]
    return (_kl(left, midpoint) + _kl(right, midpoint)) / 2.0


def _tv(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(abs(x - y) for x, y in zip(left, right, strict=True)) / 2.0


def _argmax(values: Sequence[float]) -> int:
    return max(range(len(values)), key=lambda index: values[index])
