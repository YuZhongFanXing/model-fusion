"""Convert llama.cpp top-k responses into the project's sparse fusion shape."""
from __future__ import annotations

from dataclasses import dataclass

from .worker import LlamaCppWorker


@dataclass(frozen=True)
class CandidateFusion:
    main: list[dict]
    base_logprobs_by_token: dict[int, float]
    domain_logprobs_by_token: dict[int, float]
    sparse_diff_by_token: dict[int, float]


def _scores(response: dict) -> dict[int, float]:
    result: dict[int, float] = {}
    rows = LlamaCppWorker.candidates(response)
    if len(rows) != 1:
        raise ValueError("fusion requires exactly one next-token distribution per model")
    for row in rows:
        for item in row["candidates"]:
            token_id, score = item["token_id"], item["logprob"]
            if isinstance(token_id, int) and isinstance(score, (int, float)):
                result[token_id] = float(score)
    return result


def build_candidate_fusion(main: dict, base: dict, domain: dict) -> CandidateFusion:
    """Align shared Base/Domain candidates and produce Domain minus Base deltas."""
    base_scores = _scores(base)
    domain_scores = _scores(domain)
    common = set(base_scores).intersection(domain_scores)
    base_aligned = {token: base_scores[token] for token in sorted(common)}
    domain_aligned = {token: domain_scores[token] for token in sorted(common)}
    return CandidateFusion(
        main=LlamaCppWorker.candidates(main),
        base_logprobs_by_token=base_aligned,
        domain_logprobs_by_token=domain_aligned,
        sparse_diff_by_token={token: domain_aligned[token] - base_aligned[token]
                              for token in sorted(common)},
    )
