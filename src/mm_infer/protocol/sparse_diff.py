from __future__ import annotations

from dataclasses import dataclass

from mm_infer.utils.immutability import freeze_dataclass_containers

SPARSE_DIFF_MODE = "tfs_corrected_delta"
SPARSE_DIFF_SCORE_SPACE = "log_probs"


@dataclass(frozen=True)
class SparseDiff:
    mode: str
    score_space: str
    token_ids: list[int]
    deltas: list[float]
    mask_token_count: int
    payload_bytes: int
    candidate_token_count: int = 0
    filtered_token_count: int = 0
    special_filtered_count: int = 0
    control_filtered_count: int = 0
    base_mass: float = 0.0
    domain_mass: float = 0.0
    entropy_base: float = 0.0
    entropy_domain: float = 0.0
    early_exit_reason: str = ""
    effective_vocab_size: int | None = None

    def __post_init__(self) -> None:
        if self.mode != SPARSE_DIFF_MODE:
            raise ValueError(f"unsupported sparse diff mode: {self.mode}")
        if self.score_space != SPARSE_DIFF_SCORE_SPACE:
            raise ValueError(f"unsupported sparse diff score_space: {self.score_space}")
        freeze_dataclass_containers(self)


def apply_sparse_diff(
    logits: list[float],
    diff: SparseDiff,
    *,
    weight: float = 1.0,
) -> list[float]:
    if len(diff.token_ids) != len(diff.deltas):
        raise ValueError(
            f"sparse diff length mismatch: token_ids={len(diff.token_ids)} "
            f"deltas={len(diff.deltas)}"
        )
    fused = list(logits)
    for token_id, delta in zip(diff.token_ids, diff.deltas):
        if not 0 <= token_id < len(fused):
            raise IndexError(f"sparse diff token_id out of range: {token_id}")
        fused[token_id] += weight * delta
    return fused
