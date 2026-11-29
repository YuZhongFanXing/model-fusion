from __future__ import annotations

from dataclasses import dataclass

from mm_infer.domain.passive_runner import PassiveExecutionError
from mm_infer.protocol import SparseDiff
from mm_infer.utils.immutability import freeze_dataclass_containers


@dataclass(frozen=True)
class CapturedLogitsEntry:
    request_id: str
    batch_index: int
    tokens_to_advance: int
    logits_index: int | None
    step_id: int | None
    dispatch_id: int | None
    vocab_size: int
    token_ids: list[int]
    logits: list[float]
    canonical_sparse_diff: SparseDiff | None = None

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)

    def to_sparse_diff(self) -> SparseDiff:
        if self.canonical_sparse_diff is None:
            raise PassiveExecutionError(
                "raw captured logits cannot be used as a canonical sparse diff; "
                "provide an explicit tfs_corrected_delta sparse_diff"
            )
        return self.canonical_sparse_diff
