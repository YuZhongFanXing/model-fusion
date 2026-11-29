from __future__ import annotations

import time
from dataclasses import dataclass

from mm_infer.utils.immutability import freeze_dataclass_containers


@dataclass(frozen=True)
class MainTokenCommitEvent:
    request_id: str
    token_ids: list[int]
    step_id: int | None
    dispatch_id: int | None
    tokens_to_advance: int
    created_at_s: float

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)
        if not self.request_id:
            raise ValueError("commit request_id is required")
        if any(token_id < 0 for token_id in self.token_ids):
            raise ValueError("commit token IDs must be non-negative")
        if self.tokens_to_advance < 0:
            raise ValueError("tokens_to_advance must be non-negative")


def make_token_commit_event(
    *,
    request_id: str,
    token_ids: list[int],
    step_id: int | None,
    dispatch_id: int | None,
    tokens_to_advance: int,
) -> MainTokenCommitEvent:
    return MainTokenCommitEvent(
        request_id=request_id,
        token_ids=list(token_ids),
        step_id=step_id,
        dispatch_id=dispatch_id,
        tokens_to_advance=tokens_to_advance,
        created_at_s=time.monotonic(),
    )
