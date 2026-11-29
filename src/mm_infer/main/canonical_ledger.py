from __future__ import annotations

from dataclasses import dataclass

from mm_infer.main.commit import MainTokenCommitEvent
from mm_infer.protocol import stable_token_sequence_hash


@dataclass(frozen=True)
class CanonicalLedgerAppend:
    canonical_index_before: int
    canonical_index_after: int
    token_ids: tuple[int, ...]
    payload_hash: str
    duplicate: bool = False


class CanonicalLedger:
    """Request-wide final Main output, independent of Domain PromptViews."""

    def __init__(self) -> None:
        self._token_ids: list[int] = []
        self._append_by_dispatch: dict[
            tuple[int, int], tuple[int, tuple[int, ...]]
        ] = {}

    @property
    def canonical_index(self) -> int:
        return len(self._token_ids)

    @property
    def token_ids(self) -> tuple[int, ...]:
        return tuple(self._token_ids)

    @property
    def output_hash(self) -> str:
        return stable_token_sequence_hash(self._token_ids)

    def append(self, event: MainTokenCommitEvent) -> CanonicalLedgerAppend:
        key = (int(event.step_id or 0), int(event.dispatch_id or 0))
        payload = tuple(int(token_id) for token_id in event.token_ids)
        previous = self._append_by_dispatch.get(key)
        before = self.canonical_index
        if previous is not None:
            previous_start, previous_payload = previous
            if previous_payload != payload:
                raise ValueError(
                    "canonical ledger commit payload changed for the same dispatch"
                )
            return CanonicalLedgerAppend(
                canonical_index_before=previous_start,
                canonical_index_after=previous_start + len(previous_payload),
                token_ids=payload,
                payload_hash=stable_token_sequence_hash(payload),
                duplicate=True,
            )
        self._append_by_dispatch[key] = (before, payload)
        self._token_ids.extend(payload)
        return CanonicalLedgerAppend(
            canonical_index_before=before,
            canonical_index_after=self.canonical_index,
            token_ids=payload,
            payload_hash=stable_token_sequence_hash(payload),
        )
