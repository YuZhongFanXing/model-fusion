from __future__ import annotations

from dataclasses import dataclass
import math
import time

import torch

from mm_infer.main.fusion import (
    MainFusionTrace,
    _validate_sparse_diff,
    sparse_diff_for_context,
)


@dataclass(frozen=True)
class _PreparedUpdate:
    context: object
    diff: object
    token_ids: tuple[int, ...]
    weighted_deltas: tuple[float, ...]
    unique_token_ids: tuple[int, ...]
    positions: tuple[int, ...]
    filtered_out_token_ids: tuple[int, ...]
    wait_ms: float


def apply_sparse_diffs_to_tensor(
    *,
    logits: torch.Tensor,
    contexts: list[object],
    diff_provider: object,
    timeout_s: float,
    weight: float = 1.0,
    excluded_token_ids: set[int] | None = None,
    capture_values: bool = False,
) -> list[MainFusionTrace]:
    """Validate every update, then apply only sparse values on the logits device."""
    if logits.ndim != 2:
        raise ValueError(f"expected 2-D logits, got shape={list(logits.shape)}")
    if not math.isfinite(weight):
        raise ValueError(f"fusion weight must be finite: {weight!r}")
    excluded = excluded_token_ids or set()
    prepared: list[_PreparedUpdate] = []
    for context in contexts:
        batch_index = int(getattr(context, "batch_index"))
        if not 0 <= batch_index < int(logits.shape[0]):
            raise IndexError(f"invalid batch_index {batch_index}")
        started = time.monotonic()
        diff = sparse_diff_for_context(
            context=context,
            diff_provider=diff_provider,
            timeout_s=timeout_s,
        )
        wait_ms = (time.monotonic() - started) * 1000.0
        _validate_sparse_diff(diff, vocab_size=int(logits.shape[1]))
        pairs = [
            (int(token), float(delta) * weight)
            for token, delta in zip(diff.token_ids, diff.deltas)
            if token not in excluded
        ]
        unique: list[int] = []
        position_by_token: dict[int, int] = {}
        positions: list[int] = []
        for token, _ in pairs:
            if token not in position_by_token:
                position_by_token[token] = len(unique)
                unique.append(token)
            positions.append(position_by_token[token])
        prepared.append(
            _PreparedUpdate(
                context=context,
                diff=diff,
                token_ids=tuple(token for token, _ in pairs),
                weighted_deltas=tuple(delta for _, delta in pairs),
                unique_token_ids=tuple(unique),
                positions=tuple(positions),
                filtered_out_token_ids=tuple(token for token in diff.token_ids if token in excluded),
                wait_ms=wait_ms,
            )
        )

    traces: list[MainFusionTrace] = []
    for update in prepared:
        row = logits[int(getattr(update.context, "batch_index"))]
        before: list[float] = []
        after: list[float] = []
        if update.unique_token_ids:
            indices = torch.tensor(
                update.unique_token_ids,
                dtype=torch.long,
                device=logits.device,
            )
            working = row.index_select(0, indices).to(dtype=torch.float64)
            if capture_values:
                before = [float(working[position].item()) for position in update.positions]
            if len(update.unique_token_ids) == len(update.token_ids):
                working.add_(
                    torch.tensor(
                        update.weighted_deltas,
                        dtype=torch.float64,
                        device=logits.device,
                    )
                )
            else:
                for position, delta in zip(update.positions, update.weighted_deltas):
                    working[position] = working[position] + delta
            row.index_copy_(0, indices, working.to(dtype=row.dtype))
            if capture_values:
                after_working = row.index_select(0, indices)
                after = [float(after_working[position].item()) for position in update.positions]
        diff = update.diff
        traces.append(
            MainFusionTrace(
                request_id=str(getattr(update.context, "request_id")),
                batch_index=int(getattr(update.context, "batch_index")),
                position_index=int(
                    getattr(update.context, "position_index", 0)
                ),
                token_ids=list(update.token_ids),
                deltas=list(update.weighted_deltas),
                before_logits=before,
                after_logits=after,
                wait_ms=update.wait_ms,
                mask_token_count=diff.mask_token_count,
                payload_bytes=diff.payload_bytes,
                filtered_token_count=diff.filtered_token_count + len(update.filtered_out_token_ids),
                special_filtered_count=diff.special_filtered_count,
                control_filtered_count=diff.control_filtered_count,
                early_exit_reason=diff.early_exit_reason,
                effective_vocab_size=diff.effective_vocab_size,
                domain_returned_token_ids=list(diff.token_ids),
                filtered_out_token_ids=list(update.filtered_out_token_ids),
            )
        )
    return traces


def top_logits_by_request(
    *, logits: torch.Tensor, contexts: list[object]
) -> dict[str, tuple[int, float]]:
    tops: dict[str, tuple[int, float]] = {}
    for context in contexts:
        value, token = logits[int(getattr(context, "batch_index"))].max(dim=0)
        tops[str(getattr(context, "request_id"))] = (int(token.item()), float(value.item()))
    return tops
