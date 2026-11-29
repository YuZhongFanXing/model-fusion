"""Canonical tokenizer-boundary checks for a real Committer implementation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
import time

from mm_infer.phase3_validation.attachment_adapters import AttachmentCommitter


@dataclass(frozen=True)
class BoundaryFailure:
    boundary: int
    expected_token_id: int
    actual_token_id: int | None
    pending_hex: str


@dataclass(frozen=True)
class BoundaryValidationResult:
    boundaries: int
    stable_commits: int
    closed_only: int
    failures: tuple[BoundaryFailure, ...]
    calls: int
    mean_calls_per_boundary: float
    max_domain_tokens_waited: int
    mean_call_ms: float
    p95_call_ms: float
    using_fast_core: bool


def validate_tokenizer_boundaries(
    committer: AttachmentCommitter,
    text: str,
    *,
    max_boundaries: int | None = None,
) -> BoundaryValidationResult:
    token_ids = committer.tokenizer.encode(text, add_special_tokens=False)
    token_ids = [token_id for token_id in token_ids if token_id in committer.id_bytes]
    boundary_count = (
        min(max_boundaries, len(token_ids))
        if max_boundaries is not None
        else len(token_ids)
    )
    histories = [b""]
    for token_id in token_ids:
        histories.append(histories[-1] + committer.id_bytes[token_id])

    failures = []
    call_times = []
    total_calls = 0
    stable_commits = 0
    closed_only = 0
    max_waited = 0
    for boundary, expected in enumerate(token_ids[:boundary_count]):
        prefix = committer.pretoken_tail(histories[boundary])
        pending = b""
        actual = None
        waited = 0
        for index in range(boundary, len(token_ids)):
            pending += committer.id_bytes[token_ids[index]]
            waited += 1
            started = time.perf_counter()
            actual = committer.first_token(pending, prefix)
            call_times.append((time.perf_counter() - started) * 1000.0)
            total_calls += 1
            if actual is not None:
                stable_commits += 1
                break
        if actual is None:
            actual = committer.first_token_closed(pending, prefix)
            closed_only += 1
        max_waited = max(max_waited, waited)
        if actual != expected:
            failures.append(
                BoundaryFailure(
                    boundary=boundary,
                    expected_token_id=expected,
                    actual_token_id=actual,
                    pending_hex=pending.hex(),
                )
            )

    sorted_times = sorted(call_times)
    p95_index = max(0, math.ceil(0.95 * len(sorted_times)) - 1)
    return BoundaryValidationResult(
        boundaries=boundary_count,
        stable_commits=stable_commits,
        closed_only=closed_only,
        failures=tuple(failures),
        calls=total_calls,
        mean_calls_per_boundary=(
            total_calls / boundary_count if boundary_count else 0.0
        ),
        max_domain_tokens_waited=max_waited,
        mean_call_ms=statistics.fmean(call_times) if call_times else 0.0,
        p95_call_ms=sorted_times[p95_index] if sorted_times else 0.0,
        using_fast_core=committer.using_fast_core,
    )
