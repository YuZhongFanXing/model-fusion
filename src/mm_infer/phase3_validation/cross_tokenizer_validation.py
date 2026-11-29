"""Measure Main-token commitment from a canonical Domain-token byte stream."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
import math
import statistics
import time

from mm_infer.phase3_validation.attachment_adapters import AttachmentCommitter
from mm_infer.phase3_validation.boundary_validation import BoundaryFailure


@dataclass(frozen=True)
class CrossTokenizerValidationResult:
    boundaries: int
    stable_commits: int
    closed_only: int
    failures: tuple[BoundaryFailure, ...]
    main_committer_calls: int
    mean_domain_tokens_observed: float
    max_domain_tokens_observed: int
    mean_main_committer_call_ms: float
    p95_main_committer_call_ms: float
    main_using_fast_core: bool
    domain_using_fast_core: bool
    tokenizers_identical: bool


def validate_cross_tokenizer_boundaries(
    domain: AttachmentCommitter,
    main: AttachmentCommitter,
    text: str,
    *,
    max_boundaries: int | None = None,
) -> CrossTokenizerValidationResult:
    domain_ids, domain_pieces, domain_stream = _token_stream(domain, text)
    main_ids, main_pieces, main_stream = _token_stream(main, text)
    if domain_stream != main_stream:
        raise ValueError(
            "domain and main tokenizers did not produce the same canonical byte stream"
        )
    boundary_count = (
        min(max_boundaries, len(main_ids))
        if max_boundaries is not None
        else len(main_ids)
    )
    domain_ends = []
    position = 0
    for piece in domain_pieces:
        position += len(piece)
        domain_ends.append(position)

    failures = []
    observations = []
    call_times = []
    stable_commits = 0
    closed_only = 0
    main_boundary = 0
    for boundary_index, expected in enumerate(main_ids[:boundary_count]):
        prefix = main.pretoken_tail(main_stream[:main_boundary])
        domain_index = bisect.bisect_right(domain_ends, main_boundary)
        domain_start = domain_ends[domain_index - 1] if domain_index else 0
        pending = b""
        actual = None
        observed = 0
        for index in range(domain_index, len(domain_ids)):
            piece = domain_pieces[index]
            if index == domain_index:
                piece = piece[main_boundary - domain_start :]
            pending += piece
            observed += 1
            started = time.perf_counter()
            actual = main.first_token(pending, prefix)
            call_times.append((time.perf_counter() - started) * 1000.0)
            if actual is not None:
                stable_commits += 1
                break
        if actual is None:
            actual = main.first_token_closed(pending, prefix)
            closed_only += 1
        observations.append(observed)
        if actual != expected:
            failures.append(
                BoundaryFailure(
                    boundary=boundary_index,
                    expected_token_id=expected,
                    actual_token_id=actual,
                    pending_hex=pending.hex(),
                )
            )
        main_boundary += len(main_pieces[boundary_index])

    sorted_times = sorted(call_times)
    p95_index = max(0, math.ceil(0.95 * len(sorted_times)) - 1)
    return CrossTokenizerValidationResult(
        boundaries=boundary_count,
        stable_commits=stable_commits,
        closed_only=closed_only,
        failures=tuple(failures),
        main_committer_calls=len(call_times),
        mean_domain_tokens_observed=(
            statistics.fmean(observations) if observations else 0.0
        ),
        max_domain_tokens_observed=max(observations, default=0),
        mean_main_committer_call_ms=(
            statistics.fmean(call_times) if call_times else 0.0
        ),
        p95_main_committer_call_ms=(
            sorted_times[p95_index] if sorted_times else 0.0
        ),
        main_using_fast_core=main.using_fast_core,
        domain_using_fast_core=domain.using_fast_core,
        tokenizers_identical=(domain_stream == main_stream and domain_ids == main_ids),
    )


def _token_stream(
    committer: AttachmentCommitter, text: str
) -> tuple[list[int], list[bytes], bytes]:
    token_ids = committer.tokenizer.encode(text, add_special_tokens=False)
    token_ids = [token_id for token_id in token_ids if token_id in committer.id_bytes]
    pieces = [committer.id_bytes[token_id] for token_id in token_ids]
    return token_ids, pieces, b"".join(pieces)
