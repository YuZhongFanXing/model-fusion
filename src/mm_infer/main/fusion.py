from __future__ import annotations

import threading
import time
import math
from dataclasses import dataclass, field

from mm_infer.protocol.phase3 import SparseMainVocabDist
from mm_infer.protocol import (
    SparseDiff,
    VerificationDiffBundle,
    stable_token_sequence_hash,
)
from mm_infer.utils.immutability import freeze_dataclass_containers


class FusionTimeoutError(TimeoutError):
    pass


@dataclass(frozen=True)
class MainFusionContext:
    request_id: str
    batch_index: int
    tokens_to_advance: int = 0
    logits_index: int | None = None
    position_index: int = 0
    proposal_token_ids: tuple[int, ...] = ()
    proposal_hash: str = ""


@dataclass(frozen=True)
class MainFusionTrace:
    request_id: str
    batch_index: int
    token_ids: list[int]
    deltas: list[float]
    before_logits: list[float]
    after_logits: list[float]
    position_index: int = 0
    wait_ms: float = 0.0
    mask_token_count: int = 0
    payload_bytes: int = 0
    filtered_token_count: int = 0
    special_filtered_count: int = 0
    control_filtered_count: int = 0
    early_exit_reason: str = ""
    effective_vocab_size: int | None = None
    domain_returned_token_ids: list[int] = field(default_factory=list)
    filtered_out_token_ids: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.domain_returned_token_ids:
            object.__setattr__(self, "domain_returned_token_ids", list(self.token_ids))
        freeze_dataclass_containers(self)


class StaticSparseDiffProvider:
    def __init__(
        self,
        diffs: dict[str, SparseDiff] | None = None,
        bundles: dict[str, VerificationDiffBundle] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._events: dict[str, threading.Event] = {}
        self._diffs: dict[str, SparseDiff] = {}
        self._arrival_ts_s: dict[str, float] = {}
        self._bundles: dict[str, VerificationDiffBundle] = {}
        for request_id, diff in (diffs or {}).items():
            self.set_diff(request_id, diff)
        for request_id, bundle in (bundles or {}).items():
            self.set_verification_bundle(request_id, bundle)

    def set_diff(self, request_id: str, diff: SparseDiff) -> None:
        with self._lock:
            self._diffs[request_id] = diff
            self._arrival_ts_s[request_id] = time.time()
            self._events.setdefault(request_id, threading.Event()).set()

    def set_verification_bundle(
        self, request_id: str, bundle: VerificationDiffBundle
    ) -> None:
        with self._lock:
            self._bundles[request_id] = bundle
            self._diffs[request_id] = bundle.positions[0].sparse_diff
            self._arrival_ts_s[request_id] = time.time()
            self._events.setdefault(request_id, threading.Event()).set()

    def has_diff(self, request_id: str) -> bool:
        with self._lock:
            return request_id in self._diffs

    def clear_diff(self, request_id: str) -> None:
        """Forget the previous dispatch result before a new async round.

        The provider is intentionally keyed by request for the synchronous
        hook, where each dispatch replaces the value before it is consumed.
        Async Phase3 needs an explicit generation boundary: retaining the
        previous value would make the next scheduler step observe stale sparse
        correction data instead of waiting for its own dispatch.
        """
        with self._lock:
            self._diffs.pop(request_id, None)
            self._arrival_ts_s.pop(request_id, None)
            self._bundles.pop(request_id, None)
            self._events.pop(request_id, None)

    def diff_arrival_ts_s(self, request_id: str) -> float | None:
        with self._lock:
            return self._arrival_ts_s.get(request_id)

    def wait_for_sparse_diff(self, request_id: str, timeout_s: float) -> SparseDiff:
        with self._lock:
            event = self._events.setdefault(request_id, threading.Event())
        if not event.wait(timeout_s):
            raise FusionTimeoutError(
                f"timed out waiting for sparse diff for request {request_id}"
            )
        with self._lock:
            return self._diffs[request_id]

    def wait_for_verification_bundle(
        self, request_id: str, timeout_s: float
    ) -> VerificationDiffBundle:
        with self._lock:
            event = self._events.setdefault(request_id, threading.Event())
        if not event.wait(timeout_s):
            raise FusionTimeoutError(
                f"timed out waiting for verification bundle for request {request_id}"
            )
        with self._lock:
            try:
                return self._bundles[request_id]
            except KeyError as exc:
                raise RuntimeError(
                    f"verification bundle is missing for request {request_id}"
                ) from exc


def build_verification_fusion_contexts(
    *,
    request_ids: list[str],
    tokens_to_advance_by_request: dict[str, int],
    proposals_by_request: dict[str, tuple[int, ...]],
    num_draft_tokens: list[int] | None,
    row_count: int,
) -> list[MainFusionContext]:
    if num_draft_tokens is not None and len(num_draft_tokens) != len(request_ids):
        raise RuntimeError("speculative metadata request count mismatch")
    contexts: list[MainFusionContext] = []
    physical_row = 0
    for request_index, request_id in enumerate(request_ids):
        proposal = tuple(proposals_by_request.get(request_id, ()))
        draft_count = (
            int(num_draft_tokens[request_index])
            if num_draft_tokens is not None
            else 0
        )
        if draft_count != len(proposal):
            raise RuntimeError(
                "speculative proposal/metadata width mismatch: "
                f"request={request_id} proposal={len(proposal)} metadata={draft_count}"
            )
        width = draft_count + 1
        tokens_to_advance = int(tokens_to_advance_by_request.get(request_id, 0))
        if tokens_to_advance > 0:
            for position_index in range(width):
                contexts.append(
                    MainFusionContext(
                        request_id=request_id,
                        batch_index=physical_row + position_index,
                        tokens_to_advance=tokens_to_advance,
                        logits_index=position_index,
                        position_index=position_index,
                        proposal_token_ids=proposal,
                        proposal_hash=stable_token_sequence_hash(proposal),
                    )
                )
        physical_row += width
    if physical_row != row_count:
        raise RuntimeError(
            "speculative physical logits row mismatch: "
            f"layout={physical_row} logits={row_count}"
        )
    return contexts


def sparse_diff_for_context(
    *, context: MainFusionContext, diff_provider: object, timeout_s: float
) -> SparseDiff:
    wait_for_bundle = getattr(diff_provider, "wait_for_verification_bundle", None)
    if callable(wait_for_bundle):
        try:
            bundle = wait_for_bundle(context.request_id, timeout_s)
        except RuntimeError:
            if context.proposal_token_ids:
                raise
        else:
            if (
                bundle.proposal_token_ids != context.proposal_token_ids
                or bundle.proposal_hash != context.proposal_hash
            ):
                raise RuntimeError(
                    f"verification proposal mismatch for {context.request_id}"
                )
            if not 0 <= context.position_index < len(bundle.positions):
                raise RuntimeError(
                    f"verification position missing for {context.request_id}"
                )
            return bundle.positions[context.position_index].sparse_diff
    if context.position_index != 0:
        raise RuntimeError(
            f"verification bundle is required for {context.request_id}"
        )
    return diff_provider.wait_for_sparse_diff(context.request_id, timeout_s)


def apply_sparse_diffs_to_logits(
    *,
    logits: list[list[float]],
    contexts: list[MainFusionContext],
    diff_provider: StaticSparseDiffProvider,
    timeout_s: float,
    weight: float = 1.0,
    excluded_token_ids: set[int] | None = None,
) -> list[MainFusionTrace]:
    traces: list[MainFusionTrace] = []
    if not logits:
        return traces
    vocab_size = len(logits[0])
    for context in contexts:
        if not 0 <= context.batch_index < len(logits):
            raise IndexError(f"invalid batch_index {context.batch_index}")
        start_s = time.monotonic()
        diff = sparse_diff_for_context(
            context=context,
            diff_provider=diff_provider,
            timeout_s=timeout_s,
        )
        wait_ms = (time.monotonic() - start_s) * 1000.0
        _validate_sparse_diff(diff, vocab_size=vocab_size)

        row = logits[context.batch_index]
        excluded_ids = excluded_token_ids or set()
        filtered_pairs = [
            (token_id, delta)
            for token_id, delta in zip(diff.token_ids, diff.deltas)
            if token_id not in excluded_ids
        ]
        filtered_out_token_ids = [
            token_id for token_id in diff.token_ids if token_id in excluded_ids
        ]
        main_filtered_count = len(diff.token_ids) - len(filtered_pairs)
        before = [row[token_id] for token_id, _ in filtered_pairs]
        for token_id, delta in filtered_pairs:
            row[token_id] += weight * delta
        after = [row[token_id] for token_id, _ in filtered_pairs]
        traces.append(
            MainFusionTrace(
                request_id=context.request_id,
                batch_index=context.batch_index,
                position_index=context.position_index,
                token_ids=[token_id for token_id, _ in filtered_pairs],
                deltas=[float(delta) * weight for _, delta in filtered_pairs],
                before_logits=before,
                after_logits=after,
                wait_ms=wait_ms,
                mask_token_count=diff.mask_token_count,
                payload_bytes=diff.payload_bytes,
                filtered_token_count=diff.filtered_token_count
                + main_filtered_count,
                special_filtered_count=diff.special_filtered_count,
                control_filtered_count=diff.control_filtered_count,
                early_exit_reason=diff.early_exit_reason,
                effective_vocab_size=diff.effective_vocab_size,
                domain_returned_token_ids=list(diff.token_ids),
                filtered_out_token_ids=filtered_out_token_ids,
            )
        )
    return traces


def _validate_sparse_diff(diff: SparseDiff, *, vocab_size: int) -> None:
    if diff.mode != "tfs_corrected_delta":
        raise ValueError(f"unsupported sparse diff mode: {diff.mode}")
    if diff.score_space != "log_probs":
        raise ValueError(f"unsupported sparse diff score_space: {diff.score_space}")
    if len(diff.token_ids) != len(diff.deltas):
        raise ValueError(
            f"sparse diff length mismatch: token_ids={len(diff.token_ids)} "
            f"deltas={len(diff.deltas)}"
        )
    for token_id in diff.token_ids:
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError(f"sparse diff token_id must be an integer: {token_id!r}")
        if not 0 <= token_id < vocab_size:
            raise IndexError(f"sparse diff token_id out of range: {token_id}")
    for delta in diff.deltas:
        if isinstance(delta, bool) or not isinstance(delta, (int, float)):
            raise TypeError(f"sparse diff delta must be numeric: {delta!r}")
        if not math.isfinite(float(delta)):
            raise ValueError(f"sparse diff delta must be finite: {delta!r}")


def phase3_dist_to_sparse_diff(
    dist: SparseMainVocabDist,
    *,
    tfs_z: float = 0.99,
    entropy_guardrail_log_ratio: float = math.log(3.0),
    top_k: int | None = None,
    enable_tfs_candidate_mask: bool = True,
    enable_probability_mass_correction: bool = True,
    enable_entropy_guardrail: bool = True,
) -> SparseDiff:
    """Convert cross-tokenizer Phase 3 rows into the Phase 1 fusion contract."""
    # ``top_k`` and mass correction are retained as source-Phase3 compatibility
    # inputs.  The complete Phase1 implementation consumes the already sparse,
    # normalized rows and applies its production TFS correction directly.
    del top_k, enable_probability_mass_correction
    size = len(dist.token_ids)
    if size != len(dist.domain_logprobs) or size != len(dist.base_logprobs):
        raise ValueError("Phase 3 distribution rows must share one token ID set")
    if len(set(dist.token_ids)) != size:
        raise ValueError("Phase 3 distribution contains duplicate token IDs")
    if any(token_id < 0 for token_id in dist.token_ids):
        raise ValueError("Phase 3 distribution contains a negative token ID")
    domain_all = dict(zip(dist.token_ids, dist.domain_logprobs, strict=True))
    base_all = dict(zip(dist.token_ids, dist.base_logprobs, strict=True))
    common = {
        token_id
        for token_id in dist.token_ids
        if math.isfinite(domain_all[token_id]) and math.isfinite(base_all[token_id])
    }
    from mm_infer.domain.tfs_sparse_diff import tfs_corrected_sparse_diff

    return tfs_corrected_sparse_diff(
        base_logprobs_by_token={token_id: base_all[token_id] for token_id in common},
        domain_logprobs_by_token={
            token_id: domain_all[token_id] for token_id in common
        },
        tfs_z=tfs_z,
        entropy_guardrail_log_ratio=(
            entropy_guardrail_log_ratio if enable_entropy_guardrail else math.inf
        ),
        tokenizer_compatible=True,
        base_tfs_token_ids=common if enable_tfs_candidate_mask else None,
        domain_tfs_token_ids=common if enable_tfs_candidate_mask else None,
    )
