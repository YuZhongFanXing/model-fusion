from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Protocol

from mm_infer.domain.passive_runner import PassiveExecutionError
from mm_infer.domain.runner import DomainCommitTrace, DomainForwardTrace
from mm_infer.domain.tfs_sparse_diff import tfs_corrected_sparse_diff
from mm_infer.domain.trace_bridge_runner import (
    _read_logits_capture_events,
    _summary_matches,
)
from mm_infer.protocol import SparseDiff


@dataclass(frozen=True)
class LogitsForwardResult:
    token_ids: list[int]
    logits: list[float]
    vocab_size: int
    num_cached_tokens_total: int | None = None
    num_local_cached_tokens: int | None = None
    num_external_cached_tokens: int | None = None
    score_space: str = "log_probs"


class LogitsForwardTrigger(Protocol):
    def run_forward(
        self,
        *,
        request_id: str,
        step_id: int | None,
        dispatch_id: int | None,
        context_token_ids: list[int],
    ) -> LogitsForwardResult:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class DualLogitsDeltaDomainRunner:
    """Domain runner that computes sparse diff as domain logits minus base logits."""

    def __init__(
        self,
        *,
        base_trigger: LogitsForwardTrigger,
        domain_trigger: LogitsForwardTrigger,
        max_model_len: int,
        tfs_z: float = 0.99,
        entropy_guardrail_log_ratio: float = math.log(3.0),
        excluded_special_token_ids: set[int] | None = None,
        excluded_control_token_ids: set[int] | None = None,
        tokenizer_compatible: bool = True,
    ) -> None:
        self.base_trigger = base_trigger
        self.domain_trigger = domain_trigger
        self.max_model_len = max_model_len
        self.tfs_z = tfs_z
        self.entropy_guardrail_log_ratio = entropy_guardrail_log_ratio
        self.excluded_special_token_ids = set(excluded_special_token_ids or set())
        self.excluded_control_token_ids = set(excluded_control_token_ids or set())
        self.tokenizer_compatible = tokenizer_compatible
        self.contexts: dict[str, list[int]] = {}

    def add_request(
        self,
        request_id: str,
        prompt_token_ids: list[int],
        *,
        cache_salt: str = "",
    ) -> None:
        _ = cache_salt
        if request_id in self.contexts:
            raise PassiveExecutionError(f"duplicate request: {request_id}")
        if not prompt_token_ids:
            raise PassiveExecutionError("prompt_token_ids must not be empty")
        if len(prompt_token_ids) > self.max_model_len:
            raise PassiveExecutionError(
                f"prompt exceeds max_model_len: {len(prompt_token_ids)} > {self.max_model_len}"
            )
        self.contexts[request_id] = list(prompt_token_ids)

    def forward_capture_logits(
        self,
        request_id: str,
        *,
        step_id: int | None = None,
        dispatch_id: int | None = None,
    ) -> DomainForwardTrace:
        context = self._context(request_id)
        base = self.base_trigger.run_forward(
            request_id=request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            context_token_ids=context,
        )
        domain = self.domain_trigger.run_forward(
            request_id=request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            context_token_ids=context,
        )
        effective_vocab_size = _effective_vocab_size(
            base_vocab_size=base.vocab_size,
            domain_vocab_size=domain.vocab_size,
        )
        sparse_diff = _sparse_delta_from_sparse_logits(
            base=base,
            domain=domain,
            effective_vocab_size=effective_vocab_size,
            tfs_z=self.tfs_z,
            entropy_guardrail_log_ratio=self.entropy_guardrail_log_ratio,
            excluded_special_token_ids=self.excluded_special_token_ids,
            excluded_control_token_ids=self.excluded_control_token_ids,
            tokenizer_compatible=self.tokenizer_compatible,
        )
        return DomainForwardTrace(
            request_id=request_id,
            context_token_ids=context,
            local_argmax_token_id=(
                sparse_diff.token_ids[0] if sparse_diff.token_ids else -1
            ),
            captured_logits=[],
            sparse_diff=sparse_diff,
            num_cached_tokens_total=domain.num_cached_tokens_total,
            num_local_cached_tokens=domain.num_local_cached_tokens,
            num_external_cached_tokens=domain.num_external_cached_tokens,
        )

    def advance_with_external_tokens(
        self,
        request_id: str,
        token_ids: list[int],
        *,
        finished: bool,
    ) -> DomainCommitTrace:
        context = self._context(request_id)
        if not token_ids:
            raise PassiveExecutionError("token_ids must not be empty")
        new_len = len(context) + len(token_ids)
        if new_len > self.max_model_len:
            raise PassiveExecutionError(
                f"context exceeds max_model_len: {new_len} > {self.max_model_len}"
            )
        self.contexts[request_id].extend(token_ids)
        context_after_commit = list(self.contexts[request_id])
        if finished:
            self.contexts.pop(request_id, None)
        return DomainCommitTrace(
            request_id=request_id,
            committed_token_ids=list(token_ids),
            local_argmax_token_id=token_ids[-1],
            finished=finished,
            context_token_ids_after_commit=context_after_commit,
        )

    def abort_request(self, request_id: str) -> None:
        self.contexts.pop(request_id, None)

    def context_for(self, request_id: str) -> list[int]:
        return self._context(request_id)

    def has_request(self, request_id: str) -> bool:
        return request_id in self.contexts

    def close(self) -> None:
        self.contexts.clear()
        for trigger in (self.base_trigger, self.domain_trigger):
            close_fn = getattr(trigger, "close", None)
            if callable(close_fn):
                close_fn()

    def _context(self, request_id: str) -> list[int]:
        try:
            return list(self.contexts[request_id])
        except KeyError as exc:
            raise PassiveExecutionError(f"unknown request: {request_id}") from exc


class TraceFileLogitsForwardTrigger:
    def __init__(self, *, trace_path: str | Path) -> None:
        self.trace_path = Path(trace_path)
        self._next_event_index_by_request: dict[str, int] = {}

    def run_forward(
        self,
        *,
        request_id: str,
        step_id: int | None,
        dispatch_id: int | None,
        context_token_ids: list[int],
    ) -> LogitsForwardResult:
        _ = context_token_ids
        events = _read_logits_capture_events(self.trace_path)
        start_index = self._next_event_index_by_request.get(request_id, 0)
        for event_index, event in enumerate(events[start_index:], start=start_index):
            summaries = [
                summary
                for summary in event.get("summaries") or []
                if _summary_matches(
                    summary,
                    request_id=request_id,
                    step_id=step_id,
                    dispatch_id=dispatch_id,
                )
            ]
            if not summaries:
                continue
            summary = summaries[0]
            score_space = summary.get("score_space", event.get("score_space"))
            if score_space != "log_probs" or "top_logprobs" not in summary:
                raise PassiveExecutionError(
                    "dual-trace-delta requires score_space=log_probs and "
                    "top_logprobs; legacy top_logits traces are not canonical"
                )
            self._next_event_index_by_request[request_id] = event_index + 1
            return LogitsForwardResult(
                token_ids=[int(token_id) for token_id in summary["top_token_ids"]],
                logits=[float(value) for value in summary["top_logprobs"]],
                vocab_size=int(event["vocab_size"]),
                score_space="log_probs",
            )
        raise PassiveExecutionError(
            f"missing logits_capture trace event for request={request_id} step_id={step_id}"
        )

    def close(self) -> None:
        self._next_event_index_by_request.clear()


def _sparse_delta_from_sparse_logits(
    *,
    base: LogitsForwardResult,
    domain: LogitsForwardResult,
    effective_vocab_size: int | None = None,
    tfs_z: float = 0.99,
    entropy_guardrail_log_ratio: float = math.log(3.0),
    excluded_special_token_ids: set[int] | None = None,
    excluded_control_token_ids: set[int] | None = None,
    tokenizer_compatible: bool = True,
) -> SparseDiff:
    if base.score_space != "log_probs" or domain.score_space != "log_probs":
        raise PassiveExecutionError(
            "TFS corrected delta requires normalized log_probs from both models"
        )
    base_map = {
        token_id: float(logit)
        for token_id, logit in zip(base.token_ids, base.logits)
    }
    domain_map = {
        token_id: float(logit)
        for token_id, logit in zip(domain.token_ids, domain.logits)
    }
    return tfs_corrected_sparse_diff(
        base_logprobs_by_token=base_map,
        domain_logprobs_by_token=domain_map,
        effective_vocab_size=effective_vocab_size,
        tfs_z=tfs_z,
        entropy_guardrail_log_ratio=entropy_guardrail_log_ratio,
        excluded_special_token_ids=excluded_special_token_ids,
        excluded_control_token_ids=excluded_control_token_ids,
        tokenizer_compatible=tokenizer_compatible,
    )


def _effective_vocab_size(
    *,
    base_vocab_size: int,
    domain_vocab_size: int,
) -> int:
    return min(base_vocab_size, domain_vocab_size)
