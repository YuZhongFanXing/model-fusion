from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Sequence

from mm_infer.config.schema import PromptViewConfig
from mm_infer.protocol.cache_report import stable_prompt_hash
from mm_infer.protocol.prompt_view import (
    PromptView,
    PromptViewDescriptor,
    TokenSpan,
    prompt_view_to_trace_record,
)
from mm_infer.protocol.phase2_contract import stable_token_sequence_hash


PROMPT_VIEW_OVERFLOW_ERROR = "DomainPromptBudgetExceeded"
COMPLETION_RESERVE_ERROR = "CompletionReserveExceeded"
MIN_TAIL_TOKENS = 1


@dataclass(frozen=True)
class PromptViewBuildResult:
    decision: str
    view: PromptView | None
    error_code: str = ""
    error_message: str = ""

    @property
    def collaboration_enabled(self) -> bool:
        return self.decision == "collaborate"


def build_prompt_view(
    source_prompt_token_ids: Sequence[int],
    *,
    tokenizer_id: str,
    omission_marker_token_ids: Sequence[int],
    domain_context_limit: int,
    max_completion_tokens: int,
    config: PromptViewConfig,
    subquery_id: int = 0,
    revision: int = 0,
    canonical_start_index: int = 0,
    parent_view_id: str = "",
    source_output_token_ids: Sequence[int] = (),
    min_recent_generated_tokens: int = 1,
    hard_next_token_guard: int = 0,
) -> PromptViewBuildResult:
    source_tokens = tuple(int(token_id) for token_id in source_prompt_token_ids)
    marker_tokens = tuple(int(token_id) for token_id in omission_marker_token_ids)
    output_tokens = tuple(int(token_id) for token_id in source_output_token_ids)
    _validate_inputs(
        source_prompt_token_ids=source_tokens,
        tokenizer_id=tokenizer_id,
        domain_context_limit=domain_context_limit,
        max_completion_tokens=max_completion_tokens,
        config=config,
        subquery_id=subquery_id,
        revision=revision,
        canonical_start_index=canonical_start_index,
        parent_view_id=parent_view_id,
        source_output_token_ids=output_tokens,
        min_recent_generated_tokens=min_recent_generated_tokens,
        hard_next_token_guard=hard_next_token_guard,
    )
    if max_completion_tokens > config.generation_reserve_cap:
        return _overflow_result(
            config,
            error_code=COMPLETION_RESERVE_ERROR,
            message=(
                f"max_completion_tokens {max_completion_tokens} exceeds "
                f"generation_reserve_cap {config.generation_reserve_cap}"
            ),
        )

    output_reserve = max_completion_tokens
    prompt_budget = (
        domain_context_limit
        - output_reserve
        - config.safety_margin_tokens
        - hard_next_token_guard
    )
    if prompt_budget < 0:
        return _overflow_result(
            config,
            error_code=PROMPT_VIEW_OVERFLOW_ERROR,
            message="output reserve and safety margin exceed Domain context limit",
        )

    source_hash = stable_prompt_hash(
        list(source_tokens), tokenizer_id=tokenizer_id
    )
    if len(source_tokens) <= prompt_budget:
        domain_tokens = source_tokens
        kept_spans = (TokenSpan(0, len(source_tokens)),) if source_tokens else ()
        omitted_spans: tuple[TokenSpan, ...] = ()
    else:
        required_head = min(config.head_tokens, len(source_tokens))
        required_generated_tail = min(
            len(output_tokens), min_recent_generated_tokens
        )
        required_tail = max(MIN_TAIL_TOKENS, required_generated_tail)
        required = required_head + len(marker_tokens) + required_tail
        if required > prompt_budget:
            return _overflow_result(
                config,
                error_code=PROMPT_VIEW_OVERFLOW_ERROR,
                message=(
                    "required head, omission marker and minimum tail exceed "
                    f"Domain prompt budget {prompt_budget}"
                ),
            )
        tail_count = prompt_budget - required_head - len(marker_tokens)
        tail_start = len(source_tokens) - tail_count
        domain_tokens = (
            source_tokens[:required_head]
            + marker_tokens
            + source_tokens[tail_start:]
        )
        kept_spans = tuple(
            span
            for span in (
                TokenSpan(0, required_head),
                TokenSpan(tail_start, len(source_tokens)),
            )
            if span.length
        )
        omitted_spans = (TokenSpan(required_head, tail_start),)

    domain_hash = stable_prompt_hash(
        list(domain_tokens), tokenizer_id=tokenizer_id
    )
    descriptor_payload = {
        "policy_id": config.policy,
        "policy_version": config.policy_version,
        "tokenizer_id": tokenizer_id,
        "source_prompt_hash": source_hash,
        "source_token_count": len(source_tokens),
        "domain_prompt_hash": domain_hash,
        "domain_token_count": len(domain_tokens),
        "domain_context_limit": domain_context_limit,
        "output_reserve": output_reserve,
        "safety_margin": config.safety_margin_tokens,
        "hard_next_token_guard": hard_next_token_guard,
        "prompt_budget": prompt_budget,
        "kept_spans": [(span.start, span.end) for span in kept_spans],
        "omitted_spans": [(span.start, span.end) for span in omitted_spans],
        "canonical_start_index": canonical_start_index,
        "parent_view_id": parent_view_id,
        "source_output_token_count": len(output_tokens),
        "source_output_hash": stable_token_sequence_hash(output_tokens),
        "source_kind": (
            "main_prompt"
            if subquery_id == 0
            else "main_prompt_plus_canonical_output"
        ),
    }
    view_id = hashlib.sha256(
        json.dumps(
            descriptor_payload, separators=(",", ":"), sort_keys=True
        ).encode()
    ).hexdigest()
    descriptor = PromptViewDescriptor(
        subquery_id=subquery_id,
        revision=revision,
        view_id=view_id,
        policy_id=config.policy,
        policy_version=config.policy_version,
        tokenizer_id=tokenizer_id,
        source_prompt_hash=source_hash,
        source_token_count=len(source_tokens),
        domain_prompt_hash=domain_hash,
        domain_token_count=len(domain_tokens),
        domain_context_limit=domain_context_limit,
        output_reserve=output_reserve,
        safety_margin=config.safety_margin_tokens,
        hard_next_token_guard=hard_next_token_guard,
        prompt_budget=prompt_budget,
        kept_spans=kept_spans,
        omitted_spans=omitted_spans,
        canonical_start_index=canonical_start_index,
        parent_view_id=parent_view_id,
        source_output_token_count=len(output_tokens),
        source_output_hash=stable_token_sequence_hash(output_tokens),
        source_kind=(
            "main_prompt"
            if subquery_id == 0
            else "main_prompt_plus_canonical_output"
        ),
    )
    return PromptViewBuildResult(
        decision="collaborate",
        view=PromptView(descriptor, domain_tokens),
    )


def prompt_view_build_to_trace_record(
    result: PromptViewBuildResult,
) -> dict[str, object]:
    if result.view is not None:
        return {
            **prompt_view_to_trace_record(result.view),
            "decision": result.decision,
        }
    return {
        "event": "prompt_view_build_decision",
        "decision": result.decision,
        "error_code": result.error_code,
        "error_message": result.error_message,
    }


def _overflow_result(
    config: PromptViewConfig,
    *,
    error_code: str,
    message: str,
) -> PromptViewBuildResult:
    decision = (
        "main_only_fallback"
        if config.overflow_behavior == "main_only_fallback"
        else "error"
    )
    return PromptViewBuildResult(
        decision=decision,
        view=None,
        error_code=error_code,
        error_message=message,
    )


def _validate_inputs(
    *,
    source_prompt_token_ids: tuple[int, ...],
    tokenizer_id: str,
    domain_context_limit: int,
    max_completion_tokens: int,
    config: PromptViewConfig,
    subquery_id: int,
    revision: int,
    canonical_start_index: int,
    parent_view_id: str,
    source_output_token_ids: tuple[int, ...],
    min_recent_generated_tokens: int,
    hard_next_token_guard: int,
) -> None:
    if not config.enabled:
        raise ValueError("PromptView config must be enabled")
    if config.policy != "head_tail_v1" or config.policy_version != 1:
        raise ValueError("only head_tail_v1 policy version 1 is supported")
    if config.overflow_behavior not in {"strict_error", "main_only_fallback"}:
        raise ValueError("unsupported PromptView overflow behavior")
    if not tokenizer_id:
        raise ValueError("tokenizer_id is required")
    if domain_context_limit <= 0:
        raise ValueError("domain_context_limit must be positive")
    if max_completion_tokens < 0:
        raise ValueError("max_completion_tokens must be non-negative")
    if subquery_id < 0 or revision < 0:
        raise ValueError("subquery_id and revision must be non-negative")
    if canonical_start_index < 0:
        raise ValueError("canonical_start_index must be non-negative")
    if canonical_start_index != len(source_output_token_ids):
        raise ValueError(
            "canonical_start_index must equal source output token count"
        )
    if any(token_id < 0 for token_id in source_output_token_ids):
        raise ValueError("source output token IDs must be non-negative")
    if min_recent_generated_tokens <= 0:
        raise ValueError("min_recent_generated_tokens must be positive")
    if hard_next_token_guard < 0:
        raise ValueError("hard_next_token_guard must be non-negative")
    if subquery_id == 0 and parent_view_id:
        raise ValueError("initial PromptView cannot have parent_view_id")
    if subquery_id > 0 and not parent_view_id:
        raise ValueError("rollover PromptView requires parent_view_id")
    if (
        source_output_token_ids
        and source_prompt_token_ids[-len(source_output_token_ids) :]
        != source_output_token_ids
    ):
        raise ValueError("PromptView source must end with canonical output tokens")
