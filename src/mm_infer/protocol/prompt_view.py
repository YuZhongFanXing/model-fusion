from __future__ import annotations

from dataclasses import dataclass

from mm_infer.utils.immutability import freeze_dataclass_containers


@dataclass(frozen=True, order=True)
class TokenSpan:
    """A half-open token range in the source Main prompt."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError("token span must satisfy 0 <= start <= end")

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class PromptViewDescriptor:
    subquery_id: int
    revision: int
    view_id: str
    policy_id: str
    policy_version: int
    tokenizer_id: str
    source_prompt_hash: str
    source_token_count: int
    domain_prompt_hash: str
    domain_token_count: int
    domain_context_limit: int
    output_reserve: int
    safety_margin: int
    hard_next_token_guard: int
    prompt_budget: int
    kept_spans: tuple[TokenSpan, ...]
    omitted_spans: tuple[TokenSpan, ...]
    canonical_start_index: int
    parent_view_id: str
    source_output_token_count: int
    source_output_hash: str
    source_kind: str

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)
        if self.subquery_id < 0 or self.revision < 0:
            raise ValueError("subquery_id and revision must be non-negative")
        if not all(
            (
                self.view_id,
                self.policy_id,
                self.tokenizer_id,
                self.source_prompt_hash,
                self.domain_prompt_hash,
                self.source_output_hash,
                self.source_kind,
            )
        ):
            raise ValueError("PromptView identity fields must be non-empty")
        for name in (
            "policy_version",
            "source_token_count",
            "domain_token_count",
            "domain_context_limit",
            "output_reserve",
            "safety_margin",
            "hard_next_token_guard",
            "prompt_budget",
            "canonical_start_index",
            "source_output_token_count",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.policy_version == 0:
            raise ValueError("policy_version must be positive")
        expected_budget = (
            self.domain_context_limit
            - self.output_reserve
            - self.safety_margin
            - self.hard_next_token_guard
        )
        if self.prompt_budget != expected_budget:
            raise ValueError("prompt_budget does not match the capacity formula")
        if self.domain_token_count > self.prompt_budget:
            raise ValueError("Domain prompt exceeds prompt_budget")
        if self.source_output_token_count != self.canonical_start_index:
            raise ValueError(
                "source output token count must equal canonical_start_index"
            )
        if self.subquery_id == 0:
            if self.parent_view_id or self.source_kind != "main_prompt":
                raise ValueError("initial PromptView has invalid handoff metadata")
            if self.canonical_start_index != 0:
                raise ValueError("initial PromptView must start at canonical index zero")
        else:
            if not self.parent_view_id:
                raise ValueError("rollover PromptView requires parent_view_id")
            if self.source_kind != "main_prompt_plus_canonical_output":
                raise ValueError("rollover PromptView has invalid source_kind")
        _validate_source_spans(
            self.kept_spans,
            source_token_count=self.source_token_count,
            label="kept_spans",
        )
        _validate_source_spans(
            self.omitted_spans,
            source_token_count=self.source_token_count,
            label="omitted_spans",
        )
        _validate_source_partition(
            self.kept_spans,
            self.omitted_spans,
            source_token_count=self.source_token_count,
        )
        kept_token_count = sum(span.length for span in self.kept_spans)
        if kept_token_count > self.domain_token_count:
            raise ValueError("Domain prompt is shorter than its kept source spans")


@dataclass(frozen=True)
class PromptView:
    descriptor: PromptViewDescriptor
    domain_prompt_token_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)
        if len(self.domain_prompt_token_ids) != self.descriptor.domain_token_count:
            raise ValueError("Domain prompt token count does not match descriptor")


@dataclass(frozen=True)
class PromptViewAck:
    request_id: str
    subquery_id: int
    revision: int
    view_id: str
    domain_prompt_hash: str
    domain_token_count: int

    def __post_init__(self) -> None:
        if not self.request_id or not self.view_id or not self.domain_prompt_hash:
            raise ValueError("PromptView ack identity fields must be non-empty")
        if self.subquery_id < 0 or self.revision < 0 or self.domain_token_count < 0:
            raise ValueError("PromptView ack numeric fields must be non-negative")


def prompt_view_to_trace_record(view: PromptView) -> dict[str, object]:
    descriptor = view.descriptor
    return {
        "event": "prompt_view_built",
        "view_id": descriptor.view_id,
        "subquery_id": descriptor.subquery_id,
        "revision": descriptor.revision,
        "policy_id": descriptor.policy_id,
        "policy_version": descriptor.policy_version,
        "tokenizer_id": descriptor.tokenizer_id,
        "source_prompt_hash": descriptor.source_prompt_hash,
        "source_token_count": descriptor.source_token_count,
        "domain_prompt_hash": descriptor.domain_prompt_hash,
        "domain_token_count": descriptor.domain_token_count,
        "domain_context_limit": descriptor.domain_context_limit,
        "output_reserve": descriptor.output_reserve,
        "safety_margin": descriptor.safety_margin,
        "hard_next_token_guard": descriptor.hard_next_token_guard,
        "prompt_budget": descriptor.prompt_budget,
        "canonical_start_index": descriptor.canonical_start_index,
        "parent_view_id": descriptor.parent_view_id,
        "source_output_token_count": descriptor.source_output_token_count,
        "source_output_hash": descriptor.source_output_hash,
        "source_kind": descriptor.source_kind,
        "kept_spans": [
            {"start": span.start, "end": span.end}
            for span in descriptor.kept_spans
        ],
        "omitted_spans": [
            {"start": span.start, "end": span.end}
            for span in descriptor.omitted_spans
        ],
    }


def _validate_source_spans(
    spans: tuple[TokenSpan, ...],
    *,
    source_token_count: int,
    label: str,
) -> None:
    previous_end = 0
    for span in spans:
        if span.length == 0:
            raise ValueError(f"{label} cannot contain empty spans")
        if span.end > source_token_count:
            raise ValueError(f"{label} exceeds source token count")
        if span.start < previous_end:
            raise ValueError(f"{label} must be sorted and non-overlapping")
        previous_end = span.end


def _validate_source_partition(
    kept_spans: tuple[TokenSpan, ...],
    omitted_spans: tuple[TokenSpan, ...],
    *,
    source_token_count: int,
) -> None:
    all_spans = sorted((*kept_spans, *omitted_spans))
    if not all_spans:
        if source_token_count:
            raise ValueError("PromptView spans do not cover the source prompt")
        return
    previous_end = 0
    for span in all_spans:
        if span.start != previous_end:
            raise ValueError("PromptView spans must partition the source prompt")
        previous_end = span.end
    if previous_end != source_token_count:
        raise ValueError("PromptView spans do not cover the source prompt")
