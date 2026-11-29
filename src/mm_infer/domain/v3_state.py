from __future__ import annotations

from dataclasses import dataclass, field

from mm_infer.protocol import (
    DomainProgressBundle,
    EngineProgress,
    PromptViewDescriptor,
    RequestTarget,
    PromptViewIdentity,
)


@dataclass
class DomainV3RequestState:
    request_id: str
    prompt_view: PromptViewDescriptor
    prompt_token_ids: tuple[int, ...]
    cache_salt: str = ""
    canonical_index: int = 0
    canonical_output_token_ids: tuple[int, ...] = ()
    base_progress: EngineProgress | None = None
    domain_progress: EngineProgress | None = None
    current_target: RequestTarget | None = None
    pending_dispatch: tuple[int, int] | None = None
    terminal_reason: str = ""
    committed_payloads: dict[tuple[int, int], tuple[int, ...]] = field(
        default_factory=dict
    )
    target_results: dict[int, object] = field(default_factory=dict)

    def progress_bundle(self) -> DomainProgressBundle | None:
        canonical = None
        if self.base_progress is not None:
            canonical = self.base_progress.canonical
        elif self.domain_progress is not None:
            canonical = self.domain_progress.canonical
        if canonical is None:
            return None
        return DomainProgressBundle(
            canonical=canonical,
            base=self.base_progress,
            domain_model=self.domain_progress,
        )


@dataclass(frozen=True)
class DomainV3TerminalRecord:
    prompt_view: PromptViewIdentity
    canonical_index: int
    canonical_output_token_ids: tuple[int, ...]
    finish_reason: str
    terminal_canonical_index: int
    previous_step_id: int
    previous_dispatch_id: int
    committed_token_ids: tuple[int, ...]
