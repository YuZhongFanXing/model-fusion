"""Small Phase3-facing adapter built on token scoring and slot snapshots."""
from __future__ import annotations

from dataclasses import dataclass

from .fusion_adapter import build_candidate_fusion
from .state import BranchStateStore
from .worker import LlamaCppWorker


@dataclass
class LlamaCppPhase3Adapter:
    base: LlamaCppWorker
    domain: LlamaCppWorker
    base_state: BranchStateStore
    domain_state: BranchStateStore

    @classmethod
    def create(cls, base: LlamaCppWorker, domain: LlamaCppWorker) -> "LlamaCppPhase3Adapter":
        return cls(base, domain, BranchStateStore(base), BranchStateStore(domain))

    def open(self, prompt_token_ids: list[int], *, top_k: int = 32) -> tuple[dict, dict]:
        """Score the root prefix and save independent Base/Domain root states."""
        base = self.base.score_tokens(prompt_token_ids, top_k=top_k)
        domain = self.domain.score_tokens(prompt_token_ids, top_k=top_k)
        self.base_state.save(0, "root")
        self.domain_state.save(0, "root")
        return base, domain

    def score_branch(self, branch: str, token_ids: list[int], *, top_k: int = 32) -> tuple[dict, dict]:
        self.base_state.restore(0, branch)
        self.domain_state.restore(0, branch)
        return (self.base.score_tokens(token_ids, top_k=top_k),
                self.domain.score_tokens(token_ids, top_k=top_k))
