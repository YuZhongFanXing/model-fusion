"""Coordinator-facing Phase3 session using llama.cpp workers."""
from __future__ import annotations

from dataclasses import dataclass

from .fusion_adapter import CandidateFusion, build_candidate_fusion
from .state import BranchStateStore
from .worker import LlamaCppWorker


@dataclass
class LlamaCppPhase3Session:
    main: LlamaCppWorker
    base: LlamaCppWorker
    domain: LlamaCppWorker
    base_states: BranchStateStore
    domain_states: BranchStateStore
    opened: bool = False

    @classmethod
    def create(cls, main: LlamaCppWorker, base: LlamaCppWorker,
               domain: LlamaCppWorker) -> "LlamaCppPhase3Session":
        return cls(main, base, domain, BranchStateStore(base), BranchStateStore(domain))

    def open(self, prompt_token_ids: list[int], *, domain_prompt_token_ids: list[int],
             top_k: int = 32) -> CandidateFusion:
        if not prompt_token_ids or not domain_prompt_token_ids:
            raise ValueError("Main and Domain prefixes must both be nonempty")
        main = self.main.score_tokens(prompt_token_ids, top_k=top_k)
        base = self.base.score_tokens(domain_prompt_token_ids, top_k=top_k)
        domain = self.domain.score_tokens(domain_prompt_token_ids, top_k=top_k)
        self.base_states.save(0, "root")
        self.domain_states.save(0, "root")
        self.opened = True
        return build_candidate_fusion(main, base, domain)

    def score_branch(self, branch: str, token_ids: list[int], *,
                     domain_token_ids: list[int], top_k: int = 32) -> CandidateFusion:
        if not self.opened:
            raise RuntimeError("session must be opened before scoring a branch")
        self.base_states.restore(0, branch)
        self.domain_states.restore(0, branch)
        main = self.main.score_tokens(token_ids, top_k=top_k)
        base = self.base.score_tokens(domain_token_ids, top_k=top_k)
        domain = self.domain.score_tokens(domain_token_ids, top_k=top_k)
        return build_candidate_fusion(main, base, domain)

    def commit(self, branch: str, accepted_token_ids: list[int], *,
               accepted_domain_token_ids: list[int]) -> CandidateFusion:
        if not accepted_token_ids or not accepted_domain_token_ids:
            raise ValueError("Main and Domain accepted prefixes must be nonempty")
        # Restore the previous frontier, evaluate the complete accepted prefix
        # (llama.cpp reuses the common cache), then save the advanced frontier.
        self.base_states.restore(0, branch)
        self.domain_states.restore(0, branch)
        main = self.main.score_tokens(accepted_token_ids, top_k=32)
        base = self.base.score_tokens(accepted_domain_token_ids, top_k=32)
        domain = self.domain.score_tokens(accepted_domain_token_ids, top_k=32)
        self.base_states.save(0, branch)
        self.domain_states.save(0, branch)
        return build_candidate_fusion(main, base, domain)
