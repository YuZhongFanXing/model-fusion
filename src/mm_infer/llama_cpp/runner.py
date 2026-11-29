"""Request-level three-model fusion runner for the coordinator."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .fusion_adapter import CandidateFusion, build_candidate_fusion
from .worker import LlamaCppWorker


class LlamaCppFusionRunner:
    def __init__(self, *, main: LlamaCppWorker, base: LlamaCppWorker,
                 domain: LlamaCppWorker):
        self.main = main
        self.base = base
        self.domain = domain

    def generate(self, prompt: str, *, max_tokens: int = 32,
                 temperature: float = 0.0, seed: int | None = 0,
                 top_k: int = 32) -> CandidateFusion:
        if max_tokens != 1:
            raise ValueError("fusion probe must score one shared prefix; use max_tokens=1")
        workers = {"main": self.main, "base": self.base, "domain": self.domain}
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="llama-fusion") as pool:
            futures = {
                role: pool.submit(worker.generate, prompt, max_tokens=max_tokens,
                                  temperature=temperature, seed=seed, n_probs=top_k)
                for role, worker in workers.items()
            }
            responses = {role: future.result() for role, future in futures.items()}
        return build_candidate_fusion(responses["main"], responses["base"], responses["domain"])
