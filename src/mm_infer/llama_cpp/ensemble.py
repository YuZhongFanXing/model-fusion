"""Coordinator-side parallel dispatch for three llama.cpp model roles."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .worker import LlamaCppWorker


@dataclass(frozen=True)
class EnsembleResult:
    responses: dict[str, dict]
    elapsed_ms: float


class LlamaCppEnsemble:
    def __init__(self, *, main: LlamaCppWorker, base: LlamaCppWorker,
                 domain: LlamaCppWorker):
        self.workers = {"main": main, "base": base, "domain": domain}

    def generate(self, prompt: str, *, max_tokens: int = 32,
                 temperature: float = 0.0, seed: int | None = 0,
                 n_probs: int = 0) -> EnsembleResult:
        import time
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="llama-cpp") as pool:
            futures = {role: pool.submit(worker.generate, prompt,
                                         max_tokens=max_tokens,
                                         temperature=temperature, seed=seed,
                                         n_probs=n_probs)
                       for role, worker in self.workers.items()}
            responses = {role: future.result() for role, future in futures.items()}
        return EnsembleResult(responses, (time.perf_counter() - started) * 1000)
