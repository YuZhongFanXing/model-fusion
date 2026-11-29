"""Request-level llama.cpp adapter.

The coordinator talks to this small interface instead of depending on a
particular llama.cpp Python binding.  A local ``llama-server`` exposes the
OpenAI-compatible endpoint; tree-state support is intentionally separate and
must use the native state API rather than pretending HTTP requests are forks.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class LlamaCppWorkerConfig:
    endpoint: str
    model: str
    timeout_s: float = 120.0
    cache_prompt: bool = False


class LlamaCppWorker:
    """Minimal request-level worker returning generated text and token usage."""

    def __init__(self, config: LlamaCppWorkerConfig):
        self.config = config

    def health(self) -> dict:
        return self._request("/health", {}, method="GET")

    def save_state(self, slot: int, filename: str) -> dict:
        return self._request(f"/slots/{slot}?action=save", {"filename": filename})

    def restore_state(self, slot: int, filename: str) -> dict:
        return self._request(f"/slots/{slot}?action=restore", {"filename": filename})

    def erase_state(self, slot: int) -> dict:
        return self._request(f"/slots/{slot}?action=erase", {})

    def generate(self, prompt: str | list[int], *, max_tokens: int = 32,
                 temperature: float = 0.0, seed: int | None = 0,
                 n_probs: int = 0, logit_bias: list | None = None) -> dict:
        payload = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "cache_prompt": self.config.cache_prompt,
            "n_probs": n_probs,
        }
        if seed is not None:
            payload["seed"] = seed
        if logit_bias is not None:
            payload["logit_bias"] = logit_bias
        return self._request("/completion", payload)

    def score_tokens(self, token_ids: list[int], *, top_k: int = 32) -> dict:
        """Evaluate a token prefix and return next-token candidates."""
        if not token_ids:
            raise ValueError("token_ids must not be empty")
        return self.generate(token_ids, max_tokens=1, temperature=0.0,
                             seed=0, n_probs=top_k)

    @staticmethod
    def candidates(response: dict) -> list[dict]:
        """Normalize llama.cpp completion probabilities for fusion code."""
        rows = response.get("completion_probabilities", [])
        normalized = []
        for row in rows:
            candidates = row.get("top_logprobs", row.get("probs", []))
            normalized.append({
                "token_id": row.get("id", row.get("token_id")),
                "logprob": row.get("logprob"),
                "candidates": [
                    {"token_id": item.get("id"), "logprob": item.get("logprob")}
                    for item in candidates
                ],
            })
        return normalized

    def _request(self, path: str, payload: dict, *, method: str = "POST") -> dict:
        body = None if method == "GET" else json.dumps(payload).encode()
        request = Request(self.config.endpoint.rstrip("/") + path,
                          data=body, method=method,
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=self.config.timeout_s) as response:
            return json.loads(response.read())
