"""Shared deterministic test doubles; no model loading."""
from __future__ import annotations

from mm_infer.domain import DualVllmTrigger, LogitsForwardResult


class StaticLogitsTrigger:
    def __init__(self, result: LogitsForwardResult) -> None:
        self.result = result

    def run_forward(self, **kwargs):  # noqa: ANN003, ANN201
        return self.result

    def close(self) -> None:
        pass


class FakeDualVllmTrigger(DualVllmTrigger):
    def __init__(self) -> None:
        self.capture_logprob_count = 3
        self._base_llm = object()
        self._domain_llm = object()
        self.tfs_z = 0.99
        self.entropy_guardrail_log_ratio = 1.0986122886681098
        self.excluded_special_token_ids = set()
        self.excluded_control_token_ids = set()
        self.tokenizer_compatible = True
        self._effective_vocab_size = None

    def _ensure_vllm(self) -> None:
        pass

    def _run_model_top_logprobs(self, **kwargs):  # noqa: ANN003, ANN201
        if kwargs["model_type"] == "base":
            return {10: -1.0, 20: -2.0}
        return {20: -0.5, 30: -3.0}

    def _run_model_logprobs_for_tokens(self, **kwargs):  # noqa: ANN003, ANN201
        if kwargs["model_type"] == "base":
            values = {10: -1.0, 20: -2.0, 30: -9.0}
        else:
            values = {10: -4.0, 20: -0.5, 30: -3.0}
        return {token_id: values[token_id] for token_id in kwargs["token_ids"]}


class FakeSchedulerOutput:
    def __init__(self, request_id: str) -> None:
        self.num_scheduled_tokens = {request_id: 1}


class FakeInputBatch:
    def __init__(self, request_id: str) -> None:
        self.req_ids = [request_id]
