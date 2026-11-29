from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from mm_infer.domain.runner import (
    DomainCommitTrace,
    DomainForwardTrace,
    DomainTargetExecution,
)
from mm_infer.protocol import EnginePhase, RequestTarget, TargetPhase


class PassiveExecutionError(RuntimeError):
    pass


@dataclass
class _DomainRequestState:
    request_id: str
    prompt_token_ids: list[int]
    context_token_ids: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.context_token_ids:
            self.context_token_ids = list(self.prompt_token_ids)


@dataclass(frozen=True)
class _DeterministicLogitsModel:
    vocab_size: int
    argmax_offset: int
    logit_spread: float = 0.01  # Minimal influence - passive runner is for testing only

    def logits(self, context_token_ids: list[int]) -> list[float]:
        if not context_token_ids:
            raise PassiveExecutionError("context_token_ids must not be empty")

        # Generate a deterministic seed from context for reproducibility
        context_hash = hashlib.md5(
            str(context_token_ids[-min(8, len(context_token_ids)):]).encode()
        ).hexdigest()
        seed = int(context_hash[:8], 16)

        # Create a distributed logit vector instead of one-hot
        values = [0.0] * self.vocab_size

        # Primary target token gets minimal boost
        target = (context_token_ids[-1] + self.argmax_offset) % self.vocab_size
        values[target] = self.logit_spread

        # Add very small boosts to nearby tokens for realistic distribution
        for i in range(1, min(5, self.vocab_size)):
            nearby = (target + i * 7 + seed) % self.vocab_size
            values[nearby] = self.logit_spread * 0.05 / i

        return values


class PassiveDomainRunner:
    def __init__(
        self,
        *,
        vocab_size: int,
        argmax_offset: int,
        max_model_len: int,
    ) -> None:
        self.model = _DeterministicLogitsModel(
            vocab_size=vocab_size,
            argmax_offset=argmax_offset,
        )
        self.max_model_len = max_model_len
        self.requests: dict[str, _DomainRequestState] = {}

    def add_request(
        self,
        request_id: str,
        prompt_token_ids: list[int],
        *,
        cache_salt: str = "",
    ) -> None:
        _ = cache_salt
        if request_id in self.requests:
            raise PassiveExecutionError(f"duplicate request: {request_id}")
        if not prompt_token_ids:
            raise PassiveExecutionError("prompt_token_ids must not be empty")
        if len(prompt_token_ids) > self.max_model_len:
            raise PassiveExecutionError(
                f"prompt exceeds max_model_len: {len(prompt_token_ids)} > {self.max_model_len}"
            )
        self.requests[request_id] = _DomainRequestState(
            request_id=request_id,
            prompt_token_ids=list(prompt_token_ids),
        )

    def forward_capture_logits(
        self,
        request_id: str,
        *,
        step_id: int | None = None,
        dispatch_id: int | None = None,
    ) -> DomainForwardTrace:
        state = self._state(request_id)
        logits = self.model.logits(state.context_token_ids)
        local_argmax_token_id = max(range(len(logits)), key=lambda idx: logits[idx])
        return DomainForwardTrace(
            request_id=request_id,
            context_token_ids=list(state.context_token_ids),
            local_argmax_token_id=local_argmax_token_id,
            captured_logits=logits,
        )

    def advance_with_external_tokens(
        self,
        request_id: str,
        token_ids: list[int],
        *,
        finished: bool,
    ) -> DomainCommitTrace:
        state = self._state(request_id)
        if not token_ids:
            raise PassiveExecutionError("token_ids must not be empty")
        new_len = len(state.context_token_ids) + len(token_ids)
        if new_len > self.max_model_len:
            raise PassiveExecutionError(
                f"context exceeds max_model_len: {new_len} > {self.max_model_len}"
            )
        state.context_token_ids.extend(token_ids)
        context_after_commit = list(state.context_token_ids)
        if finished:
            self.requests.pop(request_id, None)
        return DomainCommitTrace(
            request_id=request_id,
            committed_token_ids=list(token_ids),
            local_argmax_token_id=token_ids[-1],
            finished=finished,
            context_token_ids_after_commit=context_after_commit,
        )

    def abort_request(self, request_id: str) -> None:
        self.requests.pop(request_id, None)

    def context_for(self, request_id: str) -> list[int]:
        return list(self._state(request_id).context_token_ids)

    def has_request(self, request_id: str) -> bool:
        return request_id in self.requests

    def close(self) -> None:
        self.requests.clear()

    def open_view(
        self,
        request_id: str,
        prompt_token_ids: tuple[int, ...],
        *,
        cache_salt: str = "",
    ) -> None:
        self.add_request(request_id, list(prompt_token_ids), cache_salt=cache_salt)

    def prepare_target(
        self,
        request_id: str,
        target: RequestTarget,
        *,
        step_id: int,
        dispatch_id: int,
    ) -> DomainTargetExecution:
        self._state(request_id)
        if target.phase == TargetPhase.WARM:
            phase = EnginePhase.WARM_READY
            diff = None
        else:
            phase = EnginePhase.LOGITS_READY
            diff = self.forward_capture_logits(
                request_id,
                step_id=step_id,
                dispatch_id=dispatch_id,
            ).sparse_diff
        computed = target.max_computed_tokens
        return DomainTargetExecution(
            base_phase=phase,
            domain_phase=phase,
            base_num_computed_tokens=computed,
            domain_num_computed_tokens=computed,
            sparse_diff=diff,
        )

    def commit_canonical(
        self,
        request_id: str,
        token_ids: tuple[int, ...],
        *,
        finished: bool,
    ) -> DomainCommitTrace:
        return self.advance_with_external_tokens(
            request_id, list(token_ids), finished=finished
        )

    def abort_view(self, request_id: str) -> None:
        self.abort_request(request_id)

    def _state(self, request_id: str) -> _DomainRequestState:
        try:
            return self.requests[request_id]
        except KeyError as exc:
            raise PassiveExecutionError(f"unknown request: {request_id}") from exc
