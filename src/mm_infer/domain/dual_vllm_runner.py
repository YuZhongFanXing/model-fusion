"""Dual vLLM runner implementing design doc §4.5.

This module implements the Domain Service's dual-model structure:
- base model: untrained base model
- domain model: domain-finetuned model

The runner computes sparse diff as: delta = logits(domain) - logits(base)
"""

from __future__ import annotations

import os
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mm_infer.domain.dual_delta_runner import _effective_vocab_size
from mm_infer.domain.passive_runner import PassiveExecutionError
from mm_infer.domain.runner import (
    DomainCommitTrace,
    DomainForwardTrace,
    DomainRunner,
    DomainTargetBatchItem,
    DomainTargetExecution,
)
from mm_infer.domain.tfs_sparse_diff import (
    build_candidate_ids,
    tail_free_candidate_ids,
    tfs_corrected_sparse_diff,
)
from mm_infer.protocol import (
    EnginePhase,
    RequestTarget,
    SparseDiff,
    TargetPhase,
)


def _positive_int_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return max(1, int(raw_value))
    except ValueError:
        return default


def _capture_logprob_count(capture_logprob_count: int) -> int:
    """Return the fixed first-pass candidate count used by both models."""
    return min(
        capture_logprob_count,
        _positive_int_env("MM_INFER_PHASE1_DOMAIN_TOP_LOGPROBS_LIMIT", 20),
    )


@dataclass(frozen=True)
class DualVllmForwardResult:
    """Result from dual model forward pass."""
    request_id: str
    step_id: int | None
    context_token_ids: list[int]
    base_logits: list[float]
    domain_logits: list[float]
    sparse_diff: SparseDiff
    candidate_token_ids: list[int]
    num_cached_tokens: int | None = None
    num_local_cached_tokens: int | None = None
    num_external_cached_tokens: int | None = None


class DualVllmTrigger:
    """Triggers forward pass on both base and domain vLLM models."""

    def __init__(
        self,
        *,
        base_model: str,
        domain_model: str,
        trace_path: str | Path,
        capture_logprob_count: int,
        max_model_len: int,
        max_num_seqs: int = 1,
        max_num_batched_tokens: int = 1024,
        base_gpu_memory_utilization: float,
        domain_gpu_memory_utilization: float,
        base_tensor_parallel_size: int = 1,
        domain_tensor_parallel_size: int = 1,
        base_cuda_devices: str = "",
        domain_cuda_devices: str = "",
        generated_tokens: int = 1,
        max_logprobs: int = 1,
        enforce_eager: bool = True,
        enable_prefix_caching: bool | None = None,
        project_root: str | Path | None = None,
        tfs_z: float = 0.99,
        entropy_guardrail_log_ratio: float = math.log(3.0),
        excluded_special_token_ids: set[int] | None = None,
        excluded_control_token_ids: set[int] | None = None,
        tokenizer_compatible: bool = True,
    ) -> None:
        self.base_model = base_model
        self.domain_model = domain_model
        self.trace_path = Path(trace_path)
        self.capture_logprob_count = capture_logprob_count
        self.max_model_len = max_model_len
        if max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be positive")
        self.max_num_seqs = max_num_seqs
        if max_num_batched_tokens <= 0:
            raise ValueError("max_num_batched_tokens must be positive")
        self.max_num_batched_tokens = max_num_batched_tokens
        self.base_gpu_memory_utilization = base_gpu_memory_utilization
        self.domain_gpu_memory_utilization = domain_gpu_memory_utilization
        self.base_tensor_parallel_size = base_tensor_parallel_size
        self.domain_tensor_parallel_size = domain_tensor_parallel_size
        self.base_cuda_devices = base_cuda_devices
        self.domain_cuda_devices = domain_cuda_devices
        self.generated_tokens = generated_tokens
        if max_logprobs <= 0:
            raise ValueError("max_logprobs must be positive")
        self.max_logprobs = max_logprobs
        self.enforce_eager = enforce_eager
        self.enable_prefix_caching = enable_prefix_caching
        self.project_root = Path(project_root) if project_root else None
        self.tfs_z = tfs_z
        self.entropy_guardrail_log_ratio = entropy_guardrail_log_ratio
        self.excluded_special_token_ids = set(excluded_special_token_ids or set())
        self.excluded_control_token_ids = set(excluded_control_token_ids or set())
        self.tokenizer_compatible = tokenizer_compatible

        self._base_llm: Any = None
        self._domain_llm: Any = None
        self._sampling_params: Any = None
        self._effective_vocab_size: int | None = None
        self._initialized = False

    def preload(self) -> None:
        """Eagerly load both vLLM models. Call during startup."""
        self._ensure_vllm()

    def run_forward(
        self,
        *,
        request_id: str,
        step_id: int | None,
        dispatch_id: int | None,
        context_token_ids: list[int],
    ) -> DualVllmForwardResult:
        """Run forward on both models and compute sparse diff."""
        self._ensure_vllm()

        base_top_logprobs = self._run_model_top_logprobs(
            llm=self._base_llm,
            context_token_ids=context_token_ids,
            model_type="base",
        )
        domain_top_logprobs = self._run_model_top_logprobs(
            llm=self._domain_llm,
            context_token_ids=context_token_ids,
            model_type="domain",
        )
        candidate_build = build_candidate_ids(
            base_logprobs_by_token=base_top_logprobs,
            domain_logprobs_by_token=domain_top_logprobs,
            effective_vocab_size=self._effective_vocab_size,
            tfs_z=self.tfs_z,
            excluded_special_token_ids=self.excluded_special_token_ids,
            excluded_control_token_ids=self.excluded_control_token_ids,
            tokenizer_compatible=self.tokenizer_compatible,
        )
        candidate_token_ids = list(candidate_build.token_ids)
        if not candidate_token_ids:
            sparse_diff = tfs_corrected_sparse_diff(
                base_logprobs_by_token=base_top_logprobs,
                domain_logprobs_by_token=domain_top_logprobs,
                effective_vocab_size=self._effective_vocab_size,
                tfs_z=self.tfs_z,
                entropy_guardrail_log_ratio=self.entropy_guardrail_log_ratio,
                excluded_special_token_ids=self.excluded_special_token_ids,
                excluded_control_token_ids=self.excluded_control_token_ids,
                tokenizer_compatible=self.tokenizer_compatible,
            )
            return DualVllmForwardResult(
                request_id=request_id,
                step_id=step_id,
                context_token_ids=list(context_token_ids),
                base_logits=[],
                domain_logits=[],
                sparse_diff=sparse_diff,
                candidate_token_ids=[],
            )

        base_logits_by_token = self._run_model_logprobs_for_tokens(
            llm=self._base_llm,
            context_token_ids=context_token_ids,
            token_ids=candidate_token_ids,
            model_type="base",
        )
        domain_logits_by_token = self._run_model_logprobs_for_tokens(
            llm=self._domain_llm,
            context_token_ids=context_token_ids,
            token_ids=candidate_token_ids,
            model_type="domain",
        )
        base_logits = [base_logits_by_token[token_id] for token_id in candidate_token_ids]
        domain_logits = [
            domain_logits_by_token[token_id] for token_id in candidate_token_ids
        ]

        sparse_diff = tfs_corrected_sparse_diff(
            base_logprobs_by_token=base_logits_by_token,
            domain_logprobs_by_token=domain_logits_by_token,
            effective_vocab_size=self._effective_vocab_size,
            tfs_z=self.tfs_z,
            base_tfs_token_ids=(
                tail_free_candidate_ids(base_top_logprobs, z=self.tfs_z)
                & set(candidate_token_ids)
            ),
            domain_tfs_token_ids=(
                tail_free_candidate_ids(domain_top_logprobs, z=self.tfs_z)
                & set(candidate_token_ids)
            ),
            entropy_guardrail_log_ratio=self.entropy_guardrail_log_ratio,
            excluded_special_token_ids=self.excluded_special_token_ids,
            excluded_control_token_ids=self.excluded_control_token_ids,
            tokenizer_compatible=self.tokenizer_compatible,
        )

        return DualVllmForwardResult(
            request_id=request_id,
            step_id=step_id,
            context_token_ids=list(context_token_ids),
            base_logits=base_logits,
            domain_logits=domain_logits,
            sparse_diff=sparse_diff,
            candidate_token_ids=candidate_token_ids,
        )

    def _run_model_top_logprobs(
        self,
        *,
        llm: Any,
        context_token_ids: list[int],
        model_type: str,
    ) -> dict[int, float]:
        """Capture top candidate next-token logprobs from one model."""
        assert llm is not None

        from vllm import SamplingParams

        requested_logprobs = _capture_logprob_count(self.capture_logprob_count)
        sampling_params = SamplingParams(
            max_tokens=self.generated_tokens,
            temperature=0.0,
            logprobs=requested_logprobs,
        )
        outputs = llm.generate(
            [{"prompt_token_ids": list(context_token_ids)}],
            sampling_params,
            use_tqdm=False,
        )
        return self._extract_last_logprobs(outputs)

    def _run_model_logprobs_for_tokens(
        self,
        *,
        llm: Any,
        context_token_ids: list[int],
        token_ids: list[int],
        model_type: str,
    ) -> dict[int, float]:
        """Capture comparable next-token logprobs for a fixed token set."""
        assert llm is not None

        from vllm import SamplingParams

        requested_token_ids = list(dict.fromkeys(int(token_id) for token_id in token_ids))
        if not requested_token_ids:
            raise ValueError("cannot rescore an empty candidate set")

        configured_limit = getattr(
            getattr(getattr(llm, "llm_engine", None), "model_config", None),
            "max_logprobs",
            None,
        )
        if (
            isinstance(configured_limit, int)
            and configured_limit != -1
            and len(requested_token_ids) > configured_limit
        ):
            raise RuntimeError(
                "second-stage candidate set exceeds this vLLM instance's "
                f"max_logprobs: model={model_type} candidates={len(requested_token_ids)} "
                f"max_logprobs={configured_limit}"
            )

        sampling_params = SamplingParams(
            max_tokens=self.generated_tokens,
            temperature=0.0,
            logprobs=len(requested_token_ids),
            logprob_token_ids=requested_token_ids,
        )
        outputs = llm.generate(
            [{"prompt_token_ids": list(context_token_ids)}],
            sampling_params,
            use_tqdm=False,
        )
        logprobs = self._extract_last_logprobs(outputs)
        missing_token_ids = [
            token_id for token_id in requested_token_ids if token_id not in logprobs
        ]
        if missing_token_ids:
            raise RuntimeError(
                "vLLM did not return all requested second-stage candidate "
                f"logprobs: model={model_type} requested={len(requested_token_ids)} "
                f"returned={len(logprobs)} missing={missing_token_ids}"
            )
        return {token_id: logprobs[token_id] for token_id in requested_token_ids}

    @staticmethod
    def _extract_last_logprobs(outputs: object) -> dict[int, float]:
        if not outputs or not outputs[0].outputs:
            return {}
        output = outputs[0].outputs[0]
        raw_logprobs = getattr(output, "logprobs", None)
        if not raw_logprobs:
            return {}
        last_logprobs = raw_logprobs[-1] if raw_logprobs else {}
        captured: dict[int, float] = {}
        for token_id, logprob in dict(last_logprobs).items():
            if hasattr(logprob, "logprob"):
                captured[int(token_id)] = float(logprob.logprob)
            elif isinstance(logprob, (int, float)):
                captured[int(token_id)] = float(logprob)
        return captured

    def _ensure_vllm(self) -> None:
        """Lazy initialization of both vLLM models."""
        if self._initialized:
            return

        if os.getenv("VLLM_USE_V2_MODEL_RUNNER", "0") not in {"", "0"}:
            raise RuntimeError(
                "dual-vllm candidate rescoring requires vLLM's V1 model runner; "
                "VLLM_USE_V2_MODEL_RUNNER must be unset or 0"
            )

        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("VLLM_USE_V1", "1")

        if self.project_root is not None:
            os.environ["MM_INFER_PHASE1_PROJECT_ROOT"] = str(self.project_root)
            os.environ.setdefault(
                "HF_HOME",
                str(self.project_root / ".cache" / "huggingface"),
            )

        from vllm import LLM, SamplingParams

        max_rescore_logprobs = max(
            self.max_logprobs,
            2 * _capture_logprob_count(self.capture_logprob_count),
        )

        # Load base model
        base_kwargs: dict[str, Any] = {
            "model": self.base_model,
            "tensor_parallel_size": self.base_tensor_parallel_size,
            "max_model_len": self.max_model_len,
            "max_num_seqs": self.max_num_seqs,
            "gpu_memory_utilization": self.base_gpu_memory_utilization,
            "enforce_eager": self.enforce_eager,
            "max_logprobs": max_rescore_logprobs,
        }
        if self.base_cuda_devices:
            os.environ["CUDA_VISIBLE_DEVICES"] = self.base_cuda_devices
        if self.enable_prefix_caching is not None:
            base_kwargs["enable_prefix_caching"] = self.enable_prefix_caching

        self._base_llm = LLM(**base_kwargs)

        # Load domain model (may need different GPU)
        domain_kwargs: dict[str, Any] = {
            "model": self.domain_model,
            "tensor_parallel_size": self.domain_tensor_parallel_size,
            "max_model_len": self.max_model_len,
            "max_num_seqs": self.max_num_seqs,
            "gpu_memory_utilization": self.domain_gpu_memory_utilization,
            "enforce_eager": self.enforce_eager,
            "max_logprobs": max_rescore_logprobs,
        }
        if self.domain_cuda_devices:
            os.environ["CUDA_VISIBLE_DEVICES"] = self.domain_cuda_devices
        if self.enable_prefix_caching is not None:
            domain_kwargs["enable_prefix_caching"] = self.enable_prefix_caching

        self._domain_llm = LLM(**domain_kwargs)

        self._sampling_params = SamplingParams(
            max_tokens=self.generated_tokens,
            temperature=0.0,
        )

        base_tokenizer = self._base_llm.get_tokenizer()
        domain_tokenizer = self._domain_llm.get_tokenizer()
        self._effective_vocab_size = _effective_vocab_size(
            base_vocab_size=len(base_tokenizer),
            domain_vocab_size=len(domain_tokenizer),
        )

        self._initialized = True

    def close(self) -> None:
        """Clean up both models."""
        for llm in [self._base_llm, self._domain_llm]:
            if llm is not None:
                engine = getattr(llm, "llm_engine", None)
                engine_core = getattr(engine, "engine_core", None)
                shutdown_fn = getattr(engine_core, "shutdown", None)
                if callable(shutdown_fn):
                    shutdown_fn()

        self._base_llm = None
        self._domain_llm = None
        self._sampling_params = None
        self._initialized = False


class DualVllmDomainRunner(DomainRunner):
    """Domain runner with dual vLLM models (base + domain) for computing sparse diff.

    This implements design doc §4.5:
    - base model: untrained base model
    - domain model: domain-finetuned model
    - delta = logits(domain) - logits(base)
    """

    def __init__(
        self,
        *,
        trigger: DualVllmTrigger,
        max_model_len: int,
    ) -> None:
        self.trigger = trigger
        self.max_model_len = max_model_len
        self.contexts: dict[str, list[int]] = {}

    def preload(self) -> None:
        """Eagerly load both vLLM models. Call during startup."""
        self.trigger.preload()

    def add_request(
        self,
        request_id: str,
        prompt_token_ids: list[int],
        *,
        cache_salt: str = "",
    ) -> None:
        if request_id in self.contexts:
            raise PassiveExecutionError(f"duplicate request: {request_id}")
        if not prompt_token_ids:
            raise PassiveExecutionError("prompt_token_ids must not be empty")
        if len(prompt_token_ids) > self.max_model_len:
            raise PassiveExecutionError(
                f"prompt exceeds max_model_len: {len(prompt_token_ids)} > {self.max_model_len}"
            )
        self.contexts[request_id] = list(prompt_token_ids)
        open_request = getattr(self.trigger, "open_request", None)
        if callable(open_request):
            try:
                open_request(
                    request_id,
                    list(prompt_token_ids),
                    cache_salt=cache_salt,
                )
            except Exception:
                self.contexts.pop(request_id, None)
                raise

    def forward_capture_logits(
        self,
        request_id: str,
        *,
        step_id: int | None = None,
        dispatch_id: int | None = None,
    ) -> DomainForwardTrace:
        if request_id not in self.contexts:
            raise PassiveExecutionError(f"unknown request: {request_id}")

        context = list(self.contexts[request_id])

        try:
            result = self.trigger.run_forward(
                request_id=request_id,
                step_id=step_id,
                dispatch_id=dispatch_id,
                context_token_ids=context,
            )
        except Exception as exc:
            raise PassiveExecutionError(
                f"Dual vLLM forward failed for request={request_id} "
                f"step_id={step_id}: {exc}"
            ) from exc

        return DomainForwardTrace(
            request_id=request_id,
            context_token_ids=context,
            local_argmax_token_id=(
                result.sparse_diff.token_ids[0] if result.sparse_diff.token_ids else -1
            ),
            captured_logits=[],  # Not storing full logits for efficiency
            sparse_diff=result.sparse_diff,
            num_cached_tokens_total=result.num_cached_tokens,
            num_local_cached_tokens=result.num_local_cached_tokens,
            num_external_cached_tokens=result.num_external_cached_tokens,
        )

    def advance_with_external_tokens(
        self,
        request_id: str,
        token_ids: list[int],
        *,
        finished: bool,
    ) -> DomainCommitTrace:
        if request_id not in self.contexts:
            raise PassiveExecutionError(f"unknown request: {request_id}")
        if not token_ids:
            raise PassiveExecutionError("token_ids must not be empty")

        new_len = len(self.contexts[request_id]) + len(token_ids)
        if new_len > self.max_model_len:
            raise PassiveExecutionError(
                f"context exceeds max_model_len: {new_len} > {self.max_model_len}"
            )

        apply_external_tokens = getattr(self.trigger, "apply_external_tokens", None)
        if callable(apply_external_tokens):
            apply_external_tokens(request_id, list(token_ids), finished=finished)
        self.contexts[request_id].extend(token_ids)
        context_after_commit = list(self.contexts[request_id])

        if finished:
            self.contexts.pop(request_id, None)
            release_request = getattr(self.trigger, "release_request", None)
            if callable(release_request):
                release_request(request_id)

        return DomainCommitTrace(
            request_id=request_id,
            committed_token_ids=list(token_ids),
            local_argmax_token_id=token_ids[-1],
            finished=finished,
            context_token_ids_after_commit=context_after_commit,
        )

    def abort_request(self, request_id: str) -> None:
        self.contexts.pop(request_id, None)
        abort_request = getattr(self.trigger, "abort_request", None)
        if callable(abort_request):
            abort_request(request_id)
        release_request = getattr(self.trigger, "release_request", None)
        if callable(release_request):
            release_request(request_id)

    def context_for(self, request_id: str) -> list[int]:
        try:
            return list(self.contexts[request_id])
        except KeyError as exc:
            raise PassiveExecutionError(f"unknown request: {request_id}") from exc

    def has_request(self, request_id: str) -> bool:
        return request_id in self.contexts

    def performance_snapshot(self) -> dict[str, object]:
        snapshot = getattr(self.trigger, "performance_snapshot", None)
        if not callable(snapshot):
            return {}
        return snapshot()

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
        prepare_target = getattr(self.trigger, "prepare_target", None)
        if callable(prepare_target):
            return prepare_target(
                request_id,
                target,
                step_id=step_id,
                dispatch_id=dispatch_id,
            )
        if target.phase == TargetPhase.WARM:
            return DomainTargetExecution(
                base_phase=EnginePhase.WARMING,
                domain_phase=EnginePhase.WARMING,
                base_num_computed_tokens=0,
                domain_num_computed_tokens=0,
            )
        trace = self.forward_capture_logits(
            request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
        )
        computed = target.max_computed_tokens
        local = int(trace.num_local_cached_tokens or 0)
        external = int(trace.num_external_cached_tokens or 0)
        enabled = bool(trace.prefix_cache_enabled or local or external)
        return DomainTargetExecution(
            base_phase=EnginePhase.LOGITS_READY,
            domain_phase=EnginePhase.LOGITS_READY,
            base_num_computed_tokens=computed,
            domain_num_computed_tokens=computed,
            sparse_diff=trace.sparse_diff,
            base_prefix_cache_enabled=enabled,
            base_num_local_cached_tokens=local,
            base_num_external_cached_tokens=external,
            domain_prefix_cache_enabled=enabled,
            domain_num_local_cached_tokens=local,
            domain_num_external_cached_tokens=external,
        )

    def prepare_target_batch(
        self,
        items: list[DomainTargetBatchItem],
    ) -> dict[str, DomainTargetExecution | Exception]:
        prepare_target_batch = getattr(self.trigger, "prepare_target_batch", None)
        if callable(prepare_target_batch):
            return prepare_target_batch(items)
        results: dict[str, DomainTargetExecution | Exception] = {}
        for item in items:
            try:
                results[item.request_id] = self.prepare_target(
                    item.request_id,
                    item.target,
                    step_id=item.step_id,
                    dispatch_id=item.dispatch_id,
                )
            except Exception as exc:
                results[item.request_id] = exc
        return results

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

    def close(self) -> None:
        self.contexts.clear()
        if self.trigger is not None:
            self.trigger.close()
