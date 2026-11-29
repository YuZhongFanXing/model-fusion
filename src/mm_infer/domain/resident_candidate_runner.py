from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Callable, TypeVar

from mm_infer.domain.dual_delta_runner import _effective_vocab_size
from mm_infer.domain.dual_vllm_runner import DualVllmForwardResult, DualVllmTrigger
from mm_infer.domain.dual_vllm_worker import DualVllmWorker, WorkerConfig
from mm_infer.domain.worker_process import receive_worker_frames
from mm_infer.domain.runner import DomainTargetBatchItem, DomainTargetExecution
from mm_infer.domain.rescore_integrity import require_complete_rescore
from mm_infer.domain.tfs_sparse_diff import build_candidate_ids, tfs_corrected_sparse_diff
from mm_infer.observability import performance_recorder
from mm_infer.protocol import (
    EnginePhase,
    RequestTarget,
    SparseDiff,
    TargetPhase,
    VerificationDiffBundle,
    VerificationDiffPosition,
    VerificationPositionKind,
    stable_token_sequence_hash,
)


LeftT = TypeVar("LeftT")
RightT = TypeVar("RightT")


def _target_debug(event: str, **fields: object) -> None:
    if os.getenv("MM_INFER_PHASE2_TARGET_DEBUG") != "1":
        return
    import json

    print(
        json.dumps(
            {"event": event, "monotonic_s": time.monotonic(), **fields},
            ensure_ascii=True,
            sort_keys=True,
        ),
        flush=True,
    )


@dataclass(frozen=True)
class ResidentCandidateTiming:
    first_forward_s: float
    candidate_merge_s: float
    candidate_gather_s: float
    sparse_diff_s: float
    total_s: float


def validated_shared_cached_tokens(
    base_cached_tokens: int | None,
    domain_cached_tokens: int | None,
) -> int | None:
    if base_cached_tokens is None or domain_cached_tokens is None:
        return None
    if base_cached_tokens != domain_cached_tokens:
        raise RuntimeError(
            "Base/Domain prefix cache boundary mismatch: "
            f"base={base_cached_tokens}, domain={domain_cached_tokens}"
        )
    return base_cached_tokens


def _prefill_only_result(
    *,
    request_id: str,
    step_id: int,
    context_token_ids: list[int],
) -> DualVllmForwardResult:
    return DualVllmForwardResult(
        request_id=request_id,
        step_id=step_id,
        context_token_ids=context_token_ids,
        base_logits=[],
        domain_logits=[],
        sparse_diff=SparseDiff(
            mode="tfs_corrected_delta",
            score_space="log_probs",
            token_ids=[],
            deltas=[],
            mask_token_count=0,
            payload_bytes=0,
            early_exit_reason="prefill_only",
        ),
        candidate_token_ids=[],
    )


class ResidentCandidateTrigger(DualVllmTrigger):
    """Run Base and Domain once and gather their common candidates on GPU."""

    def __init__(
        self,
        *,
        speculative_enabled: bool = False,
        speculative_method: str = "ngram_gpu",
        num_speculative_tokens: int = 3,
        speculative_token_tree: str | None = None,
        prompt_lookup_min: int = 2,
        prompt_lookup_max: int = 5,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self.speculative_enabled = bool(speculative_enabled)
        self.speculative_method = str(speculative_method)
        self.num_speculative_tokens = int(num_speculative_tokens)
        self.speculative_token_tree = speculative_token_tree
        self.prompt_lookup_min = int(prompt_lookup_min)
        self.prompt_lookup_max = int(prompt_lookup_max)
        self._base_worker: DualVllmWorker | None = None
        self._domain_worker: DualVllmWorker | None = None
        self._initial_cached_tokens: dict[str, int | None] = {}
        self._pending_generations: dict[str, tuple[int, int]] = {}
        self._pending_batch_request_ids: tuple[str, ...] = ()
        self._pending_batch_resolved: set[str] = set()
        self.last_timing: ResidentCandidateTiming | None = None

    @staticmethod
    def _target_phase(
        target: RequestTarget,
        has_logits: bool,
        progress: dict[str, object],
    ) -> EnginePhase:
        if has_logits:
            return EnginePhase.LOGITS_READY
        if int(progress["num_computed_tokens"]) >= target.max_computed_tokens:
            return EnginePhase.WARM_READY
        return EnginePhase.WARMING

    def _target_worker_payload(
        self,
        items: list[DomainTargetBatchItem],
    ) -> dict[str, object]:
        return {
            "operation": "target_step",
            "request_ids": [item.request_id for item in items],
            "targets": [
                {
                    "request_id": item.request_id,
                    "phase": item.target.phase.value,
                    "max_computed_tokens": item.target.max_computed_tokens,
                    "target_epoch": item.target.target_epoch,
                    "proposal_token_ids": list(item.target.proposal_token_ids),
                    "proposal_hash": item.target.proposal_hash,
                }
                for item in items
            ],
        }

    def prepare_target(
        self,
        request_id: str,
        target: RequestTarget,
        *,
        step_id: int,
        dispatch_id: int,
    ) -> DomainTargetExecution:
        item = DomainTargetBatchItem(request_id, target, step_id, dispatch_id)
        result = self.prepare_target_batch([item])[request_id]
        if isinstance(result, Exception):
            raise result
        return result

    def prepare_target_batch(
        self,
        items: list[DomainTargetBatchItem],
    ) -> dict[str, DomainTargetExecution | Exception]:
        if not items:
            return {}
        request_ids = [item.request_id for item in items]
        if len(set(request_ids)) != len(request_ids):
            raise ValueError("target batch requires unique request IDs")
        self._ensure_vllm()
        _target_debug(
            "target_batch_prepare_start",
            items=[
                {
                    "request_id": item.request_id,
                    "phase": item.target.phase.value,
                    "target_epoch": item.target.target_epoch,
                    "max_computed_tokens": item.target.max_computed_tokens,
                    "step_id": item.step_id,
                    "dispatch_id": item.dispatch_id,
                }
                for item in items
            ],
        )
        payload = self._target_worker_payload(items)
        if self._pending_generations:
            raise RuntimeError("previous target batch has uncommitted requests")
        workers = {"base": self._worker("base"), "domain": self._worker("domain")}
        logits_ids = [item.request_id for item in items if item.target.phase != TargetPhase.WARM]
        for worker in workers.values():
            if logits_ids:
                worker.start_gate(payload, request_ids=logits_ids, top_k=self.max_logprobs)
            else:
                worker.begin(payload)
        recorder = performance_recorder()
        started = time.perf_counter()

        def record_ready(label: str) -> None:
            if recorder is not None:
                duration_ms = (time.perf_counter() - started) * 1000.0
                for item in items:
                    recorder.record_span(
                        f"{label}_target_forward", duration_ms,
                        request_id=item.request_id, step_id=item.step_id,
                        dispatch_id=item.dispatch_id,
                    )

        frames = receive_worker_frames(workers, captures=bool(logits_ids), on_ready=record_ready)
        base, domain = frames["base"], frames["domain"]
        self._pending_batch_request_ids = tuple(logits_ids)
        self._pending_batch_resolved.clear()
        base_progress_by_request = dict(base["progress_by_request"])
        domain_progress_by_request = dict(domain["progress_by_request"])
        base_cache_by_request = dict(base["cache_stats_by_request"])
        domain_cache_by_request = dict(domain["cache_stats_by_request"])
        base_logits_ids = set(base.get("logits_request_ids", ()))
        domain_logits_ids = set(domain.get("logits_request_ids", ()))
        results: dict[str, DomainTargetExecution | Exception] = {}
        for item in items:
            request_id = item.request_id
            target = item.target
            base_progress = dict(base_progress_by_request[request_id])
            domain_progress = dict(domain_progress_by_request[request_id])
            base_cache = dict(base_cache_by_request[request_id])
            domain_cache = dict(domain_cache_by_request[request_id])
            base_ready = request_id in base_logits_ids
            domain_ready = request_id in domain_logits_ids
            base_phase = self._target_phase(target, base_ready, base_progress)
            domain_phase = self._target_phase(target, domain_ready, domain_progress)
            sparse_diff: SparseDiff | None = None
            verification_bundle: VerificationDiffBundle | None = None
            try:
                if base_ready and domain_ready:
                    verification_bundle = self._target_verification_bundle(
                        item,
                        base_generation=int(base["generation"]),
                        domain_generation=int(domain["generation"]),
                    )
                    sparse_diff = verification_bundle.positions[0].sparse_diff
                results[request_id] = DomainTargetExecution(
                    base_phase=base_phase,
                    domain_phase=domain_phase,
                    base_num_computed_tokens=int(base_progress["num_computed_tokens"]),
                    domain_num_computed_tokens=int(
                        domain_progress["num_computed_tokens"]
                    ),
                    sparse_diff=sparse_diff,
                    verification_bundle=verification_bundle,
                    base_progress_epoch=int(base_progress["progress_epoch"]),
                    domain_progress_epoch=int(domain_progress["progress_epoch"]),
                    base_prefix_cache_enabled=bool(
                        base_cache["prefix_cache_enabled"]
                    ),
                    base_num_local_cached_tokens=int(
                        base_cache["num_local_cached_tokens"]
                    ),
                    base_num_external_cached_tokens=int(
                        base_cache["num_external_cached_tokens"]
                    ),
                    domain_prefix_cache_enabled=bool(
                        domain_cache["prefix_cache_enabled"]
                    ),
                    domain_num_local_cached_tokens=int(
                        domain_cache["num_local_cached_tokens"]
                    ),
                    domain_num_external_cached_tokens=int(
                        domain_cache["num_external_cached_tokens"]
                    ),
                )
            except Exception as exc:
                results[request_id] = exc
            _target_debug(
                "target_batch_item_finish",
                request_id=request_id,
                base_phase=base_phase.value,
                domain_phase=domain_phase.value,
                base_num_local_cached_tokens=int(
                    base_cache["num_local_cached_tokens"]
                ),
                base_num_external_cached_tokens=int(
                    base_cache["num_external_cached_tokens"]
                ),
                domain_num_local_cached_tokens=int(
                    domain_cache["num_local_cached_tokens"]
                ),
                domain_num_external_cached_tokens=int(
                    domain_cache["num_external_cached_tokens"]
                ),
                has_diff=sparse_diff is not None,
                error=(
                    f"{type(results[request_id]).__name__}: {results[request_id]}"
                    if isinstance(results[request_id], Exception)
                    else ""
                ),
            )
        return results

    def _target_verification_bundle(
        self,
        item: DomainTargetBatchItem,
        *,
        base_generation: int,
        domain_generation: int,
    ) -> VerificationDiffBundle:
        proposal = item.target.proposal_token_ids
        positions = tuple(
            VerificationDiffPosition(
                position_index=position_index,
                position_kind=(
                    VerificationPositionKind.BONUS
                    if position_index == len(proposal)
                    else VerificationPositionKind.TARGET
                ),
                prefix_hash=stable_token_sequence_hash(
                    proposal[:position_index]
                ),
                sparse_diff=self._target_sparse_diff(
                    item.request_id,
                    base_generation,
                    domain_generation,
                    position_index=position_index,
                    step_id=item.step_id,
                    dispatch_id=item.dispatch_id,
                ),
            )
            for position_index in range(len(proposal) + 1)
        )
        recorder = performance_recorder()
        if recorder is not None:
            for position in positions:
                diff = position.sparse_diff
                recorder.record_diff(
                    request_id=item.request_id, step_id=item.step_id,
                    dispatch_id=item.dispatch_id,
                    mask_size=diff.mask_token_count,
                    payload_bytes=diff.payload_bytes,
                    empty_diff=not diff.token_ids,
                    early_exit_reason=diff.early_exit_reason,
                )
        self._pending_generations[item.request_id] = (
            base_generation,
            domain_generation,
        )
        return VerificationDiffBundle(
            canonical=item.target.canonical,
            dispatch_id=item.dispatch_id,
            proposal_token_ids=proposal,
            proposal_hash=item.target.proposal_hash,
            positions=positions,
        )

    def _target_sparse_diff(
        self,
        request_id: str,
        base_generation: int,
        domain_generation: int,
        *,
        position_index: int = 0,
        step_id: int = 0,
        dispatch_id: int = 0,
    ) -> SparseDiff:
        recorder = performance_recorder()
        started = time.perf_counter() if recorder is not None else 0.0
        base_mask, domain_mask = self._run_pair(
            lambda: self._tfs_mask(
                "base", request_id, base_generation, position_index
            ),
            lambda: self._tfs_mask(
                "domain", request_id, domain_generation, position_index
            ),
        )
        _target_debug(
            "target_masks_ready",
            request_id=request_id,
            base_mask_count=len(base_mask),
            domain_mask_count=len(domain_mask),
            position_index=position_index,
        )
        masks_finished = time.perf_counter() if recorder is not None else 0.0
        candidates = sorted(base_mask | domain_mask)
        if self._effective_vocab_size is not None:
            candidates = [
                token for token in candidates if token < self._effective_vocab_size
            ]
        candidates = [
            token
            for token in candidates
            if token not in self.excluded_special_token_ids
            and token not in self.excluded_control_token_ids
        ]
        merge_finished = time.perf_counter() if recorder is not None else 0.0
        base_scores, domain_scores = self._run_pair(
            lambda: self._gather(
                "base",
                request_id,
                candidates,
                base_generation,
                position_index,
            ),
            lambda: self._gather(
                "domain",
                request_id,
                candidates,
                domain_generation,
                position_index,
            ),
        )
        _target_debug(
            "target_gather_ready",
            request_id=request_id,
            candidate_count=len(candidates),
            position_index=position_index,
        )
        gather_finished = time.perf_counter() if recorder is not None else 0.0
        require_complete_rescore(candidates, base_scores, domain_scores)
        sparse_diff = tfs_corrected_sparse_diff(
            base_logprobs_by_token=base_scores,
            domain_logprobs_by_token=domain_scores,
            effective_vocab_size=self._effective_vocab_size,
            tfs_z=self.tfs_z,
            base_tfs_token_ids=base_mask & set(candidates),
            domain_tfs_token_ids=domain_mask & set(candidates),
            entropy_guardrail_log_ratio=self.entropy_guardrail_log_ratio,
            excluded_special_token_ids=self.excluded_special_token_ids,
            excluded_control_token_ids=self.excluded_control_token_ids,
            tokenizer_compatible=self.tokenizer_compatible,
        )
        _target_debug(
            "target_diff_ready",
            request_id=request_id,
            position_index=position_index,
            mask_token_count=sparse_diff.mask_token_count,
            payload_bytes=sparse_diff.payload_bytes,
        )
        if recorder is not None:
            for name, elapsed_s in (
                ("tfs_masks", masks_finished - started),
                ("candidate_merge", merge_finished - masks_finished),
                ("candidate_gather", gather_finished - merge_finished),
                ("sparse_diff", time.perf_counter() - gather_finished),
            ):
                recorder.record_span(
                    name, elapsed_s * 1000.0, request_id=request_id,
                    step_id=step_id, dispatch_id=dispatch_id,
                )
        return sparse_diff

    def _run_pair(
        self,
        left: Callable[[], LeftT],
        right: Callable[[], RightT],
    ) -> tuple[LeftT, RightT]:
        return left(), right()

    def _ensure_vllm(self) -> None:
        if self._initialized:
            return
        if os.getenv("VLLM_USE_V2_MODEL_RUNNER", "0") not in {"", "0"}:
            raise RuntimeError("resident candidate gather requires vLLM's V1 runner")
        if not self.base_cuda_devices or not self.domain_cuda_devices:
            raise RuntimeError("optimized dual workers require explicit Base and Domain devices")

        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        runtime_dir = self.trace_path.parent
        nonce = f"{os.getpid()}-{time.time_ns()}"
        project_root = str(self.project_root or Path.cwd())
        def config(name: str, model: str, devices: str, memory: float, tensor_parallel_size: int) -> WorkerConfig:
            return WorkerConfig(
                name=name,
                model=model,
                device_selector=devices,
                max_model_len=self.max_model_len,
                max_num_seqs=self.max_num_seqs,
                max_num_batched_tokens=self.max_num_batched_tokens,
                gpu_memory_utilization=memory,
                tensor_parallel_size=tensor_parallel_size,
                max_logprobs=self.max_logprobs,
                enable_prefix_caching=bool(self.enable_prefix_caching),
                enforce_eager=self.enforce_eager,
                project_root=project_root,
                speculative_enabled=self.speculative_enabled,
                speculative_method=self.speculative_method,
                num_speculative_tokens=self.num_speculative_tokens,
                speculative_token_tree=self.speculative_token_tree,
                prompt_lookup_min=self.prompt_lookup_min,
                prompt_lookup_max=self.prompt_lookup_max,
            )

        base_config = config(
            "base",
            self.base_model,
            self.base_cuda_devices,
            self.base_gpu_memory_utilization,
            self.base_tensor_parallel_size,
        )
        domain_config = config(
            "domain",
            self.domain_model,
            self.domain_cuda_devices,
            self.domain_gpu_memory_utilization,
            self.domain_tensor_parallel_size,
        )
        loaded_workers: dict[str, DualVllmWorker] = {}
        if self.base_cuda_devices == self.domain_cuda_devices:
            # vLLM's memory profiler assumes other processes on the device do
            # not change allocation while it runs. Initialize colocated
            # engines serially so each profile observes a stable peer budget.
            base_pending = DualVllmWorker.launch(base_config)
            domain_pending = None
            try:
                loaded_workers["base"] = base_pending.wait_ready()
                domain_pending = DualVllmWorker.launch(domain_config)
                loaded_workers["domain"] = domain_pending.wait_ready()
            except BaseException:
                for worker in loaded_workers.values():
                    worker.close()
                base_pending.close()
                if domain_pending is not None:
                    domain_pending.close()
                raise
        else:
            base_pending = DualVllmWorker.launch(base_config)
            try:
                domain_pending = DualVllmWorker.launch(domain_config)
            except BaseException:
                base_pending.close()
                raise
            load_error: BaseException | None = None
            try:
                loaded_workers["base"] = base_pending.wait_ready()
            except BaseException as exc:
                load_error = exc
            if load_error is None:
                try:
                    loaded_workers["domain"] = domain_pending.wait_ready()
                except BaseException as exc:
                    load_error = exc
            if load_error is not None:
                for worker in loaded_workers.values():
                    worker.close()
                base_pending.close()
                domain_pending.close()
                raise load_error
        self._base_worker = loaded_workers["base"]
        self._domain_worker = loaded_workers["domain"]
        self._effective_vocab_size = _effective_vocab_size(
            base_vocab_size=self._base_worker.vocab_size,
            domain_vocab_size=self._domain_worker.vocab_size,
        )
        self._initialized = True

    def _worker(self, model_type: str) -> DualVllmWorker:
        worker = self._base_worker if model_type == "base" else self._domain_worker
        if worker is None:
            raise RuntimeError(f"{model_type} worker is not initialized")
        return worker

    def open_request(
        self,
        request_id: str,
        prompt_token_ids: list[int],
        *,
        cache_salt: str = "",
    ) -> None:
        self._ensure_vllm()
        self._run_pair(
            lambda: self._worker("base").request(
                {
                    "operation": "open_request",
                    "request_id": request_id,
                    "prompt_token_ids": prompt_token_ids,
                    "cache_salt": cache_salt,
                }
            ),
            lambda: self._worker("domain").request(
                {
                    "operation": "open_request",
                    "request_id": request_id,
                    "prompt_token_ids": prompt_token_ids,
                    "cache_salt": cache_salt,
                }
            ),
        )

    def _tfs_mask(
        self,
        model_type: str,
        request_id: str,
        generation: int,
        position_index: int = 0,
    ) -> set[int]:
        worker = self._worker(model_type)
        worker.gate_send({"type": "query", "operation": "tfs", "request_id": request_id, "generation": generation, "position_index": position_index, "z": self.tfs_z})
        response = worker.gate_recv()
        if int(response["generation"]) != generation:
            raise RuntimeError(f"{model_type} worker returned the wrong generation")
        if response["request_id"] != request_id:
            raise RuntimeError(f"{model_type} worker returned the wrong request row")
        return {int(token) for token in response["tfs_token_ids"]}

    def _gather(
        self,
        model_type: str,
        request_id: str,
        token_ids: list[int],
        generation: int,
        position_index: int = 0,
    ) -> dict[int, float]:
        worker = self._worker(model_type)
        worker.gate_send({"type": "query", "operation": "gather", "request_id": request_id, "token_ids": token_ids, "generation": generation, "position_index": position_index})
        response = worker.gate_recv()
        if int(response["generation"]) != generation:
            raise RuntimeError(
                f"{model_type} resident generation mismatch: "
                f"expected={generation} actual={response['generation']}"
            )
        return {int(token): float(value) for token, value in response["logprobs"].items()}

    def run_forward(
        self,
        *,
        request_id: str,
        step_id: int | None,
        dispatch_id: int | None,
        context_token_ids: list[int],
    ) -> DualVllmForwardResult:
        result = self.run_batch(
            [
                {
                    "request_id": request_id,
                    "step_id": int(step_id or 0),
                    "dispatch_id": int(dispatch_id or 0),
                    "batch_index": 0,
                    "expects_diff": True,
                    "context_token_ids": list(context_token_ids),
                }
            ]
        )
        return result[request_id]

    def run_batch(
        self,
        items: list[dict[str, object]],
    ) -> dict[str, DualVllmForwardResult]:
        self._ensure_vllm()
        if not items:
            return {}
        ordered = sorted(items, key=lambda item: int(item["batch_index"]))
        request_ids = [str(item["request_id"]) for item in ordered]
        if len(set(request_ids)) != len(request_ids):
            raise RuntimeError("resident batch request IDs must be unique")
        if self._pending_generations:
            raise RuntimeError(
                "previous resident batch has uncommitted requests: "
                f"{sorted(self._pending_generations)}"
            )

        total_started = time.perf_counter()
        first_started = time.perf_counter()
        self._run_pair(
            lambda: self._worker("base").request(
                {"operation": "launch_batch", "request_ids": request_ids}
            ),
            lambda: self._worker("domain").request(
                {"operation": "launch_batch", "request_ids": request_ids}
            ),
        )
        workers = {"base": self._worker("base"), "domain": self._worker("domain")}
        for worker in workers.values():
            worker.start_gate(
                {"operation": "wait_batch", "request_ids": request_ids},
                request_ids=request_ids, top_k=self.max_logprobs,
            )
        captures = receive_worker_frames(workers, captures=True)
        base_batch, domain_batch = captures["base"], captures["domain"]
        self._pending_batch_request_ids = tuple(request_ids)
        self._pending_batch_resolved.clear()
        first_s = time.perf_counter() - first_started
        if bool(base_batch["has_logits"]) != bool(domain_batch["has_logits"]):
            raise RuntimeError("Base/Domain batch sampling boundary mismatch")
        if not base_batch["has_logits"]:
            if any(bool(item["expects_diff"]) for item in ordered):
                raise RuntimeError("generate batch completed without resident logits")
            return {
                request_id: _prefill_only_result(
                    request_id=request_id,
                    step_id=int(item["step_id"]),
                    context_token_ids=list(item["context_token_ids"]),
                )
                for request_id, item in zip(request_ids, ordered)
            }
        if set(base_batch["request_ids"]) != set(request_ids):
            raise RuntimeError("Base resident request set mismatch")
        if set(domain_batch["request_ids"]) != set(request_ids):
            raise RuntimeError("Domain resident request set mismatch")
        base_generation = int(base_batch["generation"])
        domain_generation = int(domain_batch["generation"])

        merge_s = 0.0
        gather_s = 0.0
        diff_s = 0.0
        results: dict[str, DualVllmForwardResult] = {}
        for request_id, item in zip(request_ids, ordered):
            if not bool(item["expects_diff"]):
                results[request_id] = _prefill_only_result(
                    request_id=request_id,
                    step_id=int(item["step_id"]),
                    context_token_ids=list(item["context_token_ids"]),
                )
                self._worker("base").gate_send({"type": "resolve", "generation": base_generation, "tokens_by_request": {request_id: None}})
                self._worker("domain").gate_send({"type": "resolve", "generation": domain_generation, "tokens_by_request": {request_id: None}})
                self._pending_batch_resolved.add(request_id)
                if set(self._pending_batch_request_ids) == self._pending_batch_resolved:
                    self._worker("base").complete()
                    self._worker("domain").complete()
                    self._pending_batch_request_ids = ()
                    self._pending_batch_resolved.clear()
                continue
            base_mask, domain_mask = self._run_pair(
                lambda request_id=request_id: self._tfs_mask(
                    "base", request_id, base_generation
                ),
                lambda request_id=request_id: self._tfs_mask(
                    "domain", request_id, domain_generation
                ),
            )
            merge_started = time.perf_counter()
            candidates = sorted(base_mask | domain_mask)
            if self._effective_vocab_size is not None:
                candidates = [
                    token for token in candidates if token < self._effective_vocab_size
                ]
            candidates = [
                token
                for token in candidates
                if token not in self.excluded_special_token_ids
                and token not in self.excluded_control_token_ids
            ]
            merge_s += time.perf_counter() - merge_started
            gather_started = time.perf_counter()
            base_scores, domain_scores = self._run_pair(
                lambda request_id=request_id, candidates=candidates: self._gather(
                    "base", request_id, candidates, base_generation
                ),
                lambda request_id=request_id, candidates=candidates: self._gather(
                    "domain", request_id, candidates, domain_generation
                ),
            )
            gather_s += time.perf_counter() - gather_started
            require_complete_rescore(candidates, base_scores, domain_scores)
            diff_started = time.perf_counter()
            sparse_diff = tfs_corrected_sparse_diff(
                base_logprobs_by_token=base_scores,
                domain_logprobs_by_token=domain_scores,
                effective_vocab_size=self._effective_vocab_size,
                tfs_z=self.tfs_z,
                base_tfs_token_ids=base_mask & set(candidates),
                domain_tfs_token_ids=domain_mask & set(candidates),
                entropy_guardrail_log_ratio=self.entropy_guardrail_log_ratio,
                excluded_special_token_ids=self.excluded_special_token_ids,
                excluded_control_token_ids=self.excluded_control_token_ids,
                tokenizer_compatible=self.tokenizer_compatible,
            )
            diff_s += time.perf_counter() - diff_started
            observed_cache = validated_shared_cached_tokens(
                (self._worker("base").last_num_cached_tokens_by_request or {}).get(
                    request_id
                ),
                (self._worker("domain").last_num_cached_tokens_by_request or {}).get(
                    request_id
                ),
            )
            cached_tokens = self._initial_cached_tokens.setdefault(
                request_id, observed_cache
            )
            self._pending_generations[request_id] = (
                base_generation,
                domain_generation,
            )
            results[request_id] = DualVllmForwardResult(
                request_id=request_id,
                step_id=int(item["step_id"]),
                context_token_ids=list(item["context_token_ids"]),
                base_logits=[base_scores[token] for token in candidates],
                domain_logits=[domain_scores[token] for token in candidates],
                sparse_diff=sparse_diff,
                candidate_token_ids=candidates,
                num_cached_tokens=cached_tokens,
                num_local_cached_tokens=cached_tokens,
                num_external_cached_tokens=0 if cached_tokens is not None else None,
            )
        self.last_timing = ResidentCandidateTiming(
            first_forward_s=first_s,
            candidate_merge_s=merge_s,
            candidate_gather_s=gather_s,
            sparse_diff_s=diff_s,
            total_s=time.perf_counter() - total_started,
        )
        recorder = performance_recorder()
        if recorder is not None:
            batch_spans = {
                "domain_worker_forward": first_s,
                "candidate_merge": merge_s,
                "candidate_gather": gather_s,
                "sparse_diff": diff_s,
                "domain_candidate_total": self.last_timing.total_s,
            }
            for request_id, item in zip(request_ids, ordered):
                for name, duration_s in batch_spans.items():
                    recorder.record_span(
                        name,
                        duration_s * 1000.0,
                        request_id=request_id,
                        step_id=int(item["step_id"]),
                        dispatch_id=int(item["dispatch_id"]),
                    )
        return results

    def release_request(self, request_id: str) -> None:
        self._initial_cached_tokens.pop(request_id, None)
        self._pending_generations.pop(request_id, None)

    def apply_external_tokens(
        self,
        request_id: str,
        token_ids: list[int],
        *,
        finished: bool,
    ) -> None:
        normalized_token_ids = [int(token_id) for token_id in token_ids]
        if any(token_id < 0 for token_id in normalized_token_ids):
            raise RuntimeError("resident external token IDs must be non-negative")
        try:
            base_generation, domain_generation = self._pending_generations.pop(request_id)
        except KeyError as exc:
            raise RuntimeError(f"request has no pending resident step: {request_id}") from exc
        base_worker = self._worker("base")
        domain_worker = self._worker("domain")
        base_worker.gate_send({"type": "resolve", "generation": base_generation,
                               "tokens_by_request": {request_id: normalized_token_ids},
                               "finished_by_request": {request_id: finished}})
        domain_worker.gate_send({"type": "resolve", "generation": domain_generation,
                                 "tokens_by_request": {request_id: normalized_token_ids},
                                 "finished_by_request": {request_id: finished}})
        self._pending_batch_resolved.add(request_id)
        if set(self._pending_batch_request_ids) == self._pending_batch_resolved:
            receive_worker_frames({"base": base_worker, "domain": domain_worker}, captures=False)
            self._pending_batch_request_ids = ()
            self._pending_batch_resolved.clear()
        if finished:
            self.release_request(request_id)

    def abort_request(self, request_id: str) -> None:
        if request_id in self._pending_generations:
            self.apply_external_tokens(request_id, [], finished=True)
            return
        self._run_pair(
            lambda: self._worker("base").request(
                {"operation": "abort_request", "request_id": request_id}
            ),
            lambda: self._worker("domain").request(
                {"operation": "abort_request", "request_id": request_id}
            ),
        )
        self.release_request(request_id)

    def worker_status(self) -> dict[str, object]:
        return {
            "implementation": "resident_candidate_dual_worker",
            "workers": [
                {
                    "role": role,
                    "pid": worker.pid,
                    "device_selector": devices,
                }
                for role, worker, devices in (
                    ("base", self._base_worker, self.base_cuda_devices),
                    ("domain", self._domain_worker, self.domain_cuda_devices),
                )
                if worker is not None
            ],
        }

    def performance_snapshot(self) -> dict[str, object]:
        self._ensure_vllm()
        base, domain = self._run_pair(
            lambda: self._worker("base").request(
                {"operation": "performance_snapshot"}
            ),
            lambda: self._worker("domain").request(
                {"operation": "performance_snapshot"}
            ),
        )
        return {
            "base": base["native_step_elapsed_samples"],
            "domain": domain["native_step_elapsed_samples"],
        }

    def close(self) -> None:
        for name in ("_base_worker", "_domain_worker"):
            worker = getattr(self, name)
            if worker is not None:
                worker.close()
                setattr(self, name, None)
        self._initial_cached_tokens.clear()
        self._pending_generations.clear()
        self._initialized = False
