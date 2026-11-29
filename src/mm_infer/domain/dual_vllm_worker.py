"""Spawned Domain engine execution; parent-side IPC lives in worker_process."""
from __future__ import annotations

from mm_infer.observability import latency_trace as latency

import json
import os
from pathlib import Path
import socket
import sys
import time
from mm_infer.observability import speed_span
from typing import Any


from .worker_process import WorkerConfig, DualVllmWorker, PendingDualVllmWorker


def _configure_worker_environment(config: WorkerConfig) -> None:
    """Set the process contract before importing vLLM or touching CUDA."""
    os.environ["CUDA_VISIBLE_DEVICES"] = config.device_selector
    os.environ.setdefault("VLLM_USE_V1", "1")
    os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")
    os.environ["VLLM_DISABLE_REQUEST_ID_RANDOMIZATION"] = "1"
    # The MP EngineCore busy loop runs one generation ahead of LLMEngine.step(),
    # which violates Main-driven resident generation barriers at request end.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    # Each resident model runs in its own spawned process. Keep any nested
    # vLLM workers on spawn so CUDA state is never inherited through fork.
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["MM_INFER_PHASE1_PROJECT_ROOT"] = config.project_root
    os.environ.setdefault(
        "HF_HOME",
        str(Path(config.project_root) / ".cache" / "huggingface"),
    )
    os.environ["MM_INFER_PHASE1_RESIDENT_LOGITS_HOOK"] = "1"
    os.environ["MM_INFER_PHASE1_EXTERNAL_TOKEN_GATE"] = "1"
    os.environ["MM_INFER_PHASE2_SCHEDULER_TARGET_FENCE"] = "1"


def _shutdown_llm(llm: object | None) -> None:
    engine = getattr(llm, "llm_engine", None)
    engine_core = getattr(engine, "engine_core", None)
    shutdown = getattr(engine_core, "shutdown", None)
    if callable(shutdown):
        shutdown()


def _domain_llm_kwargs(config: WorkerConfig) -> dict[str, object]:
    result: dict[str, object] = {
        "model": config.model,
        "tensor_parallel_size": config.tensor_parallel_size,
        "max_model_len": config.max_model_len,
        "max_num_seqs": config.max_num_seqs,
        "max_num_batched_tokens": config.max_num_batched_tokens,
        "gpu_memory_utilization": config.gpu_memory_utilization,
        "enforce_eager": config.enforce_eager,
        "enable_prefix_caching": config.enable_prefix_caching,
        "max_logprobs": config.max_logprobs,
        # Domain exchanges text token IDs only. Qwen3.5 checkpoints may carry
        # a vision tower; do not reserve multimodal encoder capacity here.
        "language_model_only": True,
        # Main must commit generation N before the resident gate starts N + 1.
        "async_scheduling": False,
    }
    model_config_path = Path(config.model) / "config.json"
    if model_config_path.is_file():
        checkpoint = json.loads(model_config_path.read_text())
        if checkpoint.get("model_type") in {"qwen3_5", "qwen3_5_text"}:
            # Consume downloaded conditional checkpoints directly, selecting
            # their native text decoder without re-exporting any weights.
            result["hf_overrides"] = {"architectures": ["Qwen3_5ForCausalLM"]}
    if config.speculative_enabled:
        result["speculative_config"] = {
            "method": config.speculative_method,
            "num_speculative_tokens": config.num_speculative_tokens,
            "prompt_lookup_min": config.prompt_lookup_min,
            "prompt_lookup_max": config.prompt_lookup_max,
        }
        tree = getattr(config, "speculative_token_tree", None)
        if tree:
            result["speculative_config"]["speculative_token_tree"] = tree
        if config.speculative_method == "external_tree":
            if not tree:
                raise ValueError("external_tree requires an explicit tree layout")
            if config.tensor_parallel_size != 1:
                raise ValueError("external_tree currently requires tensor_parallel_size=1")
            result["attention_config"] = {"backend": "TREE_ATTN"}
            if not config.enforce_eager:
                # Capture exact shapes for the small trunk; larger uncaptured
                # prefills run through torch.compile without CUDA graph replay.
                decode_width = config.num_speculative_tokens + 1
                capture_limit = min(config.max_num_seqs, 4) * decode_width
                capture_limit = min(capture_limit, config.max_num_batched_tokens)
                capture_sizes = set(
                    range(1, min(decode_width + 3, 32, capture_limit) + 1)
                )
                capture_sizes.update(
                    n * decode_width
                    for n in range(1, min(config.max_num_seqs, 4) + 1)
                    if n * decode_width <= capture_limit
                )
                result["compilation_config"] = {
                    "mode": 3,
                    "cudagraph_mode": "FULL_AND_PIECEWISE",
                    "cudagraph_capture_sizes": sorted(capture_sizes),
                }
    return result


def _validate_domain_scheduler(llm: object) -> None:
    engine = getattr(llm, "llm_engine", None)
    vllm_config = getattr(engine, "vllm_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    actual = getattr(scheduler_config, "async_scheduling", None)
    if actual is not False:
        raise RuntimeError(
            "Domain resident token gate requires vLLM async_scheduling=False; "
            f"actual={actual!r}"
        )
    engine_core_client = getattr(engine, "engine_core", None)
    client_name = type(engine_core_client).__name__
    if client_name != "InprocClient":
        raise RuntimeError(
            "Domain resident token gate requires vLLM InprocClient; "
            f"actual={client_name}"
        )


def _run_engine_step(engine: object) -> tuple[object, object | None, object | None]:
    # These events bracket the whole native step, including gate waits. They
    # measure elapsed stream time, NOT model-only GPU computation.
    if os.getenv("MM_INFER_PHASE1_PERFORMANCE") != "1":
        return engine.step(), None, None
    import torch

    started = torch.cuda.Event(enable_timing=True)
    finished = torch.cuda.Event(enable_timing=True)
    started.record()
    result = engine.step()
    finished.record()
    return result, started, finished


def _scheduler_local_cache_hits(
    engine: object,
    request_ids: tuple[str, ...],
) -> dict[str, int]:
    """Read first-prefill cache hits while the resident sampler is gated."""
    client = getattr(engine, "engine_core", None)
    core = getattr(client, "engine_core", None)
    scheduler = getattr(core, "scheduler", None)
    requests = getattr(scheduler, "requests", {})
    cache_hits: dict[str, int] = {}
    for request_id in request_ids:
        scheduled_request = requests.get(request_id)
        prefill_stats = getattr(scheduled_request, "prefill_stats", None)
        if prefill_stats is None:
            raise RuntimeError(
                f"scheduler cache stats unavailable for new request {request_id}"
            )
        value = getattr(prefill_stats, "num_local_cached_tokens", None)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RuntimeError(
                f"scheduler returned invalid local cache hits for {request_id}: {value!r}"
            )
        cache_hits[request_id] = value
    return cache_hits


def _domain_scheduler(engine: object) -> object:
    client = getattr(engine, "engine_core", None)
    core = getattr(client, "engine_core", None)
    scheduler = getattr(core, "scheduler", None)
    if scheduler is None:
        raise RuntimeError("Domain scheduler is unavailable")
    return scheduler


def _scheduler_target_progress(
    engine: object,
    request_ids: tuple[str, ...],
) -> dict[str, dict[str, int | bool]]:
    scheduler = _domain_scheduler(engine)
    get_progress = getattr(scheduler, "get_request_target_progress", None)
    if not callable(get_progress):
        raise RuntimeError("installed vLLM lacks scheduler target progress API")
    result = {
        request_id: dict(get_progress(request_id))
        for request_id in request_ids
    }
    if os.getenv("MM_INFER_PHASE2_TARGET_DEBUG") == "1":
        requests = getattr(scheduler, "requests", {})
        for request_id in request_ids:
            request = requests.get(request_id)
            if request is None:
                continue
            result[request_id].update(
                {
                    "num_tokens": int(getattr(request, "num_tokens", 0)),
                    "num_spec_tokens": len(
                        getattr(request, "spec_token_ids", ()) or ()
                    ),
                    "num_output_placeholders": int(
                        getattr(request, "num_output_placeholders", 0)
                    ),
                    "is_prefill_chunk": bool(
                        getattr(request, "is_prefill_chunk", False)
                    ),
                }
            )
    return result


def _scheduler_cache_stats(
    engine: object,
    request_ids: tuple[str, ...],
    *,
    prefix_cache_enabled: bool,
) -> dict[str, dict[str, int | bool]]:
    scheduler = _domain_scheduler(engine)
    requests = getattr(scheduler, "requests", {})
    result: dict[str, dict[str, int | bool]] = {}
    for request_id in request_ids:
        request = requests.get(request_id)
        stats = getattr(request, "prefill_stats", None)
        local = int(getattr(stats, "num_local_cached_tokens", 0) or 0)
        external = int(getattr(stats, "num_external_cached_tokens", 0) or 0)
        result[request_id] = {
            "prefix_cache_enabled": prefix_cache_enabled,
            "num_local_cached_tokens": local,
            "num_external_cached_tokens": external,
        }
    return result


def _target_debug(event: str, **fields: object) -> None:
    if os.getenv("MM_INFER_PHASE2_TARGET_DEBUG") != "1":
        return
    print(
        json.dumps(
            {"event": event, "monotonic_s": time.monotonic(), **fields},
            ensure_ascii=True,
            sort_keys=True,
        ),
        flush=True,
    )


def _worker_main(connection: Any, gate_socket: object, raw_config: dict[str, Any]) -> None:
    config = WorkerConfig(**raw_config)
    llm: object | None = None
    active_request_ids: set[str] = set()
    deferred_open_requests: dict[str, tuple[list[int], str]] = {}
    pending_request_ids: tuple[str, ...] = ()
    deferred_cuda_events: list[tuple[tuple[str, ...], str, object, object]] = []
    last_generation = 0
    initial_cache_hits_by_request: dict[str, int] = {}
    scheduler_target_epoch_by_request: dict[str, int] = {}
    initial_prefill_request_ids: set[str] = set()
    try:
        _configure_worker_environment(config)
        if not isinstance(gate_socket, socket.socket):
            raise RuntimeError("native gate endpoint is not a socket")
        gate_socket.set_inheritable(True)
        os.environ["MM_INFER_PHASE1_EXTERNAL_GATE_FD"] = str(gate_socket.fileno())
        from vllm import LLM, SamplingParams
        # CPU scheduler tests provide a minimal vllm stand-in.  The custom
        # Qwen3.5 registration is needed only by the real package and should
        # not be imported before the test double can exercise the worker loop.
        if getattr(sys.modules.get("vllm"), "__path__", None) is not None:
            from mm_infer.vllm_bridge.qwen35_text_model import register_qwen35_text_model
            register_qwen35_text_model()
        llm = LLM(**_domain_llm_kwargs(config))
        _validate_domain_scheduler(llm)
        engine = llm.llm_engine
        vocab_size = len(llm.get_tokenizer())
        connection.send({"type": "ready", "vocab_size": vocab_size, "pid": os.getpid(),
                         "max_num_batched_tokens": config.max_num_batched_tokens})

        def resident_runner() -> object:
            executor = engine.engine_core.engine_core.model_executor
            if type(executor).__name__ != "UniProcExecutor":
                raise RuntimeError("external tree work requires UniProcExecutor")
            return executor.driver_worker.worker.model_runner

        def clear_resident_work(request_id: str) -> None:
            if config.speculative_method != "external_tree":
                return
            from mm_infer.vllm_bridge.tree_work_accounting import clear_request_work
            clear_request_work(resident_runner(), request_id)

        def add_deferred_requests(request_ids: tuple[str, ...]) -> None:
            for request_id in request_ids:
                deferred = deferred_open_requests.pop(request_id, None)
                if deferred is None:
                    continue
                context, cache_salt = deferred
                params = SamplingParams(
                    max_tokens=config.max_model_len,
                    temperature=0.0,
                    ignore_eos=True,
                    detokenize=False,
                )
                engine.add_request(
                    request_id,
                    {"prompt_token_ids": context, **({"cache_salt": cache_salt} if cache_salt else {})},
                    params,
                )
                active_request_ids.add(request_id)
                initial_prefill_request_ids.add(request_id)

        def apply_target(
            scheduler: object,
            request_id: str,
            maximum: int,
            eligible: bool,
            proposal: tuple[int, ...] | None = None,
        ) -> None:
            set_target = getattr(scheduler, "set_request_target", None)
            if not callable(set_target):
                raise RuntimeError("installed vLLM lacks scheduler target API")
            epoch = scheduler_target_epoch_by_request.get(request_id, 0) + 1
            scheduler_target_epoch_by_request[request_id] = epoch
            if proposal is not None:
                set_target(request_id, maximum, eligible, epoch, list(proposal))
            else:
                set_target(request_id, maximum, eligible, epoch)

        def prepare_gate(enabled: bool, request_ids: tuple[str, ...] = (),
                         phases: dict[str, str] | None = None) -> None:
            from mm_infer.vllm_bridge.resident_logits_hook import prepare_native_gate_step
            metadata = {
                "progress_by_request": _scheduler_target_progress(engine, request_ids),
                "cache_stats_by_request": _scheduler_cache_stats(
                    engine, request_ids, prefix_cache_enabled=config.enable_prefix_caching),
            } if request_ids else {}
            if config.speculative_method == "external_tree":
                metadata["work_phase_by_request"] = phases or {}
            engine.engine_core.engine_core.model_executor.collective_rpc(
                prepare_native_gate_step, args=(enabled, metadata),
            )

        def current_work(request_ids: tuple[str, ...]) -> dict[str, dict]:
            if config.speculative_method != "external_tree":
                return {}
            from mm_infer.vllm_bridge.tree_work_accounting import capture_work_snapshot
            return capture_work_snapshot(resident_runner(), request_ids)

        def current_diagnostics(request_ids: tuple[str, ...]) -> dict[str, dict]:
            if config.speculative_method != "external_tree":
                return {}
            from mm_infer.vllm_bridge.tree_work_accounting import capture_diagnostic_snapshot
            return capture_diagnostic_snapshot(resident_runner(), request_ids)

        def timed_step(request_ids: tuple[str, ...], phase: str):
            if phase == "warm" and config.speculative_method == "external_tree":
                from mm_infer.vllm_bridge.external_tree_state import invalidate_tree_kv
                for rid in request_ids:
                    invalidate_tree_kv(resident_runner(), rid)
            started = time.perf_counter()
            result, first, last = _run_engine_step(engine)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            for rid in request_ids:
                speed_span(rid, f"{config.name}_native_{phase}_wall", elapsed_ms)
            if first is not None and last is not None:
                deferred_cuda_events.append((request_ids, phase, first, last))
            return result

        def run_until_targets(
            request_ids: tuple[str, ...], targets: dict[str, dict[str, Any]], logits_ids: tuple[str, ...]
        ) -> dict[str, dict[str, int | bool]]:
            nonlocal last_generation
            scheduler = _domain_scheduler(engine)
            pre_boundary = {
                request_id: (
                    scheduler.requests[request_id].num_computed_tokens
                    if config.speculative_method == "external_tree"
                    and request_id in logits_ids else max(
                        0,
                        int(targets[request_id]["max_computed_tokens"])
                        - (len(targets[request_id].get("proposal_token_ids", ())) + 1
                           if request_id in logits_ids else 0),
                    )
                )
                for request_id in request_ids
            }
            if config.speculative_method == "external_tree" and logits_ids:
                for request_id in logits_ids:
                    actual = scheduler.requests[request_id].num_computed_tokens
                    canonical = scheduler.requests[request_id].num_tokens
                    target = targets[request_id]
                    claimed_trunk = target.get("trunk_length")
                    if claimed_trunk is not None:
                        # T=0-aware hub: the claim must equal the real gap.
                        gap_ok = (type(claimed_trunk) is int
                                  and claimed_trunk >= 0
                                  and canonical - actual == claimed_trunk)
                    else:
                        # Today's rule: the fused forward must still owe the
                        # canonical root row (trunk >= 1).
                        gap_ok = canonical > actual
                    if (actual != pre_boundary[request_id] or not gap_ok
                            or int(target["max_computed_tokens"]) !=
                            canonical + len(target.get("proposal_token_ids", ()))):
                        raise RuntimeError(
                            f"external_tree canonical frontier mismatch for {request_id}: "
                            f"computed={actual} expected={pre_boundary[request_id]} "
                            f"canonical={canonical}"
                        )
            for request_id in active_request_ids - set(request_ids):
                apply_target(scheduler, request_id,
                             scheduler.requests[request_id].num_computed_tokens, False)
            for request_id in request_ids:
                if request_id in logits_ids and config.speculative_method == "external_tree":
                    # Keep the actual KV frontier until one fused tree forward.
                    continue
                apply_target(scheduler, request_id, pre_boundary[request_id], True)
            progress = _scheduler_target_progress(engine, request_ids)
            prepare_gate(False, phases={
                rid: ("initial_prefill" if rid in initial_prefill_request_ids
                      else "canonical_warm") for rid in request_ids})
            while any(
                int(progress[request_id]["num_computed_tokens"]) < pre_boundary[request_id]
                for request_id in request_ids
            ):
                result = timed_step(request_ids, "warm")
                updated = _scheduler_target_progress(engine, request_ids)
                if all(int(updated[rid]["num_computed_tokens"]) <= int(progress[rid]["num_computed_tokens"])
                       for rid in request_ids):
                    raise RuntimeError(f"warm target made no progress: {updated!r}")
                progress = updated
            for request_id in request_ids:
                if (request_id in initial_prefill_request_ids
                        and int(progress[request_id]["num_computed_tokens"]) >= pre_boundary[request_id]):
                    initial_prefill_request_ids.discard(request_id)
            return progress

        while True:
            command = connection.recv()
            received_ns = time.monotonic_ns() if latency.enabled() else None
            operation = command.get("operation")
            if operation == "close":
                if active_request_ids:
                    engine.abort_request(sorted(active_request_ids))
                connection.send({"type": "closed"})
                return
            if operation == "open_request":
                request_id = str(command["request_id"])
                if request_id in active_request_ids or request_id in deferred_open_requests:
                    raise RuntimeError(f"worker already has request {request_id}")
                context = [int(token) for token in command["prompt_token_ids"]]
                if not context:
                    raise ValueError("prompt_token_ids must not be empty")
                deferred_open_requests[request_id] = (context, str(command.get("cache_salt") or ""))
                connection.send({"type": "result", "request_id": request_id})
                continue
            if operation == "target_step":
                request_ids = tuple(str(value) for value in command["request_ids"])
                targets = {str(value["request_id"]): dict(value) for value in command["targets"]}
                if not request_ids or set(request_ids) != set(targets):
                    raise RuntimeError("target_step request/target set mismatch")
                if pending_request_ids:
                    raise RuntimeError(f"target_step has an unresolved generation: {pending_request_ids}")
                add_deferred_requests(request_ids)
                missing = sorted(set(request_ids) - active_request_ids)
                if missing:
                    raise RuntimeError(f"target_step contains unknown requests: {missing}")
                logits_ids = tuple(
                    request_id for request_id in request_ids
                    if str(targets[request_id]["phase"]) != "warm"
                )
                progress = run_until_targets(request_ids, targets, logits_ids)
                if not logits_ids:
                    scheduler = _domain_scheduler(engine)
                    for request_id in request_ids:
                        apply_target(scheduler, request_id,
                                     scheduler.requests[request_id].num_computed_tokens, False)
                    progress = _scheduler_target_progress(engine, request_ids)
                    connection.send({
                        "type": "result", "request_ids": list(request_ids), "has_logits": False,
                        "logits_request_ids": [], "generation": 0, "progress_by_request": progress,
                        "cache_stats_by_request": _scheduler_cache_stats(engine, request_ids, prefix_cache_enabled=config.enable_prefix_caching),
                        "work_by_request": current_work(request_ids),
                        "diagnostic_by_request": current_diagnostics(request_ids),
                    })
                    continue
                scheduler = _domain_scheduler(engine)
                for request_id in request_ids:
                    proposal = (tuple(int(value) for value in targets[request_id].get("proposal_token_ids", ()))
                                if request_id in logits_ids and config.speculative_method == "external_tree"
                                else None)
                    apply_target(scheduler, request_id, int(targets[request_id]["max_computed_tokens"]), request_id in logits_ids, proposal)
                generation = int(command["generation"])
                if generation <= last_generation:
                    raise RuntimeError("target generation did not advance")
                before_computed = {
                    rid: scheduler.requests[rid].num_computed_tokens for rid in request_ids
                }
                prepare_gate(True, request_ids, {
                    rid: ("verification" if rid in logits_ids else "canonical_warm")
                    for rid in request_ids})
                result = timed_step(request_ids, "verify")
                if config.speculative_method == "external_tree":
                    _target_debug("fused_tree_forward", request_ids=request_ids,
                                  trunk_by_request={rid: scheduler.requests[rid].num_tokens
                                                    - before_computed[rid] for rid in logits_ids},
                                  physical_promotion_count=0)
                if config.speculative_method == "external_tree":
                    from mm_infer.vllm_bridge.external_tree_state import retire_tree_step
                    retire_tree_step(engine, logits_ids, before_computed)
                    for rid in request_ids:
                        apply_target(scheduler, rid, scheduler.requests[rid].num_computed_tokens, False)
                last_generation = generation
                completed_progress = _scheduler_target_progress(engine, request_ids)
                completed_cache_stats = _scheduler_cache_stats(engine, request_ids, prefix_cache_enabled=config.enable_prefix_caching)
                pending_request_ids = ()
                connection.send({
                    "type": "result", "request_ids": list(request_ids), "has_logits": True,
                    "logits_request_ids": list(logits_ids), "generation": generation,
                    "progress_by_request": completed_progress,
                    "cache_stats_by_request": completed_cache_stats,
                })
                continue
            if operation == "launch_batch":
                request_ids = tuple(str(value) for value in command["request_ids"])
                if not request_ids or len(set(request_ids)) != len(request_ids):
                    raise RuntimeError("launch_batch requires unique request IDs")
                known = active_request_ids | set(deferred_open_requests)
                missing = sorted(set(request_ids) - known)
                if missing:
                    raise RuntimeError(f"launch_batch contains unknown requests: {missing}")
                unexpected = sorted(active_request_ids - set(request_ids))
                if unexpected:
                    raise RuntimeError(f"Domain active requests are absent from Main batch: {unexpected}")
                add_deferred_requests(request_ids)
                pending_request_ids = request_ids
                connection.send({"type": "result", "request_ids": list(request_ids)})
                continue
            if operation == "wait_batch":
                if not pending_request_ids:
                    raise RuntimeError("wait_batch requires a prepared engine batch")
                expected = tuple(str(value) for value in command["request_ids"])
                if expected != pending_request_ids:
                    raise RuntimeError(f"wait_batch request order mismatch: pending={list(pending_request_ids)} received={list(expected)}")
                generation = int(command["generation"])
                if generation <= last_generation:
                    raise RuntimeError("batch generation did not advance")
                prepare_gate(True, expected)
                result = timed_step(expected, "batch")
                last_generation = generation
                pending_request_ids = ()
                initial_cache_hits_by_request.update(_scheduler_local_cache_hits(engine, expected))
                connection.send({
                    "type": "result", "generation": generation, "request_ids": list(expected),
                    "vocab_size": vocab_size, "has_logits": True,
                    "num_cached_tokens_by_request": {rid: initial_cache_hits_by_request[rid] for rid in expected},
                })
                continue
            if operation == "commit_request":
                raise RuntimeError("commit_request is replaced by the direct gate resolution")
            if operation == "commit_tree":
                if config.speculative_method != "external_tree":
                    raise RuntimeError("commit_tree is only valid for external_tree")
                from mm_infer.vllm_bridge.external_tree_state import (
                    commit_retained_tree, commit_diagnostics,
                )
                rid = str(command["request_id"])
                kv_commit_write = command.get("kv_commit_write", False)
                if type(kv_commit_write) is not bool:
                    raise ValueError("kv_commit_write must be a boolean")
                probe = {"request_id": rid, "role": config.name, "determination": command["determination"]}
                latency.mark("pipe.command.recv.end", at_ns=received_ns, **probe)
                latency.mark("worker.kv_commit.start", **probe)
                raw_cap = command.get("frontier_cap")
                watermark = commit_retained_tree(
                    engine, rid, int(command["determination"]),
                    int(command["prefix_length"]), command["token_ids"],
                    allow_missing=bool(command.get("allow_missing", False)),
                    kv_commit_write=kv_commit_write,
                    frontier_cap=(int(raw_cap) if raw_cap is not None else None),
                )
                diagnostic = commit_diagnostics(resident_runner(), rid)
                latency.mark("worker.kv_commit.end", **probe)
                if command.get("finished", False):
                    clear_resident_work(rid)
                    engine.abort_request([rid])
                    active_request_ids.discard(rid)
                    initial_prefill_request_ids.discard(rid)
                latency.mark("pipe.ack.send.start", **probe)
                connection.send({"type": "result", "request_id": rid,
                                 "determination": command["determination"],
                                 "num_computed_tokens": watermark,
                                 "commit_diagnostic": diagnostic})
                latency.mark("pipe.ack.send.end", **probe)
                continue
            if operation == "rewind_frontier":
                # T=0-aware only: after a determination retained and committed
                # its boundary through the final accepted token, the next round
                # must arm T=1, which replays the canonical root: step the
                # frontier back exactly one row (KV stays physically intact).
                if config.speculative_method != "external_tree":
                    raise RuntimeError("rewind_frontier is only valid for external_tree")
                from mm_infer.vllm_bridge.external_tree_state import (
                    rewind_retained_frontier,
                )
                rid = str(command["request_id"])
                if rid not in active_request_ids:
                    raise RuntimeError(f"rewind_frontier for unknown request {rid}")
                if pending_request_ids:
                    raise RuntimeError("rewind_frontier requires no unresolved batch")
                rewind_retained_frontier(engine, rid, int(command["expected_computed"]))
                connection.send({
                    "type": "result", "request_ids": [rid], "has_logits": False,
                    "logits_request_ids": [], "generation": 0,
                    "progress_by_request": _scheduler_target_progress(engine, (rid,)),
                })
                continue
            if operation == "clear_tree_kv":
                from mm_infer.vllm_bridge.external_tree_state import clear_tree_kv
                request_id = str(command["request_id"])
                engine.engine_core.engine_core.model_executor.collective_rpc(
                    clear_tree_kv, args=(request_id,))
                connection.send({"type": "result", "request_id": request_id})
                continue
            if operation == "performance_snapshot":
                samples = []
                for request_ids, phase, started_event, finished_event in deferred_cuda_events:
                    finished_event.synchronize()
                    samples.append({"request_ids": list(request_ids), "phase": phase,
                                    "duration_ms": float(started_event.elapsed_time(finished_event)),
                                    "scope": "native_step_including_gate_wait"})
                deferred_cuda_events.clear()
                connection.send({"type": "result", "role": config.name, "native_step_elapsed_samples": samples})
                continue
            if operation == "abort_request":
                request_id = str(command["request_id"])
                # A prepared batch has not entered engine.step yet. Active
                # gated steps resolve through the gate before control resumes.
                pending_request_ids = tuple(rid for rid in pending_request_ids if rid != request_id)
                if config.speculative_method == "external_tree":
                    from mm_infer.vllm_bridge.external_tree_state import clear_tree_kv
                    engine.engine_core.engine_core.model_executor.collective_rpc(
                        clear_tree_kv, args=(request_id,))
                    clear_resident_work(request_id)
                deferred_open_requests.pop(request_id, None)
                if request_id in active_request_ids:
                    engine.abort_request([request_id])
                    active_request_ids.discard(request_id)
                initial_cache_hits_by_request.pop(request_id, None)
                scheduler_target_epoch_by_request.pop(request_id, None)
                initial_prefill_request_ids.discard(request_id)
                connection.send({"type": "result", "request_id": request_id})
                continue
            raise ValueError(f"unknown worker operation: {operation!r}")
    except BaseException as exc:
        import traceback
        traceback.print_exc()
        try:
            connection.send({"type": "error", "error": f"{type(exc).__name__}: {exc}"})
        except (BrokenPipeError, EOFError):
            traceback.print_exc()
        raise
    finally:
        latency.flush()
        _shutdown_llm(llm)
        gate_socket.close()
        connection.close()
