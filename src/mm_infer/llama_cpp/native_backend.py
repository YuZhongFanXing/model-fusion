"""Attach llama.cpp model execution to the existing Phase2/Phase3 hooks."""
import os
import time
from collections import OrderedDict, deque
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

from mm_infer.domain.phase3_setup import Phase3ServiceSetup
from mm_infer.domain.runtime import DomainRuntime
from mm_infer.main.lifecycle import MainRequestLifecycleManager
from mm_infer.config.schema import PromptViewConfig, SubQueryConfig
from .domain_runner import create_domain_runner
from .native_worker import NativeLlamaWorker
from .dsx_worker import choose_sparse_token, SparseSelectionNeedsFullScores
from .native_rounds import NativeLlamaTreeRounds
from mm_infer.observability.run_log import event, finish_stages, sample
from mm_infer.execution.cancellation import InferenceCancelled, is_cancelled, acknowledge_cleanup


class ObservedRuntime(DomainRuntime):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.batch_sizes = deque(maxlen=1024)
        self.open_count = 0
        self.terminal_count = 0
        rpc_threads = int(os.getenv("MM_INFER_LLAMA_RPC_THREADS", "1"))
        if rpc_threads < 1 or rpc_threads > 8:
            raise ValueError("MM_INFER_LLAMA_RPC_THREADS must be between 1 and 8")
        self.rpc_pool = ThreadPoolExecutor(
            max_workers=rpc_threads, thread_name_prefix="llama-domain-rpc")

    def open_request_future(self, request):
        return self.rpc_pool.submit(self.open_request, request)

    def advance_batch_future(self, batch):
        from mm_infer.observability import write_important_log
        write_important_log(
            "native_runtime_advance_future",
            batch_id=getattr(batch, "batch_id", ""),
            entry_count=len(getattr(batch, "entries", ()) or ()),
        )
        return self.rpc_pool.submit(self.advance_batch, batch)

    def abort_request_future(self, request):
        return self.rpc_pool.submit(self.abort_request, request)

    def open_request(self, request):
        self.open_count += 1
        return super().open_request(request)

    def advance_batch(self, batch):
        from mm_infer.observability import write_important_log
        write_important_log(
            "native_runtime_advance_start",
            batch_id=getattr(batch, "batch_id", ""),
            entry_count=len(getattr(batch, "entries", ()) or ()),
        )
        self.batch_sizes.append(len(batch.entries))
        self.terminal_count += sum(bool(e.finished) for e in batch.entries)
        result = super().advance_batch(batch)
        write_important_log(
            "native_runtime_advance_end",
            batch_id=getattr(batch, "batch_id", ""),
            error_code=getattr(result, "error_code", ""),
            step_count=len(getattr(result, "step_results", ()) or ()),
        )
        return result


class NativeLifecycle(MainRequestLifecycleManager):
    def __init__(self, main, *, native_prefetch=None,
                 native_prefetch_consume=None, **kwargs):
        super().__init__(**kwargs)
        self.main = main
        self.native_prefetch = native_prefetch
        self.native_prefetch_consume = native_prefetch_consume
        self.completed = OrderedDict()

    def open_request(self, info):
        event = super().open_request(info)
        # The prompt is already available at request admission.  Start the
        # DSX prompt prefill while the surrounding Phase2/Phase3 setup runs;
        # the first generation dispatch will either reuse this exact prefix or
        # extend it by recurrent steps.  This is an execution overlap only and
        # does not advance the canonical ledger.
        if (event.accepted and callable(self.native_prefetch)
                and os.getenv("MM_INFER_LLAMA_OPEN_PREFETCH", "1") == "1"):
            session = self.session_for(info.request_id)
            if session is not None:
                self.native_prefetch(info.request_id,
                                     list(session.prompt_token_ids))
        return event

    def finish_request(self, request_id):
        session = self.session_for(request_id)
        if session is not None:
            view = getattr(session, 'domain_prompt_view', None)
            self.completed[request_id] = {
                "tokens": list(session.canonical_output_token_ids),
                "rollovers": len(session.rollover_records),
                "source_prompt_main_tokens": len(session.prompt_token_ids),
                "last_view_main_tokens": len(view.domain_prompt_token_ids) if view else None,
                "last_view_omitted_tokens": sum(s.end - s.start for s in view.descriptor.omitted_spans) if view else 0,
                "canonical_index": session.canonical_index}
            if len(self.completed) > 128:
                self.completed.popitem(last=False)
        cleanup_start = time.monotonic()
        result = super().finish_request(request_id)
        if callable(self.native_prefetch_consume):
            self.native_prefetch_consume(request_id)
        self.main.abort(request_id)
        if result.accepted:
            sample(request_id, "native.cleanup", (time.monotonic() - cleanup_start) * 1000)
            acknowledge_cleanup(request_id)
        finish_stages(request_id)
        return result

    def abort_request(self, request_id, **kwargs):
        cleanup_start = time.monotonic()
        result = super().abort_request(request_id, **kwargs)
        if callable(self.native_prefetch_consume):
            self.native_prefetch_consume(request_id)
        self.main.abort(request_id)
        if result.accepted:
            sample(request_id, "native.cleanup", (time.monotonic() - cleanup_start) * 1000)
            acknowledge_cleanup(request_id)
        finish_stages(request_id)
        return result


class NativePhase23Backend:
    def __init__(self, main, model_config):
        self._closed = False
        self.workers = [main]
        self.saved_env = {}
        self.manager = None
        try:
            self._initialize(main, model_config)
        except BaseException:
            with suppress(Exception):
                self.close()
            raise

    def _initialize(self, main, model_config):
        import torch
        from transformers import AutoTokenizer
        from mm_infer.vllm_bridge import lifecycle_hook
        if lifecycle_hook.current_main_request_lifecycle_manager() is not None:
            raise RuntimeError("another lifecycle manager already owns this process")
        from mm_infer.execution.native import resolve_native, validate_assets, profiles, create_worker
        native_config = resolve_native()
        native = native_config.native if native_config else None
        domain_key = os.environ.get('MM_INFER_NATIVE_DOMAIN_KEY', 'gas')
        role_profiles = profiles(native_config, domain_key) if native else None
        reports = validate_assets(native_config, domain_key) if native else None
        self.main = main
        self.workers = [main]
        self.steps = self.biased_steps = 0
        self.timings = {
            "main_forward_ipc": 0.0,
            "main_prefetch_wall": 0.0,
            "main_candidate_gather": 0.0,
            "fusion": 0.0,
            "sampling": 0.0,
        }
        self._main_prefetch_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="dsx-main-prefetch")
        self._main_prefetch_futures = {}
        self._main_prefetch_started = {}
        self._main_prefetch_prefixes = {}
        self.previous_torch_threads = torch.get_num_threads()
        torch.set_num_threads(int(os.getenv("MM_INFER_LLAMA_COORDINATOR_THREADS", "1")))
        self.saved_env = {}
        root = Path(__file__).resolve().parents[3]
        main_tokenizer_path = os.getenv(
            "MM_INFER_LLAMA_NATIVE_TOKENIZER", model_config.tokenizer)
        tokenizer = AutoTokenizer.from_pretrained(main_tokenizer_path, local_files_only=True)
        throughput_preset = os.getenv("MM_INFER_PHASE3_THROUGHPUT_PRESET") == "1"
        if throughput_preset and "MM_INFER_LLAMA_THREADS" not in os.environ:
            # The throughput preset targets the validated A100 deployment. Keep
            # the portable worker default at 16, while using the measured
            # long-workload optimum when the preset is explicitly selected.
            self.saved_env["MM_INFER_LLAMA_THREADS"] = None
            os.environ["MM_INFER_LLAMA_THREADS"] = "32"
        if throughput_preset and "MM_INFER_LLAMA_UBATCH" not in os.environ:
            # Qwen3.5 uses the recurrent fallback path, so physical reused-row
            # counts are intentionally zero. The Qwen3.5-specific gate checks
            # branch isolation and canonical replay; ubatch=8 passes it and is
            # the measured throughput choice. Keep 16 as an explicit canary.
            self.saved_env["MM_INFER_LLAMA_UBATCH"] = None
            os.environ["MM_INFER_LLAMA_UBATCH"] = "8"
        if throughput_preset and "MM_INFER_LLAMA_HYBRID_SEQ_CP" not in os.environ:
            # Qwen3.5's recurrent tree state has a verified sequence-copy
            # path when the worker forces ubatch=1.  Keep it opt-out rather
            # than silently falling back to full prefix replay in the
            # throughput deployment.
            self.saved_env["MM_INFER_LLAMA_HYBRID_SEQ_CP"] = None
            os.environ["MM_INFER_LLAMA_HYBRID_SEQ_CP"] = "1"
        if throughput_preset and "MM_INFER_LLAMA_HYBRID_SEQ_CP_CHUNK" not in os.environ:
            # Sequence slots are finite; chunking preserves the same
            # canonical prefix and has passed the long-tree regression.
            self.saved_env["MM_INFER_LLAMA_HYBRID_SEQ_CP_CHUNK"] = None
            os.environ["MM_INFER_LLAMA_HYBRID_SEQ_CP_CHUNK"] = "1"
        if throughput_preset and "MM_INFER_PHASE3_WORKER_METRICS" not in os.environ:
            # Per-request timing dictionaries are useful for diagnosis but
            # sit on every tree result hot path.  Throughput mode disables
            # them; callers can set 1 to retain full worker telemetry.
            self.saved_env["MM_INFER_PHASE3_WORKER_METRICS"] = None
            os.environ["MM_INFER_PHASE3_WORKER_METRICS"] = "0"
        # Main is constructed by the executor just before this backend, so it
        # did not see the throughput environment during its constructor.
        # Apply the same hot-path policy explicitly to keep all three workers
        # consistent.
        if throughput_preset:
            main.collect_metrics = os.environ.get("MM_INFER_PHASE3_WORKER_METRICS", "1") != "0"
        setup = Phase3ServiceSetup(
            tokenizer_profiles=role_profiles,
            special_token_mapping=native.special_tokens if native else None,
            auxiliary_context=min(native.base.context, native.domains[domain_key].context) if native else None,
            main_tokenizer_path=main_tokenizer_path,
            base_model_path=os.environ["MM_INFER_LLAMA_BASE_TOKENIZER"],
            domain_model_path=os.environ["MM_INFER_LLAMA_DOMAIN_TOKENIZER"],
            committer_script=root / "tokenizer_assets/phase3_scripts/committer.py",
            assigner_script=root / "tokenizer_assets/phase3_scripts/revfm/assigner.py",
            assigner_index=os.environ["MM_INFER_PHASE3_ASSIGNER_INDEX"],
            width=int(os.getenv(
                "MM_INFER_PHASE3_TREE_WIDTH", "4" if throughput_preset else "4")),
            depth=int(os.getenv(
                "MM_INFER_PHASE3_TREE_DEPTH", "2" if throughput_preset else "4")))
        self.setup = setup
        if not (setup.main_committer.using_fast_core and setup.domain_committer.using_fast_core):
            raise RuntimeError("fastcommit extension is missing; run scripts/build_llama_cpp_native.sh")
        # Keep the single-request default small; wider trees with multiple
        # concurrent requests can opt into more slots explicitly.
        aux_sequences = int(os.getenv(
            "MM_INFER_LLAMA_AUX_SEQUENCES", "20" if throughput_preset else "16"))
        if aux_sequences < 1 or aux_sequences > 512:
            raise ValueError("MM_INFER_LLAMA_AUX_SEQUENCES must be between 1 and 512")
        visible_devices = [item.strip() for item in
                           os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")
                           if item.strip()]
        # CUDA_VISIBLE_DEVICES renumbers physical devices inside this
        # process.  A service restricted to one physical GPU therefore has
        # only logical device 0, even when that physical device is GPU 1.
        single_visible_device = len(visible_devices) == 1
        min_free_gb = float(os.getenv("MM_INFER_LLAMA_MIN_FREE_GB", "6"))
        if min_free_gb < 0:
            raise ValueError("MM_INFER_LLAMA_MIN_FREE_GB must be non-negative")
        for role in ("BASE", "DOMAIN"):
            # The validated two-GPU placement keeps Main+Domain on GPU1 and
            # puts Base on GPU0.  Keep an explicit environment override for
            # machines with a different topology or a single GPU.
            default_gpu = "0" if single_visible_device else (
                "0" if role == "BASE" else "1")
            logical_gpu = int(os.getenv(f"MM_INFER_LLAMA_{role}_GPU", default_gpu))
            if not single_visible_device:
                free_bytes, _ = torch.cuda.mem_get_info(logical_gpu)
                if free_bytes < min_free_gb * 1024 ** 3:
                    raise RuntimeError(
                        f"{role} GPU {logical_gpu} has only {free_bytes / 1024 ** 3:.2f} GiB free; "
                        f"need at least {min_free_gb:.2f} GiB after DSX placement")
            if native:
                worker = create_worker(role_profiles[role.lower()], role.lower(), reports[role.lower()])
            else:
                worker = NativeLlamaWorker(os.environ[f"MM_INFER_LLAMA_NATIVE_{role}_MODEL"],
                                           gpu=os.getenv(f"MM_INFER_LLAMA_{role}_GPU", default_gpu),
                                           context=int(os.getenv("MM_INFER_LLAMA_AUX_CONTEXT", "8192")),
                                           sequences=aux_sequences,
                                           role=role.lower())
            self.workers.append(worker)
        self.runner = create_domain_runner(
            setup=setup, base=self.workers[1], domain=self.workers[2],
            max_model_len=native.logical_context if native else model_config.max_model_len,
            top_k=int(os.getenv(
                "MM_INFER_LLAMA_TOP_K", "38" if throughput_preset else "64")),
            rounds_type=NativeLlamaTreeRounds)
        self.runner.preload()
        # Protocol metadata identifies the configured Main tokenizer pair.  In
        # native mode the actual Main tokenizer is selected separately above;
        # this label must match the vLLM/ControlPlane route identity so the
        # existing Phase3 lifecycle gate can open the request.
        tokenizer_id = os.getenv(
            "MM_INFER_PHASE1_TOKENIZER_ID", str(model_config.tokenizer)
        )
        self.runtime = ObservedRuntime(domain_id=domain_key, tokenizer_id=tokenizer_id,
                                       max_model_len=native.logical_context if native else model_config.max_model_len,
                                       runner=self.runner)
        window = int(os.getenv("MM_INFER_PHASE2_SUBQUERY_WINDOW_TOKENS", "64"))
        max_subqueries = int(os.getenv("MM_INFER_PHASE2_SUBQUERY_MAX", "64"))
        marker = native_config.prompt_view.omission_marker if native else "\n[...context omitted...]\n"
        self.manager = NativeLifecycle(
            main, native_prefetch=self.prefetch_main_prefix,
            native_prefetch_consume=self.consume_main_prefetch,
            domain_client=self.runtime, domain_id=domain_key, block_size=4,
            domain_context_limit=native.logical_context if native else model_config.max_model_len,
            prompt_view_config=native_config.prompt_view if native else PromptViewConfig(True, "head_tail_v1", 1, 32,
                                                model_config.max_model_len, 8,
                                                marker, "strict_error"),
            omission_marker_token_ids=tuple(tokenizer.encode(marker)),
            subquery_config=native_config.subquery if native else SubQueryConfig(enabled=True, window_tokens=window,
                                          max_subqueries=max_subqueries))
        self.manager.native_main_prefetch = self.prefetch_main_prefix
        self.manager.native_main_prefetch_consume = self.consume_main_prefetch
        self.manager.native_inactive_abort = self.abort_inactive
        lifecycle_hook._GLOBAL_MANAGER = self.manager
        native_sparse_sync = os.getenv("MM_INFER_LLAMA_SPARSE_MAIN") == "1"
        settings = {
            "MM_INFER_PHASE1_LIFECYCLE_HOOK": "1",
            "MM_INFER_PHASE1_DISPATCH_HOOK": "1",
            "MM_INFER_PHASE1_COMMIT_HOOK": "1",
            "MM_INFER_ACCELERATION_MODE": (
                "baseline" if native_sparse_sync else "optimized"
            ),
            "MM_INFER_PHASE1_ASYNC_DISPATCH": (
                "0" if native_sparse_sync else "1"
            ),
            # This ABI flag selects sparse tensor updates on the logits device.
            # Without it, the hook copies the full vocabulary through Python lists.
            "MM_INFER_PHASE1_GPU_FUSION": os.getenv("MM_INFER_PHASE1_GPU_FUSION", "1"),
            "MM_INFER_PHASE1_DIFF_TIMEOUT_MS": str(native_config.runtime.diff_timeout_ms) if native else "120000",
            "MM_INFER_PHASE1_FAKE_DIFF_REQUEST_ID": None,
            "MM_INFER_PHASE1_DOMAIN_ROUTE_REQUEST_IDS": None,
            "MM_INFER_PHASE1_DOMAIN_ROUTE_PROMPT_PREFIX_TOKEN_IDS": None,
            "MM_INFER_PHASE1_FUSION_WEIGHT": str(native_config.runtime.fusion_weight) if native else os.getenv("MM_INFER_LLAMA_FUSION_WEIGHT", "1"),
            # Main and Domain tokenizers can have a boundary inside one Main
            # piece.  Native Phase3 may rebuild the invalidated tree on the
            # following scheduler round; the upstream/default route remains
            # fail-fast when this setting is absent.
            "MM_INFER_PHASE3_ALLOW_NATIVE_REBUILD": "1",
        }
        for key, value in settings.items():
            self.saved_env[key] = os.environ.get(key)
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def score_batch(self, prefixes, scheduler_output, *, allowed_masks=None):
        if not prefixes:
            return {}
        if os.getenv("MM_INFER_LLAMA_SPARSE_MAIN") == "1":
            from mm_infer.vllm_bridge.dispatch_hook import get_async_diff_provider
            from mm_infer.main.async_diff import versioned_async_runtime
            provider = get_async_diff_provider()
            async_runtime = versioned_async_runtime()
            timeout_s = float(os.getenv("MM_INFER_PHASE1_DIFF_TIMEOUT_MS", "120000")) / 1000.0
            sparse_results = {}
            sparse_nonempty = 0
            for request_id, prefix in prefixes.items():
                if is_cancelled(request_id):
                    sparse_results[request_id] = None
                    continue
                scheduled_tokens = int(
                    (getattr(scheduler_output, "num_scheduled_tokens", {}) or {})
                    .get(request_id, 0)
                )
                session = self.manager.session_for(request_id) if self.manager else None
                is_generate_step = bool(
                    session is not None
                    and session.infer_is_generate_step(tokens_to_advance=scheduled_tokens)
                )
                if not is_generate_step and not provider.has_diff(request_id):
                    # Phase3 intentionally emits no SparseDiff for prompt
                    # prefill. Let vLLM schedule the following decode step.
                    sparse_results[request_id] = None
                    continue
                # In synchronous scheduler mode the upstream Phase1 hook has
                # already completed Domain advance_batch and populated the
                # static provider. An async drain here would wait for a
                # versioned future that does not exist and stall the request.
                # Keep the runtime drain only for a genuinely pending async
                # transaction.
                if not provider.has_diff(request_id):
                    async_runtime.drain_request(request_id, timeout_s)
                diff = provider.wait_for_sparse_diff(request_id, timeout_s)
                # An opt-in prefetch may have run concurrently with the
                # Domain tree.  Its future must be joined before the gather;
                # candidate_scores then reuses the resident prefix state.
                self.consume_main_prefetch(request_id)
                # The current DSX binary requires a non-empty wire candidate
                # list even when the Phase3 sparse diff is empty. Use a
                # harmless sentinel only for that protocol requirement; the
                # empty diff still makes choose_sparse_token return the
                # device-computed Main argmax without applying a correction.
                wire_token_ids = list(diff.token_ids) or [0]
                candidate_started = time.perf_counter()
                try:
                    response = self.main.candidate_scores(
                        request_id, list(prefix), wire_token_ids)
                except InferenceCancelled:
                    sparse_results[request_id] = None
                    continue
                candidate_finished = time.perf_counter()
                weight = float(os.environ.get("MM_INFER_PHASE1_FUSION_WEIGHT", "1"))
                token_ids = list(diff.token_ids)
                deltas = [weight * delta for delta in diff.deltas]
                try:
                    token = choose_sparse_token(response, token_ids=token_ids, deltas=deltas)
                    mask = (allowed_masks or {}).get(request_id)
                    if mask is not None and (token >= len(mask) or not mask[token]):
                        raise SparseSelectionNeedsFullScores('grammar excludes unconstrained winner')
                except SparseSelectionNeedsFullScores:
                    # Read the SAME resident scores as the sparse gather.
                    # Replaying here changes the recurrent decode lineage.
                    try:
                        full = self.main.resident_logits(request_id, list(prefix))
                    except InferenceCancelled:
                        sparse_results[request_id] = None
                        continue
                    mask = (allowed_masks or {}).get(request_id)
                    if mask is not None:
                        from .sampling import constrained_scores
                        full = constrained_scores(full, mask)
                    token = choose_sparse_token(response, token_ids=token_ids, deltas=deltas, full_logits=full)
                    self.timings['full_score_fallbacks'] = self.timings.get('full_score_fallbacks', 0) + 1
                candidate_elapsed = candidate_finished - candidate_started
                self.timings["main_forward_ipc"] += candidate_elapsed
                self.timings["main_candidate_gather"] += candidate_elapsed
                selection_s = time.perf_counter() - candidate_finished
                self.timings["sampling"] += selection_s
                sample(request_id, "fusion.corrected" if token_ids else "fusion.empty", selection_s * 1000)
                sparse_nonempty += bool(diff.token_ids)
                if is_cancelled(request_id):
                    sparse_results[request_id] = None
                    continue
                sparse_results[request_id] = {
                    "completion_probabilities": [{"id": int(token)}],
                }
            # In sparse mode Phase1's dispatch hook has already performed the
            # TFS/sparse fusion and published the diff. Keep the same counters
            # as the compatibility path so smoke reports describe real work;
            # do not run a second fusion here.
            self.steps += len(sparse_results)
            self.biased_steps += sparse_nonempty
            return sparse_results
        import torch
        from mm_infer.vllm_bridge.fusion_hook import apply_from_vllm
        request_ids = list(prefixes)
        started = time.perf_counter()
        raw_values = self.main.logits_batch(prefixes)
        fusion_device = os.getenv("MM_INFER_LLAMA_FUSION_DEVICE", "cpu").strip().lower()
        if fusion_device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA fusion requested but torch.cuda.is_available() is false")
            raw = torch.as_tensor(raw_values, device="cuda")
        elif fusion_device == "cpu":
            raw = torch.as_tensor(raw_values)
        else:
            raise ValueError("MM_INFER_LLAMA_FUSION_DEVICE must be 'cpu' or 'cuda'")
        self.timings["main_forward_ipc"] += time.perf_counter()-started
        started = time.perf_counter()
        # The tensor fusion hook updates its input in place.  Copying the full
        # vocabulary here only to calculate a diagnostic counter costs a full
        # CPU bandwidth pass on every token.  Keep that copy opt-in for
        # diagnostics; normal inference counts scheduled rows instead.
        metric_raw = raw.clone() if os.getenv("MM_INFER_LLAMA_COPY_LOGITS_METRIC") == "1" else None
        fused = apply_from_vllm(scheduler_output=scheduler_output,
                                input_batch=SimpleNamespace(req_ids=request_ids),
                                logits=raw)
        for i, request_id in enumerate(request_ids):
            mask = (allowed_masks or {}).get(request_id)
            if mask is not None:
                import numpy as np
                from .sampling import constrained_scores
                masked = constrained_scores(fused[i].detach().cpu().numpy(), mask)
                fused[i] = torch.as_tensor(masked, device=fused.device, dtype=fused.dtype)
        self.timings["fusion"] += time.perf_counter()-started
        started = time.perf_counter()
        self.steps += len(request_ids)
        if metric_raw is not None:
            self.biased_steps += int((fused != metric_raw).any(dim=1).sum())
        else:
            self.biased_steps += len(request_ids)
        result = {r: {"completion_probabilities": [{"id": int(fused[i].argmax())}]}
                  for i, r in enumerate(request_ids)}
        self.timings["sampling"] += time.perf_counter()-started
        return result

    def prefetch_main_prefix(self, request_id: str, prefix) -> None:
        """Start the DSX prefix forward before Domain tree work."""
        # DSX exposes the split prepare/gather ABI.  A regular llama.cpp Main
        # worker does not, so it transparently stays on the established path.
        if (is_cancelled(request_id) or os.getenv("MM_INFER_LLAMA_MAIN_PREFETCH", "0") != "1"
                or not hasattr(self.main, "prepare_prefix")):
            return
        rid = str(request_id)
        canonical = tuple(int(value) for value in prefix)
        # The DSX candidate ABI has one physical active lineage when
        # cross-request rewind is disabled.  Do not eagerly prefill a second
        # request and then force the first request to replay; its normal
        # generation dispatch will prefetch safely after the scheduler picks
        # the request.  This keeps admission prefetch a single-request
        # latency optimization rather than a source of cross-request churn.
        if (os.getenv("MM_INFER_LLAMA_OPEN_PREFETCH_MULTI", "0") != "1"
                and any(other != rid for other in self._main_prefetch_futures)):
            return
        existing_prefix = self._main_prefetch_prefixes.get(rid)
        existing = self._main_prefetch_futures.get(rid)
        if existing is not None and existing_prefix == canonical:
            # Request admission may have already started the exact prompt
            # prefill.  Do not enqueue a duplicate worker operation.
            return
        old = self._main_prefetch_futures.pop(rid, None)
        if old is not None:
            with suppress(InferenceCancelled):
                old.result()
            old_started = self._main_prefetch_started.pop(rid, None)
            if old_started is not None:
                self.timings["main_prefetch_wall"] += time.perf_counter() - old_started
        self._main_prefetch_futures[rid] = self._main_prefetch_pool.submit(
            self.main.prepare_prefix, rid, list(canonical))
        self._main_prefetch_prefixes[rid] = canonical
        self._main_prefetch_started[rid] = time.perf_counter()

    def consume_main_prefetch(self, request_id: str) -> None:
        futures = getattr(self, "_main_prefetch_futures", {})
        future = futures.pop(str(request_id), None)
        getattr(self, "_main_prefetch_prefixes", {}).pop(str(request_id), None)
        if future is not None:
            with suppress(InferenceCancelled):
                future.result()
            started = getattr(self, "_main_prefetch_started", {}).pop(str(request_id), None)
            if started is not None:
                self.timings["main_prefetch_wall"] += time.perf_counter() - started

    def abort(self, request_id):
        # Normal terminal commits and cancellation go through EngineCore hooks.
        # This is an idempotent physical-state cleanup for retired batch rows.
        future = self._main_prefetch_futures.pop(str(request_id), None)
        getattr(self, "_main_prefetch_prefixes", {}).pop(str(request_id), None)
        if future is not None:
            # The worker request is serialized; wait for an in-flight prepare
            # to finish before resetting the physical DSX lineage.  This
            # prevents a late prefetch response from landing after abort.
            with suppress(InferenceCancelled):
                future.result()
            started = getattr(self, "_main_prefetch_started", {}).pop(str(request_id), None)
            if started is not None:
                self.timings["main_prefetch_wall"] += time.perf_counter() - started
        getattr(self, "_main_prefetch_started", {}).pop(str(request_id), None)
        self.main.abort(request_id)

    def abort_inactive(self, request_id):
        """A queued/finished request has no Domain state, but still needs an ack."""
        if request_id in self.runtime.v3_requests:
            raise RuntimeError('inactive abort still owns Domain state')
        self.abort(request_id)
        acknowledge_cleanup(request_id)
        finish_stages(request_id)

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        from mm_infer.vllm_bridge import lifecycle_hook
        errors = []

        def cleanup(action):
            try:
                action()
            except Exception as error:
                errors.append(error)

        if self.manager is not None:
            for request_id in list(self.manager.sessions):
                cleanup(lambda: self.manager.abort_request(
                    request_id, error_code="Shutdown", error_message="executor closing"))
        if self.manager is not None and lifecycle_hook.current_main_request_lifecycle_manager() is self.manager:
            lifecycle_hook._GLOBAL_MANAGER = None
        if hasattr(self, "runtime"):
            cleanup(lambda: self.runtime.rpc_pool.shutdown(wait=True, cancel_futures=True))
        if hasattr(self, "_main_prefetch_pool"):
            cleanup(lambda: self._main_prefetch_pool.shutdown(wait=True, cancel_futures=True))
        for worker in reversed(self.workers):
            cleanup(worker.close)
        for key, value in self.saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if hasattr(self, "previous_torch_threads"):
            import torch
            torch.set_num_threads(self.previous_torch_threads)
        if errors:
            raise RuntimeError("native backend cleanup failed; all workers were visited") from errors[0]
