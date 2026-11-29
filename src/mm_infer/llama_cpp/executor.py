"""Experimental vLLM Executor forwarding model execution to llama.cpp.

Select explicitly with distributed_executor_backend. llama.cpp owns physical
KV; no vLLM CUDA model is initialized by this executor.
"""
import os
from concurrent.futures import Future, ThreadPoolExecutor

from vllm.v1.executor.abstract import Executor

from .scheduler_bridge import LlamaCppSchedulerBridge
from .worker import LlamaCppWorker, LlamaCppWorkerConfig


class LlamaCppExecutor(Executor):
    @classmethod
    def supports_async_scheduling(cls) -> bool:
        """The executor exposes a Future for non-blocking model execution."""
        # The native sparse bridge publishes the Phase2 canonical commit as
        # part of the same scheduler turn.  Allowing EngineCore to re-enter
        # execute_model before that turn finishes breaks the existing ledger
        # ordering, even when the CLI async-scheduling flag is disabled.
        return False

    def _init_executor(self):
        self.collaboration = None
        if os.environ.get("MM_INFER_LLAMA_TRANSPORT") == "native":
            from .native_worker import NativeLlamaWorker
            from .native_backend import NativePhase23Backend
            required = (
                "MM_INFER_LLAMA_NATIVE_MAIN_MODEL",
                "MM_INFER_LLAMA_NATIVE_BASE_MODEL",
                "MM_INFER_LLAMA_NATIVE_DOMAIN_MODEL",
                "MM_INFER_LLAMA_BASE_TOKENIZER",
                "MM_INFER_LLAMA_DOMAIN_TOKENIZER",
                "MM_INFER_PHASE3_ASSIGNER_INDEX",
            )
            missing = [name for name in required if not os.environ.get(name)]
            if missing:
                raise RuntimeError(
                    "native llama executor missing environment variables: "
                    + ", ".join(missing)
                )
            from mm_infer.execution.native import resolve_native, validate_assets, create_worker
            native_config = resolve_native()
            if native_config is not None:
                reports = validate_assets(native_config, os.environ['MM_INFER_NATIVE_DOMAIN_KEY'])
                self.worker = create_worker(native_config.native.main, 'main', reports['main'])
            elif os.environ.get("MM_INFER_LLAMA_MAIN_ENGINE", "llama_cpp") == "dsx":
                from .dsx_worker import DsxMainWorker
                self.worker = DsxMainWorker(
                    os.environ["MM_INFER_LLAMA_NATIVE_MAIN_MODEL"],
                    gpu=os.getenv("MM_INFER_LLAMA_MAIN_GPU", "0"),
                    context=int(os.getenv("MM_INFER_DSX_CONTEXT", "2048")),
                    chunk=int(os.getenv("MM_INFER_DSX_CHUNK", "512")),
                    role="main")
            else:
                self.worker = NativeLlamaWorker(
                    os.environ["MM_INFER_LLAMA_NATIVE_MAIN_MODEL"],
                    gpu=os.getenv("MM_INFER_LLAMA_MAIN_GPU", "0"),
                    context=int(os.getenv("MM_INFER_LLAMA_MAIN_CONTEXT", "4096")),
                    sequences=int(os.getenv("MM_INFER_LLAMA_MAIN_SEQUENCES", "4")),
                    role="main")
            try:
                self.check_health()
                self.collaboration = NativePhase23Backend(self.worker, self.model_config)
            except BaseException:
                self.worker.close()
                raise
            self.bridge = LlamaCppSchedulerBridge(self.worker, self.collaboration)
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="llama-executor")
            return
        endpoint = os.environ["MM_INFER_LLAMA_CPP_ENDPOINT"]
        self.worker = LlamaCppWorker(LlamaCppWorkerConfig(endpoint, self.model_config.model))
        self.check_health()
        self.collaboration = None
        if os.environ.get("MM_INFER_LLAMA_BASE_ENDPOINT"):
            from .collaboration import LlamaCppCollaboration
            self.collaboration = LlamaCppCollaboration.from_environment(self.worker, self.model_config)
        self.bridge = LlamaCppSchedulerBridge(self.worker, self.collaboration)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="llama-executor")

    def get_kv_cache_specs(self):
        return [{}]

    def determine_available_memory(self):
        return [0]

    def initialize_from_config(self, kv_cache_configs):
        # Physical cache is allocated and owned by the external llama-server.
        pass

    def execute_model(self, scheduler_output, non_block=False):
        if getattr(scheduler_output, "has_structured_output_requests", False):
            if getattr(self, "_grammar_schedule", None) is not None:
                raise RuntimeError("a grammar schedule is already awaiting sampling")
            # vLLM constructs the current grammar mask after execute_model.
            # Delay fusion selection and its canonical commit until that mask
            # is available; masking after selection would corrupt the ledger.
            self._grammar_schedule = scheduler_output
            completed = Future()
            completed.set_result(None)
            return completed
        # Sparse Phase2/Phase3 commits are part of the same scheduler turn.
        # Do not let EngineCore re-enter the bridge before the canonical token
        # has been published, even if an upstream call supplies non_block.
        if os.environ.get("MM_INFER_LLAMA_SPARSE_MAIN") == "1":
            non_block = False
            # EngineCore consumes executor results through Future.result()
            # even when async scheduling is disabled. Execute the bridge
            # synchronously to preserve Phase2/Phase3 commit ordering, then
            # return a completed Future instead of exposing the raw output.
            result = self.bridge.execute_model(scheduler_output)
            completed = Future()
            completed.set_result(result)
            return completed
        if non_block:
            return self.pool.submit(self.bridge.execute_model, scheduler_output)
        return self.bridge.execute_model(scheduler_output)

    def sample_tokens(self, grammar_output, non_block=False):
        schedule = getattr(self, "_grammar_schedule", None)
        self._grammar_schedule = None
        if schedule is None or grammar_output is None:
            raise RuntimeError("structured sampling requires a schedule and grammar mask")
        from .sampling import grammar_masks
        result = self.bridge.execute_model(schedule, allowed_masks=grammar_masks(grammar_output))
        if non_block:
            completed = Future()
            completed.set_result(result)
            return completed
        return result

    def collective_rpc(self, method, timeout=None, args=(), kwargs=None, non_block=False):
        if method == "get_supported_tasks":
            result = [("generate",)]
        elif method == "get_kv_connector_handshake_metadata":
            result = [{}]
        elif method in ("reset_mm_cache", "reset_encoder_cache"):
            # This text-only backend has neither encoder nor multimodal cache.
            result = [None]
        else:
            raise NotImplementedError(f"llama.cpp executor RPC: {method}")
        if non_block:
            return self.pool.submit(lambda: result)
        return result

    def check_health(self):
        if self.worker.health().get("status") != "ok":
            raise RuntimeError("llama.cpp endpoint is not healthy")

    def shutdown(self):
        if hasattr(self, "pool"):
            self.pool.shutdown(wait=True, cancel_futures=True)
        if getattr(self, "collaboration", None) is not None:
            self.collaboration.close()
