"""Experimental vLLM scheduler boundary; model execution stays in llama.cpp.

Registered by LlamaCppExecutor. Speculative requests fail explicitly until
their lifecycle is implemented.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from .worker import LlamaCppWorker


class LlamaCppSchedulerBridge:
    def __init__(self, worker: LlamaCppWorker, collaboration=None):
        self.worker = worker
        self.collaboration = collaboration
        self.prefixes: dict[str, list[int]] = {}

    @staticmethod
    def validate_sampling(params, *, structured=False):
        if params.temperature != 0:
            raise NotImplementedError("bridge currently requires greedy sampling")
        for name, default in (("presence_penalty", 0.0), ("frequency_penalty", 0.0),
                              ("repetition_penalty", 1.0)):
            if getattr(params, name, default) != default:
                raise NotImplementedError(f"llama.cpp bridge sampling option: {name}")
        # The worker emits one token per scheduler step.  With EOS ignored,
        # vLLM's min_tokens guard is therefore already satisfied by the
        # scheduler contract and does not require a separate llama sampler.
        min_tokens = getattr(params, "min_tokens", 0)
        if min_tokens and not getattr(params, "ignore_eos", False):
            raise NotImplementedError(
                "llama.cpp bridge sampling option: min_tokens requires ignore_eos"
            )
        for name in ("logprobs", "prompt_logprobs", "logprob_token_ids",
                     "logit_bias", "allowed_token_ids",
                     "thinking_token_budget"):
            if getattr(params, name, None) is not None:
                raise NotImplementedError(f"llama.cpp bridge sampling option: {name}")
        if getattr(params, "structured_outputs", None) is not None and not structured:
            raise NotImplementedError("structured outputs require a grammar mask at sampling")
        for name in ("bad_words", "extra_args"):
            if getattr(params, name, None):
                raise NotImplementedError(f"llama.cpp bridge sampling option: {name}")

    def execute_model(self, scheduler_output, *, allowed_masks=None):
        from vllm.v1.outputs import ModelRunnerOutput

        for request_id in scheduler_output.finished_req_ids:
            self.prefixes.pop(request_id, None)
            if self.collaboration is not None:
                self.collaboration.abort(request_id)
                from mm_infer.observability.run_log import finish_stages
                finish_stages(request_id)
        if scheduler_output.scheduled_spec_decode_tokens:
            raise NotImplementedError("speculative decoding is not supported by this bridge")
        for request in scheduler_output.scheduled_new_reqs:
            from mm_infer.observability.run_log import event
            event("first_dispatch", engine_id=request.req_id)
            if request.mm_features or request.prompt_token_ids is None:
                raise NotImplementedError("only text token prompts are supported")
            self.validate_sampling(request.sampling_params, structured=(
                allowed_masks is not None and request.req_id in allowed_masks))
            self.prefixes[request.req_id] = list(request.prompt_token_ids)
        cached = scheduler_output.scheduled_cached_reqs
        for request_id, token_ids in cached.all_token_ids.items():
            self.prefixes[request_id] = list(token_ids)
        computed = dict(zip(cached.req_ids, cached.num_computed_tokens))
        computed.update({r.req_id: r.num_computed_tokens
                         for r in scheduler_output.scheduled_new_reqs})
        request_ids = list(scheduler_output.num_scheduled_tokens)
        frontiers = {}
        for request_id in request_ids:
            frontier = computed[request_id] + scheduler_output.num_scheduled_tokens[request_id]
            if not 0 < frontier <= len(self.prefixes[request_id]):
                raise RuntimeError("invalid scheduled frontier")
            frontiers[request_id] = frontier
        def execute(request_id):
            frontier = frontiers[request_id]
            prefix = self.prefixes[request_id]
            if frontier < len(prefix):
                self.worker.generate(prefix[:frontier], max_tokens=0)
                return None
            if self.collaboration is not None:
                return self.collaboration.score(request_id, list(prefix))
            return self.worker.score_tokens(list(prefix))
        if self.collaboration is not None and hasattr(self.collaboration, "score_batch"):
            if os.getenv("MM_INFER_LLAMA_SPARSE_MAIN") == "1":
                # The native backend owns the lifecycle manager.  vLLM may
                # import the bridge before that backend is initialized, so
                # restore the hook's process-local reference before consuming
                # the sparse result. The upstream Phase1 hook has already
                # registered and run the Phase2/Phase3 step; registering here
                # again would compute the pending assignment twice.
                from mm_infer.vllm_bridge import lifecycle_hook
                from mm_infer.observability import write_trace_event
                backend_manager = getattr(self.collaboration, "manager", None)
                if (backend_manager is not None
                        and lifecycle_hook.current_main_request_lifecycle_manager()
                        is not backend_manager):
                    lifecycle_hook._GLOBAL_MANAGER = backend_manager
                active_manager = lifecycle_hook.current_main_request_lifecycle_manager()
                write_trace_event(
                    "native_scheduler_dispatch_context",
                    manager_exists=str(active_manager is not None).lower(),
                    backend_manager_exists=str(backend_manager is not None).lower(),
                    request_ids=",".join(request_ids),
                    session_exists=str(
                        all(active_manager.session_for(r) is not None
                            for r in request_ids)
                    ).lower() if active_manager is not None else "false",
                )
            if any(frontiers[r] != len(self.prefixes[r]) for r in request_ids):
                raise NotImplementedError("native backend requires whole prefill schedules")
            kwargs = {} if allowed_masks is None else {"allowed_masks": allowed_masks}
            results = self.collaboration.score_batch(
                {r: list(self.prefixes[r]) for r in request_ids}, scheduler_output, **kwargs)
            responses = [results[r] for r in request_ids]
        else:
            with ThreadPoolExecutor(max_workers=max(1, len(request_ids))) as pool:
                responses = list(pool.map(execute, request_ids))
        tokens = []
        for request_id, response in zip(request_ids, responses):
            if response is None:
                tokens.append([])
                continue
            rows = self.worker.candidates(response)
            if os.getenv("MM_INFER_LLAMA_SPARSE_MAIN") == "1":
                from mm_infer.observability import write_important_log
                write_important_log(
                    "native_sample_identity",
                    request_id=request_id,
                    response=repr(response),
                    row_count=len(rows),
                    row_ids=repr([row.get("token_id") for row in rows]),
                )
            if len(rows) != 1 or type(rows[0]["token_id"]) is not int:
                raise RuntimeError("llama.cpp omitted next-token identity")
            token = rows[0]["token_id"]
            self.prefixes[request_id].append(token)
            tokens.append([token])
        return ModelRunnerOutput(req_ids=request_ids,
                                 req_id_to_index={r: i for i, r in enumerate(request_ids)},
                                 sampled_token_ids=tokens)
