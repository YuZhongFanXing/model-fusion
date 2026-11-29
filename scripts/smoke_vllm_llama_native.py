"""Validate native model execution with original EngineCore collaboration hooks."""
import argparse
import json
import os
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="Metadata model; required unless --config is set")
    parser.add_argument("--tokenizer", help="Tokenizer directory; defaults to --model")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--requests", type=int, choices=(1, 2), default=2)
    parser.add_argument("--config", help="Use typed native execution/tokenizer profiles")
    parser.add_argument("--prompt-repeat", type=int, default=1)
    parser.add_argument("--expect-rollover", action='store_true')
    parser.add_argument("--expect-crop", action='store_true')
    args = parser.parse_args()
    if not args.config and not args.model:
        parser.error('--model or --config is required')
    if args.prompt_repeat < 1:
        parser.error('--prompt-repeat must be positive')
    if args.config:
        from mm_infer.config import load_config
        from mm_infer.execution.native import native_environment, validate_assets
        config = load_config(args.config)
        key = config.deployment.active_domain
        validate_assets(config, key)
        os.environ.update(native_environment(config, key))
        args.model = str(config.main.model_path)
        args.tokenizer = str(config.native.main.tokenizer.path)
    from vllm import LLM, SamplingParams
    tokenizer = args.tokenizer or args.model
    llm = LLM(model=args.model, tokenizer=tokenizer,
              distributed_executor_backend="mm_infer.llama_cpp.executor.LlamaCppExecutor",
              max_model_len=config.vllm.main.max_model_len if args.config else 512,
              max_num_batched_tokens=config.vllm.main.max_num_batched_tokens if args.config else 512,
              max_num_seqs=2,
              enable_prefix_caching=False, enforce_eager=True,
              async_scheduling=os.getenv("MM_INFER_LLAMA_ASYNC_SCHEDULING", "0") == "1",
              load_format=os.getenv("VLLM_LOAD_FORMAT", "dummy"),
              gpu_memory_utilization=float(os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.01")),
              kv_cache_memory_bytes=0)
    executor = llm.llm_engine.engine_core.engine_core.model_executor
    backend = executor.collaboration
    prompts = [p * args.prompt_repeat for p in ["润滑脂的作用是", "介绍量化"][:args.requests]]
    started = time.perf_counter()
    previous = None
    try:
        for _ in range(args.repeat):
            outputs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=args.tokens, ignore_eos=True))
            current = [list(output.outputs[0].token_ids) for output in outputs]
            if previous is not None:
                assert current == previous, (
                    "repeated greedy requests changed their output: "
                    f"previous={previous!r} current={current!r}"
                )
            previous = current
            assert not backend.manager.sessions, "Main terminal sessions leaked"
            assert not backend.runtime.v3_requests, "Domain terminal sessions leaked"
        report(backend, outputs, args, started)
    finally:
        llm.llm_engine.engine_core.shutdown()


def report(backend, outputs, args, started):
    assert not backend.manager.sessions, "Main terminal sessions leaked"
    assert not backend.runtime.v3_requests, "Domain terminal sessions leaked"
    assert len(backend.manager.completed) == args.requests * args.repeat
    if args.expect_rollover:
        assert all(r['rollovers'] > 0 for r in backend.manager.completed.values()), 'expected SubQuery rollover'
    if args.expect_crop:
        assert any(r['last_view_omitted_tokens'] > 0 for r in backend.manager.completed.values()), 'expected deterministic crop'
    for output in outputs:
        ids = list(output.outputs[0].token_ids)
        assert len(ids) == args.tokens
        assert any(r["tokens"] == ids for r in backend.manager.completed.values())
        print(ids, repr(output.outputs[0].text))
    max_batch = max(backend.runtime.batch_sizes)
    # The historical performance contract is a single request. Require a
    # batched Phase2/Phase3 runtime only when the caller explicitly asks for
    # multiple requests.
    if args.requests > 1 and max_batch < 2 and os.getenv("MM_INFER_LLAMA_SPARSE_MAIN") != "1":
        raise AssertionError(f"expected batched Phase2/Phase3 execution: {backend.runtime.batch_sizes}")
    elapsed = time.perf_counter()-started
    total_tokens = args.requests * args.tokens * args.repeat
    tree_rounds = [dict(getattr(rounds, "metrics", {}))
                   for rounds in getattr(backend.runner, "_rounds_instances", ())]
    print(json.dumps({"status": "PASS", "tokens": total_tokens,
                      "seconds": elapsed, "tokens_per_second": total_tokens/elapsed,
                      "repeat": args.repeat, "repeated_output_equal": True,
                      "prompt_token_counts": [len(o.prompt_token_ids) for o in outputs],
                      "logical_view_budget_main_tokens": backend.manager.domain_context_limit,
                      "completed_views": list(backend.manager.completed.values()),
                      "rollovers": sum(r["rollovers"] for r in backend.manager.completed.values()),
                      "steps": backend.steps, "biased_steps": backend.biased_steps,
                      "open_count": backend.runtime.open_count,
                      "terminal_count": backend.runtime.terminal_count,
                      "max_advance_batch": max_batch,
                      "dispatch_mode": "synchronous_sparse" if max_batch < 2 else "batched",
                      "placement": {
                          "main_gpu": os.getenv("MM_INFER_LLAMA_MAIN_GPU", "0"),
                          "base_gpu": os.getenv("MM_INFER_LLAMA_BASE_GPU", "1"),
                          "domain_gpu": os.getenv("MM_INFER_LLAMA_DOMAIN_GPU", "1"),
                          "dsx_aux_gb": os.getenv("MM_INFER_DSX_AUX_GB", ""),
                      },
                      "experimental_state": {
                          "hybrid_seq_cp": os.getenv("MM_INFER_LLAMA_HYBRID_SEQ_CP", "0") == "1",
                          "main_prefetch": os.getenv("MM_INFER_LLAMA_MAIN_PREFETCH", "0") == "1",
                          "candidate_kv_cache": os.getenv("DSX_CANDIDATE_KV_CACHE", "0") == "1",
                          "candidate_kv_mode": os.getenv("DSX_CANDIDATE_KV_MODE", "step"),
                          "incremental_prefetch": (
                              os.getenv("MM_INFER_LLAMA_MAIN_PREFETCH", "0") == "1"
                              and os.getenv("DSX_CANDIDATE_KV_CACHE", "0") == "1"
                              and os.getenv("DSX_CANDIDATE_INCREMENTAL_PREPARE", "1") == "1"
                          ),
                      },
                      "timings": backend.timings,
                      "workers": [w.stats() for w in backend.workers],
                      "execution_identity": [getattr(w, 'execution_identity', None) for w in backend.workers],
                      "tree_rounds": tree_rounds}, ensure_ascii=False))


if __name__ == "__main__":
    main()
