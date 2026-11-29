"""Measure real vLLM target forwards for a static w-by-R speculative tree."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import tempfile

from mm_infer.cli.phase3_vllm_backend_probe import (
    _atomic_json,
    _configure_mig_vllm,
    _enable_mig_uuid_support,
    _percentile,
    _shutdown_llm,
)


def _tree_choices(width: int, depth: int) -> list[tuple[int, ...]]:
    if width == 0 and depth == 0:
        return []
    if width <= 0 or depth <= 0:
        raise ValueError("width and depth must both be zero or both be positive")
    return [
        tuple([column] + [0] * (level - 1))
        for level in range(1, depth + 1)
        for column in range(width)
    ]


def _read_timings(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _summary(values: list[float]) -> dict:
    if not values:
        raise RuntimeError("no matching target forwards were captured")
    return {
        "count": len(values),
        "p50_ms": statistics.median(values),
        "p90_ms": _percentile(values, 0.90),
        "samples_ms": values,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--cuda-visible-device", required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260901)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--cudagraph-mode",
        choices=("NONE", "PIECEWISE", "FULL", "FULL_AND_PIECEWISE"),
        default="NONE",
    )
    parser.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    choices = _tree_choices(args.width, args.depth)
    if min(args.context_length, args.concurrency, args.decode_tokens, args.repetitions) <= 0:
        raise SystemExit("context, concurrency, decode tokens and repetitions must be positive")
    if args.warmups < 0:
        raise SystemExit("warmups must be non-negative")

    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_device
    if args.cudagraph_mode != "NONE":
        # Keep the benchmark engine in this process so the CUDA-event timing
        # wrapper observes both ordinary decode and CUDA Graph replay.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    mig_enabled = _configure_mig_vllm(args.cuda_visible_device)
    timing_file = Path(tempfile.gettempdir()) / f"phase3-vllm-forward-{os.getpid()}.jsonl"
    timing_file.unlink(missing_ok=True)
    os.environ["JMUSE_PHASE3_VLLM_TIMING_PATH"] = str(timing_file)
    if choices:
        os.environ["JMUSE_PHASE3_VLLM_TREE_POSITION_PATCH"] = "1"

    if mig_enabled:
        _enable_mig_uuid_support()
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    if args.cudagraph_mode != "NONE":
        pass  # timing lives in the wheel source seam now
        # from mm_infer.phase3_vllm_timing_hook import install as install_timing  (removed: runtime hook replacement)

        # install_timing()  (removed: runtime hook replacement)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    ordinary_ids = sorted(set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids))
    prompt_ids = [ordinary_ids[(args.seed + index * 7919) % len(ordinary_ids)] for index in range(args.context_length)]
    prompts = [{"prompt_token_ids": prompt_ids} for _ in range(args.concurrency)]
    speculative_config = None
    if choices:
        speculative_config = {
            "model": args.model,
            "method": "draft_model",
            "num_speculative_tokens": len(choices),
            "speculative_token_tree": str(choices),
            "enforce_eager": args.cudagraph_mode == "NONE",
        }
    engine = LLM(
        model=args.model,
        tokenizer=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=args.context_length + args.decode_tokens + len(choices) + 1,
        max_num_seqs=args.concurrency,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.cudagraph_mode == "NONE",
        compilation_config=(
            {"cudagraph_mode": args.cudagraph_mode}
            if args.cudagraph_mode != "NONE"
            else None
        ),
        enable_prefix_caching=False,
        attention_config={"backend": "TREE_ATTN"},
        speculative_config=speculative_config,
        seed=args.seed,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=args.decode_tokens, ignore_eos=True)
    try:
        for _ in range(args.warmups):
            engine.generate(prompts, sampling, use_tqdm=False)
        timing_file.write_text("", encoding="utf-8")
        for _ in range(args.repetitions):
            engine.generate(prompts, sampling, use_tqdm=False)
    finally:
        _shutdown_llm(engine)

    rows = _read_timings(timing_file)
    tree_token_count = args.concurrency * (1 + len(choices))
    tree_values = [row["elapsed_ms"] for row in rows if row["num_input_tokens"] == tree_token_count]
    other_counts: dict[int, int] = {}
    for row in rows:
        count = int(row["num_input_tokens"])
        other_counts[count] = other_counts.get(count, 0) + 1
    result = {
        "mode": "phase3_vllm_tree_cost_probe",
        "vllm_version": vllm.__version__,
        "model": args.model,
        "cuda_visible_device": args.cuda_visible_device,
        "mig_uuid_compatibility_enabled": mig_enabled,
        "backend": "TREE_ATTN",
        "enforce_eager": args.cudagraph_mode == "NONE",
        "cudagraph_mode": args.cudagraph_mode,
        "width": args.width,
        "depth": args.depth,
        "draft_slots": len(choices),
        "tree_choices": [list(choice) for choice in choices],
        "tree_depth_positions_enabled": bool(choices),
        "context_length": args.context_length,
        "concurrency": args.concurrency,
        "decode_tokens": args.decode_tokens,
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "captured_input_token_histogram": dict(sorted(other_counts.items())),
        "target_forward": _summary(tree_values),
    }
    destination = Path(args.output)
    _atomic_json(destination, result)
    timing_file.unlink(missing_ok=True)
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
