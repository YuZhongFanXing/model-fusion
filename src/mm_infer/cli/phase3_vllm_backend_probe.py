"""Measure the Phase3 vLLM attention backend without a draft tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--backend",
        choices=("FLASH_ATTN", "TRITON_ATTN", "TREE_ATTN"),
        required=True,
    )
    parser.add_argument("--cuda-visible-device", required=True)
    parser.add_argument("--context-lengths", type=int, nargs="+", default=(128, 512, 2048))
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260901)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument(
        "--cudagraph-mode",
        choices=("NONE", "PIECEWISE", "FULL", "FULL_AND_PIECEWISE"),
        default="NONE",
    )
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--item-id")
    parser.add_argument("--output", required=True)
    return parser


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _logprob_rows(output) -> list[dict]:
    rows = []
    for sampled_id, candidates in zip(
        output.outputs[0].token_ids,
        output.outputs[0].logprobs or (),
        strict=True,
    ):
        sampled = candidates.get(sampled_id)
        rows.append(
            {
                "sampled_token_id": int(sampled_id),
                "sampled_logprob": float(sampled.logprob) if sampled else None,
                "top": [
                    {"token_id": int(token_id), "logprob": float(item.logprob)}
                    for token_id, item in sorted(
                        candidates.items(), key=lambda pair: (-pair[1].logprob, pair[0])
                    )
                ],
            }
        )
    return rows


def _candidate_rows(token_ids, candidate_rows) -> list[dict]:
    rows = []
    for token_id, candidates in zip(token_ids, candidate_rows, strict=True):
        item = candidates.get(token_id)
        rows.append(
            {
                "target_token_id": int(token_id),
                "target_logprob": float(item.logprob) if item else None,
                "top": [
                    {"token_id": int(candidate_id), "logprob": float(candidate.logprob)}
                    for candidate_id, candidate in sorted(
                        candidates.items(),
                        key=lambda pair: (-pair[1].logprob, pair[0]),
                    )
                ],
            }
        )
    return rows


def _configure_mig_vllm(cuda_visible_device: str) -> bool:
    if not cuda_visible_device.startswith("MIG-"):
        return False
    overlay = PROJECT_ROOT / "tools" / "fusion_speedup_v1"
    current = os.environ.get("PYTHONPATH", "")
    roots = [str(overlay), str(PROJECT_ROOT / "src")]
    if current:
        roots.append(current)
    os.environ["PYTHONPATH"] = os.pathsep.join(roots)
    os.environ["JMUSE_FUSION_MIG_VLLM_PATCH"] = "1"
    return True


def _enable_mig_uuid_support() -> None:
    import vllm.platforms as platforms
    from vllm.platforms.cuda import NonNvmlCudaPlatform

    # NVML discovery may classify a process isolated to a MIG UUID as
    # UnspecifiedPlatform. Copying query methods onto that class is insufficient
    # because its device_type remains empty. Install the complete non-NVML CUDA
    # platform before vLLM entrypoints capture current_platform.
    platforms._current_platform = NonNvmlCudaPlatform()


def _shutdown_llm(engine) -> None:
    """Release EngineCore and the in-process torch process group explicitly."""
    if engine is not None:
        llm_engine = getattr(engine, "llm_engine", None)
        engine_core = getattr(llm_engine, "engine_core", None)
        shutdown = getattr(engine_core, "shutdown", None)
        if callable(shutdown):
            shutdown()
    import torch

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if min(args.context_lengths) < 2:
        raise SystemExit("context lengths must be at least 2")
    if args.decode_tokens < 2 or args.warmups < 0 or args.repetitions <= 0:
        raise SystemExit("invalid decode/warmup/repetition count")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_device
    mig_compatibility_enabled = _configure_mig_vllm(args.cuda_visible_device)

    if mig_compatibility_enabled:
        _enable_mig_uuid_support()
    import torch
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=True
    )
    vocab_ids = sorted(
        token_id
        for token_id in tokenizer.get_vocab().values()
        if token_id not in set(tokenizer.all_special_ids)
    )
    if not vocab_ids:
        raise RuntimeError("tokenizer has no ordinary tokens")

    exact_prompt_ids = None
    if args.dataset is not None:
        if not args.item_id:
            raise SystemExit("--item-id is required with --dataset")
        rows = [
            json.loads(line)
            for line in args.dataset.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        matches = [row for row in rows if row.get("item_id") == args.item_id]
        if len(matches) != 1:
            raise SystemExit(f"expected one dataset row for {args.item_id!r}")
        exact_prompt_ids = tokenizer.encode(
            str(matches[0]["prompt"]), add_special_tokens=False
        )
    probe_lengths = (
        (len(exact_prompt_ids),) if exact_prompt_ids is not None else args.context_lengths
    )
    engine = LLM(
        model=args.model,
        tokenizer=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=max(probe_lengths) + args.decode_tokens + 1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.cudagraph_mode == "NONE",
        compilation_config=(
            {"cudagraph_mode": args.cudagraph_mode}
            if args.cudagraph_mode != "NONE"
            else None
        ),
        enable_prefix_caching=False,
        attention_config={"backend": args.backend},
        seed=args.seed,
    )
    one = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, logprobs=5)
    decode = SamplingParams(
        temperature=0.0,
        max_tokens=args.decode_tokens,
        ignore_eos=True,
        logprobs=5,
    )
    score = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        ignore_eos=True,
        prompt_logprobs=5,
    )
    cases = []
    try:
      for context_length in probe_lengths:
        prompt_ids = (
            list(exact_prompt_ids)
            if exact_prompt_ids is not None
            else [
                vocab_ids[(args.seed + index * 7919) % len(vocab_ids)]
                for index in range(context_length)
            ]
        )
        prompt = {"prompt_token_ids": prompt_ids}
        for _ in range(args.warmups):
            engine.generate(prompt, one, use_tqdm=False)
            engine.generate(prompt, decode, use_tqdm=False)
        one_times = []
        decode_times = []
        reference = None
        for _ in range(args.repetitions):
            torch.cuda.synchronize()
            started = time.perf_counter()
            engine.generate(prompt, one, use_tqdm=False)
            torch.cuda.synchronize()
            one_times.append(time.perf_counter() - started)

            torch.cuda.synchronize()
            started = time.perf_counter()
            outputs = engine.generate(prompt, decode, use_tqdm=False)
            torch.cuda.synchronize()
            decode_times.append(time.perf_counter() - started)
            current = _logprob_rows(outputs[0])
            if reference is None:
                reference = current
            elif current != reference:
                raise RuntimeError("greedy output changed between repetitions")
        median_one = statistics.median(one_times)
        median_full = statistics.median(decode_times)
        estimated_decode = max(0.0, median_full - median_one) / (
            args.decode_tokens - 1
        )
        fixed_continuation = [
            vocab_ids[(args.seed + 104729 + index * 1543) % len(vocab_ids)]
            for index in range(args.decode_tokens)
        ]
        scored = engine.generate(
            {"prompt_token_ids": prompt_ids + fixed_continuation},
            score,
            use_tqdm=False,
        )[0]
        fixed_rows = scored.prompt_logprobs[-args.decode_tokens :]
        if any(row is None for row in fixed_rows):
            raise RuntimeError("missing fixed-continuation prompt logprobs")
        cases.append(
            {
                "context_length": context_length,
                "prompt_ids_sha256": hashlib.sha256(
                    json.dumps(prompt_ids, separators=(",", ":")).encode("ascii")
                ).hexdigest(),
                "one_token_seconds": {
                    "p50": median_one,
                    "p90": _percentile(one_times, 0.90),
                    "samples": one_times,
                },
                "full_decode_seconds": {
                    "p50": median_full,
                    "p90": _percentile(decode_times, 0.90),
                    "samples": decode_times,
                },
                "estimated_decode_seconds_per_token_p50": estimated_decode,
                "estimated_prefill_tokens_per_second_p50": context_length
                / max(median_one, 1e-300),
                "greedy_logprobs": reference,
                "fixed_continuation_logprobs": _candidate_rows(
                    fixed_continuation, fixed_rows
                ),
            }
        )
    finally:
        _shutdown_llm(engine)
    destination = Path(args.output)
    _atomic_json(
        destination,
        {
            "mode": "phase3_vllm_backend_probe",
            "vllm_version": vllm.__version__,
            "torch_version": torch.__version__,
            "model": args.model,
            "backend": args.backend,
            "cuda_visible_device": args.cuda_visible_device,
            "mig_uuid_compatibility_enabled": mig_compatibility_enabled,
            "enforce_eager": args.cudagraph_mode == "NONE",
            "cudagraph_mode": args.cudagraph_mode,
            "speculative_config": None,
            "seed": args.seed,
            "decode_tokens": args.decode_tokens,
            "warmups": args.warmups,
            "repetitions": args.repetitions,
            "cases": cases,
        },
    )
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
