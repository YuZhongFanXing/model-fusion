"""Load a local causal LM and exercise real next-token logits."""

from __future__ import annotations

import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mm_infer.phase3_validation import AttachmentCommitter, TorchCausalModelAdapter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="请简要解释润滑脂的主要作用：")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--branch-count", type=int, default=4)
    parser.add_argument(
        "--committer-script",
        default="tokenizer_assets/phase3_scripts/committer.py",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.top_k <= 0 or args.branch_count <= 0:
        raise SystemExit("--top-k and --branch-count must be positive")
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
    ).to(args.device)
    model.eval()
    load_seconds = time.perf_counter() - started

    committer = AttachmentCommitter(args.committer_script, args.model, fast=True)
    special_tokens = {
        token_id: tokenizer.convert_ids_to_tokens(token_id)
        for token_id in tokenizer.all_special_ids
    }
    prefix_ids = tokenizer.encode(args.prompt, add_special_tokens=True)
    adapter = TorchCausalModelAdapter(
        model,
        prefix_ids=prefix_ids,
        token_pieces=committer.id_bytes,
        special_tokens=special_tokens,
        top_k=args.top_k,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id or 0,
    )

    if args.device.startswith("cuda"):
        torch.cuda.synchronize(args.device)
    forward_started = time.perf_counter()
    root = adapter.next_distributions([()])[0][0]
    branch_ids = tuple(root)[: args.branch_count]
    branches = adapter.next_distributions([(token_id,) for token_id in branch_ids])
    if args.device.startswith("cuda"):
        torch.cuda.synchronize(args.device)
    forward_seconds = time.perf_counter() - forward_started

    def summarize(distribution):
        return [
            {
                "id": token_id,
                "probability": probability,
                "text": tokenizer.decode([token_id]),
            }
            for token_id, probability in distribution.items()
        ]

    result = {
        "architecture": type(model).__name__,
        "device": str(model.device),
        "dtype": str(model.dtype),
        "load_seconds": load_seconds,
        "forward_calls": 2,
        "forward_seconds": forward_seconds,
        "prompt_tokens": len(prefix_ids),
        "root_top_k_mass": sum(root.values()),
        "root": summarize(root),
        "branch_count": len(branches),
        "branch_top_k_masses": [sum(row[0].values()) for row in branches],
        "fast_committer": committer.using_fast_core,
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
