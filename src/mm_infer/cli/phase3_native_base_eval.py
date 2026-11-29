"""Native-tokenizer reference evaluation for the formal Base holdout text."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import time

from mm_infer.cli.phase3_base_single_eval import (
    _common_boundary,
    _load_dataset,
    _percentile,
    _sha256_file,
    _write_json_atomic,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--main-tokenizer", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cuda-visible-device", default="")
    parser.add_argument("--max-main-tokens", type=int, default=128)
    parser.add_argument("--minimum-prefix-tokens", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--committer-script", default="tokenizer_assets/phase3_scripts/committer.py"
    )
    return parser


def _offset_index_at_or_before(token_ids, pieces, maximum: int) -> tuple[int, int]:
    position = 0
    result = (0, 0)
    for index, token_id in enumerate(token_ids, 1):
        position += len(pieces[token_id])
        if position > maximum:
            break
        result = (position, index)
    return result


def _aggregate(cases: list[dict]) -> dict:
    token_count = sum(case["native_base_tokens"] for case in cases)
    byte_count = sum(case["native_base_bytes"] for case in cases)
    nll = sum(case["native_nll_sum"] for case in cases)
    topk = sum(case["native_topk_hits"] for case in cases)
    timings = [case["forward_seconds"] for case in cases]
    return {
        "case_count": len(cases),
        "native_base_tokens": token_count,
        "native_base_bytes": byte_count,
        "native_cross_entropy_per_base_token": nll / token_count if token_count else 0.0,
        "native_nll_per_byte": nll / byte_count if byte_count else 0.0,
        "native_topk_support_rate": topk / token_count if token_count else 0.0,
        "forward_seconds": {
            "p50": _percentile(timings, 0.50),
            "p90": _percentile(timings, 0.90),
            "p99": _percentile(timings, 0.99),
        },
    }


def _summarize(cases: list[dict]) -> dict:
    categories = sorted({case["category"] for case in cases})
    return {
        "by_category": {
            category: _aggregate(
                [case for case in cases if case["category"] == category]
            )
            for category in categories
        },
        "overall": _aggregate(cases),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_main_tokens <= 0 or args.minimum_prefix_tokens <= 0 or args.top_k <= 0:
        raise SystemExit("token counts and top-k must be positive")
    if args.device.startswith("cuda"):
        visible = args.cuda_visible_device or os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible:
            raise SystemExit("CUDA evaluation requires --cuda-visible-device")
        os.environ["CUDA_VISIBLE_DEVICES"] = visible

    import torch
    from transformers import AutoModelForCausalLM

    from mm_infer.phase3_validation import AttachmentCommitter

    rows, dataset_sha256 = _load_dataset(Path(args.dataset))
    base_committer = AttachmentCommitter(
        args.committer_script, args.base_model, fast=True
    )
    main_committer = AttachmentCommitter(
        args.committer_script, args.main_tokenizer, fast=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
    ).to(args.device)
    model.eval()

    cases = []
    started = time.perf_counter()
    for row in rows:
        text = row["evaluation_text"]
        base_ids = base_committer.tokenizer.encode(text, add_special_tokens=False)
        main_ids = main_committer.tokenizer.encode(text, add_special_tokens=False)
        boundary, base_index, main_index = _common_boundary(
            base_ids,
            base_committer.id_bytes,
            main_ids,
            main_committer.id_bytes,
            args.minimum_prefix_tokens,
        )
        selected_main_ids = main_ids[main_index : main_index + args.max_main_tokens]
        main_end = boundary + sum(
            len(main_committer.id_bytes[token_id]) for token_id in selected_main_ids
        )
        base_end, base_end_index = _offset_index_at_or_before(
            base_ids, base_committer.id_bytes, main_end
        )
        if base_end_index <= base_index:
            raise RuntimeError(f"no native Base tokens to score for {row['item_id']}")
        input_ids = torch.tensor(
            [base_ids[:base_end_index]], dtype=torch.long, device=args.device
        )
        if input_ids.device.type == "cuda":
            torch.cuda.synchronize(input_ids.device)
        forward_started = time.perf_counter()
        with torch.inference_mode():
            logits = model(input_ids=input_ids, use_cache=False).logits[0]
            target = input_ids[0, base_index:base_end_index]
            prediction = logits[base_index - 1 : base_end_index - 1].float()
            logprob = torch.log_softmax(prediction, dim=-1).gather(
                1, target.unsqueeze(1)
            )[:, 0]
            topk_ids = torch.topk(
                prediction, k=min(args.top_k, prediction.shape[-1]), dim=-1
            ).indices
            topk_hits = (topk_ids == target.unsqueeze(1)).any(dim=1).sum()
        if input_ids.device.type == "cuda":
            torch.cuda.synchronize(input_ids.device)
        forward_seconds = time.perf_counter() - forward_started
        nll_sum = float((-logprob).sum().item())
        native_tokens = int(target.numel())
        native_bytes = base_end - boundary
        cases.append(
            {
                "name": row["item_id"],
                "category": row["category"],
                "evaluation_text_sha256": row["evaluation_text_sha256"],
                "shared_boundary_bytes": boundary,
                "main_prefix_tokens": main_index,
                "base_prefix_tokens": base_index,
                "selected_main_tokens": len(selected_main_ids),
                "native_base_tokens": native_tokens,
                "native_base_bytes": native_bytes,
                "native_nll_sum": nll_sum,
                "native_cross_entropy_per_base_token": nll_sum / native_tokens,
                "native_nll_per_byte": nll_sum / native_bytes,
                "native_topk_hits": int(topk_hits.item()),
                "native_topk_support_rate": int(topk_hits.item()) / native_tokens,
                "forward_seconds": forward_seconds,
            }
        )
        del input_ids, logits, target, prediction, logprob, topk_ids, topk_hits

    output = {
        "mode": "phase3_native_base_reference",
        "base_model": args.base_model,
        "main_tokenizer": args.main_tokenizer,
        "device": args.device,
        "cuda_visible_device": args.cuda_visible_device,
        "dataset": args.dataset,
        "dataset_sha256": dataset_sha256,
        "base_tokenizer_sha256": _sha256_file(Path(args.base_model) / "tokenizer.json"),
        "main_tokenizer_sha256": _sha256_file(
            Path(args.main_tokenizer) / "tokenizer.json"
        ),
        "max_main_tokens": args.max_main_tokens,
        "minimum_prefix_tokens": args.minimum_prefix_tokens,
        "top_k": args.top_k,
        "elapsed_seconds": time.perf_counter() - started,
        "summary": _summarize(cases),
        "cases": cases,
    }
    _write_json_atomic(Path(args.output), output)
    if not args.quiet:
        print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
