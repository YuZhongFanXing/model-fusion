"""Generate from the single-Base Phase 3 converted Main-token distribution."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--main-tokenizer", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cuda-visible-device", default="")
    parser.add_argument("--per-category-limit", type=int, default=1)
    parser.add_argument("--minimum-prefix-tokens", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--theta", type=float, default=0.05)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--tree-width", type=int, default=4)
    parser.add_argument("--beam-limit", type=int, default=8)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument(
        "--committer-script", default="tokenizer_assets/phase3_scripts/committer.py"
    )
    parser.add_argument(
        "--assigner-script",
        default="tokenizer_assets/phase3_scripts/revfm/assigner.py",
    )
    parser.add_argument(
        "--index", default="tokenizer_assets/local_data/domain_samples_rrr15.fm"
    )
    return parser


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.per_category_limit <= 0 or args.max_new_tokens <= 0:
        raise SystemExit("generation limits must be positive")
    if not math.isfinite(args.temperature) or args.temperature <= 0.0:
        raise SystemExit("temperature must be finite and positive")
    if args.device.startswith("cuda"):
        visible = args.cuda_visible_device or os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible:
            raise SystemExit("CUDA generation requires --cuda-visible-device")
        os.environ["CUDA_VISIBLE_DEVICES"] = visible

    import torch
    from transformers import AutoModelForCausalLM

    from mm_infer.cli.phase3_base_single_eval import (
        _common_boundary,
        _load_dataset,
        _select_rows,
    )
    from mm_infer.phase3_validation import (
        AttachmentCommitter,
        AttachmentCorpusAssigner,
        ConversionConfig,
        Phase3Converter,
        Phase3StreamState,
        SpecialSymbol,
        TorchCausalModelAdapter,
        generate_top1_main_tokens,
    )

    dataset_path = Path(args.dataset)
    rows, dataset_sha256 = _load_dataset(dataset_path)
    rows = _select_rows(rows, limit=0, per_category_limit=args.per_category_limit)
    base_committer = AttachmentCommitter(
        args.committer_script, args.base_model, fast=True
    )
    main_committer = AttachmentCommitter(
        args.committer_script, args.main_tokenizer, fast=True
    )
    assigner = AttachmentCorpusAssigner(args.assigner_script, args.index, main_committer)
    base_tokenizer = base_committer.tokenizer
    main_tokenizer = main_committer.tokenizer
    base_specials = {
        SpecialSymbol(base_tokenizer.convert_ids_to_tokens(token_id)): token_id
        for token_id in base_tokenizer.all_special_ids
    }
    main_specials = {
        main_tokenizer.convert_ids_to_tokens(token_id): token_id
        for token_id in main_tokenizer.all_special_ids
    }
    special_to_main = {
        symbol: main_specials[symbol.name]
        for symbol in base_specials
        if symbol.name in main_specials
    }
    main_pieces = dict(main_committer.id_bytes)
    main_pieces.update(
        {
            token_id: SpecialSymbol(main_tokenizer.convert_ids_to_tokens(token_id))
            for token_id in main_tokenizer.all_special_ids
        }
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
    ).to(args.device)
    model.eval()

    started = time.perf_counter()
    cases = []
    for case_index, row in enumerate(rows):
        text = row["evaluation_text"]
        base_ids = base_tokenizer.encode(text, add_special_tokens=False)
        main_ids = main_tokenizer.encode(text, add_special_tokens=False)
        boundary, base_index, main_index = _common_boundary(
            base_ids,
            base_committer.id_bytes,
            main_ids,
            main_committer.id_bytes,
            args.minimum_prefix_tokens,
        )
        prefix = text.encode("utf-8")[:boundary]
        adapter = TorchCausalModelAdapter(
            model,
            prefix_ids=base_ids[:base_index],
            token_pieces=base_committer.id_bytes,
            special_tokens={
                token_id: symbol.name for symbol, token_id in base_specials.items()
            },
            top_k=args.top_k,
            pad_token_id=base_tokenizer.pad_token_id
            or base_tokenizer.eos_token_id
            or 0,
            max_batch_rows=args.tree_width,
            tree_attention=True,
            tree_depth=args.max_depth,
        )
        stream = Phase3StreamState(
            adapter,
            base_committer,
            initial_history=prefix,
            special_to_domain=base_specials,
            fixed_token_boundary=True,
        )
        converter = Phase3Converter(
            adapter,
            main_committer,
            assigner,
            ConversionConfig(
                theta=args.theta,
                tau=args.tau,
                tree_width=args.tree_width,
                beam_limit=args.beam_limit,
                max_depth=args.max_depth,
                top_k=args.top_k,
            ),
            stream.resolve_status,
            special_to_main=special_to_main,
        )
        termination_diagnostics = {}
        result, generated_ids, generated_bytes = generate_top1_main_tokens(
            converter,
            stream,
            main_pieces,
            max_tokens=args.max_new_tokens,
            initial_context=prefix,
            sampling_seed=args.seed + case_index,
            sampling_temperature=args.temperature,
            termination_diagnostics=termination_diagnostics,
        )
        cases.append(
            {
                "name": row["item_id"],
                "category": row["category"],
                "prefix_bytes": boundary,
                "base_prefix_tokens": base_index,
                "main_prefix_tokens": main_index,
                "generated_main_token_ids": list(generated_ids),
                "generated_text": generated_bytes.decode("utf-8", errors="replace"),
                "termination_reason": result.termination_reason,
                "token_count": result.token_count,
                "logical_forwards_per_main_token": (
                    result.logical_forwards / result.token_count
                    if result.token_count
                    else 0.0
                ),
                "mean_S_c": result.mean_committed,
                "mean_S_u": result.mean_unknown,
                "mean_S_i": result.mean_impossible,
                "mean_S_n": result.mean_ngram,
                "mean_D": result.mean_dropped,
                "special_token_count": result.token_count - result.scored_token_count,
                "termination_diagnostics": termination_diagnostics,
                "result": result.to_dict(),
            }
        )

    output = {
        "mode": "phase3_base_single_generation",
        "base_model": args.base_model,
        "main_tokenizer": args.main_tokenizer,
        "dataset": args.dataset,
        "dataset_sha256": dataset_sha256,
        "base_tokenizer_sha256": _sha256(Path(args.base_model) / "tokenizer.json"),
        "main_tokenizer_sha256": _sha256(
            Path(args.main_tokenizer) / "tokenizer.json"
        ),
        "generation_policy": "sample converted Main-token distribution",
        "seed": args.seed,
        "temperature": args.temperature,
        "per_category_limit": args.per_category_limit,
        "max_new_tokens": args.max_new_tokens,
        "tree_width": args.tree_width,
        "max_depth": args.max_depth,
        "elapsed_seconds": time.perf_counter() - started,
        "cases": cases,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
