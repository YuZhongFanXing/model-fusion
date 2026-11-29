"""Compare the current Phase 3 distribution with a higher-budget reference."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math

import torch
from transformers import AutoModelForCausalLM

from mm_infer.phase3_validation import (
    AttachmentCommitter,
    AttachmentCorpusAssigner,
    ConversionConfig,
    Phase3Converter,
    SpecialSymbol,
    TorchCausalModelAdapter,
    compare_sparse_distributions,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain-model", required=True)
    parser.add_argument("--main-tokenizer", required=True)
    parser.add_argument(
        "--prompt", default="请简要说明润滑脂在机械设备中的主要作用。\n回答：\n"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tree-width", type=int, default=4)
    parser.add_argument("--compare-top-k", type=int, default=10)
    parser.add_argument("--check-convergence", action="store_true")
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


def _run(converter, adapter, *, context, prefix):
    calls = adapter.forward_calls
    rows = adapter.forward_rows
    seconds = adapter.forward_seconds
    result = converter.convert(context=context, prefix=prefix)
    return result, {
        "model_forward_calls": adapter.forward_calls - calls,
        "model_forward_rows": adapter.forward_rows - rows,
        "model_forward_seconds": adapter.forward_seconds - seconds,
        "logical_forwards": result.trace.forward_count,
        "cache_hits": result.trace.cache_hits,
        "ledger": asdict(result.ledgers[0]),
        "output_mass": result.output_mass[0],
        "conditional_output_mass": result.conditional_output_mass[0],
    }


def _top(distribution, tokenizer, count=10):
    ranked = sorted(
        zip(distribution.token_ids, distribution.logprobs, strict=True),
        key=lambda item: (-item[1], item[0]),
    )[:count]
    return [
        {
            "token_id": token_id,
            "probability": math.exp(logprob),
            "text": tokenizer.decode([token_id]),
        }
        for token_id, logprob in ranked
        if math.isfinite(logprob)
    ]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.tree_width <= 0 or args.compare_top_k <= 0:
        raise SystemExit("width and top-k values must be positive")
    domain_committer = AttachmentCommitter(
        args.committer_script, args.domain_model, fast=True
    )
    main_committer = AttachmentCommitter(
        args.committer_script, args.main_tokenizer, fast=True
    )
    prompt_bytes = args.prompt.encode("utf-8")
    domain_ids = domain_committer.tokenizer.encode(
        args.prompt, add_special_tokens=False
    )
    if b"".join(domain_committer.id_bytes[token_id] for token_id in domain_ids) != prompt_bytes:
        raise SystemExit("prompt bytes changed under the Domain tokenizer")

    model = AutoModelForCausalLM.from_pretrained(
        args.domain_model,
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
    ).to(args.device)
    model.eval()
    tokenizer = domain_committer.tokenizer
    domain_specials = {
        SpecialSymbol(tokenizer.convert_ids_to_tokens(token_id)): token_id
        for token_id in tokenizer.all_special_ids
    }
    main_specials = {
        main_committer.tokenizer.convert_ids_to_tokens(token_id): token_id
        for token_id in main_committer.tokenizer.all_special_ids
    }
    special_to_main = {
        symbol: main_specials[symbol.name]
        for symbol in domain_specials
        if symbol.name in main_specials
    }
    adapter = TorchCausalModelAdapter(
        model,
        prefix_ids=domain_ids,
        token_pieces=domain_committer.id_bytes,
        special_tokens={
            token_id: tokenizer.convert_ids_to_tokens(token_id)
            for token_id in tokenizer.all_special_ids
        },
        top_k=512 if args.check_convergence else 256,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id or 0,
        max_batch_rows=args.tree_width,
    )
    assigner = AttachmentCorpusAssigner(
        args.assigner_script, args.index, main_committer
    )
    reference_config = ConversionConfig(
        theta=0.0,
        tau=0.0,
        tree_width=args.tree_width,
        beam_limit=32,
        max_depth=6,
        top_k=256,
    )
    candidate_config = ConversionConfig(
        theta=0.05,
        tau=0.05,
        tree_width=args.tree_width,
        beam_limit=8,
        max_depth=4,
        top_k=64,
    )
    prefix = main_committer.pretoken_tail(prompt_bytes)
    convergence = None
    if args.check_convergence:
        convergence_config = ConversionConfig(
            theta=0.0,
            tau=0.0,
            tree_width=args.tree_width,
            beam_limit=64,
            max_depth=8,
            top_k=512,
        )
        ultra, ultra_stats = _run(
            Phase3Converter(
                adapter,
                main_committer,
                assigner,
                convergence_config,
                special_to_main=special_to_main,
            ),
            adapter,
            context=prompt_bytes,
            prefix=prefix,
        )
        convergence = {
            "config": asdict(convergence_config),
            "stats": ultra_stats,
            "top": _top(ultra.distributions[0], main_committer.tokenizer),
            "distribution": ultra.distributions[0],
        }
    reference, reference_stats = _run(
        Phase3Converter(
            adapter,
            main_committer,
            assigner,
            reference_config,
            special_to_main=special_to_main,
        ),
        adapter,
        context=prompt_bytes,
        prefix=prefix,
    )
    candidate, candidate_stats = _run(
        Phase3Converter(
            adapter,
            main_committer,
            assigner,
            candidate_config,
            special_to_main=special_to_main,
        ),
        adapter,
        context=prompt_bytes,
        prefix=prefix,
    )
    fidelity = compare_sparse_distributions(
        reference.distributions[0],
        candidate.distributions[0],
        top_k=args.compare_top_k,
    )
    output = {
        "prompt": args.prompt,
        "reference_config": asdict(reference_config),
        "candidate_config": asdict(candidate_config),
        "fidelity": asdict(fidelity),
        "reference": reference_stats,
        "candidate": candidate_stats,
        "reference_top": _top(reference.distributions[0], main_committer.tokenizer),
        "candidate_top": _top(candidate.distributions[0], main_committer.tokenizer),
        "fast_domain_committer": domain_committer.using_fast_core,
        "fast_main_committer": main_committer.using_fast_core,
    }
    if convergence is not None:
        ultra_distribution = convergence.pop("distribution")
        output["convergence"] = {
            **convergence,
            "reference_vs_ultra": asdict(
                compare_sparse_distributions(
                    ultra_distribution,
                    reference.distributions[0],
                    top_k=args.compare_top_k,
                )
            ),
        }
    print(json.dumps(output, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
