"""Generate Main tokens through the real Phase 3 converter."""

from __future__ import annotations

import argparse
import json

import torch
from transformers import AutoModelForCausalLM

from mm_infer.phase3_validation import (
    AttachmentCommitter,
    AttachmentCorpusAssigner,
    ConversionConfig,
    Phase3Converter,
    Phase3StreamState,
    TorchCausalModelAdapter,
    SpecialSymbol,
    generate_top1_main_tokens,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain-model", required=True)
    parser.add_argument("--main-tokenizer", required=True)
    parser.add_argument(
        "--prompt", default="请简要说明润滑脂在机械设备中的主要作用。\n回答：\n"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-main-tokens", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--theta", type=float, default=0.05)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--tree-width", type=int, default=4)
    parser.add_argument("--beam-limit", type=int, default=8)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--tree-attention-simulation", action="store_true")
    parser.add_argument("--min-conditional-output-mass", type=float, default=0.0)
    parser.add_argument(
        "--adaptive-threshold",
        type=float,
        default=0.5,
        help="retry below this conditional output mass; use 0 to disable",
    )
    parser.add_argument("--fallback-top-k", type=int, default=256)
    parser.add_argument("--fallback-beam-limit", type=int, default=8)
    parser.add_argument("--fallback-max-depth", type=int, default=4)
    parser.add_argument(
        "--retry-empty-candidates",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="retry an empty primary distribution with the fallback configuration",
    )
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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_main_tokens <= 0:
        raise SystemExit("--max-main-tokens must be positive")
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
    canonical_prompt = b"".join(domain_committer.id_bytes[token_id] for token_id in domain_ids)
    if canonical_prompt != prompt_bytes:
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
        top_k=max(args.top_k, args.fallback_top_k),
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id or 0,
        max_batch_rows=args.tree_width,
        tree_attention=args.tree_attention_simulation,
    )
    assigner = AttachmentCorpusAssigner(
        args.assigner_script, args.index, main_committer
    )
    stream = Phase3StreamState(
        adapter,
        domain_committer,
        initial_history=prompt_bytes,
        special_to_domain=domain_specials,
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
            min_conditional_output_mass=0.0,
        ),
        stream.resolve_status,
        special_to_main=special_to_main,
    )
    fallback_converter = None
    if args.adaptive_threshold > 0.0 or args.retry_empty_candidates:
        fallback_converter = Phase3Converter(
            adapter,
            main_committer,
            assigner,
            ConversionConfig(
                theta=0.0,
                tau=0.0,
                tree_width=args.tree_width,
                beam_limit=args.fallback_beam_limit,
                max_depth=args.fallback_max_depth,
                top_k=args.fallback_top_k,
                min_conditional_output_mass=0.0,
            ),
            stream.resolve_status,
            special_to_main=special_to_main,
        )
    main_token_pieces = dict(main_committer.id_bytes)
    main_token_pieces.update(
        {
            token_id: SpecialSymbol(
                main_committer.tokenizer.convert_ids_to_tokens(token_id)
            )
            for token_id in main_committer.tokenizer.all_special_ids
        }
    )
    result, token_ids, generated = generate_top1_main_tokens(
        converter,
        stream,
        main_token_pieces,
        max_tokens=args.max_main_tokens,
        initial_context=prompt_bytes,
        fallback_converter=fallback_converter,
        fallback_threshold=args.adaptive_threshold,
        retry_empty_candidates=args.retry_empty_candidates,
        min_final_conditional_output_mass=args.min_conditional_output_mass,
    )
    output = result.to_dict()
    output.pop("steps", None)
    output.update(
        {
            "prompt": args.prompt,
            "generated_token_ids": token_ids,
            "generated_text": generated.decode("utf-8", errors="replace"),
            "terminated_by_special": bool(token_ids) and token_ids[-1]
            in main_committer.tokenizer.all_special_ids,
            "domain_model": args.domain_model,
            "main_tokenizer": args.main_tokenizer,
            "fast_domain_committer": domain_committer.using_fast_core,
            "fast_main_committer": main_committer.using_fast_core,
        }
    )
    print(json.dumps(output, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
