"""Run a teacher-forced Phase 3 replay with a real Domain model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from mm_infer.phase3_validation import (
    AttachmentCommitter,
    AttachmentCorpusAssigner,
    ConversionConfig,
    Phase3Converter,
    Phase3StreamState,
    SpecialSymbol,
    TorchCausalModelAdapter,
    replay_main_tokens,
)


def _offsets(token_ids, pieces):
    result = {0: 0}
    position = 0
    for index, token_id in enumerate(token_ids, 1):
        try:
            position += len(pieces[token_id])
        except KeyError as exc:
            raise ValueError(f"token {token_id} has no byte representation") from exc
        result[position] = index
    return result


def _common_boundary(domain_ids, domain_pieces, main_ids, main_pieces, minimum):
    domain_offsets = _offsets(domain_ids, domain_pieces)
    main_offsets = _offsets(main_ids, main_pieces)
    candidates = [
        offset
        for offset, main_index in main_offsets.items()
        if main_index >= minimum and offset in domain_offsets
    ]
    if not candidates:
        raise ValueError("no shared tokenizer boundary found after the requested prefix")
    offset = min(candidates)
    return offset, domain_offsets[offset], main_offsets[offset]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain-model", required=True)
    parser.add_argument("--main-tokenizer", required=True)
    parser.add_argument("--text-file", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-main-tokens", type=int, default=8)
    parser.add_argument("--minimum-prefix-tokens", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--theta", type=float, default=0.05)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--tree-width", type=int, default=4)
    parser.add_argument("--beam-limit", type=int, default=8)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--min-conditional-output-mass", type=float, default=0.0)
    parser.add_argument("--tree-attention-simulation", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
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
    if args.max_main_tokens <= 0 or args.minimum_prefix_tokens <= 0:
        raise SystemExit("token counts must be positive")
    text = Path(args.text_file).read_text(encoding="utf-8")
    domain_committer = AttachmentCommitter(
        args.committer_script, args.domain_model, fast=True
    )
    main_committer = AttachmentCommitter(
        args.committer_script, args.main_tokenizer, fast=True
    )
    domain_ids = domain_committer.tokenizer.encode(text, add_special_tokens=False)
    main_ids = main_committer.tokenizer.encode(text, add_special_tokens=False)
    boundary, domain_index, main_index = _common_boundary(
        domain_ids,
        domain_committer.id_bytes,
        main_ids,
        main_committer.id_bytes,
        args.minimum_prefix_tokens,
    )
    selected_main_ids = main_ids[main_index : main_index + args.max_main_tokens]
    if not selected_main_ids:
        raise SystemExit("shared boundary leaves no Main tokens to replay")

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
        prefix_ids=domain_ids[:domain_index],
        token_pieces=domain_committer.id_bytes,
        special_tokens={
            token_id: tokenizer.convert_ids_to_tokens(token_id)
            for token_id in tokenizer.all_special_ids
        },
        top_k=args.top_k,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id or 0,
        max_batch_rows=args.tree_width,
        tree_attention=args.tree_attention_simulation,
    )
    assigner = AttachmentCorpusAssigner(
        args.assigner_script, args.index, main_committer
    )
    prefix_bytes = b"".join(
        domain_committer.id_bytes[token_id] for token_id in domain_ids[:domain_index]
    )
    stream = Phase3StreamState(
        adapter,
        domain_committer,
        initial_history=prefix_bytes,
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
            min_conditional_output_mass=args.min_conditional_output_mass,
        ),
        stream.resolve_status,
        special_to_main=special_to_main,
    )
    main_committer_seconds_before = main_committer.elapsed_seconds
    domain_committer_seconds_before = domain_committer.elapsed_seconds
    assigner_seconds_before = assigner.elapsed_seconds
    result = replay_main_tokens(
        converter,
        stream,
        [
            (token_id, main_committer.id_bytes[token_id])
            for token_id in selected_main_ids
        ],
        initial_context=prefix_bytes,
    )
    output = result.to_dict()
    main_committer_seconds = (
        main_committer.elapsed_seconds - main_committer_seconds_before
    )
    domain_committer_seconds = (
        domain_committer.elapsed_seconds - domain_committer_seconds_before
    )
    assigner_seconds = assigner.elapsed_seconds - assigner_seconds_before
    committer_seconds = main_committer_seconds + domain_committer_seconds
    cpu_seconds = committer_seconds + assigner_seconds
    output.update(
        {
            "committer_seconds": committer_seconds,
            "assigner_seconds": assigner_seconds,
            "committer_assigner_seconds": cpu_seconds,
            "committer_assigner_seconds_per_main_token": (
                cpu_seconds / result.token_count if result.token_count else 0.0
            ),
            "cpu_to_model_forward_time_ratio": (
                cpu_seconds / result.model_forward_seconds
                if result.model_forward_seconds
                else 0.0
            ),
        }
    )
    for item in output["highest_assigner_mass_steps"]:
        item["main_token"] = main_committer.tokenizer.convert_ids_to_tokens(
            item["main_token_id"]
        )
    for item in output["zero_probability_steps"]:
        item["main_token"] = main_committer.tokenizer.convert_ids_to_tokens(
            item["main_token_id"]
        )
    if args.summary_only:
        output.pop("steps", None)
    output.update(
        {
            "domain_model": args.domain_model,
            "main_tokenizer": args.main_tokenizer,
            "shared_boundary_bytes": boundary,
            "domain_prefix_tokens": domain_index,
            "main_prefix_tokens": main_index,
            "fast_domain_committer": domain_committer.using_fast_core,
            "fast_main_committer": main_committer.using_fast_core,
        }
    )
    print(json.dumps(output, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
