"""Replay independently generated Main tokens through a real Domain tree."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-model", required=True)
    parser.add_argument("--domain-model", required=True)
    parser.add_argument(
        "--conversion-role",
        choices=("domain", "base"),
        default="domain",
        help="Label the single conversion model without changing algorithm behavior.",
    )
    parser.add_argument(
        "--prompt", default="请简要说明燃气轮机的主要作用。\n回答：\n"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-main-tokens", type=int, default=128)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--chat-template",
        action="store_true",
        help="Render the prompt as one user turn with a generation prompt.",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Keep model-specific thinking output when --chat-template is used.",
    )
    parser.add_argument("--output")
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


def _prompt_token_ids(tokenizer, prompt: str) -> tuple[int, ...]:
    return tuple(tokenizer.encode(prompt, add_special_tokens=False))


def _prompt_bytes(
    committer: AttachmentCommitter, token_ids: tuple[int, ...]
) -> bytes:
    return b"".join(
        committer.id_bytes[token_id]
        for token_id in token_ids
        if token_id in committer.id_bytes
        and not _is_atomic_special(committer, token_id)
    )


def _is_atomic_special(committer: AttachmentCommitter, token_id: int) -> bool:
    token = committer.tokenizer.convert_ids_to_tokens(token_id)
    return token_id in committer.tokenizer.all_special_ids or (
        isinstance(token, str) and token.startswith("<") and token.endswith(">")
    )


def _token_piece(committer: AttachmentCommitter, token_id: int):
    # committer.py excludes every tokenizer added token from its byte model.
    # Some structural markers (notably Qwen3/Qwen3.5 <think>) are added tokens
    # without appearing in Hugging Face ``all_special_ids``.  Treat the
    # committer's complete non-byte set as atomic symbols, matching the
    # production Phase3 session boundary contract.
    if token_id in committer.special_ids:
        return SpecialSymbol(committer.tokenizer.convert_ids_to_tokens(token_id))
    try:
        return committer.id_bytes[token_id]
    except KeyError:
        return SpecialSymbol(committer.tokenizer.convert_ids_to_tokens(token_id))


def _render_prompt(tokenizer, prompt: str, *, thinking: bool) -> str:
    if tokenizer.chat_template is None:
        raise ValueError("tokenizer does not define a chat template")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_main_tokens <= 0:
        raise SystemExit("--max-main-tokens must be positive")
    if args.temperature <= 0.0:
        raise SystemExit("--temperature must be positive")
    torch.manual_seed(args.seed)

    main_committer = AttachmentCommitter(
        args.committer_script, args.main_model, fast=True
    )
    domain_committer = AttachmentCommitter(
        args.committer_script, args.domain_model, fast=True
    )
    main_prompt_tokenizer = AutoTokenizer.from_pretrained(
        args.main_model, local_files_only=True, trust_remote_code=True
    )
    domain_prompt_tokenizer = AutoTokenizer.from_pretrained(
        args.domain_model, local_files_only=True, trust_remote_code=True
    )
    rendered_prompt = (
        _render_prompt(
            main_prompt_tokenizer, args.prompt, thinking=args.enable_thinking
        )
        if args.chat_template
        else args.prompt
    )
    main_prompt_ids = _prompt_token_ids(main_prompt_tokenizer, rendered_prompt)
    domain_prompt_ids = _prompt_token_ids(domain_prompt_tokenizer, rendered_prompt)
    main_prompt_bytes = _prompt_bytes(main_committer, main_prompt_ids)
    domain_prompt_bytes = _prompt_bytes(domain_committer, domain_prompt_ids)
    if main_prompt_bytes != domain_prompt_bytes:
        raise ValueError("prompt bytes differ between Main and Domain tokenizers")
    if not args.chat_template and main_prompt_bytes != rendered_prompt.encode("utf-8"):
        raise ValueError("prompt bytes changed under tokenizer")
    prompt_bytes = main_prompt_bytes

    main_model = AutoModelForCausalLM.from_pretrained(
        args.main_model,
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
    ).to(args.device)
    main_model.eval()
    input_ids = torch.tensor(
        [main_prompt_ids], dtype=torch.long, device=args.device
    )
    started = time.perf_counter()
    with torch.inference_mode():
        generated = main_model.generate(
            input_ids=input_ids,
            max_new_tokens=args.max_main_tokens,
            do_sample=args.do_sample,
            temperature=args.temperature if args.do_sample else None,
            use_cache=True,
            eos_token_id=main_committer.tokenizer.eos_token_id,
            pad_token_id=(
                main_committer.tokenizer.pad_token_id
                or main_committer.tokenizer.eos_token_id
                or 0
            ),
        )
        if input_ids.device.type == "cuda":
            torch.cuda.synchronize(input_ids.device)
    main_generation_seconds = time.perf_counter() - started
    generated_main_ids = tuple(
        int(token_id) for token_id in generated[0, len(main_prompt_ids) :].tolist()
    )
    del generated, input_ids, main_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    domain_model = AutoModelForCausalLM.from_pretrained(
        args.domain_model,
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
    ).to(args.device)
    domain_model.eval()
    domain_tokenizer = domain_committer.tokenizer
    domain_specials = {
        SpecialSymbol(domain_tokenizer.convert_ids_to_tokens(token_id)): token_id
        for token_id in domain_tokenizer.all_special_ids
    }
    main_specials = {
        main_committer.tokenizer.convert_ids_to_tokens(token_id): token_id
        for token_id in main_committer.tokenizer.all_special_ids
    }
    for token_id in generated_main_ids:
        if token_id not in main_committer.id_bytes:
            name = main_committer.tokenizer.convert_ids_to_tokens(token_id)
            main_specials[name] = token_id
            domain_id = domain_tokenizer.convert_tokens_to_ids(name)
            if domain_tokenizer.convert_ids_to_tokens(domain_id) == name:
                domain_specials[SpecialSymbol(name)] = domain_id
    special_to_main = {
        symbol: main_specials[symbol.name]
        for symbol in domain_specials
        if symbol.name in main_specials
    }
    adapter = TorchCausalModelAdapter(
        domain_model,
        prefix_ids=domain_prompt_ids,
        token_pieces=domain_committer.id_bytes,
        special_tokens={
            token_id: symbol.name for symbol, token_id in domain_specials.items()
        },
        top_k=args.top_k,
        pad_token_id=domain_tokenizer.pad_token_id or domain_tokenizer.eos_token_id or 0,
        max_batch_rows=args.tree_width,
    )
    assigner = AttachmentCorpusAssigner(
        args.assigner_script, args.index, main_committer
    )
    stream = Phase3StreamState(
        adapter,
        domain_committer,
        initial_history=prompt_bytes,
        special_to_domain=domain_specials,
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
    replay_tokens = [
        (token_id, _token_piece(main_committer, token_id))
        for token_id in generated_main_ids
    ]
    result = replay_main_tokens(
        converter,
        stream,
        replay_tokens,
        initial_context=prompt_bytes,
        fixed_main_boundary=True,
    )
    generated_bytes = b"".join(
        piece for _, piece in replay_tokens if isinstance(piece, bytes)
    )
    output = result.to_dict()
    output.pop("steps", None)
    for item in output["zero_probability_steps"]:
        token_id = item["main_token_id"]
        item["token"] = main_committer.tokenizer.convert_ids_to_tokens(token_id)
        piece = _token_piece(main_committer, token_id)
        item["text"] = (
            piece.decode("utf-8", errors="replace")
            if isinstance(piece, bytes)
            else f"<{piece.name}>"
        )
    output.update(
        {
            "mode": (
                "independent_main_sampling_replay"
                if args.do_sample
                else "independent_main_greedy_replay"
            ),
            "sampling_temperature": args.temperature if args.do_sample else None,
            "sampling_seed": args.seed,
            "chat_template": args.chat_template,
            "thinking_enabled": args.enable_thinking if args.chat_template else None,
            "main_model": args.main_model,
            "domain_model": args.domain_model,
            "conversion_model": args.domain_model,
            "conversion_role": args.conversion_role,
            "requested_main_tokens": args.max_main_tokens,
            "generated_main_tokens": len(generated_main_ids),
            "generated_main_token_ids": generated_main_ids,
            "generated_text": generated_bytes.decode("utf-8", errors="replace"),
            "main_generation_seconds": main_generation_seconds,
            "main_tokens_per_second": (
                len(generated_main_ids) / main_generation_seconds
                if main_generation_seconds
                else 0.0
            ),
            "terminated_by_main_special": bool(generated_main_ids)
            and generated_main_ids[-1] in main_committer.tokenizer.all_special_ids,
            "fusion_applied": False,
            "tree_hit_domain_tokens": (
                result.committed_domain_token_count - result.rebuild_count
            ),
            "pending_uncommitted_symbols": len(stream.committed_symbols),
            "pending_uncommitted_bytes": sum(
                1 for symbol in stream.committed_symbols if isinstance(symbol, int)
            ),
            "fast_domain_committer": domain_committer.using_fast_core,
            "fast_main_committer": main_committer.using_fast_core,
        }
    )
    serialized = json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
