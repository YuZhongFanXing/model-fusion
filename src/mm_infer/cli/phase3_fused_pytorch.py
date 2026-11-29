"""End-to-end PyTorch Phase 3 fusion across one GPU and two MIG workers."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import time


PROMPTS = {
    "prose": "Explain why regular exercise improves long-term health in clear prose.",
    "code": "Write a Python function that computes a moving average and validates its window size.",
    "structured": "Return a JSON object and a LaTeX equation summarizing pressure measurements for two gas wells.",
    "gas": "Explain how pressure decline and flowback strategy affect shale gas well production.",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-model", required=True)
    parser.add_argument("--domain-model", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--domain-device", required=True)
    parser.add_argument("--base-device", required=True)
    parser.add_argument("--main-device", default="cuda:0")
    parser.add_argument(
        "--main-cuda-visible-device",
        default="",
        help=(
            "Physical GPU index/UUID exposed to the Main process. Required for "
            "CUDA runs unless CUDA_VISIBLE_DEVICES is already set."
        ),
    )
    parser.add_argument("--max-main-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--forced-main-token-ids",
        help=(
            "Diagnostic-only JSON array of Main token IDs. When set, retain the "
            "normal Main forward and conversion path but commit these IDs instead "
            "of sampling, so another backend's exact sequence can be replayed."
        ),
    )
    parser.add_argument(
        "--dataset",
        help="Frozen JSONL dataset; each row needs item_id, category, prompt and prompt_sha256.",
    )
    parser.add_argument(
        "--raw-prompt",
        action="store_true",
        help=(
            "Use the dataset prompt verbatim instead of applying the Main chat "
            "template. Intended for parity with the vLLM completions endpoint."
        ),
    )
    parser.add_argument(
        "--categories", nargs="+", choices=tuple(PROMPTS), default=tuple(PROMPTS)
    )
    parser.add_argument(
        "--item-ids",
        nargs="+",
        help="Optional exact item_id subset from --dataset (categories still apply).",
    )
    parser.add_argument(
        "--modes", nargs="+", choices=("greedy", "sampling"),
        default=("greedy", "sampling"),
    )
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--prefix-rescue-top-k", type=int, default=0)
    parser.add_argument("--theta", type=float, default=0.05)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--tree-width", type=int, default=4)
    parser.add_argument("--beam-limit", type=int, default=8)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--fusion-weight", type=float, default=1.0)
    parser.add_argument(
        "--max-fusion-kl",
        type=float,
        default=None,
        help="Optional per-step KL(fused || Main) trust region; disabled by default.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume completed cases from OUTPUT.checkpoint.jsonl.",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Do not print the full result JSON."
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


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _diagnostic_symbols(symbols) -> list[object]:
    """Return a stable JSON representation for byte/special stream symbols."""
    return [
        int(symbol)
        if isinstance(symbol, int)
        else {"special": str(getattr(symbol, "name", symbol))}
        for symbol in symbols
    ]


def _validate_parallel_model_contract(args) -> str:
    if args.domain_device == args.base_device:
        raise ValueError("Domain and Base must use different CUDA/MIG devices")
    domain_tokenizer = Path(args.domain_model) / "tokenizer.json"
    base_tokenizer = Path(args.base_model) / "tokenizer.json"
    for path in (domain_tokenizer, base_tokenizer):
        if not path.is_file():
            raise ValueError(f"shared tokenizer contract file is missing: {path}")
    tokenizer_sha256 = _sha256_file(domain_tokenizer)
    if tokenizer_sha256 != _sha256_file(base_tokenizer):
        raise ValueError(
            "Phase3 requires Domain and Base to share an identical tokenizer.json"
        )
    return tokenizer_sha256


def _configure_main_cuda_visibility(args) -> str:
    if not str(args.main_device).startswith("cuda"):
        return ""
    visible = args.main_cuda_visible_device or os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    )
    if not visible:
        raise ValueError(
            "CUDA Main requires --main-cuda-visible-device or "
            "CUDA_VISIBLE_DEVICES"
        )
    os.environ["CUDA_VISIBLE_DEVICES"] = visible
    return visible


def _checkpoint_signature(
    args, dataset_sha256: str | None, tokenizer_sha256: str
) -> dict:
    return {
        "main_model": args.main_model,
        "domain_model": args.domain_model,
        "base_model": args.base_model,
        "domain_device": args.domain_device,
        "base_device": args.base_device,
        "main_device": args.main_device,
        "main_cuda_visible_device": args.main_cuda_visible_device,
        "max_main_tokens": args.max_main_tokens,
        "temperature": args.temperature,
        "seed": args.seed,
        "forced_main_token_ids": args.forced_main_token_ids,
        "categories": list(args.categories),
        "item_ids": list(args.item_ids) if args.item_ids is not None else None,
        "modes": list(args.modes),
        "top_k": args.top_k,
        "prefix_rescue_top_k": args.prefix_rescue_top_k,
        "theta": args.theta,
        "tau": args.tau,
        "tree_width": args.tree_width,
        "beam_limit": args.beam_limit,
        "max_depth": args.max_depth,
        "fusion_weight": args.fusion_weight,
        "max_fusion_kl": args.max_fusion_kl,
        "dataset_sha256": dataset_sha256,
        "raw_prompt": args.raw_prompt,
        "domain_base_tokenizer_sha256": tokenizer_sha256,
        "assigner_index": args.index,
        "assigner_index_sha256": _sha256_file(Path(args.index)),
    }


def _open_checkpoint(
    path: Path,
    signature: dict,
    expected_keys: list[tuple[str, str]],
    *,
    resume: bool,
) -> tuple[list[dict], float]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not resume:
        path.write_text(
            json.dumps({"type": "metadata", "signature": signature}) + "\n",
            encoding="utf-8",
        )
        return [], 0.0
    if not path.is_file():
        raise ValueError(f"resume checkpoint does not exist: {path}")
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records or records[0] != {"type": "metadata", "signature": signature}:
        raise ValueError("resume checkpoint signature does not match this run")
    cases = []
    elapsed = 0.0
    for record in records[1:]:
        if record.get("type") != "case" or "case" not in record:
            raise ValueError("resume checkpoint contains an invalid record")
        cases.append(record["case"])
        elapsed = float(record["elapsed_seconds"])
    actual_keys = [(case["name"], case["mode"]) for case in cases]
    if actual_keys != expected_keys[: len(actual_keys)]:
        raise ValueError("resume checkpoint cases are not the expected prefix")
    return cases, elapsed


def _append_checkpoint_case(
    path: Path, case: dict, elapsed_seconds: float
) -> None:
    record = {
        "type": "case",
        "elapsed_seconds": elapsed_seconds,
        "case": case,
    }
    with path.open("a", encoding="utf-8") as destination:
        destination.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        destination.flush()
        os.fsync(destination.fileno())


def _write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _shutdown_model_workers(
    workers, *, ack_timeout: float = 30.0, join_timeout: float = 15.0
) -> list[str]:
    """Close CUDA workers with an explicit release acknowledgment."""
    failures = []
    for name, connection, _process in workers:
        try:
            connection.send({"command": "close"})
        except (BrokenPipeError, EOFError, OSError) as exc:
            failures.append(f"{name} close send failed: {exc}")
    for name, connection, process in workers:
        try:
            if not connection.poll(ack_timeout):
                failures.append(f"{name} did not acknowledge CUDA release")
            else:
                response = connection.recv()
                if response.get("status") != "closed":
                    failures.append(f"{name} invalid close response: {response}")
        except (BrokenPipeError, EOFError, OSError) as exc:
            failures.append(f"{name} close acknowledgment failed: {exc}")
        finally:
            connection.close()
        process.join(timeout=join_timeout)
        if process.is_alive():
            process.terminate()
            process.join(timeout=join_timeout)
        if process.is_alive():
            kill = getattr(process, "kill", None)
            if callable(kill):
                kill()
                process.join(timeout=join_timeout)
        if process.is_alive():
            failures.append(f"{name} worker remained alive after forced shutdown")
        elif process.exitcode not in (0, None):
            failures.append(f"{name} worker exited with code {process.exitcode}")
    return failures


def _load_dataset(
    path: str | None,
    categories: tuple[str, ...] | list[str],
    item_ids: tuple[str, ...] | list[str] | None = None,
):
    if path is None:
        return [
            {"item_id": name, "category": name, "prompt": PROMPTS[name]}
            for name in categories
        ], None
    dataset_path = Path(path)
    rows = []
    seen_ids = set()
    seen_prompts = set()
    for line_number, line in enumerate(
        dataset_path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = {"item_id", "category", "prompt", "prompt_sha256"} - set(row)
        if missing:
            raise ValueError(f"dataset line {line_number} lacks {sorted(missing)}")
        if row["category"] not in PROMPTS:
            raise ValueError(f"unknown category on line {line_number}: {row['category']}")
        actual_hash = _sha256_text(row["prompt"])
        if actual_hash != row["prompt_sha256"]:
            raise ValueError(f"prompt hash mismatch on line {line_number}")
        if row["item_id"] in seen_ids:
            raise ValueError(f"duplicate item_id on line {line_number}: {row['item_id']}")
        if actual_hash in seen_prompts:
            raise ValueError(f"duplicate prompt on line {line_number}: {row['item_id']}")
        seen_ids.add(row["item_id"])
        seen_prompts.add(actual_hash)
        if row["category"] in categories and (
            item_ids is None or row["item_id"] in item_ids
        ):
            rows.append(row)
    if not rows:
        raise ValueError("dataset selection is empty")
    if item_ids is not None:
        selected_ids = {row["item_id"] for row in rows}
        missing_ids = set(item_ids) - selected_ids
        if missing_ids:
            raise ValueError(f"requested item_ids not selected: {sorted(missing_ids)}")
    return rows, hashlib.sha256(dataset_path.read_bytes()).hexdigest()


def _percentile(values, quantile):
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[math.ceil(quantile * len(ordered)) - 1]


def _max_zero_commit_streak(steps):
    longest = 0
    current = 0
    for step in steps:
        if step["committed_domain_tokens"]:
            current = 0
        else:
            current += 1
            longest = max(longest, current)
    return longest


def _distribution_map(distribution):
    return {
        token_id: logprob
        for token_id, logprob in zip(
            distribution.token_ids, distribution.logprobs, strict=True
        )
        if math.isfinite(logprob)
    }


def _distribution_maps(result):
    domain = _distribution_map(result.distributions[0])
    base = _distribution_map(result.distributions[1])
    common = set(domain) & set(base)
    return (
        domain,
        base,
        {token_id: domain[token_id] for token_id in common},
        {token_id: base[token_id] for token_id in common},
    )


def _summarize_case(name, category, mode, prompt, generated_ids, generated_text, steps):
    count = len(steps)
    mean = lambda key: (
        sum(step[key] for step in steps) / count if count else 0.0
    )
    output = {
        "name": name,
        "category": category,
        "mode": mode,
        "prompt": prompt,
        "generated_main_tokens": count,
        "generated_main_token_ids": generated_ids,
        "generated_text": generated_text,
        "logical_forwards": sum(step["logical_forwards"] for step in steps),
        "logical_forwards_per_main_token": mean("logical_forwards"),
        "wasted_forwards": sum(step["wasted_forwards"] for step in steps),
        "wasted_forward_rate": (
            sum(step["wasted_forwards"] for step in steps)
            / max(1, sum(step["logical_forwards"] for step in steps))
        ),
        "zero_forward_rate": sum(
            step["logical_forwards"] == 0 for step in steps
        ) / max(1, count),
        "round_depth_histogram": dict(
            sorted(Counter(step["round_depth"] for step in steps).items())
        ),
        "max_depth_step_count": sum(step["reached_max_depth"] for step in steps),
        "rebuild_count": sum(step["rebuild_events"] for step in steps),
        "tree_hit_domain_tokens": sum(step["tree_hits"] for step in steps),
        "committed_domain_token_count": sum(
            step["committed_domain_tokens"] for step in steps
        ),
        "max_zero_domain_commit_streak": _max_zero_commit_streak(steps),
        "max_pending_domain_bytes": max(
            (step.get("pending_domain_bytes", 0) for step in steps),
            default=0,
        ),
        "final_pending_domain_bytes": (
            steps[-1].get("pending_domain_bytes", 0) if steps else 0
        ),
        "diff_applied_steps": sum(step["diff_token_count"] > 0 for step in steps),
        "mean_diff_token_count": mean("diff_token_count"),
        "fusion_early_exit_steps": sum(
            bool(step["fusion_early_exit_reason"]) for step in steps
        ),
        "main_changed_from_raw_sample": sum(
            step["sampled_token_id"] != step["raw_main_sample"] for step in steps
        ),
        "domain_sample_support_rate": sum(
            step["domain_sample_probability"] > 0.0 for step in steps
        ) / max(1, count),
        "base_sample_support_rate": sum(
            step["base_sample_probability"] > 0.0 for step in steps
        ) / max(1, count),
        "joint_sample_support_rate": sum(
            step["joint_sample_support"] for step in steps
        ) / max(1, count),
        "main_forward_seconds_p50": _percentile(
            [step["main_forward_seconds"] for step in steps], 0.50
        ),
        "main_forward_seconds_p90": _percentile(
            [step["main_forward_seconds"] for step in steps], 0.90
        ),
        "tree_forward_seconds_p50": _percentile(
            [step["tree_forward_seconds"] for step in steps], 0.50
        ),
        "tree_forward_seconds_p90": _percentile(
            [step["tree_forward_seconds"] for step in steps], 0.90
        ),
        "payload_ready_seconds_p50": _percentile(
            [step.get("payload_ready_seconds", 0.0) for step in steps], 0.50
        ),
        "payload_ready_seconds_p90": _percentile(
            [step.get("payload_ready_seconds", 0.0) for step in steps], 0.90
        ),
        "payload_ready_seconds_p99": _percentile(
            [step.get("payload_ready_seconds", 0.0) for step in steps], 0.99
        ),
        "payload_uncovered_seconds_p50": _percentile(
            [step.get("payload_uncovered_seconds", 0.0) for step in steps], 0.50
        ),
        "payload_uncovered_seconds_p90": _percentile(
            [step.get("payload_uncovered_seconds", 0.0) for step in steps], 0.90
        ),
        "payload_uncovered_seconds_p99": _percentile(
            [step.get("payload_uncovered_seconds", 0.0) for step in steps], 0.99
        ),
        "aggregate_payload_uncovered_rate": (
            sum(step.get("payload_uncovered_seconds", 0.0) for step in steps)
            / max(
                1e-300,
                sum(step.get("payload_ready_seconds", 0.0) for step in steps),
            )
        ),
        "payload_uncovered_exceeds_mean_tree_forward_rate": (
            sum(
                step.get("payload_uncovered_seconds", 0.0)
                > step["tree_forward_seconds"] / max(1, step["logical_forwards"])
                for step in steps
                if step["logical_forwards"] > 0
            )
            / max(1, sum(step["logical_forwards"] > 0 for step in steps))
        ),
        "domain_forward_seconds_p50": _percentile(
            [step["domain_forward_seconds"] for step in steps], 0.50
        ),
        "domain_forward_seconds_p90": _percentile(
            [step["domain_forward_seconds"] for step in steps], 0.90
        ),
        "base_forward_seconds_p50": _percentile(
            [step["base_forward_seconds"] for step in steps], 0.50
        ),
        "base_forward_seconds_p90": _percentile(
            [step["base_forward_seconds"] for step in steps], 0.90
        ),
        "cpu_seconds_p50": _percentile(
            [step["cpu_seconds"] for step in steps], 0.50
        ),
        "cpu_seconds_p90": _percentile(
            [step["cpu_seconds"] for step in steps], 0.90
        ),
        "step_seconds_p50": _percentile(
            [step["step_seconds"] for step in steps], 0.50
        ),
        "step_seconds_p90": _percentile(
            [step["step_seconds"] for step in steps], 0.90
        ),
        "models": {},
        "steps": steps,
    }
    for model_index, model_name in enumerate(("domain", "base")):
        prefix = f"model_{model_index}_"
        output["models"][model_name] = {
            "mean_committed": mean(prefix + "committed"),
            "mean_ngram": mean(prefix + "ngram"),
            "mean_dropped": mean(prefix + "dropped"),
            "mean_dropped_topk": mean(prefix + "dropped_topk"),
            "mean_dropped_theta": mean(prefix + "dropped_theta"),
            "mean_impossible": mean(prefix + "impossible"),
            "mean_unknown": mean(prefix + "unknown"),
            "mean_output_mass": mean(prefix + "output_mass"),
            "mean_assigner_output_share": mean(prefix + "assigner_output_share"),
            "aggregate_assigner_output_share": (
                sum(step[prefix + "ngram"] for step in steps)
                / max(
                    1e-300,
                    sum(step[prefix + "output_mass"] for step in steps),
                )
            ),
        }
    return output


def _run_case(
    *,
    name,
    category,
    mode,
    prompt,
    args,
    torch,
    main_model,
    main_tokenizer,
    main_committer,
    domain_tokenizer,
    domain_committer,
    adapter,
    assigner,
    converter_types,
):
    (
        ConversionConfig,
        Phase3Converter,
        Phase3StreamState,
        SpecialSymbol,
        tfs_corrected_sparse_diff,
        audit_sparse_correction_torch,
        kl_trust_region_scale_torch,
    ) = converter_types
    from mm_infer.cli.phase3_independent_main_replay import (
        _prompt_bytes,
        _prompt_token_ids,
        _render_prompt,
        _token_piece,
    )
    from mm_infer.phase3_validation.replay import (
        _cpu_counters,
        _piece_symbols,
        _wasted_forward_groups,
    )

    rendered = (
        prompt
        if args.raw_prompt
        else _render_prompt(main_tokenizer, prompt, thinking=False)
    )
    main_prompt_ids = _prompt_token_ids(main_tokenizer, rendered)
    domain_prompt_ids = _prompt_token_ids(domain_tokenizer, rendered)
    prompt_bytes = _prompt_bytes(main_committer, main_prompt_ids)
    if prompt_bytes != _prompt_bytes(domain_committer, domain_prompt_ids):
        raise ValueError("Main and Domain prompt bytes differ")
    adapter.set_prefix(
        domain_prompt_ids,
        pad_token_id=(domain_tokenizer.pad_token_id or domain_tokenizer.eos_token_id or 0),
    )

    domain_specials = {
        SpecialSymbol(domain_tokenizer.convert_ids_to_tokens(token_id)): token_id
        for token_id in domain_committer.special_ids
    }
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
            prefix_rescue_top_k=args.prefix_rescue_top_k,
        ),
        stream.resolve_status,
    )

    input_ids = torch.tensor(
        [main_prompt_ids], dtype=torch.long, device=args.main_device
    )
    past = None
    next_input = input_ids
    generator = torch.Generator(device=args.main_device)
    generator.manual_seed(args.seed)
    generated_ids = []
    generated_pieces = []
    history = prompt_bytes
    # The prompt is already fixed in Main KV.  Tokenize only the generated segment
    # while retaining its open pretoken/partial UTF-8 context across Main steps.
    main_boundary_history = b""
    steps = []
    forced_main_token_ids = (
        tuple(json.loads(args.forced_main_token_ids))
        if args.forced_main_token_ids is not None
        else None
    )
    step_count = (
        len(forced_main_token_ids)
        if forced_main_token_ids is not None
        else args.max_main_tokens
    )
    for step_index in range(1, step_count + 1):
        step_started = time.perf_counter()
        if next_input.device.type == "cuda":
            torch.cuda.synchronize(next_input.device)
        main_started = time.perf_counter()
        with torch.inference_mode():
            main_output = main_model(
                input_ids=next_input,
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
            )
        torch.cuda.synchronize(next_input.device)
        main_seconds = time.perf_counter() - main_started
        main_logits = main_output.logits[0, -1, :].float()
        past = main_output.past_key_values

        cpu_before = _cpu_counters(converter, stream)
        if forced_main_token_ids is not None:
            adapter.debug_calls.clear()
        tree_before = adapter.forward_seconds
        domain_tree_before = adapter.domain_forward_seconds
        base_tree_before = adapter.base_forward_seconds
        payload_started = time.perf_counter()
        diagnostic_state_before = None
        if forced_main_token_ids is not None:
            diagnostic_state_before = {
                "domain_prefix": list(stream.domain_prefix),
                "committed_symbols": _diagnostic_symbols(stream.committed_symbols),
                "root_path": list(stream.root.path),
                "root_children": [
                    list(child.path) for child in (stream.root.children or ())
                ],
            }
        conversion = converter.convert(
            stream.roots(),
            context=history,
            prefix=main_committer.pretoken_tail(main_boundary_history),
        )
        payload_ready_seconds = time.perf_counter() - payload_started
        tree_seconds = adapter.forward_seconds - tree_before
        domain_tree_seconds = (
            adapter.domain_forward_seconds - domain_tree_before
        )
        base_tree_seconds = adapter.base_forward_seconds - base_tree_before
        cpu_after = _cpu_counters(converter, stream)
        domain_map, base_map, common_domain_map, common_base_map = (
            _distribution_maps(conversion)
        )
        diff = tfs_corrected_sparse_diff(
            base_logprobs_by_token=common_base_map,
            domain_logprobs_by_token=common_domain_map,
            tfs_z=0.99,
            entropy_guardrail_log_ratio=math.log(3.0),
            tokenizer_compatible=True,
        )
        fusion_scale, fusion_kl = kl_trust_region_scale_torch(
            main_logits,
            diff.token_ids,
            diff.deltas,
            weight=args.fusion_weight,
            temperature=args.temperature,
            max_kl=args.max_fusion_kl,
        )
        effective_weight = args.fusion_weight * fusion_scale
        audit = audit_sparse_correction_torch(
            main_logits / args.temperature,
            common_domain_map,
            common_base_map,
            dict(zip(diff.token_ids, diff.deltas, strict=True)),
            weight=effective_weight / args.temperature,
        )
        raw_top1 = int(main_logits.argmax().item())
        fused_logits = main_logits.clone()
        if diff.token_ids:
            token_ids = torch.tensor(diff.token_ids, device=fused_logits.device)
            deltas = torch.tensor(
                diff.deltas, dtype=fused_logits.dtype, device=fused_logits.device
            )
            fused_logits[token_ids] += effective_weight * deltas
        if forced_main_token_ids is not None:
            raw_sample = raw_top1
            sampled_id = int(forced_main_token_ids[step_index - 1])
        elif mode == "greedy":
            raw_sample = raw_top1
            sampled_id = int(fused_logits.argmax().item())
        else:
            raw_generator = torch.Generator(device=args.main_device)
            raw_generator.set_state(generator.get_state())
            raw_probabilities = torch.softmax(main_logits / args.temperature, dim=-1)
            raw_sample = int(
                torch.multinomial(
                    raw_probabilities, 1, generator=raw_generator
                ).item()
            )
            probabilities = torch.softmax(fused_logits / args.temperature, dim=-1)
            sampled_id = int(
                torch.multinomial(probabilities, 1, generator=generator).item()
            )
        piece = _token_piece(main_committer, sampled_id)
        forward_root = stream.domain_prefix
        committed_symbols = stream.committed_symbols + _piece_symbols(piece)
        update = stream.append_main(piece)
        wasted = _wasted_forward_groups(
            conversion.trace.forward_groups,
            forward_root,
            committed_symbols,
            adapter,
        )
        if isinstance(piece, bytes):
            history += piece
            main_boundary_history += piece
            generated_pieces.append(piece)
        else:
            # An atomic structural symbol breaks byte/pretoken continuity.
            # Production Phase3Session resets its conversion context at the
            # same boundary; retaining pre-special bytes here makes the
            # assigner and committer observe a history that cannot exist in
            # the production state machine.
            history = b""
            main_boundary_history = b""
        generated_ids.append(sampled_id)
        ledgers = conversion.ledgers
        step = {
            "step": step_index,
            "sampled_token_id": sampled_id,
            "sampled_text": (
                piece.decode("utf-8", errors="replace")
                if isinstance(piece, bytes)
                else f"<{piece.name}>"
            ),
            "raw_main_top1": raw_top1,
            "raw_main_sample": raw_sample,
            "logical_forwards": conversion.trace.forward_count,
            "wasted_forwards": wasted,
            "round_depth": len(conversion.trace.rounds),
            "reached_max_depth": bool(conversion.trace.rounds)
            and conversion.trace.rounds[-1].depth == args.max_depth,
            "rebuild_events": update.rebuild_events,
            "committed_domain_tokens": len(update.committed_domain_tokens),
            "committed_domain_token_ids": list(update.committed_domain_tokens),
            "tree_hits": len(update.committed_domain_tokens) - update.rebuild_events,
            "pending_domain_symbols": len(stream.committed_symbols),
            "pending_domain_bytes": sum(
                isinstance(symbol, int) for symbol in stream.committed_symbols
            ),
            "diff_token_count": len(diff.token_ids),
            "fusion_early_exit_reason": diff.early_exit_reason,
            "fusion_scale": fusion_scale,
            "fusion_kl_to_main": fusion_kl,
            "fusion_trust_region_limited": fusion_scale < 1.0 - 1e-6,
            "distribution_audit_reference": (
                "mass_corrected_all_common_support_ablation"
            ),
            "domain_sample_probability": math.exp(domain_map.get(sampled_id, -math.inf)),
            "base_sample_probability": math.exp(base_map.get(sampled_id, -math.inf)),
            "joint_sample_support": sampled_id in common_domain_map,
            "main_forward_seconds": main_seconds,
            "tree_forward_seconds": tree_seconds,
            "payload_ready_seconds": payload_ready_seconds,
            "payload_uncovered_seconds": max(
                0.0, payload_ready_seconds - tree_seconds
            ),
            "domain_forward_seconds": domain_tree_seconds,
            "base_forward_seconds": base_tree_seconds,
            "cpu_seconds": (cpu_after[1] - cpu_before[1])
            + (cpu_after[3] - cpu_before[3]),
            **audit,
        }
        if forced_main_token_ids is not None:
            step["conversion_distributions"] = [
                {
                    "token_ids": list(distribution.token_ids),
                    "logprobs": list(distribution.logprobs),
                }
                for distribution in conversion.distributions
            ]
        if forced_main_token_ids is not None:
            step["diagnostic_tree_calls"] = list(adapter.debug_calls)
            step["diagnostic_state_before"] = diagnostic_state_before
            step["diagnostic_acceptance_paths"] = [
                list(path) for path in conversion.trace.acceptance_paths
            ]
            step["diagnostic_forward_paths"] = [
                list(path) for path in conversion.trace.forward_paths
            ]
            step["diagnostic_state_after"] = {
                "domain_prefix": list(stream.domain_prefix),
                "committed_symbols": _diagnostic_symbols(stream.committed_symbols),
                "root_path": list(stream.root.path),
                "root_children": [
                    list(child.path) for child in (stream.root.children or ())
                ],
                "committed_domain_token_ids": list(update.committed_domain_tokens),
                "rebuild_events": update.rebuild_events,
            }
        for model_index, ledger in enumerate(ledgers):
            prefix = f"model_{model_index}_"
            step.update(
                {
                    prefix + "committed": ledger.committed,
                    prefix + "ngram": ledger.ngram,
                    prefix + "dropped": ledger.dropped,
                    prefix + "dropped_topk": ledger.dropped_topk,
                    prefix + "dropped_theta": ledger.dropped_theta,
                    prefix + "impossible": ledger.impossible,
                    prefix + "unknown": ledger.unknown,
                    prefix + "output_mass": conversion.output_mass[model_index],
                    prefix + "assigner_output_share": (
                        ledger.ngram / conversion.output_mass[model_index]
                        if conversion.output_mass[model_index]
                        else 0.0
                    ),
                }
            )
        step["step_seconds"] = time.perf_counter() - step_started
        steps.append(step)
        # Atomic/structural Main symbols (for example <think>) reset tokenizer
        # byte context but do not end generation.  Only Main EOS is terminal.
        if sampled_id == main_tokenizer.eos_token_id:
            break
        next_input = torch.tensor(
            [[sampled_id]], dtype=torch.long, device=args.main_device
        )

    del input_ids, next_input, past
    return _summarize_case(
        name,
        category,
        mode,
        prompt,
        generated_ids,
        b"".join(generated_pieces).decode("utf-8", errors="replace"),
        steps,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_main_tokens <= 0:
        raise SystemExit("--max-main-tokens must be positive")
    if args.max_fusion_kl is not None and args.max_fusion_kl < 0.0:
        raise SystemExit("--max-fusion-kl must be non-negative")
    if args.forced_main_token_ids is not None:
        try:
            forced_ids = json.loads(args.forced_main_token_ids)
        except json.JSONDecodeError as exc:
            raise SystemExit("--forced-main-token-ids must be a JSON array") from exc
        if (
            not isinstance(forced_ids, list)
            or not forced_ids
            or any(
                isinstance(token_id, bool)
                or not isinstance(token_id, int)
                or token_id < 0
                for token_id in forced_ids
            )
        ):
            raise SystemExit(
                "--forced-main-token-ids must be a non-empty JSON array of "
                "non-negative integers"
            )
    try:
        domain_base_tokenizer_sha256 = _validate_parallel_model_contract(args)
        main_cuda_visible_device = _configure_main_cuda_visibility(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from mm_infer.domain.tfs_sparse_diff import tfs_corrected_sparse_diff
    from mm_infer.phase3_validation.fusion_audit import (
        audit_sparse_correction_torch,
        kl_trust_region_scale_torch,
    )
    from mm_infer.phase3_validation import (
        AttachmentCommitter,
        AttachmentCorpusAssigner,
        ConversionConfig,
        Phase3Converter,
        Phase3StreamState,
        RemoteDualModelAdapter,
        SpecialSymbol,
        torch_model_worker,
    )

    context = mp.get_context("spawn")
    domain_parent, domain_child = context.Pipe()
    base_parent, base_child = context.Pipe()
    domain_process = context.Process(
        target=torch_model_worker,
        kwargs={
            "connection": domain_child,
            "cuda_device": args.domain_device,
            "model_path": args.domain_model,
            "top_k": args.top_k,
            "tree_width": args.tree_width,
            "max_depth": args.max_depth,
        },
    )
    base_process = context.Process(
        target=torch_model_worker,
        kwargs={
            "connection": base_child,
            "cuda_device": args.base_device,
            "model_path": args.base_model,
            "top_k": args.top_k,
            "tree_width": args.tree_width,
            "max_depth": args.max_depth,
        },
    )
    domain_process.start()
    base_process.start()
    domain_child.close()
    base_child.close()
    try:
        for connection, name in ((domain_parent, "Domain"), (base_parent, "Base")):
            response = connection.recv()
            if response.get("status") != "ready":
                raise RuntimeError(f"{name} worker failed to start: {response}")

        main_model = AutoModelForCausalLM.from_pretrained(
            args.main_model,
            local_files_only=True,
            trust_remote_code=True,
            dtype=torch.bfloat16,
        ).to(args.main_device)
        main_model.eval()
        main_tokenizer = AutoTokenizer.from_pretrained(
            args.main_model, local_files_only=True, trust_remote_code=True
        )
        domain_tokenizer = AutoTokenizer.from_pretrained(
            args.domain_model, local_files_only=True, trust_remote_code=True
        )
        main_committer = AttachmentCommitter(
            args.committer_script, args.main_model, fast=True
        )
        domain_committer = AttachmentCommitter(
            args.committer_script, args.domain_model, fast=True
        )
        domain_specials = {
            token_id: domain_tokenizer.convert_ids_to_tokens(token_id)
            for token_id in domain_committer.special_ids
        }
        adapter = RemoteDualModelAdapter(
            domain_parent,
            base_parent,
            token_pieces=domain_committer.id_bytes,
            special_tokens=domain_specials,
        )
        assigner = AttachmentCorpusAssigner(
            args.assigner_script, args.index, main_committer
        )
        converter_types = (
            ConversionConfig,
            Phase3Converter,
            Phase3StreamState,
            SpecialSymbol,
            tfs_corrected_sparse_diff,
            audit_sparse_correction_torch,
            kl_trust_region_scale_torch,
        )
        dataset_rows, dataset_sha256 = _load_dataset(
            args.dataset, args.categories, args.item_ids
        )
        if args.forced_main_token_ids is not None and (
            len(dataset_rows) != 1 or len(args.modes) != 1
        ):
            raise RuntimeError(
                "--forced-main-token-ids requires exactly one dataset row and one mode"
            )
        expected_keys = [
            (row["item_id"], mode)
            for row in dataset_rows
            for mode in args.modes
        ]
        signature = _checkpoint_signature(
            args, dataset_sha256, domain_base_tokenizer_sha256
        )
        checkpoint = Path(args.output + ".checkpoint.jsonl")
        try:
            cases, prior_elapsed = _open_checkpoint(
                checkpoint,
                signature,
                expected_keys,
                resume=args.resume,
            )
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        resumed_case_count = len(cases)
        started = time.perf_counter()
        for row in dataset_rows:
            name = row["item_id"]
            category = row["category"]
            prompt = row["prompt"]
            for mode in args.modes:
                if (name, mode) in expected_keys[: len(cases)]:
                    continue
                cases.append(
                    _run_case(
                        name=name,
                        category=category,
                        mode=mode,
                        prompt=prompt,
                        args=args,
                        torch=torch,
                        main_model=main_model,
                        main_tokenizer=main_tokenizer,
                        main_committer=main_committer,
                        domain_tokenizer=domain_tokenizer,
                        domain_committer=domain_committer,
                        adapter=adapter,
                        assigner=assigner,
                        converter_types=converter_types,
                    )
                )
                _append_checkpoint_case(
                    checkpoint,
                    cases[-1],
                    prior_elapsed + time.perf_counter() - started,
                )
                print(
                    f"completed {len(cases)}/{len(dataset_rows) * len(args.modes)} "
                    f"item={name} mode={mode} tokens={cases[-1]['generated_main_tokens']}",
                    file=sys.stderr,
                    flush=True,
                )
        output = {
            "mode": "phase3_fused_pytorch",
            "main_model": args.main_model,
            "domain_model": args.domain_model,
            "base_model": args.base_model,
            "domain_base_tokenizer_sha256": domain_base_tokenizer_sha256,
            "assigner_index": args.index,
            "assigner_index_sha256": _sha256_file(Path(args.index)),
            "main_device": args.main_device,
            "main_cuda_visible_device": main_cuda_visible_device,
            "domain_device": args.domain_device,
            "base_device": args.base_device,
            "fusion_weight": args.fusion_weight,
            "max_fusion_kl": args.max_fusion_kl,
            "max_main_tokens": args.max_main_tokens,
            "categories": list(args.categories),
            "modes": list(args.modes),
            "top_k": args.top_k,
            "prefix_rescue_top_k": args.prefix_rescue_top_k,
            "theta": args.theta,
            "tau": args.tau,
            "tree_width": args.tree_width,
            "beam_limit": args.beam_limit,
            "max_depth": args.max_depth,
            "seed": args.seed,
            "forced_main_token_ids": (
                json.loads(args.forced_main_token_ids)
                if args.forced_main_token_ids is not None
                else None
            ),
            "temperature": args.temperature,
            "dataset": args.dataset,
            "dataset_sha256": dataset_sha256,
            "item_ids": list(args.item_ids) if args.item_ids is not None else None,
            "raw_prompt": args.raw_prompt,
            "elapsed_seconds": prior_elapsed + time.perf_counter() - started,
            "resumed_case_count": resumed_case_count,
            "cases": cases,
        }
        destination = Path(args.output)
        _write_json_atomic(destination, output)
        checkpoint.unlink(missing_ok=True)
        if not args.quiet:
            print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    finally:
        shutdown_failures = _shutdown_model_workers(
            (
                ("Domain", domain_parent, domain_process),
                ("Base", base_parent, base_process),
            )
        )
        if shutdown_failures:
            message = "; ".join(shutdown_failures)
            if sys.exception() is None:
                raise RuntimeError(f"model worker shutdown failed: {message}")
            print(f"model worker shutdown also failed: {message}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
