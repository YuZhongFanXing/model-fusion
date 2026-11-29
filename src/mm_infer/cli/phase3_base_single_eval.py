"""Formal teacher-forced Phase 3 evaluation for one Base conversion model."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--main-tokenizer", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--cuda-visible-device",
        default="",
        help="Physical GPU/MIG UUID exposed to this process.",
    )
    parser.add_argument("--max-main-tokens", type=int, default=128)
    parser.add_argument("--minimum-prefix-tokens", type=int, default=4)
    parser.add_argument(
        "--limit", type=int, default=0, help="Evaluate only the first N rows; 0 means all."
    )
    parser.add_argument(
        "--per-category-limit",
        type=int,
        default=0,
        help="Evaluate the first N rows in each category; 0 means all.",
    )
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--prefix-rescue-top-k", type=int, default=0)
    parser.add_argument("--theta", type=float, default=0.05)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--tree-width", type=int, default=4)
    parser.add_argument("--beam-limit", type=int, default=8)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_dataset(path: Path) -> tuple[list[dict], str]:
    rows = []
    seen_ids = set()
    seen_hashes = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = {"item_id", "category"} - set(row)
        if missing:
            raise ValueError(f"dataset line {line_number} lacks {sorted(missing)}")
        if "text" in row and "text_sha256" in row:
            content_key, hash_key = "text", "text_sha256"
        elif "prompt" in row and "prompt_sha256" in row:
            content_key, hash_key = "prompt", "prompt_sha256"
        else:
            raise ValueError(
                f"dataset line {line_number} needs text/text_sha256 or "
                "prompt/prompt_sha256"
            )
        digest = hashlib.sha256(row[content_key].encode("utf-8")).hexdigest()
        if digest != row[hash_key]:
            raise ValueError(f"text hash mismatch on line {line_number}")
        if row["item_id"] in seen_ids or digest in seen_hashes:
            raise ValueError(f"duplicate dataset row on line {line_number}")
        seen_ids.add(row["item_id"])
        seen_hashes.add(digest)
        row["evaluation_text"] = row[content_key]
        row["evaluation_text_sha256"] = digest
        rows.append(row)
    if not rows:
        raise ValueError("dataset is empty")
    return rows, _sha256_file(path)


def _offsets(token_ids, pieces) -> dict[int, int]:
    result = {0: 0}
    position = 0
    for index, token_id in enumerate(token_ids, 1):
        try:
            position += len(pieces[token_id])
        except KeyError as exc:
            raise ValueError(f"token {token_id} has no byte representation") from exc
        result[position] = index
    return result


def _common_boundary(
    base_ids, base_pieces, main_ids, main_pieces, minimum
) -> tuple[int, int, int]:
    base_offsets = _offsets(base_ids, base_pieces)
    main_offsets = _offsets(main_ids, main_pieces)
    candidates = [
        offset
        for offset, main_index in main_offsets.items()
        if main_index >= minimum and offset in base_offsets
    ]
    if not candidates:
        raise ValueError("no shared tokenizer boundary after the requested prefix")
    offset = min(candidates)
    return offset, base_offsets[offset], main_offsets[offset]


def _percentile(values, quantile):
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[math.ceil(quantile * len(ordered)) - 1]


def _select_rows(rows: list[dict], *, limit: int, per_category_limit: int) -> list[dict]:
    if limit and per_category_limit:
        raise ValueError("--limit and --per-category-limit are mutually exclusive")
    if limit:
        return rows[:limit]
    if not per_category_limit:
        return rows
    counts = Counter()
    selected = []
    for row in rows:
        category = row["category"]
        if counts[category] >= per_category_limit:
            continue
        counts[category] += 1
        selected.append(row)
    return selected


def _finite_or_none(value):
    return value if math.isfinite(value) else None


def _token_text(committer, token_id: int) -> str:
    piece = committer.id_bytes.get(token_id)
    if piece is not None:
        return piece.decode("utf-8", errors="replace")
    return f"<{committer.tokenizer.convert_ids_to_tokens(token_id)}>"


def _case_summary(
    row,
    result,
    *,
    main_committer,
    boundary_bytes,
    base_prefix_tokens,
    main_prefix_tokens,
    selected_main_ids,
) -> dict:
    output = result.to_dict()
    output["strict_cross_entropy_infinite"] = not math.isfinite(
        output["cross_entropy"]
    )
    output["cross_entropy"] = _finite_or_none(output["cross_entropy"])
    output["covered_token_cross_entropy"] = _finite_or_none(
        output["covered_token_cross_entropy"]
    )
    for index, step in enumerate(output["steps"], 1):
        step["step"] = index
        step["token"] = main_committer.tokenizer.convert_ids_to_tokens(
            step["main_token_id"]
        )
        step["text"] = _token_text(main_committer, step["main_token_id"])
    for item in output["zero_probability_steps"]:
        token_id = item["main_token_id"]
        index = item["step"] - 1
        item["token"] = main_committer.tokenizer.convert_ids_to_tokens(token_id)
        item["text"] = _token_text(main_committer, token_id)
        context_ids = selected_main_ids[max(0, index - 4) : index + 5]
        item["context"] = main_committer.tokenizer.decode(
            context_ids, skip_special_tokens=False
        )
    for key in ("highest_assigner_mass_steps", "highest_cpu_steps", "highest_forward_steps"):
        for item in output[key]:
            token_id = item["main_token_id"]
            item["token"] = main_committer.tokenizer.convert_ids_to_tokens(token_id)
            item["text"] = _token_text(main_committer, token_id)
    output.update(
        {
            "name": row["item_id"],
            "category": row["category"],
            "mode": "teacher_forced",
            "evaluation_text_sha256": row["evaluation_text_sha256"],
            "shared_boundary_bytes": boundary_bytes,
            "base_prefix_tokens": base_prefix_tokens,
            "main_prefix_tokens": main_prefix_tokens,
            "selected_main_token_ids": selected_main_ids,
            "special_excluded_token_count": (
                result.token_count - result.scored_token_count
            ),
        }
    )
    return output


def _aggregate_cases(cases: list[dict]) -> dict:
    all_steps = [step for case in cases for step in case["steps"]]
    token_count = len(all_steps)
    scored = [step for step in all_steps if step["scored"]]
    covered = [step for step in scored if step["probability"] > 0.0]
    zero_count = len(scored) - len(covered)
    nll = sum(-math.log(step["probability"]) for step in covered)
    forwards = sum(step["logical_forwards"] for step in all_steps)
    output_mass = sum(step["output_mass"] for step in all_steps)
    cpu_times = [step["committer_seconds"] + step["assigner_seconds"] for step in all_steps]
    forward_times = [step["model_forward_seconds"] for step in all_steps]
    forward_steps = [step for step in all_steps if step["logical_forwards"] > 0]
    mean_single_forward_times = [
        step["model_forward_seconds"] / step["logical_forwards"]
        for step in forward_steps
    ]
    mass_fields = {
        "S_c_per_main": "committed",
        "S_n_per_main": "ngram",
        "D_per_main": "dropped",
        "D_topk_per_main": "dropped_topk",
        "D_theta_per_main": "dropped_theta",
        "S_i_per_main": "impossible",
        "S_u_per_main": "unknown",
    }
    summary = {
        "case_count": len(cases),
        "main_tokens": token_count,
        "scored_tokens": len(scored),
        "special_excluded_tokens": token_count - len(scored),
        "zero_probability_tokens": zero_count,
        "support_rate": len(covered) / len(scored) if scored else 0.0,
        "strict_cross_entropy": None if zero_count else (nll / len(scored) if scored else 0.0),
        "strict_cross_entropy_infinite": bool(zero_count),
        "covered_token_cross_entropy": nll / len(covered) if covered else None,
        "zero_probability_step_mean_masses": {
            name: (
                sum(step[field] for step in scored if step["probability"] <= 0.0)
                / zero_count
                if zero_count
                else 0.0
            )
            for name, field in {
                "S_c": "committed",
                "S_n": "ngram",
                "S_i": "impossible",
                "S_u": "unknown",
                "D": "dropped",
                "D_topk": "dropped_topk",
                "D_theta": "dropped_theta",
            }.items()
        },
        "logical_forwards": forwards,
        "logical_forwards_per_main_token": forwards / token_count if token_count else 0.0,
        "wasted_forwards": sum(step["wasted_forwards"] for step in all_steps),
        "wasted_forward_rate": (
            sum(step["wasted_forwards"] for step in all_steps) / forwards
            if forwards
            else 0.0
        ),
        "zero_forward_rate": (
            sum(step["logical_forwards"] == 0 for step in all_steps) / token_count
            if token_count
            else 0.0
        ),
        "max_depth_rate": (
            sum(step["reached_max_depth"] for step in all_steps) / token_count
            if token_count
            else 0.0
        ),
        "round_depth_histogram": dict(
            sorted(Counter(str(step["round_depth"]) for step in all_steps).items())
        ),
        "rebuild_events": sum(step["rebuild_events"] for step in all_steps),
        "aggregate_assigner_output_share": (
            sum(step["ngram"] for step in all_steps) / output_mass
            if output_mass
            else 0.0
        ),
        "assigner_majority_step_rate": (
            sum(step["ngram"] > 0.5 for step in all_steps) / token_count
            if token_count
            else 0.0
        ),
        "cpu_risk_rates": {
            "over_tree_forward_total": (
                sum(cpu > forward for cpu, forward in zip(cpu_times, forward_times))
                / token_count
                if token_count
                else 0.0
            ),
            "over_mean_single_tree_forward": (
                sum(
                    step["committer_seconds"] + step["assigner_seconds"]
                    > step["model_forward_seconds"] / step["logical_forwards"]
                    for step in forward_steps
                )
                / len(forward_steps)
                if forward_steps
                else 0.0
            ),
        },
        "timing_seconds": {
            "committer_plus_assigner_cpu": {
                "p50": _percentile(cpu_times, 0.50),
                "p90": _percentile(cpu_times, 0.90),
                "p99": _percentile(cpu_times, 0.99),
            },
            "tree_forward_total_per_step": {
                "p50": _percentile(forward_times, 0.50),
                "p90": _percentile(forward_times, 0.90),
                "p99": _percentile(forward_times, 0.99),
            },
            "mean_single_tree_forward": {
                "p50": _percentile(mean_single_forward_times, 0.50),
                "p90": _percentile(mean_single_forward_times, 0.90),
                "p99": _percentile(mean_single_forward_times, 0.99),
            },
        },
    }
    for output_name, step_name in mass_fields.items():
        summary[output_name] = (
            sum(step[step_name] for step in all_steps) / token_count
            if token_count
            else 0.0
        )
    expensive = []
    for case in cases:
        for step in case["steps"]:
            expensive.append(
                {
                    "name": case["name"],
                    "category": case["category"],
                    "step": step["step"],
                    "main_token_id": step["main_token_id"],
                    "text": step["text"],
                    "logical_forwards": step["logical_forwards"],
                    "assigner_mass": step["ngram"],
                    "cpu_seconds": step["committer_seconds"] + step["assigner_seconds"],
                }
            )
    summary["highest_forward_steps"] = sorted(
        expensive,
        key=lambda item: (item["logical_forwards"], item["assigner_mass"]),
        reverse=True,
    )[:10]
    summary["highest_assigner_mass_steps"] = sorted(
        expensive,
        key=lambda item: item["assigner_mass"],
        reverse=True,
    )[:10]
    summary["highest_cpu_steps"] = sorted(
        expensive,
        key=lambda item: item["cpu_seconds"],
        reverse=True,
    )[:10]
    zero_tokens = Counter(
        (step["main_token_id"], step["text"])
        for step in scored
        if step["probability"] <= 0.0
    )
    summary["most_common_zero_probability_tokens"] = [
        {"main_token_id": token_id, "text": text, "count": count}
        for (token_id, text), count in zero_tokens.most_common(20)
    ]
    return summary


def _summarize(cases: list[dict]) -> dict:
    categories = sorted({case["category"] for case in cases})
    return {
        "by_category": {
            category: _aggregate_cases(
                [case for case in cases if case["category"] == category]
            )
            for category in categories
        },
        "overall": _aggregate_cases(cases),
    }


def _checkpoint_signature(args, dataset_sha256, base_tokenizer_sha256, main_tokenizer_sha256):
    return {
        "base_model": args.base_model,
        "main_tokenizer": args.main_tokenizer,
        "device": args.device,
        "cuda_visible_device": args.cuda_visible_device,
        "dataset_sha256": dataset_sha256,
        "base_tokenizer_sha256": base_tokenizer_sha256,
        "main_tokenizer_sha256": main_tokenizer_sha256,
        "max_main_tokens": args.max_main_tokens,
        "minimum_prefix_tokens": args.minimum_prefix_tokens,
        "limit": args.limit,
        "per_category_limit": args.per_category_limit,
        "top_k": args.top_k,
        "prefix_rescue_top_k": args.prefix_rescue_top_k,
        "theta": args.theta,
        "tau": args.tau,
        "tree_width": args.tree_width,
        "beam_limit": args.beam_limit,
        "max_depth": args.max_depth,
    }


def _open_checkpoint(path: Path, signature: dict, names: list[str], resume: bool):
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"type": "metadata", "signature": signature}
    if not resume:
        path.write_text(json.dumps(metadata, sort_keys=True) + "\n", encoding="utf-8")
        return [], 0.0
    if not path.is_file():
        raise ValueError(f"resume checkpoint does not exist: {path}")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not records or records[0] != metadata:
        raise ValueError("resume checkpoint signature does not match this run")
    cases = []
    elapsed = 0.0
    for record in records[1:]:
        if record.get("type") != "case" or "case" not in record:
            raise ValueError("resume checkpoint contains an invalid record")
        cases.append(record["case"])
        elapsed = float(record["elapsed_seconds"])
    if [case["name"] for case in cases] != names[: len(cases)]:
        raise ValueError("resume checkpoint cases are not the expected prefix")
    return cases, elapsed


def _append_checkpoint(path: Path, case: dict, elapsed_seconds: float) -> None:
    record = {"type": "case", "elapsed_seconds": elapsed_seconds, "case": case}
    with path.open("a", encoding="utf-8") as destination:
        destination.write(
            json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        )
        destination.flush()
        os.fsync(destination.fileno())


def _write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(
            value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if (
        args.max_main_tokens <= 0
        or args.minimum_prefix_tokens <= 0
        or args.limit < 0
        or args.per_category_limit < 0
    ):
        raise SystemExit("token counts must be positive")
    if args.device.startswith("cuda"):
        visible = args.cuda_visible_device or os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible:
            raise SystemExit("CUDA evaluation requires --cuda-visible-device")
        os.environ["CUDA_VISIBLE_DEVICES"] = visible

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

    dataset_path = Path(args.dataset)
    rows, dataset_sha256 = _load_dataset(dataset_path)
    try:
        rows = _select_rows(
            rows, limit=args.limit, per_category_limit=args.per_category_limit
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    base_tokenizer_sha256 = _sha256_file(Path(args.base_model) / "tokenizer.json")
    main_tokenizer_sha256 = _sha256_file(Path(args.main_tokenizer) / "tokenizer.json")
    signature = _checkpoint_signature(
        args, dataset_sha256, base_tokenizer_sha256, main_tokenizer_sha256
    )
    checkpoint = Path(args.output + ".checkpoint.jsonl")
    cases, prior_elapsed = _open_checkpoint(
        checkpoint, signature, [row["item_id"] for row in rows], args.resume
    )

    base_committer = AttachmentCommitter(
        args.committer_script, args.base_model, fast=True
    )
    main_committer = AttachmentCommitter(
        args.committer_script, args.main_tokenizer, fast=True
    )
    assigner = AttachmentCorpusAssigner(args.assigner_script, args.index, main_committer)
    base_tokenizer = base_committer.tokenizer
    base_specials = {
        SpecialSymbol(base_tokenizer.convert_ids_to_tokens(token_id)): token_id
        for token_id in base_tokenizer.all_special_ids
    }
    main_specials = {
        main_committer.tokenizer.convert_ids_to_tokens(token_id): token_id
        for token_id in main_committer.tokenizer.all_special_ids
    }
    special_to_main = {
        symbol: main_specials[symbol.name]
        for symbol in base_specials
        if symbol.name in main_specials
    }
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
    ).to(args.device)
    model.eval()

    started = time.perf_counter()
    resumed_case_count = len(cases)
    for row in rows[len(cases) :]:
        evaluation_text = row["evaluation_text"]
        base_ids = base_tokenizer.encode(evaluation_text, add_special_tokens=False)
        main_ids = main_committer.tokenizer.encode(
            evaluation_text, add_special_tokens=False
        )
        boundary, base_index, main_index = _common_boundary(
            base_ids,
            base_committer.id_bytes,
            main_ids,
            main_committer.id_bytes,
            args.minimum_prefix_tokens,
        )
        selected_main_ids = main_ids[
            main_index : main_index + args.max_main_tokens
        ]
        if not selected_main_ids:
            raise RuntimeError(f"no tokens to score for {row['item_id']}")
        prefix_bytes = evaluation_text.encode("utf-8")[:boundary]
        if prefix_bytes != b"".join(
            base_committer.id_bytes[token_id] for token_id in base_ids[:base_index]
        ):
            raise RuntimeError(f"Base prefix bytes mismatch for {row['item_id']}")
        adapter = TorchCausalModelAdapter(
            model,
            prefix_ids=base_ids[:base_index],
            token_pieces=base_committer.id_bytes,
            special_tokens={
                token_id: symbol.name for symbol, token_id in base_specials.items()
            },
            top_k=args.top_k,
            pad_token_id=base_tokenizer.pad_token_id or base_tokenizer.eos_token_id or 0,
            max_batch_rows=args.tree_width,
            tree_attention=True,
            tree_depth=args.max_depth,
        )
        stream = Phase3StreamState(
            adapter,
            base_committer,
            initial_history=prefix_bytes,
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
                prefix_rescue_top_k=args.prefix_rescue_top_k,
            ),
            stream.resolve_status,
            special_to_main=special_to_main,
        )
        result = replay_main_tokens(
            converter,
            stream,
            [
                (token_id, main_committer.id_bytes[token_id])
                for token_id in selected_main_ids
            ],
            initial_context=prefix_bytes,
            fixed_main_boundary=True,
        )
        for step in result.steps:
            total = (
                step.committed
                + step.ngram
                + step.dropped
                + step.impossible
                + step.unknown
            )
            if not math.isclose(total, 1.0, rel_tol=1e-5, abs_tol=1e-5):
                raise RuntimeError(
                    f"mass conservation failed for {row['item_id']}: {total}"
                )
        case = _case_summary(
            row,
            result,
            main_committer=main_committer,
            boundary_bytes=boundary,
            base_prefix_tokens=base_index,
            main_prefix_tokens=main_index,
            selected_main_ids=selected_main_ids,
        )
        cases.append(case)
        elapsed = prior_elapsed + time.perf_counter() - started
        _append_checkpoint(checkpoint, case, elapsed)
        print(
            f"completed {len(cases)}/{len(rows)} item={row['item_id']} "
            f"tokens={result.token_count} support="
            f"{((result.scored_token_count - result.zero_probability_token_count) / max(1, result.scored_token_count)):.4f}",
            file=sys.stderr,
            flush=True,
        )

    output = {
        "mode": "phase3_base_single_teacher_forced",
        "base_model": args.base_model,
        "main_tokenizer": args.main_tokenizer,
        "device": args.device,
        "cuda_visible_device": args.cuda_visible_device,
        "dataset": args.dataset,
        "dataset_sha256": dataset_sha256,
        "base_tokenizer_sha256": base_tokenizer_sha256,
        "main_tokenizer_sha256": main_tokenizer_sha256,
        "sequence_policy": (
            "score plain prompt tokens after the first shared byte boundary at or "
            "after minimum_prefix_tokens; no chat template"
        ),
        "zero_probability_policy": (
            "exclude special-token positions; ordinary zero-probability tokens make "
            "strict cross-entropy infinite; do not epsilon-smooth"
        ),
        "max_main_tokens": args.max_main_tokens,
        "minimum_prefix_tokens": args.minimum_prefix_tokens,
        "selected_case_count": len(rows),
        "top_k": args.top_k,
        "prefix_rescue_top_k": args.prefix_rescue_top_k,
        "theta": args.theta,
        "tau": args.tau,
        "tree_width": args.tree_width,
        "beam_limit": args.beam_limit,
        "max_depth": args.max_depth,
        "elapsed_seconds": prior_elapsed + time.perf_counter() - started,
        "resumed_case_count": resumed_case_count,
        "summary": _summarize(cases),
        "cases": cases,
    }
    destination = Path(args.output)
    _write_json_atomic(destination, output)
    checkpoint.unlink(missing_ok=True)
    if not args.quiet:
        print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
