"""Aggregate and compare completed Phase 3 PyTorch evaluation results."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path


MODEL_FIELDS = (
    "committed",
    "ngram",
    "dropped",
    "dropped_topk",
    "dropped_theta",
    "impossible",
    "unknown",
    "output_mass",
)


def _percentile(values, quantile):
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[math.ceil(quantile * len(ordered)) - 1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _aggregate(cases: list[dict]) -> dict:
    steps = [step for case in cases for step in case["steps"]]
    token_count = len(steps)
    forwards = sum(step["logical_forwards"] for step in steps)
    wasted = sum(step["wasted_forwards"] for step in steps)

    def rate(predicate):
        return sum(predicate(step) for step in steps) / max(1, token_count)

    def timing(field):
        values = [step[field] for step in steps]
        return {
            "p50": _percentile(values, 0.50),
            "p90": _percentile(values, 0.90),
            "p99": _percentile(values, 0.99),
        }

    result = {
        "case_count": len(cases),
        "main_tokens": token_count,
        "logical_forwards": forwards,
        "logical_forwards_per_main_token": forwards / max(1, token_count),
        "wasted_forwards": wasted,
        "wasted_forward_rate": wasted / max(1, forwards),
        "zero_forward_rate": rate(lambda step: step["logical_forwards"] == 0),
        "max_depth_rate": rate(lambda step: step["reached_max_depth"]),
        "round_depth_histogram": dict(
            sorted(Counter(step["round_depth"] for step in steps).items())
        ),
        "domain_sample_support_rate": rate(
            lambda step: step["domain_sample_probability"] > 0.0
        ),
        "base_sample_support_rate": rate(
            lambda step: step["base_sample_probability"] > 0.0
        ),
        "joint_sample_support_rate": rate(
            lambda step: step["joint_sample_support"]
        ),
        "diff_applied_rate": rate(lambda step: step["diff_token_count"] > 0),
        "main_changed_from_raw_sample_rate": rate(
            lambda step: step["sampled_token_id"] != step["raw_main_sample"]
        ),
        "rebuild_events": sum(step["rebuild_events"] for step in steps),
        "committed_domain_tokens": sum(
            step["committed_domain_tokens"] for step in steps
        ),
        "max_zero_domain_commit_streak": max(
            (case["max_zero_domain_commit_streak"] for case in cases),
            default=0,
        ),
        "fusion_early_exit_reasons": dict(
            sorted(
                Counter(
                    step["fusion_early_exit_reason"] or "applied"
                    for step in steps
                ).items()
            )
        ),
        "timing_seconds": {
            "main_forward": timing("main_forward_seconds"),
            "domain_forward": timing("domain_forward_seconds"),
            "base_forward": timing("base_forward_seconds"),
            "parallel_tree": timing("tree_forward_seconds"),
            "committer_plus_assigner_cpu": timing("cpu_seconds"),
            "synchronous_step": timing("step_seconds"),
        },
        "cpu_risk_rates": {
            "over_main_forward": rate(
                lambda step: step["cpu_seconds"] > step["main_forward_seconds"]
            ),
            "over_parallel_tree_total": rate(
                lambda step: step["cpu_seconds"] > step["tree_forward_seconds"]
            ),
            "over_mean_single_tree_forward": (
                sum(
                    step["cpu_seconds"]
                    > step["tree_forward_seconds"] / step["logical_forwards"]
                    for step in steps
                    if step["logical_forwards"]
                )
                / max(1, sum(bool(step["logical_forwards"]) for step in steps))
            ),
        },
        "domain_assigner_majority_step_rate": rate(
            lambda step: step["model_0_ngram"] > 0.5
        ),
        "models": {},
    }
    if steps and "sparse_vs_common_oracle_kl" in steps[0]:
        audit_fields = (
            "sparse_vs_main_kl",
            "sparse_vs_main_total_variation",
            "sparse_vs_common_oracle_kl",
            "sparse_vs_common_oracle_js",
            "sparse_vs_common_oracle_total_variation",
        )
        result["distribution_audit"] = {
            field: {
                "mean": sum(step[field] for step in steps) / token_count,
                "p50": _percentile([step[field] for step in steps], 0.50),
                "p90": _percentile([step[field] for step in steps], 0.90),
                "p99": _percentile([step[field] for step in steps], 0.99),
                "max": max(step[field] for step in steps),
            }
            for field in audit_fields
        }
        result["distribution_audit"].update(
            {
                "reference": steps[0].get(
                    "distribution_audit_reference",
                    "legacy_uncorrected_all_common_support_ablation",
                ),
                "sparse_oracle_top1_agreement_rate": rate(
                    lambda step: step["sparse_oracle_top1_agree"]
                ),
                "mean_common_candidate_count": sum(
                    step["common_candidate_count"] for step in steps
                ) / token_count,
                "mean_sparse_candidate_count": sum(
                    step["sparse_candidate_count"] for step in steps
                ) / token_count,
                "mean_omitted_common_candidate_count": sum(
                    step["omitted_common_candidate_count"] for step in steps
                ) / token_count,
            }
        )
    if steps and "fusion_scale" in steps[0]:
        applied_steps = [step for step in steps if step["diff_token_count"]]
        result["fusion_trust_region"] = {
            "max_kl": max(step["fusion_kl_to_main"] for step in steps),
            "limited_step_rate": rate(
                lambda step: step["fusion_trust_region_limited"]
            ),
            "mean_scale_on_applied_steps": (
                sum(step["fusion_scale"] for step in applied_steps)
                / max(1, len(applied_steps))
            ),
        }
    for model_index, model_name in enumerate(("domain", "base")):
        prefix = f"model_{model_index}_"
        totals = {
            field: sum(step[prefix + field] for step in steps)
            for field in MODEL_FIELDS
        }
        result["models"][model_name] = {
            "per_main_token": {
                field: value / max(1, token_count)
                for field, value in totals.items()
            },
            "aggregate_assigner_output_share": (
                totals["ngram"] / max(1e-300, totals["output_mass"])
            ),
        }
    return result


def _top_steps(cases: list[dict], field, *, limit=20) -> list[dict]:
    rows = []
    for case in cases:
        for step in case["steps"]:
            rows.append(
                {
                    "name": case["name"],
                    "category": case["category"],
                    "mode": case["mode"],
                    "step": step["step"],
                    "sampled_text": step["sampled_text"],
                    "logical_forwards": step["logical_forwards"],
                    "wasted_forwards": step["wasted_forwards"],
                    "domain_ngram": step["model_0_ngram"],
                    "base_ngram": step["model_1_ngram"],
                    "domain_impossible": step["model_0_impossible"],
                    "base_impossible": step["model_1_impossible"],
                    "cpu_seconds": step["cpu_seconds"],
                    "parallel_tree_seconds": step["tree_forward_seconds"],
                }
            )
    return sorted(
        rows,
        key=lambda row: (-field(row), row["name"], row["mode"], row["step"]),
    )[:limit]


def summarize(weight0: dict, weight1: dict, paths: tuple[Path, Path]) -> dict:
    fixed_fields = (
        "main_model",
        "domain_model",
        "base_model",
        "domain_base_tokenizer_sha256",
        "main_cuda_visible_device",
        "domain_device",
        "base_device",
        "top_k",
        "theta",
        "tau",
        "tree_width",
        "beam_limit",
        "max_depth",
        "seed",
        "temperature",
        "dataset_sha256",
    )
    for field in fixed_fields:
        if weight0[field] != weight1[field]:
            raise ValueError(f"paired result mismatch for {field}")
    if weight0["fusion_weight"] != 0 or weight1["fusion_weight"] != 1:
        raise ValueError("paired inputs must be fusion weights 0 and 1")

    keys0 = [(case["name"], case["mode"]) for case in weight0["cases"]]
    keys1 = [(case["name"], case["mode"]) for case in weight1["cases"]]
    if keys0 != keys1:
        raise ValueError("paired inputs contain different cases or ordering")

    categories = sorted({case["category"] for case in weight0["cases"]})
    runs = {}
    for label, data, path in (
        ("weight0", weight0, paths[0]),
        ("weight1", weight1, paths[1]),
    ):
        runs[label] = {
            "path": str(path),
            "sha256": _sha256(path),
            "elapsed_seconds": data["elapsed_seconds"],
            "overall": _aggregate(data["cases"]),
            "by_category": {
                category: _aggregate(
                    [case for case in data["cases"] if case["category"] == category]
                )
                for category in categories
            },
        }
        if label == "weight1":
            runs[label]["highest_forward_steps"] = _top_steps(
                data["cases"], lambda row: row["logical_forwards"]
            )
            runs[label]["highest_domain_assigner_steps"] = _top_steps(
                data["cases"], lambda row: row["domain_ngram"]
            )
            runs[label]["highest_cpu_steps"] = _top_steps(
                data["cases"], lambda row: row["cpu_seconds"]
            )

    comparisons = []
    improved = equal = worsened = 0
    for case0, case1 in zip(weight0["cases"], weight1["cases"], strict=True):
        delta = (
            case1["logical_forwards_per_main_token"]
            - case0["logical_forwards_per_main_token"]
        )
        if delta < -1e-12:
            improved += 1
        elif delta > 1e-12:
            worsened += 1
        else:
            equal += 1
        comparisons.append(
            {
                "name": case0["name"],
                "category": case0["category"],
                "mode": case0["mode"],
                "weight0_main_tokens": case0["generated_main_tokens"],
                "weight1_main_tokens": case1["generated_main_tokens"],
                "forward_per_main_delta": delta,
                "same_generated_token_sequence": (
                    case0["generated_main_token_ids"]
                    == case1["generated_main_token_ids"]
                ),
            }
        )

    return {
        "dataset_sha256": weight0["dataset_sha256"],
        "domain_base_tokenizer_sha256": weight0[
            "domain_base_tokenizer_sha256"
        ],
        "runs": runs,
        "paired": {
            "case_count": len(comparisons),
            "forward_per_main_improved_cases": improved,
            "forward_per_main_equal_cases": equal,
            "forward_per_main_worsened_cases": worsened,
            "same_generated_token_sequence_cases": sum(
                item["same_generated_token_sequence"] for item in comparisons
            ),
            "changed_output_length_cases": sum(
                item["weight0_main_tokens"] != item["weight1_main_tokens"]
                for item in comparisons
            ),
            "cases": comparisons,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weight0", required=True)
    parser.add_argument("--weight1", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    paths = (Path(args.weight0), Path(args.weight1))
    inputs = [
        json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON value: {value}")
            ),
        )
        for path in paths
    ]
    result = summarize(inputs[0], inputs[1], paths)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
