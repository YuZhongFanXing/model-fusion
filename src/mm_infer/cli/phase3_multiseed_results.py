"""Aggregate paired Phase 3 sampling runs across fixed seeds."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import random
from pathlib import Path
from statistics import mean

from mm_infer.cli.phase3_compare_results import _aggregate


FIXED_FIELDS = (
    "main_model", "domain_model", "base_model", "domain_base_tokenizer_sha256",
    "main_cuda_visible_device", "domain_device", "base_device", "top_k", "theta",
    "tau", "tree_width", "beam_limit", "max_depth", "temperature", "dataset_sha256",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _percentile(values, probability):
    values = sorted(values)
    position = (len(values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] * (1 - fraction) + values[upper] * fraction


def _clustered_ci(values_by_prompt, *, seed=20260831, samples=10000):
    prompt_means = [mean(values) for values in values_by_prompt.values()]
    rng = random.Random(seed)
    estimates = [mean(rng.choices(prompt_means, k=len(prompt_means))) for _ in range(samples)]
    return [_percentile(estimates, 0.025), _percentile(estimates, 0.975)]


def summarize(paths: list[Path]) -> dict:
    runs = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        runs.append((path, data))
    seeds = sorted({data["seed"] for _, data in runs})
    indexed = {(data["seed"], data["fusion_weight"]): (path, data) for path, data in runs}
    expected = {(seed, weight) for seed in seeds for weight in (0.0, 1.0)}
    if set(indexed) != expected:
        raise ValueError(f"expected one weight0/1 pair per seed: missing={expected-set(indexed)}")
    reference = runs[0][1]
    reference_keys = [(case["name"], case["mode"]) for case in reference["cases"]]
    for path, data in runs:
        for field in FIXED_FIELDS:
            if data[field] != reference[field]:
                raise ValueError(f"{path}: fixed field differs: {field}")
        if [(case["name"], case["mode"]) for case in data["cases"]] != reference_keys:
            raise ValueError(f"{path}: case ordering differs")

    by_seed = {}
    all_by_weight = {0.0: [], 1.0: []}
    cost_deltas = defaultdict(list)
    sequence_changed = defaultdict(list)
    for seed in seeds:
        seed_output = {}
        pair = {}
        for weight in (0.0, 1.0):
            path, data = indexed[(seed, weight)]
            all_by_weight[weight].extend(data["cases"])
            pair[weight] = data
            seed_output[f"weight{int(weight)}"] = {
                "path": str(path),
                "sha256": _sha256(path),
                "overall": _aggregate(data["cases"]),
                "by_category": {
                    category: _aggregate([case for case in data["cases"] if case["category"] == category])
                    for category in sorted({case["category"] for case in data["cases"]})
                },
            }
        improved = equal = worsened = changed = 0
        for case0, case1 in zip(pair[0.0]["cases"], pair[1.0]["cases"], strict=True):
            delta = case1["logical_forwards_per_main_token"] - case0["logical_forwards_per_main_token"]
            improved += delta < -1e-12
            worsened += delta > 1e-12
            equal += abs(delta) <= 1e-12
            is_changed = case0["generated_main_token_ids"] != case1["generated_main_token_ids"]
            changed += is_changed
            cost_deltas[case0["name"]].append(delta)
            sequence_changed[case0["name"]].append(float(is_changed))
        seed_output["paired"] = {
            "cost_cases_improved": improved,
            "cost_cases_equal": equal,
            "cost_cases_worsened": worsened,
            "generated_sequence_changed_cases": changed,
            "case_count": len(pair[0.0]["cases"]),
        }
        by_seed[str(seed)] = seed_output

    merged = {
        f"weight{int(weight)}": _aggregate(cases)
        for weight, cases in all_by_weight.items()
    }
    merged_by_category = {
        f"weight{int(weight)}": {
            category: _aggregate([case for case in cases if case["category"] == category])
            for category in sorted({case["category"] for case in cases})
        }
        for weight, cases in all_by_weight.items()
    }
    paired_case_count = len(seeds) * len(reference_keys)
    changed_count = sum(sum(values) for values in sequence_changed.values())
    return {
        "mode": "phase3_multiseed_sampling_summary",
        "seeds": seeds,
        "paired_case_count": paired_case_count,
        "fixed_config": {field: reference[field] for field in FIXED_FIELDS},
        "by_seed": by_seed,
        "merged": merged,
        "merged_by_category": merged_by_category,
        "paired": {
            "generated_sequence_changed_rate": changed_count / paired_case_count,
            "generated_sequence_changed_rate_prompt_clustered_95ci": _clustered_ci(sequence_changed),
            "forward_per_main_delta_prompt_clustered_mean": mean(mean(v) for v in cost_deltas.values()),
            "forward_per_main_delta_prompt_clustered_95ci": _clustered_ci(cost_deltas),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = summarize(args.inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
