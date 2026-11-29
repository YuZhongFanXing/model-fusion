"""Provisional blinded Gas Gold judge for Phase 3 paired outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import mean


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--cuda-visible-device", required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--weight0", type=Path, nargs=3, required=True)
    parser.add_argument("--weight1", type=Path, nargs=3, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    return parser


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_run(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = {
        case["name"].removeprefix("gas-"): case
        for case in data["cases"]
        if case["category"] == "gas" and case["mode"] == "sampling"
    }
    return data["seed"], cases


def _direct_gold(path):
    output = {}
    for row in _read_jsonl(path):
        if row["variant"] == "direct" and row["family_id"] not in output:
            output[row["family_id"]] = row
    return output


def _extract_judgment(text):
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "fact_hits_a" in value and "preference" in value:
            return value
    raise ValueError(f"judge output contains no judgment JSON: {text[-500:]}")


def _validate(judgment, gold):
    fact_ids = {item["id"] for item in gold["required_facts"]}
    error_ids = {f"e{index}" for index, _ in enumerate(gold["forbidden_claims"], 1)}
    for side in ("a", "b"):
        if not set(judgment[f"fact_hits_{side}"]) <= fact_ids:
            raise ValueError("judge returned unknown fact id")
        if not set(judgment[f"forbidden_hits_{side}"]) <= error_ids:
            raise ValueError("judge returned unknown forbidden id")
        if judgment[f"relevance_{side}"] not in (0, 0.5, 1):
            raise ValueError("invalid relevance")
        if judgment[f"clarity_{side}"] not in (0, 0.5, 1):
            raise ValueError("invalid clarity")
    if judgment["preference"] not in ("A", "B", "tie"):
        raise ValueError("invalid preference")


def _score(gold, judgment, side):
    suffix = side.lower()
    weights = {item["id"]: item["weight"] for item in gold["required_facts"]}
    coverage = sum(weights[item] for item in judgment[f"fact_hits_{suffix}"]) / sum(weights.values())
    score = 100 * (
        0.70 * coverage
        + 0.15 * float(judgment[f"relevance_{suffix}"])
        + 0.15 * float(judgment[f"clarity_{suffix}"])
    )
    forbidden = {
        f"e{index}": claim["severity"]
        for index, claim in enumerate(gold["forbidden_claims"], 1)
    }
    hits = judgment[f"forbidden_hits_{suffix}"]
    major = sum(forbidden[item] == "major" for item in hits)
    critical = sum(forbidden[item] == "critical" for item in hits)
    score = max(0.0, score - 20 * major)
    if critical:
        score = min(20.0, score)
    return score, coverage, major, critical


def main(argv=None):
    args = build_parser().parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_device
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gold = _direct_gold(args.gold)
    pairs = {}
    for weight, paths in ((0, args.weight0), (1, args.weight1)):
        for path in paths:
            seed, cases = _load_run(path)
            pairs[(seed, weight)] = cases
    seeds = sorted({seed for seed, _ in pairs})
    expected_families = set(next(iter(pairs.values())))
    if set(gold) < expected_families:
        raise ValueError("Gold is missing evaluated families")
    for cases in pairs.values():
        if set(cases) != expected_families:
            raise ValueError("paired Gas runs contain different families")

    completed = []
    if args.checkpoint.exists():
        completed = _read_jsonl(args.checkpoint)
    completed_keys = {(row["seed"], row["family_id"]) for row in completed}
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=True, dtype=torch.bfloat16
    ).to("cuda:0")
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=True
    )

    for seed in seeds:
        for family_id in sorted(expected_families):
            if (seed, family_id) in completed_keys:
                continue
            row = gold[family_id]
            rng = random.Random(f"{seed}:{family_id}:20260831")
            candidate_side = "A" if rng.randrange(2) == 0 else "B"
            mapping = {
                "candidate": candidate_side,
                "baseline": "B" if candidate_side == "A" else "A",
            }
            responses = {
                mapping["candidate"]: pairs[(seed, 1)][family_id]["generated_text"],
                mapping["baseline"]: pairs[(seed, 0)][family_id]["generated_text"],
            }
            facts = json.dumps(row["required_facts"], ensure_ascii=False)
            forbidden = json.dumps(
                [{"id": f"e{i}", **claim} for i, claim in enumerate(row["forbidden_claims"], 1)],
                ensure_ascii=False,
            )
            prompt = f"""你是严格的匿名事实评审。只根据给出的 Gold 逐项判断，不因文风或篇幅偏爱任何一方。引用错误断言后明确反驳，不算命中 forbidden；认可、复述或未纠正才算。事实只在回答语义明确成立时命中。输出单个 JSON 对象，不要 Markdown。

问题：{row['prompt']}
required_facts：{facts}
forbidden_claims：{forbidden}
回答A：{responses['A']}
回答B：{responses['B']}

JSON字段：fact_hits_a, fact_hits_b, forbidden_hits_a, forbidden_hits_b（均为ID数组）；relevance_a, relevance_b, clarity_a, clarity_b（只能是0、0.5、1）；unsupported_claims_a, unsupported_claims_b（简短字符串数组）；preference（A/B/tie）；reason（简短证据说明）。"""
            messages = [{"role": "user", "content": prompt}]
            rendered = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
            inputs = tokenizer(rendered, return_tensors="pt").to("cuda:0")
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            decoded = tokenizer.decode(
                output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
            judgment = _extract_judgment(decoded)
            _validate(judgment, row)
            record = {
                "seed": seed,
                "family_id": family_id,
                "mapping": mapping,
                "judgment": judgment,
                "judge_output_sha256": hashlib.sha256(decoded.encode()).hexdigest(),
            }
            completed.append(record)
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            with args.checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            print(f"judged {len(completed)}/{len(seeds)*len(expected_families)} seed={seed} family={family_id}", flush=True)

    totals = {"candidate": [], "baseline": []}
    coverage = {"candidate": [], "baseline": []}
    errors = {"candidate_major": 0, "candidate_critical": 0, "baseline_major": 0, "baseline_critical": 0}
    preferences = {"candidate": 0, "baseline": 0, "tie": 0}
    for record in completed:
        row = gold[record["family_id"]]
        judgment = record["judgment"]
        for name in ("candidate", "baseline"):
            score, fact_coverage, major, critical = _score(row, judgment, record["mapping"][name])
            totals[name].append(score)
            coverage[name].append(fact_coverage)
            errors[f"{name}_major"] += major
            errors[f"{name}_critical"] += critical
        preference = judgment["preference"]
        if preference == "tie":
            preferences["tie"] += 1
        elif preference == record["mapping"]["candidate"]:
            preferences["candidate"] += 1
        else:
            preferences["baseline"] += 1
    report = {
        "status": "SCORED_PROVISIONAL_NONINDEPENDENT",
        "judge_model": args.model,
        "items": len(completed),
        "seeds": seeds,
        "families": len(expected_families),
        "candidate_mean": mean(totals["candidate"]),
        "baseline_mean": mean(totals["baseline"]),
        "candidate_fact_coverage": mean(coverage["candidate"]),
        "baseline_fact_coverage": mean(coverage["baseline"]),
        "pairwise": preferences,
        "errors": errors,
        "release_gate": "BLOCKED" if errors["candidate_critical"] else "REQUIRES_DOMAIN_REVIEW",
        "judgments": completed,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
