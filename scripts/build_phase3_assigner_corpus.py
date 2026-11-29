#!/usr/bin/env python3
"""Build the frozen Phase3 assigner corpus selected by the high-S_n audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


EOD = b"\xff"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_prompts(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        prompt = str(row["prompt"])
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if digest != row["prompt_sha256"]:
            raise ValueError(f"prompt hash mismatch for {row['item_id']}")
        rows[str(row["item_id"])] = row
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--risks", type=Path, required=True)
    parser.add_argument(
        "--trajectory-pattern",
        required=True,
        help="JSON path pattern containing {seed} for fixed-tree trajectory files",
    )
    parser.add_argument("--output-corpus", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()

    baseline = args.baseline.read_bytes()
    if EOD in baseline:
        raise ValueError("baseline corpus already contains the reserved EOD byte")
    risks = json.loads(args.risks.read_text(encoding="utf-8"))
    prompts = _read_prompts(args.prompts)
    trajectories: dict[int, dict[str, dict]] = {}
    repetitions = int(risks["minimum_repetitions"])
    if repetitions < 20:
        raise ValueError("risk contexts must meet assigner min_count=20")

    documents = [baseline]
    selected = []
    seen: set[str] = set()
    for risk in risks["items"]:
        item_id = str(risk["item_id"])
        if item_id in seen:
            raise ValueError(f"duplicate risk item {item_id}")
        seen.add(item_id)
        try:
            row = prompts[item_id]
        except KeyError as exc:
            raise ValueError(f"risk item is absent from frozen prompts: {item_id}") from exc
        seed = int(risk["seed"])
        if seed not in trajectories:
            trajectory_path = Path(args.trajectory_pattern.format(seed=seed))
            trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
            trajectories[seed] = {
                str(case["name"]): case for case in trajectory["cases"]
            }
        try:
            generated_text = str(trajectories[seed][item_id]["generated_text"])
        except KeyError as exc:
            raise ValueError(
                f"risk trajectory is absent for seed={seed}, item={item_id}"
            ) from exc
        document = generated_text.encode("utf-8")
        if not document or EOD in document or b"\x00" in document:
            raise ValueError(f"risk prompt contains an invalid corpus byte: {item_id}")
        documents.extend([document] * repetitions)
        selected.append(
            {
                **risk,
                "category": row["category"],
                "prompt_sha256": row["prompt_sha256"],
                "trajectory_text_sha256": _sha256_bytes(document),
                "source_id": row.get("source_id"),
                "source_locator": row.get("source_locator"),
                "utf8_bytes": len(document),
                "repetitions": repetitions,
            }
        )

    corpus = EOD.join(documents)
    args.output_corpus.parent.mkdir(parents=True, exist_ok=True)
    args.output_corpus.write_bytes(corpus)
    manifest = {
        "schema": "phase3.assigner.corpus.v1",
        "selection_policy": "baseline plus complete generated texts from the exact seed/item trajectories named by the high-S_n/expensive-step audit; each selected trajectory repeated to satisfy min_count=20",
        "baseline": str(args.baseline),
        "baseline_sha256": _sha256_bytes(baseline),
        "prompts": str(args.prompts),
        "prompts_sha256": _sha256_bytes(args.prompts.read_bytes()),
        "risks": str(args.risks),
        "risks_sha256": _sha256_bytes(args.risks.read_bytes()),
        "trajectory_pattern": args.trajectory_pattern,
        "document_count": len(documents),
        "corpus_bytes": len(corpus),
        "corpus_sha256": _sha256_bytes(corpus),
        "selected": selected,
    }
    args.output_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "corpus": str(args.output_corpus),
        "sha256": manifest["corpus_sha256"],
        "documents": manifest["document_count"],
        "bytes": manifest["corpus_bytes"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
