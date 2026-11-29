"""Smoke-test the real attachment FM-index corpus assigner."""

from __future__ import annotations

import argparse
import json
import time

from mm_infer.phase3_validation import (
    AttachmentCommitter,
    AttachmentCorpusAssigner,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument(
        "--committer-script",
        default="tokenizer_assets/phase3_scripts/committer.py",
    )
    parser.add_argument(
        "--assigner-script",
        default="tokenizer_assets/phase3_scripts/revfm/assigner.py",
    )
    parser.add_argument("--n-samples", type=int, default=10)
    parser.add_argument("--fast", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    committer = AttachmentCommitter(
        args.committer_script, args.tokenizer, fast=args.fast
    )
    assigner = AttachmentCorpusAssigner(
        args.assigner_script,
        args.index,
        committer,
        n_samples=args.n_samples,
    )
    cases = (
        (b"Somatic mutations in", b" KR"),
        (b"Natural gas pressure", b" "),
        ("多模型协同推理".encode(), "框".encode()),
    )
    output = []
    deterministic = True
    normalized = True
    for context, pending in cases:
        started = time.perf_counter()
        distribution = assigner.assign(context, pending)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        replay = assigner.assign(context, pending)
        deterministic = deterministic and distribution == replay
        total = sum(distribution.values())
        normalized = normalized and abs(total - 1.0) <= 1e-9
        top = sorted(distribution.items(), key=lambda item: (-item[1], item[0]))[:3]
        output.append(
            {
                "pending_hex": pending.hex(),
                "elapsed_ms": elapsed_ms,
                "mass": total,
                "top": [
                    {
                        "token_id": token_id,
                        "token_hex": committer.id_bytes.get(token_id, b"").hex(),
                        "probability": probability,
                    }
                    for token_id, probability in top
                ],
            }
        )
    result = {
        "using_fast_core": committer.using_fast_core,
        "index_size": assigner.index_size,
        "index_bytes": assigner.index_bytes,
        "n_samples": args.n_samples,
        "deterministic": deterministic,
        "normalized": normalized,
        "cases": output,
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if deterministic and normalized else 1


if __name__ == "__main__":
    raise SystemExit(main())
