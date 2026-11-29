"""Measure Domain-token observations required by a Main Committer."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from mm_infer.phase3_validation import AttachmentCommitter
from mm_infer.phase3_validation.cross_tokenizer_validation import (
    validate_cross_tokenizer_boundaries,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain-tokenizer", required=True)
    parser.add_argument("--main-tokenizer", required=True)
    parser.add_argument("--text-file", required=True)
    parser.add_argument("--max-boundaries", type=int, default=256)
    parser.add_argument(
        "--committer-script",
        default="tokenizer_assets/phase3_scripts/committer.py",
    )
    parser.add_argument("--fast", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_boundaries <= 0:
        raise SystemExit("--max-boundaries must be positive")
    text = Path(args.text_file).read_text(encoding="utf-8")
    domain = AttachmentCommitter(
        args.committer_script, args.domain_tokenizer, fast=args.fast
    )
    main_committer = AttachmentCommitter(
        args.committer_script, args.main_tokenizer, fast=args.fast
    )
    result = validate_cross_tokenizer_boundaries(
        domain,
        main_committer,
        text,
        max_boundaries=args.max_boundaries,
    )
    print(json.dumps(asdict(result), ensure_ascii=False, sort_keys=True))
    return 1 if result.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
