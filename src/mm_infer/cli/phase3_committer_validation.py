"""Validate the attachment Committer on canonical tokenizer boundaries."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from mm_infer.phase3_validation.attachment_adapters import AttachmentCommitter
from mm_infer.phase3_validation.boundary_validation import (
    validate_tokenizer_boundaries,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument(
        "--committer-script",
        default="tokenizer_assets/phase3_scripts/committer.py",
    )
    parser.add_argument("--text-file")
    parser.add_argument("--max-boundaries", type=int, default=256)
    parser.add_argument("--fast", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_boundaries <= 0:
        raise SystemExit("--max-boundaries must be positive")
    text = (
        Path(args.text_file).read_text(encoding="utf-8")
        if args.text_file
        else "Phase 3 converts tokenizer distributions through UTF-8 bytes. "
        "多模型协同推理需要验证中文、English、数字 123 和标点。"
    )
    committer = AttachmentCommitter(
        args.committer_script,
        args.tokenizer,
        fast=args.fast,
    )
    result = validate_tokenizer_boundaries(
        committer,
        text,
        max_boundaries=args.max_boundaries,
    )
    print(json.dumps(asdict(result), ensure_ascii=False, sort_keys=True))
    return 1 if result.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
