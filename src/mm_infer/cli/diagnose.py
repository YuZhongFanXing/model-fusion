from __future__ import annotations

import argparse
import json
from pathlib import Path

from mm_infer.observability import diagnose_trace, read_jsonl_events


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Diagnose a Main trace at request level."
    )
    parser.add_argument("--main-trace", required=True, help="Path to Main JSONL trace.")
    parser.add_argument(
        "--request-id",
        default="",
        help="Optional request_id to diagnose. If omitted, pick a failing request first.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    events = read_jsonl_events(Path(args.main_trace))
    result = diagnose_trace(
        events,
        request_id=args.request_id or None,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
