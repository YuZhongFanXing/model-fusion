from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def read_jsonl_events(
    path: str | Path,
    *,
    skip_malformed: bool = False,
) -> list[dict[str, Any]]:
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(str(resolved))

    events: list[dict[str, Any]] = []
    with resolved.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                events.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                if skip_malformed:
                    logger.warning("skipping malformed JSONL line %d in %s: %s", line_num, resolved, exc)
                else:
                    raise json.JSONDecodeError(
                        f"malformed JSONL at line {line_num} in {resolved}: {exc.msg}",
                        exc.doc,
                        exc.pos,
                    ) from exc
    return events

