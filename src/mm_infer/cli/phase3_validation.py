"""Run a deterministic Phase 3 lookup-model smoke validation."""

from __future__ import annotations

import json
import math
from dataclasses import asdict

from mm_infer.phase3_validation import (
    ClosedPrefixCommitter,
    ConversionConfig,
    DeterministicAssigner,
    LookupModel,
    Phase3Converter,
)


def main() -> int:
    model = LookupModel(
        tables=({(): {1: 0.5, 2: 0.5}, (1,): {3: 1.0}},),
        pieces={1: b"a", 2: b"ab", 3: b"b"},
    )
    converter = Phase3Converter(
        model=model,
        committer=ClosedPrefixCommitter({b"ab": 10}),
        assigner=DeterministicAssigner({99: 1.0}),
        config=ConversionConfig(
            theta=0.0,
            tau=0.0,
            tree_width=2,
            beam_limit=2,
            max_depth=2,
        ),
    )
    result = converter.convert()
    payload = {
        "token_ids": result.distributions[0].token_ids,
        "probabilities": [
            math.exp(value) for value in result.distributions[0].logprobs
        ],
        "ledger": asdict(result.ledgers[0]),
        "forward_count": result.trace.forward_count,
        "rounds": [asdict(item) for item in result.trace.rounds],
    }
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
