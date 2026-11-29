"""Run the exhaustible Phase 3 byte-distribution fixture."""

from __future__ import annotations

from dataclasses import asdict
import json
import math

from mm_infer.phase3_validation import (
    ClosedPrefixCommitter,
    ConversionConfig,
    DeterministicAssigner,
    LookupModel,
    Phase3Converter,
    compare_exact_distribution,
    enumerate_first_main_token_distribution,
)


def run_fixture():
    # Main tokens are prefix-free two-byte strings. Domain paths may reach the
    # same Main token through either one merged token or two one-byte tokens.
    committer = ClosedPrefixCommitter(
        {b"aa": 100, b"ab": 101, b"ba": 102, b"bb": 103}
    )
    model = LookupModel(
        tables=(
            {
                (): {10: 0.30, 11: 0.20, 12: 0.25, 13: 0.25},
                (10,): {10: 0.40, 11: 0.60},
                (11,): {10: 0.70, 11: 0.30},
            },
        ),
        pieces={10: b"a", 11: b"b", 12: b"ab", 13: b"ba"},
    )
    oracle, unresolved, path_count = enumerate_first_main_token_distribution(
        model, committer, max_depth=2
    )
    converted_result = Phase3Converter(
        model,
        committer,
        DeterministicAssigner({100: 1.0}),
        ConversionConfig(
            theta=0.0,
            tau=0.0,
            tree_width=2,
            beam_limit=2,
            max_depth=2,
            top_k=4,
        ),
    ).convert()
    converted = {
        token_id: math.exp(logprob)
        for token_id, logprob in zip(
            converted_result.distributions[0].token_ids,
            converted_result.distributions[0].logprobs,
            strict=True,
        )
    }
    comparison = compare_exact_distribution(
        oracle,
        converted,
        unresolved_mass=unresolved,
        path_count=path_count,
    )
    return comparison, converted_result


def main() -> int:
    comparison, converted_result = run_fixture()
    passed = (
        comparison.unresolved_mass == 0.0
        and comparison.max_absolute_error <= 1e-12
        and comparison.total_variation <= 1e-12
    )
    output = {
        "fixture": "prefix_free_main_vocab_with_merged_domain_tokens",
        "passed": passed,
        **asdict(comparison),
        "ledger": asdict(converted_result.ledgers[0]),
        "forward_count": converted_result.trace.forward_count,
    }
    print(json.dumps(output, ensure_ascii=False, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
