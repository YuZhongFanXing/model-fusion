from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _token_id(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        token_id = int(value)
    except ValueError:
        return None
    return token_id if str(token_id) == value.strip() else None


def summarize_rescore_integrity(
    *,
    candidate_token_ids: object,
    base_rescored_logprobs: object,
    domain_rescored_logprobs: object,
) -> dict[str, Any]:
    candidate_values = (
        list(candidate_token_ids)
        if isinstance(candidate_token_ids, Sequence)
        and not isinstance(candidate_token_ids, (str, bytes))
        else []
    )
    candidate_ids = [token for value in candidate_values if (token := _token_id(value)) is not None]
    candidate_set = set(candidate_ids)

    def mapping_ids(value: object) -> tuple[set[int], int, bool]:
        if not isinstance(value, Mapping):
            return set(), 0, False
        parsed = [_token_id(key) for key in value]
        return {token for token in parsed if token is not None}, sum(token is None for token in parsed), True

    base_ids, base_invalid, base_present = mapping_ids(base_rescored_logprobs)
    domain_ids, domain_invalid, domain_present = mapping_ids(domain_rescored_logprobs)
    candidate_invalid = len(candidate_values) - len(candidate_ids)
    duplicate_count = len(candidate_ids) - len(candidate_set)
    required = bool(candidate_values)

    def details(ids: set[int], invalid: int, present: bool) -> dict[str, Any]:
        missing = candidate_set - ids
        extra = ids - candidate_set
        return {
            "present": present,
            "token_count": len(ids),
            "invalid_token_id_count": invalid,
            "missing_count": len(missing),
            "extra_count": len(extra),
            "missing_token_ids": sorted(missing)[:8],
            "extra_token_ids": sorted(extra)[:8],
            "complete": (not required) or (present and not invalid and not missing and not extra),
        }

    base = details(base_ids, base_invalid, base_present)
    domain = details(domain_ids, domain_invalid, domain_present)
    complete = (
        candidate_invalid == 0
        and duplicate_count == 0
        and base["complete"]
        and domain["complete"]
    )
    return {
        "second_stage_required": required,
        "candidate_token_count": len(candidate_ids),
        "candidate_unique_token_count": len(candidate_set),
        "candidate_duplicate_count": duplicate_count,
        "candidate_invalid_token_id_count": candidate_invalid,
        **{f"base_{key}": value for key, value in base.items()},
        **{f"domain_{key}": value for key, value in domain.items()},
        "complete": complete,
    }


def require_complete_rescore(
    candidate_token_ids: list[int],
    base_scores: Mapping[int, float],
    domain_scores: Mapping[int, float],
) -> None:
    summary = summarize_rescore_integrity(
        candidate_token_ids=candidate_token_ids,
        base_rescored_logprobs=base_scores,
        domain_rescored_logprobs=domain_scores,
    )
    if not summary["complete"]:
        import json

        raise RuntimeError(
            "Base/Domain rescore maps do not exactly match the candidate set: "
            + json.dumps(summary, ensure_ascii=True, sort_keys=True)
        )
