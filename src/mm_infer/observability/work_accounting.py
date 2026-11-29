"""Request-local model work, normalized only by canonical Main commits."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mm_infer.protocol.phase3 import Phase3RoleWork, Phase3WorkSnapshot


@dataclass
class WorkAccounting:
    snapshot: Phase3WorkSnapshot | None = None
    observations: int = 0
    missing_observations: int = 0
    invalid_observations: int = 0

    def observe(self, value: object) -> None:
        self.observations += 1
        if value is None:
            self.missing_observations += 1
            return
        try:
            current = Phase3WorkSnapshot.from_dict(value)
            previous = self.snapshot
            if previous is None and current.snapshot_index != 0:
                self.missing_observations += 1
            if previous is not None:
                if current.snapshot_index > previous.snapshot_index + 1:
                    self.missing_observations += current.snapshot_index - previous.snapshot_index - 1
                if current.snapshot_index < previous.snapshot_index:
                    raise ValueError("work snapshot regressed")
                if current.snapshot_index == previous.snapshot_index and current != previous:
                    raise ValueError("work snapshot identity changed")
                for role in ("base", "domain"):
                    before = getattr(previous, role).as_dict()
                    after = getattr(current, role).as_dict()
                    if any(after[key] < count for key, count in before.items()):
                        raise ValueError("work counter regressed")
            self.snapshot = current
            if not current.complete:
                self.missing_observations += 1
        except (TypeError, ValueError, KeyError):
            self.invalid_observations += 1

    def summary(self, committed_tokens: int) -> dict[str, Any]:
        complete = (self.snapshot is not None and self.snapshot.complete
                    and self.missing_observations == 0 and self.invalid_observations == 0)
        return {
            "work_accounting_complete": complete,
            "work_accounting_observations": self.observations,
            "work_accounting_missing": self.missing_observations,
            "work_accounting_invalid": self.invalid_observations,
            "model_work": self.snapshot.as_dict() if self.snapshot else None,
            **work_ratios(self.snapshot, committed_tokens, complete=complete),
        }


def work_ratios(snapshot: Phase3WorkSnapshot | None, committed_tokens: int, *,
                complete: bool) -> dict[str, Any]:
    result: dict[str, Any] = {}
    valid = complete and snapshot is not None and committed_tokens > 0
    for role in ("base", "domain", "base_domain"):
        rows = ([snapshot.base, snapshot.domain] if role == "base_domain" else
                [getattr(snapshot, role)]) if snapshot is not None else []
        for unit in ("forwards", "slots"):
            initial = sum(getattr(row, "initial_prefill_" + unit) for row in rows)
            warm = sum(getattr(row, "canonical_warm_" + unit) for row in rows)
            verify = sum(getattr(row, "verification_" + unit) for row in rows)
            result[f"{role}_{unit}_per_main_token"] = (warm + verify) / committed_tokens if valid else None
            result[f"{role}_initial_prefill_{unit}"] = initial if snapshot is not None else None
            result[f"{role}_canonical_warm_{unit}"] = warm if snapshot is not None else None
            result[f"{role}_verification_{unit}"] = verify if snapshot is not None else None
            result[f"{role}_all_in_{unit}_per_main_token"] = (initial + warm + verify) / committed_tokens if valid else None
    return result


def aggregate_request_work(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum counts over the selected request cohort; never average ratios."""
    totals = {role: {key: 0 for key in Phase3RoleWork.__dataclass_fields__}
              for role in ("base", "domain")}
    committed_tokens = 0
    complete = bool(summaries)
    covered = 0
    observed_snapshots = 0
    for summary in summaries:
        tokens = summary.get("committed_token_count")
        if type(tokens) is not int or tokens < 0:
            complete = False
        else:
            committed_tokens += tokens
        try:
            snapshot = Phase3WorkSnapshot.from_dict(summary.get("model_work"))
        except (TypeError, ValueError, KeyError):
            complete = False
            continue
        observed_snapshots += 1
        if summary.get("work_accounting_complete") is not True or not snapshot.complete:
            complete = False
        else:
            covered += 1
        for role in totals:
            for key, value in getattr(snapshot, role).as_dict().items():
                totals[role][key] += value
    combined = Phase3WorkSnapshot(0, complete, **{
        role: Phase3RoleWork(**counts) for role, counts in totals.items()}) if observed_snapshots else None
    return {"committed_token_count": committed_tokens,
            "work_accounting_complete": complete,
            "work_accounting_requests": len(summaries),
            "work_accounting_covered_requests": covered,
            "model_work": combined.as_dict() if combined else None,
            **work_ratios(combined, committed_tokens, complete=complete)}
