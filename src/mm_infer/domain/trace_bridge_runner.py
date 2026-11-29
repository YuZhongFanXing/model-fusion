from __future__ import annotations

import json
from pathlib import Path

from mm_infer.domain.captured_logits import CapturedLogitsEntry
from mm_infer.domain.passive_runner import PassiveExecutionError
from mm_infer.domain.runner import DomainCommitTrace, DomainForwardTrace
from mm_infer.protocol import SparseDiff


class TraceBridgeDomainRunner:
    def __init__(self, *, trace_path: str | Path) -> None:
        self.trace_path = Path(trace_path)
        self.contexts: dict[str, list[int]] = {}
        self._next_event_index_by_request: dict[str, int] = {}
        self._cached_events: list[dict] | None = None

    def add_request(
        self,
        request_id: str,
        prompt_token_ids: list[int],
        *,
        cache_salt: str = "",
    ) -> None:
        _ = cache_salt
        if request_id in self.contexts:
            raise PassiveExecutionError(f"duplicate request: {request_id}")
        self.contexts[request_id] = list(prompt_token_ids)

    def forward_capture_logits(
        self,
        request_id: str,
        *,
        step_id: int | None = None,
        dispatch_id: int | None = None,
    ) -> DomainForwardTrace:
        if request_id not in self.contexts:
            raise PassiveExecutionError(f"unknown request: {request_id}")
        entry = self._next_capture_entry(
            request_id=request_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
        )
        return DomainForwardTrace(
            request_id=request_id,
            context_token_ids=list(self.contexts[request_id]),
            local_argmax_token_id=entry.token_ids[0] if entry.token_ids else -1,
            captured_logits=[],
            sparse_diff=entry.to_sparse_diff(),
        )

    def advance_with_external_tokens(
        self,
        request_id: str,
        token_ids: list[int],
        *,
        finished: bool,
    ) -> DomainCommitTrace:
        if request_id not in self.contexts:
            raise PassiveExecutionError(f"unknown request: {request_id}")
        self.contexts[request_id].extend(token_ids)
        context_after_commit = list(self.contexts[request_id])
        if finished:
            self.contexts.pop(request_id, None)
        return DomainCommitTrace(
            request_id=request_id,
            committed_token_ids=list(token_ids),
            local_argmax_token_id=token_ids[-1] if token_ids else -1,
            finished=finished,
            context_token_ids_after_commit=context_after_commit,
        )

    def abort_request(self, request_id: str) -> None:
        self.contexts.pop(request_id, None)

    def context_for(self, request_id: str) -> list[int]:
        try:
            return list(self.contexts[request_id])
        except KeyError as exc:
            raise PassiveExecutionError(f"unknown request: {request_id}") from exc

    def has_request(self, request_id: str) -> bool:
        return request_id in self.contexts

    def close(self) -> None:
        self.contexts.clear()

    def _next_capture_entry(
        self,
        *,
        request_id: str,
        step_id: int | None,
        dispatch_id: int | None,
    ) -> CapturedLogitsEntry:
        if self._cached_events is None:
            self._cached_events = _read_logits_capture_events(self.trace_path)
        events = self._cached_events
        start_index = self._next_event_index_by_request.get(request_id, 0)
        for event_index, event in enumerate(
            events[start_index:],
            start=start_index,
        ):
            summaries = [
                summary
                for summary in event.get("summaries") or []
                if _summary_matches(
                    summary,
                    request_id=request_id,
                    step_id=step_id,
                    dispatch_id=dispatch_id,
                )
            ]
            if not summaries:
                continue
            summary = summaries[0]
            canonical_sparse_diff = _canonical_sparse_diff(summary)
            token_ids = [
                int(token_id)
                for token_id in summary.get(
                    "top_token_ids",
                    canonical_sparse_diff.token_ids if canonical_sparse_diff else [],
                )
            ]
            self._next_event_index_by_request[request_id] = event_index + 1
            return CapturedLogitsEntry(
                request_id=request_id,
                batch_index=int(summary.get("batch_index", 0)),
                tokens_to_advance=int(summary.get("tokens_to_advance", 1)),
                logits_index=summary.get("logits_index"),
                step_id=step_id,
                dispatch_id=dispatch_id,
                vocab_size=int(event["vocab_size"]),
                token_ids=token_ids,
                logits=[float(value) for value in summary.get("top_logits", [])],
                canonical_sparse_diff=canonical_sparse_diff,
            )
        raise PassiveExecutionError(
            f"missing logits_capture trace event for request={request_id} step_id={step_id}"
        )


def _read_logits_capture_events(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    events: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("event") == "logits_capture":
            events.append(event)
    return events


def _summary_matches(
    summary: object,
    *,
    request_id: str,
    step_id: int | None,
    dispatch_id: int | None,
) -> bool:
    if not isinstance(summary, dict):
        return False
    summary_request_id = summary.get("request_id")
    if summary_request_id is not None and str(summary_request_id) != request_id:
        return False
    if step_id is not None and summary.get("step_id") is not None:
        if int(summary["step_id"]) != int(step_id):
            return False
    if dispatch_id is not None and summary.get("dispatch_id") is not None:
        if int(summary["dispatch_id"]) != int(dispatch_id):
            return False
    return True


def _canonical_sparse_diff(summary: dict[str, object]) -> SparseDiff | None:
    raw = summary.get("sparse_diff")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise PassiveExecutionError("trace sparse_diff must be an object")
    try:
        token_ids = [int(value) for value in raw["token_ids"]]
        deltas = [float(value) for value in raw["deltas"]]
        if len(token_ids) != len(deltas):
            raise ValueError("token_ids and deltas must have the same length")
        return SparseDiff(
            mode=str(raw["mode"]),
            score_space=str(raw["score_space"]),
            token_ids=token_ids,
            deltas=deltas,
            mask_token_count=int(raw.get("mask_token_count", len(token_ids))),
            payload_bytes=int(raw.get("payload_bytes", len(token_ids) * 8)),
            candidate_token_count=int(raw.get("candidate_token_count", 0)),
            filtered_token_count=int(raw.get("filtered_token_count", 0)),
            special_filtered_count=int(raw.get("special_filtered_count", 0)),
            control_filtered_count=int(raw.get("control_filtered_count", 0)),
            base_mass=float(raw.get("base_mass", 0.0)),
            domain_mass=float(raw.get("domain_mass", 0.0)),
            entropy_base=float(raw.get("entropy_base", 0.0)),
            entropy_domain=float(raw.get("entropy_domain", 0.0)),
            early_exit_reason=str(raw.get("early_exit_reason", "")),
            effective_vocab_size=(
                int(raw["effective_vocab_size"])
                if raw.get("effective_vocab_size") is not None
                else None
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise PassiveExecutionError(f"invalid canonical sparse_diff in trace: {exc}") from exc
