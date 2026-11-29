"""Thread-safe rendezvous for scheduled capacities and exact GPU proposals."""
from __future__ import annotations

import json
import os
import threading
import time

_WORKER_PROPOSAL_LOCK = threading.Lock()
_WORKER_PROPOSAL_CAPACITIES: dict[tuple[int, int, str], int] = {}
_WORKER_PROPOSAL_EVENTS: dict[tuple[int, int, str], threading.Event] = {}
_WORKER_PROPOSALS: dict[tuple[int, int, str], tuple[int, ...]] = {}


def _phase2_debug(event: str, **fields: object) -> None:
    if os.getenv("MM_INFER_PHASE2_TARGET_DEBUG") != "1":
        return
    print(
        json.dumps(
            {"event": event, "monotonic_s": time.monotonic(), **fields},
            ensure_ascii=True,
            sort_keys=True,
        ),
        flush=True,
    )


def publish_worker_proposals(
    *,
    step_id: int,
    dispatch_id: int,
    proposals_by_request: dict[str, tuple[int, ...]],
) -> None:
    """Publish exact GPU-side proposals for pending ngram-gpu dispatches.

    EngineCore schedules ``-1`` placeholders before the GPU proposer has run.
    The sampler hook calls this function with the real proposal IDs extracted
    from ``SpecDecodeMetadata`` after vLLM has trimmed invalid n-gram slots.
    """

    published_counts: dict[str, int] = {}
    with _WORKER_PROPOSAL_LOCK:
        for request_id, raw_proposal in proposals_by_request.items():
            key = (int(step_id), int(dispatch_id), str(request_id))
            capacity = _WORKER_PROPOSAL_CAPACITIES.get(key)
            if capacity is None:
                continue
            proposal = tuple(int(token_id) for token_id in raw_proposal)
            if any(token_id < 0 for token_id in proposal):
                raise RuntimeError(
                    f"GPU worker proposal contains a negative token ID: request={request_id}"
                )
            if len(proposal) > capacity:
                raise RuntimeError(
                    "GPU worker proposal exceeds scheduled capacity: "
                    f"request={request_id} capacity={capacity} actual={len(proposal)}"
                )
            existing = _WORKER_PROPOSALS.get(key)
            if existing is not None and existing != proposal:
                raise RuntimeError(
                    f"GPU worker proposal changed for dispatch key {key}"
                )
            _WORKER_PROPOSALS[key] = proposal
            _WORKER_PROPOSAL_EVENTS.setdefault(key, threading.Event()).set()
            published_counts[str(request_id)] = len(proposal)
    if published_counts:
        _phase2_debug(
            "worker_proposals_published",
            step_id=int(step_id),
            dispatch_id=int(dispatch_id),
            proposal_counts=published_counts,
        )


def _reserve_worker_proposal(
    *,
    step_id: int,
    dispatch_id: int,
    request_id: str,
    capacity: int,
) -> None:
    key = (int(step_id), int(dispatch_id), str(request_id))
    with _WORKER_PROPOSAL_LOCK:
        if key in _WORKER_PROPOSAL_CAPACITIES:
            raise RuntimeError(f"duplicate GPU worker proposal reservation: {key}")
        _WORKER_PROPOSAL_CAPACITIES[key] = int(capacity)
        _WORKER_PROPOSAL_EVENTS[key] = threading.Event()


def _wait_for_worker_proposal(
    *,
    step_id: int,
    dispatch_id: int,
    request_id: str,
) -> tuple[int, ...]:
    key = (int(step_id), int(dispatch_id), str(request_id))
    with _WORKER_PROPOSAL_LOCK:
        event = _WORKER_PROPOSAL_EVENTS.get(key)
    if event is None:
        raise RuntimeError(f"missing GPU worker proposal reservation: {key}")
    timeout_s = (
        float(os.getenv("MM_INFER_PHASE1_DOMAIN_RPC_TIMEOUT_MS", "300000"))
        / 1000.0
    )
    if not event.wait(timeout_s):
        _discard_worker_proposal(key)
        raise TimeoutError(
            "timed out waiting for exact GPU worker proposal: "
            f"request={request_id} step={step_id} dispatch={dispatch_id}"
        )
    with _WORKER_PROPOSAL_LOCK:
        proposal = _WORKER_PROPOSALS.pop(key, None)
        capacity = _WORKER_PROPOSAL_CAPACITIES.pop(key, None)
        _WORKER_PROPOSAL_EVENTS.pop(key, None)
    if proposal is None or capacity is None:
        raise RuntimeError(f"GPU worker proposal rendezvous was incomplete: {key}")
    if len(proposal) > capacity:
        raise RuntimeError(
            f"GPU worker proposal exceeds reserved capacity: {key}"
        )
    return proposal


def _discard_worker_proposal(key: tuple[int, int, str]) -> None:
    with _WORKER_PROPOSAL_LOCK:
        _WORKER_PROPOSAL_CAPACITIES.pop(key, None)
        _WORKER_PROPOSAL_EVENTS.pop(key, None)
        _WORKER_PROPOSALS.pop(key, None)


class WorkerProposalOperation:
    """Suspend dispatch until the existing native worker publishes proposals."""
    def __init__(self, step_id, dispatch_id, request_id):
        self.key = (step_id, dispatch_id, request_id)

    def start(self):
        return self

    def result(self, timeout=None):
        with _WORKER_PROPOSAL_LOCK:
            event = _WORKER_PROPOSAL_EVENTS.get(self.key)
        if event is None:
            raise RuntimeError(f"missing worker proposal reservation: {self.key}")
        if not event.wait(timeout):
            raise TimeoutError(f"worker proposal deadline expired: {self.key}")
        return _wait_for_worker_proposal(step_id=self.key[0], dispatch_id=self.key[1],
                                         request_id=self.key[2])

    def cancel(self):
        _discard_worker_proposal(self.key)
