from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from mm_infer.domain.phase3_runner import Phase3DomainRunner
from mm_infer.domain.runner import DomainTargetBatchItem
from mm_infer.protocol.phase2_contract import (
    CanonicalIdentity,
    EnginePhase,
    PromptViewIdentity,
    RequestTarget,
    TargetPhase,
)


@dataclass
class _Update:
    committed_domain_tokens: tuple[int, ...]
    rebuilt: bool = False
    rebuild_events: int = 0


class _Worker:
    def __init__(self, name: str):
        self.name = name
        self.requests = []

    def request(self, payload):
        self.requests.append(payload)
        return {"type": "result"}


class _Rounds:
    def __init__(self):
        self.base = _Worker("base")
        self.domain = _Worker("domain")
        self.retired = []
        self.diagnostics = []

    def emit_diagnostics(self, request_id, *, complete):
        self.diagnostics.append((request_id, complete))

    def retire(self, request_id):
        self.retired.append(request_id)


class _Session:
    def __init__(self, rounds, *, payload=None):
        self.rounds = rounds
        self.stream = SimpleNamespace(domain_prefix=(91,))
        self.adapter = SimpleNamespace()
        self.pieces = []
        self.payload = payload or _Payload()
        self.rebuilds = []

    def commit_main(self, piece):
        self.pieces.append(piece)
        return _Update((int(piece) + 100,)), False

    def rebuild_engines(self, prefix):
        self.rebuilds.append(tuple(prefix))

    def build_payload(self):
        return self.payload


class _Payload:
    def to_protocol(self):
        return "protocol-payload"


class _Trigger:
    def __init__(self):
        self.workers = {"base": _Worker("base"), "domain": _Worker("domain")}
        self.preloaded = False
        self.closed = False

    def preload(self):
        self.preloaded = True

    def _worker(self, role):
        return self.workers[role]

    def close(self):
        self.closed = True


def _target(*, phase=TargetPhase.BOUNDARY_LOGITS, proposal=()):
    canonical = CanonicalIdentity(
        prompt_view=PromptViewIdentity("rid", 0, 0, "view"),
        canonical_index=0,
    )
    return RequestTarget(
        canonical=canonical,
        phase=phase,
        max_computed_tokens=17,
        target_epoch=1,
        proposal_token_ids=tuple(proposal),
    )


def _runner():
    trigger = _Trigger()
    sessions = {}

    def factory(request_id, prompt_ids, rounds):
        session = _Session(rounds)
        sessions[request_id] = session
        return session

    runner = Phase3DomainRunner(
        trigger=trigger,
        max_model_len=128,
        width=2,
        depth=2,
        session_factory=factory,
        main_token_piece=lambda token_id: token_id + 1,
    )
    return runner, trigger, sessions


def test_phase3_runner_implements_live_runtime_lifecycle_and_main_piece_commit():
    runner, trigger, sessions = _runner()

    runner.open_view("rid", (10, 11), cache_salt="salt")
    assert runner.context_for("rid") == [10, 11]
    assert sessions["rid"].pieces == []

    trace = runner.commit_canonical("rid", (7,), finished=False)
    assert sessions["rid"].pieces == [8]
    assert trace.committed_token_ids == [108]
    assert sessions["rid"].rebuilds == []
    assert runner.context_for("rid") == [10, 11, 7]

    runner.abort_view("rid")
    assert not runner.has_request("rid")
    assert sessions["rid"].rounds.base.requests[-1]["operation"] == "abort_request"


def test_terminal_commit_flushes_diagnostics_after_all_tokens_before_abort():
    runner, trigger, sessions = _runner()
    runner.open_view("rid", (10, 11))
    session = sessions["rid"]
    events = []
    original_commit = session.commit_main

    def commit(piece):
        events.append(("commit", piece))
        return original_commit(piece)

    session.commit_main = commit
    session.rounds.emit_diagnostics = lambda rid, *, complete: events.append(
        ("diagnostics", rid, complete))
    trigger.workers["base"].request = lambda payload: events.append(
        ("worker", payload["operation"])) or {"type": "result"}
    runner.commit_canonical("rid", (7, 8), finished=True)
    assert events[:3] == [("commit", 8), ("commit", 9), ("diagnostics", "rid", True)]
    assert events[3:] == [("worker", "abort_request")]


def test_phase3_runner_reports_protocol_frontier_and_payload_without_main_proposals():
    runner, _trigger, _sessions = _runner()
    runner.open_view("rid", (10,))
    item = DomainTargetBatchItem("rid", _target(), step_id=3, dispatch_id=4)

    result = runner.prepare_target_batch([item])["rid"]

    assert result.phase3_payload == "protocol-payload"
    assert result.base_phase is EnginePhase.LOGITS_READY
    assert result.base_num_computed_tokens == 17
    assert result.domain_num_computed_tokens == 17


def test_phase3_runner_rejects_main_owned_tree_proposals():
    runner, _trigger, _sessions = _runner()
    runner.open_view("rid", (10,))
    item = DomainTargetBatchItem(
        "rid", _target(proposal=(4,)), step_id=3, dispatch_id=4
    )

    result = runner.prepare_target_batch([item])["rid"]

    assert result.phase3_payload == "protocol-payload"


def test_acceptance_rebuild_raises_without_extra_forward():
    runner, trigger, sessions = _runner()
    runner.open_view("rid", (10, 11))
    session = sessions["rid"]
    session.commit_main = lambda piece: (_Update((91,), rebuilt=True), True)
    before = [len(worker.requests) for worker in trigger.workers.values()]
    with pytest.raises(RuntimeError, match="extra forwards are forbidden"):
        runner.commit_canonical("rid", (7,), finished=False)
    assert session.rebuilds == []
    assert [len(worker.requests) for worker in trigger.workers.values()] == before


def test_native_acceptance_rebuild_is_deferred_to_next_round(monkeypatch):
    runner, trigger, sessions = _runner()
    runner.open_view("rid", (10, 11))
    session = sessions["rid"]
    session.commit_main = lambda piece: (_Update((), rebuilt=True), True)
    monkeypatch.setenv("MM_INFER_PHASE3_ALLOW_NATIVE_REBUILD", "1")

    trace = runner.commit_canonical("rid", (7,), finished=False)

    assert trace.committed_token_ids == []
    assert runner.context_for("rid") == [10, 11, 7]
    assert session.rebuilds == []
    assert all(not worker.requests for worker in trigger.workers.values())


def test_phase3_execution_failure_reaches_the_service_owner():
    runner, _trigger, sessions = _runner()
    runner.open_view("rid", (10,))
    def fail():
        raise RuntimeError("missing verified KV")
    sessions["rid"].build_payload = fail
    item = DomainTargetBatchItem("rid", _target(), step_id=1, dispatch_id=1)
    with pytest.raises(RuntimeError, match="missing verified KV"):
        runner.prepare_target_batch([item])
    assert runner.fail_fast_execution
