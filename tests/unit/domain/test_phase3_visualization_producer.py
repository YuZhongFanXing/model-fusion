from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from mm_infer.domain.phase3_runner import Phase3DomainRunner
from mm_infer.observability.phase3_visualization import (
    append_event, commit_event, payload_event,
)
from mm_infer.phase3_validation import (
    ClosedPrefixCommitter, ConversionConfig, DeterministicAssigner,
    LookupModel, Phase3Converter,
)
from mm_infer.phase3_validation.types import Beam, SpecialSymbol


def test_capture_is_opt_in_and_immutable_and_preserves_output():
    model = LookupModel(
        tables=({(): {1: .7, 2: .3}}, {(): {1: .4, 2: .6}}),
        pieces={1: b"a", 2: b"b"},
    )
    converter = Phase3Converter(
        model, ClosedPrefixCommitter({b"a": 10, b"b": 11}),
        DeterministicAssigner({99: 1.0}),
        ConversionConfig(theta=0.0, tree_width=2, beam_limit=2, max_depth=1),
    )
    root = Beam((), b"", (1.0, 1.0))
    normal = converter.convert([root])
    assert normal.trace.rounds[0].visualization_beams == ()
    traced = converter.convert([root], capture_visualization=True)
    assert traced.distributions == normal.distributions
    row = traced.trace.rounds[0]
    assert len(row.visualization_roots) == 1
    assert row.visualization_roots[0].mass == (1.0, 1.0)
    assert [(b.path, b.mass, b.disposition) for b in row.visualization_beams] == [
        ((1,), (.7, .4), "committed"),
        ((2,), (.3, .6), "committed"),
    ]
    root.mass = (0.0, 0.0)
    root.children[0].mass = (0.0, 0.0)
    assert row.visualization_roots[0].mass == (1.0, 1.0)
    assert row.visualization_beams[0].mass == (.7, .4)
    payload = SimpleNamespace(
        forward_count=traced.trace.forward_count, work=None,
        round_depth=1, reached_max_depth=True, committer_seconds=0.0,
        assigner_seconds=0.0, tree_forward_seconds=.01,
        payload_ready_seconds=.02,
    )
    event = payload_event("rid", 1, "", traced, payload)
    assert event["visualization"]["rounds"][0]["beams"][0]["parent_id"] == "root"
    assert event["distribution"]["token_ids"] == [10, 11]
    assert event["event"] == "payload"
    assert event["metrics"]["work"] is None


def test_jsonl_trace_is_strict_and_special_explicit(tmp_path):
    path = tmp_path / "trace.jsonl"
    commit = commit_event("rid", 2, (123,), (b"\xe2",), (4,), "�")
    special = commit_event("rid", 3, (456,), (SpecialSymbol("eos"),), (), "<special:eos>")
    assert commit["main_piece_hex"] == "e2"
    assert special["main_piece_special"] == "eos"
    append_event(str(path), commit)
    append_event(str(path), special)
    assert [obj["determination"] for obj in map(json.loads, path.read_text().splitlines())] == [2, 3]
    try:
        append_event(str(path), {"not_finite": math.inf})
    except ValueError:
        pass
    else:
        raise AssertionError("nonfinite JSON should be rejected")
    assert len(path.read_text().splitlines()) == 2


def test_batch_commit_explicitly_records_every_main_token(tmp_path, monkeypatch):
    from mm_infer.domain.phase3_runner import Phase3DomainRunner
    from mm_infer.observability.phase3_visualization import TRACE_ENV

    class Worker:
        def request(self, request):
            return {}

    class Rounds:
        base = Worker()
        domain = Worker()
        def retire(self, request_id):
            pass

    class Session:
        def __init__(self, rounds):
            self.rounds = rounds
            self.visualization_path = ""
            self.visualization_pending = 1
            self.visualization_main_text = ""
        def commit_main(self, piece):
            return SimpleNamespace(committed_domain_tokens=(len(piece),), rebuild_events=0), False

    class Trigger:
        def _worker(self, role):
            return Worker()

    path = tmp_path / "batch.jsonl"
    monkeypatch.setenv(TRACE_ENV, str(path))
    runner = Phase3DomainRunner(
        trigger=Trigger(), max_model_len=100, width=2, depth=2,
        session_factory=lambda rid, prompt, rounds: Session(rounds),
        main_token_piece=lambda token_id: {1: b"\xe2", 2: b"\x82\xac"}[token_id],
    )
    runner.add_request("rid", [100])
    runner.commit_canonical("rid", (1, 2), finished=False)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["main_token_ids"] == [1, 2]
    assert records[0]["main_pieces_hex"] == ["e2", "82ac"]
    assert records[0]["domain_tokens"] == [1, 2]
    assert records[0]["current_main_text"] == "€"


def test_payload_writer_failure_propagates_without_advancing_determination(monkeypatch):
    from mm_infer.domain import phase3_hub
    from mm_infer.domain.phase3_hub import Phase3HubSession

    class Converter:
        model = SimpleNamespace(forward_seconds=0.0, forward_calls=0)

    class Rounds:
        def retire(self, rid):
            pass
        def work_snapshot(self, rid, *, complete=False):
            from mm_infer.protocol.phase3 import Phase3RoleWork, Phase3WorkSnapshot
            return Phase3WorkSnapshot(0, complete, Phase3RoleWork(), Phase3RoleWork())

    hub = Phase3HubSession(
        converter=Converter(), stream=None, rounds=Rounds(),
        adapter=SimpleNamespace(_request_id="rid"),
        visualization_path="/trace.jsonl",
    )
    conversion = SimpleNamespace(
        trace=SimpleNamespace(rounds=(), forward_count=0),
        distributions=(SimpleNamespace(token_ids=(1,), logprobs=(0.0,)),
                       SimpleNamespace(token_ids=(1,), logprobs=(0.0,))),
        ledgers=(SimpleNamespace(), SimpleNamespace()),
    )
    monkeypatch.setattr(phase3_hub, "payload_event", lambda *args: {})
    def fail_write(*args):
        raise OSError("payload trace unavailable")
    monkeypatch.setattr(phase3_hub, "append_event", fail_write)
    prepared = {"started": __import__("time").perf_counter(),
                "physical_forwards_before": 0, "tree_seconds_before": 0.0,
                "canonical_forwards_before": 0}
    with pytest.raises(OSError, match="payload trace unavailable"):
        hub._payload_finalize(prepared, conversion)
    assert hub.visualization_determination == 0
    assert hub.visualization_pending is None


def test_commit_writer_failure_propagates_and_preserves_pending(tmp_path, monkeypatch):
    from mm_infer.domain import phase3_runner
    from mm_infer.observability.phase3_visualization import TRACE_ENV

    class Worker:
        def request(self, request):
            return {}
    class Rounds:
        base = Worker()
        domain = Worker()
        def retire(self, request_id):
            pass
    class Session:
        visualization_pending = 1
        visualization_main_text = ""
        def __init__(self, rounds):
            self.rounds = rounds
        def commit_main(self, piece):
            return SimpleNamespace(committed_domain_tokens=(), rebuild_events=0), False
    class Trigger:
        def _worker(self, role):
            return Worker()

    monkeypatch.setenv(TRACE_ENV, str(tmp_path / "trace.jsonl"))
    runner = Phase3DomainRunner(
        trigger=Trigger(), max_model_len=100, width=2, depth=2,
        session_factory=lambda rid, prompt, rounds: Session(rounds),
        main_token_piece=lambda token_id: b"a",
    )
    runner.add_request("rid", [100])
    def fail_write(*args):
        raise OSError("commit trace unavailable")
    monkeypatch.setattr(phase3_runner, "append_event", fail_write)
    with pytest.raises(OSError, match="commit trace unavailable"):
        runner.commit_canonical("rid", (1,), finished=False)
    assert runner.sessions["rid"].visualization_pending == 1
    assert runner.context_for("rid") == [100]


def test_utf8_piece_boundaries_and_specials():
    parts = [b"\xe2", b"\x82\xac"]
    assert Phase3DomainRunner._visualization_text(parts) == "€"
    parts += [SpecialSymbol("eos"), b"! "]
    assert Phase3DomainRunner._visualization_text(parts) == "€<special:eos>! "
