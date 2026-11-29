"""Main-thread assignment overlaps submitted verify, preserving seeded semantics."""
from types import SimpleNamespace

import pytest

from mm_infer.domain.phase3_hub import DualTreeVerifyAdapter
from mm_infer.domain.phase3_tree_rounds import Phase3TreeRounds
from mm_infer.protocol.compact_tree_layout import build_compact_tree
from mm_infer.vllm_bridge.tree_work_accounting import role_work
from mm_infer.phase3_validation import ConversionConfig, Phase3Converter
from mm_infer.phase3_validation.adapters import LookupModel, ClosedPrefixCommitter, DeterministicAssigner


def converter():
    return Phase3Converter(
        LookupModel(tables=({(): {1: .5, 2: .3, 4: .2}, (1,): {3: 1.0}, (2,): {3: 1.0}},),
                    pieces={1: b'a', 2: b'b', 3: b'x', 4: b'c'}),
        ClosedPrefixCommitter({b'ax': 10, b'bx': 20, b'cx': 30}),
        DeterministicAssigner({20: 1.0}),
        ConversionConfig(theta=0.0, tau=0.0, tree_width=1,
                         beam_limit=2, max_depth=2, top_k=3))


def test_assignment_compute_reordering_preserves_all_mass_and_trace():
    serial = converter().convert()
    conv = converter()
    gen = conv.convert_gen()
    plan = next(gen)
    callbacks = 0
    while True:
        _, _, paths, _, work = plan
        if work is not None:
            work()
            callbacks += 1
            with pytest.raises(RuntimeError, match='already computed'):
                work()
        distributions = conv.model.next_distributions(paths)
        try:
            plan = gen.send(distributions)
        except StopIteration as stop:
            overlapped = stop.value
            break
    assert callbacks == 1
    assert overlapped == serial


class Worker:
    def __init__(self, name, events):
        self.name, self.events = name, events
    def start_gate(self, *args, **kwargs):
        self.events.append('launch-' + self.name)
    def close(self):
        self.events.append('close-' + self.name)


def rounds_fixture(events):
    rounds = Phase3TreeRounds(Worker('base', events), Worker('domain', events), width=1, depth=1)
    rounds._prefix_len['r'] = 2
    rounds._computed_len['r'] = 1
    return rounds


def test_both_launches_precede_assignment_and_capture(monkeypatch):
    events = []
    rounds = rounds_fixture(events)
    def receive(workers, *, captures):
        assert captures
        events.append('receive')
        work = role_work({}).as_dict()
        return {name: {'generation': 1, 'work_by_request': {'r': work}, 'rows': [
            {'request_id': 'r', 'position_index': 0, 'token_ids': [1],
             'logits': [0.0], 'log_normalizer': 0.0}]} for name in workers}
    monkeypatch.setattr('mm_infer.domain.phase3_tree_rounds.receive_worker_frames', receive)
    rounds.round_topks('r', 1, domain_paths=[()], base_paths=[()],
                       on_inflight=lambda: events.append('assign'))
    assert events == ['launch-base', 'launch-domain', 'assign', 'receive']


def test_assigner_failure_closes_both_workers_and_poison_blocks_reentry(monkeypatch):
    events = []
    rounds = rounds_fixture(events)
    def bad():
        raise ValueError('assignment broke')
    def forbidden(*args, **kwargs):
        pytest.fail('must not wait for captures after assignment failure')
    monkeypatch.setattr('mm_infer.domain.phase3_tree_rounds.receive_worker_frames', forbidden)
    with pytest.raises(ValueError, match='assignment broke'):
        rounds.round_topks('r', 1, domain_paths=[()], base_paths=[()], on_inflight=bad)
    assert events == ['launch-base', 'launch-domain', 'close-base', 'close-domain']
    with pytest.raises(RuntimeError, match='in-flight assignment failed'):
        rounds.round_topks('r', 2, domain_paths=[()], base_paths=[()])
    assert len(events) == 4


def test_cached_only_runs_assignment_without_forward():
    events = []
    adapter = DualTreeVerifyAdapter(rounds=SimpleNamespace(), token_pieces={}, request_id='r')
    assert adapter.next_distributions([], on_inflight=lambda: events.append('assign')) == []
    assert events == ['assign']


def test_width_chunks_invoke_assignment_once(monkeypatch):
    from mm_infer.protocol.phase3 import ColumnTopKResult
    rounds = SimpleNamespace(width=1, depth=1, build_tree=lambda paths: build_compact_tree(paths, width=1, depth=1))
    calls = []
    def topks(rid, round_id, *, domain_paths, base_paths, on_inflight=None):
        calls.append(round_id)
        if on_inflight:
            on_inflight()
        result = ColumnTopKResult(request_id=rid, round_id=round_id,
            token_ids=((1,),), logits=((0.0,),), log_normalizers=(0.0,))
        return result, result
    rounds.round_topks = topks
    adapter = DualTreeVerifyAdapter(rounds=rounds, token_pieces={}, request_id='r')
    adapter.bind_stream(SimpleNamespace(domain_prefix=()))
    assigned = []
    assert len(adapter.next_distributions([(1,), (2,)], on_inflight=lambda: assigned.append(1))) == 2
    assert calls == [0, 1] and assigned == [1]


@pytest.mark.parametrize("max_depth", [1, 2])
def test_production_hub_assigner_identity_without_runtime_scope(monkeypatch, tmp_path, max_depth):
    import math
    from mm_infer.domain.phase3_hub import Phase3HubSession
    from mm_infer.observability import latency_trace as latency
    from mm_infer.protocol.phase3 import ColumnTopKResult

    monkeypatch.setenv(latency.ENV, str(tmp_path / "latency.jsonl"))
    monkeypatch.setattr(latency, "_ROWS", [])
    assert latency._CONTEXT.get() == {}

    class Rounds:
        width, depth = 1, 2
        def begin_determination(self, rid):
            pass
        def retire(self, rid):
            pass
        def work_snapshot(self, rid, *, complete=False):
            from mm_infer.protocol.phase3 import Phase3RoleWork, Phase3WorkSnapshot
            return Phase3WorkSnapshot(0, complete, Phase3RoleWork(), Phase3RoleWork())
        def build_tree(self, paths):
            return build_compact_tree(paths, width=self.width, depth=self.depth)
        def round_topks(self, rid, round_id, *, domain_paths, base_paths, on_inflight=None):
            if on_inflight is not None:
                on_inflight()
            row = {1: .5, 2: .3, 4: .2} if not domain_paths[0] else {3: 1.0}
            result = ColumnTopKResult(request_id=rid, round_id=round_id,
                token_ids=(tuple(row),), logits=(tuple(math.log(v) for v in row.values()),),
                log_normalizers=(0.0,))
            return result, result

    rounds = Rounds()
    adapter = DualTreeVerifyAdapter(rounds=rounds,
        token_pieces={1: b'a', 2: b'b', 3: b'x', 4: b'c'}, request_id='actual-request')
    conv = converter()
    conv.model = adapter
    conv.config = ConversionConfig(theta=0.0, tau=0.0, tree_width=1,
        beam_limit=2, max_depth=max_depth, top_k=3)
    stream = SimpleNamespace(domain_prefix=(), roots=lambda: [conv.root(2)],
                             domain_committer=conv.committer)
    adapter.bind_stream(stream)
    hub = Phase3HubSession(conv, stream, rounds, adapter)
    hub.build_payload()
    markers = [row for row in latency._ROWS if row['name'].startswith('domain.assigner.')]
    assert len(markers) == 2
    assert [row['name'] for row in markers] == ['domain.assigner.start', 'domain.assigner.end']
    assert all(row['request_id'] == 'actual-request' for row in markers)
