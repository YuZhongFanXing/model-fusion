"""Real converter/stream coverage of retained-prefix promotion; no model execution."""
import math

import pytest

from mm_infer.protocol.compact_tree_layout import build_compact_tree
from mm_infer.domain.phase3_hub import DualTreeVerifyAdapter, Phase3HubSession
from mm_infer.phase3_validation import (
    ClosedPrefixCommitter, ConversionConfig, DeterministicAssigner,
    Phase3Converter, Phase3StreamState,
)
from mm_infer.protocol.phase3 import ColumnTopKResult


class RecordedRounds:
    """Record only input paths: predicted next tokens do not have KV yet."""
    width = 2
    depth = 2

    def __init__(self):
        self.verified = set()
        self.forwards = []
        self.commits = []
        self.root_verified = False
        self.tables = {(): {1: 1.0}, (1,): {2: 1.0}}

    def begin_determination(self, rid):
        pass

    def end_determination(self, rid):
        pass

    def retire(self, rid):
        pass

    def work_snapshot(self, rid, *, complete=False):
        from mm_infer.protocol.phase3 import Phase3RoleWork, Phase3WorkSnapshot
        return Phase3WorkSnapshot(0, complete, Phase3RoleWork(), Phase3RoleWork())

    def build_tree(self, paths):
        return build_compact_tree(paths, width=self.width, depth=self.depth)

    def round_topks(self, rid, round_id, *, domain_paths, base_paths):
        assert domain_paths == base_paths
        self.root_verified = True
        self.forwards.append(tuple(domain_paths))
        for path in domain_paths:
            self.verified.update(tuple(path[:n]) for n in range(1, len(path) + 1))
        rows = [self.tables[tuple(path)] for path in domain_paths]
        rows.extend([self.tables[()]] * (self.width - len(rows)))
        result = ColumnTopKResult(
            request_id=rid, round_id=round_id,
            token_ids=tuple(tuple(row) for row in rows),
            logits=tuple(tuple(math.log(p) for p in row.values()) for row in rows),
            log_normalizers=tuple(0.0 for _ in rows))
        return result, result

    def has_verified_path(self, tokens):
        return tuple(tokens) in self.verified

    def has_computed_prefix(self, tokens):
        return self.root_verified and (len(tokens) == 1 or tuple(tokens[:-1]) in self.verified)

    def commit(self, rid, tokens):
        tokens = tuple(tokens)
        assert self.has_computed_prefix(tokens)
        self.root_verified = tokens in self.verified
        self.verified = {p[len(tokens):] for p in self.verified
                         if len(p) > len(tokens) and p[:len(tokens)] == tokens}
        self.commits.append(tokens)


def session(domain_committer):
    rounds = RecordedRounds()
    adapter = DualTreeVerifyAdapter(rounds=rounds, token_pieces={1: b'a', 2: b'x'},
                                    request_id='r')
    stream = Phase3StreamState(adapter, domain_committer, fixed_token_boundary=True)
    adapter.bind_stream(stream)
    converter = Phase3Converter(
        adapter, ClosedPrefixCommitter({b'ax': 100, b'x': 101}),
        DeterministicAssigner({999: 1.0}),
        ConversionConfig(theta=0.0, tau=0.0, tree_width=2, beam_limit=2,
                         max_depth=2, top_k=2), stream.resolve_status)
    return Phase3HubSession(converter, stream, rounds, adapter), rounds


def test_predicted_leaf_remains_next_root_and_commit_does_not_replay():
    hub, rounds = session(ClosedPrefixCommitter({b'a': 1, b'x': 2}))
    payload = hub.build_payload()
    assert payload.token_ids == (100,)
    assert rounds.forwards == [((),), ((1,),)]
    assert rounds.has_verified_path((1,))
    assert not rounds.has_verified_path((1, 2))
    before = list(rounds.forwards)
    update, _ = hub.commit_main(b'ax')
    assert update.committed_domain_tokens == (1, 2)
    assert rounds.forwards == before
    assert rounds.commits == [(1, 2)]


def test_cached_converter_children_reuse_retained_engine_kv():
    class DelayedDomainCommitter:
        def first_token(self, pending, prefix=b''):
            if pending.startswith(b'ax'):
                return 1
            if pending.startswith(b'x'):
                return 2
            return None
        first_token_closed = first_token
    hub, rounds = session(DelayedDomainCommitter())
    hub.build_payload()
    update, _ = hub.commit_main(b'a')
    assert update.committed_domain_tokens == ()
    assert hub.stream.root.children
    before = list(rounds.forwards)
    hub.build_payload()
    assert rounds.forwards == before
    assert rounds.has_verified_path((1,))
    update, _ = hub.commit_main(b'x')
    assert update.committed_domain_tokens == (1, 2)
    assert rounds.forwards == before
    assert rounds.commits == [(1, 2)]


def test_max_depth_child_has_no_cached_logits_and_next_root_is_singleton():
    class DelayedDomainCommitter:
        def first_token(self, pending, prefix=b''):
            if pending.startswith(b'ax'):
                return 1
            if pending.startswith(b'x'):
                return 2
            return None
        first_token_closed = first_token

    hub, rounds = session(DelayedDomainCommitter())
    hub.build_payload()  # d=1 root logits, d=2 logits for (1,)
    assert rounds.forwards == [((),), ((1,),)]
    parent = hub.stream.root.children[0]
    assert parent.path == (1,) and parent.children is not None
    child = parent.children[0]
    assert child.path == (1, 2) and child.children is None
    update, _ = hub.commit_main(b'ax')
    assert update.committed_domain_tokens == (1, 2)
    assert rounds.forwards == [((),), ((1,),)]  # no hidden child-logits replay
    assert hub.stream.root.path == (1, 2) and hub.stream.root.children is None
    gen = hub.payload_gen()
    plan = next(gen)
    assert plan[2] == [(1, 2)]  # one uncached root; adapter strips committed prefix
    assert len(plan[1]) == 1 and plan[1][0].children is None
    gen.close()


def test_all_impossible_empty_diff_then_off_tree_canonical_commit(monkeypatch):
    from mm_infer.domain.phase3_tree_rounds import Phase3TreeRounds
    from types import SimpleNamespace

    class DelayedCommitter:
        def first_token(self, pending, prefix=b''):
            if pending.startswith(b'ax'):
                return 3
            if pending.startswith(b'x'):
                return 2
            return None
        first_token_closed = first_token

    recorded = RecordedRounds()
    recorded.tables = {(): {1: 1.0}}
    adapter = DualTreeVerifyAdapter(rounds=recorded,
                                   token_pieces={1: b'b', 2: b'x', 3: b'a'}, request_id='r')
    stream = Phase3StreamState(adapter, DelayedCommitter(), fixed_token_boundary=True)
    adapter.bind_stream(stream)
    converter = Phase3Converter(adapter, ClosedPrefixCommitter({b'b': 100}),
                                DeterministicAssigner({999: 1.0}),
                                ConversionConfig(theta=0.0, tau=0.0, tree_width=2,
                                                 beam_limit=2, max_depth=2, top_k=2),
                                stream.resolve_status)
    hub = Phase3HubSession(converter, stream, recorded, adapter)
    hub.build_payload()
    hub.commit_main(b'a')
    before = list(recorded.forwards)
    empty = hub.build_payload()
    assert empty.token_ids == ()
    assert all(ledger.impossible == ledger.remaining for ledger in empty.ledgers)
    assert recorded.forwards == before

    class Worker:
        def __init__(self, name):
            self.name, self.commands = name, []
        def begin(self, command):
            self.commands.append(command)
    rounds = Phase3TreeRounds(Worker('base'), Worker('domain'), width=2, depth=2)
    rounds._prefix_len['r'] = 5
    rounds._computed_len['r'] = 4
    rounds._root_verified = True
    rounds._determination = 2
    hub.rounds = rounds
    def receive(workers, *, captures):
        assert not captures
        assert [w.commands[-1]['operation'] for w in workers.values()] == ['commit_tree'] * 2
        return {name: {'request_id': 'r', 'determination': 2, 'num_computed_tokens': 4,
                       'commit_diagnostic': {'valid_canonical_extent': 4,
                                             'old_computed': 4, 'new_computed': 4,
                                             'prefix_length': 5, 'append_length': 2,
                                             'kv_commit_write': False,
                                             'zero_copy_rows': 0, 'copied_rows': 0,
                                             'copied_bytes': 0, 'reason': 'off_tree'}}
                for name in workers}
    monkeypatch.setattr('mm_infer.domain.phase3_tree_rounds.receive_worker_frames', receive)
    update, _ = hub.commit_main(b'x')
    assert update.committed_domain_tokens == (3, 2)
    assert stream.domain_prefix == (3, 2)
    assert rounds._prefix_len['r'] == 7 and rounds._computed_len['r'] == 4
    assert recorded.forwards == before
    assert all(len(w.commands) == 1 for w in (rounds.base, rounds.domain))
    # A terminal request stops here: no warm/model operation at commit time.
