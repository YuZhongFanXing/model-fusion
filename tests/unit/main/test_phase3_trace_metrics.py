"""Phase-3 metrics survive synchronous and versioned dispatch tracing."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mm_infer.main.async_diff import AsyncDiffKey, VersionedAsyncRuntime
from mm_infer.protocol.phase3 import (
    Phase3MassLedger, Phase3RoleWork, Phase3WorkSnapshot, SparseMainVocabDist)
from mm_infer.vllm_bridge import dispatch_hook


def step_result():
    ledger = Phase3MassLedger(committed=0.5, unknown=0.2, impossible=0.1,
                              ngram=0.1, dropped=0.05, remaining=0.05,
                              dropped_topk=0.05, dropped_theta=0.0, dropped_numeric=0.0)
    dist = SparseMainVocabDist(
        token_ids=[1], domain_logprobs=[-1.0], base_logprobs=[-2.0],
        domain_ledger=ledger, base_ledger=ledger, forward_count=2,
        round_depth=3, work=Phase3WorkSnapshot(snapshot_index=0, complete=True,
            base=Phase3RoleWork(verification_forwards=1, verification_slots=3),
            domain=Phase3RoleWork(verification_forwards=2, verification_slots=7)),
        tree_forward_seconds=0.04,
        payload_ready_seconds=0.05)
    return SimpleNamespace(
        error_code=None, error_message='', sparse_diff=None,
        main_cache_report=None, domain_cache_report=None,
        domain_result=SimpleNamespace(sparse_main_vocab_dist=dist,
                                      wasted_forwards=0, rebuild_events=0))


def assert_metrics(fields):
    metrics = fields['phase3_metrics']
    assert metrics['forward_count'] == 2
    assert metrics['work']['base']['verification_slots'] == 3
    assert metrics['work']['domain']['verification_forwards'] == 2
    assert metrics['round_depth'] == 3
    assert metrics['payload_ready_seconds'] == 0.05
    assert metrics['domain'] == {
        'S_c': 0.5, 'S_u': 0.2, 'S_i': 0.1, 'S_n': 0.1, 'D': 0.05, 'N': 0.05}
    assert metrics['base'] == metrics['domain']
    assert fields['wasted_forwards'] == fields['rebuild_events'] == 0


@pytest.mark.parametrize('result', [SimpleNamespace(),
    SimpleNamespace(domain_result=None),
    SimpleNamespace(domain_result=SimpleNamespace(sparse_main_vocab_dist=None))])
def test_non_phase3_results_do_not_fabricate_metrics(result):
    assert dispatch_hook._phase3_step_trace_fields(result) == {}


def test_sync_trace_retains_phase3_metrics(monkeypatch):
    monkeypatch.delenv('MM_INFER_ACCELERATION_MODE', raising=False)
    monkeypatch.delenv('MM_INFER_PHASE1_ASYNC_DISPATCH', raising=False)
    monkeypatch.delenv('MM_INFER_PHASE1_FAKE_DIFF_REQUEST_ID', raising=False)
    session = SimpleNamespace(run_step=Mock(return_value=step_result()),
                              infer_is_generate_step=lambda **kwargs: False)
    manager = SimpleNamespace(session_for=lambda rid: session)
    monkeypatch.setattr(dispatch_hook, 'current_main_request_lifecycle_manager', lambda: manager)
    monkeypatch.setattr(dispatch_hook, '_update_session_cache_observation_from_scheduler_output', Mock())
    monkeypatch.setattr(dispatch_hook, '_DISPATCH_REGISTRY', Mock())
    events = []
    monkeypatch.setattr(dispatch_hook, 'write_trace_event', lambda name, **fields: events.append((name, fields)))
    dispatch_hook._register_from_lifecycle_sessions(
        scheduler_output=SimpleNamespace(num_scheduled_tokens={'r': 1}))
    trace = next(fields for name, fields in events if name == 'dispatch_lifecycle_sessions')
    assert_metrics(trace['step_traces_by_request']['r'])


def test_legacy_async_trace_retains_phase3_metrics(monkeypatch):
    events = []
    monkeypatch.setattr(dispatch_hook, 'write_trace_event', lambda name, **fields: events.append((name, fields)))
    session = SimpleNamespace(run_step=Mock(return_value=step_result()))
    dispatch_hook._async_run_step(session, Mock(), 'r', 1, 1, 1, False, ())
    trace = next(fields for name, fields in events if name == 'async_run_step_result')
    assert_metrics(trace)


def test_versioned_trace_retains_phase3_metrics(monkeypatch):
    runtime = VersionedAsyncRuntime()
    session = SimpleNamespace(domain_client=object(), domain_id='domain')
    jobs = [(session, Mock(), 'r', 1, 1, 1, False, ())]
    runtime.store.reserve(AsyncDiffKey('r', 1, 1), is_generate_step=False)
    def transaction(items):
        if False:
            yield
        return {'r': step_result()}
    monkeypatch.setattr(dispatch_hook, 'versioned_async_runtime', lambda: runtime)
    monkeypatch.setattr(dispatch_hook, 'advance_domain_batch_transaction', transaction)
    monkeypatch.setattr(dispatch_hook, '_discard_worker_proposal', Mock())
    events = []
    monkeypatch.setattr(dispatch_hook, 'write_trace_event', lambda name, **fields: events.append((name, fields)))
    runtime.submit(dispatch_hook._versioned_async_run_batch, jobs, {}, request_ids=['r'])
    trace = next(fields for name, fields in events if name == 'versioned_async_batch_entry_result')
    assert_metrics(trace)


def test_optimized_terminal_trace_precedes_summary_with_final_work(monkeypatch):
    """Actual versioned batch branch emits the terminal payload before finish."""
    from mm_infer.observability import request_aggregator as aggregator
    runtime = VersionedAsyncRuntime()
    session = SimpleNamespace(domain_client=object(), domain_id='domain')
    jobs = [(session, Mock(), 'terminal-work-r', 1, 1, 1, False, ())]
    runtime.store.reserve(AsyncDiffKey('terminal-work-r', 1, 1), is_generate_step=False)
    result = step_result()
    from dataclasses import replace
    result.domain_result.sparse_main_vocab_dist = replace(
        result.domain_result.sparse_main_vocab_dist, work=Phase3WorkSnapshot(
        snapshot_index=0, complete=True,
        base=Phase3RoleWork(verification_forwards=1, verification_slots=3),
        domain=Phase3RoleWork(verification_forwards=1, verification_slots=5)))
    def transaction(items):
        if False:
            yield
        return {'terminal-work-r': result}
    monkeypatch.setattr(dispatch_hook, 'versioned_async_runtime', lambda: runtime)
    monkeypatch.setattr(dispatch_hook, 'advance_domain_batch_transaction', transaction)
    monkeypatch.setattr(aggregator, '_write_summary_outputs', lambda summary: None)
    emitted = []
    aggregator.observe_trace_event('lifecycle_open',
        {'request_id': 'terminal-work-r', 'accepted': True})
    aggregator.observe_trace_event('commit_events',
        {'committed_request_ids': ['terminal-work-r'],
         'token_ids_by_request': {'terminal-work-r': [7]}})
    def write_trace(name, **fields):
        emitted.append(name)
        aggregator.observe_trace_event(name, fields)
    def finish(request_id, **kwargs):
        emitted.append('lifecycle_finish')
        summary = aggregator.observe_trace_event('lifecycle_finish',
            {'request_id': request_id})[0]
        assert summary['work_accounting_complete']
        assert summary['base_slots_per_main_token'] == 3
        assert summary['domain_slots_per_main_token'] == 5
    monkeypatch.setattr(dispatch_hook, 'write_trace_event', write_trace)
    monkeypatch.setattr(dispatch_hook, '_complete_precommitted_terminal', finish)
    runtime.submit(dispatch_hook._versioned_async_run_batch,
                   jobs, {}, {'terminal-work-r': 'length'}, request_ids=['terminal-work-r'])
    assert emitted.index('versioned_async_batch_entry_result') < emitted.index('lifecycle_finish')
