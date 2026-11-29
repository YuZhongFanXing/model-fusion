import gc
from types import SimpleNamespace

import pytest

from mm_infer.observability import latency_trace as trace
from mm_infer.phase3_validation.attachment_adapters import AttachmentCommitter


@pytest.fixture(autouse=True)
def clean_probe(monkeypatch):
    rows, callbacks, error = trace._ROWS, list(gc.callbacks), trace._GC_ERROR
    trace._ROWS = []
    trace._GC_ERROR = None
    monkeypatch.setenv(trace.ENV, '/unused/deep-probe.jsonl')
    yield
    trace._ROWS = rows
    trace._GC_ERROR = error
    gc.callbacks[:] = callbacks


def test_cpu_scope_has_same_thread_cpu_and_wall():
    with trace.cpu_scope('work', request_id='r'):
        sum(range(1000))
    rows = [r for r in trace._ROWS if r['name'].startswith('work.')]
    assert len(rows) == 2
    a, b = rows
    assert a['thread_id'] == b['thread_id']
    assert a['thread_cpu_ns'] <= b['thread_cpu_ns']
    assert a['mono_ns'] <= b['mono_ns']
    assert a['request_id'] == b['request_id'] == 'r'


def test_disabled_probe_no_cpu_clock_or_gc_registration(monkeypatch):
    monkeypatch.delenv(trace.ENV)
    monkeypatch.setattr(trace.time, 'thread_time_ns', lambda: pytest.fail('CPU clock'))
    before = list(gc.callbacks)
    with trace.cpu_scope('off'):
        pass
    assert gc.callbacks == before and trace._ROWS == []


def test_gc_observer_records_real_collection_without_policy_change():
    before = gc.get_threshold()
    with trace.cpu_scope('work'):
        cycle = []
        cycle.append(cycle)
        del cycle
        gc.collect(0)
    events = [r for r in trace._ROWS if r['name'].startswith('python.gc.')]
    assert [r['name'] for r in events][-2:] == ['python.gc.start', 'python.gc.stop']
    assert all('thread_id' in r and 'thread_cpu_ns' in r for r in events)
    assert before == gc.get_threshold()


def test_gc_failure_does_not_escape_callback_but_flush_reports(monkeypatch):
    monkeypatch.setattr(trace, 'MAX_ROWS', 0)
    trace._gc_observer('start', {'generation': 0})
    assert trace._GC_ERROR == 'RuntimeError'
    assert trace._GC_ACTIVE is False
    with pytest.raises(RuntimeError, match='GC observer failed'):
        trace.flush()


def test_native_wrapper_return_and_exception_preserved():
    adapter = AttachmentCommitter.__new__(AttachmentCommitter)
    adapter._implementation = SimpleNamespace(core=object())
    adapter.call_count = 0
    adapter.elapsed_seconds = 0.0
    def first_token(pending, prefix):
        return 12
    with trace.cpu_scope('stream.append_main', stream_commit_probe=True):
        assert adapter._timed(first_token, b'a', b'b') == 12
    assert adapter.call_count == 1
    events = [r for r in trace._ROWS if r['name'].startswith('committer.')]
    assert events[0]['fast_core'] is True
    assert events[-1]['thread_id'] == events[0]['thread_id']
    def broken():
        raise ValueError('original')
    with pytest.raises(ValueError, match='original'):
        adapter._timed(broken)
    assert adapter.call_count == 2


def test_converter_calls_outside_commit_do_not_emit_detail():
    adapter = AttachmentCommitter.__new__(AttachmentCommitter)
    adapter.call_count = 0
    adapter.elapsed_seconds = 0.0
    assert adapter._timed(lambda: 7) == 7
    assert trace._ROWS == []
