import importlib.util
from pathlib import Path
from types import SimpleNamespace
import json
import pytest
from mm_infer.observability import latency_trace as trace

@pytest.fixture(autouse=True)
def clean(monkeypatch):
    trace._ROWS.clear()
    monkeypatch.delenv(trace.ENV, raising=False)
    yield
    trace._ROWS.clear()


def test_disabled_probe_does_not_evaluate_identity_or_clock(monkeypatch):
    def fail(*a, **kw): raise AssertionError('disabled probe did work')
    monkeypatch.setattr(trace.time,'monotonic_ns',fail)
    @trace.boundary('work',fail)
    def work(value): return value + 1
    assert work(3)==4
    trace.mark('off')
    assert not trace._ROWS


def test_enabled_buffer_exact_identity_and_failure(tmp_path,monkeypatch):
    out=tmp_path/'trace.jsonl'
    monkeypatch.setenv(trace.ENV,str(out))
    clock=iter((10,20,30))
    monkeypatch.setattr(trace.time,'monotonic_ns',lambda: next(clock))
    @trace.boundary('work',lambda value:{'request_id':value,'step_id':7})
    def work(value): raise ValueError('original')
    with pytest.raises(ValueError,match='original'): work('r')
    assert not out.exists()
    trace.flush()
    rows=[json.loads(s) for s in out.read_text().splitlines()]
    assert [r['mono_ns'] for r in rows]==[10,20,30]
    assert [r['name'] for r in rows]==['work.start','work.error','work.end']
    assert all(r['request_id']=='r' and r['step_id']==7 for r in rows)


def test_batch_has_same_timestamp_and_concrete_keys(tmp_path,monkeypatch):
    monkeypatch.setenv(trace.ENV,str(tmp_path/'trace'))
    entries=[SimpleNamespace(request_id=rid,next_step=SimpleNamespace(step_id=5,dispatch_id=9),previous_step_id=4,previous_dispatch_id=8,finished=False) for rid in ('a','b')]
    trace.batch_mark('batch',SimpleNamespace(entries=entries,batch_id=5),at_ns=123)
    assert [r['request_id'] for r in trace._ROWS]==['a','b']
    assert all(r['mono_ns']==123 and r['previous_dispatch_id']==8 for r in trace._ROWS)


def test_bound_fails_visibly_without_dropping(tmp_path,monkeypatch):
    monkeypatch.setenv(trace.ENV,str(tmp_path/'trace'))
    monkeypatch.setattr(trace,'MAX_ROWS',1)
    trace.mark('first')
    with pytest.raises(RuntimeError,match='buffer full'):trace.mark('second')
    assert trace._ROWS[0]['name']=='first'


def test_flush_preserves_marks_appended_during_write(tmp_path,monkeypatch):
    out=tmp_path/'trace'
    monkeypatch.setenv(trace.ENV,str(out))
    original=trace.os.write
    def write(fd,data):
        trace.mark('concurrent')
        return original(fd,data)
    monkeypatch.setattr(trace.os,'write',write)
    trace.mark('original')
    trace.flush()
    assert [r['name'] for r in trace._ROWS]==['concurrent']
    assert json.loads(out.read_text())['name']=='original'


def test_flush_failure_restores_original_and_new_marks(tmp_path,monkeypatch):
    monkeypatch.setenv(trace.ENV,str(tmp_path/'trace'))
    def fail(fd,data):
        trace.mark('concurrent')
        raise OSError('write failed')
    monkeypatch.setattr(trace.os,'write',fail)
    trace.mark('original')
    with pytest.raises(OSError,match='write failed'):trace.flush()
    assert [r['name'] for r in trace._ROWS]==['original','concurrent']


def test_real_lifecycle_probe_does_not_flush_nonterminal(monkeypatch):
    from mm_infer.vllm_bridge import lifecycle_hook
    calls=[]
    monkeypatch.setattr(lifecycle_hook,'_finish_from_vllm',lambda **kw:calls.append('body'))
    monkeypatch.setattr(trace,'flush',lambda:calls.append('flush'))
    lifecycle_hook.finish_from_vllm(engine_core_outputs=SimpleNamespace(outputs=[],finished_requests=set()))
    assert calls==['body']
    lifecycle_hook.finish_from_vllm(engine_core_outputs=SimpleNamespace(outputs=[],finished_requests={'r'}))
    assert calls==['body','body','flush']


def test_auditor_overlap_and_exact_request_correlation():
    path=Path('/root/tools/latency_residual_audit.py')
    spec=importlib.util.spec_from_file_location('latency_audit',path)
    audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
    assert audit.union_ns([(0,10),(5,20),(30,40)])==30
    def row(rid,name,n,step=2,**fields):
        return dict(schema=trace.SCHEMA,request_id=rid,name=name,mono_ns=n*1000000,step_id=step,**fields)
    rows=[]
    for rid,shift in [('a',0),('b',100)]:
        rows.extend([row(rid,'main.sample',shift,step=1),row(rid,'client.rpc.submit',shift+2,previous_step_id=1),row(rid,'domain.payload.start',shift+4),row(rid,'domain.payload.end',shift+14),row(rid,'main.dispatch.end',shift+20)])
    reports=audit.decompose(rows)
    assert len(reports)==2
    assert {r['request_id'] for r in reports}=={'a','b'}
    assert all(r['residual_ms']==10 and r['payload_ms']==10 for r in reports)
    names=[('main.sample',0),('main.dispatch.enter',1),('client.rpc.submit',2),
           ('server.handler.enter',3),('server.decode.end',4),('server.runtime.start',5),
           ('domain.commit.start',5),('domain.commit.end',7),('domain.payload.start',8),
           ('domain.payload.end',18),('server.runtime.end',19),('server.response.ready',20),
           ('client.rpc.return',21),('client.decode.end',22),('main.dispatch.end',23)]
    full=[row('x',name,t,step=1 if name=='main.sample' else 2,previous_step_id=1) for name,t in names]
    # Two simultaneous roles are insets, never added to the scalar partition.
    for role in ('base','domain'):
        full.extend([row('x','worker.kv_commit.start',5,role=role,determination=1),
                     row('x','worker.kv_commit.end',7,role=role,determination=1)])
    result=audit.decompose(full)[0]
    assert result['residual_ms']==13
    assert result['server_runtime_excluding_payload']==4
    assert result['canonical_commit_inclusive']==2
    assert result['partition_unattributed_ms']==0
    assert len(result['worker_commits'])==2
