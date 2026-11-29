"""Execute the production worker loop against a CPU scheduler double."""
from dataclasses import asdict
import socket
import sys
from types import SimpleNamespace

import pytest

from mm_infer.domain import dual_vllm_worker as module
from mm_infer.domain.worker_process import WorkerConfig


class Scheduler:
    def __init__(self):
        self.requests = {}
        self.targets = {}

    def set_request_target(self, rid, maximum, eligible, epoch, proposal=None):
        self.targets[rid] = (maximum, eligible, epoch)

    def get_request_target_progress(self, rid):
        maximum, eligible, epoch = self.targets[rid]
        return dict(num_computed_tokens=self.requests[rid].num_computed_tokens,
                    max_computed_tokens=maximum, eligible=eligible, progress_epoch=0,
                    target_epoch=epoch)


class Control:
    def __init__(self, commands):
        self.commands = iter(commands)
        self.responses = []

    def recv(self):
        return next(self.commands)

    def send(self, message):
        self.responses.append(message)

    def close(self):
        pass


def target(rid, maximum, *, phase='warm', generation=None):
    result = {'operation': 'target_step', 'request_ids': [rid], 'targets': [{
        'request_id': rid, 'phase': phase, 'max_computed_tokens': maximum,
        'proposal_token_ids': [] if phase == 'warm' else [7, 8, 9, 10],
    }]}
    if generation is not None:
        result['generation'] = generation
    return result


def setup_worker(monkeypatch, commands, *, drift=False):
    monkeypatch.setattr(module, '_configure_worker_environment', lambda config: None)
    monkeypatch.setenv('MM_INFER_PHASE1_PERFORMANCE', '0')
    monkeypatch.setenv('MM_INFER_PHASE1_EXTERNAL_GATE_FD', '')
    scheduler = Scheduler()
    forwards = []
    gates = []
    from mm_infer.vllm_bridge.tree_work_accounting import (
        capture_work_snapshot, prepare_work_phase, record_executed_forward)
    runner = SimpleNamespace(speculative_config=SimpleNamespace(method="external_tree"))
    def prepare(fn, args=()):
        gates.append(args)
        enabled, metadata = args
        prepare_work_phase(runner, metadata.get("work_phase_by_request", {}))
    executor = type("UniProcExecutor", (), {})()
    executor.collective_rpc = prepare
    executor.driver_worker = SimpleNamespace(worker=SimpleNamespace(model_runner=runner))
    core = SimpleNamespace(scheduler=scheduler, model_executor=executor)
    client = type('InprocClient', (), {'shutdown': lambda self: None})()
    client.engine_core = core

    class Engine:
        engine_core = client
        vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(async_scheduling=False))

        def add_request(self, rid, prompt, params):
            scheduler.requests[rid] = SimpleNamespace(num_computed_tokens=0, num_tokens=len(prompt["prompt_token_ids"]), prefill_stats=None)

        def step(self):
            computed_before = {rid: req.num_computed_tokens
                               for rid, req in scheduler.requests.items()}
            selected = []
            for rid, (maximum, eligible, _) in scheduler.targets.items():
                request = scheduler.requests[rid]
                if eligible and request.num_computed_tokens < maximum:
                    selected.append(rid)
                    request.num_computed_tokens = maximum
            forwards.append(tuple(selected))
            if selected:
                slots = {rid: scheduler.targets[rid][0] - computed_before[rid]
                         for rid in selected}
                record_executed_forward(SimpleNamespace(num_scheduled_tokens=slots), runner)
            if drift and len(forwards) == 1:
                scheduler.requests['a'].num_computed_tokens += 1
            return []

        def abort_request(self, ids):
            for rid in ids:
                scheduler.requests.pop(rid)

    engine = Engine()
    llm = SimpleNamespace(llm_engine=engine, get_tokenizer=lambda: range(100))
    monkeypatch.setitem(sys.modules, 'vllm.forward_context', SimpleNamespace(
        get_forward_context=lambda: SimpleNamespace(
            cudagraph_runtime_mode=SimpleNamespace(name='NONE'))))
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(
        LLM=lambda **kwargs: llm, SamplingParams=lambda **kwargs: kwargs))
    config = WorkerConfig(name='base', model='unused', device_selector='0',
        max_model_len=64, max_num_seqs=2, max_num_batched_tokens=64,
        gpu_memory_utilization=.3, tensor_parallel_size=1, max_logprobs=1,
        enable_prefix_caching=False, enforce_eager=True, project_root='/unused',
        speculative_enabled=True, speculative_method='external_tree',
        num_speculative_tokens=4, speculative_token_tree='[(0,), (1,), (0,0), (1,0)]')
    control = Control(commands)
    left, right = socket.socketpair()
    return control, left, right, config, scheduler, forwards, gates


def test_warm_commands_only_forward_their_own_requests(monkeypatch):
    commands = [
        {'operation': 'open_request', 'request_id': 'a', 'prompt_token_ids': [1,2,3,4]},
        target('a', 3),
        {'operation': 'open_request', 'request_id': 'b', 'prompt_token_ids': [5,6,7,8]},
        target('b', 3),
        {'operation': 'close'},
    ]
    control, left, right, config, scheduler, forwards, gates = setup_worker(monkeypatch, commands)
    try:
        module._worker_main(control, left, asdict(config))
    finally:
        left.close()
        right.close()
    assert forwards == [('a',), ('b',)]
    warm_results = [r for r in control.responses if r.get('has_logits') is False]
    assert len(warm_results) == 2
    assert all(not next(iter(r['progress_by_request'].values()))['eligible'] for r in warm_results)
    assert control.responses[-1]['type'] == 'closed'


def test_lost_tree_frontier_raises_before_any_catchup_forward(monkeypatch):
    commands = [
        {'operation': 'open_request', 'request_id': 'a', 'prompt_token_ids': [1,2,3,4]},
        target('a', 3),
        target('a', 8, phase='boundary_logits', generation=1),
    ]
    control, left, right, config, scheduler, forwards, gates = setup_worker(monkeypatch, commands, drift=True)
    try:
        with pytest.raises(RuntimeError, match='canonical frontier mismatch'):
            module._worker_main(control, left, asdict(config))
    finally:
        left.close()
        right.close()
    assert forwards == [('a',)]
    assert control.responses[-1]['type'] == 'error'


def test_native_elapsed_snapshot_is_not_labeled_gpu_compute(monkeypatch):
    commands = [
        {'operation': 'open_request', 'request_id': 'a', 'prompt_token_ids': [1, 2, 3, 4]},
        target('a', 3),
        {'operation': 'performance_snapshot'},
        {'operation': 'performance_snapshot'},
        {'operation': 'close'},
    ]
    control, left, right, config, scheduler, forwards, gates = setup_worker(monkeypatch, commands)
    synchronized = []
    class Event:
        def synchronize(self):
            synchronized.append(True)
        def elapsed_time(self, other):
            return 93.0
    monkeypatch.setattr(module, '_run_engine_step', lambda engine: (engine.step(), Event(), Event()))
    spans = []
    monkeypatch.setattr(module, 'speed_span', lambda *args: spans.append(args))
    try:
        module._worker_main(control, left, asdict(config))
    finally:
        left.close()
        right.close()
    snapshots = [r for r in control.responses if 'native_step_elapsed_samples' in r]
    assert len(snapshots) == 2
    assert snapshots[0]['native_step_elapsed_samples'] == [{
        'request_ids': ['a'], 'phase': 'warm', 'duration_ms': 93.0,
        'scope': 'native_step_including_gate_wait'}]
    assert snapshots[1]['native_step_elapsed_samples'] == []
    assert not any('gpu_forward_samples' in r for r in control.responses)
    assert synchronized == [True]
    assert spans[0][0:2] == ('a', 'base_native_warm_wall')
    assert spans[0][2] >= 0
