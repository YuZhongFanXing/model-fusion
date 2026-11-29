"""CPU-only tests of the production gate and parent transport over real sockets."""
from __future__ import annotations

import multiprocessing as mp
import socket
import threading

import pytest
import torch

from mm_infer.domain.worker_process import DualVllmWorker
from mm_infer.vllm_bridge.resident_logits_hook import DirectExternalGate


def _gate_child(control, endpoint):
    gate = DirectExternalGate(endpoint)
    # Warm-up cannot read an arm; the existing vLLM sampler result is unchanged.
    warm = gate.wait_resolution(torch.tensor([[99], [98]]))
    control.send(("warm", warm.tolist()))
    for _ in range(2):
        command = control.recv()
        assert command["operation"] == "target_step"
        gate.step_enabled = True
        gate.capture(row_keys=(("second", 0), ("first", 0)),
                     logits=torch.tensor([[1., 2., 3.], [3., 2., 1.]]))
        tokens = gate.wait_resolution(torch.tensor([[0], [0]]))
        control.send({"type": "result", "has_logits": True,
                      "generation": gate.generation, "tokens": tokens.tolist()})
    control.close()
    endpoint.close()


def test_spawned_gate_reordered_batch_and_next_generation():
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    hub, engine = socket.socketpair()
    process = context.Process(target=_gate_child, args=(child, engine))
    process.start()
    child.close()
    engine.close()
    worker = DualVllmWorker("base", process, parent, hub, threading.Lock(), 3, process.pid)
    try:
        assert parent.poll(20), "warm gate blocked awaiting a hub frame"
        assert parent.recv() == ("warm", [[99], [98]])
        for expected_generation in (1, 2):
            generation = worker.start_gate(
                {"operation": "target_step"}, request_ids=["first", "second"], top_k=2)
            assert generation == expected_generation
            assert parent.poll(0) is False
            hub.settimeout(20)
            capture = worker.receive_capture()
            assert capture["generation"] == generation
            worker.gate_send({"type": "resolve", "generation": generation,
                              "tokens_by_request": {"first": [1]}})
            worker.gate_send({"type": "resolve", "generation": generation,
                              "tokens_by_request": {"second": [2]}})
            assert parent.poll(20), "resolved engine did not acknowledge its step"
            assert worker.complete()["tokens"] == [[2], [1]]
        process.join(20)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
        parent.close()
        hub.close()


def test_closed_partial_header_is_reported():
    hub, engine = socket.socketpair()
    worker = DualVllmWorker("base", None, None, hub, threading.Lock(), 3, 0)
    try:
        engine.sendall(b"\x00\x00")
        engine.close()
        with pytest.raises(ConnectionError, match="mid-header"):
            worker.gate_recv()
    finally:
        hub.close()


def test_oversized_frame_rejected_before_body_read():
    hub, engine = socket.socketpair()
    worker = DualVllmWorker("base", None, None, hub, threading.Lock(), 3, 0)
    try:
        engine.sendall(b"\xff\xff\xff\xff")
        with pytest.raises(ValueError, match="frame length"):
            worker.gate_recv()
    finally:
        hub.close()
        engine.close()


def test_frame_rejects_non_object_payload():
    from mm_infer.protocol.native_gate import recv_frame
    hub, engine = socket.socketpair()
    try:
        engine.sendall(b"\x00\x00\x00\x02[]")
        with pytest.raises(ValueError, match="object"):
            recv_frame(hub)
    finally:
        hub.close()
        engine.close()


@pytest.mark.parametrize("request_ids", [[], ["*"], ["same", "same"], [""], [1]])
def test_gate_requires_concrete_unique_request_ids(request_ids):
    from mm_infer.protocol.native_gate import concrete_request_ids
    with pytest.raises(ValueError):
        concrete_request_ids(request_ids)


def test_gate_rejects_requested_root_without_physical_row():
    from mm_infer.protocol.native_gate import send_frame
    hub, engine = socket.socketpair()
    try:
        gate = DirectExternalGate(engine)
        gate.step_enabled = True
        send_frame(hub, {'type': 'arm', 'generation': 1, 'request_ids': ['r'],
                         'positions_by_request': {'r': [0]}, 'top_k': 2})
        with pytest.raises(RuntimeError, match='missing requested positions'):
            gate.capture(row_keys=[('r', 1)], logits=torch.tensor([[1., 2., 3.]]))
    finally:
        hub.close()
        engine.close()


def test_gate_emits_capture_and_resolution_wall_spans(monkeypatch):
    from mm_infer.protocol.native_gate import send_frame, recv_frame
    from mm_infer.vllm_bridge import resident_logits_hook as hook
    spans = []
    monkeypatch.setattr(hook, 'speed_span', lambda *args: spans.append(args))
    hub, engine = socket.socketpair()
    try:
        gate = DirectExternalGate(engine)
        gate.step_enabled = True
        send_frame(hub, {'type': 'arm', 'generation': 1, 'request_ids': ['r'], 'top_k': 2})
        gate.capture(row_keys=[('r', 0)], logits=torch.tensor([[1., 2., 3.]]))
        assert recv_frame(hub)['type'] == 'capture'
        send_frame(hub, {'type': 'resolve', 'generation': 1, 'tokens_by_request': {'r': []}})
        gate.wait_resolution(torch.tensor([[0]]))
        assert [span[:2] for span in spans] == [
            ('r', 'gate_capture_transfer_wall'), ('r', 'gate_resolution_wall')]
        assert all(span[2] >= 0 for span in spans)
    finally:
        hub.close()
        engine.close()
