"""Actual readiness primitives, without model processes or timer-based ordering."""
import multiprocessing as mp
import socket
from types import SimpleNamespace

import pytest

from mm_infer.domain.worker_process import receive_worker_frames
from mm_infer.protocol.native_gate import recv_frame, send_frame


@pytest.fixture
def roles():
    workers = {}
    senders = {}
    endpoints = []
    for role in ('base', 'domain'):
        reader, writer = mp.Pipe(duplex=False)
        parent_gate, child_gate = socket.socketpair()
        endpoints.extend((reader, writer, parent_gate, child_gate))
        workers[role] = SimpleNamespace(
            connection=reader, gate_connection=parent_gate,
            complete=reader.recv,
            receive_capture=lambda endpoint=parent_gate: recv_frame(endpoint))
        senders[role] = (writer, child_gate)
    try:
        yield workers, senders
    finally:
        for endpoint in endpoints:
            endpoint.close()


@pytest.mark.parametrize('first', ['base', 'domain'])
@pytest.mark.parametrize('captures', [False, True])
def test_either_role_is_consumed_before_other_becomes_ready(roles, first, captures):
    workers, senders = roles
    second = 'domain' if first == 'base' else 'base'
    observed = []
    def deliver(role):
        response = {'type': 'capture' if captures else 'result', 'role': role}
        control, gate = senders[role]
        if captures:
            send_frame(gate, response)
        else:
            control.send(response)
    deliver(first)
    def on_ready(role):
        observed.append(role)
        # The other role cannot become ready until the first was consumed.
        if len(observed) == 1:
            assert role == first
            deliver(second)
    result = receive_worker_frames(workers, captures=captures, on_ready=on_ready)
    assert observed == [first, second]
    assert {role: response['role'] for role, response in result.items()} == {
        'base': 'base', 'domain': 'domain'}


@pytest.mark.parametrize('failed_role', ['base', 'domain'])
def test_control_failure_interrupts_capture_wait_without_other_role(roles, failed_role):
    workers, senders = roles
    failure = RuntimeError('native worker failed before capture')
    def complete():
        assert workers[failed_role].connection.recv() == {'type': 'error'}
        raise failure
    workers[failed_role].complete = complete
    senders[failed_role][0].send({'type': 'error'})
    with pytest.raises(RuntimeError) as caught:
        receive_worker_frames(workers, captures=True)
    assert caught.value is failure
