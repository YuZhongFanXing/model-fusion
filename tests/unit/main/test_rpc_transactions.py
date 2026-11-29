from concurrent.futures import Future
import threading

import pytest

from mm_infer.main.async_diff import AsyncDiffKey, VersionedAsyncRuntime
from mm_infer.main.rpc_operation import RpcOperation, run_synchronously


class Client:
    def __init__(self):
        self.calls = []
        self.future = Future()

    def advance_batch_future(self, request):
        self.calls.append(request)
        return self.future

    def advance_batch(self, request):
        self.calls.append(request)
        return 7


def test_submit_starts_rpc_without_waiting_then_drain_finishes_on_caller_thread():
    runtime = VersionedAsyncRuntime()
    client = Client()
    key = AsyncDiffKey('r', 1, 1)
    runtime.store.reserve(key, is_generate_step=False)
    threads = []

    def transaction():
        value = yield RpcOperation(client, 'advance_batch', 'batch')
        assert value == 7
        threads.append(threading.get_ident())
        runtime.store.publish_complete(key)

    completion = runtime.submit(transaction, request_ids=['r'])
    assert client.calls == ['batch']
    assert not completion.done()
    client.future.set_result(7)
    runtime.store.bound(step_id=1, dispatch_id=1).wait_for_completion('r', 1)
    assert completion.done()
    assert threads == [threading.get_ident()]
    assert runtime._transactions == []


def test_transaction_preserves_retry_and_synchronous_entry_point():
    client = Client()
    def transaction():
        try:
            return (yield RpcOperation(client, 'advance_batch', 1))
        except ConnectionError:
            return (yield RpcOperation(client, 'advance_batch', 2))
    assert run_synchronously(transaction()) == 7
    client.calls.clear()
    runtime = VersionedAsyncRuntime()
    completion = runtime.submit(transaction, request_ids=['r'])
    client.future.set_exception(ConnectionError('retry'))
    retry = Future()
    retry.set_result(11)
    client.future = retry
    runtime.drain_request('r', 1)
    assert completion.result() == 11
    assert client.calls == [1, 2]


def test_failed_rpc_is_not_hidden_in_discarded_future():
    client = Client()
    runtime = VersionedAsyncRuntime()
    def transaction():
        yield RpcOperation(client, 'advance_batch', 1)
    runtime.submit(transaction, request_ids=['r'])
    client.future.set_exception(RuntimeError('failure'))
    with pytest.raises(RuntimeError, match='failure'):
        runtime.drain_request('r', 1)
    assert runtime._transactions == []


def test_unrelated_request_does_not_drain_pending_rpc():
    client = Client()
    runtime = VersionedAsyncRuntime()
    def transaction():
        yield RpcOperation(client, 'advance_batch', 1)
    completion = runtime.submit(transaction, request_ids=['r'])
    runtime.drain_request('other', 1)
    assert not completion.done()
    runtime.shutdown()
    assert client.future.cancelled()


def test_plain_function_is_rejected_before_executing_it():
    runtime = VersionedAsyncRuntime()
    calls = []
    with pytest.raises(TypeError, match='RPC transaction'):
        runtime.submit(lambda: calls.append('blocking'))
    assert calls == []


def test_request_cleanup_cancels_only_unshared_transactions():
    runtime = VersionedAsyncRuntime()
    client = Client()
    def transaction():
        yield RpcOperation(client, 'advance_batch', 1)
    completion = runtime.submit(transaction, request_ids=['a', 'b'])
    runtime.cleanup_request('a')
    assert not client.future.cancelled()
    runtime.cleanup_request('b')
    assert client.future.cancelled()
    assert completion.cancelled()
    assert runtime._transactions == []
