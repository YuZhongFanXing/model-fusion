"""Caller-thread error contracts; no Main speculative execution."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mm_infer.main.async_diff import AsyncDiffKey, VersionedAsyncRuntime
from mm_infer.vllm_bridge import dispatch_hook, fusion_hook, lifecycle_hook


@pytest.mark.parametrize('publish_first', [False, True])
def test_batch_exception_preserves_original_traceback(monkeypatch, publish_first):
    runtime = VersionedAsyncRuntime()
    session = SimpleNamespace(domain_client=object(), domain_id='domain')
    jobs = [(session, Mock(), rid, 1, 1, 1, False, ()) for rid in ('a', 'b')]
    for rid in ('a', 'b'):
        runtime.store.reserve(AsyncDiffKey(rid, 1, 1), is_generate_step=False)
    failure = RuntimeError('native dispatch exploded')
    def transaction(items):
        if False:
            yield
        if not publish_first:
            raise failure
        return {'a': SimpleNamespace(error_code=None, sparse_diff=None),
                'b': SimpleNamespace(error_code=None, sparse_diff=None)}
    # Raise on the second publication to exercise a failure after the first
    # entry is already settled; cleanup must not overwrite that settled entry.
    publish = runtime.store.publish_complete
    def publish_complete(key):
        if key.request_id == 'b':
            raise failure
        return publish(key)
    monkeypatch.setattr(runtime.store, 'publish_complete', publish_complete)
    monkeypatch.setattr(dispatch_hook, 'versioned_async_runtime', lambda: runtime)
    monkeypatch.setattr(dispatch_hook, 'advance_domain_batch_transaction', transaction)
    cleanup = Mock()
    monkeypatch.setattr(dispatch_hook, '_abort_request_after_async_error', cleanup)
    monkeypatch.setattr(dispatch_hook, '_discard_worker_proposal', Mock())
    with pytest.raises(RuntimeError) as caught:
        runtime.submit(dispatch_hook._versioned_async_run_batch, jobs, {},
                       request_ids=['a', 'b'])
    assert caught.value is failure
    assert cleanup.call_count == 2
    assert runtime._transactions == []
    if publish_first:
        assert runtime.store._state(AsyncDiffKey('a', 1, 1)).completed


def test_legacy_step_exception_is_not_swallowed(monkeypatch):
    failure = RuntimeError('legacy step failed')
    session = SimpleNamespace(run_step=Mock(side_effect=failure))
    cleanup = Mock()
    monkeypatch.setattr(dispatch_hook, '_abort_request_after_async_error', cleanup)
    with pytest.raises(RuntimeError) as caught:
        dispatch_hook._async_run_step(session, Mock(), 'r', 1, 1, 1, False, ())
    assert caught.value is failure
    cleanup.assert_called_once()


@pytest.mark.parametrize('boundary', ['precommit', 'pending', 'result'])
def test_terminal_commit_failure_reaches_native_caller(monkeypatch, boundary):
    failure = RuntimeError('terminal KV commit failed')
    session = SimpleNamespace(finish_without_commit=Mock(return_value=SimpleNamespace(
        error_code='CommitFailed', error_message='terminal KV commit failed')))
    manager = SimpleNamespace(session_for=lambda rid: session, finish_request=Mock())
    monkeypatch.setattr(lifecycle_hook, 'current_main_request_lifecycle_manager', lambda: manager)
    monkeypatch.setattr(lifecycle_hook, '_control_plane_client_from_env', lambda: None)
    monkeypatch.setattr(dispatch_hook, 'take_terminal_commit', lambda rid: None)
    monkeypatch.setattr(dispatch_hook, 'take_precommitted_terminal',
                        Mock(side_effect=failure) if boundary == 'precommit' else lambda rid: None)
    monkeypatch.setattr(dispatch_hook, 'wait_for_pending_dispatch',
                        Mock(side_effect=failure) if boundary == 'pending' else lambda rid: None)
    abort = Mock()
    monkeypatch.setattr(lifecycle_hook, 'abort_from_vllm', abort)
    with pytest.raises(RuntimeError, match='terminal KV commit failed') as caught:
        lifecycle_hook.finish_from_vllm(engine_core_outputs=SimpleNamespace(
            finished_requests={'r'}, outputs=[]))
    if boundary != 'result':
        assert caught.value is failure
    abort.assert_called_once()
    manager.finish_request.assert_not_called()


def test_debug_sleep_fails_explicitly_instead_of_stalling_protocol(monkeypatch):
    monkeypatch.setenv('MM_INFER_PHASE1_ASYNC_DISPATCH', '1')
    monkeypatch.setenv('MM_INFER_PHASE1_DEBUG_SLEEP_BEFORE_DIFF_MS', '1000')
    with pytest.raises(RuntimeError, match='debug sleeps'):
        fusion_hook._debug_assert_async_diff(contexts=[SimpleNamespace(request_id='r')],
                                            async_provider=Mock(), step_id=1, dispatch_id=1)
