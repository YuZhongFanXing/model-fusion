import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from mm_infer.execution.cancellation import (
    marker_path, request_cancel, is_cancelled, acknowledge_cleanup, cleanup_acknowledged,
    prepare_batch, forget_acknowledged,
)


class NativeCancellationTest(unittest.TestCase):
    def test_batch_needs_each_distinct_physical_child(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'MM_INFER_CANCEL_DIR': directory}):
            group = 'mm-domain-' + 'b' * 32 + '-batch3'
            prepare_batch(group)
            child = 'cmpl-' + group
            acknowledge_cleanup(child + '-2-0123abcd')  # Finished normally before cancel.
            request_cancel(group)
            acknowledge_cleanup(child + '-0-0123abcd')
            acknowledge_cleanup(child + '-0-0123abcd')
            acknowledge_cleanup(group)
            self.assertFalse(cleanup_acknowledged(group))
            acknowledge_cleanup(child + '-1-0123abcd')
            self.assertTrue(cleanup_acknowledged(group))
            forget_acknowledged(group)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_protocol_id_variants_share_one_marker_and_others_are_isolated(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'MM_INFER_CANCEL_DIR': directory}):
            key = 'mm-domain-' + 'a' * 32
            chat = 'chatcmpl-' + key + '-1234abcd'
            response = 'resp-' + key + '_0-5678abcd'
            request_cancel(key)
            self.assertTrue(is_cancelled(chat))
            self.assertTrue(is_cancelled(response))
            self.assertFalse(is_cancelled('chatcmpl-mm-domain-' + 'b' * 32))
            self.assertFalse(cleanup_acknowledged(chat))
            acknowledge_cleanup(response)
            self.assertTrue(cleanup_acknowledged(key))
            self.assertEqual(marker_path(chat), Path(directory) / key)
            self.assertIsNone(marker_path('../../arbitrary-client-id'))

    def test_cancelled_prefetch_is_joined_before_worker_abort(self):
        from concurrent.futures import Future
        from mm_infer.execution.cancellation import InferenceCancelled
        from mm_infer.llama_cpp.native_backend import NativePhase23Backend
        backend = object.__new__(NativePhase23Backend)
        future = Future()
        future.set_exception(InferenceCancelled('cancelled'))
        backend._main_prefetch_futures = {'r': future}
        backend._main_prefetch_prefixes = {'r': (1,)}
        backend._main_prefetch_started = {}
        backend.main = Mock()
        backend.abort('r')
        backend.main.abort.assert_called_once_with('r')
        self.assertFalse(backend._main_prefetch_futures)
        self.assertFalse(backend._main_prefetch_prefixes)
