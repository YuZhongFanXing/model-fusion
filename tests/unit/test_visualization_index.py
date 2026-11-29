from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mm_infer.observability.request_index import RequestIndex, observe_stream


class VisualizationIndexTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'trace.jsonl'
        self.index = RequestIndex(self.path)
        self.handle = self.index.register('client', 'domain')
        self.index.bind_response(self.handle, 'response')

    def append(self, event, **fields):
        with self.path.open('a') as stream:
            stream.write(json.dumps(dict(event=event, request_id='engine-random', **fields))+'\n')

    def link(self):
        self.append('request_identity', response_id='response', main_prompt_token_count=9000)

    def test_exact_mapping_no_prefix_matching_and_private_fields_filtered(self):
        self.append('request_identity', response_id='response-other', main_prompt_token_count=1)
        self.assertEqual(self.index.snapshot(self.handle)['telemetry_status'], 'unlinked')
        self.assertIsNone(self.index.snapshot(self.handle)['summary']['rollover_count'])
        self.link()
        self.append('prompt_view_built', view_id='v0', source_token_count=9000,
                    domain_token_count=7000, kept_spans=[dict(start=0, end=1000, token_ids=[999])],
                    token_ids=[999], prompt='private')
        snap = self.index.snapshot(self.handle)
        self.assertEqual(snap['request_ids']['traces'], ['engine-random'])
        self.assertEqual(snap['summary']['main_prompt_tokens'], 9000)
        self.assertNotIn('999', json.dumps(self.index.events(self.handle, None)))
        self.assertNotIn('private', json.dumps(snap))

    def test_partial_line_and_duplicate_commit_and_late_terminal(self):
        self.link()
        self.append('canonical_commit', step_id=1, dispatch_id=1, canonical_index=0,
                    canonical_end_index=3, final_token_count=3)
        self.append('canonical_commit', step_id=1, dispatch_id=1, canonical_index=0,
                    canonical_end_index=3, final_token_count=3)
        snap = self.index.snapshot(self.handle)
        self.assertEqual(len(snap['commits']), 1)
        self.assertFalse(snap['summary']['output_verified'])
        with self.path.open('ab') as f:
            f.write(b'{"event":"lifecycle_finish","request_id":"engine-random"}')
        self.assertEqual(self.index.snapshot(self.handle)['telemetry_status'], 'partial')
        with self.path.open('ab') as f:
            f.write(b'\n')
        snap = self.index.snapshot(self.handle)
        self.assertTrue(snap['summary']['output_verified'])
        self.assertEqual(snap['summary']['canonical_output_tokens'], 3)

    def test_rollover_descriptor_survives_ring_eviction_and_cursor_resync(self):
        self.index.max_events = 3
        self.link()
        self.append('prompt_view_built', view_id='v0', canonical_start_index=0)
        cursor = self.index.snapshot(self.handle)['cursor']
        for i in range(6):
            self.append('canonical_commit', step_id=i, dispatch_id=i, canonical_index=i,
                        canonical_end_index=i+1, final_token_count=1)
        snap = self.index.snapshot(self.handle)
        self.assertEqual(len(snap['views']), 1)
        self.assertGreater(snap['dropped_count'], 0)
        self.assertFalse(snap['summary']['output_verified'])
        self.assertTrue(self.index.events(self.handle, cursor)['resync'])

    def test_rotation_truncation_and_old_cursor(self):
        self.link()
        cursor = self.index.snapshot(self.handle)['cursor']
        self.path.rename(self.path.with_suffix('.old'))
        self.append('canonical_commit', canonical_index=0, canonical_end_index=1, final_token_count=1)
        self.assertTrue(self.index.events(self.handle, cursor)['resync'])
        cursor = self.index.snapshot(self.handle)['cursor']
        self.path.write_text('{}\n')
        self.assertTrue(self.index.events(self.handle, cursor)['resync'])

    def test_four_interleaved_requests(self):
        handles = []
        for i in range(4):
            handle = self.index.register('client'+str(i), 'domain')
            self.index.bind_response(handle, 'response'+str(i))
            handles.append(handle)
        for i in (2, 0, 3, 1):
            with self.path.open('a') as f:
                f.write(json.dumps(dict(event='request_identity', request_id='engine'+str(i),
                    response_id='response'+str(i), main_prompt_token_count=i))+'\n')
        for i, handle in enumerate(handles):
            self.assertEqual(self.index.snapshot(handle)['summary']['main_prompt_tokens'], i)

    def test_expired_unknown_and_malformed_trace(self):
        self.link()
        with self.path.open('a') as f:
            f.write('not-json\n')
        self.assertEqual(self.index.snapshot(self.handle)['read_status'], 'partial')
        self.index.handles[self.handle]['created'] -= 4000
        with self.assertRaises(KeyError):
            self.index.snapshot(self.handle)
        self.assertLessEqual(len(self.index.records), self.index.max_requests)

    def test_fallback_is_not_mislabeled_as_collaboration(self):
        self.link()
        self.append('prompt_view_build_decision', decision='main_only_fallback', error_code='TooLong')
        self.append('lifecycle_open', accepted=True)
        self.assertEqual(self.index.snapshot(self.handle)['route'], 'main_only_fallback')
        self.append('prompt_view_build_decision', decision='error', error_code='TooLong')
        self.assertEqual(self.index.snapshot(self.handle)['route'], 'rejected')

    def test_bounded_handles_and_records(self):
        self.index.max_requests = 2
        for i in range(5):
            self.index.register(str(i), 'unknown')
            self.index.ingest(dict(event='request_identity', request_id=str(i), response_id=str(i)))
        self.assertEqual(len(self.index.handles), 2)
        self.assertEqual(len(self.index.records), 2)

    def test_paginated_events_no_loss(self):
        self.link()
        for i in range(7):
            self.append('canonical_commit', step_id=i, canonical_index=i, canonical_end_index=i+1, final_token_count=1)
        first = self.index.events(self.handle, None, 3)
        second = self.index.events(self.handle, first['next_cursor'], 3)
        third = self.index.events(self.handle, second['next_cursor'], 3)
        self.assertEqual(len(first['events']+second['events']+third['events']), 8)
        self.assertFalse(self.index.events(self.handle, third['next_cursor'])['events'])


class ObservationStreamTest(unittest.IsolatedAsyncioTestCase):
    async def test_split_utf8_error_and_cancel_preserve_bytes(self):
        index = RequestIndex('/missing')
        handle = index.register('client', 'domain')
        payload = ('data: '+json.dumps(dict(id='response', content='中文'), ensure_ascii=False)+'\n\ndata: [DONE]\n\n').encode()
        async def chunks():
            for i in range(0, len(payload), 3):
                yield payload[i:i+3]
        output = b''.join([x async for x in observe_stream(chunks(), index, handle)])
        self.assertEqual(output, payload)
        self.assertEqual(index.handles[handle]['response_ids'], ['response'])
        self.assertEqual(index.handles[handle]['status'], 'finished')
        async def failing():
            yield b'data: {"error":{"message":"failed"}}\n\ndata: [DONE]\n\n'
        _ = [x async for x in observe_stream(failing(), index, handle)]
        self.assertEqual(index.handles[handle]['status'], 'error')
        closed = []
        async def pending():
            try:
                yield b'data: {}\n\n'
                yield b'next'
            finally:
                closed.append(True)
        tapped = observe_stream(pending(), index, handle)
        await anext(tapped)
        await tapped.aclose()
        self.assertTrue(closed)
        self.assertEqual(index.handles[handle]['status'], 'aborted')
