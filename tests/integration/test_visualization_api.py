from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from mm_infer.api.gateway import GatewaySettings, create_app
from mm_infer.observability.request_index import RequestIndex
from tests.unit.api.test_gateway_proxy import SNAPSHOT


class VisualizationApiTest(unittest.TestCase):
    def test_stream_header_exact_identity_snapshot_and_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'trace.jsonl'
            app = create_app(GatewaySettings(main_trace_path=str(path)))
            async def backend(**kwargs):
                async def chunks():
                    yield b'data: {"id":"real-response","choices":[]}\n\n'
                    path.write_text('\n'.join(json.dumps(e) for e in [
                        dict(event='request_identity', request_id='random-engine-id', response_id='real-response', main_prompt_token_count=18),
                        dict(event='canonical_commit', request_id='random-engine-id', canonical_index=0, canonical_end_index=2, final_token_count=2),
                        dict(event='lifecycle_finish', request_id='random-engine-id')])+'\n')
                    yield b'data: [DONE]\n\n'
                return 200, chunks(), {'Content-Type': 'text/event-stream'}
            with TestClient(app) as client, patch('mm_infer.api.gateway._snapshot_for_openai_proxy', return_value=SNAPSHOT), patch('mm_infer.api.gateway.proxy_stream_request_async', side_effect=backend):
                response = client.post('/v1/chat/completions', json=dict(model='domain-model', stream=True, messages=[]))
                self.assertEqual(response.status_code, 200)
                handle = response.headers['X-MM-Infer-Observation']
                snap = client.get('/mm-infer/v1/observability/requests/'+handle).json()
                self.assertEqual(snap['request_ids']['traces'], ['random-engine-id'])
                self.assertEqual(snap['summary']['canonical_output_tokens'], 2)
                self.assertEqual(snap['generation_status'], 'finished')
                self.assertEqual(client.get('/mm-infer/v1/observability/requests/random-engine-id').status_code, 404)
                page = client.get('/mm-infer/v1/observability/requests/'+handle+'/events').json()
                self.assertEqual(len(page['events']), 3)
                self.assertEqual(client.get('/mm-infer/v1/observability/requests/'+handle+'/events?limit=501').status_code, 422)

    def test_real_subquery_runtime_emits_descriptors_and_final_counts(self):
        from tests.integration.test_phase2_context_runtime import Phase2ContextRuntimeTest
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'trace.jsonl'
            with patch.dict('os.environ', {'MM_INFER_PHASE1_TRACE_PATH':str(path), 'MM_INFER_PHASE1_TRACE_DETAIL':'summary'}):
                Phase2ContextRuntimeTest().test_three_rollovers_preserve_one_request_wide_canonical_ledger()
            events = [json.loads(line) for line in path.read_text().splitlines()]
            views = [e for e in events if e['event'] == 'prompt_view_built']
            commits = [e for e in events if e['event'] == 'canonical_commit']
            self.assertEqual([v['canonical_start_index'] for v in views], [2,4,6])
            self.assertTrue(all('kept_spans' in v and 'prompt_budget' in v for v in views))
            self.assertEqual(sum(e['final_token_count'] for e in commits), 8)
            self.assertEqual([e['canonical_index'] for e in commits], list(range(8)))
            self.assertFalse(any('token_ids' in e for e in commits))

    def test_telemetry_write_failure_does_not_break_canonical_commit(self):
        from tests.integration.test_phase2_context_runtime import Phase2ContextRuntimeTest
        with patch('mm_infer.observability.visualization_events.write_trace_event', side_effect=OSError('disk full')):
            Phase2ContextRuntimeTest().test_multi_token_commit_advances_main_and_domain_once()

    def test_lifecycle_records_external_identity_without_id_guessing(self):
        from types import SimpleNamespace
        from mm_infer.vllm_bridge.lifecycle_hook import open_from_vllm
        with patch('mm_infer.vllm_bridge.lifecycle_hook.should_route_to_domain', return_value=False), patch('mm_infer.observability.visualization_events.emit_observation') as emit:
            open_from_vllm(request=SimpleNamespace(request_id='engine-random', external_req_id='openai-response', prompt_token_ids=[1,2]), vllm_config=None)
        emit.assert_called_once_with('request_identity', request_id='engine-random', response_id='openai-response', main_prompt_token_count=2)
