import asyncio
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import httpx

from mm_infer.api.gateway import create_app, GatewaySettings
from mm_infer.api.proxy import proxy_stream_request_async
from mm_infer.api.validation import validate_agent_payload
from mm_infer.api.proxy import ModelProxyError


SNAPSHOT = {'generic_model_alias': 'main', 'records': [
    {'model_name': 'domain', 'service_id': 'd', 'status': 'healthy', 'routable': True}]}


class AgentProtocolTest(unittest.IsolatedAsyncioTestCase):
    async def test_internal_request_header_replaces_client_header_case_insensitively(self):
        received = []
        def handler(request):
            received.append(request.headers.get_list('x-request-id'))
            return httpx.Response(200, json={'ok': True})
        backend = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch('mm_infer.api.proxy.httpx.AsyncClient', return_value=backend):
            _, stream, _ = await proxy_stream_request_async(
                backend_url='http://backend', path='/v1/responses', payload={},
                incoming_headers={'x-request-id': 'public'},
                route_headers={'X-Request-Id': 'internal'}, timeout_s=1)
            async for _ in stream:
                pass
        self.assertEqual(received, [['internal']])

    async def test_environment_key_accepts_both_client_auth_styles(self):
        with patch.dict('os.environ', {'TEST_MM_KEY': 'test-only-value'}):
            app = create_app(GatewaySettings(api_key_env='TEST_MM_KEY', fusion_model='fusion'))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://gateway') as c:
            self.assertEqual((await c.get('/v1/models')).status_code, 401)
            with patch('mm_infer.api.gateway._snapshot_or_503', return_value=SNAPSHOT):
                for headers in ({'Authorization': 'Bearer test-only-value'}, {'x-api-key': 'test-only-value'}):
                    self.assertEqual((await c.get('/v1/models', headers=headers)).status_code, 200)
        with self.assertRaisesRegex(ValueError, 'missing API key'):
            create_app(GatewaySettings(api_key_env='MM_TEST_MISSING_KEY'))

    async def test_protocol_routes_share_fusion_identity_and_preserve_tools(self):
        app = create_app(GatewaySettings(fusion_model='fusion', fusion_backend_model='domain', greedy_only=True))
        requests = []
        async def backend(**kwargs):
            requests.append(kwargs)
            return 200, b'{"id":"one","model":"domain","usage":{"input_tokens":12}}', {'Content-Type': 'application/json'}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://gateway') as client:
            with patch('mm_infer.api.gateway._snapshot_for_openai_proxy', return_value=SNAPSHOT), patch('mm_infer.api.gateway.proxy_json_request_async', side_effect=backend):
                for path, body in [('/v1/chat/completions', {'messages': []}),
                                   ('/v1/responses', {'input': [], 'store': False}),
                                   ('/v1/messages', {'messages': [], 'max_tokens': 32}),
                                   ('/v1/messages/count_tokens', {'messages': []})]:
                    response = await client.post(path, json={'model': 'fusion', **body})
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.json()['model'], 'fusion')
                    self.assertEqual(requests[-1]['payload']['model'], 'domain')
                    self.assertEqual(requests[-1]['path'], path)
                    self.assertTrue(requests[-1]['route_headers']['X-Request-Id'].startswith('mm-domain-'))
                responses = requests[1]['payload']
                self.assertTrue(responses['request_id'].startswith('resp-mm-domain-'))
                self.assertFalse(responses['store'])
                rejected = await client.post('/v1/responses', json={'model': 'fusion', 'input': [], 'previous_response_id': 'old'})
                self.assertEqual(rejected.status_code, 400)
                self.assertEqual(len(requests), 4)
        self.assertFalse(app.state.requests.active)

    async def test_cancel_while_waiting_for_upstream_headers_closes_client(self):
        entered = asyncio.Event()
        async def handler(request):
            entered.set()
            await asyncio.Event().wait()
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch('mm_infer.api.proxy.httpx.AsyncClient', return_value=client):
            task = asyncio.create_task(proxy_stream_request_async(
                backend_url='http://backend', path='/v1/responses', payload={},
                incoming_headers={}, route_headers={}, timeout_s=10))
            await entered.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(client.is_closed)

    def test_unsupported_sampling_is_rejected_before_execution(self):
        for fields in ({'temperature': 1}, {'n': 2}, {'logit_bias': {'1': 5}}, {'logprobs': True}):
            with self.subTest(fields=fields), self.assertRaises(ModelProxyError):
                validate_agent_payload(fields, path='/v1/chat/completions', greedy_only=True)
        self.assertEqual(validate_agent_payload({}, path='/v1/responses', greedy_only=True),
                         {'store': False, 'temperature': 0})

    def test_reasoning_none_normalized_and_unimplemented_modes_rejected(self):
        payload = {'reasoning': {'effort': 'none', 'summary': 'none'}}
        result = validate_agent_payload(payload, path='/v1/responses', greedy_only=True)
        self.assertNotIn('reasoning', result)
        for reasoning in ({'effort': 'high'}, {'effort': 'none', 'summary': 'auto'}):
            with self.assertRaises(ModelProxyError):
                validate_agent_payload({'reasoning': reasoning}, path='/v1/responses', greedy_only=True)

    def test_native_admission_matches_protocol_logprobs_and_aliases(self):
        cases = [
            ('/v1/completions', {'logprobs': 0}), ('/v1/completions', {'logprobs': False}),
            ('/v1/chat/completions', {'prompt_logprobs': 0}),
            ('/v1/chat/completions', {'echo': True}),
            ('/v1/responses', {'include': 1}),
            ('/v1/responses', {'include': ['message.output_text.logprobs']}),
            ('/v1/completions', {'use_beam_search': True}),
            ('/v1/responses', {'vllm_xargs': {'a': 1}}),
            ('/v1/chat/completions', {'kv_transfer_params': {'a': 1}}),
        ]
        for path, body in cases:
            with self.subTest(path=path, body=body), self.assertRaises(ModelProxyError):
                validate_agent_payload(body, path=path, greedy_only=True)
        self.assertNotIn('logprobs', validate_agent_payload(
            {'logprobs': False}, path='/v1/chat/completions', greedy_only=True))

    def test_budget_aliases_cannot_override_the_protocol_field(self):
        for path in ('/v1/completions', '/v1/messages', '/v1/chat/completions'):
            with self.subTest(path=path), self.assertRaises(ModelProxyError):
                validate_agent_payload({'max_tokens': 4097, 'max_completion_tokens': 1},
                                       path=path, greedy_only=True, max_completion_tokens=4096)

    def test_nested_namespace_strict_auto_is_rejected(self):
        with self.assertRaises(ModelProxyError):
            validate_agent_payload({'tools': [{'type': 'namespace', 'name': 'ns', 'tools': [
                {'type': 'function', 'name': 'run', 'strict': True}]}]},
                path='/v1/responses', greedy_only=True)

    def test_output_budget_cannot_exceed_subquery_capacity(self):
        for path, field in [('/v1/responses', 'max_output_tokens'), ('/v1/messages', 'max_tokens'),
                            ('/v1/chat/completions', 'max_completion_tokens')]:
            with self.assertRaises(ModelProxyError):
                validate_agent_payload({field: 4097}, path=path, greedy_only=True, max_completion_tokens=4096)
        result = validate_agent_payload({}, path='/v1/responses', greedy_only=True, max_completion_tokens=4096)
        self.assertEqual(result['max_output_tokens'], 4096)


class DeepSeekToolsTest(unittest.TestCase):
    def test_incomplete_parameters_never_become_executable_calls(self):
        from mm_infer.api.deepseek_v41_tools import DeepSeekV41ToolParser
        request = self.request()
        first = '<｜DSML｜ parameter name="text" string="true">abc'
        second = '<｜DSML｜ parameter name="count" string="false">2'
        close = '</｜DSML｜ parameter>'
        for body in (first + close + second, first + second + close, first + close + 'unexpected'):
            text = '<｜DSML｜ calls><｜DSML｜ invoke name="lookup">' + body + '</｜DSML｜ invoke></｜DSML｜ calls>'
            parser = DeepSeekV41ToolParser(self.tokenizer, request.tools)
            self.assertFalse(parser.extract_tool_calls(text, request).tools_called)
            with self.assertRaises(ValueError):
                parser.extract_tool_calls_streaming('', text, text, [], [1], [1], request)
            self.assertFalse(parser.prev_tool_call_arr)

    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tokenizer = AutoTokenizer.from_pretrained('models/model/DeepSeek-V4.1-Flash', local_files_only=True)
        cls.template = Path('configs/templates/deepseek-v41-chat-template.jinja').read_text()

    def request(self):
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        return ChatCompletionRequest(model='fusion', messages=[], tools=[{'type': 'function', 'function': {
            'name': 'lookup', 'parameters': {'type': 'object', 'properties': {
                'text': {'type': 'string'}, 'count': {'type': 'integer'}}}}}])

    def test_template_renders_roles_tools_and_associated_results(self):
        messages = [
            {'role': 'developer', 'content': 'Use the tools.'},
            {'role': 'user', 'content': 'Find it.'},
            {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'a', 'type': 'function', 'function': {'name': 'lookup', 'arguments': {'text': 'A', 'count': 2}}},
                {'id': 'b', 'type': 'function', 'function': {'name': 'lookup', 'arguments': {'text': 'B', 'count': 3}}}]},
            {'role': 'tool', 'tool_call_id': 'b', 'content': 'result-b'},
            {'role': 'tool', 'tool_call_id': 'a', 'content': 'result-a'},
        ]
        rendered = self.tokenizer.apply_chat_template(messages, tools=[t.model_dump() for t in self.request().tools],
                    chat_template=self.template, tokenize=False, add_generation_prompt=True)
        self.assertTrue(rendered.startswith('<｜begin▁of▁sentence｜><｜System｜>'))
        self.assertTrue(rendered.endswith('<｜Assistant｜></think>'))
        self.assertIn('<｜DSML｜ calls>', rendered)
        self.assertLess(rendered.index('<tool_result>result-a'), rendered.index('<tool_result>result-b'))
        self.assertIn(128799, self.tokenizer.encode('<｜System｜>', add_special_tokens=False))

    def test_parser_json_and_every_character_stream_match(self):
        from mm_infer.api.deepseek_v41_tools import DeepSeekV41ToolParser
        request = self.request()
        text = ('<｜DSML｜ calls>\n<｜DSML｜ invoke name="lookup">\n'
                '<｜DSML｜ parameter name="text" string="true">中文</｜DSML｜ parameter>\n'
                '<｜DSML｜ parameter name="count" string="false">2</｜DSML｜ parameter>\n'
                '</｜DSML｜ invoke>\n</｜DSML｜ calls>')
        parser = DeepSeekV41ToolParser(self.tokenizer, request.tools)
        full = parser.extract_tool_calls(text, request)
        self.assertTrue(full.tools_called)
        self.assertEqual(json.loads(full.tool_calls[0].function.arguments), {'text': '中文', 'count': 2})
        parser = DeepSeekV41ToolParser(self.tokenizer, request.tools)
        calls, content = [], ''
        for end in range(1, len(text) + 1):
            delta = parser.extract_tool_calls_streaming(text[:end-1], text[:end], text[end-1:end], [], [], [end], request)
            if delta:
                calls.extend(delta.tool_calls or [])
                content += delta.content or ''
        self.assertEqual(content, '')
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].function.arguments, full.tool_calls[0].function.arguments)
