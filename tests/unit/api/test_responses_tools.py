import unittest

from mm_infer.api.responses_tools import ResponsesTools
from mm_infer.api.proxy import ModelProxyError


class ResponsesToolsTest(unittest.TestCase):
    def payload(self):
        return {'model': 'fusion', 'tools': [
            {'type': 'function', 'name': 'read', 'parameters': {}},
            {'type': 'namespace', 'name': 'files', 'description': 'Workspace files', 'tools': [
                {'type': 'function', 'name': 'read', 'parameters': {}}]}],
            'input': [{'type': 'function_call', 'call_id': 'c', 'name': 'read', 'namespace': 'files', 'arguments': '{}'},
                      {'type': 'function_call_output', 'call_id': 'c', 'output': 'literal files::read'}]}

    def test_namespace_history_and_results_preserve_identity(self):
        payload = self.payload()
        adapter = ResponsesTools(payload)
        self.assertEqual([t['name'] for t in adapter.payload['tools']], ['read', 'files::read'])
        self.assertEqual(adapter.payload['input'][0]['name'], 'files::read')
        self.assertEqual(adapter.payload['input'][1], payload['input'][1])
        self.assertEqual(payload['input'][0]['name'], 'read')
        item = {'type': 'function_call', 'name': 'files::read', 'arguments': '{"name":"files::read"}', 'call_id': 'c'}
        event = adapter.restore({'type': 'response.output_item.added', 'item': item})
        self.assertEqual(event['item']['name'], 'read')
        self.assertEqual(event['item']['namespace'], 'files')
        self.assertEqual(event['item']['arguments'], item['arguments'])
        full = adapter.restore({'object': 'response', 'output': [item], 'tools': adapter.payload['tools']})
        self.assertEqual(full['output'][0], event['item'])
        self.assertEqual(full['tools'], payload['tools'])

    def test_duplicate_and_unsupported_tools_are_explicit_errors(self):
        for tools in ([{'type': 'custom', 'name': 'patch'}],
                      [{'type': 'function', 'name': 'x'}] * 2,
                      [{'type': 'namespace', 'name': 'x', 'tools': []}]):
            with self.subTest(tools=tools), self.assertRaises(ModelProxyError):
                ResponsesTools({'tools': tools})

    def test_codex_assistant_history_without_item_id(self):
        payload = {'input': [{'type': 'message', 'role': 'assistant', 'status': 'completed',
                             'content': [{'type': 'output_text', 'text': 'literal text', 'annotations': []}]}]}
        adapted = ResponsesTools(payload).payload
        self.assertEqual(adapted['input'], [{'type': 'message', 'role': 'assistant',
                                          'content': [{'type': 'input_text', 'text': 'literal text'}]}])
        self.assertEqual(payload['input'][0]['content'][0]['type'], 'output_text')
