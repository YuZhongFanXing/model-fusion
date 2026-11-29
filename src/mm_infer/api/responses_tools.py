"""Translate Responses tool namespaces at the protocol boundary only."""
from copy import deepcopy

from .proxy import ModelProxyError


class ResponsesTools:
    def __init__(self, payload):
        self.original_tools = deepcopy(payload.get('tools', []))
        self.names = {}
        self.payload = deepcopy(payload)
        flattened = []
        seen = set()
        for tool in self.original_tools:
            if not isinstance(tool, dict):
                self._invalid('tools must contain objects')
            if tool.get('type') == 'namespace':
                namespace = tool.get('name')
                if not isinstance(namespace, str) or not namespace or '::' in namespace:
                    self._invalid('invalid tool namespace')
                children = tool.get('tools')
                if not isinstance(children, list) or not children:
                    self._invalid('namespace tools must be a nonempty list')
            else:
                namespace, children = None, [tool]
            for child in children:
                if not isinstance(child, dict) or child.get('type') != 'function':
                    self._invalid('only function tools are currently supported in namespaces')
                name = child.get('name')
                if not isinstance(name, str) or not name or '::' in name:
                    self._invalid('invalid function tool name')
                wire = f'{namespace}::{name}' if namespace else name
                if wire in seen:
                    self._invalid('duplicate function tool identity')
                seen.add(wire)
                entry = {**child, 'name': wire}
                if namespace:
                    self.names[wire] = (namespace, name)
                    entry['description'] = '\n'.join(filter(None, [tool.get('description'), child.get('description')]))
                flattened.append(entry)
        if 'tools' in payload:
            self.payload['tools'] = flattened
        if isinstance(self.payload.get('input'), list):
            for item in self.payload['input']:
                # Codex resends assistant text without a server-side item ID.
                # vLLM's SDK union requires IDs for output-message objects;
                # the equivalent easy-input message has no such requirement.
                if (isinstance(item, dict) and item.get('role') == 'assistant'
                        and item.get('type', 'message') == 'message' and not item.get('id')
                        and isinstance(item.get('content'), list)
                        and all(isinstance(block, dict) and block.get('type') == 'output_text'
                                for block in item['content'])):
                    item['content'] = [{'type': 'input_text', 'text': b['text']} for b in item['content']]
                    item.pop('status', None)
                if isinstance(item, dict) and item.get('type') == 'function_call' and item.get('namespace'):
                    item['name'] = f"{item.pop('namespace')}::{item['name']}"
        choice = self.payload.get('tool_choice')
        if isinstance(choice, dict) and choice.get('type') == 'function' and choice.get('namespace'):
            choice['name'] = f"{choice.pop('namespace')}::{choice['name']}"

    @staticmethod
    def _invalid(message):
        raise ModelProxyError('InvalidTools', message, status_code=400, param='tools')

    def restore(self, payload):
        if not self.names or not isinstance(payload, dict):
            return payload
        result = deepcopy(payload)

        def item(value):
            if isinstance(value, dict) and value.get('type') == 'function_call' and value.get('name') in self.names:
                value['namespace'], value['name'] = self.names[value['name']]

        def response(value):
            if not isinstance(value, dict):
                return
            for entry in value.get('output') or []:
                item(entry)
            if 'tools' in value:
                value['tools'] = deepcopy(self.original_tools)

        if result.get('object') == 'response':
            response(result)
        elif str(result.get('type', '')).startswith('response.'):
            item(result.get('item'))
            response(result.get('response'))
        return result
