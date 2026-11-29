"""vLLM plugin for V4.1's spaced DSML, without modifying the fixed wheel."""
import json
import time
from mm_infer.observability.run_log import event, elapsed_ms
import regex as re

from vllm.tool_parsers.abstract_tool_parser import ToolParserManager
from vllm.tool_parsers.deepseekv32_tool_parser import DeepSeekV32ToolParser


@ToolParserManager.register_module("mm_deepseek_v41")
class DeepSeekV41ToolParser(DeepSeekV32ToolParser):
    tool_call_start_token = "<｜DSML｜ calls>"
    tool_call_end_token = "</｜DSML｜ calls>"

    def __init__(self, tokenizer, tools=None):
        super().__init__(tokenizer, tools)
        self.invoke_complete_regex = re.compile(
            r'<｜DSML｜ invoke\s+name="([^"]+)"\s*>(.*?)</｜DSML｜ invoke>', re.DOTALL)
        self.parameter_complete_regex = re.compile(
            r'<｜DSML｜ parameter\s+name="([^"]+)"\s+string="(?:true|false)"\s*>(.*?)</｜DSML｜ parameter>',
            re.DOTALL,
        )
        self.typed_parameter_regex = re.compile(
            r'<｜DSML｜ parameter\s+name="([^"]+)"\s+string="(true|false)"\s*>(.*?)</｜DSML｜ parameter>',
            re.DOTALL,
        )

    def extract_tool_calls(self, model_output, request):
        self._parse_request_id = getattr(request, "request_id", None)
        return super().extract_tool_calls(model_output, request)

    def _extract_delta_tool_calls(self, current_text, request):
        self._parse_request_id = getattr(request, "request_id", None)
        return super()._extract_delta_tool_calls(current_text, request)

    def _parse_invoke_params(self, invoke_str):
        started = time.monotonic()
        rid = getattr(self, "_parse_request_id", None)
        try:
            params = self._decode_params(invoke_str)
        except ValueError:
            event("tool_parse", engine_id=rid, outcome="invalid", duration_ms=elapsed_ms(started))
            raise
        event("tool_parse", engine_id=rid, outcome="ok", param_count=len(params), duration_ms=elapsed_ms(started))
        return params

    def _decode_params(self, invoke_str):
        params = {}
        offset = 0
        for match in self.typed_parameter_regex.finditer(invoke_str):
            name, is_string, value = match.groups()
            if invoke_str[offset:match.start()].strip() or '<｜DSML｜ parameter' in value:
                raise ValueError('malformed DSML parameter')
            if name in params:
                raise ValueError('duplicate DSML parameter')
            params[name] = value if is_string == 'true' else json.loads(value)
            offset = match.end()
        if invoke_str[offset:].strip():
            raise ValueError('incomplete DSML parameter')
        return params

    def _convert_params_with_schema(self, function_name, param_dict):
        # V4.1 explicitly marks string vs JSON. Preserve strings such as
        # "null"/"123", and use the same typing in JSON and streaming output.
        return param_dict
