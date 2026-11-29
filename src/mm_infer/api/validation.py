"""Protocol admission for the native executor's explicit capabilities."""
from .proxy import ModelProxyError


def validate_agent_payload(payload: dict, *, path: str, greedy_only: bool, max_completion_tokens: int = 0) -> dict:
    result = dict(payload)

    def reject(field, message):
        raise ModelProxyError("UnsupportedParameter", message, status_code=400, param=field)

    if path == "/v1/responses":
        for name in ("previous_response_id", "previous_input_messages", "background", "store"):
            if result.get(name):
                reject(name, f"{name} is not supported; send history in input with store=false")
        result["store"] = False
        for tool in result.get("tools") or []:
            if isinstance(tool, dict) and tool.get("type") not in ("function", "namespace"):
                reject("tools", "only client-executed function tools are supported")
    if path.endswith("count_tokens"):
        return result
    if max_completion_tokens:
        fields = {
            '/v1/responses': ('max_output_tokens',),
            '/v1/messages': ('max_tokens',),
            '/v1/completions': ('max_tokens',),
            '/v1/chat/completions': ('max_completion_tokens', 'max_tokens'),
        }[path]
        for name in ('max_output_tokens', 'max_completion_tokens', 'max_tokens'):
            if name in result and name not in fields:
                reject(name, f'use {fields[0]} on {path}')
        supplied = [name for name in fields if result.get(name) is not None]
        if len(supplied) > 1:
            reject(supplied[1], 'specify only one output token budget')
        field = supplied[0] if supplied else fields[0]
        budget = result.get(field)
        if budget is None:
            result[field] = max_completion_tokens
        elif isinstance(budget, bool) or not isinstance(budget, int) or not 1 <= budget <= max_completion_tokens:
            reject(field, f'{field} must be an integer in [1, {max_completion_tokens}] for this deployment')
    if greedy_only:
        template = result.get('chat_template_kwargs')
        if isinstance(template, dict) and (template.get('enable_thinking') or template.get('thinking_mode') == 'thinking'):
            reject('chat_template_kwargs', 'thinking is not configured for this deployment')
        reasoning = result.get('reasoning')
        if isinstance(reasoning, dict):
            if reasoning.get('effort') not in (None, 'none'):
                reject('reasoning.effort', 'reasoning is not enabled for this deployment; use none')
            if reasoning.get('summary') not in (None, 'none'):
                reject('reasoning.summary', 'reasoning summaries are not enabled for this deployment')
            result.pop('reasoning')
        if result.get('reasoning_effort') == 'none':
            result.pop('reasoning_effort')
        elif result.get('reasoning_effort') is not None:
            reject('reasoning_effort', 'reasoning is not enabled for this deployment; use none')
    # Named/required calls and response_format use the scheduler's grammar.
    # Auto DSML currently has a parser but no schema-constrained grammar; do
    # not silently claim that an explicit strict request was enforced.
    choice = result.get('tool_choice', 'auto')
    if choice == 'auto':
        tools = list(result.get('tools') or [])
        for tool in tools:
            if isinstance(tool, dict):
                if tool.get('type') == 'namespace':
                    tools.extend(tool.get('tools') or [])
                function = tool.get('function', tool)
                if isinstance(function, dict) and function.get('strict') is True:
                    reject('tools', 'strict=true with auto tool choice is not yet supported; use required or a named tool')
    if greedy_only:
        for name, default in (("temperature", 0), ("presence_penalty", 0),
                              ("frequency_penalty", 0), ("repetition_penalty", 1),
                              ("n", 1)):
            value = result.get(name)
            if value is not None and (isinstance(value, bool) or value != default):
                reject(name, f"native fusion currently requires {name}={default}")
        result["temperature"] = 0
        # Chat uses false to disable logprobs. Completions interprets 0 as
        # requesting the selected token's probability (also for JSON false).
        if path == '/v1/chat/completions' and result.get('logprobs') is False:
            result.pop('logprobs')
        if path == '/v1/responses' and result.get('include') is not None:
            include = result['include']
            if not isinstance(include, list) or 'message.output_text.logprobs' in include:
                reject('include', 'expected an array of supported items without output logprobs')
        if path == '/v1/chat/completions' and result.get('echo') and result.get('top_logprobs', 0) is not None:
            reject('echo', 'chat echo with prompt logprobs is not supported by native fusion')
        for name in ("logprobs", "prompt_logprobs", "logprob_token_ids", "logit_bias",
                     "allowed_token_ids", "thinking_token_budget", "prompt_embeds"):
            if result.get(name) is not None:
                reject(name, f"{name} is not supported by native fusion")
        for name in ("bad_words", "extra_args", "vllm_xargs", "kv_transfer_params", "use_beam_search"):
            if result.get(name):
                reject(name, f"{name} is not supported by native fusion")
        if result.get("min_tokens") and not result.get("ignore_eos", False):
            reject("min_tokens", "min_tokens requires ignore_eos=true")
        if isinstance(result.get("thinking"), dict) and result['thinking'].get("type", "disabled") != "disabled":
            reject("thinking", "thinking is not configured for this deployment")
    return result
