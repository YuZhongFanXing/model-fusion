"""GPU checks for Unicode views, rollover, schema constraints and admission."""
import argparse
import json
from pathlib import Path
import time

import httpx
from transformers import AutoTokenizer
from mm_infer.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/local.yaml')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    model = config.public_api.fusion_model
    args.output.mkdir(parents=True, exist_ok=False)
    cases = [
        ('unicode', '/v1/chat/completions', {'messages': [{'role': 'user', 'content':
            '这是文档。' * 1000 + '\n请用一句话说明润滑脂的用途。'}], 'max_tokens': 16}, 200),
        ('emoji', '/v1/chat/completions', {'messages': [{'role': 'user', 'content':
            '🙂🤖工具abc' * 600 + '\nAnswer briefly: what is 2+3?'}], 'max_tokens': 16}, 200),
        ('rollover', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'Count from 1 to 100.'}],
            'max_tokens': 128, 'ignore_eos': True}, 200),
        ('schema', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'Return ok=true, n=2.'}],
            'max_tokens': 32, 'response_format': {'type': 'json_schema', 'json_schema': {'name': 'result',
            'strict': True, 'schema': {'type': 'object', 'properties': {'ok': {'type': 'boolean'}, 'n': {'type': 'integer'}},
                                     'required': ['ok', 'n'], 'additionalProperties': False}}}}, 200),
        ('output_overflow', '/v1/responses', {'input': 'Hi', 'max_output_tokens': 4097}, 400),
        ('conflicting_budgets', '/v1/completions', {'prompt': 'Hi', 'max_completion_tokens': 1,
                                                   'max_tokens': 4097}, 400),
        ('completion_logprobs', '/v1/completions', {'prompt': 'Hi', 'logprobs': 0}, 400),
        ('responses_logprobs', '/v1/responses', {'input': 'Hi', 'include': ['message.output_text.logprobs']}, 400),
    ]
    tokenizer = AutoTokenizer.from_pretrained(config.native.main.tokenizer.path, local_files_only=True)
    token = tokenizer.encode(' hello', add_special_tokens=False)
    assert len(token) == 1
    cases.append(('context_overflow', '/v1/completions', {'prompt': token * 256000, 'max_tokens': 1}, 400))
    with httpx.Client(base_url=config.public_api.public_base_url, timeout=600) as client:
        for name, route, body, expected in cases:
            start = time.perf_counter()
            response = client.post(route, json={'model': model, **body})
            result = {'case': name, 'http_status': response.status_code, 'elapsed_s': time.perf_counter()-start,
                      'request_id': response.headers.get('x-request-id'), 'body': response.json()}
            (args.output / f'{name}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
            assert response.status_code == expected, str(result)[:2000]
            if name == 'schema':
                content = json.loads(result['body']['choices'][0]['message']['content'])
                assert type(content['ok']) is bool and type(content['n']) is int and set(content) == {'ok', 'n'}
            if name == 'rollover':
                assert result['body']['usage']['completion_tokens'] == 128
            print(json.dumps({k: v for k, v in result.items() if k != 'body'}), flush=True)


if __name__ == '__main__':
    main()
