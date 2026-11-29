"""GPU capacity probes: exact Main input+output totals and physical evidence."""
import argparse
import json
from pathlib import Path
import time

import httpx
from transformers import AutoTokenizer

from mm_infer.config import load_config
from resource_monitor import ResourceMonitor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sizes', type=int, nargs='+', default=[8192, 32768, 65536, 131072, 256000])
    parser.add_argument('--output-tokens', type=int, default=16)
    args = parser.parse_args()
    config = load_config(args.config)
    tokenizer = AutoTokenizer.from_pretrained(config.native.main.tokenizer.path, local_files_only=True)
    token = tokenizer.encode(' hello', add_special_tokens=False)
    if len(token) != 1:
        raise ValueError('probe expects one ordinary Main token')
    args.output.mkdir(parents=True, exist_ok=True)
    with ResourceMonitor(config.deployment.runtime_dir, args.output / 'resources.jsonl'), httpx.Client(
            base_url=config.public_api.public_base_url, timeout=config.public_api.proxy_timeout_s) as client:
        for total in args.sizes:
            count = total - args.output_tokens
            payload = {'model': config.public_api.fusion_model, 'prompt': token * count,
                       'max_tokens': args.output_tokens, 'ignore_eos': True,
                       'stream': True, 'stream_options': {'include_usage': True}}
            start = time.perf_counter()
            report = {'total_budget': total, 'requested_input_tokens': count,
                      'requested_output_tokens': args.output_tokens, 'status': 'running'}
            print(json.dumps(report), flush=True)
            events = []
            try:
                with client.stream('POST', '/v1/completions', json=payload) as response:
                    report['http_status'] = response.status_code
                    if response.status_code != 200:
                        raise RuntimeError(response.read().decode()[:2000])
                    for line in response.iter_lines():
                        if not line.startswith('data: '):
                            continue
                        if line[6:] == '[DONE]':
                            report['done'] = True
                            continue
                        event = json.loads(line[6:])
                        events.append(event)
                        if any(c.get('text') for c in event.get('choices', [])):
                            report.setdefault('ttft_s', time.perf_counter() - start)
                        if event.get('usage'):
                            report['usage'] = event['usage']
                assert report.get('done'), 'stream ended without terminal marker'
                usage = report['usage']
                assert usage['prompt_tokens'] == count, usage
                assert usage['completion_tokens'] == args.output_tokens, usage
                assert usage['total_tokens'] == total, usage
                report['status'] = 'passed'
            except Exception as exc:
                report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            report['elapsed_s'] = time.perf_counter() - start
            report['events'] = events
            (args.output / f'{total}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
            print(json.dumps({k: v for k, v in report.items() if k != 'events'}, ensure_ascii=False), flush=True)
            if report['status'] != 'passed':
                raise SystemExit(1)


if __name__ == '__main__':
    main()
