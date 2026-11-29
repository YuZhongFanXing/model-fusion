#!/usr/bin/env python3
"""Run bounded batches against an already configured stack; preserve every result."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import yaml

from mm_infer.maintenance.human_eval import digest, write_json
from mm_infer.maintenance.process_registry import validate_runtime


def snapshot() -> dict:
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15)
    return {'at': datetime.now(timezone.utc).isoformat(), 'gpu': result.stdout, 'error': result.stderr, 'returncode': result.returncode}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--duration-s', type=float, default=7200)
    parser.add_argument('--requests-per-batch', type=int, default=16)
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--max-tokens', type=int, default=256)
    args = parser.parse_args()
    if not math.isfinite(args.duration_s) or args.duration_s <= 0 or min(args.requests_per_batch, args.concurrency, args.max_tokens) <= 0:
        parser.error('duration and batch sizes must be positive and finite')
    if args.output.exists():
        parser.error('use a new output directory')
    raw = yaml.safe_load(args.config.read_text())
    validate_runtime(Path(raw['common']['deployment']['runtime_dir']), args.config)
    domain = next(d for d in raw['domain']['domains'] if d['key'] == raw['common']['deployment']['active_domain'])
    sq = raw['domain']['subquery']['enabled']
    spec = raw['main']['vllm']['speculative']['enabled']
    mode = f'collab-subquery-{"on" if sq else "off"}-spec-{"on" if spec else "off"}'
    args.output.mkdir(parents=True)
    started = time.monotonic()
    batches = []
    write_json(args.output / 'before.json', snapshot())
    (args.output / 'config.yaml').write_bytes(args.config.read_bytes())
    failed = False
    while time.monotonic() - started < args.duration_s:
        validate_runtime(Path(raw['common']['deployment']['runtime_dir']), args.config)
        index = len(batches)
        path = args.output / f'batch-{index:05d}.json'
        command = [sys.executable, 'tests/validation/run_benchmark.py', '--mode', mode,
                   '--model', domain['model']['id'], '--url', raw['common']['services']['gateway']['public_base_url'].rstrip('/') + '/v1/chat/completions',
                   '--requests', str(args.requests_per_batch), '--concurrency', str(args.concurrency),
                   '--max-tokens', str(args.max_tokens), '--prompt-profile', 'mixed',
                   '--force-length', '--main-trace', str(Path(raw['common']['deployment']['trace_dir']) / 'main-trace.jsonl'), '--output', str(path)]
        with (args.output / f'batch-{index:05d}.log').open('w') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        batches.append({'output': str(path), 'returncode': result.returncode, 'resources': snapshot()})
        failed = result.returncode != 0
        write_json(args.output / 'summary.json', {'requested_duration_s': args.duration_s, 'elapsed_s': time.monotonic() - started,
                   'config_sha256': digest(args.config), 'failed': failed, 'batches': batches,
                   'duration_completed': time.monotonic() - started >= args.duration_s})
        print(json.dumps({'batch': index, 'failed': failed, 'elapsed_s': time.monotonic() - started}), flush=True)
        if failed:
            break
    write_json(args.output / 'after.json', snapshot())
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
