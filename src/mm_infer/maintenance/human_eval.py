"""Prepare and collect reproducible, human-scored inference comparisons.

This is an offline validation client, not inference or conversation management.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import random
import subprocess
import tarfile
import time
from urllib import error, request

import yaml

from mm_infer.config import load_config
from mm_infer.maintenance.process_registry import matches, read_record, validate_runtime

METHODS = ('main_only', 'shared_prompt', 'cropped_prompt', 'subquery')
SCORES = ('fact_accuracy', 'domain_usefulness', 'instruction_following', 'uncertainty', 'continuity')


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes() -> dict[str, str]:
    return {str(path): digest(path) for path in sorted(Path('src/mm_infer').rglob('*.py'))}


def messages_for(case: dict, system: str, record_count: int) -> list[dict]:
    records = [
        f'档案{i:04d}：虚构支站Z{i % 17:02d}归档检查，记录编号L{i:04d}，资料已收存。此条与当前待分析测点无关。'
        for i in range(record_count)
    ]
    position = {'head': 0, 'middle': len(records) // 2, 'tail': len(records)}[case['position']]
    records.insert(position, '本题关键资料：' + case['facts'])
    return [{'role': 'system', 'content': system},
            {'role': 'user', 'content': '\n'.join(records) + '\n\n任务：' + case['question']}]


def prepare(config_path: Path, dataset: Path, output: Path) -> None:
    from jinja2 import Environment, StrictUndefined
    from tokenizers import Tokenizer

    if (output / 'plan.json').exists():
        raise ValueError('output already contains a plan; use a new directory')
    raw = yaml.safe_load(config_path.read_text())
    load_config(config_path)
    data = json.loads(dataset.read_text())
    tokenizer_path = Path(raw['main']['model']['path']) / 'tokenizer.json'
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    template_path = Path(raw['main']['model']['chat_template'])
    template = Environment(undefined=StrictUndefined).from_string(template_path.read_text())
    cases = []
    # Common cohort fits the real 8192-token Domain. Reduced windows deliberately
    # exercise cropping on the SAME input. Native-long cohort exceeds that limit.
    for cohort, target, selected in [('controlled', 3500, data['cases']),
                                      ('native_long', 9800, data['cases'][:4])]:
        for case in selected:
            lo, hi = 0, 400
            while lo < hi:
                mid = (lo + hi) // 2
                messages = messages_for(case, data['system'], mid)
                count = len(tokenizer.encode(template.render(messages=messages, add_generation_prompt=True), add_special_tokens=False).ids)
                if count < target:
                    lo = mid + 1
                else:
                    hi = mid
            messages = messages_for(case, data['system'], lo)
            token_count = len(tokenizer.encode(template.render(messages=messages, add_generation_prompt=True), add_special_tokens=False).ids)
            if not target <= token_count < target + 200:
                raise ValueError(f'could not construct token budget for {case["id"]}')
            if token_count + 768 >= raw['main']['vllm']['max_model_len']:
                raise ValueError('evaluation prompt exceeds Main budget')
            cases.append({**case, 'case_id': cohort + '-' + case['id'], 'cohort': cohort,
                          'messages': messages, 'prompt_tokens_offline': token_count,
                          'max_tokens': 768, 'seed': 20260907,
                          'methods': list(METHODS if cohort == 'controlled' else ('main_only', 'cropped_prompt', 'subquery'))})
    write_json(output / 'cases.json', cases)
    configs = {}
    for cohort in ('controlled', 'native_long'):
        for method in METHODS:
            if cohort == 'native_long' and method == 'shared_prompt':
                continue
            manifest = copy.deepcopy(raw)
            manifest['main']['vllm']['speculative']['enabled'] = False
            manifest['domain']['subquery']['enabled'] = method == 'subquery'
            if cohort == 'controlled' and method in ('cropped_prompt', 'subquery'):
                manifest['domain']['base']['vllm']['max_model_len'] = 2048
                for domain in manifest['domain']['domains']:
                    domain['vllm']['max_model_len'] = 2048
                manifest['domain']['prompt_view']['head_tokens'] = 256
            if method == 'subquery':
                manifest['domain']['subquery']['window_tokens'] = 128
            name = cohort + '-' + method
            path = output / 'configs' / (name + '.yaml')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False))
            load_config(path)
            configs[name] = {'path': str(path.resolve()), 'sha256': digest(path)}
    # Full-size performance matrix; never use reduced quality windows as a speed baseline.
    matrix = []
    for cache in (False, True):
        for sq in (False, True):
            for spec in (False, True):
                manifest = copy.deepcopy(raw)
                manifest['main']['vllm']['speculative']['enabled'] = spec
                manifest['main']['vllm']['async_scheduling'] = not spec
                manifest['domain']['subquery']['enabled'] = sq
                manifest['main']['vllm']['enable_prefix_caching'] = cache
                manifest['domain']['base']['vllm']['enable_prefix_caching'] = cache
                for domain in manifest['domain']['domains']:
                    domain['vllm']['enable_prefix_caching'] = cache
                mode = f'collab-subquery-{"on" if sq else "off"}-spec-{"on" if spec else "off"}'
                name = mode + f'-cache-{"on" if cache else "off"}'
                path = output / 'configs' / (name + '.yaml')
                path.write_text(yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False))
                load_config(path)
                matrix.append({'name': name, 'mode': mode, 'config': str(path.resolve()), 'sha256': digest(path),
                               'main_only_control': cache and not sq})
    write_json(output / 'matrix.json', matrix)
    write_json(output / 'plan.json', {
        'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
        'base_config': str(config_path.resolve()), 'base_config_sha256': digest(config_path),
        'dataset_sha256': digest(dataset), 'cases_sha256': digest(output / 'cases.json'),
        'tokenizer_sha256': digest(tokenizer_path), 'chat_template_sha256': digest(template_path),
        'source_hashes': source_hashes(),
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'configs': configs, 'case_count': len(cases),
        'generation_count': sum(len(case['methods']) for case in cases), 'scoring': data['scoring'],
        'limitations': [
            'Controlled cohort reduces Domain context to 2048 for cropped/subquery methods; it is a mechanism comparison, not a production performance baseline.',
            'Subquery uses 128-token windows to exercise repeated handoffs without forcing unnatural output length; actual rollovers must be observed.',
            'Native-long prompts cannot use shared_prompt on an 8192-token Domain; that cell is not applicable.',
            'Different output reserves change the initial Domain prompt budget; inspect archived PromptViews when attributing score differences.',
            'No automatic quality score or pass/fail is assigned.'
        ],
    })
    (output / 'source.diff').write_text(subprocess.check_output(['git', 'diff', 'HEAD'], text=True))
    files = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z']).decode().split('\0')
    with tarfile.open(output / 'source-snapshot.tar.gz', 'w:gz') as archive:
        for name in sorted(set(files)):
            path = Path(name)
            if path.is_file() and path.suffix in {'.py', '.yaml', '.json', '.md', '.toml', '.sh', '.jinja', '.proto', '.patch', '.txt'} and not path.is_symlink():
                archive.add(path, arcname=name, recursive=False)
    print(json.dumps({'plan': str(output / 'plan.json'), 'cases': len(cases), 'generations': sum(len(c['methods']) for c in cases)}))


def read_trace(path: Path, offset: int, response_id: str) -> list[dict]:
    if not response_id or not path.exists():
        return []
    events = []
    with path.open() as handle:
        handle.seek(offset)
        for line in handle:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            ids = [event.get('request_id', ''), *event.get('request_ids', []), *event.get('committed_request_ids', [])]
            if any(candidate == response_id or candidate.startswith(response_id + '-')
                   or response_id.startswith(candidate + '-') for candidate in ids if candidate):
                events.append(event)
    return events


def coverage(method: str, events: list[dict], completion_tokens: int) -> dict:
    views = [e for e in events if e.get('event') == 'prompt_view_built']
    rollovers = [e for e in events if e.get('event') == 'subquery_rollover']
    summaries = [e for e in events if e.get('event') == 'request_summary']
    initial = next((e for e in views if e.get('subquery_id') == 0), None)
    cropped = bool(initial and initial.get('omitted_spans'))
    canonical_match = len(summaries) == 1 and summaries[0].get('committed_token_count') == completion_tokens
    if method == 'main_only':
        exercised = not views and not rollovers
        canonical_match = None
    elif method == 'shared_prompt':
        exercised = initial is not None and not cropped and not rollovers
    elif method == 'cropped_prompt':
        exercised = cropped and not rollovers
    else:
        exercised = bool(rollovers) and initial is not None
    return {'method_exercised': exercised, 'initial_prompt_cropped': cropped,
            'rollover_count': len(rollovers), 'canonical_match': canonical_match,
            'prompt_views': views, 'summaries': summaries}


def collect(output: Path, cohort: str, method: str, timeout: float) -> int:
    plan = json.loads((output / 'plan.json').read_text())
    if source_hashes() != plan['source_hashes']:
        raise ValueError('source changed after preparation; prepare a new evaluation run')
    if digest(output / 'cases.json') != plan['cases_sha256']:
        raise ValueError('cases changed since preparation')
    manifest_info = plan['configs'][cohort + '-' + method]
    config_path = Path(manifest_info['path'])
    if digest(config_path) != manifest_info['sha256']:
        raise ValueError('prepared manifest changed')
    raw = yaml.safe_load(config_path.read_text())
    runtime = Path(raw['common']['deployment']['runtime_dir'])
    validate_runtime(runtime, config_path)
    domain_key = raw['common']['deployment']['active_domain']
    for service in ('gateway', 'main', f'domain-{domain_key}', 'control-plane'):
        record = read_record(runtime / (service + '.pid'))
        if record is None or not matches(record['leader']):
            raise ValueError(f'{service} is not running under the prepared manifest')
    model = raw['main']['model']['id'] if method == 'main_only' else next(
        d['model']['id'] for d in raw['domain']['domains'] if d['key'] == raw['common']['deployment']['active_domain'])
    url = raw['common']['services']['gateway']['public_base_url'].rstrip('/') + '/v1/chat/completions'
    trace = Path(raw['common']['deployment']['trace_dir']) / 'main-trace.jsonl'
    failures = 0
    for case in json.loads((output / 'cases.json').read_text()):
        if case['cohort'] != cohort or method not in case['methods']:
            continue
        destination = output / 'responses' / (case['case_id'] + '-' + method + '.json')
        if destination.exists():
            raise ValueError(f'result already exists: {destination}; use a new prepared run for repeats')
        payload = {'model': model, 'messages': case['messages'], 'temperature': 0.0,
                   'seed': case['seed'], 'max_tokens': case['max_tokens'], 'stream': False,
                   'chat_template_kwargs': {'enable_thinking': False}}
        offset = trace.stat().st_size if trace.exists() else 0
        started = time.monotonic()
        response = {}
        failure = ''
        status = 0
        try:
            req = request.Request(url, data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
            with request.urlopen(req, timeout=timeout) as stream:
                status = stream.status
                response = json.load(stream)
        except error.HTTPError as exc:
            status = exc.code
            failure = exc.read().decode(errors='replace')
        except (error.URLError, OSError, ValueError) as exc:
            failure = f'{type(exc).__name__}: {exc}'
        elapsed = time.monotonic() - started
        choice = (response.get('choices') or [{}])[0]
        if not failure and (response.get('error') or not choice.get('finish_reason') or response.get('model') != model):
            failure = 'invalid completion response contract'
        if not failure and (response.get('usage') or {}).get('prompt_tokens') != case['prompt_tokens_offline']:
            failure = 'backend prompt token count differs from prepared chat template'
        events = []
        deadline = time.monotonic() + 10
        while not failure:
            events = read_trace(trace, offset, str(response.get('id', '')))
            if method == 'main_only' or any(e.get('event') == 'request_summary' for e in events) or time.monotonic() >= deadline:
                break
            time.sleep(0.1)
        observed = coverage(method, events, int((response.get('usage') or {}).get('completion_tokens', 0)))
        if not failure and method != 'main_only' and observed['canonical_match'] is not True:
            failure = 'missing or mismatched canonical ledger evidence'
        write_json(destination, {'case_id': case['case_id'], 'cohort': cohort, 'method': method,
                                 'manifest_sha256': manifest_info['sha256'], 'request': payload,
                                 'response': response, 'http_status': status, 'error': failure,
                                 'duration_s': elapsed, 'coverage': observed, 'trace_events': events})
        failures += bool(failure) or not observed['method_exercised']
        print(json.dumps({'case_id': case['case_id'], 'method': method, 'error': failure,
                          'method_exercised': observed['method_exercised'], 'rollovers': observed['rollover_count']}, ensure_ascii=False), flush=True)
    return int(failures > 0)


def export_review(output: Path) -> None:
    cases = {case['case_id']: case for case in json.loads((output / 'cases.json').read_text())}
    results = [json.loads(path.read_text()) for path in sorted((output / 'responses').glob('*.json'))]
    if not results:
        raise ValueError('no model outputs collected; cannot create a scored-answer packet')
    random.Random(20260907).shuffle(results)
    rows, key, sections = [], [], []
    for i, result in enumerate(results, 1):
        answer_id = f'A{i:04d}'
        key.append({'answer_id': answer_id, 'case_id': result['case_id'], 'method': result['method'],
                    'error': result['error'], 'coverage': result['coverage']})
        if result['error']:
            continue
        case = cases[result['case_id']]
        choice = result['response']['choices'][0]
        content = choice.get('message', {}).get('content') or ''
        rows.append({'answer_id': answer_id, 'case_id': result['case_id'], **{score: '' for score in SCORES},
                     'flags': '', 'notes': '', 'reviewer': ''})
        prompt = '\n\n'.join(m['role'] + ':\n' + m['content'] for m in case['messages'])
        sections.append(f'<article><h2>{answer_id} · {html.escape(result["case_id"])}</h2>'
                        f'<p>评审重点：{html.escape(case["focus"])}</p><details><summary>完整输入</summary><pre>{html.escape(prompt)}</pre></details>'
                        f'<p>结束原因：{html.escape(str(choice.get("finish_reason")))}</p><pre>{html.escape(content)}</pre></article>')
    review = output / 'review'
    review.mkdir(exist_ok=True)
    with (review / 'scores.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['answer_id', 'case_id', *SCORES, 'flags', 'notes', 'reviewer'])
        writer.writeheader()
        writer.writerows(rows)
    (review / 'answers.html').write_text('<!doctype html><meta charset="utf-8"><title>人工质量评测</title>'
        '<style>body{max-width:1000px;margin:40px auto;font:16px sans-serif}pre{white-space:pre-wrap;line-height:1.6}article{border-top:1px solid #bbb;padding:24px 0}</style>'
        '<h1>人工质量评测</h1><p>每项1–5分；未评分留空。关注事实准确、领域帮助、指令遵循、不确定性与连续性。flags可填幻觉、遗漏、重复、裁剪标记泄漏、截断。不要把生成结果视为真实作业规程。</p>'
        + ''.join(sections), encoding='utf-8')
    write_json(output / 'private-answer-key.json', key)
    expected = sum(len(case['methods']) for case in cases.values())
    write_json(output / 'coverage.json', {'expected': expected, 'collected': len(results), 'reviewable': len(rows),
                                       'errors': sum(bool(r['error']) for r in results),
                                       'unexercised': sum(not r['coverage']['method_exercised'] for r in results)})
    print(json.dumps({'review': str(review), 'reviewable': len(rows), 'expected': expected}))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'collect', 'export'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/local.yaml'))
    parser.add_argument('--dataset', type=Path, default=Path('tests/validation/data/human_quality_prompts.json'))
    parser.add_argument('--cohort', choices=('controlled', 'native_long'), default='controlled')
    parser.add_argument('--method', choices=METHODS, default='main_only')
    parser.add_argument('--timeout-s', type=float, default=300)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.config, args.dataset, args.output)
    elif args.action == 'collect':
        return collect(args.output, args.cohort, args.method, args.timeout_s)
    else:
        export_review(args.output)
    return 0
