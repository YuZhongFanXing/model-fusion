"""Run real, locally configured coding clients against the fusion endpoint.

Each client owns an isolated temporary task. The server never executes tools.
Inspect events.log as well as the independently executed acceptance test.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time


PROMPT = ('Read calc.py and test_calc.py. Fix add, run python3 -m unittest -v, '
          'and report the observed test result. Work only in this directory. '
          'Use the available tools to perform the work.')


def command(name, workspace, output, endpoint, model):
    env = dict(os.environ)
    # The isolated inference interpreter must not leak into client shell tools.
    for key in ('PYTHONHOME', 'PYTHONPATH', 'VIRTUAL_ENV'):
        env.pop(key, None)
    if name == 'codex':
        env['MM_INFER_API_KEY'] = 'local-test'
        args = ['codex', '--no-daemon', 'exec', '--ignore-user-config', '--ephemeral',
                '--skip-git-repo-check', '--json', '-C', str(workspace), '-s', 'danger-full-access']
        options = [
            'approval_policy="never"', f'model={json.dumps(model)}', 'model_provider="fusion"',
            'model_providers.fusion={name="fusion",base_url=' + json.dumps(endpoint + '/v1')
            + ',wire_api="responses",env_key="MM_INFER_API_KEY",supports_websockets=false}',
            'model_context_window=256000', 'web_search="disabled"',
            'model_reasoning_effort="none"', 'model_reasoning_summary="none"',
            'features.shell_snapshot=false', 'features.multi_agent=false', 'features.goals=false',
        ]
        for option in options:
            args += ['-c', option]
        args += ['-o', str(output / 'last-message.txt'), PROMPT]
    elif name == 'claude':
        env.update(ANTHROPIC_BASE_URL=endpoint, ANTHROPIC_API_KEY='local-test',
                   ANTHROPIC_MODEL=model, ANTHROPIC_DEFAULT_HAIKU_MODEL=model,
                   CLAUDE_CONFIG_DIR=str(output / 'config'), MAX_THINKING_TOKENS='0',
                   CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1', ENABLE_TOOL_SEARCH='false')
        env.pop('ANTHROPIC_AUTH_TOKEN', None)
        args = ['claude', '--bare', '-p', PROMPT, '--model', model, '--output-format', 'stream-json',
                '--verbose', '--setting-sources', '', '--no-session-persistence',
                '--strict-mcp-config', '--mcp-config', '{"mcpServers":{}}',
                '--tools', 'Read,Edit,Write,Bash', '--allowedTools', 'Read,Edit,Write,Bash',
                '--settings', '{"alwaysThinkingEnabled":false}',
                '--system-prompt', 'You are a coding assistant. Use tools to complete the requested local task.']
    elif name == 'opencode':
        config = json.loads((Path(__file__).resolve().parents[2] / 'configs/opencode.json').read_text())
        provider = config['provider']['fusion']
        provider['options']['baseURL'] = endpoint + '/v1'
        provider['models'][model] = provider['models'].pop('dsx-fusion')
        config['model'] = 'fusion/' + model
        config_path = output / 'opencode.json'
        config_path.write_text(json.dumps(config, indent=2) + '\n')
        env.update(MM_INFER_API_KEY='local-test', OPENCODE_CONFIG=str(config_path),
                   OPENCODE_CONFIG_DIR=str(output / 'config'),
                   XDG_CONFIG_HOME=str(output / 'config'), XDG_DATA_HOME=str(output / 'data'),
                   XDG_CACHE_HOME=str(output / 'cache'))
        args = ['opencode', 'run', '--pure', '--dir', str(workspace), '--model', 'fusion/' + model,
                '--format', 'json', '--auto', PROMPT]
    else:
        raise ValueError(name)
    return args, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clients', nargs='+', choices=['codex', 'claude', 'opencode'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--endpoint', default='http://127.0.0.1:18130')
    parser.add_argument('--model', default='dsx-fusion')
    parser.add_argument('--timeout', type=int, default=900)
    args = parser.parse_args()
    failed = False
    for name in args.clients:
        output = args.output.resolve() / name
        output.mkdir(parents=True, exist_ok=False)
        workspace = Path(tempfile.mkdtemp(prefix=f'mm-infer-{name}-'))
        (workspace / 'calc.py').write_text('def add(a, b):\n    return a - b\n')
        (workspace / 'test_calc.py').write_text(
            'import unittest\nfrom calc import add\nclass AdditionTest(unittest.TestCase):\n'
            '    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n'
            '        self.assertEqual(add(-4, 3), -1)\n')
        argv, env = command(name, workspace, output, args.endpoint.rstrip('/'), args.model)
        version = subprocess.run([name, '--version'], capture_output=True, text=True, env=env).stdout.strip()
        report = {'client': name, 'version': version, 'workspace': str(workspace), 'args': argv}
        (output / 'invocation.json').write_text(json.dumps(report, indent=2) + '\n')
        start = time.perf_counter()
        with (output / 'events.log').open('w') as log:
            try:
                process = subprocess.run(argv, env=env, cwd=workspace, stdout=log, stderr=subprocess.STDOUT,
                                         timeout=args.timeout)
                report['exit_code'] = process.returncode
            except subprocess.TimeoutExpired:
                report['timed_out'] = True
        report['elapsed_s'] = time.perf_counter() - start
        check = subprocess.run(['python3', '-m', 'unittest', '-v'], env=env, cwd=workspace,
                               capture_output=True, text=True)
        report['test_exit_code'], report['test_output'] = check.returncode, check.stdout + check.stderr
        report['calc_py'] = (workspace / 'calc.py').read_text()
        report['status'] = 'passed' if report.get('exit_code') == 0 and check.returncode == 0 else 'failed'
        failed |= report['status'] != 'passed'
        (output / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(report, ensure_ascii=False), flush=True)
    raise SystemExit(int(failed))


if __name__ == '__main__':
    main()
