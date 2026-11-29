"""Exercise real JSON/SSE cancellation and physical cleanup acknowledgements."""
import argparse
import asyncio
import json
import math
from pathlib import Path
import time
import uuid

import httpx


def request_body(route, stream, long_prompt=False):
    text = (' hello' * 8192 if long_prompt else 'Count the integers from 1 to 1000, one per line.')
    payload = {'model': 'dsx-fusion', 'stream': stream}
    if route == '/v1/responses':
        payload.update(input=text, max_output_tokens=128, store=False)
    else:
        payload.update(messages=[{'role': 'user', 'content': text}], max_tokens=128)
    return payload


async def exercise(client, index, *, batch=False):
    route = ['/v1/chat/completions', '/v1/responses', '/v1/messages'][index % 3]
    stream, disconnect, prefill = index % 2 == 0, (index // 2) % 2 == 0, index % 10 == 0
    if batch:
        route, stream, disconnect, prefill = '/v1/completions', True, True, False
    body = request_body(route, stream, prefill)
    if batch:
        body.pop('messages')
        body.update(prompt=['Count the integers from 1.', 'Count the integers from 2.'], ignore_eos=True)
    rid = 'cancel-probe-' + uuid.uuid4().hex
    headers = {'X-Request-Id': rid}
    started, token = asyncio.Event(), asyncio.Event()
    events = []
    report = {'request_id': rid, 'route': route, 'stream': stream,
              'disconnect': disconnect, 'prefill': prefill}

    async def generate():
        started.set()
        if not stream:
            response = await client.post(route, json=body, headers=headers)
            if response.status_code != 409:
                raise RuntimeError(f'unexpected generation status {response.status_code}')
            report['http_status'] = response.status_code
            return
        async with client.stream('POST', route, json=body, headers=headers) as response:
            report['http_status'] = response.status_code
            if response.status_code == 409 and prefill and not disconnect:
                return
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith('data: '):
                    events.append(line[6:])
                    if line[6:] != '[DONE]':
                        event = json.loads(line[6:])
                        has_text = any(c.get('delta', {}).get('content') or c.get('text') for c in event.get('choices', []))
                        has_text |= event.get('type') == 'response.output_text.delta'
                        has_text |= bool(event.get('delta', {}).get('text')) if isinstance(event.get('delta'), dict) else False
                        if has_text:
                            token.set()

    task = asyncio.create_task(generate())
    await started.wait()
    if stream and not prefill:
        waiter = asyncio.create_task(token.wait())
        done, _ = await asyncio.wait((waiter, task), timeout=120, return_when=asyncio.FIRST_COMPLETED)
        waiter.cancel()
        if task in done:
            await task
            raise RuntimeError(f'request finished before first content event: {report}')
        if not done:
            task.cancel()
            raise RuntimeError('first token timeout')
    else:
        await asyncio.sleep(.5)
    start = time.perf_counter()
    if disconnect:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    else:
        response = await client.post(f'/v1/requests/{rid}/cancel')
        response.raise_for_status()
        report['accepted'] = response.json()
    while time.perf_counter() - start < 20:
        response = await client.get(f'/v1/requests/{rid}')
        response.raise_for_status()
        state = response.json()
        if state['cleanup_acknowledged'] and state['transport_closed']:
            report['cleanup_s'] = time.perf_counter() - start
            report['final'] = state
            break
        await asyncio.sleep(.05)
    else:
        raise RuntimeError(f'physical cleanup not acknowledged: {state}')
    if not task.cancelled():
        await asyncio.wait_for(task, 3)
    report['success_marker_after_cancel'] = any(
        e == '[DONE]' or json.loads(e).get('type') in ('response.completed', 'message_stop')
        for e in events)
    assert not report['success_marker_after_cancel'], report
    assert report['final']['status'] == 'cancelled', report
    return report


async def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    async with httpx.AsyncClient(base_url=args.endpoint, timeout=180) as client:
        for index in range(args.iterations):
            report = await exercise(client, index)
            records.append(report)
            (args.output / 'results.json').write_text(json.dumps(records, indent=2) + '\n')
            print(json.dumps(report), flush=True)
            if index % 10 == 9:
                result = await client.post('/v1/chat/completions', json={
                    'model': 'dsx-fusion', 'messages': [{'role': 'user', 'content': 'Say OK.'}], 'max_tokens': 8})
                result.raise_for_status()
                assert result.json()['choices'], result.text
        summary = summarize(records)
        (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary), flush=True)


def summarize(records):
    times = sorted(record['cleanup_s'] for record in records)
    return {'iterations': len(times), 'status': 'passed', 'max_cleanup_s': times[-1],
            'p95_cleanup_s': times[math.ceil(.95 * len(times)) - 1]}


async def queued_isolation(args):
    """Cancel a waiting request while the first request continues normally."""
    args.output.mkdir(parents=True, exist_ok=False)
    async with httpx.AsyncClient(base_url=args.endpoint, timeout=180) as client:
        first_id, second_id = ('queue-' + uuid.uuid4().hex for _ in range(2))
        first_body = request_body('/v1/chat/completions', False)
        first_body['ignore_eos'] = True
        first = asyncio.create_task(client.post('/v1/chat/completions', json=first_body,
                                               headers={'X-Request-Id': first_id}))
        await asyncio.sleep(.2)
        second = asyncio.create_task(client.post('/v1/chat/completions',
            json=request_body('/v1/chat/completions', False), headers={'X-Request-Id': second_id}))
        await asyncio.sleep(.2)
        start = time.perf_counter()
        (await client.post(f'/v1/requests/{second_id}/cancel')).raise_for_status()
        while time.perf_counter() - start < 20:
            response = await client.get(f'/v1/requests/{second_id}')
            response.raise_for_status()
            state = response.json()
            if state['cleanup_acknowledged']:
                break
            await asyncio.sleep(.05)
        else:
            raise RuntimeError(f'queued cleanup not acknowledged: {state}')
        cleanup_s = time.perf_counter() - start
        cancelled = await second
        survivor = await first
        survivor.raise_for_status()
        assert cancelled.status_code == 409, cancelled.text
        assert survivor.json()['usage']['completion_tokens'] == 128, survivor.text
        report = {'status': 'passed', 'cancelled_request_id': second_id, 'survivor_request_id': first_id,
                  'cleanup': state, 'cleanup_s': cleanup_s,
                  'survivor': survivor.json()}
        (args.output / 'queued-isolation.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report), flush=True)


async def batch_disconnect(args):
    args.output.mkdir(parents=True, exist_ok=False)
    async with httpx.AsyncClient(base_url=args.endpoint, timeout=180) as client:
        report = await exercise(client, 0, batch=True)
        (args.output / 'batch-disconnect.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint', default='http://127.0.0.1:18130')
    parser.add_argument('--iterations', type=int, default=100)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--queued-isolation', action='store_true')
    mode.add_argument('--batch-disconnect', action='store_true')
    args = parser.parse_args()
    procedure = batch_disconnect if args.batch_disconnect else queued_isolation if args.queued_isolation else run
    asyncio.run(procedure(args))


if __name__ == '__main__':
    main()
