"""Bounded, incremental read model for content-free request visualization.

One index per Gateway process. Opaque handles are bearer capabilities issued only
with a generation response. No request listing or caller-supplied trace paths.
"""
from __future__ import annotations

import codecs
import copy
import hashlib
import json
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

VIEW_FIELDS = set('view_id subquery_id revision policy_id policy_version source_token_count domain_token_count domain_context_limit output_reserve safety_margin hard_next_token_guard prompt_budget canonical_start_index parent_view_id source_output_token_count source_kind kept_spans omitted_spans'.split())
FIELDS = VIEW_FIELDS | set('response_id accepted decision error_code reason previous_view_id next_view_id canonical_index canonical_end_index final_token_count step_id dispatch_id route_type status committed_token_count duration_ms final_error_code main_prompt_token_count'.split())
EVENTS = {'request_identity', 'prompt_view_built', 'prompt_view_build_decision', 'subquery_rollover', 'canonical_commit', 'lifecycle_open', 'lifecycle_route_skipped', 'lifecycle_abort', 'lifecycle_finish', 'request_summary', 'request_error', 'versioned_async_batch_entry_error'}


class RequestIndex:
    def __init__(self, path: str | Path, *, max_requests: int = 512,
                 max_events: int = 2048, ttl_s: float = 3600):
        self.path = Path(path)
        self.max_requests, self.max_events, self.ttl_s = max_requests, max_events, ttl_s
        self.run_id = uuid.uuid4().hex
        self.generation = 0
        self.offset = 0
        self.file_id = None
        self.pending = b''
        self.anchor = b''
        self.discard_line = False
        self.records: OrderedDict[str, dict] = OrderedDict()
        self.handles: OrderedDict[str, dict] = OrderedDict()
        self.lock = threading.RLock()
        self.read_status = 'pending'
        self.parse_error_count = 0

    def _prune(self):
        now = time.monotonic()
        for mapping in (self.records, self.handles):
            for key in list(mapping):
                if now - mapping[key]['created'] > self.ttl_s:
                    del mapping[key]
            while len(mapping) > self.max_requests:
                mapping.popitem(last=False)

    def register(self, request_id: str, route: str) -> str:
        with self.lock:
            handle = uuid.uuid4().hex + uuid.uuid4().hex
            self.handles[handle] = dict(created=time.monotonic(), request_id=request_id,
                                        response_ids=[], route=route, status='running')
            self._prune()
            return handle

    def bind_response(self, handle: str, response_id: str):
        with self.lock:
            row = self.handles.get(handle)
            if row is not None and response_id not in row['response_ids'] and len(row['response_ids']) < 16:
                row['response_ids'].append(response_id)

    def finish(self, handle: str, status: str):
        with self.lock:
            if handle in self.handles:
                self.handles[handle]['status'] = status

    def ingest(self, raw: dict):
        if not isinstance(raw, dict) or raw.get('event') not in EVENTS:
            return
        rid = raw.get('request_id')
        if not isinstance(rid, str) or not rid:
            return
        row = self.records.setdefault(rid, dict(created=time.monotonic(), events=[],
            seen=set(), seq=0, dropped_count=0, response_id=None, views={}, identity={}, terminal=False, errors=[], decision=None, rollovers={}))
        data = {k: v for k, v in raw.items() if k in FIELDS}
        # Span values are copied as counts only; never forward arbitrary nested data.
        for name in ('kept_spans', 'omitted_spans'):
            if name in data:
                data[name] = [dict(start=s['start'], end=s['end']) for s in data[name]
                    if isinstance(s, dict) and isinstance(s.get('start'), int)
                    and isinstance(s.get('end'), int) and 0 <= s['start'] <= s['end']][:128]
        kind = raw['event']
        if kind == 'request_identity':
            row['response_id'] = data.get('response_id')
            row['identity'] = data
        if kind == 'prompt_view_built' and data.get('view_id'):
            row['views'][data['view_id']] = data
            while len(row['views']) > 128:
                del row['views'][next(iter(row['views']))]
        if kind == 'prompt_view_build_decision':
            row['decision'] = data
        if kind == 'subquery_rollover':
            row['rollovers'][data.get('next_view_id')] = data
            while len(row['rollovers']) > 128:
                del row['rollovers'][next(iter(row['rollovers']))]
        if kind in ('lifecycle_finish', 'lifecycle_abort'):
            row['terminal'] = True
        if data.get('error_code') or data.get('final_error_code') or kind == 'versioned_async_batch_entry_error':
            row['errors'] = (row['errors'] + [data])[-20:]
        fingerprint = hashlib.sha256(json.dumps([kind, data], sort_keys=True).encode()).hexdigest()
        if fingerprint in row['seen']:
            return
        row['seq'] += 1
        event = dict(event_id=fingerprint, seq=row['seq'], type=kind, data=data,
                     observed_at=raw.get('ts_s'), request_id=rid)
        row['events'].append(event)
        row['seen'].add(fingerprint)
        if len(row['events']) > self.max_events:
            old = row['events'].pop(0)
            row['seen'].discard(old['event_id'])
            row['dropped_count'] += 1
        self._prune()

    def refresh(self):
        """Read at most 4 MiB per query, retaining partial UTF-8/JSON lines."""
        try:
            with self.path.open('rb') as stream:
                stat = self.path.stat()
                identity = (stat.st_dev, stat.st_ino)
                stream.seek(max(0, self.offset - len(self.anchor)))
                changed = self.offset and stream.read(len(self.anchor)) != self.anchor
                if self.file_id is not None and (identity != self.file_id or stat.st_size < self.offset or changed):
                    self.offset, self.pending, self.anchor = 0, b'', b''
                    self.discard_line = False
                    self.generation += 1
                    # Preserve historical snapshots, but invalidate all old cursors.
                self.file_id = identity
                stream.seek(self.offset)
                chunk = stream.read(4 * 1024 * 1024)
                self.offset = stream.tell()
                stream.seek(max(0, self.offset - 64))
                self.anchor = stream.read(min(64, self.offset))
                self.read_status = 'catching_up' if self.offset < stat.st_size else 'ready'
            lines = (self.pending + chunk).split(b'\n')
            self.pending = lines.pop()
            for line in lines:
                if self.discard_line:
                    self.discard_line = False
                    continue
                try:
                    self.ingest(json.loads(line))
                except (ValueError, TypeError, KeyError):
                    self.read_status = 'partial'
                    self.parse_error_count += 1
            if len(self.pending) > 1024 * 1024:
                self.pending = b''
                self.discard_line = True
                self.parse_error_count += 1
                self.read_status = 'partial'
        except OSError:
            self.read_status = 'unavailable'
        self._prune()

    def _resolve(self, handle):
        self.refresh()
        owner = self.handles.get(handle)
        if owner is None:
            raise KeyError(handle)
        rows = [(rid, row) for rid, row in self.records.items()
                if row['response_id'] and row['response_id'] in owner['response_ids']]
        return owner, rows

    def snapshot(self, handle: str):
        with self.lock:
            owner, rows = self._resolve(handle)
            events = [e for _, row in rows for e in row['events']]
            views = [view for _, row in rows for view in row['views'].values()]
            views.sort(key=lambda v: v.get('canonical_start_index', 0))
            commits = [e['data'] for e in events if e['type'] == 'canonical_commit']
            commits.sort(key=lambda c: c['canonical_index'])
            rollovers = [r for _, row in rows for r in row['rollovers'].values()]
            decisions = [row['decision'] for _, row in rows if row['decision']]
            terminal = bool(rows) and all(row['terminal'] for _, row in rows)
            errors = [error for _, row in rows for error in row['errors']]
            dropped = sum(row['dropped_count'] for _, row in rows)
            end, contiguous = 0, bool(commits)
            for commit in commits:
                if commit['canonical_index'] != end:
                    contiguous = False
                end = max(end, commit['canonical_end_index'])
            # Multiple engine children are not silently combined into one output.
            ambiguous = len(rows) > 1
            coverage = dict(prompt_view='observed' if views else 'not_collected',
                commits='observed' if contiguous and not dropped and not ambiguous else 'partial' if commits else 'not_collected',
                engines='not_collected', speculative='not_collected')
            identities = [row['identity'] for _, row in rows if row['identity']]
            route = 'unknown'
            for event in events:
                if event['type'] == 'lifecycle_route_skipped':
                    route = 'main_only'
                elif event['type'] == 'lifecycle_open' and event['data'].get('accepted') is True:
                    route = 'domain'
            if any(d.get('decision') == 'main_only_fallback' for d in decisions):
                route = 'main_only_fallback'
            elif any(d.get('decision') == 'error' for d in decisions):
                route = 'rejected'
            return dict(schema_version=1, run_id=self.run_id, source='live',
                request_ids=dict(gateway=owner['request_id'], responses=owner['response_ids'], traces=[r for r, _ in rows]),
                generation_status=owner['status'], telemetry_status='unlinked' if not rows else 'partial' if dropped or ambiguous or not terminal or self.read_status != 'ready' else 'final',
                updated_at=time.time(), route=route, coverage=coverage, dropped_count=dropped,
                read_status=self.read_status, parse_error_count=self.parse_error_count,
                views=views, commits=commits, rollovers=rollovers, decisions=decisions,
                summary=dict(main_prompt_tokens=identities[0].get('main_prompt_token_count') if identities else None,
                    canonical_output_tokens=end if commits and not ambiguous else None,
                    output_verified=contiguous and not dropped and terminal and not ambiguous,
                    rollover_count=len(rollovers) if views or rollovers or route in ('main_only', 'main_only_fallback') else None, errors=errors),
                cursor=self._cursor(rows))

    def _cursor(self, rows):
        return f'{self.run_id}:{self.generation}:' + ','.join(f'{rid}={row["seq"]}' for rid, row in rows)

    def events(self, handle: str, cursor: str | None, limit: int = 200):
        with self.lock:
            _, rows = self._resolve(handle)
            previous = {}
            if cursor:
                prefix = f'{self.run_id}:{self.generation}:'
                if not cursor.startswith(prefix):
                    return dict(resync=True, events=[], next_cursor=self._cursor(rows))
                try:
                    previous = dict((k, int(v)) for k, v in (x.rsplit('=', 1) for x in cursor[len(prefix):].split(',') if x))
                except ValueError:
                    return dict(resync=True, events=[], next_cursor=self._cursor(rows))
            output = []
            positions = []
            for rid, row in rows:
                seq = previous.get(rid, 0)
                if seq > row['seq'] or row['events'] and seq < row['events'][0]['seq'] - 1:
                    return dict(resync=True, events=[], next_cursor=self._cursor(rows))
                selected = [e for e in row['events'] if e['seq'] > seq][:max(0, limit-len(output))]
                output.extend(selected)
                positions.append((rid, dict(seq=selected[-1]['seq'] if selected else seq)))
            return copy.deepcopy(dict(resync=False, events=output, next_cursor=self._cursor(positions)))


async def observe_stream(body, index: RequestIndex, handle: str):
    """Tap response IDs without buffering or changing the original SSE bytes."""
    decoder = codecs.getincrementaldecoder('utf-8')('replace')
    pending = ''
    from .run_log import event
    first_content = True
    first_tool = True
    frame_count = 0
    byte_count = 0
    status = 'aborted'
    try:
        async for chunk in body:
            byte_count += len(chunk) if isinstance(chunk, bytes) else len(chunk.encode("utf-8"))
            try:
                pending += decoder.decode(chunk) if isinstance(chunk, bytes) else chunk
                while '\n' in pending:
                    line, pending = pending.split('\n', 1)
                    if not line.startswith('data:'):
                        continue
                    data = line[5:].strip()
                    frame_count += 1
                    if data == '[DONE]':
                        if status != 'error':
                            status = 'finished'
                        continue
                    try:
                        value = json.loads(data)
                    except ValueError:
                        continue
                    if isinstance(value, dict):
                        if isinstance(value.get('id'), str):
                            index.bind_response(handle, value['id'])
                        kind = value.get("type")
                        choices = value.get("choices") or []
                        delta = value.get("delta") or {}
                        msg_delta = delta if isinstance(delta, dict) else {}
                        has_tool = (kind == "response.function_call_arguments.delta"
                                    or (value.get("content_block") or {}).get("type") == "tool_use"
                                    or any((c.get("delta") or {}).get("tool_calls") for c in choices))
                        if first_tool and has_tool:
                            event("first_tool_delta")
                            first_tool = False
                        if first_content and (has_tool or kind == "response.output_text.delta"
                                or msg_delta.get("text") or any(c.get("text") or
                                (c.get("delta") or {}).get("content") for c in choices)):
                            event("first_content")
                            first_content = False
                        if value.get('error') or kind in ('response.failed', 'error', 'response.incomplete'):
                            status = 'error'
                        elif kind in ('response.completed', 'message_stop') and status != 'error':
                            status = 'finished'
                if len(pending) > 262144:
                    pending = ''
            except Exception:
                # Observation must never break the generation stream.
                pending = ''
            yield chunk
    finally:
        event("stream_terminal", outcome=status, sse_frames=frame_count, stream_bytes=byte_count)
        index.finish(handle, status)
        close = getattr(body, 'aclose', None)
        if close is not None:
            await close()
