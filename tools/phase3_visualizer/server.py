#!/usr/bin/env python3
"""Read-only browser for Phase 3 visualization JSONL."""

import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

SCHEMA = "phase3.visualization.v1"
STATIC_FILES = {"/": ("index.html", "text/html; charset=utf-8"),
                "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                "/styles.css": ("styles.css", "text/css; charset=utf-8")}


class TraceError(ValueError):
    pass


def _object(value, context):
    if not isinstance(value, dict):
        raise TraceError(f"{context} must be an object")
    return value


def _text(value, context):
    if not isinstance(value, str) or not value:
        raise TraceError(f"{context} must be a nonempty string")


def _determination(event):
    value = event.get("determination")
    if type(value) is not int or value < 0:
        raise TraceError("determination must be a nonnegative integer")
    return value


def _validate_payload(event):
    if not isinstance(event.get("main_prefix"), str):
        raise TraceError("main_prefix must be a string")
    viz = _object(event.get("visualization"), "visualization")
    if not isinstance(viz.get("rounds"), list):
        raise TraceError("visualization.rounds must be an array")
    for index, round_ in enumerate(viz["rounds"]):
        round_ = _object(round_, f"rounds[{index}]")
        if not isinstance(round_.get("beams"), list):
            raise TraceError(f"rounds[{index}].beams must be an array")
        for beam in round_["beams"]:
            _object(beam, f"rounds[{index}].beam")
    dist = _object(event.get("distribution"), "distribution")
    arrays = [dist.get(key) for key in ("token_ids", "domain_logprobs", "base_logprobs")]
    if not all(isinstance(items, list) for items in arrays) or len({len(items) for items in arrays}) != 1:
        raise TraceError("distribution arrays must be present and equal-length")
    if any(type(token) is not int for token in arrays[0]):
        raise TraceError("distribution.token_ids must contain integers")
    if any(value is not None and (type(value) not in (float, int) or not math.isfinite(value))
           for values in arrays[1:] for value in values):
        raise TraceError("distribution logprobs must contain finite numbers or null")
    _object(event.get("metrics"), "metrics")


def _validate_commit(event):
    if type(event.get("main_token_id")) is not int:
        raise TraceError("main_token_id must be an integer")
    for field in ("main_piece", "current_main_text"):
        if not isinstance(event.get(field), str):
            raise TraceError(f"{field} must be a string")
    tokens = event.get("domain_tokens")
    if tokens is not None and (not isinstance(tokens, list) or any(type(token) is not int for token in tokens)):
        raise TraceError("domain_tokens must be an integer array or null")
    ids, pieces = event.get("main_token_ids"), event.get("main_pieces")
    if (not isinstance(ids, list) or not ids or any(type(token) is not int for token in ids)
            or not isinstance(pieces, list) or len(pieces) != len(ids)
            or any(not isinstance(piece, str) for piece in pieces)
            or ids[0] != event["main_token_id"] or pieces[0] != event["main_piece"]):
        raise TraceError("committed Main token arrays must be present and agree with first token")


def load_trace(path):
    """Reload the configured source; fail closed on every malformed/foreign line."""
    requests = {}
    try:
        with Path(path).open(encoding="utf-8") as stream:
            for line_number, raw in enumerate(stream, 1):
                if not raw.strip():
                    continue
                try:
                    event = json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
                    _object(event, "event")
                    if event.get("schema") != SCHEMA:
                        raise TraceError("legacy or unsupported schema (visualization trace required)")
                    kind = event.get("event")
                    if kind not in ("payload", "commit"):
                        raise TraceError("unsupported visualization event")
                    rid = event.get("request_id")
                    _text(rid, "request_id")
                    number = _determination(event)
                    state = requests.setdefault(rid, {"request_id": rid, "determinations": [], "_pending": {}})
                    pending = state["_pending"]
                    if kind == "payload":
                        _validate_payload(event)
                        if state["determinations"] and number <= state["determinations"][-1]["determination"]:
                            raise TraceError("payload determinations must increase per request")
                        step = {"determination": number, "main_prefix": event["main_prefix"],
                                "visualization": event["visualization"], "distribution": event["distribution"],
                                "metrics": event["metrics"], "commit": None}
                        state["determinations"].append(step)
                        pending[number] = step
                    else:
                        _validate_commit(event)
                        if number not in pending:
                            raise TraceError("commit has no matching uncommitted payload in this request")
                        step = pending.pop(number)
                        step["commit"] = {key: event[key] for key in
                                          ("main_token_id", "main_piece", "domain_tokens", "current_main_text")}
                        step["commit"]["main_token_ids"] = event["main_token_ids"]
                        step["commit"]["main_pieces"] = event["main_pieces"]
                except (ValueError, TypeError, KeyError) as exc:
                    raise TraceError(f"line {line_number}: {exc}") from exc
    except (OSError, UnicodeError) as exc:
        raise TraceError(f"cannot read visualization trace: {exc}") from exc
    for state in requests.values():
        state["status"] = "unfinished" if state.pop("_pending") else "complete"
        state["determination_count"] = len(state["determinations"])
        state["commit_count"] = sum(step["commit"] is not None for step in state["determinations"])
    return requests


def make_handler(trace_path):
    static_dir = Path(__file__).resolve().parent

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, data, content_type="application/json; charset=utf-8"):
            body = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            route = urlsplit(self.path).path
            if route in STATIC_FILES:
                filename, content_type = STATIC_FILES[route]
                self._send(200, (static_dir / filename).read_bytes(), content_type)
                return
            if route == "/api/health":
                self._send(200, {"schema": SCHEMA, "trace": str(trace_path)})
                return
            if route == "/api/requests" or route.startswith("/api/request/"):
                try:
                    requests = load_trace(trace_path)
                except TraceError as exc:
                    self._send(422, {"error": str(exc)})
                    return
                if route == "/api/requests":
                    self._send(200, {"schema": SCHEMA, "requests": [
                        {key: item[key] for key in ("request_id", "status", "determination_count", "commit_count")}
                        for item in requests.values()]})
                else:
                    rid = unquote(route[len("/api/request/"):])
                    if rid not in requests:
                        self._send(404, {"error": "request not found"})
                    else:
                        self._send(200, {"schema": SCHEMA, **requests[rid]})
                return
            self._send(404, {"error": "not found"})

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description="Serve Phase 3 trace visualizations only")
    parser.add_argument("--trace", type=Path, required=True, help="visualization JSONL trace to read")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args(argv)
    # A missing trace must not cause a server presenting empty / misleading samples.
    load_trace(args.trace)
    with ThreadingHTTPServer((args.host, args.port), make_handler(args.trace)) as server:
        print(f"Visualization at http://{args.host}:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
