"""Tests for the sole Phase 3 visualization trace loader and read-only HTTP API."""

import importlib.util
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

SERVER_PATH = Path(__file__).with_name("server.py")
SPEC = importlib.util.spec_from_file_location("phase3_visualizer_server", SERVER_PATH)
SERVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SERVER)


def payload(rid, number):
    return {"schema": SERVER.SCHEMA, "event": "payload", "request_id": rid,
            "determination": number, "main_prefix": "hello",
            "visualization": {"rounds": [{"depth": 1, "beams": [{"id": "1", "mass": [0.8, 0.7]}],
                                            "ledgers": [{"committed": 0.4}]}]},
            "distribution": {"token_ids": [1, 2], "domain_logprobs": [-0.2, None],
                             "base_logprobs": [-0.1, -0.3]}, "metrics": {"forward_count": 1}}


def commit(rid, number):
    return {"schema": SERVER.SCHEMA, "event": "commit", "request_id": rid,
            "determination": number, "main_token_id": 1, "main_piece": "a",
            "main_token_ids": [1], "main_pieces": ["a"],
            "domain_tokens": [2], "current_main_text": "hello a"}


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "trace.jsonl"

    def write(self, *events):
        self.path.write_text("".join(json.dumps(event, allow_nan=False) + "\n" for event in events))

    def test_interleaved_requests_and_incomplete_step(self):
        self.write(payload("a", 0), payload("b", 0), commit("b", 0),
                   payload("a", 1), commit("a", 0))
        records = SERVER.load_trace(self.path)
        self.assertEqual(records["a"]["status"], "unfinished")
        self.assertEqual(records["a"]["commit_count"], 1)
        self.assertEqual(records["a"]["determinations"][1]["commit"], None)
        self.assertEqual(records["b"]["status"], "complete")
        self.assertEqual(records["b"]["determinations"][0]["visualization"]["rounds"][0]["beams"][0]["mass"], [0.8, 0.7])

    def test_multi_token_commit_preserved(self):
        event = commit("a", 0)
        event["main_token_ids"] = [1, 3]
        event["main_pieces"] = ["a", "b"]
        self.write(payload("a", 0), event)
        actual = SERVER.load_trace(self.path)["a"]["determinations"][0]["commit"]
        self.assertEqual(actual["main_token_ids"], [1, 3])
        self.assertEqual(actual["main_pieces"], ["a", "b"])
        event["main_pieces"] = ["wrong", "b"]
        self.write(payload("a", 0), event)
        with self.assertRaisesRegex(SERVER.TraceError, "must be present and agree"):
            SERVER.load_trace(self.path)
        event.pop("main_pieces")
        self.write(payload("a", 0), event)
        with self.assertRaisesRegex(SERVER.TraceError, "must be present"):
            SERVER.load_trace(self.path)
        event.pop("main_token_ids")
        self.write(payload("a", 0), event)
        with self.assertRaisesRegex(SERVER.TraceError, "must be present"):
            SERVER.load_trace(self.path)

    def test_empty_and_missing(self):
        self.write()
        self.assertEqual(SERVER.load_trace(self.path), {})
        self.path.unlink()
        with self.assertRaisesRegex(SERVER.TraceError, "cannot read"):
            SERVER.load_trace(self.path)

    def test_legacy_and_malformed_fail_closed(self):
        self.write({"event": "build_payload", "request_id": "old", "visualization": {"rounds": []}})
        with self.assertRaisesRegex(SERVER.TraceError, "line 1: legacy or unsupported schema"):
            SERVER.load_trace(self.path)
        self.path.write_text('{"schema": ')
        with self.assertRaisesRegex(SERVER.TraceError, "line 1"):
            SERVER.load_trace(self.path)

    def test_invalid_payload_and_commit(self):
        bad = payload("a", 0)
        bad["distribution"]["base_logprobs"] = []
        self.write(bad)
        with self.assertRaisesRegex(SERVER.TraceError, "equal-length"):
            SERVER.load_trace(self.path)
        self.write(commit("a", 0))
        with self.assertRaisesRegex(SERVER.TraceError, "matching uncommitted"):
            SERVER.load_trace(self.path)
        self.write(payload("a", 0), payload("a", 0))
        with self.assertRaisesRegex(SERVER.TraceError, "must increase"):
            SERVER.load_trace(self.path)
        bad = payload("a", 0)
        bad["visualization"]["rounds"] = [{"depth": 1}]
        self.write(bad)
        with self.assertRaisesRegex(SERVER.TraceError, "beams must be an array"):
            SERVER.load_trace(self.path)
        self.path.write_text(json.dumps(payload("a", 0)).replace("-0.2", "NaN") + "\n")
        with self.assertRaisesRegex(SERVER.TraceError, "line 1"):
            SERVER.load_trace(self.path)

    def test_http_only_known_routes_and_live_trace_reload(self):
        self.write(payload("r/1", 0))
        http = ThreadingHTTPServer(("127.0.0.1", 0), SERVER.make_handler(self.path))
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        url = f"http://127.0.0.1:{http.server_port}"
        def get(route):
            with urlopen(url + route) as response:
                return response.status, json.loads(response.read())
        self.assertEqual(get("/api/health")[0], 200)
        self.assertEqual(get("/api/requests")[1]["requests"][0]["status"], "unfinished")
        self.assertEqual(get("/api/request/r%2F1")[1]["request_id"], "r/1")
        self.write(payload("r/1", 0), commit("r/1", 0))
        self.assertEqual(get("/api/requests")[1]["requests"][0]["status"], "complete")
        with self.assertRaises(HTTPError) as err:
            get("/api/generate")
        self.assertEqual(err.exception.code, 404)
        with self.assertRaises(HTTPError) as err:
            get("/api/request/other")
        self.assertEqual(err.exception.code, 404)
        self.path.write_text('{bad json\n')
        with self.assertRaises(HTTPError) as err:
            get("/api/requests")
        self.assertEqual(err.exception.code, 422)


if __name__ == "__main__":
    unittest.main()
