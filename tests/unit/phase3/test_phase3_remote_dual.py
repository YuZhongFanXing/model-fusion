import unittest

from mm_infer.phase3_validation import RemoteDualModelAdapter, SpecialSymbol


class _Connection:
    def __init__(self, responses, *, name="", events=None):
        self.responses = list(responses)
        self.sent = []
        self.name = name
        self.events = events

    def send(self, value):
        self.sent.append(value)
        if self.events is not None:
            self.events.append((self.name, "send", value["command"]))

    def recv(self):
        if self.events is not None:
            self.events.append((self.name, "recv", ""))
        return self.responses.pop(0)


class RemoteDualModelAdapterTest(unittest.TestCase):
    def test_combines_domain_and_base_rows_and_tracks_parallel_cost(self):
        events = []
        domain = _Connection(
            [
                {"status": "ok"},
                {
                    "rows": [[(1, 0.7), (2, 0.3)]],
                    "forward_calls": 2,
                    "forward_rows": 5,
                    "forward_seconds": 0.03,
                    "wall_seconds": 0.04,
                },
            ],
            name="domain",
            events=events,
        )
        base = _Connection(
            [
                {"status": "ok"},
                {
                    "rows": [[(1, 0.4), (2, 0.6)]],
                    "forward_calls": 2,
                    "forward_rows": 5,
                    "forward_seconds": 0.05,
                    "wall_seconds": 0.06,
                },
            ],
            name="base",
            events=events,
        )
        adapter = RemoteDualModelAdapter(
            domain,
            base,
            token_pieces={1: b"a", 2: b"b"},
            special_tokens={3: "EOS"},
        )

        adapter.set_prefix((10, 11), pad_token_id=0)
        rows = adapter.next_distributions([(1,)])

        self.assertEqual(rows, [({1: 0.7, 2: 0.3}, {1: 0.4, 2: 0.6})])
        self.assertEqual(adapter.forward_calls, 2)
        self.assertEqual(adapter.forward_rows, 5)
        self.assertEqual(adapter.forward_seconds, 0.05)
        self.assertEqual(adapter.domain_forward_seconds, 0.03)
        self.assertEqual(adapter.base_forward_seconds, 0.05)
        self.assertEqual(adapter.token_piece(1), b"a")
        self.assertEqual(adapter.token_piece(3), SpecialSymbol("EOS"))
        self.assertEqual(domain.sent[0]["command"], "set_prefix")
        self.assertEqual(domain.sent[1]["command"], "next")
        self.assertEqual(
            events,
            [
                ("domain", "send", "set_prefix"),
                ("base", "send", "set_prefix"),
                ("domain", "recv", ""),
                ("base", "recv", ""),
                ("domain", "send", "next"),
                ("base", "send", "next"),
                ("domain", "recv", ""),
                ("base", "recv", ""),
            ],
        )

    def test_rejects_worker_row_mismatch(self):
        domain = _Connection(
            [{"rows": [[(1, 1.0)]], "forward_calls": 1, "forward_rows": 1,
              "forward_seconds": 0.01, "wall_seconds": 0.01}]
        )
        base = _Connection(
            [{"rows": [], "forward_calls": 1, "forward_rows": 0,
              "forward_seconds": 0.01, "wall_seconds": 0.01}]
        )
        adapter = RemoteDualModelAdapter(
            domain, base, token_pieces={1: b"a"}
        )

        with self.assertRaisesRegex(ValueError, "different row counts"):
            adapter.next_distributions([()])

    def test_rejects_different_shared_tree_work(self):
        domain = _Connection(
            [{"rows": [[(1, 1.0)]], "forward_calls": 1, "forward_rows": 4,
              "forward_seconds": 0.01, "wall_seconds": 0.01}]
        )
        base = _Connection(
            [{"rows": [[(1, 1.0)]], "forward_calls": 2, "forward_rows": 4,
              "forward_seconds": 0.01, "wall_seconds": 0.01}]
        )
        adapter = RemoteDualModelAdapter(
            domain, base, token_pieces={1: b"a"}
        )

        with self.assertRaisesRegex(ValueError, "same shared tree work"):
            adapter.next_distributions([()])


if __name__ == "__main__":
    unittest.main()
