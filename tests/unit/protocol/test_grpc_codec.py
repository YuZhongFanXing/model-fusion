from __future__ import annotations

import unittest

from mm_infer.grpc.codec import cache_report_from_wire, cache_report_to_wire
from mm_infer.grpc.servicer import _open_response_to_wire
from mm_infer.protocol import (
    OpenRequestResponseMessage,
    PrefixCacheReport,
)


class GrpcCodecTest(unittest.TestCase):
    def test_open_response_wire_matches_protocol_without_legacy_dispatch(self) -> None:
        response = OpenRequestResponseMessage(
            accepted=True,
            request_id="req-a",
            domain_id="domain-a",
        )

        wire = _open_response_to_wire(response)

        self.assertTrue(wire.accepted)
        self.assertEqual(wire.request_id, "req-a")
        self.assertNotIn("dispatch_id", wire.DESCRIPTOR.fields_by_name)

    def test_cache_report_wire_round_trip_preserves_empty_salt_as_none(self) -> None:
        report = PrefixCacheReport(
            protocol_version=3,
            service_id="domain-a",
            request_id="req-a",
            tokenizer_id="tok",
            prompt_hash="abc",
            prompt_len=8,
            block_size=4,
            prefix_cache_enabled=True,
            num_local_cached_tokens=4,
            num_external_cached_tokens=0,
            cache_salt=None,
        )

        round_trip = cache_report_from_wire(cache_report_to_wire(report))

        self.assertEqual(round_trip, report)


if __name__ == "__main__":
    unittest.main()
