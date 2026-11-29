from __future__ import annotations

import os
import unittest


class RouteGuardTest(unittest.TestCase):
    def _call(self, **kwargs):
        from mm_infer.main.route_guard import should_route_to_domain

        return should_route_to_domain(**kwargs)

    def test_skip_prefix_check_env_returns_true(self) -> None:
        os.environ["MM_INFER_PHASE1_DOMAIN_ROUTE_SKIP_PREFIX_CHECK"] = "1"
        try:
            result = self._call(
                request_id="req-1",
                prompt_token_ids=[1, 2, 3],
            )
            self.assertTrue(result)
        finally:
            del os.environ["MM_INFER_PHASE1_DOMAIN_ROUTE_SKIP_PREFIX_CHECK"]

    def test_gateway_main_route_bypasses_domain_even_when_skip_enabled(self) -> None:
        os.environ["MM_INFER_PHASE1_DOMAIN_ROUTE_SKIP_PREFIX_CHECK"] = "1"
        try:
            self.assertFalse(
                self._call(
                    request_id="chatcmpl-mm-main-123",
                    prompt_token_ids=[1, 2, 3],
                )
            )
        finally:
            del os.environ["MM_INFER_PHASE1_DOMAIN_ROUTE_SKIP_PREFIX_CHECK"]

    def test_gateway_domain_route_precedes_static_filters(self) -> None:
        self.assertTrue(
            self._call(
                request_id="chatcmpl-mm-domain-123",
                prompt_token_ids=[1, 2, 3],
                request_ids=["different-request"],
            )
        )

    def test_request_ids_allowlist_match(self) -> None:
        result = self._call(
            request_id="req-allowed",
            prompt_token_ids=[1, 2, 3],
            request_ids=["req-allowed", "req-other"],
        )
        self.assertTrue(result)

    def test_request_ids_allowlist_no_match(self) -> None:
        result = self._call(
            request_id="req-blocked",
            prompt_token_ids=[1, 2, 3],
            request_ids=["req-allowed"],
        )
        self.assertFalse(result)

    def test_prompt_prefix_match(self) -> None:
        result = self._call(
            request_id="req-1",
            prompt_token_ids=[10, 20, 30, 40],
            prompt_prefix_token_ids=[10, 20],
        )
        self.assertTrue(result)

    def test_prompt_prefix_mismatch(self) -> None:
        result = self._call(
            request_id="req-1",
            prompt_token_ids=[99, 20, 30],
            prompt_prefix_token_ids=[10, 20],
        )
        self.assertFalse(result)

    def test_prompt_prefix_with_none_token_ids_returns_false(self) -> None:
        result = self._call(
            request_id="req-1",
            prompt_token_ids=None,
            prompt_prefix_token_ids=[10, 20],
        )
        self.assertFalse(result)

    def test_no_filters_returns_true(self) -> None:
        result = self._call(
            request_id="req-1",
            prompt_token_ids=[1, 2],
        )
        self.assertTrue(result)

    def test_empty_request_ids_list_falls_through(self) -> None:
        result = self._call(
            request_id="req-1",
            prompt_token_ids=[1, 2],
            request_ids=[],
        )
        self.assertTrue(result)

    def test_empty_prefix_falls_through(self) -> None:
        result = self._call(
            request_id="req-1",
            prompt_token_ids=[1, 2],
            prompt_prefix_token_ids=[],
        )
        self.assertTrue(result)


if __name__ == "__main__":
    unittest.main()
