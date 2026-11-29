from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest import mock

from vllm.v1.core.sched.scheduler import (
    Scheduler,
    _MMInferRequestTarget,
    _mm_infer_target_token_budget,
)
from vllm.v1.request import RequestStatus


class VllmSchedulerTargetFenceTest(unittest.TestCase):
    @staticmethod
    def scheduler(*, enabled: bool = True) -> Scheduler:
        scheduler = Scheduler.__new__(Scheduler)
        scheduler._mm_infer_target_fence_enabled = enabled
        scheduler._mm_infer_external_tree = False
        scheduler._mm_infer_request_targets = {}
        scheduler.requests = {
            "req-a": SimpleNamespace(
                num_computed_tokens=4,
                num_preemptions=0,
                prefill_stats=SimpleNamespace(
                    num_local_cached_tokens=2,
                    num_external_cached_tokens=0,
                ),
            )
        }
        return scheduler

    def test_budget_never_crosses_target_and_ineligible_is_not_scheduled(self) -> None:
        target = _MMInferRequestTarget(10, True, 1)

        self.assertEqual(_mm_infer_target_token_budget(target, 4, 20), 6)
        target.eligible = False
        self.assertEqual(_mm_infer_target_token_budget(target, 4, 20), 0)
        self.assertEqual(_mm_infer_target_token_budget(None, 4, 20), 20)

    def test_target_epoch_is_idempotent_and_rejects_stale_or_conflicting_data(self) -> None:
        scheduler = self.scheduler()

        first = scheduler.set_request_target("req-a", 10, True, 2)
        repeated = scheduler.set_request_target("req-a", 10, True, 2)

        self.assertEqual(first, repeated)
        with self.assertRaisesRegex(ValueError, "stale"):
            scheduler.set_request_target("req-a", 9, True, 1)
        with self.assertRaisesRegex(ValueError, "changed"):
            scheduler.set_request_target("req-a", 9, True, 2)

    def test_preempt_invalidates_authorization_and_advances_progress_epoch(self) -> None:
        scheduler = self.scheduler()
        scheduler.set_request_target("req-a", 10, True, 3)
        request = scheduler.requests["req-a"]
        request.request_id = "req-a"
        request.status = RequestStatus.RUNNING
        request.spec_token_ids = []
        scheduler.kv_cache_manager = SimpleNamespace(free=mock.Mock())
        scheduler.encoder_cache_manager = SimpleNamespace(free=mock.Mock())
        scheduler.waiting = SimpleNamespace(prepend_request=mock.Mock())
        scheduler.log_stats = False

        scheduler._preempt_request(request, 0.0)

        target = scheduler._mm_infer_request_targets["req-a"]
        self.assertFalse(target.eligible)
        self.assertEqual(target.progress_epoch, 1)
        self.assertEqual(target.minimum_target_epoch, 4)
        with self.assertRaisesRegex(ValueError, "stale"):
            scheduler.set_request_target("req-a", 10, True, 3)

    def test_clear_removes_target_and_disabled_api_fails_closed(self) -> None:
        scheduler = self.scheduler()
        scheduler.set_request_target("req-a", 10, True, 1)
        scheduler.clear_request_target("req-a")
        self.assertNotIn("req-a", scheduler._mm_infer_request_targets)

        disabled = self.scheduler(enabled=False)
        with self.assertRaisesRegex(RuntimeError, "disabled"):
            disabled.set_request_target("req-a", 10, True, 1)


if __name__ == "__main__":
    unittest.main()
