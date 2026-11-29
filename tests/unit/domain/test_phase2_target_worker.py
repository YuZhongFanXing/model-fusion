from __future__ import annotations

from types import SimpleNamespace
import unittest

from mm_infer.domain.dual_vllm_worker import (
    _scheduler_cache_stats,
    _scheduler_target_progress,
)


class _FakeScheduler:
    def __init__(self) -> None:
        self.requests = {
            "req-a": SimpleNamespace(
                prefill_stats=SimpleNamespace(
                    num_local_cached_tokens=7,
                    num_external_cached_tokens=3,
                )
            )
        }

    def get_request_target_progress(self, request_id: str):  # noqa: ANN201
        return {
            "num_computed_tokens": 10,
            "progress_epoch": 2,
            "target_epoch": 4,
            "target_reached": True,
        }


class Phase2TargetWorkerTest(unittest.TestCase):
    def setUp(self) -> None:
        scheduler = _FakeScheduler()
        self.engine = SimpleNamespace(
            engine_core=SimpleNamespace(
                engine_core=SimpleNamespace(scheduler=scheduler)
            )
        )

    def test_reports_scheduler_progress_without_inference(self) -> None:
        progress = _scheduler_target_progress(self.engine, ("req-a",))

        self.assertEqual(progress["req-a"]["num_computed_tokens"], 10)
        self.assertEqual(progress["req-a"]["progress_epoch"], 2)

    def test_reports_independent_cache_counters(self) -> None:
        stats = _scheduler_cache_stats(
            self.engine,
            ("req-a",),
            prefix_cache_enabled=True,
        )

        self.assertEqual(stats["req-a"]["num_local_cached_tokens"], 7)
        self.assertEqual(stats["req-a"]["num_external_cached_tokens"], 3)
        self.assertTrue(stats["req-a"]["prefix_cache_enabled"])


if __name__ == "__main__":
    unittest.main()
