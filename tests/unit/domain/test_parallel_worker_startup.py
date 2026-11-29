from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from mm_infer.domain.dual_vllm_worker import DualVllmWorker
from mm_infer.domain.resident_candidate_runner import ResidentCandidateTrigger


class _FakeWorker:
    def __init__(self, name: str) -> None:
        self.name = name
        self.vocab_size = 32
        self.pid = 100 if name == "base" else 101
        self.close = mock.Mock()


class _FakePendingWorker:
    def __init__(
        self,
        name: str,
        events: list[str],
        *,
        error: Exception | None = None,
    ) -> None:
        self.name = name
        self.events = events
        self.error = error
        self.worker = _FakeWorker(name)
        self.close = mock.Mock(side_effect=lambda: events.append(f"close:{name}"))

    def wait_ready(self, *, timeout_s: float = 900.0) -> _FakeWorker:
        del timeout_s
        self.events.append(f"wait:{self.name}")
        if self.error is not None:
            raise self.error
        return self.worker


class ParallelWorkerStartupTest(unittest.TestCase):
    def _trigger(
        self,
        trace_path: Path,
        *,
        base_device: str = "base-device",
        domain_device: str = "domain-device",
    ) -> ResidentCandidateTrigger:
        return ResidentCandidateTrigger(
            base_model="base-model",
            domain_model="domain-model",
            trace_path=trace_path,
            capture_logprob_count=20,
            max_model_len=16,
            max_num_seqs=1,
            max_num_batched_tokens=8,
            base_gpu_memory_utilization=0.5,
            domain_gpu_memory_utilization=0.5,
            base_cuda_devices=base_device,
            domain_cuda_devices=domain_device,
            max_logprobs=20,
        )

    def test_launches_both_workers_before_waiting_for_readiness(self) -> None:
        events: list[str] = []
        pending_by_name = {
            name: _FakePendingWorker(name, events) for name in ("base", "domain")
        }

        def launch(config):  # noqa: ANN001, ANN202
            events.append(f"launch:{config.name}")
            return pending_by_name[config.name]

        with tempfile.TemporaryDirectory() as temp_dir:
            trigger = self._trigger(Path(temp_dir) / "trace.jsonl")
            try:
                with mock.patch.object(DualVllmWorker, "launch", side_effect=launch):
                    trigger.preload()
            finally:
                trigger.close()

        self.assertEqual(events[:2], ["launch:base", "launch:domain"])
        self.assertCountEqual(events[2:4], ["wait:base", "wait:domain"])

    def test_allows_two_workers_to_share_one_physical_device(self) -> None:
        events: list[str] = []
        pending_by_name = {
            name: _FakePendingWorker(name, events) for name in ("base", "domain")
        }

        def launch(config):  # noqa: ANN001, ANN202
            self.assertEqual(config.device_selector, "1")
            self.assertEqual(config.gpu_memory_utilization, 0.5)
            events.append(f"launch:{config.name}")
            return pending_by_name[config.name]

        with tempfile.TemporaryDirectory() as temp_dir:
            trigger = self._trigger(
                Path(temp_dir) / "trace.jsonl",
                base_device="1",
                domain_device="1",
            )
            try:
                with mock.patch.object(DualVllmWorker, "launch", side_effect=launch):
                    trigger.preload()
            finally:
                trigger.close()

        self.assertEqual(
            events,
            ["launch:base", "wait:base", "launch:domain", "wait:domain"],
        )

    def test_failed_parallel_load_closes_ready_peer_and_pending_processes(self) -> None:
        events: list[str] = []
        base = _FakePendingWorker("base", events)
        domain = _FakePendingWorker(
            "domain",
            events,
            error=RuntimeError("domain load failed"),
        )
        pending_by_name = {"base": base, "domain": domain}

        with tempfile.TemporaryDirectory() as temp_dir:
            trigger = self._trigger(Path(temp_dir) / "trace.jsonl")
            try:
                with mock.patch.object(
                    DualVllmWorker,
                    "launch",
                    side_effect=lambda config: pending_by_name[config.name],
                ):
                    with self.assertRaisesRegex(RuntimeError, "domain load failed"):
                        trigger.preload()
            finally:
                trigger.close()

        base.worker.close.assert_called_once_with()
        base.close.assert_called_once_with()
        domain.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
