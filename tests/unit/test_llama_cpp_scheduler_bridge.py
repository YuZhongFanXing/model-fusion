import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from mm_infer.llama_cpp.scheduler_bridge import LlamaCppSchedulerBridge


@unittest.skipUnless(importlib.util.find_spec("vllm"), "requires project vLLM environment")
class SchedulerBridgeTest(unittest.TestCase):
    def test_unsupported_sampling_constraints_are_not_silently_ignored(self):
        from vllm import SamplingParams
        LlamaCppSchedulerBridge.validate_sampling(SamplingParams(temperature=0))
        for kwargs in ({"temperature": 1}, {"temperature": 0, "min_tokens": 3},
                       {"temperature": 0, "repetition_penalty": 1.2},
                       {"temperature": 0, "allowed_token_ids": [1]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(NotImplementedError):
                LlamaCppSchedulerBridge.validate_sampling(SimpleNamespace(**kwargs))

    def test_partial_prefill_never_samples(self):
        worker = Mock()
        bridge = LlamaCppSchedulerBridge(worker)
        request = SimpleNamespace(req_id="r", prompt_token_ids=[1, 2, 3],
                                  mm_features=[], num_computed_tokens=0,
                                  sampling_params=SimpleNamespace(temperature=0))
        cached = SimpleNamespace(all_token_ids={}, req_ids=[], num_computed_tokens=[])
        batch = SimpleNamespace(finished_req_ids=set(), scheduled_spec_decode_tokens={},
                                scheduled_new_reqs=[request], scheduled_cached_reqs=cached,
                                num_scheduled_tokens={"r": 2})
        output = bridge.execute_model(batch)
        self.assertEqual(output.sampled_token_ids, [[]])
        worker.generate.assert_called_once_with([1, 2], max_tokens=0)
        worker.score_tokens.assert_not_called()
        worker.candidates.return_value = [{"token_id": 4}]
        batch.scheduled_new_reqs = []
        cached.req_ids = ["r"]
        cached.num_computed_tokens = [2]
        batch.num_scheduled_tokens = {"r": 1}
        output = bridge.execute_model(batch)
        self.assertEqual(output.sampled_token_ids, [[4]])
        worker.score_tokens.assert_called_once_with([1, 2, 3])
        self.assertEqual(bridge.prefixes["r"], [1, 2, 3, 4])
