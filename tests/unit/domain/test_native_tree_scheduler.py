"""CPU contracts against installed compact vLLM scheduler; no GPU or models."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from vllm.config import CacheConfig, ObservabilityConfig, ParallelConfig, SchedulerConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from mm_infer.vllm_bridge.evolving_tree_kv import EvolvingTreeKV
from mm_infer.vllm_bridge.external_tree_state import commit_retained_tree, retire_tree_step

TREE = [11, 21, 12, 22]


def make_scheduler():
    init_none_hash(sha256)
    config = SimpleNamespace(
        scheduler_config=SchedulerConfig(
            max_num_seqs=4, max_num_batched_tokens=128, max_model_len=128,
            enable_chunked_prefill=True, async_scheduling=False, is_encoder_decoder=False),
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
        model_config=SimpleNamespace(is_encoder_decoder=False, max_model_len=128,
                                     enable_return_routed_experts=False),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=4, use_external_tree=lambda: True,
            use_eagle=lambda: False, uses_draft_model=lambda: False),
        parallel_config=ParallelConfig(), observability_config=ObservabilityConfig(),
        lora_config=None, kv_events_config=None, kv_transfer_config=None,
        ec_transfer_config=None)
    config.cache_config.num_gpu_blocks = 32
    kv = KVCacheConfig(num_blocks=32, kv_cache_tensors=[], kv_cache_groups=[
        KVCacheGroupSpec(['layer'], FullAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32))])
    return Scheduler(vllm_config=config, kv_cache_config=kv, block_size=16,
        structured_output_manager=SimpleNamespace(should_advance=lambda request: False),
        mm_registry=SimpleNamespace(supports_multimodal_inputs=lambda model: False))


def add(scheduler, rid, length):
    params = SamplingParams(max_tokens=64, ignore_eos=True, detokenize=False)
    params.update_from_generation_config({}, 127)
    request = Request(request_id=rid, prompt_token_ids=[3] * length,
        sampling_params=params, pooling_params=None,
        block_hasher=get_request_block_hasher(16, sha256))
    scheduler.add_request(request)
    return request


def target(scheduler, request, maximum, *, eligible=True, proposal=None):
    old = scheduler._mm_infer_request_targets.get(request.request_id)
    epoch = 1 if old is None else old.target_epoch + 1
    scheduler.set_request_target(request.request_id, maximum, eligible, epoch, proposal)


def finish_empty(scheduler, output):
    ids = list(output.num_scheduled_tokens)
    scheduler.update_from_output(output, ModelRunnerOutput(
        req_ids=ids, req_id_to_index={rid: i for i, rid in enumerate(ids)},
        sampled_token_ids=[[] for _ in ids]))


def warm(scheduler, request):
    target(scheduler, request, request.num_tokens - 1)
    if request.num_tokens > 1:
        output = scheduler.schedule()
        assert output.num_scheduled_tokens == {request.request_id: request.num_tokens - 1}
        assert not output.scheduled_spec_decode_tokens
        finish_empty(scheduler, output)
    target(scheduler, request, request.num_computed_tokens, eligible=False)


def arm(scheduler, request, proposal=TREE):
    target(scheduler, request, request.num_tokens + len(proposal), proposal=proposal)


def runner_state(scheduler, requests):
    from vllm.v1.worker.gpu_input_batch import CachedRequestState
    cached = {request.request_id: CachedRequestState(
        req_id=request.request_id, prompt_token_ids=list(request.prompt_token_ids),
        mm_features=[], sampling_params=request.sampling_params, pooling_params=None,
        generator=None, block_ids=scheduler.kv_cache_manager.get_block_ids(request.request_id),
        num_computed_tokens=request.num_tokens - 1, output_token_ids=[],
    ) for request in requests}
    ids = [request.request_id for request in requests]
    batch = SimpleNamespace(
        req_id_to_index={rid: index for index, rid in enumerate(ids)},
        num_computed_tokens_cpu=np.array([r.num_tokens - 1 for r in requests]),
        spec_token_ids=[list(TREE) for _ in requests],
        token_ids_cpu=np.zeros((len(ids), 128), dtype=np.int32),
        is_token_ids=np.zeros((len(ids), 128), dtype=bool),
        num_tokens_no_spec=np.array([r.num_tokens for r in requests]), vocab_size=128)
    runner = SimpleNamespace(requests=cached, input_batch=batch,
        max_model_len=128, kv_caches=[torch.zeros((2, 32, 16, 1, 1))],
        _external_tree_kv={})
    executor = type('UniProcExecutor', (), {})()
    executor.driver_worker = SimpleNamespace(worker=SimpleNamespace(model_runner=runner))
    engine = SimpleNamespace(engine_core=SimpleNamespace(engine_core=SimpleNamespace(
        scheduler=scheduler, model_executor=executor)))
    return engine, runner


class NativeTreeSchedulerTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {'MM_INFER_PHASE2_SCHEDULER_TARGET_FENCE': '1',
                                       'VLLM_USE_V2_MODEL_RUNNER': '0'})
        env.start()
        self.addCleanup(env.stop)
        self.scheduler = make_scheduler()

    def test_first_tree_is_complete_at_real_depths(self):
        for length in (1, 2, 17):
            with self.subTest(length=length):
                scheduler = make_scheduler()
                request = add(scheduler, 'first', length)
                warm(scheduler, request)
                before = request.num_computed_tokens
                arm(scheduler, request)
                output = scheduler.schedule()
                self.assertEqual(output.num_scheduled_tokens, {'first': 5})
                self.assertEqual(output.scheduled_spec_decode_tokens, {'first': TREE})
                self.assertEqual(output.mm_infer_external_draft_request_ids, ('first',))
                self.assertEqual(request.num_computed_tokens, before + 5)
                self.assertEqual(request.status, RequestStatus.RUNNING)
                self.assertEqual(request.num_output_tokens, 0)

    def test_ragged_and_root_only_proposals_schedule_exact_rows(self):
        for proposal in ([11, 21, 12], []):
            with self.subTest(proposal=proposal):
                scheduler = make_scheduler()
                request = add(scheduler, 'exact', 3)
                warm(scheduler, request)
                arm(scheduler, request, proposal)
                output = scheduler.schedule()
                self.assertEqual(output.num_scheduled_tokens, {'exact': 1 + len(proposal)})
                self.assertEqual(output.scheduled_spec_decode_tokens, {'exact': proposal})
                self.assertEqual(output.mm_infer_external_draft_request_ids, ('exact',))

    def test_two_admissions_share_one_native_batch(self):
        requests = [add(self.scheduler, rid, 1) for rid in ('a', 'b')]
        for request in requests:
            warm(self.scheduler, request)
            arm(self.scheduler, request, [11, 21, 12])
        output = self.scheduler.schedule()
        self.assertEqual(output.num_scheduled_tokens, {'a': 4, 'b': 4})
        self.assertEqual(output.scheduled_spec_decode_tokens,
                         {'a': [11, 21, 12], 'b': [11, 21, 12]})

    def test_retirement_commit_and_extended_trunk_do_not_copy_kv(self):
        from mm_infer.vllm_bridge import resident_logits_hook
        scheduler = self.scheduler
        request = add(scheduler, 'a', 3)
        warm(scheduler, request)
        arm(scheduler, request, [11, 21, 12])
        output = scheduler.schedule()
        engine, runner = runner_state(scheduler, [request])
        finish_empty(scheduler, output)
        gate = SimpleNamespace(active=False, step_enabled=False, resolved_tokens={'a': ()})
        with patch.object(resident_logits_hook, '_ensure_direct_gate', return_value=gate):
            self.assertEqual(retire_tree_step(engine, ('a',), {'a': 2}), {'a': 2})
        target(scheduler, request, 2, eligible=False)
        state = EvolvingTreeKV()
        state.update_metadata(identity=(1, 3), paths=[(11, 12), (21,)], width=2,
                              tree_slots=range(4), include_root=True)
        runner._external_tree_kv['a'] = state
        before = runner.kv_caches[0].clone()
        self.assertEqual(commit_retained_tree(engine, 'a', 1, 3, (11, 12, 99)), 2)
        self.assertEqual(list(request.output_token_ids), [11, 12, 99])
        self.assertEqual(state.identity, (1, 6))
        self.assertFalse(state.nodes)
        self.assertTrue(torch.equal(runner.kv_caches[0], before))
        arm(scheduler, request, [11, 21, 12])
        next_tree = scheduler.schedule()
        self.assertEqual(next_tree.num_scheduled_tokens, {'a': 7})
        self.assertEqual(next_tree.scheduled_spec_decode_tokens, {'a': [11, 21, 12]})
        self.assertEqual(next_tree.scheduled_cached_reqs.num_computed_tokens, [2])

    def test_budget_admission_and_preemption_fail_closed(self):
        scheduler = self.scheduler
        request = add(scheduler, 'budget', 3)
        warm(scheduler, request)
        scheduler.max_num_scheduled_tokens = 3
        arm(scheduler, request, [11, 21, 12])
        with self.assertRaisesRegex(RuntimeError, 'one complete tree'):
            scheduler.schedule()
        blocks = scheduler.kv_cache_manager.get_block_ids('budget')
        with self.assertRaisesRegex(RuntimeError, 'KV preemption is forbidden'):
            scheduler._preempt_request(request, 0.0)
        self.assertEqual(scheduler.kv_cache_manager.get_block_ids('budget'), blocks)

    def test_invalid_targets_fail_before_model_step(self):
        for kind in ('wrong-fence', 'context-limit', 'no-root'):
            with self.subTest(kind=kind):
                scheduler = make_scheduler()
                request = add(scheduler, 'bad', 3)
                warm(scheduler, request)
                maximum = request.num_tokens + len(TREE) + int(kind == 'wrong-fence')
                if kind == 'context-limit':
                    scheduler.max_model_len = maximum
                if kind == 'no-root':
                    request.num_computed_tokens = request.num_tokens + 1
                with self.assertRaisesRegex(RuntimeError, 'complete tree at the canonical root'):
                    target(scheduler, request, maximum, proposal=TREE)


if __name__ == '__main__':
    unittest.main()
