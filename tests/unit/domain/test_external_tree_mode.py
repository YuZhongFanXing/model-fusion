"""Domain tree mode selects exact-shape compact graph dispatch; no token padding."""
import unittest
import json
import tempfile
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace

from mm_infer.domain.dual_vllm_worker import _domain_llm_kwargs
from mm_infer.domain.worker_process import WorkerConfig


def tree_config():
    return WorkerConfig(
        name='base', model='models/base', device_selector='1',
        max_model_len=1024, max_num_seqs=4, max_num_batched_tokens=1024,
        gpu_memory_utilization=0.32, tensor_parallel_size=1, max_logprobs=1,
        enable_prefix_caching=False, enforce_eager=False, project_root='/project',
        speculative_enabled=True, speculative_method='external_tree',
        num_speculative_tokens=16,
        speculative_token_tree=str([(c,) + (0,) * d for d in range(4) for c in range(4)]))


class ExternalTreeModeTest(unittest.TestCase):
    def test_downloaded_conditional_checkpoint_uses_text_decoder_without_export(self):
        with tempfile.TemporaryDirectory() as directory:
            config_file = Path(directory) / 'config.json'
            original = json.dumps({'model_type': 'qwen3_5',
                                   'architectures': ['Qwen3_5ForConditionalGeneration']})
            config_file.write_text(original)
            kwargs = _domain_llm_kwargs(replace(tree_config(), model=directory))
            self.assertEqual(kwargs['model'], directory)
            self.assertEqual(kwargs['hf_overrides'],
                             {'architectures': ['Qwen3_5ForCausalLM']})
            self.assertEqual(config_file.read_text(), original)

    def test_explicit_tree_mode_backend_and_exact_capture_sizes(self):
        kwargs = _domain_llm_kwargs(tree_config())
        self.assertIs(kwargs['language_model_only'], True)
        self.assertEqual(kwargs['speculative_config']['method'], 'external_tree')
        self.assertEqual(kwargs['attention_config'], {'backend': 'TREE_ATTN'})
        self.assertIs(kwargs['async_scheduling'], False)
        self.assertIs(kwargs['enforce_eager'], False)
        self.assertEqual(kwargs['compilation_config'], {
            'mode': 3, 'cudagraph_mode': 'FULL_AND_PIECEWISE',
            'cudagraph_capture_sizes': list(range(1, 21)) + [34, 51, 68]})

    def test_missing_layout_and_tp_requirements(self):
        with self.assertRaisesRegex(ValueError, 'explicit tree layout'):
            _domain_llm_kwargs(replace(tree_config(), speculative_token_tree=None))
        with self.assertRaisesRegex(ValueError, 'tensor_parallel_size=1'):
            _domain_llm_kwargs(replace(tree_config(), tensor_parallel_size=2))

    def test_capture_sizes_follow_configured_width_not_padded_bucket(self):
        config = replace(tree_config(), num_speculative_tokens=4, max_num_seqs=2,
                         speculative_token_tree=str([(i,) for i in range(4)]))
        sizes = _domain_llm_kwargs(config)['compilation_config']['cudagraph_capture_sizes']
        self.assertEqual(sizes, list(range(1, 9)) + [10])

    def test_eager_mode_omits_compilation_config(self):
        self.assertNotIn('compilation_config',
                         _domain_llm_kwargs(replace(tree_config(), enforce_eager=True)))

    def test_exact_graph_dispatch_and_no_replay_for_uncaptured_sizes(self):
        from vllm.config import CUDAGraphMode, CompilationConfig
        from vllm.v1.attention.backend import AttentionCGSupport
        from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher

        comp = _domain_llm_kwargs(tree_config())['compilation_config']
        sizes = comp['cudagraph_capture_sizes']
        config = CompilationConfig(mode=comp['mode'],
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=sizes)
        config.max_cudagraph_capture_size = sizes[-1]
        config.splitting_ops = list(config._attention_ops)
        config.use_inductor_graph_partition = False
        resolved = config.resolve_cudagraph_mode_and_sizes(
            AttentionCGSupport.UNIFORM_BATCH, 'TREE_ATTN', 17, 1,
            skip_spec_decode_rounding=True)
        self.assertEqual(resolved, CUDAGraphMode.FULL_AND_PIECEWISE)
        self.assertEqual(config.cudagraph_capture_sizes, sizes)
        vllm_config = SimpleNamespace(compilation_config=config,
            speculative_config=SimpleNamespace(num_speculative_tokens=16,
                                               use_external_tree=lambda: True),
            lora_config=None, scheduler_config=SimpleNamespace(max_num_seqs=4))
        dispatcher = CudagraphDispatcher(vllm_config)
        dispatcher.initialize_cudagraph_keys(resolved, 17)
        self.assertEqual({d.num_tokens for d in dispatcher.cudagraph_keys[CUDAGraphMode.FULL]},
                         {17, 34, 51, 68})
        for count in (1, 2, 18, 19, 20):
            mode, shape = dispatcher.dispatch(count)
            self.assertEqual((mode, shape.num_tokens), (CUDAGraphMode.PIECEWISE, count))
        mode, shape = dispatcher.dispatch(17, uniform_decode=True)
        self.assertEqual((mode, shape.num_tokens), (CUDAGraphMode.FULL, 17))
        for count in (21, 22, 35, 126, 127, 128, 129):
            mode, shape = dispatcher.dispatch(count)
            self.assertEqual((mode, shape.num_tokens), (CUDAGraphMode.NONE, count))


if __name__ == '__main__':
    unittest.main()
