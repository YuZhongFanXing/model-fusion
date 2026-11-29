"""Authoritative tree output must not run and discard native sampling."""
import ast
import os
from pathlib import Path
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from mm_infer.vllm_bridge import resident_logits_hook as hook


class ExternalTreeSamplingBypassTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        patch.dict(os.environ, {'MM_INFER_PHASE1_EXTERNAL_TOKEN_GATE': '1'}).start()
        patch.object(hook, '_DIRECT_GATE', None).start()

    def case(self, *, warm=False):
        gate = hook.DirectExternalGate(None)
        hook._DIRECT_GATE = gate
        worker = SimpleNamespace(model_runner=SimpleNamespace(
            speculative_config=SimpleNamespace(method='external_tree')))
        hook.prepare_native_gate_step(worker, not warm)
        if not warm:
            gate.active = gate.captured = True
            gate.request_ids = ('r',)
            gate.sampler_request_ids = ('r',)
            gate.tree_descriptors = {'r': {'logical_commit_only': True}}
        metadata = SimpleNamespace(all_greedy=True, generators={}, max_num_logprobs=None,
                                   logprob_token_ids=None)
        kwargs = dict(logits=torch.zeros((17, 8)), request_ids=['r'],
                      sampling_metadata=metadata,
                      spec_decode_metadata=None if warm else SimpleNamespace(max_spec_len=16))
        return gate, kwargs

    def test_authoritative_outputs_have_native_shape_and_no_sample(self):
        for warm in (False, True):
            with self.subTest(warm=warm):
                gate, kwargs = self.case(warm=warm)
                output = hook.maybe_skip_external_tree_sampling(**kwargs)
                self.assertEqual(output.shape, (1, 1 if warm else 17))
                self.assertEqual(output.dtype, torch.int32)
                self.assertEqual(output.device, kwargs['logits'].device)
                self.assertEqual(output.tolist(), [[-1] * output.shape[1]])
                if not warm:
                    gate._recv = lambda: {'type': 'resolve', 'generation': 0,
                                          'tokens_by_request': {'r': []}}
                self.assertIs(gate.wait_resolution(output), output)
                self.assertFalse(gate.sampling_bypassed)
                self.assertFalse(gate.step_prepared)
                self.assertIsNone(hook.maybe_skip_external_tree_sampling(**kwargs))

    def test_bypass_guards_keep_native_sampling(self):
        guards = ('disabled', 'unprepared', 'ordinary', 'random', 'generator',
                  'logprobs', 'specific_logprobs', 'capture_disabled', 'not_captured',
                  'partial', 'wrong_order', 'legacy', 'missing_descriptor', 'unarmed_tree')
        for guard in guards:
            with self.subTest(guard=guard), patch.dict(os.environ):
                gate, kwargs = self.case()
                metadata = kwargs['sampling_metadata']
                if guard == 'disabled':
                    del os.environ['MM_INFER_PHASE1_EXTERNAL_TOKEN_GATE']
                elif guard == 'unprepared':
                    gate.step_prepared = False
                elif guard == 'ordinary':
                    gate.external_tree = False
                elif guard == 'random':
                    metadata.all_greedy = False
                elif guard == 'generator':
                    metadata.generators = {0: object()}
                elif guard == 'logprobs':
                    metadata.max_num_logprobs = 0
                elif guard == 'specific_logprobs':
                    metadata.logprob_token_ids = {0: [1]}
                elif guard == 'capture_disabled':
                    gate.capture_enabled = False
                elif guard == 'not_captured':
                    gate.captured = False
                elif guard == 'partial':
                    kwargs['request_ids'] = ['r', 'other']
                elif guard == 'wrong_order':
                    gate.sampler_request_ids = ('other',)
                elif guard == 'legacy':
                    gate.tree_descriptors['r']['logical_commit_only'] = False
                elif guard == 'missing_descriptor':
                    gate.tree_descriptors = {}
                elif guard == 'unarmed_tree':
                    gate.active = gate.step_enabled = False
                self.assertIsNone(hook.maybe_skip_external_tree_sampling(**kwargs))
                self.assertFalse(gate.sampling_bypassed)

    def test_bypassed_tree_rejects_native_fallback_or_acceptance(self):
        for tokens in (None, [1]):
            with self.subTest(tokens=tokens):
                gate, kwargs = self.case()
                output = hook.maybe_skip_external_tree_sampling(**kwargs)
                gate._recv = lambda: {'type': 'resolve', 'generation': 0,
                                      'tokens_by_request': {'r': tokens}}
                with self.assertRaisesRegex(RuntimeError, 'requires empty resolution'):
                    gate.wait_resolution(output)

    def test_legacy_none_resolution_keeps_sample_and_prepare_resets_bypass(self):
        gate, kwargs = self.case()
        gate.tree_descriptors['r']['logical_commit_only'] = False
        self.assertIsNone(hook.maybe_skip_external_tree_sampling(**kwargs))
        gate._recv = lambda: {'type': 'resolve', 'generation': 0,
                              'tokens_by_request': {'r': None}}
        self.assertEqual(gate.wait_resolution(torch.tensor([[3]], dtype=torch.int32)).tolist(), [[3]])
        gate.sampling_bypassed = True
        hook.prepare_native_gate_step(SimpleNamespace(model_runner=SimpleNamespace(
            speculative_config=SimpleNamespace(method='external_tree'))), False)
        self.assertFalse(gate.sampling_bypassed)

    def test_runner_bypass_does_not_call_sample(self):
        # Execute the maintained branch, not an unversioned installed-file patch.
        root = Path(__file__).resolve().parents[3]
        source = (root / 'patches/vllm/0020-external-tree-authoritative-sampling.patch').read_text()
        added = '\n'.join(line[1:] for line in source.splitlines()
                          if line.startswith('+') and not line.startswith('+++'))
        self.assertIn('self._sample(logits, spec_decode_metadata)', added)
        self.assertIn('if external_tokens is None else SamplerOutput', added)
        body = added[added.index('            sampler_output = ('):]
        tree = ast.parse(textwrap.dedent(body))
        runner = SimpleNamespace(_sample=lambda *args: self.fail('native sampler invoked'))
        output = torch.full((1, 17), -1, dtype=torch.int32)
        scope = dict(self=runner, logits=None, spec_decode_metadata=None,
                     external_tokens=output, SamplerOutput=SimpleNamespace)
        exec(compile(tree, '<maintained sampling branch>', 'exec'), scope)
        self.assertIs(scope['sampler_output'].sampled_token_ids, output)
        self.assertIsNone(scope['sampler_output'].logprobs_tensors)
        sentinel = object()
        runner._sample = lambda *args: sentinel
        scope['external_tokens'] = None
        exec(compile(tree, '<maintained sampling branch>', 'exec'), scope)
        self.assertIs(scope['sampler_output'], sentinel)


if __name__ == '__main__':
    unittest.main()
