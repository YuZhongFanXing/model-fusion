"""Configuration must select actual workers and compatible token ID spaces."""
import copy
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import yaml

from mm_infer.config import load_config
from mm_infer.config.native_schema import TokenizerConfig
from mm_infer.execution.native import create_worker, native_environment, resolve_native
from mm_infer.execution.registry import ENGINE_ADAPTERS, adapter_for
from mm_infer.tokenization import inspect_tokenizer, validate_pair
from mm_infer.tokenization.gguf import tokenizer_metadata, validate_vocabulary

ROOT = Path(__file__).resolve().parents[3]


def write_gguf(path, tokens):
    def string(value):
        encoded = value.encode()
        return struct.pack('<Q', len(encoded)) + encoded
    path.write_bytes(b'GGUF' + struct.pack('<IQQ', 3, 0, 1)
                     + string('tokenizer.ggml.tokens') + struct.pack('<IIQ', 9, 8, len(tokens))
                     + b''.join(string(t) for t in tokens))


class NativeConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'config.yaml'
        self.document = yaml.safe_load((ROOT / 'tests/fixtures/configs/native-dsx.yaml').read_text())

    def load(self):
        self.path.write_text(yaml.safe_dump(self.document))
        return load_config(self.path)

    def test_physical_and_logical_budgets_are_independent(self):
        self.document['common']['native']['logical_context'] = 128
        c = self.load()
        self.assertEqual((c.vllm.main.max_model_len, c.native.logical_context,
                          c.native.main.context, c.native.base.context), (512, 128, 2048, 8192))

    def test_profiles_and_nested_mappings_are_immutable(self):
        n = self.load().native
        for mapping in (n.domains, n.special_tokens, n.main.tokenizer.gguf_aliases):
            with self.assertRaises(TypeError):
                mapping['invalid'] = None

    def test_manifest_wins_over_legacy_environment(self):
        c = self.load()
        with patch.dict(os.environ, {'MM_INFER_DSX_CONTEXT': '17', 'MM_INFER_LLAMA_BASE_GPU': '0'}):
            env = native_environment(c, 'gas')
        self.assertEqual(env['MM_INFER_DSX_CONTEXT'], '2048')
        self.assertEqual(env['MM_INFER_LLAMA_BASE_GPU'], '1')
        self.assertEqual(env['MM_INFER_LLAMA_NATIVE_MAIN_MODEL'], str(c.native.main.model))

    def test_changed_manifest_is_rejected_in_child(self):
        env = native_environment(self.load(), 'gas')
        self.path.write_text(self.path.read_text() + '\n# changed\n')
        with patch.dict(os.environ, env), self.assertRaisesRegex(ValueError, 'changed after launch'):
            resolve_native()

    def test_invalid_engine_gpu_and_budget_fail_before_loading(self):
        original = copy.deepcopy(self.document)
        cases = [('engine', 'unknown', 'unsupported'), ('gpu', 2, 'outside'),
                 ('context', 512, 'logical budget'), ('context', True, 'int field'),
                 ('rank_typo', 'x', 'unknown configuration')]
        for key, value, error in cases:
            with self.subTest(key=key, value=value):
                self.document = copy.deepcopy(original)
                self.document['main']['execution'][key] = value
                with self.assertRaisesRegex(ValueError, error):
                    self.load()

    def test_auxiliary_dsx_and_incompatible_engine_fields_rejected(self):
        for changes, error in [({'engine': 'dsx'}, 'unsupported'), ({'rank': 'x'}, 'incompatible')]:
            original = copy.deepcopy(self.document)
            self.document['domain']['base']['execution'].update(changes)
            with self.assertRaisesRegex(ValueError, error):
                self.load()
            self.document = original

    def test_execution_requires_native_section(self):
        del self.document['common']['native']
        with self.assertRaisesRegex(ValueError, 'require common.native'):
            self.load()

    def test_prefetch_requires_engine_capability(self):
        self.document['main']['execution'] = copy.deepcopy(self.document['domain']['base']['execution'])
        self.document['main']['execution']['tokenizer']['gguf_padding'] = 0
        self.document['common']['native']['sparse_main'] = False
        with self.assertRaisesRegex(ValueError, 'prepare_prefix engine capability'):
            self.load()
        self.document['common']['native']['main_prefetch'] = False
        self.assertEqual(self.load().native.main.engine, 'llama_cpp')

    def test_legacy_fixture_still_loads_without_native_adapters(self):
        c = load_config(ROOT / 'tests/fixtures/configs/local.yaml')
        self.assertIsNone(c.native)
        self.assertEqual(native_environment(c, c.domains[0].key), {})

    def test_worker_factory_checks_handshake_and_cleans_up_failure(self):
        p = self.load().native.base
        worker = Mock()
        worker.health.return_value = {'status': 'ok', 'vocab_size': 99}
        factory = Mock(return_value=worker)
        adapter = replace(ENGINE_ADAPTERS['llama_cpp'], factory=factory)
        with patch.dict(ENGINE_ADAPTERS, llama_cpp=adapter):
            with self.assertRaisesRegex(RuntimeError, 'vocabulary size mismatch'):
                create_worker(p, 'base', {'model_vocab_size': 100})
        factory.assert_called_once_with(p, 'base')
        worker.close.assert_called_once()

    def test_factory_passes_explicit_dsx_resource_configuration(self):
        p = self.load().native.main
        with patch('mm_infer.llama_cpp.dsx_worker.DsxMainWorker') as constructor:
            adapter_for('dsx', 'main').factory(p, 'main')
        self.assertEqual(constructor.call_args.kwargs['aux_gb'], 50)
        self.assertEqual(constructor.call_args.kwargs['binary'], str(p.binary))
        self.assertEqual(constructor.call_args.kwargs['rank'], str(p.rank))
        self.assertEqual(constructor.call_args.kwargs['context'], 2048)


class TokenizerProfilesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.document = {'model': {'type': 'BPE', 'vocab': {'a': 0, 'b': 1, 'ab': 2},
                                   'merges': [['a', 'b']]},
                         'pre_tokenizer': {'type': 'ByteLevel'}, 'decoder': {'type': 'ByteLevel'},
                         'normalizer': None, 'added_tokens': [{'id': 3, 'content': '<end>', 'special': True}]}
        self.config = TokenizerConfig(self.path)
        self.write()

    def write(self):
        (self.path / 'tokenizer.json').write_text(json.dumps(self.document))

    def test_auto_detect_and_fingerprint_pin(self):
        report = inspect_tokenizer(replace(self.config, adapter='auto'))
        self.assertEqual(report['adapter'], 'byte_level_bpe')
        self.assertEqual(report['vocab_size'], 4)
        self.assertEqual(inspect_tokenizer(replace(self.config, sha256=report['sha256'])), report)
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            inspect_tokenizer(replace(self.config, sha256='0' * 64))

    def test_semantics_detects_merge_changes_with_identical_vocab(self):
        first = inspect_tokenizer(self.config)
        self.document['model']['merges'] = [['b', 'a']]
        self.write()
        with self.assertRaisesRegex(ValueError, 'semantics differ'):
            validate_pair(first, inspect_tokenizer(self.config))

    def test_unsupported_structure_normalizer_and_pretokenizer_fail(self):
        original = copy.deepcopy(self.document)
        for key, value in [('model', {'type': 'Unigram'}), ('normalizer', {'type': 'Lowercase'}),
                           ('pre_tokenizer', {'type': 'Whitespace'})]:
            with self.subTest(key=key):
                self.document = copy.deepcopy(original)
                self.document[key] = value
                self.write()
                with self.assertRaises(ValueError):
                    inspect_tokenizer(self.config)

    def test_ordinary_added_tokens_need_explicit_atomic_policy(self):
        self.document['added_tokens'][0]['special'] = False
        self.write()
        with self.assertRaisesRegex(ValueError, 'ordinary added tokens'):
            inspect_tokenizer(self.config)
        self.assertEqual(inspect_tokenizer(replace(self.config, added_tokens='atomic'))['vocab_size'], 4)

    def test_metadata_added_tokens_and_special_roles_are_checked(self):
        first = inspect_tokenizer(self.config)
        (self.path / 'tokenizer_config.json').write_text(json.dumps({
            'eos_token': '<extra>', 'added_tokens_decoder': {'4': {'content': '<extra>', 'special': True}}}))
        second = inspect_tokenizer(self.config)
        self.assertEqual(second['tokens'][-1], '<extra>')
        with self.assertRaisesRegex(ValueError, 'semantics differ'):
            validate_pair(first, second)

    def test_gguf_alignment_aliases_and_padding_are_explicit(self):
        report = inspect_tokenizer(self.config)
        path = self.path / 'model.gguf'
        write_gguf(path, ['a', 'b', 'ab', '<EOS>', '[PAD4]'])
        with self.assertRaisesRegex(ValueError, 'size mismatch'):
            validate_vocabulary(path, self.config, report)
        config = replace(self.config, gguf_padding=1)
        with self.assertRaisesRegex(ValueError, 'ID 3 mismatch'):
            validate_vocabulary(path, config, report)
        result = validate_vocabulary(path, replace(config, gguf_aliases={3: '<EOS>'}), report)
        self.assertEqual(result['model_vocab_size'], 5)

    def test_gguf_alias_cannot_mask_text_token_mismatch(self):
        report = inspect_tokenizer(self.config)
        path = self.path / 'model.gguf'
        write_gguf(path, ['b', 'b', 'ab', '<end>'])
        with self.assertRaisesRegex(ValueError, 'ID 0 mismatch'):
            validate_vocabulary(path, replace(self.config, gguf_aliases={0: 'b'}), report)

    def test_gguf_stale_alias_and_nonpadding_tail_are_rejected(self):
        report = inspect_tokenizer(self.config)
        path = self.path / 'model.gguf'
        write_gguf(path, report['tokens'])
        with self.assertRaisesRegex(ValueError, 'stale GGUF aliases'):
            validate_vocabulary(path, replace(self.config, gguf_aliases={3: '<end>'}), report)
        write_gguf(path, report['tokens'] + ['real-text'])
        with self.assertRaisesRegex(ValueError, 'unexpected GGUF padding'):
            validate_vocabulary(path, replace(self.config, gguf_padding=1), report)

    def test_truncated_gguf_fails_without_model_load(self):
        path = self.path / 'broken.gguf'
        path.write_bytes(b'GGUF\x03')
        with self.assertRaisesRegex(ValueError, 'truncated'):
            tokenizer_metadata(path)
