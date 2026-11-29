import unittest
from unittest.mock import Mock

from mm_infer.domain.phase3_setup import Phase3ServiceSetup
from mm_infer.phase3_validation.types import SpecialSymbol
from mm_infer.phase3_validation import ClosedPrefixCommitter, LookupModel, Phase3StreamState


class ProjectionConfigurationTests(unittest.TestCase):
    def test_cropped_utf8_bytes_are_preserved_without_replacement_characters(self):
        from mm_infer.tokenization.projection import encode_projected_bytes
        from types import SimpleNamespace
        committer = SimpleNamespace(guess=lambda raw: raw[0], id_bytes={i: bytes([i]) for i in range(256)})
        for data in (b'\x80hello\xe4\xb8', '中文'.encode()[1:-1], b'abc', b'\xff\xfe'):
            tokens = encode_projected_bytes(data, encode_text=lambda s: list(s.encode()), committer=committer)
            self.assertEqual(bytes(tokens), data)

    def test_generated_special_mapping_matches_prompt_policy(self):
        end, main_end = SpecialSymbol('<end>'), SpecialSymbol('<main-end>')
        model = LookupModel(tables=({(): {3: 1.0}},), pieces={3: end})
        stream = Phase3StreamState(model, ClosedPrefixCommitter({}), special_to_domain={end: 3},
                                  special_mapping={main_end: end, end: None})
        self.assertEqual(stream.append_main(end).committed_domain_tokens, ())
        # The mapping target must not inherit the source symbol's omission rule.
        self.assertEqual(stream.append_main(main_end).committed_domain_tokens, (3,))
        with self.assertRaisesRegex(ValueError, 'unmapped Main special token'):
            stream.append_main(SpecialSymbol('<unknown>'))

    def setup_projection(self):
        setup = Phase3ServiceSetup.__new__(Phase3ServiceSetup)
        setup.domain_tokenizer = Mock()
        setup.domain_tokenizer.encode.side_effect = lambda text, **kwargs: list(text.encode())
        setup.domain_specials = {SpecialSymbol('<end>'): 300}
        setup.special_token_mapping = {'<bos>': None, '<eos>': '<end>'}
        setup.main_pieces = {1: b'abcdef', 2: SpecialSymbol('<bos>')}
        setup.depth = 2
        return setup

    def test_special_mapping_drop_and_unknown_are_explicit(self):
        setup = self.setup_projection()
        ids, context = setup.canonical_domain_prompt((SpecialSymbol('<bos>'), b'ab', SpecialSymbol('<eos>')))
        self.assertEqual(ids, (97, 98, 300))
        self.assertEqual(context, b'')
        with self.assertRaisesRegex(ValueError, 'unmapped Main special token'):
            setup.canonical_domain_prompt((SpecialSymbol('<unknown>'),))

    def test_projected_expansion_checked_before_opening_physical_state(self):
        setup = self.setup_projection()
        setup.auxiliary_context = 8
        rounds = Mock()
        # One Main token expands to six auxiliary tokens plus three reserved.
        with self.assertRaisesRegex(ValueError, 'projected auxiliary prefix'):
            setup.make_session('r', [1], rounds)
        rounds.open.assert_not_called()

    def test_text_projection_preserves_bytes_after_last_control_symbol(self):
        setup = self.setup_projection()
        setup.special_token_mapping['<role>'] = {'text': '!ab'}
        setup.domain_pieces = {33: SpecialSymbol('!'), 97: b'a', 98: b'b'}
        ids, context = setup.canonical_domain_prompt((b'before', SpecialSymbol('<role>'), b'cd'))
        self.assertEqual(ids, tuple(b'before!abcd'))
        self.assertEqual(context, b'abcd')

    def test_generated_projection_expands_into_control_and_byte_pieces(self):
        role, control = SpecialSymbol('<role>'), SpecialSymbol('<control>')
        model = LookupModel(tables=({(): {3: 1.0}},), pieces={3: control, 4: b'a'})
        stream = Phase3StreamState(model, ClosedPrefixCommitter({b'a': 4}),
                                  special_to_domain={control: 3},
                                  special_mapping={role: (control, b'a')})
        result = stream.append_main(role)
        self.assertEqual(result.committed_domain_tokens, (3, 4))
