from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def inspect_tokenizer(config):
    if config.adapter not in ('auto', 'byte_level_bpe'):
        raise ValueError(f'unsupported tokenizer adapter {config.adapter!r}')
    path = Path(config.path)
    source = path / 'tokenizer.json'
    data = source.read_bytes()
    fingerprint = hashlib.sha256(data).hexdigest()
    if config.sha256 and fingerprint != config.sha256:
        raise ValueError(f'{source}: tokenizer SHA256 mismatch')
    document = json.loads(data)
    model = document.get('model', {})
    decoder = document.get('decoder') or {}
    if model.get('type') != 'BPE' or decoder.get('type') != 'ByteLevel' or not model.get('merges'):
        raise ValueError(f'{source}: byte_level_bpe requires BPE merges and ByteLevel decoder')
    if model.get('byte_fallback') or model.get('dropout'):
        raise ValueError(f'{source}: byte fallback/dropout requires another tokenizer adapter')
    pre = document.get('pre_tokenizer') or {}
    parts = pre.get('pretokenizers', []) if pre.get('type') == 'Sequence' else [pre]
    if not parts or parts[-1].get('type') != 'ByteLevel' or any(p.get('type') != 'Split' for p in parts[:-1]):
        raise ValueError(f'{source}: unsupported pre-tokenizer for byte_level_bpe')
    # The attachment implementation treats added IDs as atomic control symbols.
    added = document.get('added_tokens', [])
    if config.added_tokens != 'atomic' and any(not t.get('special') for t in added):
        raise ValueError(f'{source}: ordinary added tokens require an extended committer adapter')
    normalizer = document.get('normalizer')
    if normalizer not in (None, {'type': 'NFC'}, {'type': 'Sequence', 'normalizers': []}):
        raise ValueError(f'{source}: unsupported normalizer for byte_level_bpe')
    tokenizer_config = path / 'tokenizer_config.json'
    metadata = json.loads(tokenizer_config.read_text()) if tokenizer_config.exists() else {}
    # Transformers can add IDs from tokenizer_config on top of tokenizer.json.
    added = {t['id']: t for t in added}
    added.update({int(k): dict(v, id=int(k)) for k, v in metadata.get('added_tokens_decoder', {}).items()})
    if config.added_tokens != 'atomic' and any(not t.get('special') for t in added.values()):
        raise ValueError(f'{source}: ordinary added tokens require added_tokens: atomic')
    # Full tokenization semantics, including boundary/post-processing and special roles.
    semantics = {k: v for k, v in document.items() if k not in ('truncation', 'padding', 'version')}
    semantics['added_token_policy'] = config.added_tokens
    semantics['tokenizer_config'] = {k: v for k, v in metadata.items() if k != 'chat_template'}
    vocab = model.get('vocab', {})
    if not vocab or any(type(v) is not int or v < 0 for v in vocab.values()):
        raise ValueError(f'{source}: invalid vocabulary IDs')
    if len(set(vocab.values())) != len(vocab):
        raise ValueError(f'{source}: duplicate vocabulary IDs')
    tokens = {i: t for t, i in vocab.items()}
    tokens.update({i: t['content'] for i, t in added.items()})
    if sorted(tokens) != list(range(len(tokens))):
        raise ValueError(f'{source}: noncontiguous token IDs')
    return {'path': str(path), 'adapter': 'byte_level_bpe', 'sha256': fingerprint,
            'semantic_sha256': _digest(semantics), 'metadata_sha256': _digest(metadata),
            'vocab_size': len(tokens), 'special_tokens': {t['content']: i for i, t in added.items()},
            'tokens': [tokens[i] for i in range(len(tokens))],
            'normalizer': normalizer}


def validate_pair(base, domain):
    if base['semantic_sha256'] != domain['semantic_sha256']:
        raise ValueError('Base/Domain tokenizer semantics differ (vocabulary, encoding, decoder or special roles)')


def build_committer(config, script):
    report = inspect_tokenizer(config)
    return TOKENIZER_ADAPTERS[report['adapter']](config, script)


def _byte_level_committer(config, script):
    from mm_infer.phase3_validation.attachment_adapters import AttachmentCommitter
    return AttachmentCommitter(script, config.path, fast=True)


TOKENIZER_ADAPTERS = {'byte_level_bpe': _byte_level_committer}
