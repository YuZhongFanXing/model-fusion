"""Read GGUF tokenizer metadata without loading tensor weights or CUDA."""
from __future__ import annotations

import struct
import hashlib
import json

_FORMATS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i',
            6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


def tokenizer_metadata(path, *, extra_keys=()):
    with open(path, 'rb') as stream:
        def read(fmt):
            size = struct.calcsize('<' + fmt)
            data = stream.read(size)
            if len(data) != size:
                raise ValueError(f'{path}: truncated GGUF metadata')
            return struct.unpack('<' + fmt, data)[0]

        def value(kind, keep=True):
            if kind in _FORMATS:
                return read(_FORMATS[kind])
            if kind == 8:
                size = read('Q')
                if not keep:
                    stream.seek(size, 1)
                    return None
                data = stream.read(size)
                if len(data) != size:
                    raise ValueError(f'{path}: truncated GGUF string')
                return data.decode('utf-8')
            if kind == 9:
                element, count = read('I'), read('Q')
                if not keep and element in _FORMATS:
                    stream.seek(struct.calcsize('<' + _FORMATS[element]) * count, 1)
                    return None
                result = []
                for _ in range(count):
                    item = value(element, keep)
                    if keep:
                        result.append(item)
                return result if keep else None
            raise ValueError(f'{path}: unsupported GGUF metadata type {kind}')

        if stream.read(4) != b'GGUF' or read('I') not in (2, 3):
            raise ValueError(f'{path}: expected GGUF v2/v3')
        read('Q')  # Tensor count.
        count = read('Q')
        result = {}
        for _ in range(count):
            key = value(8)
            keep = key == 'tokenizer.ggml.tokens' or key in extra_keys
            item = value(read('I'), keep)
            if keep:
                result[key] = item
        if 'tokenizer.ggml.tokens' not in result:
            raise ValueError(f'{path}: missing GGUF token vocabulary')
        return result


def validate_vocabulary(model_path, config, report):
    """Verify logits indices; permit only explicitly declared control aliases/padding."""
    tokens = tokenizer_metadata(model_path)['tokenizer.ggml.tokens']
    expected = report['tokens']
    if len(tokens) != len(expected) + config.gguf_padding:
        raise ValueError(f'{model_path}: GGUF/tokenizer vocabulary size mismatch')
    used = set()
    for i, token in enumerate(expected):
        if tokens[i] == token:
            continue
        if (i not in report['special_tokens'].values()
                or config.gguf_aliases.get(i) != tokens[i]):
            raise ValueError(f'{model_path}: GGUF/tokenizer token ID {i} mismatch: {tokens[i]!r} != {token!r}')
        used.add(i)
    if used != set(config.gguf_aliases):
        raise ValueError(f'{model_path}: stale GGUF aliases: {sorted(set(config.gguf_aliases) - used)}')
    for i in range(len(expected), len(tokens)):
        if tokens[i] != f'[PAD{i}]':
            raise ValueError(f'{model_path}: unexpected GGUF padding token at {i}')
    return {'model_vocab_size': len(tokens), 'gguf_aliases': dict(config.gguf_aliases),
            'gguf_padding': config.gguf_padding,
            'model_vocab_sha256': hashlib.sha256(json.dumps(tokens, ensure_ascii=False).encode()).hexdigest()}
