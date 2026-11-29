"""Lossless byte projection at deterministic Main token crop boundaries."""


def encode_projected_bytes(data: bytes, *, encode_text, committer):
    """Use normal text encoding, with raw byte tokens at incomplete UTF-8 edges.

    Main byte-level tokens can end inside a code point. A cropped view must
    neither invent replacement characters nor drop those bytes. Only invalid
    UTF-8 spans use the existing closed-prefix byte BPE adapter.
    """
    result = []
    while data:
        try:
            text = data.decode('utf-8')
        except UnicodeDecodeError as exc:
            if exc.start:
                result.extend(encode_text(data[:exc.start].decode('utf-8')))
            raw = data[exc.start:exc.end]
            while raw:
                token = committer.guess(raw)
                piece = committer.id_bytes.get(token)
                if not isinstance(piece, bytes) or not piece or not raw.startswith(piece):
                    raise ValueError('byte-level adapter cannot preserve the cropped UTF-8 boundary')
                result.append(int(token))
                raw = raw[len(piece):]
            data = data[exc.end:]
        else:
            result.extend(encode_text(text))
            break
    return result
