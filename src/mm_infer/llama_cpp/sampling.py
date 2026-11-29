"""Final-selection constraints in the Main token space, after fusion."""
import numpy as np


def grammar_masks(output) -> dict[str, np.ndarray]:
    ids, words = output.structured_output_request_ids, np.asarray(output.grammar_bitmask)
    if words.ndim != 2 or words.shape[0] != len(ids) or len(set(ids)) != len(ids):
        raise ValueError("grammar rows do not match request identities")
    if words.dtype != np.dtype(np.int32):
        raise ValueError("grammar mask must contain int32 words")
    return {rid: np.unpackbits(row.astype('<i4').view(np.uint8), bitorder='little').astype(bool)
            for rid, row in zip(ids, words, strict=True)}


def constrained_scores(scores, allowed):
    values = np.asarray(scores, dtype=np.float64).copy()
    mask = np.asarray(allowed, dtype=bool)
    if values.ndim != 1 or mask.ndim != 1 or len(mask) < len(values):
        raise ValueError("grammar mask does not cover the Main vocabulary")
    values[~mask[:len(values)]] = -np.inf
    if not np.isfinite(values).any() or np.isnan(values).any():
        raise ValueError("grammar has no finite allowed Main score")
    return values
