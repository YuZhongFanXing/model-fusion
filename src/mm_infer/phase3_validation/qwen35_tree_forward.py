"""Reference branch-isolated Qwen3.5 tree forward for a single causal model.

Runs each distinct token prefix once, retaining its full hybrid cache as a
parent snapshot. This is a correctness reference, not the native TREE_ATTN
worker: it does not batch siblings or change vLLM's GDN/KV cache layout.
"""
from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy

import torch

from mm_infer.protocol.compact_tree_layout import build_compact_tree


def forward_qwen35_tree(model, prefix_ids: Sequence[int],
                        paths: Sequence[Sequence[int]], *, cache_factory):
    """Return one next-token logits row per path, sharing parent cache snapshots.

    ``cache_factory`` supplies a fresh hybrid cache compatible with ``model``;
    for Hugging Face Qwen3.5 use ``lambda: DynamicCache(config=model.config)``.
    Empty paths use the canonical prefix logits. Cache clones isolate both
    convolution/recurrent GDN state and full-attention KV between siblings.
    """
    prefix = tuple(prefix_ids)
    if not prefix:
        raise ValueError("Qwen3.5 tree needs a nonempty canonical prefix")
    if not paths:
        return ()
    with torch.inference_mode():
        layout, caches, logits = _forward_tree(model, prefix, paths, cache_factory)
    return tuple(logits[terminal] for terminal in layout.terminal_rows)


def forward_qwen35_selected(model, prefix_ids: Sequence[int],
                            paths: Sequence[Sequence[int]], selected: int, *,
                            cache_factory, continuation: Sequence[int]):
    """Forward a tree and continue from the selected terminal's hybrid state.

    The selected cache is a branch snapshot, not a copy of an unrelated
    sibling's GDN recurrent/conv state or full-attention KV. This slower
    reference includes prefix/parent work once per distinct tree node.
    """
    if not paths or isinstance(selected, bool) or not 0 <= selected < len(paths):
        raise ValueError("selected column is outside the Qwen3.5 tree")
    prefix = tuple(prefix_ids)
    if not prefix:
        raise ValueError("Qwen3.5 tree needs a nonempty canonical prefix")
    with torch.inference_mode():
        layout, states, rows = _forward_tree(model, prefix, paths, cache_factory)
        terminal = layout.terminal_rows[selected]
        chosen_cache = states[terminal]
        selected_logits = rows[terminal]
        for token in continuation:
            output = model(input_ids=torch.tensor([[token]], device=model.device),
                           past_key_values=chosen_cache, use_cache=True,
                           logits_to_keep=1)
            selected_logits = output.logits[0, -1].float()
    return selected_logits


def _forward_tree(model, prefix, paths, cache_factory):
    layout = build_compact_tree(paths, width=len(paths),
                                depth=max(1, max(map(len, paths))),
                                shared_prefixes=True)
    cache = cache_factory()
    root = model(input_ids=torch.tensor([prefix], device=model.device),
                 past_key_values=cache, use_cache=True, logits_to_keep=1)
    states = [cache]
    rows = [root.logits[0, -1].float()]
    for token, parent in zip(layout.token_ids, layout.parent_rows):
        branch = deepcopy(states[parent])
        output = model(input_ids=torch.tensor([[token]], device=model.device),
                       past_key_values=branch, use_cache=True, logits_to_keep=1)
        states.append(branch)
        rows.append(output.logits[0, -1].float())
    return layout, states, rows
