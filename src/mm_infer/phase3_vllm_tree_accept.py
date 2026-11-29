"""Deterministic acceptance planning for a breadth-first Phase 3 tree."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import torch


@dataclass(frozen=True)
class TreeAcceptPlan:
    column: int
    count: int
    source_offsets: tuple[int, ...]
    destination_offsets: tuple[int, ...]


def tree_attention_kv_slot_views(
    kv_caches: Iterable[torch.Tensor],
) -> list[torch.Tensor]:
    """Expose TREE_ATTN K/V caches with physical slot as dimension zero."""
    views: list[torch.Tensor] = []
    for cache in kv_caches:
        if cache.ndim != 5 or cache.shape[0] != 2:
            raise ValueError(
                "TREE_ATTN KV cache must have shape "
                "[2, num_blocks, block_size, num_heads, head_size]"
            )
        for key_or_value in cache.unbind(0):
            views.append(key_or_value.flatten(0, 1))
    return views


def build_accept_plan(
    tree_choices: Sequence[tuple[int, ...]],
    *,
    width: int,
    depth: int,
    column: int,
    count: int,
) -> TreeAcceptPlan:
    """Map an accepted column onto contiguous slots after the prefix root.

    Offsets are relative to the root slot used by target verification. Offset
    zero is the root; tree choices occupy offsets one through ``width * depth``.
    """
    if width <= 0 or depth <= 0:
        raise ValueError("width and depth must be positive")
    if not 0 <= column < width:
        raise ValueError("column is outside the tree width")
    if not 0 <= count <= depth:
        raise ValueError("accepted count is outside the tree depth")

    expected = [
        tuple([candidate_column] + [0] * (level - 1))
        for level in range(1, depth + 1)
        for candidate_column in range(width)
    ]
    if list(tree_choices) != expected:
        raise ValueError("tree choices are not the fixed breadth-first w-by-R layout")

    source_offsets = tuple(
        1 + level * width + column for level in range(count)
    )
    destination_offsets = tuple(range(1, count + 1))
    return TreeAcceptPlan(
        column=column,
        count=count,
        source_offsets=source_offsets,
        destination_offsets=destination_offsets,
    )


def copy_physical_kv_rows_(kv_caches: Iterable[torch.Tensor], *,
                           source_slots: Sequence[int],
                           destination_slots: Sequence[int],
                           owned_blocks: Sequence[int], block_size: int) -> int:
    """Validate every TREE_ATTN view before gathering every source and scattering.

    Returns bytes copied, counting every K and V layer. The caller proves row
    provenance and reserves the destination blocks before invoking this helper.
    """
    if not source_slots or len(source_slots) != len(destination_slots):
        raise ValueError("physical KV copy requires equally sized nonempty slot lists")
    owned = set(owned_blocks)
    if block_size < 1 or any(slot < 0 or slot // block_size not in owned
                             for slot in (*source_slots, *destination_slots)):
        raise RuntimeError("physical KV copy references an unowned block")
    if len(set(destination_slots)) != len(destination_slots):
        raise ValueError("physical KV copy destinations overlap")
    caches = tuple(kv_caches)
    if not caches:
        raise RuntimeError("physical KV copy has no KV layers")
    views = tree_attention_kv_slot_views(caches)
    for cache, pair in zip(caches, (views[i:i + 2] for i in range(0, len(views), 2))):
        if cache.stride(2) != cache.shape[3] * cache.shape[4] or any(
                view.untyped_storage().data_ptr() != cache.untyped_storage().data_ptr()
                or view.shape[0] != cache.shape[1] * block_size
                or view.stride(0) != cache.stride(2) for view in pair):
            raise RuntimeError("TREE_ATTN KV slot flattening must share contiguous storage")
    if any(cache.shape[2] != block_size for cache in caches):
        raise RuntimeError("physical KV copy block size differs from cache layout")
    if any(slot >= view.shape[0] for slot in (*source_slots, *destination_slots)
           for view in views):
        raise ValueError("physical KV copy references a slot outside a KV layer")
    indices = {view.device: (
        torch.tensor(source_slots, dtype=torch.long, device=view.device),
        torch.tensor(destination_slots, dtype=torch.long, device=view.device))
        for view in views}
    gathered = [view.index_select(0, indices[view.device][0]) for view in views]
    for view, values in zip(views, gathered):
        view.index_copy_(0, indices[view.device][1], values)
    return sum(values.numel() * values.element_size() for values in gathered)


def remap_flat_kv_cache_(
    cache_tensors: Iterable[torch.Tensor],
    *,
    tree_slots: Sequence[int],
    plan: TreeAcceptPlan,
) -> None:
    """Move accepted KV rows using the backend's physical slot mapping."""
    required_slots = max(
        (*plan.source_offsets, *plan.destination_offsets), default=0
    ) + 1
    if len(tree_slots) < required_slots:
        raise ValueError("slot mapping is shorter than the accept plan")
    source_slots = torch.tensor(
        [tree_slots[offset] for offset in plan.source_offsets], dtype=torch.long
    )
    destination_slots = torch.tensor(
        [tree_slots[offset] for offset in plan.destination_offsets], dtype=torch.long
    )
    for cache in cache_tensors:
        if cache.ndim == 0:
            raise ValueError("KV cache view must have a slot dimension")
        if not plan.count:
            continue
        if (
            int(source_slots.min()) < 0
            or int(destination_slots.min()) < 0
            or int(source_slots.max()) >= cache.shape[0]
            or int(destination_slots.max()) >= cache.shape[0]
        ):
            raise ValueError("accept plan references a slot outside the KV cache")
        device_sources = source_slots.to(cache.device)
        device_destinations = destination_slots.to(cache.device)
        accepted = cache.index_select(0, device_sources).clone()
        cache.index_copy_(0, device_destinations, accepted)
