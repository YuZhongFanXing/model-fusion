"""Native external-tree retirement and acceptance; no model execution."""
from __future__ import annotations

import os

from mm_infer.protocol.compact_tree_layout import build_compact_tree
from mm_infer.vllm_bridge.evolving_tree_kv import EvolvingTreeKV


def _tree_mapping(slot_mappings):
    import torch
    if not isinstance(slot_mappings, dict) or not slot_mappings:
        raise RuntimeError("external_tree requires physical slot mappings")
    mappings = list(slot_mappings.values())
    if any(other is not mappings[0] and not torch.equal(mappings[0], other)
           for other in mappings[1:]):
        raise RuntimeError("external_tree requires a shared physical slot mapping")
    return mappings[0]


def _capture_slots(runner, request_id, index, computed_length, scheduled, mapping):
    """Use the CPU block table that generated the physical GPU slot mapping."""
    parallel = runner.parallel_config
    if (parallel.tensor_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1):
        raise RuntimeError("retained-tree capture requires TP1/CP1")
    tables = runner.input_batch.block_table.block_tables
    if len(tables) != 1:
        raise RuntimeError("retained-tree capture requires one KV block table")
    table = tables[0]
    if (table.use_hybrid_blocks or table.pcp_world_size != 1
            or table.dcp_world_size != 1):
        raise RuntimeError("retained-tree capture requires ordinary unsharded KV blocks")
    if (mapping.data_ptr() != table.slot_mapping.gpu.data_ptr()
            or mapping.ndim != 1 or mapping.stride(0) != 1):
        raise RuntimeError("retained-tree slot mapping differs from the active block table")
    batch = runner.input_batch
    if index < 0 or index >= len(batch.req_ids) or batch.req_ids[index] != request_id:
        raise RuntimeError("retained-tree request index changed")
    start = int(batch.num_computed_tokens_cpu[index])
    if start != computed_length or start < 0 or start + scheduled > runner.max_model_len:
        raise RuntimeError("retained-tree physical position differs from canonical root")
    block_size = int(table.block_size)
    if any(int(cache.shape[2]) != block_size for cache in runner.kv_caches):
        raise RuntimeError("retained-tree block size differs from cache layout")
    count = int(table.num_blocks_per_row[index])
    if count <= 0 or count > table.block_table.np.shape[1]:
        raise RuntimeError("retained-tree CPU block count is invalid")
    blocks = table.block_table.np[index, :count]
    cached_blocks = runner.requests[request_id].block_ids
    if len(cached_blocks) != 1 or tuple(blocks) != tuple(cached_blocks[0]):
        raise RuntimeError("retained-tree CPU block ownership changed")
    if (start + scheduled - 1) // block_size >= count:
        raise RuntimeError("retained-tree capture lacks allocated KV slots")
    allocated_blocks = min(int(cache.shape[1]) for cache in runner.kv_caches)
    if any(block < 0 or block >= allocated_blocks for block in blocks):
        raise RuntimeError("retained-tree CPU block outside cache allocation")
    return [int(blocks[position // block_size]) * block_size + position % block_size
            for position in range(start, start + scheduled)]


def invalidate_tree_kv(runner, request_id):
    """Call before any non-tree model forward that can overwrite retained rows."""
    state = getattr(runner, "_external_tree_kv", {}).get(request_id)
    if state is not None:
        state.invalidate()
    getattr(runner, "_external_tree_commit_diagnostics", {}).pop(request_id, None)


def commit_diagnostics(runner, request_id):
    """Last completed physical commit observation, before request cleanup."""
    return dict(getattr(runner, "_external_tree_commit_diagnostics", {}).get(request_id, {}))


def _owned_blocks(manager, request_id, cached):
    """Require the allocator to still hold each physical block for this request."""
    ids = manager.get_block_ids(request_id)
    if len(ids) != 1 or len(cached.block_ids) != 1 or tuple(ids[0]) != tuple(cached.block_ids[0]):
        raise RuntimeError("retained-tree cache block ownership changed")
    coordinator = getattr(manager, "coordinator", None)
    groups = getattr(coordinator, "single_type_managers", ())
    if len(groups) != 1 or request_id not in groups[0].req_to_blocks:
        return None  # Synthetic manager: no allocator proof, never reuse physical KV.
    live = groups[0].req_to_blocks[request_id]
    if len(live) != len(ids[0]) or any(block.block_id != block_id or block.ref_cnt < 1
                                        for block, block_id in zip(live, ids[0])):
        raise RuntimeError("retained-tree allocator block ownership changed")
    return tuple(ids[0])



def _step_tree_layouts(runner, scheduler_output):
    cached = getattr(runner, "_external_tree_step_layouts", None)
    if cached is None or cached[0] is not scheduler_output:
        raise RuntimeError("external tree has no validated step-owned layout")
    return cached[1]


def capture_tree_kv(runner, scheduler_output, slot_mappings, descriptors):
    from mm_infer.vllm_bridge.qwen35_gdn_tree import uses_canonical_replay
    if uses_canonical_replay(runner):
        layouts = _step_tree_layouts(runner, scheduler_output)
        if set(layouts) != set(descriptors):
            raise RuntimeError("Hybrid tree capture differs from validated layout")
        identities = getattr(runner, '_mm_hybrid_tree_identities', {})
        for rid, descriptor in descriptors.items():
            identities[rid] = (int(descriptor['determination']), int(descriptor['prefix_length']))
        runner._mm_hybrid_tree_identities = identities
        return
    mapping = _tree_mapping(slot_mappings)
    layouts = _step_tree_layouts(runner, scheduler_output)
    if set(descriptors) != set(layouts):
        raise RuntimeError("retained tree descriptors differ from validated step")
    if any(cache.ndim != 5 or cache.shape[0] != 2
           for cache in runner.kv_caches):
        raise ValueError("TREE_ATTN KV cache must have shape [2, blocks, slots, heads, dim]")
    if not hasattr(runner, "_external_tree_kv"):
        runner._external_tree_kv = {}
    cursor = 0
    # Ordinary scheduled rows overwrite physical slots too; invalidate any prior
    # provenance for those requests before capturing new verification rows.
    for rid in runner.input_batch.req_ids:
        if rid not in descriptors:
            invalidate_tree_kv(runner, rid)
    for rid in runner.input_batch.req_ids:
        scheduled = int(scheduler_output.num_scheduled_tokens[rid])
        descriptor = descriptors.get(rid)
        if descriptor is not None:
            if rid not in scheduler_output.scheduled_spec_decode_tokens:
                raise RuntimeError("retained tree lacks an explicit verification marker")
            proposal = scheduler_output.scheduled_spec_decode_tokens[rid]
            layout, trunk = layouts[rid]
            computed = int(descriptor.get("computed_length", descriptor["prefix_length"] - 1))
            if int(descriptor["prefix_length"]) - computed != trunk:
                raise RuntimeError("retained tree trunk changed during verification")
            layout.validate_against(token_ids=proposal,
                                    choices=descriptor.get("choices"),
                                    parent_rows=descriptor.get("parent_rows"),
                                    depths=descriptor.get("depths"),
                                    column_rows=descriptor.get("column_rows"),
                                    terminal_rows=descriptor.get("terminal_rows"))
            if trunk < 0 or scheduled != trunk + layout.node_count:
                raise RuntimeError("retaining KV requires a complete external tree")
            if trunk == 0 and descriptor.get("t0_trunk") is not True:
                raise RuntimeError("zero-trunk capture requires the t0_trunk marker")
            index = runner.input_batch.req_id_to_index[rid]
            identity = (int(descriptor["determination"]), int(descriptor["prefix_length"]))
            if int(runner.input_batch.num_tokens_no_spec[index]) != identity[1]:
                raise RuntimeError("retained tree prefix differs from canonical request")
            if cursor + scheduled > mapping.shape[0]:
                raise RuntimeError("retained-tree slot mapping is shorter than the scheduled batch")
            slots = _capture_slots(runner, rid, index, computed, scheduled, mapping)
            state = runner._external_tree_kv.setdefault(rid, EvolvingTreeKV())
            table = runner.input_batch.block_table.block_tables[0]
            blocks = tuple(int(block) for block in
                           table.block_table.np[index, :int(table.num_blocks_per_row[index])])
            # A zero-trunk forward carries no physical root row: slots[0] is
            # node row 1, so the slice starts at 0 and the root stays excluded.
            tree_slots = slots[0:] if trunk == 0 else slots[trunk - 1:]
            include_root = trunk >= 1
            # Missing canonical token evidence preserves logical metadata only.
            canonical_ids = getattr(runner.input_batch, "token_ids_cpu", None)
            if canonical_ids is None:
                state.update_metadata(identity=identity, paths=layout.paths,
                                      width=layout.width, tree_slots=tree_slots,
                                      include_root=include_root,
                                      node_count=layout.node_count)
            else:
                state.update_metadata(identity=identity, paths=layout.paths,
                                      width=layout.width, tree_slots=tree_slots,
                                      include_root=include_root, request_id=rid, blocks=blocks,
                                      block_size=int(table.block_size),
                                      root_position=identity[1] - 1,
                                      column_rows=layout.column_rows,
                                      node_count=layout.node_count,
                                      canonical_tokens=tuple(int(token) for token in
                                          canonical_ids[index, :identity[1]]))
        cursor += scheduled


def clear_tree_kv(worker, request_id):
    runner = worker.model_runner
    states = getattr(runner, "_external_tree_kv", {})
    states.pop(request_id, None)
    getattr(runner, '_mm_hybrid_tree_identities', {}).pop(request_id, None)
    getattr(runner, "_external_tree_commit_diagnostics", {}).pop(request_id, None)


def retire_tree_step(engine, request_ids, before_computed):
    """Retain computed canonical trunk, discard speculative branches only."""
    from mm_infer.vllm_bridge.resident_logits_hook import _ensure_direct_gate

    core = engine.engine_core.engine_core
    executor = core.model_executor
    if type(executor).__name__ != 'UniProcExecutor':
        raise RuntimeError("external_tree retirement currently requires UniProcExecutor")
    gate = _ensure_direct_gate()
    if gate is None or gate.active or gate.step_enabled:
        raise RuntimeError("external_tree step returned without a resolved gate")
    runner = executor.driver_worker.worker.model_runner
    keep_trunks = getattr(gate, "resolved_keep_trunk", {})
    for rid in request_ids:
        request = core.scheduler.requests[rid]
        resolution = gate.resolved_tokens.get(rid)
        if resolution is None:
            raise RuntimeError("external_tree requires an explicit resolution for every request")
        if not resolution:
            # The tree forward wrote every missing canonical token directly to
            # its canonical slot. Recompute only the last root on another round.
            target = request.num_tokens - 1
            keep_boundary = bool(keep_trunks.get(rid, False))
            state = getattr(runner, "_external_tree_kv", {}).get(rid)
            if (keep_boundary
                    and state is not None and state.valid
                    and state.canonical_extent >= request.num_tokens
                    and state.root_slot is not None
                    and state.root_slot == state.slot_at(request.num_tokens - 1)):
                # Hub keep-trunk resolve with retained-boundary proof: the T=0
                # forward of this round starts AT the canonical boundary, so
                # num_computed keeps every canonical token.
                request.num_computed_tokens = request.num_tokens
            else:
                if (target < before_computed[rid]
                        and not (before_computed[rid] == request.num_tokens
                                 and target == before_computed[rid] - 1)):
                    # A one-row regression from a fully retained boundary is
                    # the end-of-round T=1 rewind of a keep-trunk round: the
                    # boundary row is deliberately replayed as the next root.
                    raise RuntimeError("external tree canonical KV frontier regressed")
                request.num_computed_tokens = target
        request.spec_token_ids = []
        cached = runner.requests[rid]
        cached.num_computed_tokens = request.num_computed_tokens
        cached.prev_num_draft_len = 0
        index = runner.input_batch.req_id_to_index.get(rid)
        if index is not None:
            runner.input_batch.num_computed_tokens_cpu[index] = request.num_computed_tokens
            runner.input_batch.spec_token_ids[index].clear()
    return {rid: core.scheduler.requests[rid].num_computed_tokens for rid in request_ids}


def rewind_retained_frontier(engine, request_id, expected_computed):
    """Drop the frontier one row below a fully committed retained boundary.

    A T=0 round whose commit retained through the final accepted token leaves
    num_computed == num_tokens. The next determination must arm T=1, which
    replays the canonical root, so the frontier steps back exactly one row.
    Only reachable with advanced tree compression enabled.
    """
    core = engine.engine_core.engine_core
    executor = core.model_executor
    if type(executor).__name__ != 'UniProcExecutor':
        raise RuntimeError("external_tree retirement currently requires UniProcExecutor")
    request = core.scheduler.requests[request_id]
    if (request.num_tokens != expected_computed
            or request.num_computed_tokens != expected_computed
            or expected_computed < 1):
        raise RuntimeError(
            "retained frontier rewind rejected for "
            f"{request_id}: tokens={request.num_tokens} "
            f"computed={request.num_computed_tokens} expected={expected_computed}")
    runner = executor.driver_worker.worker.model_runner
    target = expected_computed - 1
    request.num_computed_tokens = target
    request.spec_token_ids = []
    cached = runner.requests[request_id]
    cached.num_computed_tokens = target
    cached.prev_num_draft_len = 0
    index = runner.input_batch.req_id_to_index.get(request_id)
    if index is not None:
        runner.input_batch.num_computed_tokens_cpu[index] = target
        runner.input_batch.spec_token_ids[index].clear()
    # This rewind re-instates T=1 semantics: the boundary is replayed next.
    return target


def prepare_tree_attention(runner, scheduler_output):
    """Install one step-owned qq bias before metadata build, never mixing topologies."""
    import torch
    from mm_infer.vllm_bridge.resident_logits_hook import _ensure_direct_gate

    runner._external_tree_step_layouts = None
    gate = _ensure_direct_gate()
    if gate is None or not gate.step_enabled:
        # WARM and ordinary prefill must never inherit the previous tree mask.
        original = getattr(runner, "_external_tree_original", None)
        if original is not None:
            bias, threshold = original
            for group in runner.attn_groups:
                for attention in group:
                    builder = attention.get_metadata_builder(0)
                    if type(builder).__name__ == 'GDNAttentionMetadataBuilder':
                        continue
                    builder.tree_attn_bias = bias
                    builder.reorder_batch_threshold = threshold
            runner.reorder_batch_threshold = threshold
        # WARM may run with another bias; require a fresh install on the next tree step.
        runner._external_tree_bias_installed = None
        return
    gate._await_arm()
    if not gate.external_tree:
        return
    if set(scheduler_output.num_scheduled_tokens) != set(gate.tree_descriptors):
        raise RuntimeError("external tree requires exclusive scheduled layout ownership")
    # Before _update_states, runner.requests still reflects the previous step.
    # Use the exact scheduler snapshot that _update_states consumes instead.
    cached = scheduler_output.scheduled_cached_reqs
    if len(cached.req_ids) != len(cached.num_computed_tokens):
        raise RuntimeError("external tree cached frontier snapshot is malformed")
    frontier = {}
    for rid, value in zip(cached.req_ids, cached.num_computed_tokens):
        if rid in frontier:
            raise RuntimeError("external tree cached frontier snapshot duplicates a request")
        frontier[rid] = int(value)
    for request in scheduler_output.scheduled_new_reqs:
        if request.req_id in frontier:
            raise RuntimeError("external tree frontier snapshot duplicates a request")
        frontier[request.req_id] = int(request.num_computed_tokens)
    if set(frontier) != set(scheduler_output.num_scheduled_tokens):
        raise RuntimeError("external tree frontier snapshot omits a scheduled request")
    layouts = []
    step_layouts = {}
    topologies = []
    for rid, descriptor in gate.tree_descriptors.items():
        tree = build_compact_tree(descriptor["paths"],
                                  width=descriptor["width"], depth=descriptor["depth"],
                                  shared_prefixes=descriptor.get("shared_prefixes") is True)
        if rid not in scheduler_output.scheduled_spec_decode_tokens:
            raise RuntimeError("external tree lacks an explicit verification marker")
        proposal = scheduler_output.scheduled_spec_decode_tokens[rid]
        tree.validate_against(token_ids=proposal, choices=descriptor.get("choices"),
                              parent_rows=descriptor.get("parent_rows"),
                              depths=descriptor.get("depths"),
                              column_rows=descriptor.get("column_rows"),
                              terminal_rows=descriptor.get("terminal_rows"))
        trunk = int(descriptor["prefix_length"]) - int(descriptor["computed_length"])
        rows = int(scheduler_output.num_scheduled_tokens[rid])
        if (trunk < 0 or rows != trunk + tree.node_count
                or frontier[rid] != int(descriptor["computed_length"])):
            raise RuntimeError("external tree scheduled topology differs from descriptor")
        if trunk == 0:
            if descriptor.get("t0_trunk") is not True or tree.node_count < 1:
                raise RuntimeError("zero-trunk tree step requires the t0_trunk marker")
            if os.getenv("MM_INFER_PHASE1_ASYNC_DISPATCH", "") == "1":
                # The native async input-ids rescat reads the trunk row first;
                # a zero-trunk batch has none. Fail closed before scheduling.
                raise RuntimeError("zero-trunk tree step requires sync dispatch")
        layouts.append(trunk)
        topologies.append(tree.parent_rows)
        step_layouts[rid] = tree, trunk
    if not layouts or len(set(layouts)) != 1:
        raise RuntimeError("external tree mixed/empty trunk lengths require per-request attention bias")
    if len(set(topologies)) != 1:
        raise RuntimeError("external tree mixed topologies require per-request attention bias")
    trunk = layouts[0]
    parents = topologies[0]
    size = trunk + len(parents)
    if size > min(1024, runner.max_num_tokens):
        raise RuntimeError("external tree topology exceeds supported fused attention budget")
    # Keep the GPU pointer, shape and row stride stable for PIECEWISE graph replay.
    # The installed kernel only reads query rows and key_rel columns < size:
    # context_len = seq_len - cur_batch_query_len; key_rel = seq_offset - context_len.
    # Copying the entire active square also clears sibling edges from older trees.
    capacity = min(1024, runner.max_num_tokens)
    if not hasattr(runner, "_external_tree_bias"):
        runner._external_tree_bias = torch.full((capacity, capacity), float("-inf"),
                                                device=runner.device, dtype=torch.float32)
    bias = runner._external_tree_bias
    builders = [attention.get_metadata_builder(0)
                for group in runner.attn_groups for attention in group]
    from mm_infer.vllm_bridge.qwen35_gdn_tree import uses_canonical_replay
    if uses_canonical_replay(runner):
        allowed = {'TreeAttentionMetadataBuilder', 'GDNAttentionMetadataBuilder'}
        if any(type(builder).__name__ not in allowed for builder in builders):
            raise RuntimeError('Unsupported Qwen3.5 hybrid tree metadata builder')
        builders = [b for b in builders if type(b).__name__ == 'TreeAttentionMetadataBuilder']
        if not builders:
            raise RuntimeError('Qwen3.5 hybrid tree has no full-attention builder')
    if any(type(builder).__name__ != "TreeAttentionMetadataBuilder" for builder in builders):
        raise RuntimeError("external tree requires TREE_ATTN metadata builder")
    if not hasattr(runner, "_external_tree_original"):
        runner._external_tree_original = (builders[0].tree_attn_bias,
                                          runner.reorder_batch_threshold)
    layout = (trunk, tuple(parents))
    if (getattr(runner, "_external_tree_bias_installed", None) != layout
            or any(builder.tree_attn_bias is not bias for builder in builders)):
        cached = getattr(runner, "_external_tree_mask_cache", None)
        if cached is None or cached[0] != layout:
            mask = torch.full((size, size), float("-inf"),
                              dtype=torch.float32, device="cpu")
            for row in range(trunk):
                mask[row, :row + 1] = 0
            for row, parent in enumerate(parents, start=trunk):
                mask[row, :trunk] = 0
                mask[row, row] = 0
                while parent:
                    mask[row, trunk - 1 + parent] = 0
                    parent = parents[parent - 1]
            runner._external_tree_mask_cache = (layout, mask)
        else:
            mask = cached[1]
        bias[:size, :size].copy_(mask, non_blocking=False)
        runner._external_tree_bias_installed = layout
    for builder in builders:
        builder.tree_attn_bias = bias
        builder.reorder_batch_threshold = capacity
    runner.reorder_batch_threshold = capacity
    runner._external_tree_step_layouts = scheduler_output, step_layouts


def apply_tree_positions(runner, scheduler_output):
    """Change RoPE positions only after native physical slot mapping is built."""
    import torch
    from mm_infer.vllm_bridge.resident_logits_hook import _ensure_direct_gate
    gate = _ensure_direct_gate()
    descriptors = (gate.tree_descriptors
                   if gate and gate.active and gate.external_tree else {})
    # Native causal/prefill steps have no tree positions to rewrite. In
    # particular, Qwen3.5 must retain vLLM's own M-RoPE and GDN handling here.
    if not descriptors:
        return
    hybrid_mrope = False
    if runner.uses_mrope:
        from mm_infer.vllm_bridge.qwen35_gdn_tree import uses_canonical_replay
        hybrid_mrope = uses_canonical_replay(runner)
    if (runner.uses_mrope and not hybrid_mrope) or runner.uses_xdrope_dim:
        raise RuntimeError("external_tree supports ordinary RoPE positions only")
    layouts = (_step_tree_layouts(runner, scheduler_output) if descriptors else {})
    if descriptors and set(descriptors) != set(layouts):
        raise RuntimeError("tree position descriptors differ from validated step")
    cursor = 0
    for index, rid in enumerate(runner.input_batch.req_ids):
        scheduled = int(scheduler_output.num_scheduled_tokens[rid])
        descriptor = descriptors.get(rid)
        if descriptor is not None:
            tree, trunk = layouts[rid]
            if rid not in scheduler_output.scheduled_spec_decode_tokens:
                raise RuntimeError("external tree lacks an explicit verification marker")
            tree.validate_against(token_ids=scheduler_output.scheduled_spec_decode_tokens[rid],
                                  choices=descriptor.get("choices"),
                                  parent_rows=descriptor.get("parent_rows"),
                                  depths=descriptor.get("depths"),
                                  column_rows=descriptor.get("column_rows"),
                                  terminal_rows=descriptor.get("terminal_rows"))
            if (int(descriptor["prefix_length"]) - int(descriptor["computed_length"]) != trunk
                    or trunk < 0 or scheduled != trunk + tree.node_count):
                raise RuntimeError("external_tree verification must schedule one complete tree")
            root_position = int(runner.input_batch.num_computed_tokens_cpu[index])
            # Logical row 0 is the (virtual) canonical root: at trunk>=1 it is
            # physical row 0; at trunk==0 no physical row is the root and node
            # row r occupies physical row r-1 with position trunk-1+depth.
            logical = tuple(range(trunk)) + tuple(
                trunk - 1 + depth for depth in tree.position_offsets[1:])
            runner.positions[cursor:cursor + scheduled].copy_(
                torch.tensor(logical, device=runner.positions.device,
                             dtype=runner.positions.dtype) + root_position)
            if hybrid_mrope:
                runner.mrope_positions.gpu[:, cursor:cursor + scheduled].copy_(
                    runner.positions[cursor:cursor + scheduled].unsqueeze(0).expand(3, -1))
        cursor += scheduled


def commit_retained_tree(engine, request_id, determination, prefix_length, tokens, *,
                         allow_missing=False, kv_commit_write=False, frontier_cap=None):
    """Commit verified tokens, optionally copying off-branch KV between steps.

    frontier_cap is the hub-computed absolute cap: end when this round armed a
    T=0 forward (the shared trunk is retained and the fully verified extent may
    commit through the final accepted token), else None meaning end-1 as always
    (the final root is replayed for its logits on the next round).
    """
    from mm_infer.phase3_vllm_tree_accept import copy_physical_kv_rows_

    core = engine.engine_core.engine_core
    if type(core.model_executor).__name__ != "UniProcExecutor":
        raise RuntimeError("external_tree commit currently requires UniProcExecutor")
    runner = core.model_executor.driver_worker.worker.model_runner
    from mm_infer.vllm_bridge.qwen35_gdn_tree import uses_canonical_replay, commit_replay
    if uses_canonical_replay(runner):
        return commit_replay(engine, request_id, determination, prefix_length, tokens)
    request = core.scheduler.requests[request_id]
    cached = runner.requests[request_id]
    tokens = tuple(tokens)
    if not tokens or any(isinstance(token, bool) or not isinstance(token, int)
                         or token < 0 or token >= runner.input_batch.vocab_size for token in tokens):
        raise ValueError("retained-tree acceptance requires valid nonempty tokens")
    if request.num_tokens != prefix_length or cached.num_tokens != prefix_length:
        raise RuntimeError("canonical prefix changed before retained-tree acceptance")
    if prefix_length + len(tokens) > runner.max_model_len:
        raise RuntimeError("retained-tree acceptance exceeds model context")
    state = getattr(runner, "_external_tree_kv", {}).get(request_id)
    if state is None:
        raise RuntimeError("canonical commit has no retained tree state")
    if state.identity is None or state.identity[1] != prefix_length or determination < state.identity[0]:
        raise RuntimeError("retained KV canonical identity mismatch")
    manager = core.scheduler.kv_cache_manager
    owned = _owned_blocks(manager, request_id, cached)
    old = request.num_computed_tokens
    end = prefix_length + len(tokens)
    # Authoritative canonical tokens come from the persistent scheduler request:
    # at batch>1 the committing request need not be the last-scheduled one, so the
    # transient input_batch row is not a valid source.
    canonical_now = tuple(int(token) for token in request.all_token_ids[:prefix_length])
    index = runner.input_batch.req_id_to_index.get(request_id)
    if index is not None and hasattr(runner.input_batch, "block_table"):
        tables = runner.input_batch.block_table.block_tables
        if len(tables) != 1:
            raise RuntimeError("retained KV requires one CPU block table")
        table = tables[0]
        count = int(table.num_blocks_per_row[index])
        cpu_blocks = tuple(int(block) for block in table.block_table.np[index, :count])
        if owned is not None and (cpu_blocks != owned or
                                  (state.valid and table.block_size != state.block_size)):
            raise RuntimeError("retained KV CPU block table differs from allocator ownership")
    if (state.valid and owned is not None and
            max((row.slot for row in state.rows), default=state.root_slot or 0)
            >= min(int(cache.shape[1] * cache.shape[2]) for cache in runner.kv_caches)):
        raise RuntimeError("retained KV source lacks allocated cache capacity")
    # The final root is normally replayed for its logits on the next round, so
    # the commit frontier caps at end-1. A T=0 round retains the shared trunk:
    # the hub raises the cap to end, allowing the fully verified extent to
    # commit through the final accepted token (the next determination then
    # rewinds one row before its mandatory T=1 root replay if required).
    limit = end - 1
    if frontier_cap is not None:
        if type(frontier_cap) is not int or frontier_cap not in (end - 1, end):
            raise RuntimeError("retained tree frontier cap must be end-1 or end")
        limit = frontier_cap
    valid = bool(state.valid and state.request_id == request_id and owned is not None
                 and tuple(owned[:len(state.blocks)]) == state.blocks
                 and state.canonical_extent >= prefix_length
                 and state.root_slot is not None
                 and state.root_slot == state.slot_at(prefix_length - 1)
                 and state.canonical_tokens[:prefix_length] == canonical_now)
    if state.valid and owned is not None and tuple(owned[:len(state.blocks)]) != state.blocks:
        raise RuntimeError("retained KV block ownership changed since capture")
    if state.valid and owned is not None and len(owned) < len(state.blocks):
        raise RuntimeError("retained KV speculative allocation was released")
    if (state.valid and owned is not None and state.root_slot is not None
            and state.canonical_extent < prefix_length):
        raise RuntimeError("retained KV canonical root was not computed")
    if state.valid and owned is not None and (state.root_slot is not None
            and state.root_slot != state.slot_at(prefix_length - 1)):
        raise RuntimeError("retained KV root ownership changed since capture")
    if state.valid and owned is not None and state.canonical_tokens[:prefix_length] != canonical_now:
        raise RuntimeError("retained KV canonical tokens changed since capture")
    reason = "missing_physical_provenance" if not valid else "unmatched"
    frontier = old
    zero_copy = 0
    copied = 0
    copied_bytes = 0
    source_slots = []
    destination_slots = []
    if valid:
        if old > prefix_length or state.canonical_extent < prefix_length:
            raise RuntimeError("retained KV frontier exceeds canonical physical extent")
        frontier = min(limit, state.canonical_extent)
        rows = state.rows
        for offset in range(max(0, frontier - prefix_length), max(0, end - prefix_length)):
            position = prefix_length + offset
            destination = state.slot_at(position)
            match = next((row for row in rows if row.position == position
                          and row.tokens == tokens[:offset + 1]
                          and row.slot == destination), None)
            if match is not None:
                zero_copy += 1
                frontier = min(limit, position + 1)
                state.canonical_extent = max(state.canonical_extent, position + 1)
                reason = "in_place"
                continue
            if not kv_commit_write:
                reason = "write_disabled"
                break
            # A row may be relocated only when every previous row of the
            # selected branch has already become canonical (possibly copied).
            match = next((row for row in rows if row.position == position
                          and row.tokens == tokens[:offset + 1]), None)
            if match is None:
                reason = "unmatched"
                break
            if (destination is None or position // state.block_size >= len(owned)
                    or destination // state.block_size not in owned):
                reason = "destination_unallocated"
                break
            block_index = position // state.block_size
            live_blocks = manager.coordinator.single_type_managers[0].req_to_blocks[request_id]
            if live_blocks[block_index].ref_cnt != 1:
                reason = "destination_shared"
                break
            if position == limit:
                reason = "final_root_replay"
                break
            source_slots.append(match.slot)
            destination_slots.append(destination)
            copied += 1
            frontier = min(limit, position + 1)
            reason = "copied"
        # A previously canonical extent is valid only for the same token sequence.
        overlap = min(frontier, len(state.canonical_tokens))
        if overlap > prefix_length and state.canonical_tokens[prefix_length:overlap] != tokens[:overlap - prefix_length]:
            frontier = min(old, prefix_length)
            zero_copy = copied = 0
            source_slots.clear()
            destination_slots.clear()
            reason = "canonical_suffix_mismatch"
        # Copying into canonical slots may overwrite other speculative rows.
        if source_slots:
            if any(slot not in {row.slot for row in rows} for slot in source_slots):
                raise RuntimeError("retained KV copy lost its verified source")
            copied_bytes = copy_physical_kv_rows_(runner.kv_caches,
                source_slots=source_slots, destination_slots=destination_slots,
                owned_blocks=owned, block_size=state.block_size)
            state.rows = tuple(row for row in state.rows if row.slot not in destination_slots)
        if frontier > state.canonical_extent:
            state.canonical_extent = frontier
        if limit == end and frontier == end:
            # The T=0 round committed its retained trunk through the final
            # accepted token; no final root replay is scheduled for it.
            reason = "t0_boundary_committed"
    if frontier < old or frontier > limit:
        raise RuntimeError("retained KV commit frontier is invalid")
    state.rebase(identity=(determination, prefix_length), tokens=tokens)
    request.append_output_token_ids(list(tokens))
    request.num_computed_tokens = frontier
    request.spec_token_ids = []
    cached.output_token_ids.extend(tokens)
    cached.num_computed_tokens = frontier
    cached.prev_num_draft_len = 0
    index = runner.input_batch.req_id_to_index.get(request_id)
    if index is not None:
        runner.input_batch.token_ids_cpu[index, prefix_length:end] = tokens
        runner.input_batch.is_token_ids[index, prefix_length:end] = True
        runner.input_batch.num_tokens_no_spec[index] = end
        runner.input_batch.num_computed_tokens_cpu[index] = frontier
        runner.input_batch.spec_token_ids[index].clear()
    if not hasattr(runner, "_external_tree_commit_diagnostics"):
        runner._external_tree_commit_diagnostics = {}
    runner._external_tree_commit_diagnostics[request_id] = dict(
        old_computed=old, new_computed=frontier, prefix_length=prefix_length,
        append_length=len(tokens), valid_canonical_extent=max(old, state.canonical_extent),
        zero_copy_rows=zero_copy, copied_rows=copied, copied_bytes=copied_bytes,
        kv_commit_write=bool(kv_commit_write), reason=reason)
    return frontier
