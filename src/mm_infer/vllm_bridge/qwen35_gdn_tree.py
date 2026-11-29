"""Branch-isolated native GDN tree execution with conservative canonical replay.

Only the tree's projected rows are recurrently evaluated. Quantized projections
and full-attention TREE_ATTN remain native vLLM operations. Speculative GDN
states never overwrite the canonical cache. The missing canonical trunk is
advanced up to (but excluding) its final root. Accepted tokens are replayed on
the next round; retained-KV promotion and CUDA graphs are intentionally absent.
"""
from __future__ import annotations

from types import MethodType

from mm_infer.protocol.compact_tree_layout import build_compact_tree


def tree_row_parents(descriptor):
    tree = build_compact_tree(
        descriptor['paths'], width=descriptor['width'], depth=descriptor['depth'],
        shared_prefixes=descriptor.get('shared_prefixes', False),
    )
    trunk = int(descriptor['prefix_length']) - int(descriptor['computed_length'])
    if trunk < 1:
        raise RuntimeError('Qwen3.5 canonical-replay trees require a nonempty trunk')
    parents = tuple(range(-1, trunk - 1)) + tuple(
        trunk - 1 + parent for parent in tree.parent_rows)
    return tree, parents


def evaluate_rows(parents, initial, step):
    """Evaluate each row from a private copy of its parent's recurrent state."""
    states, outputs = [], []
    for row, parent in enumerate(parents):
        if parent < -1 or parent >= row:
            raise ValueError('GDN tree parent must precede its child')
        source = initial if parent == -1 else states[parent]
        private = tuple(value.clone() for value in source)
        output = step(row, private)
        states.append(private)
        outputs.append(output)
    return outputs


def _tree_core(layer, mixed_qkv, b, a, core_attn_out):
    import torch
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.gdn_linear_attn import (
        causal_conv1d_update, fused_sigmoid_gating_delta_rule_update,
        is_conv_state_dim_first,
    )
    from mm_infer.vllm_bridge.resident_logits_hook import _ensure_direct_gate
    gate = _ensure_direct_gate()
    descriptors = gate.tree_descriptors if gate and gate.active and gate.external_tree else {}
    if not descriptors:
        return layer._mm_original_gdn_core(mixed_qkv, b, a, core_attn_out)
    if len(descriptors) != 1:
        raise RuntimeError('Qwen3.5 native tree currently requires one request per worker')
    descriptor = next(iter(descriptors.values()))
    tree, parents = tree_row_parents(descriptor)
    metadata = get_forward_context().attn_metadata[layer.prefix]
    if metadata.num_actual_tokens != len(parents):
        raise RuntimeError('GDN metadata rows differ from the validated tree')
    indices = (metadata.spec_state_indices_tensor[:, 0]
               if metadata.spec_sequence_masks is not None
               else metadata.non_spec_state_indices_tensor)
    if indices is None or indices.numel() != 1:
        raise RuntimeError('GDN tree must own exactly one canonical state')
    index = int(indices[0])
    conv, recurrent = layer.kv_cache
    conv = conv if is_conv_state_dim_first() else conv.transpose(-1, -2)
    # Native kernels reserve block 0 as padding, including private buffers.
    initial = tuple(torch.cat((torch.zeros_like(value[index:index + 1]),
                               value[index:index + 1]), dim=0)
                    for value in (conv, recurrent))
    private_index = torch.ones(1, dtype=torch.int32, device=mixed_qkv.device)
    if int(descriptor['computed_length']) == 0:
        for value in initial:
            value.zero_()
    weights = layer.conv1d.weight.view(layer.conv1d.weight.size(0), -1)
    trunk = int(descriptor['prefix_length']) - int(descriptor['computed_length'])

    def step(row, state):
        conv_output = causal_conv1d_update(
            mixed_qkv[row:row + 1].clone(), state[0], weights,
            layer.conv1d.bias, layer.activation, validate_data=False,
            conv_state_indices=private_index,
        )
        q, k, v = layer.rearrange_mixed_qkv(conv_output)
        result, _ = fused_sigmoid_gating_delta_rule_update(
            A_log=layer.A_log, a=a[row:row + 1], b=b[row:row + 1],
            dt_bias=layer.dt_bias, q=q, k=k, v=v,
            initial_state=state[1], inplace_final_state=True,
            ssm_state_indices=private_index,
            use_qk_l2norm_in_kernel=True,
        )
        if row == trunk - 2:
            # Only verified canonical input, excluding the replayed root.
            conv[index].copy_(state[0][1])
            recurrent[index].copy_(state[1][1])
        return result.squeeze(0)

    outputs = evaluate_rows(parents, initial, step)
    for row, output in enumerate(outputs):
        core_attn_out[row:row + 1].copy_(output)


def install_gdn_tree_adapter(model):
    from vllm.model_executor.layers.mamba.gdn_linear_attn import GatedDeltaNetAttention
    count = 0
    for layer in model.modules():
        if isinstance(layer, GatedDeltaNetAttention):
            layer._mm_original_gdn_core = layer._forward_core
            layer._forward_core = MethodType(_tree_core, layer)
            count += 1
    if count == 0:
        raise RuntimeError('Qwen3.5 tree adapter found no GDN layers')
    model._mm_hybrid_tree_replay = True


def uses_canonical_replay(runner):
    get_model = getattr(runner, 'get_model', None)
    return bool(callable(get_model) and getattr(get_model(), '_mm_hybrid_tree_replay', False))


def commit_replay(engine, request_id, determination, prefix_length, tokens):
    """Append canonical tokens without falsely promoting speculative GDN/KV."""
    core = engine.engine_core.engine_core
    runner = core.model_executor.driver_worker.worker.model_runner
    request, cached = core.scheduler.requests[request_id], runner.requests[request_id]
    tokens = tuple(tokens)
    if (not tokens or request.num_tokens != prefix_length or cached.num_tokens != prefix_length
            or prefix_length + len(tokens) > runner.max_model_len
            or any(type(t) is not int or not 0 <= t < runner.input_batch.vocab_size for t in tokens)):
        raise RuntimeError('Invalid Qwen3.5 canonical tree commit')
    identity = getattr(runner, '_mm_hybrid_tree_identities', {}).get(request_id)
    if identity is None or identity[1] != prefix_length or determination < identity[0]:
        raise RuntimeError('Qwen3.5 commit lacks matching tree verification')
    old = request.num_computed_tokens
    request.append_output_token_ids(list(tokens))
    request.spec_token_ids = []
    cached.output_token_ids.extend(tokens)
    cached.num_computed_tokens = old
    cached.prev_num_draft_len = 0
    index = runner.input_batch.req_id_to_index.get(request_id)
    if index is not None:
        end = prefix_length + len(tokens)
        runner.input_batch.token_ids_cpu[index, prefix_length:end] = tokens
        runner.input_batch.is_token_ids[index, prefix_length:end] = True
        runner.input_batch.num_tokens_no_spec[index] = end
        runner.input_batch.num_computed_tokens_cpu[index] = old
        runner.input_batch.spec_token_ids[index].clear()
    runner._mm_hybrid_tree_identities[request_id] = (determination, prefix_length + len(tokens))
    if not hasattr(runner, '_external_tree_commit_diagnostics'):
        runner._external_tree_commit_diagnostics = {}
    runner._external_tree_commit_diagnostics[request_id] = dict(
        old_computed=old, new_computed=old, prefix_length=prefix_length,
        append_length=len(tokens), valid_canonical_extent=old,
        zero_copy_rows=0, copied_rows=0, copied_bytes=0,
        kv_commit_write=False, reason='hybrid_canonical_replay')
    return old
