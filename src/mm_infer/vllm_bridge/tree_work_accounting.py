"""Per-request model-execution work for resident external-tree forwards.

All counters are written on the model-runner side after a real model forward.
There is no CUDA synchronization or scheduler-step-count approximation here.
"""
from __future__ import annotations

from mm_infer.protocol.phase3 import Phase3RoleWork

_PHASES = ("initial_prefill", "canonical_warm", "verification")
_FIELDS = tuple(f"{phase}_{unit}" for phase in _PHASES
                for unit in ("forwards", "slots"))


def prepare_work_phase(runner: object, phase_by_request: dict[str, str]) -> None:
    """Set phase during the existing native gate-prepare RPC."""
    if getattr(getattr(runner, "speculative_config", None), "method", None) != "external_tree":
        return
    if any(phase not in _PHASES for phase in phase_by_request.values()):
        raise ValueError("invalid external tree work phase")
    runner._external_tree_work_phase_by_request = dict(phase_by_request)


def _empty_diagnostic() -> dict:
    return {
        "canonical_warm_trunk_slots": 0,
        "verification_trunk_slots": 0,
        "verification_proposal_slots": 0,
        "verification_root_only_forwards": 0,
        "verification_max_depth_histogram": {},
        "verification_path_length_histogram": {},
        "graph_mode_forwards": {},
    }


def _increment(histogram: dict[str, int], key: str) -> None:
    histogram[key] = histogram.get(key, 0) + 1


def record_executed_forward(scheduler_output: object, model_runner: object) -> None:
    """Account CPU scheduler rows in the existing post-model-forward native hook.

    The verified per-step layout and native forward context are still live here.
    Never infer proposal rows from configured width/depth or graph padding.
    """
    if getattr(getattr(model_runner, "speculative_config", None), "method", None) != "external_tree":
        return
    scheduled = getattr(scheduler_output, "num_scheduled_tokens", {})
    phases = getattr(model_runner, "_external_tree_work_phase_by_request", {})
    rows = []
    layouts = None
    for request_id, slots in scheduled.items():
        if type(slots) is not int or slots < 0:
            raise RuntimeError(f"invalid scheduled query count for {request_id}: {slots!r}")
        if slots == 0:
            continue
        phase = phases.get(request_id)
        if phase not in _PHASES:
            raise RuntimeError(f"model execution lacks work phase for {request_id}")
        tree = None
        trunk = slots
        if phase == "verification":
            # Native position/bias validation installs this step-owned layout
            # before the forward. Never reconstruct guessed geometry.
            from mm_infer.vllm_bridge.external_tree_state import _step_tree_layouts
            if layouts is None:
                layouts = _step_tree_layouts(model_runner, scheduler_output)
            if request_id not in layouts:
                raise RuntimeError(f"verification lacks validated tree descriptor for {request_id}")
            tree, trunk = layouts[request_id]
            proposals = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
            if request_id not in proposals:
                raise RuntimeError(f"verification lacks explicit proposal marker for {request_id}")
            if (type(trunk) is not int or trunk < 0 or
                    slots != trunk + tree.node_count or
                    len(proposals[request_id]) != tree.node_count):
                raise RuntimeError(f"verification query rows differ from validated tree for {request_id}")
            # A stale or replaced descriptor is not an executed verification.
            from mm_infer.vllm_bridge.resident_logits_hook import _ensure_direct_gate
            gate = _ensure_direct_gate()
            descriptor = (gate.tree_descriptors.get(request_id) if gate is not None
                          and gate.active and gate.external_tree else None)
            if descriptor is None:
                raise RuntimeError(f"verification lacks active tree descriptor for {request_id}")
            tree.validate_against(token_ids=proposals[request_id],
                                  choices=descriptor.get("choices"),
                                  parent_rows=descriptor.get("parent_rows"),
                                  depths=descriptor.get("depths"),
                                  column_rows=descriptor.get("column_rows"),
                                  terminal_rows=descriptor.get("terminal_rows"))
            if (int(descriptor["prefix_length"]) - int(descriptor["computed_length"])
                    != trunk):
                raise RuntimeError(f"verification trunk differs from descriptor for {request_id}")
        rows.append((request_id, slots, phase, tree, trunk))
    if not rows:
        return
    # Read inside the context manager enclosing the actual model forward.
    from vllm.forward_context import get_forward_context
    mode = get_forward_context().cudagraph_runtime_mode.name
    if mode not in ("NONE", "FULL", "PIECEWISE"):
        raise RuntimeError(f"unsupported executed graph mode: {mode!r}")
    work = getattr(model_runner, "_external_tree_work", None)
    if work is None:
        work = {}
        model_runner._external_tree_work = work
    diagnostics = getattr(model_runner, "_external_tree_diagnostics", None)
    if diagnostics is None:
        diagnostics = {}
        model_runner._external_tree_diagnostics = diagnostics
    for request_id, slots, phase, tree, trunk in rows:
        counters = work.setdefault(request_id, dict.fromkeys(_FIELDS, 0))
        counters[f"{phase}_forwards"] += 1
        counters[f"{phase}_slots"] += slots
        diagnostic = diagnostics.setdefault(request_id, _empty_diagnostic())
        _increment(diagnostic["graph_mode_forwards"], f"{phase}:{mode}")
        if phase == "canonical_warm":
            diagnostic["canonical_warm_trunk_slots"] += slots
        elif phase == "verification":
            diagnostic["verification_trunk_slots"] += trunk
            diagnostic["verification_proposal_slots"] += tree.node_count
            if not tree.node_count:
                diagnostic["verification_root_only_forwards"] += 1
            _increment(diagnostic["verification_max_depth_histogram"],
                       str(max(tree.depths, default=0)))
            for length in tree.lengths:
                _increment(diagnostic["verification_path_length_histogram"], str(length))


def capture_work_snapshot(model_runner: object, request_ids: tuple[str, ...]) -> dict[str, dict]:
    """Copy CPU-only counters immediately before publishing capture."""
    if getattr(getattr(model_runner, "speculative_config", None), "method", None) != "external_tree":
        return {}
    work = getattr(model_runner, "_external_tree_work", {})
    return {request_id: dict(work.get(request_id, dict.fromkeys(_FIELDS, 0)))
            for request_id in request_ids}


def capture_diagnostic_snapshot(model_runner: object, request_ids: tuple[str, ...]) -> dict[str, dict]:
    """Copy cumulative CPU-only diagnostics alongside the existing work frame."""
    if getattr(getattr(model_runner, "speculative_config", None), "method", None) != "external_tree":
        return {}
    diagnostics = getattr(model_runner, "_external_tree_diagnostics", {})
    return {request_id: {key: dict(value) if isinstance(value, dict) else value
                         for key, value in diagnostics.get(request_id, _empty_diagnostic()).items()}
            for request_id in request_ids}


def clear_request_work(runner: object, request_id: str) -> None:
    """Forget counters when the resident request is aborted or finished."""
    getattr(runner, "_external_tree_work", {}).pop(request_id, None)
    getattr(runner, "_external_tree_diagnostics", {}).pop(request_id, None)
    getattr(runner, "_external_tree_work_phase_by_request", {}).pop(request_id, None)


def role_work(counters: dict | None) -> Phase3RoleWork:
    return Phase3RoleWork(**{field: (counters or {}).get(field, 0) for field in _FIELDS})
