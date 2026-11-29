from __future__ import annotations

import json
import os
import time
from mm_infer.observability import speed_span
import socket
from mm_infer.protocol.native_gate import concrete_request_ids, recv_frame, send_frame
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

_DIRECT_GATE: "DirectExternalGate | None" = None


def _replace_sampled_tokens(sampled_token_ids, token_rows):
    if sampled_token_ids.ndim not in {1, 2} or sampled_token_ids.shape[0] != len(token_rows):
        raise RuntimeError(
            f"external token shape mismatch: sampled={tuple(sampled_token_ids.shape)} rows={len(token_rows)}"
        )
    original = sampled_token_ids.reshape(len(token_rows), -1).clone()
    external_width = max((len(row) for row in token_rows if row is not None), default=0)
    output_width = max(1, int(original.shape[1]), external_width)
    replacement = sampled_token_ids.new_full((len(token_rows), output_width), -1)
    for index, token_ids in enumerate(token_rows):
        if token_ids is None:
            replacement[index, : original.shape[1]].copy_(original[index])
        elif token_ids:
            replacement[index, : len(token_ids)] = sampled_token_ids.new_tensor(token_ids)
    if sampled_token_ids.ndim == 1 and output_width == 1:
        sampled_token_ids.copy_(replacement[:, 0])
        return sampled_token_ids
    if tuple(sampled_token_ids.shape) == tuple(replacement.shape):
        sampled_token_ids.copy_(replacement)
        return sampled_token_ids
    return replacement


class DirectExternalGate:
    """One native vLLM verification frame and one blocking hub resolution."""
    def __init__(self, connection: object) -> None:
        self.connection = connection
        self.generation = 0
        self.request_ids: tuple[str, ...] = ()
        self.request_positions: dict[str, frozenset[int]] = {}
        self.top_k = 0
        self.active = False
        self.capture_enabled = True
        self.captured = False
        self.rows: tuple[tuple[str, int], ...] = ()
        self.logits = None
        self.log_z = None
        self.step_enabled = False
        self.capture_metadata: dict[str, object] = {}
        self.sampler_request_ids: tuple[str, ...] = ()
        self.resolved_tokens: dict[str, tuple[int, ...] | None] = {}
        self.resolved_keep_trunk: dict[str, bool] = {}
        self.external_tree = False
        self.tree_descriptors = {}
        self.step_prepared = False
        self.sampling_bypassed = False
    def _send(self, message: dict[str, object]) -> None:
        send_frame(self.connection, message)

    def _recv(self) -> dict[str, object]:
        return recv_frame(self.connection)

    def _await_arm(self) -> None:
        if self.active:
            return
        message = self._recv()
        _gate_debug("arm_frame", message=message)
        if message.get("type") != "arm":
            raise RuntimeError(f"direct gate expected arm, got {message!r}")
        generation = int(message["generation"])
        if generation <= self.generation:
            raise RuntimeError("native gate arm generation did not advance")
        request_ids = concrete_request_ids(message["request_ids"])
        self.generation = generation
        self.request_ids = request_ids
        self.request_positions = {
            str(request_id): frozenset(int(position) for position in positions)
            for request_id, positions in (message.get("positions_by_request") or {}).items()
        }
        if set(self.request_positions) - set(self.request_ids):
            raise ValueError("native gate positions name unknown requests")
        if any(not positions or any(pos < 0 for pos in positions)
               for positions in self.request_positions.values()):
            raise ValueError("native gate positions must be nonempty and nonnegative")
        self.tree_descriptors = message.get("tree_by_request", {})
        if set(self.tree_descriptors) - set(self.request_ids):
            raise ValueError("tree descriptors name unknown requests")
        self.top_k = int(message["top_k"])
        if self.top_k <= 0:
            raise ValueError("native gate top_k must be positive")
        self.capture_enabled = bool(message.get("capture", True))
        self.captured = False
        self.rows = ()
        self.logits = None
        self.log_z = None
        self.resolved_tokens = {}
        self.active = True

    def capture(self, *, row_keys, logits) -> None:
        if not self.active:
            self._await_arm()
        if not self.capture_enabled:
            return
        import torch
        from mm_infer.observability import latency_trace as latency
        for request_id in self.request_ids:
            latency.mark("worker.gate_capture.enter", request_id=request_id,
                         generation=self.generation)
        capture_started = time.perf_counter()
        if self.captured:
            raise RuntimeError("direct gate captured logits more than once")
        if len(row_keys) != int(logits.shape[0]):
            raise RuntimeError(
                f"direct gate row mismatch: keys={len(row_keys)} logits={int(logits.shape[0])}"
            )
        all_rows = tuple((str(rid), int(pos)) for rid, pos in row_keys)
        self.sampler_request_ids = tuple(dict.fromkeys(rid for rid, _ in all_rows))
        if set(self.request_ids) - set(self.sampler_request_ids):
            raise RuntimeError("native gate capture is missing armed requests")
        selected_indices = tuple(
            index for index, (request_id, position_index) in enumerate(all_rows)
            if request_id in self.request_ids and (
                request_id not in self.request_positions
                or position_index in self.request_positions[request_id]
            )
        )
        if any((rid, pos) not in all_rows for rid, positions in self.request_positions.items()
               for pos in positions):
            raise RuntimeError("native gate capture is missing requested positions")
        if not selected_indices:
            raise RuntimeError("direct gate requested no rows from native verification")
        self.rows = tuple(all_rows[index] for index in selected_indices)
        self.logits = logits.detach().index_select(0, logits.new_tensor(selected_indices, dtype=torch.long))
        self.log_z = self.logits.float().logsumexp(dim=-1)
        # Transfer all selected rows together, rather than synchronizing once
        # for token IDs, values and normalizer of every individual column.
        values, ids = torch.topk(
            self.logits.float(), min(self.top_k, int(self.logits.shape[1])), dim=-1
        )
        token_rows = ids.cpu().tolist()
        logit_rows = values.cpu().tolist()
        normalizers = self.log_z.cpu().tolist()
        rows = [
            {"request_id": request_id, "position_index": position_index,
             "token_ids": token_rows[index], "logits": logit_rows[index],
             "log_normalizer": normalizers[index]}
            for index, (request_id, position_index) in enumerate(self.rows)
        ]
        self.captured = True
        _gate_debug("capture", generation=self.generation, row_count=len(rows))
        self._send({
            **self.capture_metadata,
            "type": "capture", "generation": self.generation,
            "request_ids": list(self.request_ids), "rows": rows,
            "has_logits": True, "logits_request_ids": list(self.request_ids),
        })
        elapsed_ms = (time.perf_counter() - capture_started) * 1000.0
        for rid in self.request_ids:
            speed_span(rid, "gate_capture_transfer_wall", elapsed_ms)

    def _row(self, request_id: str, position_index: int) -> int:
        try:
            return self.rows.index((str(request_id), int(position_index)))
        except ValueError as exc:
            raise RuntimeError(
                f"direct gate row missing: {request_id}:{position_index}"
            ) from exc

    def query(self, message: dict[str, object]) -> dict[str, object]:
        if int(message.get("generation", -1)) != self.generation:
            raise RuntimeError("native gate query generation mismatch")
        if self.logits is None or self.log_z is None:
            raise RuntimeError("direct gate query before capture")
        import torch
        row = self._row(str(message["request_id"]), int(message.get("position_index", 0)))
        operation = str(message["operation"])
        vocab_size = int(self.logits.shape[1])
        if operation == "topk":
            values, ids = torch.topk(self.logits[row].float(), min(int(message["k"]), vocab_size))
            return {
                "type": "query_result", "generation": self.generation,
                "request_id": str(message["request_id"]),
                "position_index": int(message.get("position_index", 0)),
                "vocab_size": vocab_size, "log_normalizer": float(self.log_z[row]),
                "token_ids": [int(value) for value in ids.cpu().tolist()],
                "logits": [float(value) for value in values.cpu().tolist()],
            }
        if operation == "gather":
            token_ids = list(dict.fromkeys(int(value) for value in message["token_ids"]))
            if any(value < 0 or value >= vocab_size for value in token_ids):
                raise IndexError(f"token ID outside vocabulary size {vocab_size}")
            indices = torch.tensor(token_ids, device=self.logits.device, dtype=torch.long)
            values = (self.logits[row].index_select(0, indices).float() - self.log_z[row]).cpu().tolist()
            return {
                "type": "query_result", "generation": self.generation,
                "request_id": str(message["request_id"]),
                "logprobs": {str(token): float(value) for token, value in zip(token_ids, values)},
            }
        if operation == "tfs":
            return {
                "type": "query_result", "generation": self.generation,
                "request_id": str(message["request_id"]),
                "tfs_token_ids": _tail_free_token_ids_gpu(self.logits[row], z=float(message["z"])),
            }
        raise ValueError(f"unknown direct gate query: {operation}")

    def wait_resolution(self, sampled_token_ids):
        if not self.step_enabled and not self.active:
            self.step_prepared = False
            # Tree prefill must not create a model-selected canonical token.
            if self.external_tree:
                if self.sampling_bypassed:
                    self.sampling_bypassed = False
                    return sampled_token_ids
                return _replace_sampled_tokens(sampled_token_ids, [()] * sampled_token_ids.shape[0])
            return sampled_token_ids
        if not self.active:
            self._await_arm()
        if self.capture_enabled and not self.captured:
            raise RuntimeError("native gate sampler reached without a capture")
        if not self.capture_enabled:
            self.active = False
            self.step_prepared = False
            return sampled_token_ids
        wait_started = time.perf_counter()
        resolved = {}
        keep_trunks: dict[str, bool] = {}
        while True:
            message = self._recv()
            if message.get("type") == "query":
                self._send(self.query(message))
                continue
            if message.get("type") != "resolve":
                raise RuntimeError(f"direct gate expected resolve, got {message!r}")
            if int(message.get("generation", -1)) != self.generation:
                raise RuntimeError("direct gate resolution generation mismatch")
            finished = message.get("finished_by_request", {})
            tokens = message.get("tokens_by_request", {})
            keep = message.get("keep_trunk_by_request") or {}
            if any(not isinstance(value, bool) or str(rid) not in self.request_ids
                   or str(rid) not in tokens for rid, value in keep.items()):
                raise ValueError("native gate keep_trunk must name resolved requests with booleans")
            keep_trunks.update({str(rid): True for rid, value in keep.items() if value})
            if not tokens or set(finished) - set(tokens):
                raise ValueError("native gate resolution must identify its requests")
            if any(not isinstance(value, bool) for value in finished.values()):
                raise ValueError("native gate finished flags must be boolean")
            for request_id, token_ids in tokens.items():
                rid = str(request_id)
                if rid not in self.request_ids:
                    raise RuntimeError(f"unknown direct gate resolution: {rid}")
                if self.sampling_bypassed and token_ids != []:
                    raise RuntimeError("logical-only tree sampling bypass requires empty resolution")
                if token_ids is not None and any(
                    isinstance(token, bool) or not isinstance(token, int) or token < 0
                    or (self.logits is not None and token >= self.logits.shape[1])
                    for token in token_ids
                ):
                    raise ValueError("native gate resolution contains invalid token IDs")
                if rid in resolved:
                    raise RuntimeError(f"duplicate direct gate resolution: {rid}")
                resolved[rid] = None if token_ids is None else tuple(int(value) for value in token_ids)
            if set(resolved) == set(self.request_ids):
                if self.external_tree and any(tokens for tokens in resolved.values()):
                    raise RuntimeError("compact tree resolution must be logical-only")
                elapsed_ms = (time.perf_counter() - wait_started) * 1000.0
                for rid in self.request_ids:
                    speed_span(rid, "gate_resolution_wall", elapsed_ms)
                self.resolved_tokens = resolved
                self.resolved_keep_trunk = keep_trunks
                self.active = False
                self.step_enabled = False
                self.step_prepared = False
                if self.sampling_bypassed:
                    self.sampling_bypassed = False
                    return sampled_token_ids
                return _replace_sampled_tokens(
                    sampled_token_ids,
                    [resolved.get(rid) for rid in self.sampler_request_ids]
                )


def _gate_debug(event: str, **fields: object) -> None:
    path = os.getenv("MM_INFER_PHASE1_GATE_TRACE_PATH", "").strip()
    if not path:
        return
    import time
    with open(path, "a", encoding="utf-8") as handle:
        import json
        handle.write(json.dumps({"ts": time.time(), "pid": os.getpid(), "event": event, **fields}, sort_keys=True) + "\n")


def _ensure_direct_gate() -> DirectExternalGate | None:
    global _DIRECT_GATE
    if _DIRECT_GATE is None:
        fd_text = os.getenv("MM_INFER_PHASE1_EXTERNAL_GATE_FD", "").strip()
        _gate_debug("ensure", fd=fd_text)
        if fd_text:
            try:
                _DIRECT_GATE = DirectExternalGate(socket.socket(fileno=os.dup(int(fd_text))))
                _gate_debug("bound", fd=fd_text)
            except BaseException as exc:
                _gate_debug("bind_error", fd=fd_text, error=repr(exc))
                raise
    return _DIRECT_GATE


def configure_external_gate(connection: object | None) -> None:
    global _DIRECT_GATE
    _DIRECT_GATE = None if connection is None else DirectExternalGate(connection)


def prepare_native_gate_step(worker: object, enabled: bool, metadata: dict | None = None) -> None:
    """Configure the hook through vLLM's existing executor RPC, not its socket."""
    gate = _ensure_direct_gate()
    if gate is None:
        if enabled:
            raise RuntimeError("native gate endpoint is missing in vLLM worker")
        return
    if gate.active:
        raise RuntimeError("cannot start a native step before gate resolution")
    runner = getattr(worker, "model_runner", None)
    spec = getattr(runner, "speculative_config", None)
    gate.external_tree = getattr(spec, "method", None) == "external_tree"
    if gate.external_tree:
        from mm_infer.vllm_bridge.tree_work_accounting import prepare_work_phase
        prepare_work_phase(runner, (metadata or {}).get("work_phase_by_request", {}))
    gate.step_prepared = True
    gate.sampling_bypassed = False
    gate.step_enabled = enabled
    gate.capture_metadata = metadata or {}


def maybe_skip_external_tree_sampling(*, logits, request_ids, sampling_metadata,
                                      spec_decode_metadata):
    """Return native-shaped empty output only for authoritative tree-only steps."""
    if os.getenv("MM_INFER_PHASE1_EXTERNAL_TOKEN_GATE") != "1":
        return None
    gate = _ensure_direct_gate()
    if gate is None or not gate.step_prepared or not gate.external_tree:
        return None
    # Native sampling must retain its RNG and requested-logprobs semantics.
    if (not sampling_metadata.all_greedy
            or sampling_metadata.generators
            or sampling_metadata.max_num_logprobs is not None
            or getattr(sampling_metadata, "logprob_token_ids", None)):
        return None
    if gate.step_enabled or gate.active:
        if (not gate.step_enabled or not gate.active or not gate.capture_enabled
                or not gate.captured
                or tuple(request_ids) != gate.sampler_request_ids
                or set(request_ids) != set(gate.request_ids)
                or set(gate.tree_descriptors) != set(request_ids)
                or any(descriptor.get("logical_commit_only") is not True
                       for descriptor in gate.tree_descriptors.values())):
            return None
    elif spec_decode_metadata is not None:
        # An unarmed step is WARM only, never an implicit tree verification.
        return None
    import torch
    width = 1 if spec_decode_metadata is None else spec_decode_metadata.max_spec_len + 1
    output = torch.full((len(request_ids), width), -1, dtype=torch.int32,
                        device=logits.device)
    gate.sampling_bypassed = True
    return output


def capture_processed_logits(logits: "torch.Tensor") -> None:
    return


def capture_verification_logits(*, scheduler_output: object, input_batch: object, logits: "torch.Tensor", model_runner: object | None = None, slot_mappings: object | None = None) -> None:
    if os.getenv("MM_INFER_PHASE1_EXTERNAL_TOKEN_GATE") != "1":
        return
    gate = _ensure_direct_gate()
    if gate is not None and not gate.step_enabled:
        return
    if gate is not None and not gate.active:
        gate._await_arm()
    if gate is not None and not gate.capture_enabled:
        return
    request_ids = list(getattr(input_batch, "req_ids", []) or [])
    proposals = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
    # External-tree steps are trunk-aware: an armed descriptor with
    # computed_length == prefix_length (T=0) schedules exactly node_count rows
    # and carries no physical root row, so its logical keys start at 1. Every
    # other step keeps the native draft+1 layout (logical row 0 is the root).
    tree_descriptors = (gate.tree_descriptors
                        if gate is not None and gate.external_tree else {})
    row_keys = []
    for request_id in request_ids:
        proposal = proposals.get(request_id, ())
        descriptor = tree_descriptors.get(str(request_id))
        first_row = 0
        if descriptor is not None and "prefix_length" in descriptor:
            prefix = int(descriptor["prefix_length"])
            computed = int(descriptor.get("computed_length", prefix - 1))
            trunk = prefix - computed
            if trunk < 0:
                raise RuntimeError("external tree trunk cannot be negative")
            if trunk == 0:
                if len(proposal) < 1:
                    raise RuntimeError("zero-trunk verification requires tree nodes")
                first_row = 1
        for position_index in range(first_row, len(proposal) + 1):
            row_keys.append((str(request_id), position_index))
    if len(row_keys) != int(logits.shape[0]):
        raise RuntimeError(
            f"native gate verification row mismatch: layout={len(row_keys)} logits={int(logits.shape[0])}"
        )
    if gate is None:
        raise RuntimeError("native gate endpoint is missing in vLLM worker")
    progress = gate.capture_metadata.get("progress_by_request", {})
    scheduled = getattr(scheduler_output, "num_scheduled_tokens", {})
    computed = getattr(input_batch, "num_computed_tokens_cpu", None)
    if progress and computed is not None:
        for index, request_id in enumerate(request_ids):
            if request_id in progress:
                item = dict(progress[request_id])
                item["num_computed_tokens"] = int(computed[index]) + int(scheduled.get(request_id, 0))
                item["target_reached"] = item["num_computed_tokens"] >= int(item["max_computed_tokens"])
                progress[request_id] = item
    if gate.external_tree:
        if set(gate.tree_descriptors) != set(gate.request_ids):
            raise RuntimeError("external_tree capture requires a descriptor for every request")
        from mm_infer.vllm_bridge.external_tree_state import capture_tree_kv
        profile_capture = bool(os.getenv("MM_INFER_PHASE3_SPEED_TRACE_PATH", "").strip())
        capture_started = time.perf_counter() if profile_capture else None
        capture_tree_kv(model_runner, scheduler_output, slot_mappings, gate.tree_descriptors)
        if capture_started is not None:
            # Host wall time includes slot readback synchronization and kernel
            # launches; it is not retained-KV GPU execution time.
            elapsed_ms = (time.perf_counter() - capture_started) * 1000.0
            for request_id in gate.request_ids:
                speed_span(request_id, "retained_tree_kv_capture_wall", elapsed_ms)
    if gate.external_tree:
        from mm_infer.vllm_bridge.tree_work_accounting import (
            capture_diagnostic_snapshot, capture_work_snapshot,
        )
        gate.capture_metadata["work_by_request"] = capture_work_snapshot(
            model_runner, gate.request_ids)
        gate.capture_metadata["diagnostic_by_request"] = capture_diagnostic_snapshot(
            model_runner, gate.request_ids)
    gate.capture(row_keys=row_keys, logits=logits)


def override_with_external_tokens(sampled_token_ids: "torch.Tensor") -> "torch.Tensor":
    if os.getenv("MM_INFER_PHASE1_EXTERNAL_TOKEN_GATE") != "1":
        return sampled_token_ids
    gate = _ensure_direct_gate()
    if gate is None:
        raise RuntimeError("native gate endpoint is missing in vLLM worker")
    return gate.wait_resolution(sampled_token_ids)


def _target_debug(event: str, **fields: Any) -> None:
    if os.getenv("MM_INFER_PHASE2_TARGET_DEBUG") != "1":
        return
    print(json.dumps({"event": event, **fields}, sort_keys=True), flush=True)

def _tail_free_token_ids_gpu(logits: "torch.Tensor", *, z: float) -> list[int]:
    if not 0.0 < z <= 1.0:
        raise ValueError(f"tfs z must be in (0, 1]: {z}")
    if logits.ndim != 1 or logits.numel() == 0:
        raise ValueError("TFS logits row must be a non-empty vector")

    import torch

    ranked_logits, ranked_ids = torch.sort(logits.detach().float(), descending=True)
    if ranked_logits.numel() <= 2:
        return [int(value) for value in ranked_ids.cpu().tolist()]
    probs = torch.softmax(ranked_logits, dim=0)
    second_derivative = torch.diff(probs, n=2).abs()
    total = second_derivative.sum()
    if not bool(torch.isfinite(total).item()) or float(total.item()) <= 0.0:
        return [int(ranked_ids[0].item())]
    cumulative = torch.cumsum(second_derivative / total, dim=0)
    keep_count = 1 + int((cumulative < z).sum().item())
    keep_count = max(1, min(keep_count, int(ranked_ids.numel())))
    return [int(value) for value in ranked_ids[:keep_count].cpu().tolist()]
