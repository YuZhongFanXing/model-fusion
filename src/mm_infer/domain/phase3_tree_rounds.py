"""Phase 3 tree rounds using the Phase 2 resident workers and native gate.

Both roles start before waiting. Captures hold the sampler until the hub sends
its decision; the ordinary worker result acknowledges completion.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
import os
import re
import sys
import time
from mm_infer.observability import speed_span

from mm_infer.domain.worker_process import DualVllmWorker, receive_worker_frames
from mm_infer.protocol.phase2_contract import (
    TargetPhase,
    stable_token_sequence_hash,
)
from mm_infer.protocol.phase3 import ColumnTopKResult
from mm_infer.protocol.compact_tree_layout import build_compact_tree, CompactTreeLayout
from mm_infer.vllm_bridge.tree_work_accounting import role_work
from mm_infer.protocol.phase3 import Phase3WorkSnapshot

_ADVANCED_TREE_ENV = "MM_INFER_PHASE3_ADVANCED_TREE_COMPRESSION"
_T0_MIN_MMINFER = 27
_T0_GATE: tuple[bool, str] | None = None


def _truthy_env(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _evaluate_t0_gate() -> tuple[bool, str]:
    # Default on with mminfer>=27. This gate covers tree layout and
    # retained-boundary behavior, not T=0 on every forward.
    if not _truthy_env(os.environ.get(_ADVANCED_TREE_ENV, "1")):
        return (False, "env-off")
    try:
        from mm_infer.vllm_bridge import install_contract
        lock = json.loads(install_contract.DEFAULT_MANIFEST.read_text(encoding="utf-8"))
        version = str(lock["packages"]["vllm"])
    except Exception as exc:  # unreadable lock: conservatively off.
        print(f"{_ADVANCED_TREE_ENV} enabled but the vllm runtime lock is unreadable ({exc!r}); "
              "advanced tree compression disabled", file=sys.stderr, flush=True)
        return (False, "lock-unreadable")
    match = re.search(r"mminfer(\d+)", version)
    if match is None or int(match.group(1)) < _T0_MIN_MMINFER:
        print(f"{_ADVANCED_TREE_ENV} enabled but runtime vllm {version!r} lacks "
              f"mminfer>={_T0_MIN_MMINFER}; advanced tree compression disabled",
              file=sys.stderr, flush=True)
        return (False, "lock-older")
    return (True, "enabled")


def advanced_tree_compression_enabled() -> bool:
    """Advanced-tree gate (including T=0), cached once per process."""
    global _T0_GATE
    if _T0_GATE is None:
        _T0_GATE = _evaluate_t0_gate()
    return _T0_GATE[0]


def _reset_t0_gate_for_tests() -> None:
    global _T0_GATE
    _T0_GATE = None


@dataclass
class Phase3TreeRounds:
    """Drives one resident session's tree rounds on a base+domain worker pair."""

    base: DualVllmWorker
    domain: DualVllmWorker
    width: int
    depth: int
    top_k: int = 64
    kv_commit_write: bool = False
    # Step 0 (T=0) measurement-only telemetry: bucket each verification round by
    # why it could/could not have run with a zero-length shared trunk. No effect
    # on scheduling; flushed with the request diagnostics.
    t0_counters: dict[str, dict[str, int]] = field(default_factory=dict)
    t0_node_sum: dict[str, int] = field(default_factory=dict)
    t0_node_rounds: dict[str, int] = field(default_factory=dict)
    t0_boundary_verified: dict[str, bool] = field(default_factory=dict)
    # A T=0 proposal attends to resident boundary KV. The production converter
    # requests an empty root only as a root-only forward (no proposal nodes);
    # never synthesize its distribution from speculative boundary logits.
    _diagnostic_by_role: dict[str, dict[str, dict]] = field(default_factory=dict)
    _proposal_rows: list[tuple[int, ...]] = field(default_factory=list)
    _trie_unique_rows: int = 0
    _last_tree_paths: tuple[tuple[int, ...], ...] = ()
    _accepted_tokens: tuple[int, ...] = ()
    _provenance_totals: dict[str, dict[str, int]] = field(default_factory=dict)
    _epoch: dict[tuple[str, str], int] = field(default_factory=dict)
    _prefix_len: dict[str, int] = field(default_factory=dict)
    _pending_generation: dict[str, int] = field(default_factory=dict)
    _determination: int = 0
    _verified_paths: set[tuple[int, ...]] = field(default_factory=set)
    _root_verified: bool = False
    _computed_len: dict[str, int] = field(default_factory=dict)
    _snapshot_index: dict[str, int] = field(default_factory=dict)
    _work_by_role: dict[str, dict[str, dict]] = field(default_factory=dict)
    _canonical_failures: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.kv_commit_write) is not bool:
            raise ValueError("kv_commit_write must be a boolean")

    def _next_epoch(self, worker_name: str, request_id: str) -> int:
        # Each resident worker tracks target epochs in its own scheduler; the
        # client counts per (worker, request), matching that reality.
        key = (worker_name, request_id)
        epoch = self._epoch.get(key, 0) + 1
        self._epoch[key] = epoch
        return epoch

    @staticmethod
    def _check_frontier(label: str, response: dict, request_id: str,
                        expected: int, *, has_logits: bool) -> None:
        progress = response.get("progress_by_request", {}).get(request_id, {})
        computed = progress.get("num_computed_tokens")
        if (response.get("has_logits") is not has_logits
                or isinstance(computed, bool) or not isinstance(computed, int)
                or computed != expected):
            raise RuntimeError(
                f"{label} native frontier mismatch for {request_id}: "
                f"expected={expected}, response={response!r}"
            )

    def open(self, request_id: str, domain_prompt_ids: list[int]) -> None:
        """Add both resident requests, then prefill both to the canonical root."""
        if not domain_prompt_ids:
            raise ValueError("Domain prompt must not be empty")
        if request_id in self._prefix_len:
            raise RuntimeError(f"duplicate resident tree session: {request_id}")
        workers = {"base": self.base, "domain": self.domain}
        for worker in workers.values():
            worker.begin({
                "operation": "open_request", "request_id": request_id,
                "prompt_token_ids": list(domain_prompt_ids), "cache_salt": "",
            })
        for label, response in receive_worker_frames(workers, captures=False).items():
            if response.get("request_id") != request_id:
                raise RuntimeError(f"{label} open acknowledgement mismatch: {response!r}")
        progress_target = len(domain_prompt_ids) - 1
        # The worker already advances native prefill chunks until this target.
        # No second hub-side pump or serial wait is needed.
        for worker in workers.values():
            worker.begin({
                "operation": "target_step", "request_ids": [request_id],
                "targets": [{
                    "request_id": request_id, "phase": TargetPhase.WARM.value,
                    "max_computed_tokens": progress_target,
                    "target_epoch": self._next_epoch(worker.name, request_id),
                    "proposal_token_ids": [],
                    "proposal_hash": stable_token_sequence_hash(()),
                }],
            })
        warm_frames = receive_worker_frames(workers, captures=False)
        self._collect_work(request_id, warm_frames)
        for label, response in warm_frames.items():
            self._check_frontier(label, response, request_id, progress_target,
                                 has_logits=False)
        self._prefix_len[request_id] = len(domain_prompt_ids)
        self._computed_len[request_id] = progress_target

    def build_tree(self, paths: Sequence[Sequence[int]]) -> CompactTreeLayout:
        """Each independent column contributes only its actual draft nodes.

        With T=0 enabled the rectangle is built at exactly the supplied beam
        count instead of padding to the fixed configured width. The padded empty
        columns are pure waste: the caller consumes only the first len(batch)
        columns (phase3_hub.next_distributions), so a padding column's row-0
        answer is discarded -- yet each empty column terminates at logical row 0,
        which makes the round root_required and so re-forwards the boundary trunk
        instead of arming T=0 on the resident KV. A genuine depth-0 beam (an empty
        SUPPLIED path, e.g. a determination's opening root beam) is still kept as
        a column so its boundary answer is captured and row alignment holds.
        Flag-off keeps the fixed-width padding (byte-identical frames).
        """
        width = max(1, len(paths)) if advanced_tree_compression_enabled() else self.width
        return build_compact_tree(paths, width=width, depth=self.depth,
                                  shared_prefixes=advanced_tree_compression_enabled())

    def _collect_work(self, request_id: str, frames: dict[str, dict]) -> None:
        by_role = self._work_by_role.setdefault(request_id, {})
        for role, frame in frames.items():
            work = frame.get("work_by_request", {}).get(request_id)
            if work is None:
                raise RuntimeError(f"{role} external tree work missing for {request_id}")
            current = role_work(work)
            previous = by_role.get(role)
            if previous is not None and any(work[field] < previous[field] for field in previous):
                raise RuntimeError(f"{role} external tree work regressed")
            by_role[role] = current.as_dict()
            diagnostic = frame.get("diagnostic_by_request", {}).get(request_id)
            if diagnostic is not None:
                if (diagnostic.get("verification_trunk_slots", -1)
                        + diagnostic.get("verification_proposal_slots", -1)
                        != current.verification_slots):
                    raise RuntimeError(f"{role} verification trunk/proposal work mismatch")
                self._diagnostic_by_role.setdefault(request_id, {}).setdefault(
                    role, {})["execution"] = diagnostic

    def _record_commit_diagnostics(self, request_id: str, results: dict[str, dict],
                                   *, finished: bool) -> None:
        by_role = self._diagnostic_by_role.setdefault(request_id, {})
        for role, result in results.items():
            diagnostic = result["commit_diagnostic"]
            counters = by_role.setdefault(role, {}).setdefault("commit", {
                "commits": 0, "zero_copy_rows": 0, "copied_rows": 0,
                "copied_bytes": 0, "frontier_advance": 0, "reasons": {},
            })
            counters["commits"] += 1
            for name in ("zero_copy_rows", "copied_rows", "copied_bytes"):
                counters[name] += diagnostic[name]
            counters["frontier_advance"] += (
                diagnostic["new_computed"] - diagnostic["old_computed"])
            reason = diagnostic["reason"]
            counters["reasons"][reason] = counters["reasons"].get(reason, 0) + 1
        if finished:
            self.emit_diagnostics(request_id, complete=True)

    def _t0_bump(self, request_id: str, key: str) -> None:
        counters = self.t0_counters.setdefault(request_id, {})
        counters[key] = counters.get(key, 0) + 1

    def _t0_async_dispatch(self) -> bool:
        # T=0 steps REQUIRE sync scheduling: the native async input-ids rescat
        # assumes the canonical trunk row is first, and a zero-trunk batch has
        # no trunk row. Arm T=0 only while async dispatch is off.
        return os.environ.get("MM_INFER_PHASE1_ASYNC_DISPATCH", "") == "1"

    def _t0_armed(self, request_id: str, domain_tree: CompactTreeLayout, *,
                  root_required: bool) -> bool:
        """Arm only nonempty proposal trees on resident boundary KV.

        The converter requests an uncached root by itself. An empty terminal
        in a tree with proposal nodes therefore violates the production
        converter contract; replay the root rather than inventing its logits.
        """
        if not advanced_tree_compression_enabled() or domain_tree.node_count < 1:
            return False
        if root_required:
            raise RuntimeError("mixed root and proposal tree is not converter-reachable")
        if self.t0_boundary_verified.get(request_id) is not True:
            return False
        computed = self._computed_len.get(request_id)
        prefix = self._prefix_len.get(request_id)
        if computed != prefix and not (
                computed is not None and prefix is not None and computed < prefix
                and set(self._pending_generation) == {"base", "domain"}):
            # A pending physical tree forward may have just computed the root,
            # but the hub adopts its resident KV only on the paired retirement.
            return False
        if domain_tree.node_count > min(1024, self._tree_budget()):
            return False
        if self._t0_async_dispatch():
            self._t0_bump(request_id, "forced_t1_async")
            return False
        return True

    def _record_t0(self, request_id: str, *, oversize: bool, node_count: int,
                   root_required: bool, armed: bool = False) -> None:
        # Measurement only: retain the original eligibility buckets. An empty
        # root is replayed, while only nonempty proposal trees may arm T=0 on
        # resident boundary KV. Async dispatch still forces T=1.
        counters = self.t0_counters.setdefault(request_id, {})
        def bump(key):
            counters[key] = counters.get(key, 0) + 1
        bump("rounds")
        self.t0_node_sum[request_id] = self.t0_node_sum.get(request_id, 0) + node_count
        self.t0_node_rounds[request_id] = self.t0_node_rounds.get(request_id, 0) + 1
        if request_id not in self.t0_boundary_verified:
            bump("forced_first_round")
        elif oversize:
            bump("forced_oversize")
        elif not self.t0_boundary_verified[request_id]:
            bump("forced_off_tree")
        elif root_required and not armed:
            bump("forced_root_required")
        elif node_count < 1:
            bump("forced_no_nodes")
        else:
            bump("eligible")

    def emit_diagnostics(self, request_id: str, *, complete: bool) -> None:
        """Flush after the final canonical commit, including empty Domain appends."""
        rounds = self.t0_node_rounds.get(request_id, 0)
        print(json.dumps({"event": "phase3_tree_diagnostics",
                          "request_id": request_id,
                          "kv_commit_write": self.kv_commit_write,
                          "t0": {"counters": self.t0_counters.get(request_id, {}),
                                 "mean_nodes": (round(self.t0_node_sum.get(request_id, 0)
                                                       / rounds, 4) if rounds else 0)},
                          "complete": complete,
                          "roles": self._diagnostic_by_role.get(request_id, {}),
                          "proposal_provenance": self._provenance_totals.get(request_id, {})},
                         sort_keys=True), flush=True)

    def work_snapshot(self, request_id: str, *, complete: bool = False) -> Phase3WorkSnapshot:
        """Publish the last native work counters; never schedule another model step."""
        by_role = self._work_by_role.get(request_id, {})
        if set(by_role) != {"base", "domain"}:
            raise RuntimeError("both roles must report native work before payload publication")
        index = self._snapshot_index.get(request_id, -1) + 1
        self._snapshot_index[request_id] = index
        return Phase3WorkSnapshot(snapshot_index=index, complete=complete,
                                  base=role_work(by_role["base"]),
                                  domain=role_work(by_role["domain"]))

    def _tree_budget(self) -> int:
        # The worker handshake supplies the scheduler budget; scripted workers
        # without this optional attribute retain the test-friendly upper bound.
        return min(getattr(self.base, "max_num_batched_tokens", 1024),
                   getattr(self.domain, "max_num_batched_tokens", 1024))

    def round_topks(self, request_id: str, round_id: int, *,
                    domain_paths: Sequence[Sequence[int]],
                    base_paths: Sequence[Sequence[int]], on_inflight=None
                    ) -> tuple[ColumnTopKResult, ColumnTopKResult]:
        """One verification round on both engines -> per-column Top-K results
        (one row per column; codec invariant enforced by
        ColumnTopKResult.__post_init__ from the live publish path)."""
        if request_id in self._canonical_failures:
            raise RuntimeError(self._canonical_failures[request_id])
        domain_tree = self.build_tree(domain_paths)
        base_tree = self.build_tree(base_paths)
        if domain_tree.paths != base_tree.paths:
            raise ValueError("base and domain must verify the same tree paths")
        # T=0 eligibility is decided from THIS chunk before retiring the
        # previous chunk, so the resolve can keep the resident boundary KV.
        # An empty root requires a physical T=1 forward.
        positions = domain_tree.terminal_rows
        root_required = 0 in positions
        t0_candidate = self._t0_armed(request_id, domain_tree, root_required=root_required)
        computed_before_retire = self._computed_len[request_id]
        self.retire(request_id, keep_trunk=t0_candidate)
        t0_armed = t0_candidate and self._computed_len[request_id] == self._prefix_len[request_id]
        if t0_candidate and not t0_armed and computed_before_retire == self._prefix_len[request_id]:
            # A previously resident boundary cannot regress on a keep-trunk
            # retire; a pending forward may simply fail its physical KV proof.
            message = "T=0 keep-trunk frontier did not retain the boundary"
            self._canonical_failures[request_id] = message
            raise RuntimeError(message)
        if not t0_armed and advanced_tree_compression_enabled() and (
                self._computed_len[request_id] == self._prefix_len[request_id]):
            # A prior commit retained the boundary, but this chunk needs a
            # physical root row, exceeds the budget, or uses async dispatch.
            # Rewind one row so a T=1 forward can replay the boundary.
            self._rewind_retained_frontier(request_id)
        missing = self._prefix_len[request_id] - self._computed_len[request_id]
        # Bound the attention bias and complete verification by the resident budget.
        capacity = min(1024, self._tree_budget())
        _t0_oversize = False
        if t0_armed:
            if missing != 0:
                # hub/worker disagree on the retained boundary; poison like a bad
                # commit watermark so the request cannot resume on divergent state.
                message = "T=0 keep-trunk frontier did not retain the boundary"
                self._canonical_failures[request_id] = message
                raise RuntimeError(message)
        else:
            if missing + domain_tree.node_count > capacity:
                if domain_tree.node_count + 1 > capacity:
                    raise RuntimeError("external tree exceeds resident token budget")
                self._prepare_canonical_prefix(request_id)
                missing = 1
                _t0_oversize = True
            if missing < 1:
                raise RuntimeError("canonical root is already computed")
        self._record_t0(request_id, oversize=_t0_oversize,
                         node_count=domain_tree.node_count,
                         root_required=root_required,
                         armed=t0_armed)
        max_computed = self._prefix_len[request_id] + domain_tree.node_count
        out: dict[str, ColumnTopKResult] = {}
        round_started = time.perf_counter()
        workers = {"base": (self.base, base_tree), "domain": (self.domain, domain_tree)}
        t0_enabled = advanced_tree_compression_enabled()
        for label, (worker, layout) in workers.items():
            target: dict = {
                "request_id": request_id, "phase": TargetPhase.BOUNDARY_LOGITS.value,
                "max_computed_tokens": max_computed,
                "target_epoch": self._next_epoch(worker.name, request_id),
                "proposal_token_ids": list(layout.token_ids),
                "proposal_hash": stable_token_sequence_hash(layout.token_ids),
            }
            descriptor: dict = {
                "determination": self._determination,
                "prefix_length": self._prefix_len[request_id],
                "computed_length": self._computed_len[request_id],
                # Send the layout's ACTUAL width, not the configured width: with
                # T=0 the tree is built unpadded at len(batch), so the worker must
                # rebuild at that width or it re-pads and its derived
                # terminal_rows/column_rows disagree with this descriptor.
                "width": layout.width, "depth": self.depth,
                "logical_commit_only": True,
                "paths": [list(path) for path in layout.paths],
                "token_ids": list(layout.token_ids),
                "choices": [list(choice) for choice in layout.choices],
                "parent_rows": list(layout.parent_rows),
                "depths": list(layout.depths),
                "column_rows": [list(rows) for rows in layout.column_rows],
                "terminal_rows": list(layout.terminal_rows),
            }
            if layout.shared_prefixes:
                descriptor["shared_prefixes"] = True
            if t0_enabled:
                # Worker-side cross-check of the fused-forward frontier against
                # the canonical extent; no root-logits carry is needed.
                target["trunk_length"] = (self._prefix_len[request_id]
                                          - self._computed_len[request_id])
                descriptor["t0_trunk"] = True
            worker.start_gate(
                {"operation": "target_step", "request_ids": [request_id],
                 "targets": [target]}, request_ids=[request_id], top_k=self.top_k,
                positions_by_request={request_id: list(positions)},
                tree_by_request={request_id: descriptor},
            )
        from mm_infer.observability import latency_trace as latency
        latency.mark("tree.submitted", request_id=request_id, round_id=round_id)
        if on_inflight is not None:
            try:
                on_inflight()
            except BaseException:
                # Both owned workers may be parked at their sampler gates.
                # Fail the engine pair rather than leave an unresolvable round.
                self._canonical_failures[request_id] = "in-flight assignment failed"
                for worker, _ in workers.values():
                    try:
                        worker.close()
                    except Exception:
                        pass
                raise
        try:
            captures = receive_worker_frames(
                {label: worker for label, (worker, _) in workers.items()}, captures=True
            )
        except BaseException as exc:
            self._canonical_failures[request_id] = f"fused canonical tree failed: {exc}"
            raise
        latency.mark("tree.captures_ready", request_id=request_id, round_id=round_id)
        self._collect_work(request_id, captures)
        for label, (worker, _layout) in workers.items():
            capture = captures[label]; generation = int(capture["generation"]); self._pending_generation[label] = generation
            rows = {(str(row["request_id"]), int(row["position_index"])): row for row in capture["rows"]}
            token_rows=[]; logit_rows=[]; normalizers=[]
            for position_index in positions:
                try: row = rows[(request_id, position_index)]
                except KeyError as exc: raise RuntimeError(f"{label} capture lacks row {position_index}") from exc
                token_rows.append(tuple(int(v) for v in row["token_ids"])); logit_rows.append(tuple(float(v) for v in row["logits"])); normalizers.append(float(row["log_normalizer"]))
            out[label] = ColumnTopKResult(request_id=request_id, round_id=round_id, token_ids=tuple(token_rows), logits=tuple(logit_rows), log_normalizers=tuple(normalizers))
        self._root_verified = True
        self._last_tree_paths = tuple(tuple(path) for path in domain_paths)
        # Exact no-cross-forward-KV trie bound for the paths in this forward.
        # The current column-major layout still executes each duplicate row.
        self._trie_unique_rows += len({path[:count]
                                       for path in self._last_tree_paths
                                       for count in range(1, len(path) + 1)})
        # Each proposal query executes once. Shared columns can refer to a
        # single physical row; record its token prefix only once per forward.
        seen_rows = set()
        for path, column_rows in zip(domain_tree.paths, domain_tree.column_rows):
            for count, row in enumerate(column_rows, start=1):
                if row not in seen_rows:
                    seen_rows.add(row)
                    self._proposal_rows.append(path[:count])
        for path in domain_paths:
            for count in range(1, len(path) + 1):
                self._verified_paths.add(tuple(path[:count]))
        if t0_armed:
            self._t0_bump(request_id, "t0_armed")
        speed_span(request_id, "native_round_capture", (time.perf_counter() - round_started) * 1000.0)
        return out["domain"], out["base"]


    def commit(self, request_id: str, accepted_domain_tokens: tuple[int, ...],
               *, finished: bool = False) -> None:
        """Append canonical IDs and retain only physically verified KV coverage."""
        if request_id in self._canonical_failures:
            raise RuntimeError(self._canonical_failures[request_id])
        if not accepted_domain_tokens:
            raise ValueError("tree commit requires a nonempty verified path")
        # A round that armed >=1 T=0 forward keeps its shared trunk resolved and
        # may commit the full verified extent (cap=end); every other round uses
        # today's end-1 cap with the final root replayed next round.
        keep_trunk = advanced_tree_compression_enabled()
        self.retire(request_id, keep_trunk=keep_trunk)
        workers = {"base": self.base, "domain": self.domain}
        prefix = self._prefix_len[request_id]
        frontier_cap = prefix + len(accepted_domain_tokens) if keep_trunk \
            else prefix + len(accepted_domain_tokens) - 1
        commit_started = time.perf_counter()
        try:
            for worker in workers.values():
                commit_message: dict = {
                    "operation": "commit_tree", "request_id": request_id,
                    "determination": self._determination, "prefix_length": prefix,
                    "token_ids": list(accepted_domain_tokens), "finished": finished,
                    "allow_missing": True, "kv_commit_write": self.kv_commit_write}
                if keep_trunk:
                    commit_message["frontier_cap"] = frontier_cap
                worker.begin(commit_message)
            results = receive_worker_frames(workers, captures=False)
            old_computed = self._computed_len[request_id]
            frontiers = set()
            if set(results) != set(workers):
                raise RuntimeError("tree acceptance requires both worker acknowledgements")
            for label, result in results.items():
                diagnostic = result.get("commit_diagnostic", {})
                frontier = result.get("num_computed_tokens")
                extent = diagnostic.get("valid_canonical_extent")
                counts = [diagnostic.get(name) for name in
                          ("zero_copy_rows", "copied_rows", "copied_bytes")]
                if (result.get("request_id") != request_id
                        or result.get("determination") != self._determination
                        or type(frontier) is not int or type(extent) is not int
                        or not old_computed <= frontier <= frontier_cap
                        or frontier > extent
                        or diagnostic.get("old_computed") != old_computed
                        or diagnostic.get("new_computed") != frontier
                        or diagnostic.get("prefix_length") != prefix
                        or diagnostic.get("append_length") != len(accepted_domain_tokens)
                        or diagnostic.get("kv_commit_write") is not self.kv_commit_write
                        or any(type(value) is not int or value < 0 for value in counts)
                        or (not self.kv_commit_write and any(counts[1:]))
                        or not isinstance(diagnostic.get("reason"), str)):
                    raise RuntimeError(f"{label} tree acceptance watermark mismatch: {result!r}")
                frontiers.add(frontier)
            if len(frontiers) != 1:
                raise RuntimeError("paired tree acceptance frontiers disagree")
            new_computed = frontiers.pop()
            self._record_commit_diagnostics(request_id, results, finished=finished)
        except BaseException as exc:
            self._canonical_failures[request_id] = f"canonical commit failed: {exc}"
            raise
        tokens = tuple(accepted_domain_tokens)
        self._accepted_tokens += tokens
        self._root_verified = tokens in self._verified_paths
        self.t0_boundary_verified[request_id] = self._root_verified
        self._verified_paths = {path[len(tokens):] for path in self._verified_paths
                                if len(path) > len(tokens) and path[:len(tokens)] == tokens}
        self._prefix_len[request_id] += len(tokens)
        self._computed_len[request_id] = new_computed
        speed_span(request_id, "native_kv_commit_pair", (time.perf_counter() - commit_started) * 1000.0)

    def _prepare_canonical_prefix(self, request_id: str) -> None:
        """Compute only an off-tree canonical suffix when a real tree is needed."""
        if request_id in self._canonical_failures:
            raise RuntimeError(self._canonical_failures[request_id])
        target = self._prefix_len[request_id] - 1
        computed = self._computed_len.get(request_id, target)
        if computed > target:
            raise RuntimeError("canonical computed frontier exceeds next tree root")
        if computed == target:
            return
        self.retire(request_id)
        workers = {"base": self.base, "domain": self.domain}
        try:
            for worker in workers.values():
                worker.begin({
                    "operation": "target_step", "request_ids": [request_id],
                    "targets": [{"request_id": request_id, "phase": TargetPhase.WARM.value,
                                 "max_computed_tokens": target,
                                 "target_epoch": self._next_epoch(worker.name, request_id),
                                 "proposal_token_ids": [],
                                 "proposal_hash": stable_token_sequence_hash(())}],
                })
            warm_frames = receive_worker_frames(workers, captures=False)
            self._collect_work(request_id, warm_frames)
            for label, response in warm_frames.items():
                self._check_frontier(label, response, request_id, target, has_logits=False)
        except Exception as exc:
            self._canonical_failures[request_id] = f"canonical suffix compute failed: {exc}"
            raise
        self._computed_len[request_id] = target
        # A WARM forward invalidates speculative KV; the tracked frontier is
        # now the computed canonical extent.

    def retire(self, request_id: str, *, keep_trunk: bool = False) -> None:
        """Finish a read-only verification without appending canonical tokens.

        keep_trunk resolves with the boundary retained (frontier stays at
        prefix, not prefix-1) so the next fused forward of the same
        determination can arm T=0; the marker rides the resolve frame and the
        worker only honors it behind its retained-KV proof.
        """
        if not self._pending_generation:
            return
        retire_started = time.perf_counter()
        for label, worker in (("base", self.base), ("domain", self.domain)):
            resolve: dict = {"type": "resolve",
                             "generation": self._pending_generation[label],
                             "tokens_by_request": {request_id: []}}
            if keep_trunk:
                resolve["keep_trunk_by_request"] = {request_id: True}
            worker.gate_send(resolve)
        results = receive_worker_frames({"base": self.base, "domain": self.domain}, captures=False)
        prefix = self._prefix_len[request_id]
        if keep_trunk:
            # Adopt the worker's truthful extent: prefix when the boundary was
            # computed+retained, prefix-1 when its proof failed (off-tree).
            adopted = set()
            for label, response in results.items():
                value = (response.get("progress_by_request", {})
                         .get(request_id, {}).get("num_computed_tokens"))
                if value not in (prefix - 1, prefix):
                    raise RuntimeError(
                        f"{label} retire frontier {value!r} outside "
                        f"[{prefix - 1}, {prefix}] for {request_id}")
                adopted.add(value)
            if len(adopted) != 1:
                raise RuntimeError("base/domain retired frontiers disagree")
            target = adopted.pop()
        else:
            target = prefix - 1
            try:
                for label, response in results.items():
                    self._check_frontier(label, response, request_id,
                                         target, has_logits=True)
            except BaseException as exc:
                self._canonical_failures[request_id] = f"canonical tree retirement failed: {exc}"
                raise
        self._computed_len[request_id] = target
        self._pending_generation.clear()
        speed_span(request_id, "native_retire_pair", (time.perf_counter() - retire_started) * 1000.0)

    def _rewind_retained_frontier(self, request_id: str) -> None:
        """Step the frontier back one row when a previous determination fully
        committed its retained boundary (T=0 cap=end), so this round's first
        chunk can still arm a T=1 forward that replays the canonical root.
        Only reachable with advanced tree compression enabled."""
        workers = {"base": self.base, "domain": self.domain}
        expected = self._prefix_len[request_id]
        for worker in workers.values():
            worker.begin({"operation": "rewind_frontier", "request_id": request_id,
                          "expected_computed": expected})
        results = receive_worker_frames(workers, captures=False)
        try:
            for label, response in results.items():
                self._check_frontier(label, response, request_id,
                                     expected - 1, has_logits=False)
        except BaseException as exc:
            self._canonical_failures[request_id] = f"retained frontier rewind failed: {exc}"
            raise
        self._computed_len[request_id] = expected - 1

    def begin_determination(self, request_id: str) -> None:
        self.retire(request_id)
        self._determination += 1
        self._proposal_rows = []
        self._trie_unique_rows = 0
        self._last_tree_paths = ()
        self._accepted_tokens = ()
        # The committed boundary KV can survive across determinations; an
        # uncached root still needs its own T=1 forward before expansion.

    def has_verified_path(self, tokens) -> bool:
        return tuple(tokens) in self._verified_paths

    def has_computed_prefix(self, tokens) -> bool:
        tokens = tuple(tokens)
        return bool(tokens) and self._root_verified and (
            len(tokens) == 1 or tokens[:-1] in self._verified_paths)

    def end_determination(self, request_id: str) -> None:
        # Count executed proposal rows, including duplicates and rows on a
        # determination with no Domain append. This is not a unique-token count.
        accepted = self._accepted_tokens
        selected_rows = {accepted[:count] for count in range(1, len(accepted) + 1)}
        rows = self._proposal_rows
        matched_rows = sum(row in selected_rows for row in rows)
        final_first = next((path for path in self._last_tree_paths if path), ())
        aligned = sum(final_first[:count] == accepted[:count]
                      for count in range(1, len(accepted) + 1))
        totals = self._provenance_totals.setdefault(request_id, {
            "determinations": 0, "committed_domain_tokens": 0,
            "proposal_rows": 0, "unique_forward_prefix_rows": 0,
            "selected_proposal_rows": 0,
            "unchosen_proposal_rows": 0, "matched_domain_tokens": 0,
            "final_first_path_matches": 0,
        })
        totals["determinations"] += 1
        totals["committed_domain_tokens"] += len(accepted)
        totals["proposal_rows"] += len(rows)
        totals["unique_forward_prefix_rows"] += self._trie_unique_rows
        totals["selected_proposal_rows"] += matched_rows
        totals["unchosen_proposal_rows"] += len(rows) - matched_rows
        totals["matched_domain_tokens"] += sum(row in rows for row in selected_rows)
        totals["final_first_path_matches"] += aligned
        # Converter children and verified logical paths survive a Main-token
        # boundary; the native frontier records whether boundary KV remains.
        self.retire(request_id)
