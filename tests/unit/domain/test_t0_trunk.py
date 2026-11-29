"""T=0 rounds with resident boundary KV and direct worker marker checks.

Covers gate enablement, keep-trunk frontier retention, T=0 capture and
position/mask paths, and root-only T=1 replay when boundary logits are absent.
"""
from __future__ import annotations

import json
import os
import socket
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import mm_infer.domain.phase3_tree_rounds as rounds_module
from mm_infer.domain.phase3_tree_rounds import Phase3TreeRounds
from mm_infer.domain.worker_process import DualVllmWorker
from mm_infer.protocol.compact_tree_layout import build_compact_tree
from mm_infer.vllm_bridge.evolving_tree_kv import EvolvingTreeKV
from mm_infer.vllm_bridge.external_tree_state import (
    apply_tree_positions, capture_tree_kv, commit_retained_tree,
    prepare_tree_attention, rewind_retained_frontier, retire_tree_step,
)
from mm_infer.vllm_bridge.resident_logits_hook import DirectExternalGate


class T0EnvMixin(unittest.TestCase):
    def setUp(self):
        self._saved_env = dict(os.environ)
        self._saved_gate = rounds_module._T0_GATE
        os.environ.pop("MM_INFER_PHASE3_ADVANCED_TREE_COMPRESSION", None)
        os.environ.pop("MM_INFER_PHASE1_ASYNC_DISPATCH", None)
        rounds_module._T0_GATE = None
        self.addCleanup(self._restore)

    def _restore(self):
        os.environ.clear()
        os.environ.update(self._saved_env)
        rounds_module._T0_GATE = self._saved_gate


class GateTest(T0EnvMixin):
    def test_flag_unset_enables_with_supported_runtime_lock(self):
        with tempfile.TemporaryDirectory() as home:
            lock = Path(home) / "vllm-runtime.json"
            lock.write_text(json.dumps({"packages": {
                "vllm": "0.20.1rc1.dev62+gdeadbeef.mminfer27"}}))
            from mm_infer.vllm_bridge import install_contract
            with patch.object(install_contract, "DEFAULT_MANIFEST", lock):
                self.assertTrue(rounds_module.advanced_tree_compression_enabled())
        self.assertEqual(rounds_module._T0_GATE, (True, "enabled"))

    def test_explicit_off_disables_without_reading_lock(self):
        os.environ["MM_INFER_PHASE3_ADVANCED_TREE_COMPRESSION"] = "0"
        with patch("mm_infer.vllm_bridge.install_contract.DEFAULT_MANIFEST",
                   Path("/nonexistent/vllm-runtime.json")):
            self.assertFalse(rounds_module.advanced_tree_compression_enabled())
        self.assertEqual(rounds_module._T0_GATE, (False, "env-off"))

    def test_flag_with_mminfer26_lock_logs_once_and_disables(self):
        os.environ["MM_INFER_PHASE3_ADVANCED_TREE_COMPRESSION"] = "1"
        with tempfile.TemporaryDirectory() as home:
            lock = Path(home) / "vllm-runtime.json"
            lock.write_text(json.dumps({"packages": {
                "vllm": "0.20.1rc1.dev50+g92879e12b.mminfer26"}}))
            from mm_infer.vllm_bridge import install_contract
            with patch.object(install_contract, "DEFAULT_MANIFEST", lock), \
                    patch("sys.stderr") as stderr:
                self.assertFalse(rounds_module.advanced_tree_compression_enabled())
                self.assertFalse(rounds_module.advanced_tree_compression_enabled())
        written = "".join(call.args[0] for call in stderr.write.call_args_list
                          if call.args)
        self.assertIn("advanced tree compression disabled", written)
        self.assertEqual(sum("advanced tree compression disabled" in str(call.args[0])
                             for call in stderr.write.call_args_list
                             if call.args), 1)

    def test_flag_with_mminfer27_lock_enables(self):
        os.environ["MM_INFER_PHASE3_ADVANCED_TREE_COMPRESSION"] = "true"
        with tempfile.TemporaryDirectory() as home:
            lock = Path(home) / "vllm-runtime.json"
            lock.write_text(json.dumps({"packages": {
                "vllm": "0.20.1rc1.dev62+gdeadbeef.mminfer27"}}))
            from mm_infer.vllm_bridge import install_contract
            with patch.object(install_contract, "DEFAULT_MANIFEST", lock):
                self.assertTrue(rounds_module.advanced_tree_compression_enabled())

    def test_unreadable_lock_disables_not_raises(self):
        os.environ["MM_INFER_PHASE3_ADVANCED_TREE_COMPRESSION"] = "1"
        from mm_infer.vllm_bridge import install_contract
        with patch.object(install_contract, "DEFAULT_MANIFEST",
                          Path("/nonexistent/vllm-runtime.json")), \
                patch("sys.stderr"):
            self.assertFalse(rounds_module.advanced_tree_compression_enabled())


class ScriptT0Worker(DualVllmWorker):
    """Scripts engine frames like test_phase3_tree_rounds.ScriptWorker and
    additionally applies the production keep_trunk/rewind/frontier_cap worker
    semantics on the scripted frontiers."""

    def __init__(self, name, computed_after_warm):
        import multiprocessing as mp
        parent, self.engine_control = mp.Pipe()
        hub, self.engine_gate = socket.socketpair()
        super().__init__(name, self, parent, hub, threading.Lock(), 100, 0)
        self.commands = []
        self.computed = computed_after_warm
        self.frontiers = {}
        self.logical_lengths = {}
        self.commit_advance = 0
        self.ignore_keep = False

    def work(self):
        return {field: 0 for field in (
            'initial_prefill_forwards', 'initial_prefill_slots',
            'canonical_warm_forwards', 'canonical_warm_slots',
            'verification_forwards', 'verification_slots')}

    def is_alive(self):
        return True

    def begin(self, payload):
        super().begin(payload)
        command = self.engine_control.recv()
        self.commands.append(command)
        operation = command["operation"]
        if operation == "open_request":
            self.logical_lengths[command["request_id"]] = len(command["prompt_token_ids"])
            self.engine_control.send({"type": "result", "request_id": command["request_id"]})
        elif operation == "commit_tree":
            rid = command["request_id"]
            old = self.frontiers[rid]
            prefix = command["prefix_length"]
            end = prefix + len(command["token_ids"])
            cap = command.get("frontier_cap", end - 1)
            self.logical_lengths[rid] = end
            # Emulate retained-commit math: the boundary is proven at prefix,
            # then commit_advance rows match in place up to the cap.
            advanced = min(cap, max(old, prefix) + self.commit_advance)
            self.frontiers[rid] = advanced
            diagnostic = {
                "old_computed": old, "new_computed": advanced,
                "prefix_length": prefix, "append_length": len(command["token_ids"]),
                "valid_canonical_extent": max(old, prefix + self.commit_advance),
                "zero_copy_rows": 0, "copied_rows": 0, "copied_bytes": 0,
                "kv_commit_write": command["kv_commit_write"],
                "reason": ("t0_boundary_committed" if cap == end and advanced == end
                           else "scripted"),
            }
            self.engine_control.send({"type": "result", "request_id": rid,
                "determination": command["determination"],
                "num_computed_tokens": advanced,
                "commit_diagnostic": diagnostic})
        elif operation == "rewind_frontier":
            rid = command["request_id"]
            expected = command["expected_computed"]
            assert self.frontiers[rid] == expected == self.logical_lengths[rid], \
                (self.frontiers, expected, self.logical_lengths)
            self.frontiers[rid] = expected - 1
            self.engine_control.send({"type": "result", "request_ids": [rid],
                "has_logits": False, "logits_request_ids": [], "generation": 0,
                "progress_by_request": {rid: {"num_computed_tokens": expected - 1,
                                              "progress_epoch": 1}}})
        elif operation == "target_step":
            logits = command["targets"][0]["phase"] == "boundary_logits"
            if logits:
                gate = DirectExternalGate(self.engine_gate)
                arm = gate._recv()
                self.commands.append(arm)
                rows = []
                for rid, positions in arm["positions_by_request"].items():
                    for pos in set(positions):
                        rows.append({"request_id": rid, "position_index": pos,
                                     "token_ids": [10 + pos, 3 + pos * 7],
                                     "logits": [-1., -2.], "log_normalizer": 2.})
                gate._send({"type": "capture", "generation": arm["generation"],
                            "request_ids": arm["request_ids"], "rows": rows,
                            "work_by_request": {rid: self.work() for rid in arm["request_ids"]}})
            else:
                for rid in command["request_ids"]:
                    self.frontiers[rid] = self.computed
                self.engine_control.send({"type": "result", "has_logits": False,
                    "work_by_request": {rid: self.work() for rid in command["request_ids"]},
                    "progress_by_request": {rid: {"num_computed_tokens": self.computed,
                                                  "progress_epoch": 1}
                                            for rid in command["request_ids"]}})
        else:
            raise AssertionError(f"unexpected operation {operation}")

    def gate_send(self, payload):
        super().gate_send(payload)
        if payload.get("type") == "resolve":
            resolution = DirectExternalGate(self.engine_gate)._recv()
            self.commands.append(resolution)
            keep = resolution.get("keep_trunk_by_request", {})
            for rid in resolution["tokens_by_request"]:
                retained = bool(keep.get(rid)) and not self.ignore_keep
                self.frontiers[rid] = (self.logical_lengths[rid] if retained
                                       else self.logical_lengths[rid] - 1)
            self.engine_control.send({"type": "result", "has_logits": True,
                                      "generation": resolution["generation"],
                                      "progress_by_request": {
                                          rid: {"num_computed_tokens": self.frontiers[rid]}
                                          for rid in resolution["tokens_by_request"]}})

    def cleanup(self):
        self.connection.close()
        self.engine_control.close()
        self.gate_connection.close()
        self.engine_gate.close()


class HubProtocolTest(T0EnvMixin):
    def make(self, *, enabled):
        base, domain = ScriptT0Worker("base", 3), ScriptT0Worker("domain", 3)
        self.addCleanup(base.cleanup)
        self.addCleanup(domain.cleanup)
        rounds = Phase3TreeRounds(base=base, domain=domain, width=2, depth=2)
        patcher = patch.object(rounds_module, "advanced_tree_compression_enabled",
                               lambda: enabled)
        patcher.start()
        self.addCleanup(patcher.stop)
        rounds.open("r1", [10, 11, 12, 13])
        return rounds, base, domain

    def arms(self, worker):
        return [c for c in worker.commands if c.get("type") == "arm"]

    def resolves(self, worker):
        return [c for c in worker.commands if c.get("type") == "resolve"]

    def commits(self, worker):
        return [c for c in worker.commands if c.get("operation") == "commit_tree"]

    def steps(self, worker):
        return [c for c in worker.commands if c.get("operation") == "target_step"]

    def round(self, rounds, paths, round_id):
        return rounds.round_topks("r1", round_id, domain_paths=paths, base_paths=paths)

    def first_round_commit(self, rounds, base, domain):
        # Establish a verified committed boundary (round 1 always T=1).
        rounds.begin_determination("r1")
        self.round(rounds, [(5, 6), (7,)], 0)
        rounds.commit("r1", (5, 6))
        rounds.end_determination("r1")
        for worker in (base, domain):
            self.assertIn("frontier_cap", self.commits(worker)[-1])
            self.assertIn("keep_trunk_by_request", self.resolves(worker)[-1])

    def test_flag_off_frames_are_exactly_todays(self):
        rounds, base, domain = self.make(enabled=False)
        rounds.begin_determination("r1")
        self.round(rounds, [(5, 6), (7,)], 0)
        self.round(rounds, [(8,)], 1)
        rounds.commit("r1", (5, 6))
        rounds.end_determination("r1")
        for c in self.arms(base):
            self.assertNotIn("t0_trunk", c["tree_by_request"]["r1"])
        for c in self.steps(base):
            self.assertNotIn("trunk_length", c["targets"][0])
        for c in self.resolves(base):
            self.assertNotIn("keep_trunk_by_request", c)
        for c in self.commits(base):
            self.assertNotIn("frontier_cap", c)
        counters = rounds.t0_counters["r1"]
        self.assertEqual(counters["rounds"], 2)
        self.assertEqual(counters["forced_first_round"], 2)
        self.assertEqual(counters.get("t0_armed", 0), 0)
        self.assertNotIn("forced_t1_async", counters)

    def test_flag_on_multi_chunk_round_arms_t0_and_commits_retained(self):
        rounds, base, domain = self.make(enabled=True)
        self.first_round_commit(rounds, base, domain)
        for worker in (base, domain):
            worker.commit_advance = 2
        # Round 2: chunk 1 replays T=1, then its retained KV lets chunk 2 arm T=0.
        rounds.begin_determination("r1")
        self.round(rounds, [(8,), (9,)], 1)
        # The scripted worker needs to retain the just-computed boundary KV;
        # production retire does this only when its state proof is valid.
        for worker in (base, domain):
            worker.frontiers["r1"] = rounds._prefix_len["r1"]
        rounds._computed_len["r1"] = rounds._prefix_len["r1"]
        arm1 = self.arms(base)[-1]
        self.assertIs(arm1["tree_by_request"]["r1"]["t0_trunk"], True)
        # Boundary was not computed after the round-1 commit (frontier 4):
        # chunk 1 carries an extended trunk.
        self.assertEqual(self.steps(base)[-1]["targets"][0]["trunk_length"], 2)
        self.round(rounds, [(1, 2)], 2)
        resolve = self.resolves(base)[-1]
        self.assertEqual(resolve["keep_trunk_by_request"], {"r1": True})
        descriptor = self.arms(base)[-1]["tree_by_request"]["r1"]
        self.assertEqual(descriptor["computed_length"], descriptor["prefix_length"])
        self.assertIs(descriptor["t0_trunk"], True)
        target = self.steps(base)[-1]["targets"][0]
        self.assertEqual(target["trunk_length"], 0)
        self.assertEqual(target["max_computed_tokens"], 6 + 2)
        self.assertEqual(rounds.t0_counters["r1"]["t0_armed"], 1)
        self.assertEqual(rounds._computed_len["r1"], 6)
        # The armed round resolves keep-trunk and commits capped at end.
        rounds.commit("r1", (1, 2))
        commit = self.commits(base)[-1]
        self.assertEqual(commit["frontier_cap"], 8)
        self.assertEqual(rounds._computed_len["r1"], 8)
        self.assertEqual(rounds._prefix_len["r1"], 8)
        # The NEXT determination starts from resident boundary KV, without
        # requiring retained logits for these depth>=1 columns.
        rounds.begin_determination("r1")
        self.round(rounds, [(3, 4)], 3)
        rewinds = [c for c in base.commands if c.get("operation") == "rewind_frontier"]
        self.assertEqual(len(rewinds), 0)
        target = self.steps(base)[-1]["targets"][0]
        self.assertEqual(target["trunk_length"], 0)
        descriptor = self.arms(base)[-1]["tree_by_request"]["r1"]
        self.assertEqual(descriptor["computed_length"], 8)
        self.assertEqual(descriptor["prefix_length"], 8)
        counters = rounds.t0_counters["r1"]
        self.assertEqual(counters["t0_armed"], 2)
        # The singleton depth>=1 chunk has no empty padding column.
        self.assertEqual(counters.get("forced_root_required", 0), 0)

    def test_pending_root_kv_arms_without_logits_carry(self):
        rounds, base, domain = self.make(enabled=True)
        self.first_round_commit(rounds, base, domain)
        rounds.begin_determination("r1")
        self.round(rounds, [(8,), (9,)], 1)
        self.assertLess(rounds._computed_len["r1"], rounds._prefix_len["r1"])
        self.assertEqual(set(rounds._pending_generation), {"base", "domain"})
        self.round(rounds, [(1, 2)], 2)
        self.assertEqual(self.resolves(base)[-1]["keep_trunk_by_request"],
                         {"r1": True})
        self.assertEqual(self.steps(base)[-1]["targets"][0]["trunk_length"], 0)
        self.assertEqual(rounds._computed_len["r1"], rounds._prefix_len["r1"])
        self.assertEqual(rounds.t0_counters["r1"]["t0_armed"], 1)

    def test_pending_root_kv_failure_replays_t1(self):
        rounds, base, domain = self.make(enabled=True)
        self.first_round_commit(rounds, base, domain)
        rounds.begin_determination("r1")
        self.round(rounds, [(8,)], 1)
        for worker in (base, domain):
            worker.ignore_keep = True
        self.round(rounds, [(1,)], 2)
        self.assertEqual(self.resolves(base)[-1]["keep_trunk_by_request"],
                         {"r1": True})
        self.assertEqual(self.steps(base)[-1]["targets"][0]["trunk_length"], 1)
        self.assertEqual(rounds.t0_counters["r1"].get("t0_armed", 0), 0)
        self.assertNotIn("r1", rounds._canonical_failures)

    def test_flag_on_single_chunk_round_keeps_todays_frames(self):
        rounds, base, domain = self.make(enabled=True)
        rounds.begin_determination("r1")
        self.round(rounds, [(5, 6), (7,)], 0)
        rounds.commit("r1", (5, 6))
        # First forward is T=1 (cannot arm), but an on-tree commit advances the
        # frontier to its real extent (keep_trunk + cap=end) for the next round.
        self.assertIn("frontier_cap", self.commits(base)[-1])
        self.assertIn("keep_trunk_by_request", self.resolves(base)[-1])
        self.assertEqual(rounds.t0_counters["r1"].get("t0_armed", 0), 0)

    def test_async_dispatch_blocks_arming_with_bucket(self):
        rounds, base, domain = self.make(enabled=True)
        self.first_round_commit(rounds, base, domain)
        rounds.begin_determination("r1")
        self.round(rounds, [(6,)], 1)  # verifies the boundary
        for worker in (base, domain):
            worker.frontiers["r1"] = rounds._prefix_len["r1"]
        rounds._computed_len["r1"] = rounds._prefix_len["r1"]
        os.environ["MM_INFER_PHASE1_ASYNC_DISPATCH"] = "1"
        self.round(rounds, [(7,)], 2)  # would arm T=0, but must run sync
        self.assertNotIn("keep_trunk_by_request", self.resolves(base)[-1])
        counters = rounds.t0_counters["r1"]
        self.assertEqual(counters["forced_t1_async"], 1)
        self.assertEqual(counters.get("t0_armed", 0), 0)
        del os.environ["MM_INFER_PHASE1_ASYNC_DISPATCH"]
        # Async T=1 retired the old boundary; emulate a fresh resident
        # boundary proof before checking synchronous T=0 eligibility.
        for worker in (base, domain):
            worker.frontiers["r1"] = rounds._prefix_len["r1"]
        rounds._computed_len["r1"] = rounds._prefix_len["r1"]
        self.round(rounds, [(8,)], 3)  # sync again -> armed
        self.assertEqual(rounds.t0_counters["r1"]["t0_armed"], 1)
        self.assertEqual(self.resolves(base)[-1]["keep_trunk_by_request"], {"r1": True})

    def test_off_tree_boundary_forces_t1(self):
        rounds, base, domain = self.make(enabled=True)
        self.first_round_commit(rounds, base, domain)
        rounds.t0_boundary_verified["r1"] = False
        rounds._root_verified = False
        rounds.begin_determination("r1")
        self.round(rounds, [(6,)], 1)
        self.round(rounds, [(7,)], 2)
        self.assertNotIn("keep_trunk_by_request", self.resolves(base)[-1])
        self.assertEqual(rounds.t0_counters["r1"].get("t0_armed", 0), 0)

    def test_resident_kv_without_logits_row_arms_depth1_only_chunk(self):
        # A retained commit puts the accepted token KV at the prefix, even
        # when its logits were not captured. Depth>=1-only verification can
        # attend to the resident KV at T=0 without any logits carry.
        rounds, base, domain = self.make(enabled=True)
        self.first_round_commit(rounds, base, domain)
        for worker in (base, domain):
            worker.commit_advance = 2
        rounds.begin_determination("r1")
        # Commit only the first token of the captured depth-2 column.
        self.round(rounds, [(8, 9)], 1)
        rounds.commit("r1", (8,))
        self.assertEqual(rounds._computed_len["r1"], rounds._prefix_len["r1"])
        # Next determination's first chunk is two full columns (no empty padded
        # column) -> non-root-required -> arms on the resident KV alone.
        rounds.begin_determination("r1")
        self.round(rounds, [(1, 2), (3, 4)], 2)
        rewinds = [c for c in base.commands if c.get("operation") == "rewind_frontier"]
        self.assertEqual(len(rewinds), 0)
        self.assertEqual(self.steps(base)[-1]["targets"][0]["trunk_length"], 0)
        self.assertEqual(rounds.t0_counters["r1"]["t0_armed"], 1)

    def test_max_depth_child_without_logits_replays_single_root_only(self):
        # The depth-2 child (8, 9) is generated at max depth by the converter:
        # its own logits are not captured, despite the child KV being verified.
        # A retained prefix commit of the full child has KV at the new boundary
        # but no boundary logits. Its opening uncached root must replay at T=1.
        rounds, base, domain = self.make(enabled=True)
        self.first_round_commit(rounds, base, domain)
        for worker in (base, domain):
            worker.commit_advance = 2
        rounds.begin_determination("r1")
        self.round(rounds, [(8, 9)], 1)
        rounds.commit("r1", (8, 9))
        self.assertEqual(rounds._computed_len["r1"], rounds._prefix_len["r1"])
        rounds.end_determination("r1")
        rounds.begin_determination("r1")
        self.round(rounds, [()], 2)
        target = self.steps(base)[-1]["targets"][0]
        self.assertEqual(target["trunk_length"], 1)
        self.assertEqual(target["proposal_token_ids"], [])
        self.assertEqual(self.arms(base)[-1]["positions_by_request"], {"r1": [0]})
        self.assertEqual(len([c for c in base.commands
                              if c.get("operation") == "rewind_frontier"]), 1)
        self.assertEqual(rounds.t0_counters["r1"].get("t0_armed", 0), 0)

    def test_mixed_root_and_depth_one_rejected_as_unreachable(self):
        rounds, base, domain = self.make(enabled=True)
        self.first_round_commit(rounds, base, domain)
        rounds.begin_determination("r1")
        with self.assertRaisesRegex(RuntimeError, "mixed root and proposal tree"):
            self.round(rounds, [(3, 4), ()], 2)
        self.assertEqual(len(self.arms(base)), 1)

    def test_no_nodes_tree_is_never_armed(self):
        rounds, base, domain = self.make(enabled=True)
        self.first_round_commit(rounds, base, domain)
        rounds.begin_determination("r1")
        self.round(rounds, [(6,)], 1)
        self.round(rounds, [], 2)  # empty columns -> root-only T=1
        self.assertNotIn("keep_trunk_by_request", self.resolves(base)[-1])
        self.assertEqual(rounds.t0_counters["r1"].get("t0_armed", 0), 0)

    def test_keep_trunk_frontier_mismatch_posisons_request(self):
        rounds, base, domain = self.make(enabled=True)
        self.first_round_commit(rounds, base, domain)
        rounds.begin_determination("r1")
        self.round(rounds, [(6,)], 1)
        for worker in (base, domain):
            worker.frontiers["r1"] = rounds._prefix_len["r1"]
        rounds._computed_len["r1"] = rounds._prefix_len["r1"]
        for worker in (base, domain):
            worker.ignore_keep = True  # worker rewinds despite the marker
        with self.assertRaisesRegex(RuntimeError, "T=0 keep-trunk frontier did not retain"):
            self.round(rounds, [(7,)], 2)
        self.assertIn("r1", rounds._canonical_failures)


class WorkerStateTest(unittest.TestCase):
    """Trunk-aware prepare/positions at T=0."""

    def make_prepare(self, *, trunk, marker=True, async_on=False,
                     node_paths=((5, 6), (7,))):
        class TreeAttentionMetadataBuilder:
            def __init__(self):
                self.tree_attn_bias = torch.zeros((5, 5))
                self.reorder_batch_threshold = 5
            def get_metadata_builder(self, index):
                return self

        builder = TreeAttentionMetadataBuilder()
        tree = build_compact_tree([list(p) for p in node_paths], width=2, depth=2)
        prefix = 4
        descriptor = {"determination": 1, "prefix_length": prefix,
                      "computed_length": prefix - trunk,
                      "width": 2, "depth": 2,
                      "paths": [list(p) for p in tree.paths],
                      "token_ids": list(tree.token_ids),
                      "terminal_rows": list(tree.terminal_rows)}
        if marker:
            descriptor["t0_trunk"] = True
        gate = SimpleNamespace(step_enabled=True, active=True, external_tree=True,
            tree_descriptors={"r": descriptor}, _await_arm=lambda: None)
        runner = SimpleNamespace(max_num_tokens=32, device=torch.device("cpu"),
            speculative_config=SimpleNamespace(speculative_token_tree="[]"),
            reorder_batch_threshold=5, attn_groups=[[builder]],
            input_batch=SimpleNamespace(req_ids=["r"],
                num_computed_tokens_cpu=[prefix - trunk]),
            positions=torch.zeros(trunk + tree.node_count, dtype=torch.long),
            uses_mrope=False, uses_xdrope_dim=0)
        scheduled = SimpleNamespace(
            num_scheduled_tokens={"r": trunk + tree.node_count},
            scheduled_spec_decode_tokens={"r": list(tree.token_ids)},
            scheduled_cached_reqs=SimpleNamespace(req_ids=["r"],
                num_computed_tokens=[prefix - trunk]),
            scheduled_new_reqs=[])
        env = dict(os.environ)
        if async_on:
            os.environ["MM_INFER_PHASE1_ASYNC_DISPATCH"] = "1"
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(env)))
        return builder, gate, runner, scheduled, tree

    def run_prepare(self, gate, runner, scheduled):
        from mm_infer.vllm_bridge import resident_logits_hook
        with patch.object(resident_logits_hook, "_ensure_direct_gate",
                          return_value=gate):
            prepare_tree_attention(runner, scheduled)

    def run_positions(self, gate, runner, scheduled):
        from mm_infer.vllm_bridge import resident_logits_hook
        with patch.object(resident_logits_hook, "_ensure_direct_gate",
                          return_value=gate):
            apply_tree_positions(runner, scheduled)

    def test_trunk_zero_mask_has_no_root_bias_rows(self):
        builder, gate, runner, scheduled, tree = self.make_prepare(trunk=0)
        self.run_prepare(gate, runner, scheduled)
        bias = builder.tree_attn_bias
        finite = torch.isfinite(bias[:3, :3])
        # Rows are the three nodes; the boundary is NOT a row of the square.
        self.assertTrue(finite[0, 0])       # node (5) attends itself
        self.assertFalse(finite[0, 1])      # not its sibling
        self.assertTrue(finite[1, 0])       # node (6) attends its level-1 chain
        self.assertTrue(finite[1, 1])
        self.assertFalse(finite[2, 0])
        self.assertFalse(finite[2, 1])      # column (7) is independent
        self.assertTrue(finite[2, 2])

    def test_t0_positions_equal_t1_minus_root_row(self):
        builder, gate, runner, scheduled, tree = self.make_prepare(trunk=0)
        self.run_prepare(gate, runner, scheduled)
        self.run_positions(gate, runner, scheduled)
        t0 = runner.positions.tolist()
        builder1, gate1, runner1, scheduled1, _ = self.make_prepare(trunk=1)
        self.run_prepare(gate1, runner1, scheduled1)
        self.run_positions(gate1, runner1, scheduled1)
        t1 = runner1.positions.tolist()
        self.assertEqual(t0, t1[1:])       # same node positions, no root entry
        self.assertEqual(t0[0], 4)        # level-1 sits at the committed boundary
        self.assertEqual(t1[0], 3)        # T=1 root replays the boundary position

    def test_trunk_zero_requires_marker(self):
        builder, gate, runner, scheduled, _ = self.make_prepare(trunk=0, marker=False)
        with self.assertRaisesRegex(RuntimeError, "t0_trunk marker"):
            self.run_prepare(gate, runner, scheduled)

    def test_trunk_zero_requires_sync_dispatch(self):
        builder, gate, runner, scheduled, _ = self.make_prepare(trunk=0, async_on=True)
        with self.assertRaisesRegex(RuntimeError, "sync dispatch"):
            self.run_prepare(gate, runner, scheduled)
        # Async stays fine for trunk>=1 steps.
        builder, gate, runner, scheduled, _ = self.make_prepare(trunk=1, async_on=True)
        self.run_prepare(gate, runner, scheduled)

    def test_negative_trunk_rejected(self):
        builder, gate, runner, scheduled, _ = self.make_prepare(trunk=0)
        gate.tree_descriptors["r"]["computed_length"] = 5  # trunk -1
        with self.assertRaisesRegex(RuntimeError, "topology differs"):
            self.run_prepare(gate, runner, scheduled)


class CaptureSliceTest(unittest.TestCase):
    """T=0 capture_tree_kv: slot slice length N, include_root False, marker."""

    def fixture(self):
        mapping = torch.tensor([7, 16, 17, 18, 19, 12, 13, 14])
        table = SimpleNamespace(block_size=4, use_hybrid_blocks=False,
            pcp_world_size=1, dcp_world_size=1, num_blocks_per_row=[2],
            block_table=SimpleNamespace(np=np.array([[1, 4]])),
            slot_mapping=SimpleNamespace(gpu=mapping))
        batch = SimpleNamespace(req_ids=["r"], req_id_to_index={"r": 0},
            num_computed_tokens_cpu=[4], num_tokens_no_spec=[4],
            block_table=SimpleNamespace(block_tables=[table]))
        runner = SimpleNamespace(input_batch=batch,
            kv_caches=[torch.arange(2 * 6 * 4 * 2).reshape(2, 6, 4, 1, 2)],
            max_model_len=16, parallel_config=SimpleNamespace(tensor_parallel_size=1,
                prefill_context_parallel_size=1, decode_context_parallel_size=1),
            requests={"r": SimpleNamespace(block_ids=[[1, 4]])})
        paths = [[5, 6], [7]]
        tree = build_compact_tree(paths, width=2, depth=2)
        scheduled = SimpleNamespace(num_scheduled_tokens={"r": 3},
            scheduled_spec_decode_tokens={"r": list(tree.token_ids)})
        descriptor = {"r": {"determination": 1, "prefix_length": 4,
                           "computed_length": 4, "width": 2, "depth": 2,
                           "paths": paths, "t0_trunk": True}}
        runner._external_tree_step_layouts = scheduled, {"r": (tree, 0)}
        return runner, mapping, scheduled, descriptor

    def test_zero_trunk_capture_keeps_logical_metadata_without_root(self):
        runner, mapping, scheduled, descriptor = self.fixture()
        capture_tree_kv(runner, scheduled, {"k": mapping}, descriptor)
        state = runner._external_tree_kv["r"]
        self.assertEqual(state.nodes, {(0, 5), (0, 5, 6), (1, 7)})
        self.assertNotIn((), state.nodes)   # no physical/virtual root node
        self.assertEqual(state.identity, (1, 4))

    def test_zero_trunk_capture_requires_marker(self):
        runner, mapping, scheduled, descriptor = self.fixture()
        del descriptor["r"]["t0_trunk"]
        with self.assertRaisesRegex(RuntimeError, "t0_trunk marker"):
            capture_tree_kv(runner, scheduled, {"k": mapping}, descriptor)


class EvolvingKVZeroTrunkTest(unittest.TestCase):
    """update_metadata(include_root=False) preserves retained boundary proof."""

    def prime(self):
        state = EvolvingTreeKV()
        tree = build_compact_tree([(5, 6), (7,)], width=2, depth=2)
        state.update_metadata(identity=(1, 4), paths=tree.paths, width=2,
                              tree_slots=(7, 8, 9, 10), include_root=True,
                              request_id="r", blocks=(1, 2), block_size=4,
                              root_position=3, column_rows=tree.column_rows,
                              canonical_tokens=(1, 2, 3, 4))
        return state, tree

    def test_zero_trunk_slice_preserves_root_and_extent(self):
        state, tree = self.prime()
        self.assertEqual(state.root_slot, 7)
        self.assertEqual(state.canonical_extent, 4)
        state.update_metadata(identity=(1, 4), paths=tree.paths, width=2,
                              tree_slots=(8, 9, 10), include_root=False,
                              request_id="r", blocks=(1, 2), block_size=4,
                              root_position=3, column_rows=tree.column_rows,
                              canonical_tokens=(1, 2, 3, 4))
        self.assertEqual(state.root_slot, 7)          # boundary untouched
        self.assertEqual(state.canonical_extent, 4)
        self.assertEqual({(row.position, row.slot) for row in state.rows},
                         {(4, 8), (5, 9), (4, 10)})
        self.assertNotIn((), state.nodes)

    def test_boundary_overwrite_rejected(self):
        state, tree = self.prime()
        with self.assertRaisesRegex(RuntimeError, "overwrites the retained boundary"):
            state.update_metadata(identity=(1, 4), paths=tree.paths, width=2,
                                  tree_slots=(7, 8, 9), include_root=False,
                                  request_id="r", blocks=(1, 2), block_size=4,
                                  root_position=3, column_rows=tree.column_rows,
                                  canonical_tokens=(1, 2, 3, 4))

    def test_missing_retained_root_rejected(self):
        tree = build_compact_tree([(5, 6), (7,)], width=2, depth=2)
        orphan = EvolvingTreeKV()
        with self.assertRaisesRegex(RuntimeError, "retained root slot"):
            orphan.update_metadata(identity=(1, 4), paths=tree.paths, width=2,
                                   tree_slots=(8, 9, 10), include_root=False,
                                   request_id="r", blocks=(1, 2), block_size=4,
                                   root_position=3, column_rows=tree.column_rows,
                                   canonical_tokens=(1, 2, 3, 4))


class RetireKeepTrunkTest(unittest.TestCase):
    def engine(self, *, num_tokens, computed_now, before, keep, proof):
        from mm_infer.vllm_bridge import resident_logits_hook

        class Request:
            def __init__(self):
                self.num_tokens = num_tokens
                self.num_computed_tokens = computed_now
                self.spec_token_ids = []

        request = Request()
        cached = SimpleNamespace(num_computed_tokens=computed_now, prev_num_draft_len=2)
        batch = SimpleNamespace(req_id_to_index={"r": 0},
                                num_computed_tokens_cpu=[computed_now],
                                spec_token_ids=[[1, 2]])
        state = SimpleNamespace(valid=proof, canonical_extent=num_tokens,
                                root_slot=(num_tokens - 1) * 8,
                                slot_at=lambda pos: pos * 8)
        runner = SimpleNamespace(requests={"r": cached}, input_batch=batch,
                                 _external_tree_kv={"r": state})
        executor = type("UniProcExecutor", (), {})()
        executor.driver_worker = SimpleNamespace(worker=SimpleNamespace(model_runner=runner))
        core = SimpleNamespace(model_executor=executor,
                               scheduler=SimpleNamespace(requests={"r": request}))
        gate = SimpleNamespace(active=False, step_enabled=False,
                               resolved_tokens={"r": ()},
                               resolved_keep_trunk={"r": True} if keep else {})
        engine = SimpleNamespace(engine_core=SimpleNamespace(engine_core=core))
        with patch.object(resident_logits_hook, "_ensure_direct_gate", return_value=gate):
            frontier = retire_tree_step(engine, ("r",), {"r": before})
        return frontier["r"]

    def test_keep_trunk_retires_boundary_when_proven(self):
        self.assertEqual(self.engine(num_tokens=9, computed_now=11, before=9,
                                     keep=True, proof=True), 9)

    def test_keep_trunk_without_proof_falls_back_to_rewind(self):
        self.assertEqual(self.engine(num_tokens=9, computed_now=11, before=9,
                                     keep=True, proof=False), 8)

    def test_end_of_round_rewind_allows_one_row_regression(self):
        self.assertEqual(self.engine(num_tokens=9, computed_now=11, before=9,
                                     keep=False, proof=False), 8)

    def test_deeper_regression_still_raises(self):
        with self.assertRaisesRegex(RuntimeError, "frontier regressed"):
            self.engine(num_tokens=9, computed_now=11, before=10,
                        keep=False, proof=False)


class RetainedCommitTest(unittest.TestCase):
    """frontier_cap=end commits the retained trunk; invalid caps rejected."""

    def commit(self, rows, *, old, cap=None, prefix=4, tokens=(7, 8), gate=None):
        from mm_infer.vllm_bridge import resident_logits_hook
        from mm_infer.vllm_bridge.external_tree_state import commit_diagnostics

        class Request:
            def __init__(self):
                self.num_tokens = prefix
                self.num_computed_tokens = old
                self.spec_token_ids = []
                self.all_token_ids = np.array([1, 2, 3, 4, 7, 8] + [0] * 10)

            def append_output_token_ids(self, values):
                self.num_tokens += len(values)

        request = Request()
        cached = SimpleNamespace(num_tokens=prefix, output_token_ids=[],
                                 num_computed_tokens=old, prev_num_draft_len=0,
                                 block_ids=[[1, 2, 3]])
        table = SimpleNamespace(block_size=2, num_blocks_per_row=np.array([3]),
            block_table=SimpleNamespace(np=np.array([[1, 2, 3]], dtype=np.int64)))
        batch = SimpleNamespace(req_id_to_index={"r": 0}, vocab_size=100,
                                num_tokens_no_spec=np.array([prefix]),
                                num_computed_tokens_cpu=np.array([old]),
                                spec_token_ids=[[]],
                                block_table=SimpleNamespace(block_tables=[table]),
                                token_ids_cpu=np.zeros((1, 16), dtype=np.int64),
                                is_token_ids=np.zeros((1, 16), dtype=np.bool_))
        batch.token_ids_cpu[0, :4] = [1, 2, 3, 4]
        state_rows = tuple(
            SimpleNamespace(position=position, slot=slot, block=slot // 2,
                            tokens=tokens[:index + 1])
            for index, (position, slot) in enumerate(sorted(rows.items())))
        state = EvolvingTreeKV()
        state.valid = True
        state.request_id = "r"
        state.identity = (1, prefix)
        state.canonical_extent = prefix
        state.root_slot = 5  # slot_at(3) = blocks[1]*2 + 1
        state.canonical_tokens = (1, 2, 3, 4)
        state.blocks = (1, 2, 3)
        state.block_size = 2
        state.rows = state_rows
        runner = SimpleNamespace(requests={"r": cached}, input_batch=batch,
            kv_caches=[torch.zeros(2, 4, 2, 1, 1)], max_model_len=16,
            _external_tree_kv={"r": state})
        executor = type("UniProcExecutor", (), {})()
        executor.driver_worker = SimpleNamespace(worker=SimpleNamespace(model_runner=runner))
        blocks = [SimpleNamespace(block_id=bid, ref_cnt=1) for bid in (1, 2, 3)]
        manager = SimpleNamespace(
            get_block_ids=lambda rid: [(1, 2, 3)],
            coordinator=SimpleNamespace(single_type_managers=[
                SimpleNamespace(req_to_blocks={"r": blocks})]))
        core = SimpleNamespace(model_executor=executor,
            scheduler=SimpleNamespace(requests={"r": request}, kv_cache_manager=manager))
        engine = SimpleNamespace(engine_core=SimpleNamespace(engine_core=core))
        with patch.object(resident_logits_hook, "_ensure_direct_gate", return_value=gate):
            frontier = commit_retained_tree(engine, "r", 1, prefix, list(tokens),
                                            frontier_cap=cap)
        return frontier, commit_diagnostics(runner, "r")

    def test_cap_end_retains_full_extent_with_new_reason(self):
        end = 4 + 2
        frontier, diagnostic = self.commit({4: 6, 5: 7}, old=4, cap=end)
        self.assertEqual(frontier, end)
        self.assertEqual(diagnostic["reason"], "t0_boundary_committed")
        self.assertEqual(diagnostic["old_computed"], 4)
        self.assertEqual(diagnostic["new_computed"], end)

    def test_cap_default_matches_today(self):
        end = 4 + 2
        frontier, diagnostic = self.commit({4: 6, 5: 7}, old=3)
        self.assertEqual(frontier, end - 1)  # final root replayed next round
        self.assertEqual(diagnostic["reason"], "in_place")

    def test_cap_must_be_end_minus_one_or_end(self):
        for bad in (99, 4, 7):
            with self.subTest(cap=bad), self.assertRaisesRegex(RuntimeError, "frontier cap"):
                self.commit({4: 6}, old=4, cap=bad)

    def test_partial_match_stops_below_raised_cap(self):
        end = 4 + 2
        frontier, diagnostic = self.commit({4: 6}, old=4, cap=end)
        self.assertEqual(frontier, 5)
        self.assertEqual(diagnostic["reason"], "write_disabled")

class RewindFrontierTest(unittest.TestCase):
    def build(self, num_tokens, computed):
        from mm_infer.vllm_bridge import resident_logits_hook
        request = SimpleNamespace(num_tokens=num_tokens,
                                  num_computed_tokens=computed, spec_token_ids=[])
        cached = SimpleNamespace(num_computed_tokens=computed, prev_num_draft_len=1)
        batch = SimpleNamespace(req_id_to_index={"r": 0},
                                num_computed_tokens_cpu=[computed],
                                spec_token_ids=[[]])
        runner = SimpleNamespace(requests={"r": cached}, input_batch=batch)
        executor = type("UniProcExecutor", (), {})()
        executor.driver_worker = SimpleNamespace(worker=SimpleNamespace(model_runner=runner))
        core = SimpleNamespace(model_executor=executor,
            scheduler=SimpleNamespace(requests={"r": request}))
        engine = SimpleNamespace(engine_core=SimpleNamespace(engine_core=core))
        return engine, request, cached, batch

    def test_rewinds_exactly_one_fully_committed_boundary(self):
        engine, request, cached, batch = self.build(9, 9)
        target = rewind_retained_frontier(engine, "r", 9)
        self.assertEqual(target, 8)
        self.assertEqual(request.num_computed_tokens, 8)
        self.assertEqual(cached.num_computed_tokens, 8)
        self.assertEqual(batch.num_computed_tokens_cpu[0], 8)
        self.assertEqual(batch.spec_token_ids, [[]])

    def test_rejects_partial_or_ahead_frontiers(self):
        for tokens, computed, expected in ((9, 8, 9), (9, 9, 8), (9, 9, 10)):
            with self.subTest(tokens=tokens, computed=computed, expected=expected):
                engine, *_ = self.build(tokens, computed)
                with self.assertRaisesRegex(RuntimeError, "rewind rejected"):
                    rewind_retained_frontier(engine, "r", expected)


class AccountingTest(unittest.TestCase):
    def test_trunk_zero_rows_count_as_proposal_slots(self):
        from mm_infer.vllm_bridge import external_tree_state as bridge
        from mm_infer.vllm_bridge import resident_logits_hook
        from mm_infer.vllm_bridge.tree_work_accounting import record_executed_forward
        tree = build_compact_tree([(5, 6), (7,)], width=2, depth=2)
        runner = SimpleNamespace(
            speculative_config=SimpleNamespace(method="external_tree"),
            _external_tree_work_phase_by_request={"r": "verification"},
            _external_tree_work={}, _external_tree_diagnostics={})
        scheduled = SimpleNamespace(
            num_scheduled_tokens={"r": 3},
            scheduled_spec_decode_tokens={"r": [5, 6, 7]})
        descriptor = {"prefix_length": 4, "computed_length": 4,
                      "choices": [list(c) for c in tree.choices],
                      "parent_rows": list(tree.parent_rows),
                      "depths": list(tree.depths),
                      "column_rows": [list(r) for r in tree.column_rows],
                      "terminal_rows": list(tree.terminal_rows)}
        gate = SimpleNamespace(active=True, external_tree=True,
                               tree_descriptors={"r": descriptor})
        fake_ctx = SimpleNamespace(
            cudagraph_runtime_mode=SimpleNamespace(name="PIECEWISE"))
        with patch.object(bridge, "_step_tree_layouts",
                          return_value={"r": (tree, 0)}), \
                patch.object(resident_logits_hook, "_ensure_direct_gate",
                             return_value=gate), \
                patch("vllm.forward_context.get_forward_context",
                      return_value=fake_ctx):
            record_executed_forward(scheduled, runner)
        work = runner._external_tree_work["r"]
        self.assertEqual(work["verification_slots"], 3)
        self.assertEqual(work["verification_forwards"], 1)
        diagnostic = runner._external_tree_diagnostics["r"]
        self.assertEqual(diagnostic["verification_trunk_slots"], 0)
        self.assertEqual(diagnostic["verification_proposal_slots"], 3)


if __name__ == "__main__":
    unittest.main()
