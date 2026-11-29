"""CPU-only compact producer and executed-forward accounting checks."""
from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mm_infer.protocol.compact_tree_layout import build_compact_tree

from mm_infer.domain.phase3_hub import DualTreeVerifyAdapter
from mm_infer.domain.phase3_tree_rounds import Phase3TreeRounds
import mm_infer.domain.phase3_tree_rounds as tree_round_module
from mm_infer.vllm_bridge.tree_work_accounting import (
    capture_diagnostic_snapshot, capture_work_snapshot, clear_request_work,
    prepare_work_phase, record_executed_forward,
)


class CompactProducerTests(unittest.TestCase):
    def test_actual_ragged_rows_and_shared_prefixes(self):
        rounds = Phase3TreeRounds(base=object(), domain=object(), width=3, depth=2)
        layout = rounds.build_tree(((5, 6), (), (5, 7)))
        self.assertEqual(layout.token_ids, (5, 6, 7))
        self.assertEqual(layout.column_rows, ((1, 2), (), (1, 3)))
        self.assertEqual(layout.parent_rows, (0, 1, 1))
        self.assertEqual(layout.terminal_rows, (2, 0, 3))
        self.assertEqual(layout.node_count, 3)
        adapter = DualTreeVerifyAdapter(rounds=rounds, token_pieces={}, request_id="r")
        adapter.bind_stream(SimpleNamespace(domain_prefix=()))
        proposal = adapter.propose(((5, 6), (), (5, 7)))
        self.assertEqual(proposal.paths, ((5, 6), (), (5, 7)))
        self.assertEqual(adapter.matching_column((5, 7)), 2)
        self.assertEqual(adapter.matching_column((5,)), 0)
        self.assertEqual(adapter.matching_column(()), 0)
        self.assertIsNone(adapter.matching_column((7,)))

    def test_ragged_verification_uses_actual_budget_and_terminal_rows(self):
        class ScriptWorker:
            def __init__(self, name):
                self.name = name
                self.max_num_batched_tokens = 5
                self.submissions = []
            def start_gate(self, payload, **options):
                self.submissions.append((payload, options))
        base, domain = ScriptWorker("base"), ScriptWorker("domain")
        rounds = Phase3TreeRounds(base=base, domain=domain, width=2, depth=2)
        rounds._prefix_len["r"] = 4
        rounds._computed_len["r"] = 3
        zeros = {field: 0 for field in (
            "initial_prefill_forwards", "initial_prefill_slots", "canonical_warm_forwards",
            "canonical_warm_slots", "verification_forwards", "verification_slots")}
        def receive(workers, *, captures):
            return {role: {"generation": 1, "work_by_request": {"r": zeros},
                           "rows": [{"request_id": "r", "position_index": row,
                                     "token_ids": [row], "logits": [-0.5],
                                     "log_normalizer": 0.0}
                                    for row in (3, 2)]}
                    for role in workers}
        with patch.object(tree_round_module, "receive_worker_frames", receive):
            rounds.round_topks("r", 0, domain_paths=((5, 6), (7,)),
                              base_paths=((5, 6), (7,)))
        for worker in (base, domain):
            payload, options = worker.submissions[0]
            self.assertEqual(payload["targets"][0]["proposal_token_ids"], [5, 6, 7])
            self.assertEqual(payload["targets"][0]["max_computed_tokens"], 7)
            self.assertEqual(options["positions_by_request"], {"r": [2, 3]})

    def test_root_only_uses_one_real_logit_row(self):
        rounds = Phase3TreeRounds(base=object(), domain=object(), width=2, depth=2)
        layout = rounds.build_tree(())
        self.assertEqual(layout.token_ids, ())
        self.assertEqual(layout.terminal_rows, (0,))
        self.assertEqual(layout.node_count, 0)

    def test_work_counts_executed_scheduled_rows_per_request(self):
        runner = SimpleNamespace(speculative_config=SimpleNamespace(method="external_tree"))
        worker = SimpleNamespace(model_runner=runner)
        prepare_work_phase(runner, {"a": "initial_prefill", "b": "canonical_warm"})
        with patch.dict(sys.modules, {"vllm.forward_context": SimpleNamespace(
                get_forward_context=lambda: SimpleNamespace(
                    cudagraph_runtime_mode=SimpleNamespace(name="NONE")))}):
            record_executed_forward(SimpleNamespace(num_scheduled_tokens={"a": 3, "b": 2}), runner)
        prepare_work_phase(runner, {"a": "verification", "b": "verification"})
        tree = build_compact_tree(((11, 12),), width=1, depth=2)
        output = SimpleNamespace(num_scheduled_tokens={"a": 4, "b": 0},
                                 scheduled_spec_decode_tokens={"a": tree.token_ids})
        runner._external_tree_step_layouts = (output, {"a": (tree, 2)})
        gate = SimpleNamespace(active=True, external_tree=True, tree_descriptors={
            "a": {"prefix_length": 9, "computed_length": 7, "choices": tree.choices}})
        with patch.dict(sys.modules, {"vllm.forward_context": SimpleNamespace(
                get_forward_context=lambda: SimpleNamespace(
                    cudagraph_runtime_mode=SimpleNamespace(name="PIECEWISE")))}), patch(
                "mm_infer.vllm_bridge.resident_logits_hook._ensure_direct_gate",
                return_value=gate):
            record_executed_forward(output, runner)
        snapshot = capture_work_snapshot(runner, ("a", "b"))
        self.assertEqual(snapshot["a"]["initial_prefill_forwards"], 1)
        self.assertEqual(snapshot["a"]["initial_prefill_slots"], 3)
        self.assertEqual(snapshot["a"]["verification_forwards"], 1)
        self.assertEqual(snapshot["a"]["verification_slots"], 4)
        self.assertEqual(snapshot["b"]["canonical_warm_forwards"], 1)
        self.assertEqual(snapshot["b"]["canonical_warm_slots"], 2)
        self.assertEqual(snapshot["b"]["verification_forwards"], 0)

    def test_request_id_reuse_resets_counters_and_prefill_phase(self):
        runner = SimpleNamespace(speculative_config=SimpleNamespace(method="external_tree"))
        worker = SimpleNamespace(model_runner=runner)
        prepare_work_phase(runner, {"reused": "verification"})
        tree = build_compact_tree(((10, 11, 12),), width=1, depth=3)
        output = SimpleNamespace(num_scheduled_tokens={"reused": 4},
                                 scheduled_spec_decode_tokens={"reused": tree.token_ids})
        runner._external_tree_step_layouts = (output, {"reused": (tree, 1)})
        gate = SimpleNamespace(active=True, external_tree=True, tree_descriptors={
            "reused": {"prefix_length": 8, "computed_length": 7}})
        with patch.dict(sys.modules, {"vllm.forward_context": SimpleNamespace(
                get_forward_context=lambda: SimpleNamespace(
                    cudagraph_runtime_mode=SimpleNamespace(name="FULL")))}), patch(
                "mm_infer.vllm_bridge.resident_logits_hook._ensure_direct_gate",
                return_value=gate):
            record_executed_forward(output, runner)
        self.assertEqual(capture_work_snapshot(runner, ("reused",))["reused"]["verification_slots"], 4)
        clear_request_work(runner, "reused")
        prepare_work_phase(runner, {"reused": "initial_prefill"})
        with patch.dict(sys.modules, {"vllm.forward_context": SimpleNamespace(
                get_forward_context=lambda: SimpleNamespace(
                    cudagraph_runtime_mode=SimpleNamespace(name="NONE")))}):
            record_executed_forward(SimpleNamespace(num_scheduled_tokens={"reused": 2}), runner)
        counters = capture_work_snapshot(runner, ("reused",))["reused"]
        self.assertEqual(counters["verification_slots"], 0)
        self.assertEqual(counters["initial_prefill_slots"], 2)

    def test_diagnostic_counts_ragged_paths_root_only_and_graph_runtime(self):
        runner = SimpleNamespace(speculative_config=SimpleNamespace(method="external_tree"))
        prepare_work_phase(runner, {"a": "canonical_warm", "b": "canonical_warm"})
        context = SimpleNamespace(cudagraph_runtime_mode=SimpleNamespace(name="NONE"))
        with patch.dict(sys.modules, {"vllm.forward_context": SimpleNamespace(
                get_forward_context=lambda: context)}):
            record_executed_forward(SimpleNamespace(
                num_scheduled_tokens={"a": 2, "b": 3}), runner)
            prepare_work_phase(runner, {"a": "verification", "b": "verification"})
            ragged = build_compact_tree(((5, 6), (), (5,)), width=3, depth=4)
            root = build_compact_tree((), width=2, depth=4)
            output = SimpleNamespace(num_scheduled_tokens={"a": 5, "b": 1},
                                     scheduled_spec_decode_tokens={
                                         "a": ragged.token_ids, "b": root.token_ids})
            runner._external_tree_step_layouts = (
                output, {"a": (ragged, 2), "b": (root, 1)})
            gate = SimpleNamespace(active=True, external_tree=True, tree_descriptors={
                "a": {"prefix_length": 9, "computed_length": 7, "choices": ragged.choices},
                "b": {"prefix_length": 8, "computed_length": 7, "choices": root.choices}})
            with patch("mm_infer.vllm_bridge.resident_logits_hook._ensure_direct_gate",
                       return_value=gate):
                context.cudagraph_runtime_mode.name = "PIECEWISE"
                record_executed_forward(output, runner)
                context.cudagraph_runtime_mode.name = "FULL"
                record_executed_forward(output, runner)
        snapshot = capture_diagnostic_snapshot(runner, ("a", "b", "missing"))
        work = capture_work_snapshot(runner, ("a", "b"))
        self.assertEqual(snapshot["a"]["canonical_warm_trunk_slots"], 2)
        self.assertEqual(snapshot["a"]["verification_trunk_slots"], 4)
        self.assertEqual(snapshot["a"]["verification_proposal_slots"], 6)
        self.assertEqual(snapshot["a"]["verification_max_depth_histogram"], {"2": 2})
        self.assertEqual(snapshot["a"]["verification_path_length_histogram"],
                         {"2": 2, "0": 2, "1": 2})
        self.assertEqual(snapshot["a"]["graph_mode_forwards"], {
            "canonical_warm:NONE": 1, "verification:PIECEWISE": 1,
            "verification:FULL": 1})
        self.assertEqual(snapshot["b"]["verification_root_only_forwards"], 2)
        self.assertEqual(snapshot["b"]["verification_max_depth_histogram"], {"0": 2})
        self.assertEqual(snapshot["b"]["verification_path_length_histogram"], {"0": 4})
        for rid in ("a", "b"):
            self.assertEqual(work[rid]["verification_slots"],
                             snapshot[rid]["verification_trunk_slots"]
                             + snapshot[rid]["verification_proposal_slots"])
        snapshot["a"]["graph_mode_forwards"].clear()
        self.assertEqual(capture_diagnostic_snapshot(runner, ("a",))["a"]
                         ["graph_mode_forwards"]["verification:FULL"], 1)
        clear_request_work(runner, "a")
        self.assertEqual(capture_diagnostic_snapshot(runner, ("a",))["a"],
                         snapshot["missing"])

    def test_verification_without_real_descriptor_fails_closed(self):
        runner = SimpleNamespace(speculative_config=SimpleNamespace(method="external_tree"))
        prepare_work_phase(runner, {"r": "verification"})
        tree = build_compact_tree(((7,),), width=1, depth=1)
        output = SimpleNamespace(num_scheduled_tokens={"r": 2},
                                 scheduled_spec_decode_tokens={"r": tree.token_ids})
        runner._external_tree_step_layouts = (output, {"r": (tree, 1)})
        gate = SimpleNamespace(active=True, external_tree=True, tree_descriptors={})
        with patch("mm_infer.vllm_bridge.resident_logits_hook._ensure_direct_gate",
                   return_value=gate):
            with self.assertRaisesRegex(RuntimeError, "active tree descriptor"):
                record_executed_forward(output, runner)
        self.assertEqual(capture_work_snapshot(runner, ("r",))["r"]["verification_slots"], 0)
        self.assertEqual(capture_diagnostic_snapshot(runner, ("r",))["r"]
                         ["verification_proposal_slots"], 0)

    def test_work_snapshot_includes_last_capture_without_rpc(self):
        base = SimpleNamespace(name="base")
        domain = SimpleNamespace(name="domain")
        rounds = Phase3TreeRounds(base=base, domain=domain, width=2, depth=2)
        zeros = {field: 0 for field in (
            "initial_prefill_forwards", "initial_prefill_slots", "canonical_warm_forwards",
            "canonical_warm_slots", "verification_forwards", "verification_slots")}
        rounds._collect_work("r", {role: {"work_by_request": {"r": zeros}}
                                   for role in ("base", "domain")})
        latest = dict(zeros, verification_forwards=1, verification_slots=3)
        rounds._collect_work("r", {role: {"work_by_request": {"r": latest}}
                                   for role in ("base", "domain")})
        first = rounds.work_snapshot("r", complete=True)
        second = rounds.work_snapshot("r", complete=True)
        self.assertEqual((first.snapshot_index, second.snapshot_index), (0, 1))
        self.assertEqual(first.base.verification_slots, 3)
        self.assertEqual(first.domain.verification_forwards, 1)
        self.assertTrue(first.complete)
        with self.assertRaisesRegex(RuntimeError, "regressed"):
            rounds._collect_work("r", {"base": {"work_by_request": {"r": zeros}}})


if __name__ == "__main__":
    unittest.main()
