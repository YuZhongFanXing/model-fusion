from __future__ import annotations
import unittest
import socket
import threading
import multiprocessing as mp
from unittest.mock import patch

import mm_infer.domain.phase3_tree_rounds as rounds_module

from mm_infer.domain.worker_process import DualVllmWorker
from mm_infer.vllm_bridge.resident_logits_hook import DirectExternalGate

from mm_infer.domain.phase3_tree_rounds import Phase3TreeRounds


class ScriptWorker(DualVllmWorker):
    """Script engine responses over the same socket/Pipe transport as production."""

    def __init__(self, name, computed_after_warm):
        parent, self.engine_control = mp.Pipe()
        hub, self.engine_gate = socket.socketpair()
        super().__init__(name, self, parent, hub, threading.Lock(), 100, 0)
        self.commands = []
        self.computed = computed_after_warm
        self.frontiers = {}
        self.logical_lengths = {}
        self.frontier_drift = 0
        self.commit_advance = 0
        self.commit_diagnostic_override = {}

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
            self.logical_lengths[rid] += len(command["token_ids"])
            self.frontiers[rid] += self.commit_advance
            diagnostic = {
                "old_computed": old, "new_computed": self.frontiers[rid],
                "prefix_length": command["prefix_length"],
                "append_length": len(command["token_ids"]),
                "valid_canonical_extent": self.frontiers[rid],
                "zero_copy_rows": self.commit_advance, "copied_rows": 0,
                "copied_bytes": 0, "kv_commit_write": command["kv_commit_write"],
                "reason": "scripted",
            }
            diagnostic.update(self.commit_diagnostic_override)
            self.engine_control.send({"type": "result", "request_id": rid,
                "determination": command["determination"],
                "num_computed_tokens": self.frontiers[rid],
                "commit_diagnostic": diagnostic})
        elif operation == "clear_tree_kv":
            self.engine_control.send({"type": "result", "request_id": command["request_id"]})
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
            for rid in resolution["tokens_by_request"]:
                # Native retirement keeps all canonical KV except the root.
                self.frontiers[rid] = self.logical_lengths[rid] - 1 + self.frontier_drift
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


class Phase3TreeRoundsTest(unittest.TestCase):
    def setUp(self):
        old_layout = patch.object(rounds_module, "advanced_tree_compression_enabled", return_value=False)
        old_layout.start()
        self.addCleanup(old_layout.stop)

    def make(self):
        base, domain = ScriptWorker("base", 3), ScriptWorker("domain", 3)
        self.addCleanup(base.cleanup)
        self.addCleanup(domain.cleanup)
        rounds = Phase3TreeRounds(base=base, domain=domain, width=2, depth=2)
        return rounds, base, domain

    def test_open_warms_both_engines_without_logits(self):
        rounds, base, domain = self.make()
        rounds.open("r1", [10, 11, 12, 13])
        for worker in (base, domain):
            ops = [c.get("operation") for c in worker.commands]
            self.assertEqual(ops[0], "open_request")
            steps = [c for c in worker.commands if c.get("operation") == "target_step"]
            self.assertTrue(steps)
            self.assertTrue(all(c["targets"][0]["phase"] == "warm" for c in steps))
            self.assertTrue(all(not c["targets"][0]["proposal_token_ids"] for c in steps))

    def test_round_payload_and_selected_rows(self):
        rounds, base, domain = self.make()
        rounds.open("r1", [10, 11, 12, 13])
        domain_res, base_res = rounds.round_topks(
            "r1", 0, domain_paths=[(5, 6), (7,)], base_paths=[(5, 6), (7,)]
        )
        steps = [c for c in domain.commands if c.get("operation") == "target_step"]
        final = steps[-1]["targets"][0]
        arm = [c for c in domain.commands if c.get("type") == "arm"][-1]
        self.assertIs(arm["tree_by_request"]["r1"]["logical_commit_only"], True)
        self.assertEqual(final["phase"], "boundary_logits")
        # Independent real branches occupy contiguous rows without padding.
        self.assertEqual(final["proposal_token_ids"], [5, 6, 7])
        self.assertEqual(final["target_epoch"], 2)  # warm=1, logits=2
        self.assertEqual(domain_res.token_ids, ((12, 17), (13, 24)))
        self.assertEqual(len(domain_res.token_ids), 2)
        self.assertEqual(domain_res.log_normalizers, (2.0, 2.0))
        self.assertEqual(arm['tree_by_request']['r1']['terminal_rows'], [2, 3])

    def test_root_only_verification_keeps_explicit_empty_proposal(self):
        rounds, base, domain = self.make()
        rounds.open('r1', [10, 11, 12, 13])
        result, _ = rounds.round_topks('r1', 0, domain_paths=[], base_paths=[])
        step = [c for c in base.commands if c.get('operation') == 'target_step'][-1]
        arm = [c for c in base.commands if c.get('type') == 'arm'][-1]
        self.assertEqual(step['targets'][0]['proposal_token_ids'], [])
        self.assertEqual(step['targets'][0]['max_computed_tokens'], 4)
        self.assertEqual(arm['positions_by_request'], {'r1': [0, 0]})
        self.assertEqual(result.token_ids, ((10, 3), (10, 3)))

    def test_commit_advances_frontier_and_clears_generation(self):
        rounds, base, domain = self.make()
        rounds.open("r1", [10, 11, 12, 13])
        rounds.round_topks("r1", 0, domain_paths=[(5, 6), (7,)],
                           base_paths=[(5, 6), (7,)])
        before = rounds._prefix_len["r1"]
        rounds.commit("r1", (5, 6))
        commits = [c for c in domain.commands if c.get("operation") == "commit_tree"]
        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[0]["determination"], 0)
        self.assertEqual(commits[0]["token_ids"], [5, 6])
        self.assertEqual(rounds._prefix_len["r1"], before + 2)
        self.assertEqual(rounds._pending_generation, {})

    def test_next_round_max_computed_follows_frontier(self):
        rounds, base, domain = self.make()
        rounds.open("r1", [10, 11, 12, 13])
        rounds.round_topks("r1", 0, domain_paths=[(5, 6), (7,)],
                           base_paths=[(5, 6), (7,)])
        rounds.commit("r1", (5,))
        rounds.round_topks("r1", 1, domain_paths=[(8,), (9,)],
                           base_paths=[(8,), (9,)])
        steps = [c for c in domain.commands if c.get("operation") == "target_step"]
        last = steps[-1]["targets"][0]
        self.assertEqual(last["max_computed_tokens"], 4 + 1 + 2)
        self.assertEqual(last["phase"], "boundary_logits")

    def test_later_round_retires_only_and_accepts_an_earlier_beam(self):
        rounds, base, domain = self.make()
        rounds.open("r1", [10, 11, 12, 13])
        rounds.begin_determination("r1")
        rounds.round_topks("r1", 0, domain_paths=[(5, 6), (7,)], base_paths=[(5, 6), (7,)])
        rounds.round_topks("r1", 1, domain_paths=[(8, 9)], base_paths=[(8, 9)])
        self.assertTrue(rounds.has_verified_path((5, 6)))
        self.assertTrue(rounds.has_verified_path((8, 9)))
        rounds.commit("r1", (5, 6))
        resolves = [c for c in base.commands if c.get("type") == "resolve"]
        self.assertEqual([c["tokens_by_request"]["r1"] for c in resolves], [[], []])
        commits = [c for c in base.commands if c.get("operation") == "commit_tree"]
        self.assertEqual(commits[0]["token_ids"], [5, 6])
        steps = [c for c in base.commands if c.get("operation") == "target_step"
                 and c["targets"][0]["phase"] == "boundary_logits"]
        self.assertEqual(len(steps), 2)
        rounds.end_determination("r1")
        self.assertFalse(rounds.has_verified_path((5, 6)))
        self.assertEqual(rounds._provenance_totals["r1"], {
            "determinations": 1, "committed_domain_tokens": 2,
            "proposal_rows": 5, "unique_forward_prefix_rows": 5,
            "selected_proposal_rows": 2,
            "unchosen_proposal_rows": 3, "matched_domain_tokens": 2,
            "final_first_path_matches": 0,
        })

    def test_provenance_counts_repeated_rows_and_empty_commit(self):
        rounds, _, _ = self.make()
        rounds.open("r1", [10, 11, 12, 13])
        rounds.begin_determination("r1")
        rounds.round_topks("r1", 0, domain_paths=[(5, 6), (5, 7)],
                           base_paths=[(5, 6), (5, 7)])
        rounds.commit("r1", (5, 6))
        rounds.end_determination("r1")
        totals = rounds._provenance_totals["r1"]
        self.assertEqual((totals["proposal_rows"], totals["unique_forward_prefix_rows"],
                          totals["selected_proposal_rows"], totals["unchosen_proposal_rows"],
                          totals["matched_domain_tokens"], totals["final_first_path_matches"]),
                         (4, 3, 3, 1, 2, 2))
        rounds.begin_determination("r1")
        rounds.round_topks("r1", 1, domain_paths=[(8,), (9,)],
                           base_paths=[(8,), (9,)])
        rounds.end_determination("r1")
        self.assertEqual(totals["determinations"], 2)
        self.assertEqual(totals["committed_domain_tokens"], 2)
        self.assertEqual(totals["unchosen_proposal_rows"], 3)

    def test_shared_prefix_provenance_counts_physical_rows_and_fanout(self):
        with patch.object(rounds_module, "advanced_tree_compression_enabled", return_value=True):
            rounds, base, domain = self.make()
            rounds.open("r1", [10, 11, 12, 13])
            rounds.begin_determination("r1")
            domain_result, base_result = rounds.round_topks(
                "r1", 0, domain_paths=[(5, 6), (5, 7), (5, 6)],
                base_paths=[(5, 6), (5, 7), (5, 6)])
            steps = [c for c in domain.commands if c.get("operation") == "target_step"]
            self.assertEqual(steps[-1]["targets"][0]["proposal_token_ids"], [5, 6, 7])
            arm = [c for c in base.commands if c.get("type") == "arm"][-1]
            self.assertEqual(arm["tree_by_request"]["r1"]["terminal_rows"], [2, 3, 2])
            self.assertEqual(arm["positions_by_request"], {"r1": [2, 3, 2]})
            self.assertEqual(domain_result.token_ids[0], domain_result.token_ids[2])
            self.assertEqual(base_result.token_ids[0], base_result.token_ids[2])
            self.assertEqual(rounds._proposal_rows, [(5,), (5, 6), (5, 7)])
            rounds.commit("r1", (5, 6))
            rounds.end_determination("r1")
            totals = rounds._provenance_totals["r1"]
            self.assertEqual((totals["proposal_rows"], totals["unique_forward_prefix_rows"],
                              totals["selected_proposal_rows"], totals["unchosen_proposal_rows"],
                              totals["matched_domain_tokens"], totals["final_first_path_matches"]),
                             (3, 3, 2, 1, 2, 2))

    def test_shared_workers_can_verify_another_session_before_commit(self):
        first, base, domain = self.make()
        second = Phase3TreeRounds(base=base, domain=domain, width=2, depth=2)
        first.open("r1", [10, 11, 12, 13])
        second.open("r2", [20, 21, 22, 23])
        first.begin_determination("r1")
        first.round_topks("r1", 0, domain_paths=[(5, 6)], base_paths=[(5, 6)])
        first.retire("r1")
        second.begin_determination("r2")
        second.round_topks("r2", 0, domain_paths=[(7, 8)], base_paths=[(7, 8)])
        second.retire("r2")
        first.commit("r1", (5, 6))
        second.commit("r2", (7,))
        commits = [c for c in base.commands if c.get("operation") == "commit_tree"]
        self.assertEqual([c["request_id"] for c in commits], ["r1", "r2"])
        self.assertEqual([c["token_ids"] for c in commits], [[5, 6], [7]])

    def test_open_starts_both_roles_before_each_completion_wait(self):
        from unittest.mock import patch
        from mm_infer.domain.worker_process import receive_worker_frames
        rounds, base, domain = self.make()
        stages = []
        def receive(workers, *, captures):
            self.assertTrue(base._inflight)
            self.assertTrue(domain._inflight)
            stages.append([worker.commands[-1]["operation"] for worker in workers.values()])
            return receive_worker_frames(workers, captures=captures)
        with patch("mm_infer.domain.phase3_tree_rounds.receive_worker_frames", receive):
            rounds.open("r1", [10, 11, 12, 13])
        self.assertEqual(stages, [["open_request", "open_request"],
                                  ["target_step", "target_step"]])

    def test_warm_requires_exact_root_frontier(self):
        for computed in (2, 4):
            with self.subTest(computed=computed):
                rounds, base, domain = self.make()
                domain.computed = computed
                with self.assertRaisesRegex(RuntimeError, "native frontier mismatch"):
                    rounds.open("r1", [10, 11, 12, 13])
                self.assertNotIn("r1", rounds._prefix_len)

    def test_one_token_open_has_zero_warm_frontier(self):
        rounds, base, domain = self.make()
        base.computed = domain.computed = 0
        rounds.open("r1", [10])
        self.assertEqual(rounds._prefix_len["r1"], 1)
        self.assertEqual(len(base.commands), 2)
        self.assertEqual(base.commands[-1]["targets"][0]["max_computed_tokens"], 0)

    def test_retirement_rejects_frontier_drift_before_commit(self):
        rounds, base, domain = self.make()
        rounds.open("r1", [10, 11, 12, 13])
        rounds.round_topks("r1", 0, domain_paths=[(5, 6)], base_paths=[(5, 6)])
        domain.frontier_drift = 1
        with self.assertRaisesRegex(RuntimeError, "native frontier mismatch"):
            rounds.commit("r1", (5,))
        self.assertFalse(any(c.get("operation") == "commit_tree" for c in base.commands))
        self.assertEqual(rounds._prefix_len["r1"], 4)

    def test_empty_or_duplicate_open_is_rejected_before_sending(self):
        rounds, base, domain = self.make()
        with self.assertRaises(ValueError):
            rounds.open("r1", [])
        self.assertEqual(base.commands, [])
        rounds.open("r1", [10, 11, 12, 13])
        before = len(base.commands)
        with self.assertRaisesRegex(RuntimeError, "duplicate resident"):
            rounds.open("r1", [10, 11, 12, 13])
        self.assertEqual(len(base.commands), before)

    def test_extended_trunk_single_tree_without_intervening_warm(self):
        rounds, base, domain = self.make()
        rounds.open("r1", [10, 11, 12, 13])
        rounds.round_topks("r1", 0, domain_paths=[(5, 6)], base_paths=[(5, 6)])
        rounds.commit("r1", (5, 6, 7))  # one off-tree ID follows a verified branch
        self.assertEqual(rounds._computed_len["r1"], 3)
        result, _ = rounds.round_topks("r1", 1, domain_paths=[(8,)], base_paths=[(8,)])
        self.assertEqual(result.token_ids[0], (11, 10))
        for worker in (base, domain):
            steps = [c for c in worker.commands if c.get("operation") == "target_step"]
            self.assertEqual([c["targets"][0]["phase"] for c in steps],
                             ["warm", "boundary_logits", "boundary_logits"])
            # The capture gate descriptor is transmitted separately from target_step.
            self.assertEqual(steps[-1]["targets"][0]["max_computed_tokens"], 8)
        self.assertEqual(rounds._computed_len["r1"], 3)
        rounds.retire("r1")
        self.assertEqual(rounds._computed_len["r1"], 6)
        rounds.commit("r1", (8,))
        rounds.round_topks("r1", 2, domain_paths=[(9,)], base_paths=[(9,)])
        rounds.retire("r1")
        self.assertEqual(rounds._computed_len["r1"], 7)
        self.assertTrue(rounds.has_verified_path((9,)))
        for worker in (base, domain):
            steps = [c for c in worker.commands if c.get("operation") == "target_step"]
            self.assertEqual([c["targets"][0]["phase"] for c in steps],
                             ["warm", "boundary_logits", "boundary_logits", "boundary_logits"])

    def test_oversized_suffix_uses_lazy_budgeted_warm(self):
        rounds, base, domain = self.make()
        rounds.open("r1", [10, 11, 12, 13])
        rounds._prefix_len["r1"] = 9
        rounds._computed_len["r1"] = 0  # force 9 actual query rows over budget
        for worker in (base, domain):
            worker.max_num_batched_tokens = 8
            worker.computed = 8
        rounds.round_topks("r1", 0, domain_paths=[(5,)], base_paths=[(5,)])
        steps = [c for c in base.commands if c.get("operation") == "target_step"]
        self.assertEqual([c["targets"][0]["phase"] for c in steps],
                         ["warm", "warm", "boundary_logits"])
        self.assertEqual(steps[1]["targets"][0]["max_computed_tokens"], 8)
        self.assertEqual(steps[2]["targets"][0]["max_computed_tokens"], 10)
        self.assertEqual(rounds._computed_len["r1"], 8)

    def test_failed_capture_poison_blocks_future_tree(self):
        from unittest.mock import patch
        rounds, base, domain = self.make()
        rounds.open("r1", [10, 11, 12, 13])
        with patch("mm_infer.domain.phase3_tree_rounds.receive_worker_frames",
                   side_effect=RuntimeError("ambiguous engine result")):
            with self.assertRaisesRegex(RuntimeError, "ambiguous engine result"):
                rounds.round_topks("r1", 0, domain_paths=[(5,)], base_paths=[(5,)])
        before = len(base.commands)
        with self.assertRaisesRegex(RuntimeError, "fused canonical tree failed"):
            rounds.round_topks("r1", 1, domain_paths=[(6,)], base_paths=[(6,)])
        self.assertEqual(len(base.commands), before)

    def test_promoted_frontier_reduces_next_trunk(self):
        rounds, base, domain = self.make()
        rounds.open("r1", [10, 11, 12, 13])
        rounds.round_topks("r1", 0, domain_paths=[(5, 6)], base_paths=[(5, 6)])
        base.commit_advance = domain.commit_advance = 2
        rounds.commit("r1", (5, 6))
        self.assertEqual(rounds._computed_len["r1"], 5)
        rounds.round_topks("r1", 1, domain_paths=[(7,)], base_paths=[(7,)])
        arm = [c for c in base.commands if c.get("type") == "arm"][-1]
        descriptor = arm["tree_by_request"]["r1"]
        self.assertEqual(descriptor["prefix_length"] - descriptor["computed_length"], 1)

    def test_mismatched_pair_poison_blocks_later_commit(self):
        rounds, base, domain = self.make()
        rounds.open("r1", [10, 11, 12, 13])
        base.commit_advance = 1
        with self.assertRaisesRegex(RuntimeError, "frontiers disagree"):
            rounds.commit("r1", (5, 6))
        before = len(base.commands)
        with self.assertRaisesRegex(RuntimeError, "canonical commit failed"):
            rounds.commit("r1", (7,))
        self.assertEqual(len(base.commands), before)
        self.assertEqual(rounds._prefix_len["r1"], 4)

    def test_default_off_rejects_write_acknowledgement(self):
        rounds, base, domain = self.make()
        rounds.open("r1", [10, 11, 12, 13])
        domain.commit_diagnostic_override = {"copied_rows": 1, "copied_bytes": 32}
        with self.assertRaisesRegex(RuntimeError, "watermark mismatch"):
            rounds.commit("r1", (5,))

    def test_finished_commit_reports_final_copy_statistics(self):
        import contextlib
        import io
        import json
        rounds, base, domain = self.make()
        rounds.kv_commit_write = True
        rounds.open("r1", [10, 11, 12, 13])
        for worker in (base, domain):
            worker.commit_advance = 1
            worker.commit_diagnostic_override = {"copied_rows": 1, "copied_bytes": 32,
                                                 "zero_copy_rows": 0}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            rounds.commit("r1", (5, 6), finished=True)
        event = json.loads(output.getvalue())
        self.assertTrue(event["complete"])
        self.assertTrue(event["kv_commit_write"])
        self.assertEqual(event["roles"]["domain"]["commit"]["copied_rows"], 1)
        self.assertEqual(event["roles"]["base"]["commit"]["copied_bytes"], 32)
        self.assertTrue(base.commands[-1]["finished"])

    def test_frontier_cannot_exceed_physical_evidence_or_boundary(self):
        for advance, extent in ((1, 3), (2, 9)):
            with self.subTest(advance=advance, extent=extent):
                rounds, base, domain = self.make()
                rounds.open("r1", [10, 11, 12, 13])
                for worker in (base, domain):
                    worker.commit_advance = advance
                    worker.commit_diagnostic_override = {"valid_canonical_extent": extent}
                with self.assertRaisesRegex(RuntimeError, "watermark mismatch"):
                    rounds.commit("r1", (5,))

    def test_width_and_depth_guards(self):
        rounds, _, _ = self.make()
        with self.assertRaises(ValueError):
            rounds.build_tree([(1,), (2,), (3,)])   # 3 > width 2
        with self.assertRaises(ValueError):
            rounds.build_tree([(1, 2, 3)])          # depth+1


if __name__ == "__main__":
    unittest.main()
