"""CPU-only staged regression tests; no vLLM installation required."""
from __future__ import annotations

import ast
import numpy as np
import importlib.util
import importlib.metadata
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[3]
BRIDGE = ROOT / "src/mm_infer/vllm_bridge"
LAYOUT = ROOT / "src/mm_infer/protocol/compact_tree_layout.py"
NATIVE = Path(importlib.metadata.distribution("vllm").locate_file("vllm"))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


layout = load("compact_tree_layout_test", LAYOUT)
kv = load("evolving_tree_kv_test", BRIDGE / "evolving_tree_kv.py")


def method(path, name, globals_):
    tree = ast.parse(path.read_text())
    node = next(item for item in ast.walk(tree)
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                and item.name == name)
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(module, str(path), "exec"), globals_)
    return globals_[name]


class CompactNativeTest(unittest.TestCase):
    def test_real_nodes_and_root_only(self):
        for paths, expected in [([[3, 4], [7], []], (3, 4, 7)),
                                ([[], [], []], ())]:
            tree = layout.build_compact_tree(paths, width=3, depth=2)
            self.assertEqual(tree.token_ids, expected)
            self.assertEqual(tree.position_offsets, (0,) + tree.depths)
            self.assertEqual(len(tree.token_ids), sum(map(len, paths)))
            tree.validate_against(token_ids=list(expected))
            with self.assertRaises(ValueError):
                tree.validate_against(token_ids=list(expected) + [0])

    def test_independent_same_token_columns_and_rebase(self):
        state = kv.EvolvingTreeKV()
        state.update_metadata(identity=(1, 9), paths=((5, 6), (5, 7)),
                              width=2, tree_slots=(1, 2, 3, 4, 5),
                              include_root=True)
        self.assertEqual(len(state.nodes), 5)
        state.update_metadata(identity=(1, 9), paths=((5,), ()), width=2,
                              tree_slots=(1, 2), include_root=True)
        self.assertEqual(state.nodes, frozenset({(), (0, 5)}))  # reused slots invalidate omissions
        state.rebase(identity=(1, 9), tokens=(5,))
        self.assertFalse(state.nodes)
        state.update_metadata(identity=(2, 10), paths=((5, 6), (7, 8)),
                              width=2, tree_slots=(1, 2, 3, 4, 5), include_root=True)
        state.update_metadata(identity=(2, 10), paths=((9,), ()),
                              width=2, tree_slots=(1, 2), include_root=True)
        self.assertEqual(state.nodes, frozenset({(), (0, 9)}))
        state.rebase(identity=(2, 10), tokens=(5,))
        self.assertFalse(state.nodes)  # omitted old path cannot survive reused slot
        state.clear()
        self.assertFalse(state.nodes)
        self.assertIsNone(state.identity)

    def test_physical_root_is_last_trunk_row(self):
        tree = layout.build_compact_tree([[12, 13], [22], []], width=3, depth=2)
        tree.validate_against(token_ids=[12, 13, 22])
        for trunk in (1, 4):
            self.assertEqual(trunk + tree.node_count, trunk + 3)
            self.assertEqual([trunk - 1 + offset
                              for offset in tree.position_offsets],
                             [trunk - 1, trunk, trunk + 1, trunk])

    def test_ragged_attention_sibling_isolation(self):
        tree = layout.build_compact_tree([[3, 4], [7], []], width=3, depth=2)
        self.assertEqual(tree.choices, ((0,), (0, 0), (1,)))
        choices = tree.choices
        for trunk in (1, 3):
            size = trunk + tree.node_count
            mask = [[False] * size for _ in range(size)]
            for row in range(trunk):
                mask[row][:row + 1] = [True] * (row + 1)
            for row, choice in enumerate(choices, start=trunk):
                mask[row][:trunk] = [True] * trunk
                mask[row][row] = True
                for length in range(1, len(choice)):
                    mask[row][trunk + choices.index(choice[:length])] = True
            self.assertTrue(mask[trunk + 1][trunk])  # column zero ancestor
            self.assertFalse(mask[trunk + 2][trunk + 1])  # sibling isolated
            self.assertFalse(mask[trunk + 2][trunk])
            self.assertTrue(all(mask[trunk + 2][:trunk]))  # canonical trunk

    def test_root_only_native_positions(self):
        gate = SimpleNamespace(active=True, external_tree=True,
                               tree_descriptors={"r": dict(paths=[[], []], width=2,
                                    depth=2, prefix_length=6, computed_length=3)})
        source = BRIDGE / "external_tree_state.py"
        fn = method(source, "apply_tree_positions", {
            "_step_tree_layouts": lambda runner, output: runner._external_tree_step_layouts[1]})
        positions = torch.full((3,), -1, dtype=torch.long)
        runner = SimpleNamespace(uses_mrope=False, uses_xdrope_dim=0,
            positions=positions, input_batch=SimpleNamespace(req_ids=["r"],
            num_computed_tokens_cpu=[3]))
        schedule = SimpleNamespace(num_scheduled_tokens={"r": 3},
                                   scheduled_spec_decode_tokens={"r": []})
        runner._external_tree_step_layouts = (
            schedule, {"r": (layout.build_compact_tree([[], []], width=2, depth=2), 3)})
        with patch.dict(sys.modules, {
            "mm_infer": SimpleNamespace(),
            "mm_infer.vllm_bridge": SimpleNamespace(),
            "mm_infer.vllm_bridge.resident_logits_hook": SimpleNamespace(
                _ensure_direct_gate=lambda: gate),
            "mm_infer.protocol": SimpleNamespace(),
            "mm_infer.protocol.compact_tree_layout": SimpleNamespace(
                build_compact_tree=layout.build_compact_tree),
        }):
            fn(runner, schedule)
        self.assertEqual(positions.tolist(), [3, 4, 5])

    def test_scheduler_target_empty_vs_none_and_epoch(self):
        target = SimpleNamespace(eligible=True, target_epoch=1,
                                 minimum_target_epoch=0, progress_epoch=0,
                                 external_draft_token_ids=None)
        method_global = {"_MMInferRequestTarget": lambda **kw: SimpleNamespace(**kw)}
        set_target = method(NATIVE / "v1/core/sched/scheduler.py", "set_request_target", method_global)
        request = SimpleNamespace(num_tokens=10, num_computed_tokens=8,
                                  spec_token_ids=[])
        scheduler = SimpleNamespace(_mm_infer_target_fence_enabled=True,
            _mm_infer_external_tree=True, _mm_infer_request_targets={},
            requests={"r": request}, num_spec_tokens=16, max_model_len=100,
            get_request_target_progress=lambda rid: {"id": rid})
        self.assertEqual(set_target(scheduler, "r", 10, True, 1), {"id": "r"})
        self.assertIsNone(scheduler._mm_infer_request_targets["r"].external_draft_token_ids)
        with self.assertRaisesRegex(ValueError, "changed within one epoch"):
            set_target(scheduler, "r", 10, True, 1, [])
        set_target(scheduler, "r", 10, True, 2, [])
        self.assertEqual(scheduler._mm_infer_request_targets["r"].external_draft_token_ids, ())
        with self.assertRaisesRegex(ValueError, "changed within one epoch"):
            set_target(scheduler, "r", 11, True, 2, [1])
        set_target(scheduler, "r", 12, True, 3, [11, 12])
        self.assertEqual(request.spec_token_ids, [11, 12])
        with self.assertRaisesRegex(RuntimeError, "complete tree"):
            set_target(scheduler, "r", 12, True, 4, [])

    def test_root_only_sampler_does_not_append_phantom_token(self):
        # Native bookkeeping -> native scheduler output -> bridge retirement.
        bookkeeping = method(NATIVE / "v1/worker/gpu_model_runner.py",
            "_bookkeeping_sync", {"np": np,
                "envs": SimpleNamespace(VLLM_COMPUTE_NANS_IN_LOGITS=False)})
        retirement = method(BRIDGE / "external_tree_state.py", "retire_tree_step", {})
        for trunk in (1, 3):
            with self.subTest(trunk=trunk):
                prefix = 21
                request = SimpleNamespace(num_computed_tokens=prefix-trunk,
                                          num_tokens=prefix, spec_token_ids=[])
                def append(token):
                    request.num_tokens += 1
                request.append_output_token_ids = append
                cached = SimpleNamespace(num_computed_tokens=prefix-trunk,
                                          prev_num_draft_len=0, output_token_ids=[])
                batch = SimpleNamespace(num_reqs=1, req_ids=["r"],
                    req_id_to_index={"r": 0}, spec_token_ids=[[]],
                    num_computed_tokens_cpu=[prefix-trunk],
                    num_tokens_no_spec=[prefix], token_ids_cpu=np.zeros((1, 64), dtype=np.int64),
                    is_token_ids=np.zeros((1, 64), dtype=np.bool_))
                runner = SimpleNamespace(input_batch=batch, requests={"r": cached},
                    discard_request_mask=SimpleNamespace(np=np.array([False])),
                    use_async_scheduling=False, max_model_len=64,
                    _to_list=lambda tokens: tokens.tolist(),
                    _get_prompt_logprobs_dict=lambda *args: {})
                output = SimpleNamespace(sampled_token_ids=torch.tensor([[-1]], dtype=torch.int32),
                                         logprobs_tensors=None)
                schedule = SimpleNamespace(num_scheduled_tokens={"r": trunk},
                    scheduled_spec_decode_tokens={"r": []},
                    mm_infer_external_draft_request_ids=("r",))
                request.num_computed_tokens += trunk  # native _update_after_schedule
                rows = bookkeeping(runner, schedule, output, None,
                                   torch.empty((trunk, 1)), trunk)[2]
                for token in rows[0]:
                    request.append_output_token_ids(token)  # native update_from_output
                self.assertEqual(rows, [[]])
                self.assertEqual(cached.output_token_ids, [])
                self.assertEqual(request.num_tokens, prefix)
                gate = SimpleNamespace(active=False, step_enabled=False,
                                       resolved_tokens={"r": ()})
                core = SimpleNamespace(scheduler=SimpleNamespace(requests={"r": request}),
                    model_executor=type("UniProcExecutor", (), {
                        "driver_worker": SimpleNamespace(worker=SimpleNamespace(model_runner=runner))})())
                engine = SimpleNamespace(engine_core=SimpleNamespace(engine_core=core))
                with patch.dict(sys.modules, {
                    "mm_infer": SimpleNamespace(),
                    "mm_infer.vllm_bridge": SimpleNamespace(),
                    "mm_infer.vllm_bridge.resident_logits_hook": SimpleNamespace(
                        _ensure_direct_gate=lambda: gate),
                }):
                    retired = retirement(engine, ("r",), {"r": prefix-trunk})
                self.assertEqual(retired, {"r": prefix-1})
                self.assertEqual(cached.num_computed_tokens, prefix-1)

    def test_native_bookkeeping_keeps_non_tree_and_warm_tokens(self):
        bookkeeping = method(NATIVE / "v1/worker/gpu_model_runner.py",
            "_bookkeeping_sync", {"np": np,
                "envs": SimpleNamespace(VLLM_COMPUTE_NANS_IN_LOGITS=False)})
        for discard, sampled, expected in (
            (False, 7, [[7]]),
            (True, -1, [[]]),
        ):
            with self.subTest(discard=discard):
                batch = SimpleNamespace(num_reqs=1, req_ids=["r"],
                    req_id_to_index={"r": 0}, num_tokens_no_spec=[4], generators={},
                    token_ids_cpu=np.zeros((1, 16), dtype=np.int64),
                    is_token_ids=np.zeros((1, 16), dtype=np.bool_))
                state = SimpleNamespace(output_token_ids=[])
                runner = SimpleNamespace(input_batch=batch, requests={"r": state},
                    discard_request_mask=SimpleNamespace(np=np.array([discard])),
                    use_async_scheduling=False, max_model_len=16,
                    _to_list=lambda tokens: tokens.tolist(),
                    _get_prompt_logprobs_dict=lambda *args: {})
                schedule = SimpleNamespace(num_scheduled_tokens={"r": 1},
                    scheduled_spec_decode_tokens={},
                    mm_infer_external_draft_request_ids=())
                output = SimpleNamespace(sampled_token_ids=torch.tensor([[sampled]]),
                                         logprobs_tensors=None)
                rows = bookkeeping(runner, schedule, output, None,
                                   torch.empty((1, 1)), 1)[2]
                self.assertEqual(rows, expected)
                self.assertEqual(state.output_token_ids, expected[0])

    def test_step_layout_ownership(self):
        lookup = method(BRIDGE / "external_tree_state.py", "_step_tree_layouts", {})
        step = SimpleNamespace(num_scheduled_tokens={"r": 1})
        runner = SimpleNamespace(_external_tree_step_layouts=(
            step, {"r": (layout.build_compact_tree([[]], width=1, depth=1), 1)}))
        self.assertIn("r", lookup(runner, step))
        with self.assertRaisesRegex(RuntimeError, "step-owned"):
            lookup(runner, SimpleNamespace(num_scheduled_tokens={"r": 1}))

    def test_native_execution_bridge_called_once_after_successful_forward(self):
        module = load("native_phase1_hook_test", NATIVE / "v1/worker/mm_infer_phase1_hook.py")
        invoked = []
        recorder = SimpleNamespace(record_executed_forward=lambda output, runner:
                                   invoked.append((output, runner)))
        runner = SimpleNamespace(speculative_config=SimpleNamespace(
            use_external_tree=lambda: True))
        output = SimpleNamespace(num_scheduled_tokens={"r": 3})
        with patch.dict(sys.modules, {
            "mm_infer": SimpleNamespace(),
            "mm_infer.vllm_bridge": SimpleNamespace(),
            "mm_infer.vllm_bridge.tree_work_accounting": recorder,
        }), patch.dict("os.environ", {"MM_INFER_PHASE1_EXTERNAL_TOKEN_GATE": "1"}), \
                patch.object(module, "_ensure_phase1_project_on_path"):
            module.maybe_record_external_tree_execution(
                scheduler_output=output, model_runner=runner)
        self.assertEqual(invoked, [(output, runner)])
        invoked.clear()
        with patch.dict("os.environ", {"MM_INFER_PHASE1_EXTERNAL_TOKEN_GATE": "0"}):
            module.maybe_record_external_tree_execution(
                scheduler_output=output, model_runner=runner)
        self.assertFalse(invoked)

    def test_native_full_graph_always_disabled_for_tree_steps(self):
        runner = SimpleNamespace(speculative_config=SimpleNamespace(
            use_external_tree=lambda: True))
        fn = method(NATIVE / "v1/worker/gpu_model_runner.py",
                    "_external_tree_disable_full_graph", {})
        gate = SimpleNamespace(active=True, external_tree=True, tree_descriptors={"r": {}})
        schedule = SimpleNamespace(num_scheduled_tokens={"r": 17})
        with patch.dict(sys.modules, {
            "mm_infer": SimpleNamespace(),
            "mm_infer.vllm_bridge": SimpleNamespace(),
            "mm_infer.vllm_bridge.resident_logits_hook": SimpleNamespace(
                _ensure_direct_gate=lambda: gate),
        }):
            # Any active external-tree step is forbidden from FULL replay: the
            # captured fixed BFS topology can never match a branch-major tree.
            self.assertTrue(fn(runner, schedule))
            gate.tree_descriptors = {"r": {}, "s": {}}
            with self.assertRaisesRegex(RuntimeError, "exclusive layout ownership"):
                fn(runner, schedule)  # scheduler/descriptor set mismatch fails closed
            gate.tree_descriptors = {"r": {}}
            gate.active = False
            self.assertFalse(fn(runner, schedule))  # WARM/ordinary step unchanged
            plain = SimpleNamespace(speculative_config=SimpleNamespace(
                use_external_tree=lambda: False))
            self.assertFalse(fn(plain, schedule))  # non-external-tree engine

if __name__ == "__main__":
    unittest.main()
