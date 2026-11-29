from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mm_infer.vllm_bridge import external_tree_state, resident_logits_hook


@pytest.mark.parametrize("trace_path", ["", "   ", "/tmp/test-speed.jsonl"])
def test_retained_capture_timing_is_opt_in_and_preserves_gate(monkeypatch, trace_path):
    order = []
    descriptors = {"r": {"determination": 1}}
    gate = SimpleNamespace(
        step_enabled=True, active=True, capture_enabled=True,
        request_ids=("r",), external_tree=True, tree_descriptors=descriptors,
        capture_metadata={},
        capture=lambda **kwargs: order.append(("gate", kwargs)),
    )
    monkeypatch.setenv("MM_INFER_PHASE1_EXTERNAL_TOKEN_GATE", "1")
    monkeypatch.setenv("MM_INFER_PHASE3_SPEED_TRACE_PATH", trace_path)
    monkeypatch.setattr(resident_logits_hook, "_ensure_direct_gate", lambda: gate)
    capture = Mock(side_effect=lambda *args: order.append(("kv", args)))
    monkeypatch.setattr(external_tree_state, "capture_tree_kv", capture)
    clock = Mock(side_effect=[10.0, 10.125])
    monkeypatch.setattr(resident_logits_hook.time, "perf_counter", clock)
    span = Mock()
    monkeypatch.setattr(resident_logits_hook, "speed_span", span)
    scheduler = SimpleNamespace(scheduled_spec_decode_tokens={"r": [4]})
    batch = SimpleNamespace(req_ids=["r"])
    logits = SimpleNamespace(shape=(2, 8))
    runner, slots = object(), object()

    resident_logits_hook.capture_verification_logits(
        scheduler_output=scheduler, input_batch=batch, logits=logits,
        model_runner=runner, slot_mappings=slots,
    )

    capture.assert_called_once_with(runner, scheduler, slots, descriptors)
    assert [entry[0] for entry in order] == ["kv", "gate"]
    assert order[1][1] == {"row_keys": [("r", 0), ("r", 1)], "logits": logits}
    assert not hasattr(gate, "tree_context")  # logical-only tree retirement
    if trace_path.strip():
        span.assert_called_once_with("r", "retained_tree_kv_capture_wall", 125.0)
        assert clock.call_count == 2
    else:
        span.assert_not_called()
        clock.assert_not_called()


def test_failed_retained_capture_does_not_publish_success_span(monkeypatch):
    gate = SimpleNamespace(
        step_enabled=True, active=True, capture_enabled=True,
        request_ids=("r",), external_tree=True,
        tree_descriptors={"r": {}}, capture_metadata={}, capture=Mock(),
    )
    monkeypatch.setenv("MM_INFER_PHASE1_EXTERNAL_TOKEN_GATE", "1")
    monkeypatch.setenv("MM_INFER_PHASE3_SPEED_TRACE_PATH", "/tmp/test-speed.jsonl")
    monkeypatch.setattr(resident_logits_hook, "_ensure_direct_gate", lambda: gate)
    monkeypatch.setattr(external_tree_state, "capture_tree_kv", Mock(side_effect=RuntimeError("invalid KV")))
    span = Mock()
    monkeypatch.setattr(resident_logits_hook, "speed_span", span)
    with pytest.raises(RuntimeError, match="invalid KV"):
        resident_logits_hook.capture_verification_logits(
            scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={}),
            input_batch=SimpleNamespace(req_ids=["r"]), logits=SimpleNamespace(shape=(1, 8)),
        )
    gate.capture.assert_not_called()
    span.assert_not_called()
