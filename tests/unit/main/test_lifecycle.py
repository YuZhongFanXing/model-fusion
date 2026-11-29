from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from mm_infer.config import PromptViewConfig, SubQueryConfig
from mm_infer.main.lifecycle import MainRequestLifecycleManager
from mm_infer.protocol import (
    AdvanceBatchResultMessage,
    AbortResponseMessage,
    OpenRequestMessage,
    OpenRequestResponseMessage,
    PromptViewAck,
)
from mm_infer.vllm_bridge import lifecycle_hook
from mm_infer.vllm_bridge.lifecycle_hook import finish_from_vllm


class FakeLifecycleDomainClient:
    def __init__(self, *, accept_open: bool = True, abort_ok: bool = True) -> None:
        self.accept_open = accept_open
        self.abort_ok = abort_ok
        self.opened: list[OpenRequestMessage] = []
        self.aborted = []

    def open_request(
        self,
        request: OpenRequestMessage,
    ) -> OpenRequestResponseMessage:
        self.opened.append(request)
        descriptor = request.prompt_view
        assert descriptor is not None
        return OpenRequestResponseMessage(
            accepted=self.accept_open,
            request_id=request.request_id,
            domain_id=request.domain_id,
            error_code="" if self.accept_open else "PayloadMismatch",
            error_message="" if self.accept_open else "rejected",
            protocol_version=3,
            prompt_view_ack=(
                PromptViewAck(
                    request_id=request.request_id,
                    subquery_id=descriptor.subquery_id,
                    revision=descriptor.revision,
                    view_id=descriptor.view_id,
                    domain_prompt_hash=descriptor.domain_prompt_hash,
                    domain_token_count=descriptor.domain_token_count,
                )
                if self.accept_open
                else None
            ),
        )

    def abort_request(self, request):
        self.aborted.append(request)
        return AbortResponseMessage(
            ok=self.abort_ok,
            request_id=request.request_id,
            domain_id=request.domain_id,
        )

    def advance_batch(self, batch):
        self.aborted.extend(batch.entries)
        return AdvanceBatchResultMessage(
            protocol_version=batch.protocol_version,
            domain_id=batch.domain_id,
            batch_id=batch.batch_id,
            step_results=[],
            error_code="" if self.abort_ok else "DomainAbortFailed",
        )


class MainRequestLifecycleManagerTest(unittest.TestCase):
    def make_manager(
        self,
        client: FakeLifecycleDomainClient,
        *,
        subquery_config: SubQueryConfig | None = None,
    ) -> MainRequestLifecycleManager:
        return MainRequestLifecycleManager(
            domain_client=client,
            domain_id="domain-a",
            block_size=4,
            protocol_version=3,
            domain_context_limit=128,
            prompt_view_config=PromptViewConfig(
                enabled=True,
                policy="head_tail_v1",
                policy_version=1,
                head_tokens=16,
                generation_reserve_cap=32,
                safety_margin_tokens=4,
                omission_marker="[omitted]",
                overflow_behavior="strict_error",
            ),
            omission_marker_token_ids=(99,),
            subquery_config=subquery_config,
        )

    def test_open_from_engine_request_creates_session_and_event(self) -> None:
        client = FakeLifecycleDomainClient()
        manager = self.make_manager(client)
        request = SimpleNamespace(
            request_id="req-a",
            prompt_token_ids=[1, 2, 3],
            cache_salt="domain-namespace",
            sampling_params=SimpleNamespace(max_tokens=12),
        )

        event = manager.open_from_engine_request(
            request=request,
            model_name="domain-model",
            tokenizer_id="tok",
        )

        self.assertTrue(event.accepted)
        self.assertIsNotNone(manager.session_for("req-a"))
        self.assertEqual(client.opened[0].prompt_token_ids, [1, 2, 3])
        self.assertEqual(client.opened[0].cache_salt, "domain-namespace")
        session = manager.session_for("req-a")
        self.assertEqual(session.max_completion_tokens, 12)
        trace_record = event.prompt_view_trace_record
        self.assertIsNotNone(trace_record)
        assert trace_record is not None
        self.assertEqual(trace_record["event"], "prompt_view_built")
        self.assertEqual(trace_record["decision"], "collaborate")
        self.assertEqual(trace_record["source_token_count"], 3)
        self.assertEqual(trace_record["domain_token_count"], 3)
        self.assertNotIn("source_prompt_token_ids", trace_record)
        self.assertNotIn("domain_prompt_token_ids", trace_record)
        self.assertEqual(manager.drain_events(), [event])

    def test_subquery_window_does_not_cap_global_completion_budget(self) -> None:
        client = FakeLifecycleDomainClient()
        manager = self.make_manager(
            client,
            subquery_config=SubQueryConfig(
                enabled=True,
                window_tokens=16,
                min_recent_generated_tokens=4,
                rollover_margin_tokens=2,
                hard_next_token_guard=1,
                max_subqueries=16,
                rpc_retry_attempts=2,
            ),
        )
        event = manager.open_from_engine_request(
            request=SimpleNamespace(
                request_id="req-long",
                prompt_token_ids=[1, 2, 3],
                sampling_params=SimpleNamespace(max_tokens=96),
            ),
            model_name="domain-model",
            tokenizer_id="tok",
        )

        self.assertTrue(event.accepted)
        session = manager.session_for("req-long")
        assert session is not None
        self.assertEqual(session.max_completion_tokens, 96)
        self.assertEqual(session.domain_prompt_view.descriptor.output_reserve, 16)

    def test_hook_reuses_single_resolve_route_result_for_manager(self) -> None:
        route = SimpleNamespace(
            ok=True,
            route_type="domain_collaboration",
            endpoint="127.0.0.1:9101",
            error_code="",
            context_limit=8192,
            tokenizer_id="shared",
            capabilities=(
                "data_plane_v3",
                "prompt_view_v1",
                "independent_cache_progress_v1",
                "scheduler_target_fence_v1",
                "multi_token_commit_v1",
            ),
        )

        class FakeControlPlaneClient:
            def __init__(self) -> None:
                self.resolve_calls = 0

            def resolve_route(self, model_name: str):
                self.resolve_calls += 1
                return route

            def start_request(self, **kwargs):
                return {"accepted": True}

        class FakeManager:
            def open_from_engine_request(self, **kwargs):
                return SimpleNamespace(
                    request_id="req-a",
                    accepted=True,
                    error_code="",
                    prompt_view_trace_record={
                        "event": "prompt_view_built",
                        "view_id": "view-a",
                        "source_token_count": 2,
                    },
                )

        client = FakeControlPlaneClient()
        captured: dict[str, object] = {}

        def fake_manager_from_env(**kwargs):
            captured.update(kwargs)
            return FakeManager()

        request = SimpleNamespace(request_id="req-a", prompt_token_ids=[1, 2])
        env = {
            "MM_INFER_PHASE1_PROTOCOL_VERSION": "3",
            "MM_INFER_PHASE1_TOKENIZER_ID": "shared",
            "MM_INFER_CONTROL_PLANE_MODEL_NAME": "domain-model",
        }
        trace_writer = mock.Mock()
        with mock.patch.dict("os.environ", env, clear=False), mock.patch.object(
            lifecycle_hook,
            "_control_plane_client_from_env",
            return_value=client,
        ), mock.patch.object(
            lifecycle_hook,
            "_manager_from_env",
            side_effect=fake_manager_from_env,
        ), mock.patch.object(
            lifecycle_hook, "write_trace_event", trace_writer
        ), mock.patch.object(
            lifecycle_hook, "write_important_log"
        ):
            lifecycle_hook.open_from_vllm(
                request=request,
                vllm_config=SimpleNamespace(),
            )

        self.assertEqual(client.resolve_calls, 1)
        self.assertIs(captured["resolved_route"], route)
        trace_writer.assert_any_call(
            "prompt_view_built",
            request_id="req-a",
            view_id="view-a",
            source_token_count=2,
        )

    def test_protocol_v3_route_rejects_missing_capability(self) -> None:
        route = SimpleNamespace(
            context_limit=8192,
            tokenizer_id="shared",
            capabilities=("data_plane_v3",),
        )

        with self.assertRaisesRegex(RuntimeError, "missing capabilities"):
            lifecycle_hook._validate_phase2_route(
                route,
                protocol_version=3,
                tokenizer_id="shared",
            )

    def test_open_from_engine_request_rejects_missing_prompt_tokens(self) -> None:
        client = FakeLifecycleDomainClient()
        manager = self.make_manager(client)
        request = SimpleNamespace(request_id="req-a")

        event = manager.open_from_engine_request(
            request=request,
            model_name="domain-model",
            tokenizer_id="tok",
        )

        self.assertFalse(event.accepted)
        self.assertEqual(event.error_code, "PayloadMismatch")
        self.assertIsNone(manager.session_for("req-a"))

    def test_finish_request_removes_session_and_records_terminal_action(self) -> None:
        manager = self.make_manager(FakeLifecycleDomainClient())
        manager.open_from_engine_request(
            request=SimpleNamespace(request_id="req-a", prompt_token_ids=[1, 2, 3]),
            model_name="domain-model",
            tokenizer_id="tok",
        )

        event = manager.finish_request("req-a")

        self.assertTrue(event.accepted)
        self.assertIsNone(manager.session_for("req-a"))
        self.assertEqual(manager.terminal_action_for("req-a"), "finish")
        self.assertEqual(manager.drain_terminal_actions(), {"req-a": "finish"})

    def test_abort_request_removes_session_after_ack(self) -> None:
        client = FakeLifecycleDomainClient()
        manager = self.make_manager(client)
        manager.open_from_engine_request(
            request=SimpleNamespace(request_id="req-a", prompt_token_ids=[1, 2, 3]),
            model_name="domain-model",
            tokenizer_id="tok",
        )

        event = manager.abort_request(
            "req-a",
            error_code="DiffMissing",
            error_message="missing",
        )

        self.assertTrue(event.accepted)
        self.assertIsNone(manager.session_for("req-a"))
        self.assertTrue(client.aborted[0].finished)
        self.assertIn("DiffMissing", client.aborted[0].finish_reason)
        self.assertEqual(manager.terminal_action_for("req-a"), "abort")

    def test_open_rejection_does_not_store_session(self) -> None:
        manager = self.make_manager(FakeLifecycleDomainClient(accept_open=False))

        event = manager.open_from_engine_request(
            request=SimpleNamespace(request_id="req-a", prompt_token_ids=[1, 2, 3]),
            model_name="domain-model",
            tokenizer_id="tok",
        )

        self.assertFalse(event.accepted)
        self.assertEqual(event.error_code, "PayloadMismatch")
        self.assertIsNone(manager.session_for("req-a"))

    def test_finished_request_without_pending_token_sends_terminal_only(self) -> None:
        client = FakeLifecycleDomainClient()
        manager = self.make_manager(client)
        manager.open_from_engine_request(
            request=SimpleNamespace(request_id="req-a", prompt_token_ids=[1, 2, 3]),
            model_name="domain-model",
            tokenizer_id="tok",
        )
        terminal_order: list[str] = []
        session = manager.session_for("req-a")
        assert session is not None
        original_finish = session.finish_without_commit

        def finish_without_commit(*, finish_reason: str):
            terminal_order.append("finish")
            return original_finish(finish_reason=finish_reason)

        with mock.patch(
            "mm_infer.vllm_bridge.lifecycle_hook.current_main_request_lifecycle_manager",
            return_value=manager,
        ), mock.patch(
            "mm_infer.vllm_bridge.lifecycle_hook._control_plane_client_from_env",
            return_value=None,
        ), mock.patch(
            "mm_infer.vllm_bridge.dispatch_hook.take_terminal_commit",
            return_value=None,
        ), mock.patch(
            "mm_infer.vllm_bridge.dispatch_hook.take_precommitted_terminal",
            return_value=None,
        ), mock.patch(
            "mm_infer.vllm_bridge.dispatch_hook.wait_for_pending_dispatch",
            side_effect=lambda _request_id: terminal_order.append("wait"),
        ), mock.patch(
            "mm_infer.vllm_bridge.dispatch_hook.cleanup_coordinated_request"
        ), mock.patch(
            "mm_infer.main.async_diff.cleanup_async_request"
        ), mock.patch.object(
            session,
            "finish_without_commit",
            side_effect=finish_without_commit,
        ):
            finish_from_vllm(
                engine_core_outputs=SimpleNamespace(
                    finished_requests={"req-a"},
                    outputs=[],
                )
            )

        self.assertIsNone(manager.session_for("req-a"))
        self.assertEqual(manager.terminal_action_for("req-a"), "finish")
        self.assertEqual(len(client.aborted), 1)
        self.assertTrue(client.aborted[0].finished)
        self.assertEqual(client.aborted[0].committed_token_ids, [])
        self.assertEqual(terminal_order, ["wait", "finish"])


if __name__ == "__main__":
    unittest.main()
