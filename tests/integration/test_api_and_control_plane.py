from __future__ import annotations

import json
import tempfile
import unittest

from mm_infer.grpc.generated import control_plane_pb2 as cpb

from mm_infer.api.collaboration_compare import (
    build_compare_response,
    prepare_compare_request,
    wait_for_compare_evidence,
)
from mm_infer.api.models import build_models_response, build_runtime_response
from mm_infer.api.proxy import (
    ModelProxyError,
    resolve_openai_model_request,
    restore_openai_response_model,
)
from mm_infer.api.tool_repair import (
    extract_openai_tool_calls,
    repair_raw_tool_calls_in_chat_response,
)
from mm_infer.config import load_config, select_domain
from mm_infer.control_plane import (
    build_registry_from_config,
    DomainRecord,
    DomainRegistry,
    registry_to_snapshot,
    ControlPlaneServicer,
)


class ApiAndControlPlaneIntegrationTest(unittest.TestCase):
    def test_registry_models_and_proxy_use_model_alias(self) -> None:
        snapshot = {
            "generic_model_alias": "qwen3.5-main-4b",
            "records": [
                {
                    "service_id": "domain-a",
                    "model_name": "qwen3.5-domain-2b",
                    "endpoint": "127.0.0.1:9101",
                    "model_path": "models/Qwen3.5-2B",
                    "status": "healthy",
                }
            ],
        }
        models = build_models_response(snapshot)
        self.assertEqual(
            [item["id"] for item in models["data"]],
            ["qwen3.5-main-4b", "qwen3.5-domain-2b"],
        )
        rewritten, headers = resolve_openai_model_request(
            payload={"model": "qwen3.5-domain-2b", "prompt": "hello"},
            snapshot=snapshot,
        )
        self.assertEqual(rewritten["model"], "qwen3.5-domain-2b")
        self.assertEqual(headers["X-MM-Infer-Route-Type"], "domain_collaboration")
        with self.assertRaises(ModelProxyError):
            resolve_openai_model_request(
                payload={"model": "missing", "prompt": "hello"},
                snapshot=snapshot,
            )
    def test_registry_models_expose_the_configured_domain(self) -> None:
        config = load_config("tests/fixtures/configs/local.yaml")
        active = select_domain(config, active_domain="gas")
        registry = build_registry_from_config(config, active_service_id=active.service_id)
        snapshot = registry_to_snapshot(registry)

        self.assertEqual(
            [
                (record["model_name"], record["routable"])
                for record in snapshot["records"]
            ],
            [
                ("qwen3-8b-domain-gas", True),
            ],
        )
        self.assertEqual(
            [item["id"] for item in build_models_response(snapshot)["data"]],
            ["qwen3-30b-a3b-instruct-main", "qwen3-8b-domain-gas"],
        )
    def test_control_plane_register_model_round_trip_preserves_route_fields(self) -> None:
        registry = DomainRegistry(generic_model_alias="qwen3.6-35b-main")
        servicer = ControlPlaneServicer(registry=registry)
        result = servicer.RegisterDomain(
            cpb.RegisterDomainRequest(
                protocol_version=3,
                service_id="domain-grease-registered",
                model_name="qwen3-8b-domain-grease",
                endpoint="127.0.0.1:9102",
                health_service="127.0.0.1:9102",
                model_path="models/domain_specific_grease",
                model_version="grease domain model",
                context_limit=8192,
                tokenizer_id="qwen3-8b-shared-tokenizer",
                capabilities=[
                    "sparse_logits_diff",
                    "token_commit",
                    "data_plane_v3",
                    "prompt_view_v1",
                    "independent_cache_progress_v1",
                    "scheduler_target_fence_v1",
                    "multi_token_commit_v1",
                ],
                model_type="domain",
                architecture="grease",
                main_model="qwen3.6-35b-main",
                diff_base_model="qwen3-8b-base",
                domain_model="qwen3-8b-domain-grease",
                route_state="inactive",
                route_block_reason="domain_not_active",
            ),
            None,
        )
        self.assertTrue(result.accepted)
        snapshot = servicer.RegistrySnapshot(cpb.RegistrySnapshotRequest(), None)
        self.assertEqual(len(snapshot.records), 1)
        record = snapshot.records[0]
        self.assertEqual(record.main_model, "qwen3.6-35b-main")
        self.assertEqual(record.diff_base_model, "qwen3-8b-base")
        self.assertEqual(record.domain_model, "qwen3-8b-domain-grease")
        self.assertFalse(record.routable)
        self.assertEqual(record.route_block_reason, "domain_not_active")
        route = servicer.ResolveRoute(
            cpb.ResolveRouteRequest(model_name="qwen3-8b-domain-grease"),
            None,
        )
        self.assertFalse(route.ok)
        self.assertEqual(route.error_code, "DomainNotActive")
        self.assertFalse(route.routable)
        self.assertEqual(route.route_block_reason, "domain_not_active")

    def test_resolve_route_returns_context_tokenizer_and_capabilities(self) -> None:
        config = load_config("tests/fixtures/configs/local.yaml")
        registry = build_registry_from_config(config)
        servicer = ControlPlaneServicer(
            registry=registry,
            expected_protocol_version=3,
        )

        route = servicer.ResolveRoute(
            cpb.ResolveRouteRequest(model_name="qwen3-8b-domain-gas"),
            None,
        )

        self.assertTrue(route.ok)
        self.assertEqual(route.context_limit, 8192)
        self.assertEqual(route.tokenizer_id, "qwen3-8b-shared-tokenizer")
        self.assertIn("data_plane_v3", route.capabilities)
        self.assertIn("scheduler_target_fence_v1", route.capabilities)

    def test_remote_route_returns_explicit_context_and_tokenizer(self) -> None:
        config = load_config("tests/fixtures/configs/remote.example.yaml")
        registry = build_registry_from_config(config)

        route = registry.resolve_route("qwen3-8b-domain-gas")

        self.assertTrue(route.ok)
        self.assertEqual(route.context_limit, 8192)
        self.assertEqual(route.tokenizer_id, "qwen3-8b-shared-tokenizer")
        self.assertEqual(
            set(route.capabilities),
            {
                "sparse_logits_diff",
                "token_commit",
                "data_plane_v3",
                "prompt_view_v1",
                "independent_cache_progress_v1",
                "scheduler_target_fence_v1",
                "multi_token_commit_v1",
                "speculative_fusion_v1",
                "subquery_rollover_v1",
            },
        )

    def test_protocol_v3_registration_requires_capabilities(self) -> None:
        registry = DomainRegistry(generic_model_alias="main")
        servicer = ControlPlaneServicer(
            registry=registry,
            expected_protocol_version=3,
        )

        result = servicer.RegisterDomain(
            cpb.RegisterDomainRequest(
                protocol_version=3,
                service_id="domain-a",
                model_name="domain-model",
                endpoint="127.0.0.1:9101",
                health_service="127.0.0.1:9101",
                model_path="models/domain",
                context_limit=8192,
                tokenizer_id="shared",
                capabilities=["data_plane_v3"],
            ),
            None,
        )

        self.assertFalse(result.accepted)
        self.assertEqual(result.error_code, "MissingProtocolV3Capability")

    def test_runtime_registration_conflict_is_rejected(self) -> None:
        config = load_config("tests/fixtures/configs/local.yaml")
        registry = build_registry_from_config(config)
        servicer = ControlPlaneServicer(
            registry=registry,
            expected_protocol_version=3,
        )
        domain = select_domain(config, active_domain="gas")

        result = servicer.RegisterDomain(
            cpb.RegisterDomainRequest(
                protocol_version=3,
                service_id=domain.service_id,
                model_name=domain.model_name,
                endpoint=domain.endpoint,
                health_service=domain.health_service,
                model_path=str(domain.domain_model_path),
                context_limit=4096,
                tokenizer_id=domain.tokenizer_id,
                capabilities=list(domain.capabilities),
                main_model=domain.main_model,
                diff_base_model=domain.diff_base_model,
                domain_model=domain.domain_model,
            ),
            None,
        )

        self.assertFalse(result.accepted)
        self.assertEqual(result.error_code, "RegistrationDeclarationMismatch")
        self.assertIn("context_limit", result.error_message)
    def test_proxy_restores_original_domain_model_in_response(self) -> None:
        body = b'{"id":"cmpl-a","model":"qwen3.5-main-4b","choices":[]}'
        restored = restore_openai_response_model(
            body=body,
            content_type="application/json",
            original_model="qwen3.5-domain-2b",
            rewritten_model="qwen3.5-main-4b",
        )
        self.assertIn(b'"model":"qwen3.5-domain-2b"', restored)
    def test_tool_repair_extracts_malformed_qwen_tool_call(self) -> None:
        tool_calls, content = extract_openai_tool_calls(
            '<tool_call>\n{"name": "lookup_drilling_material_metric", '
            '"arguments": {"material": "PDC", "metric": "thermal_stability"}\n'
            "</ws>\n</answer>",
            tools=[
                {
                    "type": "function",
                    "function": {"name": "lookup_drilling_material_metric"},
                }
            ],
        )
        self.assertEqual(content, "")
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(
            tool_calls[0]["function"]["name"],
            "lookup_drilling_material_metric",
        )
        args = json.loads(tool_calls[0]["function"]["arguments"])
        self.assertEqual(args["material"], "PDC")
        self.assertEqual(args["metric"], "thermal_stability")
    def test_tool_repair_rewrites_chat_completion_response(self) -> None:
        body = json.dumps(
            {
                "id": "chatcmpl-a",
                "model": "qwen3-8b-base",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": (
                                '<tool_call>\n{"name": "lookup_drilling_material_metric", '
                                '"arguments": {"material": "PDC", "metric": "thermal_stability"}\n'
                                "</ws>\n</answer>"
                            ),
                            "tool_calls": [],
                        },
                    }
                ],
            }
        ).encode()
        repaired = repair_raw_tool_calls_in_chat_response(
            body=body,
            content_type="application/json",
            request_payload={
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "lookup_drilling_material_metric"},
                    }
                ]
            },
        )
        payload = json.loads(repaired)
        message = payload["choices"][0]["message"]
        self.assertIsNone(message["content"])
        self.assertEqual(payload["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(
            message["tool_calls"][0]["function"]["name"],
            "lookup_drilling_material_metric",
        )
    def test_tool_repair_rejects_garbage_after_balanced_json(self) -> None:
        content = (
            '<tool_call>\n'
            '{"name": "lookup_drilling_material_metric", '
            '"arguments": {"material": "PDC","metric": "thermal_stability","source":"local-test-assistant",'
            '"value":"\u91cd\u70b9\u5173\u6ce8\u91d1\u521a\u77f3\u5c42\u70ed\u635f\u4f24\u3001\u94b4\u50ac\u5316\u77f3\u58a8\u5316\u98ce\u9669\u3001\u70ed\u5faa\u73af\u540e\u754c\u9762\u9000\u5316\u3002",'
            '"engineering_use":"\u7528\u4e8e\u7b5b\u9009\u9ad8\u6e29\u4e95\u6bb5\u4e0b\u4e0d\u6613\u574d\u5854\u3001\u78e8\u635f\u52a0\u901f\u8f83\u6162\u7684\u5207\u524a\u9f7f\u6750\u6599\u3002",'
            '"recommended_tests":["\u70ed\u91cd/\u5dee\u70ed\u5206\u6790","\u9ad8\u6e29\u78e8\u8017","\u70ed\u51b2\u51fb\u5faa\u73af","\u754c\u9762\u7ed3\u5408\u5f3a\u5ea6\u590d\u6d4b"]}}\n'
            "\U0001f44d"
        )
        tool_calls, remaining = extract_openai_tool_calls(
            content,
            tools=[
                {
                    "type": "function",
                    "function": {"name": "lookup_drilling_material_metric"},
                }
            ],
        )
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(
            tool_calls[0]["function"]["name"],
            "lookup_drilling_material_metric",
        )
        args = json.loads(tool_calls[0]["function"]["arguments"])
        self.assertEqual(args["material"], "PDC")
        self.assertEqual(args["metric"], "thermal_stability")
        self.assertEqual(len(args["recommended_tests"]), 4)
        self.assertEqual(remaining, "")
    def test_runtime_response_documents_public_and_internal_interfaces(self) -> None:
        runtime = build_runtime_response(
            {
                "generic_model_alias": "qwen3.5-main-4b",
                "records": [
                    {
                        "service_id": "domain-a",
                        "model_name": "qwen3.5-domain-2b",
                        "endpoint": "127.0.0.1:9101",
                        "model_path": "models/Qwen3.5-2B",
                        "status": "healthy",
                    }
                ],
            },
            public_base_url="http://127.0.0.1:8100",
            vllm_backend_url="http://127.0.0.1:8102",
            control_plane_target="127.0.0.1:19090",
        )
        self.assertEqual(runtime["public_base_url"], "http://127.0.0.1:8100")
        self.assertEqual(runtime["models"]["main"], "qwen3.5-main-4b")
        self.assertEqual(
            runtime["models"]["active_domains"][0]["model_name"],
            "qwen3.5-domain-2b",
        )
        self.assertIn("POST /v1/chat/completions", runtime["api"]["openai_compatible"])
        self.assertIn(
            "POST /mm-infer/v1/chat/collaboration-compare",
            runtime["api"]["openai_compatible"],
        )
        self.assertIn("POST /mm-infer/v1/models/register", runtime["api"]["control"])
        self.assertNotIn("POST /mm-infer/v1/domains/switch", runtime["api"]["control"])
        self.assertIn("POST /detokenize", runtime["api"]["internal_vllm_native"])
        self.assertIn(
            "POST /v1/responses",
            runtime["api"]["internal_vllm_native"],
        )
    def test_prepare_compare_request_forces_domain_and_deterministic_generation(self) -> None:
        request = prepare_compare_request(
            payload={
                "model": "qwen3.5-domain-2b",
                "messages": [{"role": "user", "content": "hello"}],
            },
            snapshot={
                "generic_model_alias": "qwen3.5-main-4b",
                "records": [
                    {
                        "service_id": "domain-a",
                        "model_name": "qwen3.5-domain-2b",
                        "endpoint": "127.0.0.1:9101",
                        "status": "healthy",
                    }
                ],
            },
        )
        self.assertEqual(request.original_model, "qwen3.5-domain-2b")
        self.assertEqual(request.payload["model"], "qwen3.5-main-4b")
        self.assertEqual(request.payload["temperature"], 0)
        self.assertFalse(request.payload["stream"])
        self.assertEqual(request.payload["chat_template_kwargs"]["enable_thinking"], False)
        self.assertNotIn("thinking_token_budget", request.payload)
        self.assertTrue(request.base_request_id.startswith("mmcmp-"))
        self.assertEqual(request.trace_request_id, f"chatcmpl-{request.base_request_id}")
        self.assertEqual(request.route_headers["X-MM-Infer-Compare"], "1")
    def test_prepare_compare_request_rejects_main_model(self) -> None:
        with self.assertRaises(ModelProxyError) as raised:
            prepare_compare_request(
                payload={
                    "model": "qwen3.5-main-4b",
                    "messages": [{"role": "user", "content": "hello"}],
                },
                snapshot={"generic_model_alias": "qwen3.5-main-4b", "records": []},
            )
        self.assertEqual(raised.exception.code, "InvalidCompareModel")
    def test_prepare_compare_request_rejects_large_max_tokens(self) -> None:
        with self.assertRaises(ModelProxyError) as raised:
            prepare_compare_request(
                payload={
                    "model": "qwen3.5-domain-2b",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 3000,
                },
                snapshot={
                    "generic_model_alias": "qwen3.5-main-4b",
                    "records": [
                        {
                            "service_id": "domain-a",
                            "model_name": "qwen3.5-domain-2b",
                            "endpoint": "127.0.0.1:9101",
                            "status": "healthy",
                        }
                    ],
                },
            )
        self.assertEqual(raised.exception.code, "UnsupportedCompareParameter")
    def test_compare_evidence_requires_full_collaboration_chain(self) -> None:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8") as trace_file:
            request_id = "chatcmpl-mmcmp-test"
            internal_request_id = "chatcmpl-mmcmp-test-12345678"
            for event in [
                {
                    "event": "lifecycle_open",
                    "request_id": internal_request_id,
                    "accepted": True,
                },
                {
                    "event": "dispatch_lifecycle_sessions_async",
                    "request_ids": [internal_request_id],
                },
                {
                    "event": "main_fusion_applied",
                    "request_id": internal_request_id,
                    "token_ids": [10],
                    "deltas": [1.0],
                },
                {
                    "event": "main_fusion_compare",
                    "request_id": internal_request_id,
                    "step_id": 1,
                    "main_top_token_id": 10,
                    "main_top_logit": 2.0,
                    "fused_top_token_id": 11,
                    "fused_top_logit": 3.0,
                    "changed_top_token": True,
                    "sparse_token_ids": [11],
                    "deltas": [1.0],
                },
                {
                    "event": "commit_events",
                    "committed_request_ids": [internal_request_id],
                    "token_ids_by_request": {internal_request_id: [11]},
                },
            ]:
                trace_file.write(json.dumps(event) + "\n")
            trace_file.flush()
            evidence = wait_for_compare_evidence(
                trace_path=trace_file.name,
                request_id=request_id,
                timeout_s=0,
            )
        self.assertEqual(evidence.main_token_ids, [10])
        self.assertEqual(evidence.collaborative_token_ids, [11])
        self.assertEqual(evidence.request_id, internal_request_id)
    def test_build_compare_response_returns_fusion_process_trace(self) -> None:
        compare_request = prepare_compare_request(
            payload={
                "model": "qwen3.5-domain-2b",
                "messages": [{"role": "user", "content": "hello"}],
            },
            snapshot={
                "generic_model_alias": "qwen3.5-main-4b",
                "records": [
                    {
                        "service_id": "domain-a",
                        "model_name": "qwen3.5-domain-2b",
                        "endpoint": "127.0.0.1:9101",
                        "status": "healthy",
                    }
                ],
            },
        )
        with tempfile.NamedTemporaryFile("w", encoding="utf-8") as trace_file:
            request_id = compare_request.trace_request_id
            for event in [
                {"event": "lifecycle_open", "request_id": request_id, "accepted": True},
                {"event": "dispatch_lifecycle_sessions", "request_ids": [request_id]},
                {"event": "main_fusion_applied", "request_id": request_id},
                {
                    "event": "main_fusion_compare",
                    "request_id": request_id,
                    "main_top_token_id": 1,
                    "fused_top_token_id": 2,
                },
                {
                    "event": "commit_events",
                    "committed_request_ids": [request_id],
                    "token_ids_by_request": {request_id: [2]},
                },
            ]:
                trace_file.write(json.dumps(event) + "\n")
            trace_file.flush()
            evidence = wait_for_compare_evidence(
                trace_path=trace_file.name,
                request_id=request_id,
                timeout_s=0,
            )
        response = build_compare_response(
            backend_payload={
                "id": "chatcmpl-backend",
                "choices": [{"message": {"content": "collab"}}],
                "usage": {"total_tokens": 3},
            },
            compare_request=compare_request,
            evidence=evidence,
            main_content="main",
        )
        self.assertTrue(response["collaboration"]["triggered"])
        self.assertNotIn("main", response["outputs"])
        self.assertEqual(response["outputs"]["main_shadow"]["detokenized_trace"], "main")
        self.assertEqual(
            response["outputs"]["main_shadow"]["mode"],
            "pre_fusion_argmax_on_collaborative_context",
        )
        self.assertEqual(
            response["outputs"]["main_shadow"]["context_mode"],
            "collaborative_context",
        )
        self.assertEqual(response["outputs"]["collaborative"]["content"], "collab")
        self.assertFalse(response["semantics"]["main_shadow_is_independent_output"])
        self.assertEqual(response["comparison"]["first_diff_index"], 0)
    def test_registry_active_domain_can_be_reduced_to_one(self) -> None:
        registry = DomainRegistry(generic_model_alias="qwen3.5-main-4b")
        registry.upsert(
            DomainRecord(
                service_id="domain-a",
                model_name="qwen3.5-domain-2b",
                model_path="models/Qwen3.5-2B",
                endpoint="127.0.0.1:9101",
                health_service="127.0.0.1:9101",
            )
        )
        registry.upsert(
            DomainRecord(
                service_id="domain-b",
                model_name="qwen3.5-domain-0.8b",
                model_path="models/Qwen3.5-0.8B",
                endpoint="127.0.0.1:9101",
                health_service="127.0.0.1:9101",
            )
        )
        registry.keep_only({"domain-b"})
        self.assertEqual([record.service_id for record in registry.records()], ["domain-b"])
        self.assertTrue(registry.resolve_route("qwen3.5-domain-0.8b").ok)
        self.assertFalse(registry.resolve_route("qwen3.5-domain-2b").ok)


if __name__ == "__main__":
    unittest.main()
