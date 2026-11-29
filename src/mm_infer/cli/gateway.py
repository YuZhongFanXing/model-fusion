from __future__ import annotations

import argparse
import uvicorn

from mm_infer.api import create_app
from mm_infer.api.gateway import GatewaySettings
from mm_infer.config import load_config

from .common import configured_path, load_selected_domain


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Main HTTP Gateway for inference and model discovery APIs."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to the inference configuration YAML.",
    )
    parser.add_argument("--host", default="", help="HTTP bind host.")
    parser.add_argument("--port", type=int, default=0, help="HTTP bind port.")
    parser.add_argument(
        "--public-base-url",
        default="",
        help="Public Gateway base URL reported by /mm-infer/v1/runtime.",
    )
    parser.add_argument(
        "--control-plane-target",
        default="",
        help="ControlPlane gRPC target.",
    )
    parser.add_argument(
        "--vllm-backend-url",
        default="",
        help="Backend vLLM OpenAI server URL.",
    )
    parser.add_argument(
        "--main-trace-path",
        default="var/trace/main-trace.jsonl",
        help="Main JSONL trace path used by collaboration compare.",
    )
    parser.add_argument(
        "--grpc-timeout-s",
        type=float,
        default=0.0,
        help="ControlPlane gRPC request timeout.",
    )
    parser.add_argument(
        "--vllm-health-timeout-s",
        type=float,
        default=0.0,
        help="vLLM /health request timeout.",
    )
    parser.add_argument(
        "--proxy-timeout-s",
        type=float,
        default=0.0,
        help="Backend OpenAI request proxy timeout.",
    )
    parser.add_argument(
        "--compare-trace-timeout-s",
        type=float,
        default=0.0,
        help="Seconds to wait for collaboration compare trace evidence.",
    )
    parser.add_argument(
        "--disable-mm-infer-extra-body",
        action="store_true",
        help="Reject mm_infer debug/assessment extension fields in OpenAI bodies.",
    )
    parser.add_argument(
        "--hide-debug-api",
        action="store_true",
        help="Do not expose /mm-infer debug APIs.",
    )
    parser.add_argument(
        "--enable-tool-call-repair",
        action="store_true",
        help="Enable legacy non-streaming tool call repair compatibility mode.",
    )
    return parser


def visualization_config(config) -> dict:
    import hashlib
    import json
    from dataclasses import asdict

    local = config.vllm.local_domain
    result = dict(
        main_context_limit=config.vllm.main.max_model_len,
        max_num_seqs=config.vllm.main.max_num_seqs,
        async_scheduling=config.vllm.main.async_scheduling,
        prompt_view=asdict(config.prompt_view), subquery=asdict(config.subquery),
        speculative=asdict(config.vllm.main.speculative),
        prefix_cache=dict(main=config.vllm.main.enable_prefix_caching,
            base=local.base.enable_prefix_caching if local else None,
            domain=local.model.enable_prefix_caching if local else None),
        domain_context_limit=local.model.max_model_len if local else None,
    )
    # Publish capacity/policy only, without configured text or file locations.
    result["prompt_view"].pop("omission_marker", None)
    result["config_digest"] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result


def main() -> int:
    args = build_parser().parse_args()
    config, domain = load_selected_domain(args.config)
    host = args.host or config.public_api.bind.host
    port = args.port if args.port > 0 else config.public_api.bind.port
    public_base_url = args.public_base_url or config.public_api.public_base_url
    control_plane_target = args.control_plane_target or (
        f"{config.internal_services.control_plane.bind.host}:"
        f"{config.internal_services.control_plane.bind.port}"
    )
    vllm_backend_url = args.vllm_backend_url or (
        f"http://{config.internal_services.main_backend.bind.host}:"
        f"{config.internal_services.main_backend.bind.port}"
    )
    app = create_app(
        GatewaySettings(
            public_base_url=public_base_url,
            control_plane_target=control_plane_target,
            vllm_backend_url=vllm_backend_url,
            main_trace_path=args.main_trace_path,
            grpc_timeout_s=(
                args.grpc_timeout_s
                if args.grpc_timeout_s > 0
                else config.public_api.grpc_timeout_s
            ),
            vllm_health_timeout_s=(
                args.vllm_health_timeout_s
                if args.vllm_health_timeout_s > 0
                else config.public_api.vllm_health_timeout_s
            ),
            proxy_timeout_s=(
                args.proxy_timeout_s
                if args.proxy_timeout_s > 0
                else config.public_api.proxy_timeout_s
            ),
            compare_trace_timeout_s=(
                args.compare_trace_timeout_s
                if args.compare_trace_timeout_s > 0
                else config.public_api.compare_trace_timeout_s
            ),
            enable_mm_infer_extra_body=(
                config.public_api.enable_mm_infer_extra_body
                and not args.disable_mm_infer_extra_body
            ),
            expose_debug_api=(
                config.public_api.expose_debug_api and not args.hide_debug_api
            ),
            enable_tool_call_repair=(
                config.public_api.enable_tool_call_repair
                or args.enable_tool_call_repair
            ),
            domain_generation_reserve_cap=config.prompt_view.generation_reserve_cap,
            domain_subquery_enabled=config.subquery.enabled,
            observability_config=visualization_config(config),
            fusion_model=config.public_api.fusion_model,
            fusion_backend_model=domain.model_name,
            greedy_only=config.public_api.greedy_only,
            max_active_requests=config.public_api.max_active_requests,
            max_completion_tokens=((config.subquery.window_tokens * config.subquery.max_subqueries
                                    if config.subquery.enabled else config.prompt_view.generation_reserve_cap)
                                   if config.native else 0),
            api_key_env=config.public_api.api_key_env,
        )
    )
    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
