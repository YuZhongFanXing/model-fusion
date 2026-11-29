from __future__ import annotations

import argparse
import json
import sys

from mm_infer.execution.native import describe, native_environment

from .common import configured_environment, emit_shell_value, load_selected_domain


def build_plan(config: object, domain: object) -> dict[str, object]:
    local = config.vllm.local_domain
    return {
        "status": "validated",
        "native": describe(config, domain.key),
        "config_path": str(config.source_path),
        "environment": configured_environment(config),
        "active_domain": {
            "key": domain.key,
            "mode": domain.mode,
            "service_id": domain.service_id,
            "model_id": domain.model_name,
            "endpoint": domain.endpoint,
        },
        "services": {
            "gateway": {
                "host": config.public_api.bind.host,
                "port": config.public_api.bind.port,
            },
            "control_plane": {
                "host": config.internal_services.control_plane.bind.host,
                "port": config.internal_services.control_plane.bind.port,
            },
            "main": {
                "host": config.internal_services.main_backend.bind.host,
                "port": config.internal_services.main_backend.bind.port,
            },
        },
        "models": {
            "main": {
                "id": config.main.model_name,
                "path": str(config.main.model_path),
                "served_names": list(config.main.served_model_names),
            },
            "domain_base": {
                "id": domain.diff_base_model,
                "path": str(domain.base_model_path),
            },
            "domain": {
                "id": domain.model_name,
                "version": domain.model_version,
                "path": str(domain.domain_model_path),
            },
        },
        "vllm": {
            "main": _engine_plan(config.vllm.main),
            "local_domain": (
                {
                    "runner": local.runner,
                    "generated_tokens": local.generated_tokens,
                    "base": _engine_plan(local.base),
                    "model": _engine_plan(local.model),
                }
                if local is not None
                else None
            ),
        },
        "runtime_policy": _policy_plan(config.policy),
        "prompt_view": {
            "enabled": config.prompt_view.enabled,
            "policy": config.prompt_view.policy,
            "policy_version": config.prompt_view.policy_version,
            "head_tokens": config.prompt_view.head_tokens,
            "generation_reserve_cap": config.prompt_view.generation_reserve_cap,
            "safety_margin_tokens": config.prompt_view.safety_margin_tokens,
            "overflow_behavior": config.prompt_view.overflow_behavior,
        },
        "subquery": {
            "enabled": config.subquery.enabled,
            "window_tokens": config.subquery.window_tokens,
            "min_recent_generated_tokens": (
                config.subquery.min_recent_generated_tokens
            ),
            "rollover_margin_tokens": config.subquery.rollover_margin_tokens,
            "hard_next_token_guard": config.subquery.hard_next_token_guard,
            "max_subqueries": config.subquery.max_subqueries,
            "rpc_retry_attempts": config.subquery.rpc_retry_attempts,
        },
        "collaboration": {
            "protocol_version": config.policy.protocol_version,
            "acceleration_mode": config.runtime.acceleration_mode,
            "fusion_weight": config.runtime.fusion_weight,
            "tfs_z": config.runtime.tfs_z,
            "diff_timeout_ms": config.runtime.diff_timeout_ms,
            "domain_rpc_timeout_ms": config.runtime.domain_rpc_timeout_ms,
        },
    }


def shell_values(config: object, domain: object) -> dict[str, object]:
    local = config.vllm.local_domain
    environment = configured_environment(config)
    return {
        "ACCELERATION_MODE": config.runtime.acceleration_mode,
        "RUNTIME_DIR": config.deployment.runtime_dir,
        "TRACE_DIR": config.deployment.trace_dir,
        "STARTUP_TIMEOUT_S": config.deployment.startup_timeout_s,
        **environment,
        **native_environment(config, domain.key),
        "PUBLIC_HOST": config.public_api.bind.host,
        "PUBLIC_PORT": config.public_api.bind.port,
        "PUBLIC_BASE_URL": config.public_api.public_base_url.rstrip("/"),
        "CONTROL_HOST": config.internal_services.control_plane.bind.host,
        "CONTROL_PORT": config.internal_services.control_plane.bind.port,
        "MAIN_HOST": config.internal_services.main_backend.bind.host,
        "MAIN_PORT": config.internal_services.main_backend.bind.port,
        "PROXY_TIMEOUT_S": config.public_api.proxy_timeout_s,
        "MAIN_CUDA": config.vllm.main.cuda_visible_devices,
        "MAIN_GPU_MEMORY_UTILIZATION": config.vllm.main.gpu_memory_utilization,
        "DOMAIN_KEY": domain.key,
        "DOMAIN_MODEL_NAME": domain.model_name,
        "DOMAIN_SERVICE_ID": domain.service_id,
        "DOMAIN_ENDPOINT": domain.endpoint,
        "DOMAIN_PORT": domain.endpoint.rsplit(":", 1)[1],
        "DOMAIN_MODE": domain.mode,
        "DOMAIN_RUNNER": local.runner if local is not None else "",
        "DOMAIN_BASE_CUDA": local.base.cuda_visible_devices if local else "",
        "DOMAIN_CUDA": local.model.cuda_visible_devices if local else "",
        "DOMAIN_BASE_GPU_MEMORY_UTILIZATION": (
            local.base.gpu_memory_utilization if local else 0
        ),
        "DOMAIN_GPU_MEMORY_UTILIZATION": (
            local.model.gpu_memory_utilization if local else 0
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate config and emit the resolved stack launch plan."
    )
    parser.add_argument("--config", default=None)
    parser.add_argument("--format", choices=("shell", "json"), default="shell")
    args = parser.parse_args()
    config, domain = load_selected_domain(args.config)
    if args.format == "json":
        print(json.dumps(build_plan(config, domain), ensure_ascii=True, indent=2))
        return 0
    for key, value in shell_values(config, domain).items():
        if key.startswith("MM_INFER_") or key == 'CUDA_VISIBLE_DEVICES':
            sys.stdout.write("export ")
        emit_shell_value(key, value, sys.stdout)
    return 0


def _engine_plan(engine: object) -> dict[str, object]:
    result = {
        "cuda_visible_devices": engine.cuda_visible_devices,
        "tensor_parallel_size": engine.tensor_parallel_size,
        "gpu_memory_utilization": engine.gpu_memory_utilization,
        "max_model_len": engine.max_model_len,
        "max_num_seqs": engine.max_num_seqs,
        "enable_prefix_caching": engine.enable_prefix_caching,
    }
    for name in (
        "max_num_batched_tokens",
        "async_scheduling",
        "pipeline_parallel_size",
        "language_model_only",
        "generation_config",
        "enforce_eager",
        "max_logprobs",
    ):
        value = getattr(engine, name, None)
        if value is not None:
            result[name] = value
    speculative = getattr(engine, "speculative", None)
    if speculative is not None:
        result["speculative"] = {
            "enabled": speculative.enabled,
            "method": speculative.method,
            "num_speculative_tokens": speculative.num_speculative_tokens,
            "prompt_lookup_min": speculative.prompt_lookup_min,
            "prompt_lookup_max": speculative.prompt_lookup_max,
        }
    return result


def _policy_plan(policy: object) -> dict[str, object]:
    return {
        "protocol_version": policy.protocol_version,
        "vllm": {
            "use_v1": policy.vllm.use_v1,
        },
        "routing": {
            "prefix_cache_from_scheduler": (
                policy.routing.prefix_cache_from_scheduler
            ),
            "skip_domain_route_prefix_check": (
                policy.routing.skip_domain_route_prefix_check
            ),
        },
        "prefill_alignment": {
            "mode": policy.prefill_alignment.mode,
            "timeout_ms": policy.prefill_alignment.timeout_ms,
            "progress_report_interval_tokens": (
                policy.prefill_alignment.progress_report_interval_tokens
            ),
        },
        "tokenizer_guardrails": {
            name: getattr(policy.tokenizer_guardrails, name)
            for name in (
                "require_same_tokenizer_json",
                "require_same_vocab_json",
                "require_same_merges_txt",
                "require_same_chat_template",
                "require_same_vocab_size",
                "fail_on_warning",
            )
        },
        "token_filter": {
            "exclude_special_tokens": policy.token_filter.exclude_special_tokens,
            "exclude_control_tokens": policy.token_filter.exclude_control_tokens,
            "control_token_ids": list(policy.token_filter.control_token_ids),
        },
    }


if __name__ == "__main__":
    raise SystemExit(main())
