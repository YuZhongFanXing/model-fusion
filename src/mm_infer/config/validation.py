"""Cross-field and engine constraints; no YAML parsing or model loading."""
from __future__ import annotations

import math

from .schema import (
    InferenceConfig,
    PromptViewConfig,
    RuntimePolicyConfig,
    VllmEngineConfig,
)
from mm_infer.protocol.phase2_contract import SPECULATIVE_FUSION_CAPABILITY

_PREFILL_ALIGNMENT_MODES = {"target_fence"}


def _validate_supported_policy(policy: RuntimePolicyConfig) -> None:
    unsupported: list[str] = []
    if policy.protocol_version != 3:
        unsupported.append("protocol_version must be 3")
    if not policy.vllm.use_v1:
        unsupported.append("vllm.use_v1 must be true")
    alignment = policy.prefill_alignment
    if alignment.mode not in _PREFILL_ALIGNMENT_MODES:
        unsupported.append(
            "prefill_alignment.mode must be target_fence"
        )
    if alignment.timeout_ms <= 0:
        unsupported.append("prefill_alignment.timeout_ms must be positive")
    if alignment.progress_report_interval_tokens <= 0:
        unsupported.append(
            "prefill_alignment.progress_report_interval_tokens must be positive"
        )
    if unsupported:
        raise ValueError("unsupported runtime policy: " + "; ".join(unsupported))


def _validate_prompt_feature_gate(
    policy: RuntimePolicyConfig,
    prompt_view: PromptViewConfig,
) -> None:
    if not prompt_view.enabled:
        raise ValueError("protocol v3 requires prompt_view.enabled=true")
    if policy.prefill_alignment.mode != "target_fence":
        raise ValueError(
            "protocol v3 requires prefill_alignment.mode=target_fence"
        )


def _validate_config(config: InferenceConfig) -> None:
    _validate_prompt_feature_gate(config.policy, config.prompt_view)
    if (
        config.subquery.enabled
        and config.subquery.window_tokens
        > config.prompt_view.generation_reserve_cap
    ):
        raise ValueError(
            "domain.subquery.window_tokens must not exceed "
            "domain.prompt_view.generation_reserve_cap"
        )
    for domain in config.domains:
        if domain.tokenizer_id != config.runtime.tokenizer_id:
            raise ValueError(
                f"protocol v3 Domain {domain.key!r} tokenizer_id must match "
                "common tokenizer_id"
            )
    _validate_engine(config.vllm.main, "main.vllm")
    if (
        config.runtime.acceleration_mode == "optimized"
        and not config.vllm.main.async_scheduling
        and not config.vllm.main.speculative.enabled
    ):
        raise ValueError("optimized acceleration requires main.vllm.async_scheduling=true")
    if config.vllm.main.max_num_batched_tokens <= 0:
        raise ValueError("main.vllm.max_num_batched_tokens must be positive")
    if config.vllm.main.pipeline_parallel_size != 1:
        raise ValueError("main.vllm.pipeline_parallel_size must be 1")
    speculative = config.vllm.main.speculative
    if speculative.method != "ngram_gpu":
        raise ValueError("main.vllm.speculative.method must be ngram_gpu")
    if not 1 <= speculative.num_speculative_tokens <= 128:
        raise ValueError(
            "main.vllm.speculative.num_speculative_tokens must be within [1, 128]"
        )
    if speculative.prompt_lookup_min <= 0:
        raise ValueError("main.vllm.speculative.prompt_lookup_min must be positive")
    if speculative.prompt_lookup_max < speculative.prompt_lookup_min:
        raise ValueError(
            "main.vllm.speculative.prompt_lookup_max must be >= prompt_lookup_min"
        )
    if speculative.enabled:
        if config.runtime.acceleration_mode != "optimized":
            raise ValueError(
                "enabled speculative decoding requires optimized acceleration"
            )
        if config.vllm.local_domain is None or config.vllm.local_domain.runner != "dual-vllm":
            raise ValueError(
                "enabled speculative decoding requires the local dual-vllm runner"
            )
        local_spec_domain = config.vllm.local_domain
        if (
            config.vllm.main.tensor_parallel_size != 1
            or local_spec_domain.base.tensor_parallel_size != 1
            or local_spec_domain.model.tensor_parallel_size != 1
        ):
            raise ValueError(
                "enabled speculative decoding currently requires "
                "tensor_parallel_size=1 for Main, Domain Base, and Domain Model"
            )
        for domain in config.domains:
            if (
                domain.active_by_default
                and SPECULATIVE_FUSION_CAPABILITY not in domain.capabilities
            ):
                raise ValueError(
                    "enabled speculative decoding requires capability "
                    "speculative_fusion_v1"
                )
        if config.vllm.main.async_scheduling:
            raise ValueError(
                "enabled speculative decoding requires main.vllm.async_scheduling=false "
                "so structured-output masks use exact draft tokens"
            )
    if not config.vllm.main.language_model_only:
        raise ValueError("main.vllm.language_model_only must be true")
    local = config.vllm.local_domain
    if local is not None:
        if type(local.phase3_kv_commit_write) is not bool:
            raise ValueError("domain.runner.phase3_kv_commit_write must be a boolean")
        _validate_engine(local.base, "domain.base.vllm")
        _validate_engine(local.model, "active Domain vllm")
        if local.generated_tokens != 1:
            raise ValueError("domain.runner.generated_tokens must be 1")
        if local.base.max_num_seqs != local.model.max_num_seqs:
            raise ValueError(
                "Domain Base/Model vllm.max_num_seqs must match"
            )
        if config.native is None and local.base.max_num_batched_tokens != config.vllm.main.max_num_batched_tokens:
            raise ValueError(
                "Main/Domain vllm.max_num_batched_tokens must match in optimized mode"
            )
        if (
            local.base.cuda_visible_devices == local.model.cuda_visible_devices
            and local.base.gpu_memory_utilization
            + local.model.gpu_memory_utilization
            > 1.0 + 1e-9
        ):
            raise ValueError(
                "Domain Base/Model share a device but their "
                "gpu_memory_utilization values sum to more than 1.0"
            )
    if config.main.enable_auto_tool_choice and not config.main.tool_call_parser:
        raise ValueError(
            "main.model.tool_call_parser is required when "
            "enable_auto_tool_choice is true"
        )
    if not 0.0 < config.runtime.tfs_z <= 1.0:
        raise ValueError("common.collaboration.tfs_z must be within (0, 1]")
    if not math.isfinite(config.runtime.fusion_weight) or config.runtime.fusion_weight < 0.0:
        raise ValueError("common.collaboration.fusion_weight must be finite and non-negative")
    if config.runtime.diff_timeout_ms <= 0:
        raise ValueError("common.collaboration.diff_timeout_ms must be positive")
    if config.runtime.domain_rpc_timeout_ms <= 0:
        raise ValueError("common.collaboration.domain_rpc_timeout_ms must be positive")
    if config.deployment.startup_timeout_s <= 0:
        raise ValueError("common.deployment.startup_timeout_s must be positive")
    if config.public_api.max_active_requests <= 0:
        raise ValueError("common.services.gateway.max_active_requests must be positive")
    if not math.isfinite(config.public_api.proxy_timeout_s) or config.public_api.proxy_timeout_s <= 0:
        raise ValueError("common.services.gateway.proxy_timeout_s must be finite and positive")
    for name, bind in (
        ("common.services.gateway", config.public_api.bind),
        ("common.services.control_plane", config.internal_services.control_plane.bind),
        ("common.services.main", config.internal_services.main_backend.bind),
    ):
        if not 1 <= bind.port <= 65535:
            raise ValueError(f"{name}.port must be within [1, 65535]")
    for domain in config.domains:
        port = int(domain.endpoint.rsplit(":", 1)[1])
        if not 1 <= port <= 65535:
            raise ValueError(f"domain {domain.key} endpoint port must be within [1, 65535]")


def _validate_engine(engine: VllmEngineConfig, path: str) -> None:
    if not engine.cuda_visible_devices:
        raise ValueError(f"{path}.cuda_visible_devices must not be empty")
    if engine.tensor_parallel_size <= 0:
        raise ValueError(f"{path}.tensor_parallel_size must be positive")
    if not 0.0 < engine.gpu_memory_utilization <= 1.0:
        raise ValueError(f"{path}.gpu_memory_utilization must be within (0, 1]")
    if engine.max_model_len <= 0:
        raise ValueError(f"{path}.max_model_len must be positive")
    if engine.max_num_seqs <= 0:
        raise ValueError(f"{path}.max_num_seqs must be positive")
    max_num_batched_tokens = getattr(engine, "max_num_batched_tokens", None)
    if max_num_batched_tokens is not None and max_num_batched_tokens <= 0:
        raise ValueError(f"{path}.max_num_batched_tokens must be positive")
    max_logprobs = getattr(engine, "max_logprobs", 1)
    if max_logprobs <= 0:
        raise ValueError(f"{path}.max_logprobs must be positive")
