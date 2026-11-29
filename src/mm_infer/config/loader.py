"""Assemble the manifest using strict field readers and cross-field validation."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from mm_infer.protocol.phase2_contract import PHASE2_REQUIRED_CAPABILITIES, SUBQUERY_ROLLOVER_CAPABILITY

from .native import parse_native

from .schema import (
    ControlPlaneConfig,
    DeploymentConfig,
    DomainConfig,
    DomainVllmEngineConfig,
    EnvironmentConfig,
    GuardrailsConfig,
    InternalServicesConfig,
    LocalDomainVllmConfig,
    MainBackendConfig,
    MainConfig,
    MainVllmConfig,
    InferenceConfig,
    PrefillAlignmentConfig,
    PromptViewConfig,
    SubQueryConfig,
    PublicApiConfig,
    RoutingPolicyConfig,
    RuntimeConfig,
    RuntimePolicyConfig,
    SpeculativeDecodingConfig,
    TokenFilterConfig,
    VllmConfig,
    VllmEngineConfig,
    VllmRuntimePolicyConfig,
)


from .values import (
    _read_yaml,
    _parse_bind,
    _section,
    _mapping,
    _list,
    _only_keys,
    _required_str,
    _optional_str,
    _optional_int,
    _optional_str_list,
    _optional_nullable_str,
    _required_int,
    _required_float,
    _required_bool,
    _optional_bool,
    _required_int_list,
    _require_unique,
)
from .validation import (
    _validate_config,
    _validate_supported_policy,
    _validate_prompt_feature_gate,
)


DEFAULT_CONFIG_PATH = Path("configs/local.yaml")
CONFIG_VERSION = 4
_DOMAIN_RUNNERS = {
    "passive",
    "trace-bridge",
    "dual-trace-delta",
    "dual-vllm",
}
_DOMAIN_MODES = {"local", "registered", "remote"}
_PROMPT_VIEW_POLICIES = {"head_tail_v1"}
_PROMPT_VIEW_OVERFLOW_BEHAVIORS = {"strict_error", "main_only_fallback"}


def load_config(path: str | Path | None = None) -> InferenceConfig:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    payload = _read_yaml(config_path, "config")
    _only_keys(payload, {"version", "common", "main", "domain"}, "config")
    version = _required_int(payload, "version", "config")
    if version != CONFIG_VERSION:
        raise ValueError(
            f"unsupported config version {version}; expected {CONFIG_VERSION}"
        )
    common = _section(payload, "common", "config")
    main_raw = _section(payload, "main", "config")
    domain_raw = _section(payload, "domain", "config")

    _only_keys(
        common,
        {
            "native",
            "deployment",
            "services",
            "tokenizer_id",
            "environment",
            "collaboration",
            "runtime_policy",
        },
        "common config",
    )
    deployment_raw = _section(common, "deployment", "common config")
    _only_keys(
        deployment_raw,
        {"active_domain", "runtime_dir", "trace_dir", "startup_timeout_s"},
        "common.deployment",
    )
    active_domain_key = _required_str(
        deployment_raw, "active_domain", "common.deployment"
    )
    public_api, internal_services = _parse_services(
        _section(common, "services", "common config")
    )
    tokenizer_id = _required_str(common, "tokenizer_id", "common config")
    environment = _parse_environment(
        _section(common, "environment", "common config")
    )
    policy = _parse_runtime_policy(
        _section(common, "runtime_policy", "common config")
    )
    runtime = _parse_collaboration(
        _section(common, "collaboration", "common config"),
        tokenizer_id=tokenizer_id,
        policy=policy,
    )

    main, main_vllm = _parse_main(
        main_raw,
        main_port=internal_services.main_backend.bind.port,
    )
    prompt_view = _parse_prompt_view(domain_raw.get("prompt_view"))
    subquery = _parse_subquery(domain_raw.get("subquery"))
    _validate_prompt_feature_gate(policy, prompt_view)
    domains, local_domain_vllm = _parse_domain(
        domain_raw,
        active_domain_key=active_domain_key,
        main_model_id=main.model_name,
        tokenizer_id=tokenizer_id,
        protocol_version=policy.protocol_version,
        prompt_view=prompt_view,
        subquery=subquery,
    )
    main = replace(
        main,
        served_model_names=[
            main.model_name,
            *(domain.model_name for domain in domains),
        ],
    )
    active_domain = next(
        (domain for domain in domains if domain.key == active_domain_key),
        None,
    )
    if active_domain is None:
        raise ValueError(
            "common.deployment.active_domain must match one "
            f"domain.domains[].key; got {active_domain_key!r}"
        )

    config = InferenceConfig(
        source_path=config_path,
        main=main,
        domains=domains,
        deployment=DeploymentConfig(
            active_domain=active_domain_key,
            runtime_dir=Path(
                _optional_str(
                    deployment_raw,
                    "runtime_dir",
                    "/tmp/mm-infer-alpha",
                    "common.deployment",
                )
            ),
            trace_dir=Path(
                _optional_str(
                    deployment_raw,
                    "trace_dir",
                    "trace",
                    "common.deployment",
                )
            ),
            startup_timeout_s=_required_int(
                deployment_raw, "startup_timeout_s", "common.deployment"
            ),
        ),
        environment=environment,
        public_api=public_api,
        internal_services=internal_services,
        vllm=VllmConfig(main=main_vllm, local_domain=local_domain_vllm),
        prompt_view=prompt_view,
        subquery=subquery,
        policy=policy,
        runtime=runtime,
        guardrails=policy.tokenizer_guardrails,
        native=parse_native(common, main_raw, domain_raw, main_vllm.max_model_len),
    )
    _validate_config(config)
    return config


def _parse_services(
    raw: dict[str, Any],
) -> tuple[PublicApiConfig, InternalServicesConfig]:
    _only_keys(raw, {"gateway", "control_plane", "main"}, "common.services")
    gateway = _section(raw, "gateway", "common.services")
    control_plane = _section(raw, "control_plane", "common.services")
    main = _section(raw, "main", "common.services")
    _only_keys(
        gateway,
        {
            "host",
            "port",
            "public_base_url",
            "proxy_timeout_s",
            "grpc_timeout_s",
            "vllm_health_timeout_s",
            "compare_trace_timeout_s",
            "enable_mm_infer_extra_body",
            "expose_debug_api",
            "enable_tool_call_repair",
            "fusion_model",
            "greedy_only",
            "max_active_requests",
            "api_key_env",
        },
        "common.services.gateway",
    )
    _only_keys(
        control_plane,
        {"host", "port"},
        "common.services.control_plane",
    )
    _only_keys(main, {"host", "port"}, "common.services.main")
    gateway_bind = _parse_bind(gateway, "common.services.gateway")
    control_bind = _parse_bind(control_plane, "common.services.control_plane")
    main_bind = _parse_bind(main, "common.services.main")
    return (
        PublicApiConfig(
            bind=gateway_bind,
            public_base_url=_required_str(
                gateway, "public_base_url", "common.services.gateway"
            ).rstrip("/"),
            proxy_timeout_s=_required_float(
                gateway, "proxy_timeout_s", "common.services.gateway"
            ),
            enable_mm_infer_extra_body=_required_bool(
                gateway, "enable_mm_infer_extra_body", "common.services.gateway"
            ),
            expose_debug_api=_required_bool(
                gateway, "expose_debug_api", "common.services.gateway"
            ),
            grpc_timeout_s=_required_float(
                gateway, "grpc_timeout_s", "common.services.gateway"
            ),
            vllm_health_timeout_s=_required_float(
                gateway, "vllm_health_timeout_s", "common.services.gateway"
            ),
            compare_trace_timeout_s=_required_float(
                gateway, "compare_trace_timeout_s", "common.services.gateway"
            ),
            enable_tool_call_repair=_required_bool(
                gateway, "enable_tool_call_repair", "common.services.gateway"
            ),
            fusion_model=_optional_str(gateway, "fusion_model", "", "common.services.gateway"),
            greedy_only=_required_bool({"greedy_only": False, **gateway}, "greedy_only", "common.services.gateway"),
            max_active_requests=_required_int({"max_active_requests": 1024, **gateway}, "max_active_requests", "common.services.gateway"),
            api_key_env=_optional_str(gateway, "api_key_env", "", "common.services.gateway"),
        ),
        InternalServicesConfig(
            control_plane=ControlPlaneConfig(bind=control_bind),
            main_backend=MainBackendConfig(bind=main_bind, health_path="/health"),
        ),
    )


def _parse_environment(raw: dict[str, Any]) -> EnvironmentConfig:
    _only_keys(
        raw,
        {"hf_home"},
        "common.environment",
    )
    return EnvironmentConfig(
        hf_home=Path(_required_str(raw, "hf_home", "common.environment")),
    )


def _parse_main(
    raw: dict[str, Any],
    *,
    main_port: int,
) -> tuple[MainConfig, MainVllmConfig]:
    _only_keys(raw, {"model", "vllm", "execution"}, "main config")
    model = _section(raw, "model", "main config")
    _only_keys(
        model,
        {
            "id",
            "service_id",
            "path",
            "chat_template",
            "enable_auto_tool_choice",
            "tool_call_parser",
        },
        "main.model",
    )
    model_id = _required_str(model, "id", "main.model")
    vllm_raw = _section(raw, "vllm", "main config")
    _only_keys(
        vllm_raw,
        {
            "cuda_visible_devices",
            "tensor_parallel_size",
            "gpu_memory_utilization",
            "max_model_len",
            "max_num_seqs",
            "max_num_batched_tokens",
            "enable_prefix_caching",
            "async_scheduling",
            "pipeline_parallel_size",
            "speculative",
            "language_model_only",
            "generation_config",
        },
        "main.vllm",
    )
    return (
        MainConfig(
            service_id=_required_str(model, "service_id", "main.model"),
            model_name=model_id,
            model_path=Path(_required_str(model, "path", "main.model")),
            served_model_name=model_id,
            served_model_names=[model_id],
            port=main_port,
            enable_auto_tool_choice=_optional_bool(
                model, "enable_auto_tool_choice", False, "main.model"
            ),
            tool_call_parser=_optional_str(
                model, "tool_call_parser", "", "main.model"
            ),
            chat_template=_optional_nullable_str(
                model, "chat_template", "", "main.model"
            ),
        ),
        MainVllmConfig(
            **_engine_values(vllm_raw, "main.vllm"),
            max_num_batched_tokens=_required_int(
                vllm_raw, "max_num_batched_tokens", "main.vllm"
            ),
            async_scheduling=_required_bool(
                vllm_raw, "async_scheduling", "main.vllm"
            ),
            pipeline_parallel_size=_required_int(
                vllm_raw, "pipeline_parallel_size", "main.vllm"
            ),
            speculative=_parse_speculative(
                _section(vllm_raw, "speculative", "main.vllm")
            ),
            language_model_only=_required_bool(
                vllm_raw, "language_model_only", "main.vllm"
            ),
            generation_config=_required_str(
                vllm_raw, "generation_config", "main.vllm"
            ),
        ),
    )


def _parse_speculative(raw: dict[str, Any]) -> SpeculativeDecodingConfig:
    _only_keys(
        raw,
        {
            "enabled",
            "method",
            "num_speculative_tokens",
            "prompt_lookup_min",
            "prompt_lookup_max",
        },
        "main.vllm.speculative",
    )
    return SpeculativeDecodingConfig(
        enabled=_required_bool(raw, "enabled", "main.vllm.speculative"),
        method=_required_str(raw, "method", "main.vllm.speculative"),
        num_speculative_tokens=_required_int(
            raw, "num_speculative_tokens", "main.vllm.speculative"
        ),
        prompt_lookup_min=_required_int(
            raw, "prompt_lookup_min", "main.vllm.speculative"
        ),
        prompt_lookup_max=_required_int(
            raw, "prompt_lookup_max", "main.vllm.speculative"
        ),
    )


def _parse_domain(
    raw: dict[str, Any],
    *,
    active_domain_key: str,
    main_model_id: str,
    tokenizer_id: str,
    protocol_version: int,
    prompt_view: PromptViewConfig,
    subquery: SubQueryConfig,
) -> tuple[list[DomainConfig], LocalDomainVllmConfig | None]:
    _only_keys(
        raw,
        {"runner", "base", "domains", "prompt_view", "subquery"},
        "domain config",
    )
    runner_raw = raw.get("runner")
    runner = ""
    generated_tokens = 0
    if runner_raw is not None:
        runner_config = _mapping(runner_raw, "domain.runner")
        _only_keys(
            runner_config,
            {"type", "generated_tokens", "phase3_kv_commit_write"},
            "domain.runner",
        )
        runner = _required_str(runner_config, "type", "domain.runner")
        generated_tokens = _required_int(
            runner_config, "generated_tokens", "domain.runner"
        )
        kv_commit_write = _optional_bool(
            runner_config, "phase3_kv_commit_write", False, "domain.runner"
        )
    base = _section(raw, "base", "domain config")
    _only_keys(base, {"model", "vllm", "execution"}, "domain.base")
    base_model = _section(base, "model", "domain.base")
    _only_keys(base_model, {"id", "path"}, "domain.base.model")
    base_id = _required_str(base_model, "id", "domain.base.model")
    base_path = Path(_required_str(base_model, "path", "domain.base.model"))
    base_vllm = (
        _parse_engine(_mapping(base["vllm"], "domain.base.vllm"), "domain.base.vllm")
        if "vllm" in base
        else None
    )

    domains: list[DomainConfig] = []
    local_profiles: dict[str, VllmEngineConfig] = {}
    for index, value in enumerate(_list(raw, "domains", "domain config")):
        item_path = f"domain.domains[{index}]"
        item = _mapping(value, item_path)
        _only_keys(
            item,
            {
                "model",
                "key",
                "service_id",
                "description",
                "mode",
                "endpoint",
                "vllm",
                "execution",
                "context_limit",
                "tokenizer_id",
                "capabilities",
            },
            item_path,
        )
        model = _section(item, "model", item_path)
        _only_keys(model, {"id", "version", "path"}, f"{item_path}.model")
        endpoint = _section(item, "endpoint", item_path)
        _only_keys(endpoint, {"host", "port"}, f"{item_path}.endpoint")
        domain_id = _required_str(model, "id", f"{item_path}.model")
        key = _required_str(item, "key", item_path)
        mode = _required_str(item, "mode", item_path)
        if mode not in _DOMAIN_MODES:
            raise ValueError(
                f"{item_path}.mode must be one of {sorted(_DOMAIN_MODES)}; "
                f"got {mode!r}"
            )
        if "vllm" in item:
            if mode != "local":
                raise ValueError(f"{item_path}.vllm is only valid for mode=local")
            local_profiles[key] = _parse_engine(
                _mapping(item["vllm"], f"{item_path}.vllm"),
                f"{item_path}.vllm",
            )
        elif mode == "local":
            raise ValueError(f"{item_path}.vllm is required for mode=local")
        target = (
            f"{_required_str(endpoint, 'host', f'{item_path}.endpoint')}:"
            f"{_required_int(endpoint, 'port', f'{item_path}.endpoint')}"
        )
        declared_context_limit = _optional_int(item, "context_limit", 0, item_path)
        declared_tokenizer_id = _optional_str(item, "tokenizer_id", "", item_path)
        if "context_limit" in item and declared_context_limit <= 0:
            raise ValueError(f"{item_path}.context_limit must be positive")
        if "tokenizer_id" in item and not declared_tokenizer_id:
            raise ValueError(f"{item_path}.tokenizer_id must not be empty")
        declared_capabilities = tuple(
            _optional_str_list(item, "capabilities", [], item_path)
        )
        domains.append(
            DomainConfig(
                key=key,
                service_id=_required_str(item, "service_id", item_path),
                model_name=domain_id,
                model_version=_required_str(
                    model, "version", f"{item_path}.model"
                ),
                description=_optional_str(item, "description", "", item_path),
                active_by_default=key == active_domain_key,
                mode=mode,
                main_model=main_model_id,
                diff_base_model=base_id,
                domain_model=domain_id,
                base_model_path=base_path,
                domain_model_path=Path(
                    _required_str(model, "path", f"{item_path}.model")
                ),
                base_served_model_name=base_id,
                domain_served_model_name=domain_id,
                endpoint=target,
                health_service=target,
                context_limit=declared_context_limit,
                tokenizer_id=declared_tokenizer_id,
                capabilities=declared_capabilities,
            )
        )
    if not domains:
        raise ValueError("domain.domains must contain at least one domain")
    _require_unique([domain.key for domain in domains], "domain.domains[].key")
    _require_unique([domain.model_name for domain in domains], "domain.domains[].model.id")
    _require_unique([domain.service_id for domain in domains], "domain.domains[].service_id")

    local_domains = [domain for domain in domains if domain.mode == "local"]
    if len(local_domains) > 1:
        raise ValueError("domain config currently supports at most one mode=local domain")
    if not local_domains:
        if runner:
            raise ValueError("domain.runner must be omitted when no local domain exists")
        if base_vllm is not None:
            raise ValueError("domain.base.vllm must be omitted when no local domain exists")
        _validate_remote_domain_declarations(
            domains,
            protocol_version=protocol_version,
            prompt_view=prompt_view,
            subquery=subquery,
        )
        return domains, None
    local_domain = local_domains[0]
    if local_domain.key != active_domain_key:
        raise ValueError("the mode=local domain must be common.deployment.active_domain")
    if runner not in _DOMAIN_RUNNERS:
        raise ValueError(
            f"domain.runner must be one of {sorted(_DOMAIN_RUNNERS)}; got {runner!r}"
        )
    if base_vllm is None:
        raise ValueError("domain.base.vllm is required when a local domain exists")
    model_vllm = local_profiles[local_domain.key]
    if base_vllm.max_model_len != model_vllm.max_model_len:
        raise ValueError(
            "domain.base.vllm.max_model_len and active Domain vllm.max_model_len "
            "must match"
        )
    matching_fields = (
        "max_num_seqs",
        "max_num_batched_tokens",
        "enable_prefix_caching",
        "enforce_eager",
        "max_logprobs",
    )
    mismatched = [
        field
        for field in matching_fields
        if getattr(base_vllm, field) != getattr(model_vllm, field)
    ]
    if mismatched:
        raise ValueError(
            "current Domain runner requires Base/Model vLLM values to match: "
            + ", ".join(mismatched)
        )
    if local_domain.context_limit not in {0, model_vllm.max_model_len}:
        raise ValueError(
            "local Domain context_limit must match active Domain "
            "vllm.max_model_len"
        )
    if local_domain.tokenizer_id not in {"", tokenizer_id}:
        raise ValueError(
            "local Domain tokenizer_id must match common tokenizer_id"
        )
    local_capabilities = local_domain.capabilities
    missing_capabilities = sorted(
        _required_domain_capabilities(subquery) - set(local_capabilities)
    )
    if missing_capabilities:
        raise ValueError(
            "protocol v3 local Domain capabilities missing: "
            + ", ".join(missing_capabilities)
        )
    domains = [
        replace(
            domain,
            context_limit=model_vllm.max_model_len,
            tokenizer_id=tokenizer_id,
        )
        if domain.service_id == local_domain.service_id
        else domain
        for domain in domains
    ]
    _validate_remote_domain_declarations(
        [domain for domain in domains if domain.mode != "local"],
        protocol_version=protocol_version,
        prompt_view=prompt_view,
        subquery=subquery,
    )
    return (
        domains,
        LocalDomainVllmConfig(
            runner=runner,
            generated_tokens=generated_tokens,
            base=base_vllm,
            model=model_vllm,
            phase3_kv_commit_write=kv_commit_write,
        ),
    )


def _parse_prompt_view(raw_value: object) -> PromptViewConfig:
    path = "domain.prompt_view"
    if raw_value is None:
        return PromptViewConfig(
            enabled=False,
            policy="head_tail_v1",
            policy_version=1,
            head_tokens=0,
            generation_reserve_cap=0,
            safety_margin_tokens=0,
            omission_marker="",
            overflow_behavior="strict_error",
        )
    raw = _mapping(raw_value, path)
    _only_keys(
        raw,
        {
            "enabled",
            "policy",
            "policy_version",
            "head_tokens",
            "generation_reserve_cap",
            "safety_margin_tokens",
            "omission_marker",
            "overflow_behavior",
        },
        path,
    )
    result = PromptViewConfig(
        enabled=_required_bool(raw, "enabled", path),
        policy=_required_str(raw, "policy", path),
        policy_version=_required_int(raw, "policy_version", path),
        head_tokens=_required_int(raw, "head_tokens", path),
        generation_reserve_cap=_required_int(
            raw, "generation_reserve_cap", path
        ),
        safety_margin_tokens=_required_int(
            raw, "safety_margin_tokens", path
        ),
        omission_marker=_required_str(raw, "omission_marker", path),
        overflow_behavior=_required_str(raw, "overflow_behavior", path),
    )
    if result.policy not in _PROMPT_VIEW_POLICIES:
        raise ValueError(
            f"{path}.policy must be one of {sorted(_PROMPT_VIEW_POLICIES)}"
        )
    if result.policy_version != 1:
        raise ValueError(f"{path}.policy_version must be 1")
    for field in (
        "head_tokens",
        "generation_reserve_cap",
        "safety_margin_tokens",
    ):
        if getattr(result, field) < 0:
            raise ValueError(f"{path}.{field} must be non-negative")
    if result.enabled and result.generation_reserve_cap <= 0:
        raise ValueError(
            f"{path}.generation_reserve_cap must be positive when enabled"
        )
    if result.overflow_behavior not in _PROMPT_VIEW_OVERFLOW_BEHAVIORS:
        raise ValueError(
            f"{path}.overflow_behavior must be one of "
            f"{sorted(_PROMPT_VIEW_OVERFLOW_BEHAVIORS)}"
        )
    return result


def _parse_subquery(raw_value: object) -> SubQueryConfig:
    path = "domain.subquery"
    if raw_value is None:
        return SubQueryConfig()
    raw = _mapping(raw_value, path)
    fields = {
        "enabled",
        "window_tokens",
        "min_recent_generated_tokens",
        "rollover_margin_tokens",
        "hard_next_token_guard",
        "max_subqueries",
        "rpc_retry_attempts",
    }
    _only_keys(raw, fields, path)
    result = SubQueryConfig(
        enabled=_required_bool(raw, "enabled", path),
        window_tokens=_required_int(raw, "window_tokens", path),
        min_recent_generated_tokens=_required_int(
            raw, "min_recent_generated_tokens", path
        ),
        rollover_margin_tokens=_required_int(
            raw, "rollover_margin_tokens", path
        ),
        hard_next_token_guard=_required_int(
            raw, "hard_next_token_guard", path
        ),
        max_subqueries=_required_int(raw, "max_subqueries", path),
        rpc_retry_attempts=_required_int(raw, "rpc_retry_attempts", path),
    )
    for field in fields - {"enabled"}:
        if getattr(result, field) < 0:
            raise ValueError(f"{path}.{field} must be non-negative")
    if result.enabled:
        for field in (
            "window_tokens",
            "min_recent_generated_tokens",
            "hard_next_token_guard",
            "max_subqueries",
            "rpc_retry_attempts",
        ):
            if getattr(result, field) <= 0:
                raise ValueError(f"{path}.{field} must be positive when enabled")
    return result


def _required_domain_capabilities(
    subquery: SubQueryConfig,
) -> frozenset[str]:
    if not subquery.enabled:
        return PHASE2_REQUIRED_CAPABILITIES
    return PHASE2_REQUIRED_CAPABILITIES | {SUBQUERY_ROLLOVER_CAPABILITY}


def _validate_remote_domain_declarations(
    domains: list[DomainConfig],
    *,
    protocol_version: int,
    prompt_view: PromptViewConfig,
    subquery: SubQueryConfig,
) -> None:
    required_capabilities = _required_domain_capabilities(subquery)
    for domain in domains:
        if domain.context_limit <= 0:
            raise ValueError(
                f"protocol v3 Domain {domain.key!r} requires context_limit"
            )
        if not domain.tokenizer_id:
            raise ValueError(
                f"protocol v3 Domain {domain.key!r} requires tokenizer_id"
            )
        missing = sorted(required_capabilities - set(domain.capabilities))
        if missing:
            raise ValueError(
                f"protocol v3 Domain {domain.key!r} capabilities missing: "
                + ", ".join(missing)
            )


def _parse_runtime_policy(raw: dict[str, Any]) -> RuntimePolicyConfig:
    _only_keys(
        raw,
        {
            "protocol_version",
            "vllm",
            "routing",
            "prefill_alignment",
            "tokenizer_guardrails",
            "token_filter",
        },
        "common.runtime_policy",
    )
    vllm = _section(raw, "vllm", "common.runtime_policy")
    _only_keys(
        vllm,
        {
            "use_v1",
        },
        "common.runtime_policy.vllm",
    )
    routing = _section(raw, "routing", "common.runtime_policy")
    _only_keys(
        routing,
        {"prefix_cache_from_scheduler", "skip_domain_route_prefix_check"},
        "common.runtime_policy.routing",
    )
    alignment = _section(raw, "prefill_alignment", "common.runtime_policy")
    _only_keys(
        alignment,
        {"mode", "timeout_ms", "progress_report_interval_tokens"},
        "common.runtime_policy.prefill_alignment",
    )
    prefill_alignment = PrefillAlignmentConfig(
        mode=_required_str(
            alignment, "mode", "common.runtime_policy.prefill_alignment"
        ),
        timeout_ms=_required_int(
            alignment,
            "timeout_ms",
            "common.runtime_policy.prefill_alignment",
        ),
        progress_report_interval_tokens=_required_int(
            alignment,
            "progress_report_interval_tokens",
            "common.runtime_policy.prefill_alignment",
        ),
    )
    guardrails = _section(raw, "tokenizer_guardrails", "common.runtime_policy")
    guardrail_keys = {
        "require_same_tokenizer_json",
        "require_same_vocab_json",
        "require_same_merges_txt",
        "require_same_chat_template",
        "require_same_vocab_size",
        "fail_on_warning",
    }
    _only_keys(guardrails, guardrail_keys, "common.runtime_policy.tokenizer_guardrails")
    token_filter = _section(raw, "token_filter", "common.runtime_policy")
    _only_keys(
        token_filter,
        {"exclude_special_tokens", "exclude_control_tokens", "control_token_ids"},
        "common.runtime_policy.token_filter",
    )
    result = RuntimePolicyConfig(
        protocol_version=_required_int(
            raw, "protocol_version", "common.runtime_policy"
        ),
        vllm=VllmRuntimePolicyConfig(
            use_v1=_required_bool(vllm, "use_v1", "common.runtime_policy.vllm"),
        ),
        routing=RoutingPolicyConfig(
            prefix_cache_from_scheduler=_required_bool(
                routing,
                "prefix_cache_from_scheduler",
                "common.runtime_policy.routing",
            ),
            skip_domain_route_prefix_check=_required_bool(
                routing,
                "skip_domain_route_prefix_check",
                "common.runtime_policy.routing",
            ),
        ),
        prefill_alignment=prefill_alignment,
        tokenizer_guardrails=GuardrailsConfig(
            **{
                key: _required_bool(
                    guardrails,
                    key,
                    "common.runtime_policy.tokenizer_guardrails",
                )
                for key in guardrail_keys
            }
        ),
        token_filter=TokenFilterConfig(
            exclude_special_tokens=_required_bool(
                token_filter,
                "exclude_special_tokens",
                "common.runtime_policy.token_filter",
            ),
            exclude_control_tokens=_required_bool(
                token_filter,
                "exclude_control_tokens",
                "common.runtime_policy.token_filter",
            ),
            control_token_ids=_required_int_list(
                token_filter,
                "control_token_ids",
                "common.runtime_policy.token_filter",
            ),
        ),
    )
    _validate_supported_policy(result)
    return result


def _parse_collaboration(
    raw: dict[str, Any],
    *,
    tokenizer_id: str,
    policy: RuntimePolicyConfig,
) -> RuntimeConfig:
    _only_keys(
        raw,
        {
            "acceleration_mode",
            "fusion_weight",
            "tfs_z",
            "entropy_guardrail_log_ratio",
            "diff_timeout_ms",
            "domain_rpc_timeout_ms",
        },
        "common.collaboration",
    )
    acceleration_mode = _required_str(
        raw, "acceleration_mode", "common.collaboration"
    )
    if acceleration_mode not in {"baseline", "optimized"}:
        raise ValueError(
            "common.collaboration.acceleration_mode must be 'baseline' or "
            f"'optimized'; got {acceleration_mode!r}"
        )
    return RuntimeConfig(
        protocol_version=policy.protocol_version,
        tokenizer_id=tokenizer_id,
        tfs_z=_required_float(raw, "tfs_z", "common.collaboration"),
        entropy_guardrail_log_ratio=_required_float(
            raw, "entropy_guardrail_log_ratio", "common.collaboration"
        ),
        exclude_special_tokens=policy.token_filter.exclude_special_tokens,
        exclude_control_tokens=policy.token_filter.exclude_control_tokens,
        control_token_ids=list(policy.token_filter.control_token_ids),
        fusion_weight=_required_float(
            raw, "fusion_weight", "common.collaboration"
        ),
        diff_timeout_ms=_required_int(
            raw, "diff_timeout_ms", "common.collaboration"
        ),
        domain_rpc_timeout_ms=_required_int(
            raw, "domain_rpc_timeout_ms", "common.collaboration"
        ),
        acceleration_mode=acceleration_mode,
    )


def _parse_engine(raw: dict[str, Any], path: str) -> DomainVllmEngineConfig:
    _only_keys(
        raw,
        {
            "cuda_visible_devices",
            "tensor_parallel_size",
            "gpu_memory_utilization",
            "max_model_len",
            "max_num_seqs",
            "max_num_batched_tokens",
            "enable_prefix_caching",
            "enforce_eager",
            "max_logprobs",
        },
        path,
    )
    return DomainVllmEngineConfig(
        **_engine_values(raw, path),
        max_num_batched_tokens=_required_int(raw, "max_num_batched_tokens", path),
        enforce_eager=_required_bool(raw, "enforce_eager", path),
        max_logprobs=_required_int(raw, "max_logprobs", path),
    )


def _engine_values(raw: dict[str, Any], path: str) -> dict[str, object]:
    return {
        "cuda_visible_devices": _required_str(raw, "cuda_visible_devices", path),
        "tensor_parallel_size": _required_int(raw, "tensor_parallel_size", path),
        "gpu_memory_utilization": _required_float(
            raw, "gpu_memory_utilization", path
        ),
        "max_model_len": _required_int(raw, "max_model_len", path),
        "max_num_seqs": _required_int(raw, "max_num_seqs", path),
        "enable_prefix_caching": _required_bool(
            raw, "enable_prefix_caching", path
        ),
    }
