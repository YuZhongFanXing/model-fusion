from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .native_schema import NativeConfig

from mm_infer.utils.immutability import freeze_dataclass_containers


@dataclass(frozen=True)
class MainConfig:
    service_id: str
    model_name: str
    model_path: Path
    served_model_name: str
    served_model_names: list[str]
    port: int
    enable_auto_tool_choice: bool = False
    tool_call_parser: str = ""
    chat_template: str = ""


@dataclass(frozen=True)
class DomainConfig:
    key: str
    service_id: str
    model_name: str
    model_version: str
    description: str
    active_by_default: bool
    mode: str
    main_model: str
    diff_base_model: str
    domain_model: str
    base_model_path: Path
    domain_model_path: Path
    base_served_model_name: str
    domain_served_model_name: str
    endpoint: str
    health_service: str
    context_limit: int = 0
    tokenizer_id: str = ""
    capabilities: tuple[str, ...] = ()


@dataclass(frozen=True)
class VllmEngineConfig:
    cuda_visible_devices: str
    tensor_parallel_size: int
    gpu_memory_utilization: float
    max_model_len: int
    max_num_seqs: int
    enable_prefix_caching: bool


@dataclass(frozen=True)
class DomainVllmEngineConfig(VllmEngineConfig):
    max_num_batched_tokens: int
    enforce_eager: bool
    max_logprobs: int


@dataclass(frozen=True)
class SpeculativeDecodingConfig:
    enabled: bool = False
    method: str = "ngram_gpu"
    num_speculative_tokens: int = 3
    prompt_lookup_min: int = 2
    prompt_lookup_max: int = 5


@dataclass(frozen=True)
class MainVllmConfig(VllmEngineConfig):
    max_num_batched_tokens: int
    async_scheduling: bool
    pipeline_parallel_size: int
    speculative: SpeculativeDecodingConfig
    language_model_only: bool
    generation_config: str


@dataclass(frozen=True)
class LocalDomainVllmConfig:
    runner: str
    generated_tokens: int
    base: DomainVllmEngineConfig
    model: DomainVllmEngineConfig
    phase3_kv_commit_write: bool = False


@dataclass(frozen=True)
class VllmConfig:
    main: MainVllmConfig
    local_domain: LocalDomainVllmConfig | None


@dataclass(frozen=True)
class VllmRuntimePolicyConfig:
    use_v1: bool


@dataclass(frozen=True)
class RoutingPolicyConfig:
    prefix_cache_from_scheduler: bool
    skip_domain_route_prefix_check: bool


@dataclass(frozen=True)
class PrefillAlignmentConfig:
    mode: str
    timeout_ms: int
    progress_report_interval_tokens: int


@dataclass(frozen=True)
class PromptViewConfig:
    enabled: bool
    policy: str
    policy_version: int
    head_tokens: int
    generation_reserve_cap: int
    safety_margin_tokens: int
    omission_marker: str
    overflow_behavior: str


@dataclass(frozen=True)
class SubQueryConfig:
    enabled: bool = False
    window_tokens: int = 0
    min_recent_generated_tokens: int = 1
    rollover_margin_tokens: int = 0
    hard_next_token_guard: int = 1
    max_subqueries: int = 1
    rpc_retry_attempts: int = 2


@dataclass(frozen=True)
class TokenFilterConfig:
    exclude_special_tokens: bool
    exclude_control_tokens: bool
    control_token_ids: list[int]


@dataclass(frozen=True)
class RuntimePolicyConfig:
    protocol_version: int
    vllm: VllmRuntimePolicyConfig
    routing: RoutingPolicyConfig
    prefill_alignment: PrefillAlignmentConfig
    tokenizer_guardrails: GuardrailsConfig
    token_filter: TokenFilterConfig


@dataclass(frozen=True)
class RuntimeConfig:
    protocol_version: int
    tokenizer_id: str
    tfs_z: float
    entropy_guardrail_log_ratio: float
    exclude_special_tokens: bool
    exclude_control_tokens: bool
    control_token_ids: list[int]
    fusion_weight: float
    diff_timeout_ms: int
    domain_rpc_timeout_ms: int = 300000
    acceleration_mode: str = "baseline"


@dataclass(frozen=True)
class GuardrailsConfig:
    require_same_tokenizer_json: bool
    require_same_vocab_json: bool
    require_same_merges_txt: bool
    require_same_chat_template: bool
    require_same_vocab_size: bool
    fail_on_warning: bool


@dataclass(frozen=True)
class DeploymentConfig:
    active_domain: str
    runtime_dir: Path = Path("/tmp/mm-infer-alpha")
    trace_dir: Path = Path("trace")
    startup_timeout_s: int = 900


@dataclass(frozen=True)
class BindConfig:
    host: str
    port: int


@dataclass(frozen=True)
class EnvironmentConfig:
    hf_home: Path


@dataclass(frozen=True)
class PublicApiConfig:
    bind: BindConfig
    public_base_url: str
    proxy_timeout_s: float
    enable_mm_infer_extra_body: bool = True
    expose_debug_api: bool = True
    grpc_timeout_s: float = 5.0
    vllm_health_timeout_s: float = 2.0
    compare_trace_timeout_s: float = 10.0
    enable_tool_call_repair: bool = False
    fusion_model: str = ""
    greedy_only: bool = False
    max_active_requests: int = 1024
    api_key_env: str = ""


@dataclass(frozen=True)
class ControlPlaneConfig:
    bind: BindConfig


@dataclass(frozen=True)
class MainBackendConfig:
    bind: BindConfig
    health_path: str = "/health"


@dataclass(frozen=True)
class InternalServicesConfig:
    control_plane: ControlPlaneConfig
    main_backend: MainBackendConfig


@dataclass(frozen=True)
class InferenceConfig:
    source_path: Path
    main: MainConfig
    domains: list[DomainConfig]
    deployment: DeploymentConfig
    environment: EnvironmentConfig
    public_api: PublicApiConfig
    internal_services: InternalServicesConfig
    vllm: VllmConfig
    prompt_view: PromptViewConfig
    subquery: SubQueryConfig
    policy: RuntimePolicyConfig
    runtime: RuntimeConfig
    guardrails: GuardrailsConfig

    native: NativeConfig | None = None

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)
