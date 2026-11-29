from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from mm_infer.config import default_domain_index, load_config, select_domain
from mm_infer.control_plane import apply_domain_status_override, build_registry_from_config
from mm_infer.observability import write_important_log
from mm_infer.vllm_bridge.install_contract import (
    validate_vllm_install_contract,
    VllmInstallContractError,
)
from mm_infer.vllm_bridge.runtime_identity import build_runtime_identity

from .common import (
    PROJECT_ROOT,
    SRC_ROOT,
    VENV_BIN,
    configured_environment,
    configured_path,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cooperative inference Main API entrypoint."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to the inference configuration YAML.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Override vLLM OpenAI API port. Default 0 uses config main.port.",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Print resolved configuration as JSON.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Print the vLLM command that would be executed and exit.",
    )
    parser.add_argument(
        "--domain-index",
        type=int,
        default=-1,
        help="Select domain configuration by index when deriving the default Domain target.",
    )
    parser.add_argument(
        "--domain-model-name",
        default="",
        help="Select active Domain by model name when deriving Domain target and route model.",
    )
    parser.add_argument(
        "--active-domain",
        default="",
        help="Select active Domain by catalog key, model name, or service id.",
    )
    parser.add_argument(
        "--domain-target",
        default="",
        help="Override DomainDataPlane target. Default uses the selected domain endpoint.",
    )
    parser.add_argument(
        "--control-plane-target",
        default="",
        help=(
            "Optional control-plane gRPC target. When set, the request lifecycle "
            "bridge can resolve domain route and request lifecycle via control-plane."
        ),
    )
    parser.add_argument(
        "--trace-path",
        default="",
        help="Optional Main trace output path. If omitted, no trace path is exported.",
    )
    parser.add_argument(
        "--domain-route-prompt-prefix-token-ids",
        default="55214",
        help="Comma-separated prompt prefix token ids used by the Domain route guard.",
    )
    parser.add_argument(
        "--prefix-cache-from-scheduler",
        action="store_true",
        help=(
            "Export MM_INFER_PHASE1_PREFIX_CACHE_FROM_SCHEDULER=1 so the "
            "dispatch hook derives Main cache observations from scheduler stats."
        ),
    )
    parser.add_argument(
        "--force-external-cached-tokens",
        default="",
        help=(
            "Optional request->count mapping for guardrail smoke, for example "
            "'req-a:4,req-b:8'. Exports MM_INFER_PHASE1_FORCE_EXTERNAL_CACHED_TOKENS."
        ),
    )
    parser.add_argument(
        "--force-external-cached-tokens-default",
        type=int,
        default=-1,
        help=(
            "Optional default external cached token count for guardrail smoke. "
            "Exports MM_INFER_PHASE1_FORCE_EXTERNAL_CACHED_TOKENS_DEFAULT when >= 0."
        ),
    )
    parser.add_argument(
        "--resolve-model",
        default="",
        help=(
            "Resolve a model name through the static control-plane registry and "
            "print the result as JSON."
        ),
    )
    parser.add_argument(
        "--print-registry",
        action="store_true",
        help="Print the static control-plane registry snapshot as JSON.",
    )
    parser.add_argument(
        "--domain-status-override",
        default="",
        help=(
            "Optional service_id->status overrides for the static control-plane "
            "view, for example 'domain-a:unavailable,domain-b:healthy'."
        ),
    )
    parser.add_argument(
        "--skip-domain-route-prefix-check",
        action="store_true",
        help=(
            "Disable prompt prefix check for Domain routing. "
            "When enabled, all requests with Domain model name will be routed to Domain."
        ),
    )
    return parser


def _encode_prompt_view_marker(model_path: Path, marker: str) -> tuple[int, ...]:
    try:
        from transformers import AutoTokenizer  # type: ignore

        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            trust_remote_code=True,
            local_files_only=True,
        )
        token_ids = tuple(
            int(token_id)
            for token_id in tokenizer.encode(marker, add_special_tokens=False)
        )
    except Exception as exc:
        raise SystemExit(
            f"Main startup rejected: cannot encode omission marker: {exc}"
        ) from exc
    if not token_ids:
        raise SystemExit("Main startup rejected: omission marker encoded to no tokens")
    return token_ids


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(configured_path(args.config))
    domain_index = args.domain_index if args.domain_index >= 0 else default_domain_index(config)
    try:
        selected_domain = select_domain(
            config,
            domain_index=domain_index,
            domain_model_name=args.domain_model_name,
            active_domain=args.active_domain,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    from mm_infer.execution.native import native_environment, validate_assets
    if config.native is not None:
        validate_assets(config, selected_domain.key)
        os.environ.update(native_environment(config, selected_domain.key))

    payload = {
        "entrypoint": "main-api",
        "config_path": str(config.source_path),
        "service_id": config.main.service_id,
        "model_name": config.main.model_name,
        "served_model_name": config.main.served_model_name,
        "served_model_names": config.main.served_model_names,
        "model_path": str(config.main.model_path),
        "port": args.port if args.port > 0 else config.main.port,
        "tensor_parallel_size": config.vllm.main.tensor_parallel_size,
        "gpu_memory_utilization": config.vllm.main.gpu_memory_utilization,
        "max_model_len": config.vllm.main.max_model_len,
        "tokenizer_id": config.runtime.tokenizer_id,
        "domain_count": len(config.domains),
        "active_domain": selected_domain.key,
        "selected_domain_service_id": selected_domain.service_id,
        "selected_domain_endpoint": selected_domain.endpoint,
        "status": "ready",
    }
    registry = build_registry_from_config(config)
    apply_domain_status_override(registry=registry, raw=args.domain_status_override)
    if args.print_registry:
        print(
            json.dumps(
                {
                    "entrypoint": "main-api",
                    "config_path": str(config.source_path),
                    "generic_model_alias": registry.generic_model_alias,
                    "records": [
                        {
                            "service_id": record.service_id,
                            "model_name": record.model_name,
                            "model_path": record.model_path,
                            "endpoint": record.endpoint,
                            "health_service": record.health_service,
                            "status": record.status,
                        }
                        for record in registry.records()
                    ],
                },
                ensure_ascii=True,
                sort_keys=True,
            )
        )
        return 0
    if args.resolve_model:
        result = registry.resolve_route(args.resolve_model)
        print(
            json.dumps(
                {
                    "entrypoint": "main-api",
                    "config_path": str(config.source_path),
                    "generic_model_alias": registry.generic_model_alias,
                    "resolve_model": args.resolve_model,
                    "result": {
                        "ok": result.ok,
                        "route_type": result.route_type,
                        "service_id": result.service_id,
                        "model_name": result.model_name,
                        "model_path": result.model_path,
                        "endpoint": result.endpoint,
                        "error_code": result.error_code,
                    },
                },
                ensure_ascii=True,
                sort_keys=True,
            )
        )
        return 0
    if args.print_json:
        print(json.dumps(payload, ensure_ascii=True, sort_keys=True))
        return 0

    try:
        install_report = validate_vllm_install_contract(
            require_resident_logits_hook=config.runtime.acceleration_mode == "optimized"
        )
    except VllmInstallContractError as exc:
        raise SystemExit(f"Main startup rejected: {exc}") from exc

    max_num_batched_tokens = config.vllm.main.max_num_batched_tokens
    main_vllm = config.vllm.main
    routing_policy = config.policy.routing
    max_num_seqs = main_vllm.max_num_seqs
    _validate_main_startup_profile(
        config=config,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
    )
    serve_model_path = str(config.main.model_path)
    if os.environ.get("MM_INFER_LLAMA_TRANSPORT") == "native":
        # vLLM still needs tokenizer/config metadata to build EngineCore;
        # llama.cpp receives the physical GGUF through its native model env.
        # EngineCore needs a complete model metadata directory.  The native
        # Main tokenizer may be a tokenizer-only directory (for example the
        # DSX tokenizer), so keep it separate from the vLLM metadata path.
        serve_model_path = os.environ.get(
            "MM_INFER_LLAMA_VLLM_METADATA_MODEL",
            serve_model_path if Path(serve_model_path).is_dir()
            else "/root/my_project/models/model/Qwen3.5-9B")
    command = [
        "vllm",
        "serve",
        serve_model_path,
        "--served-model-name",
        *config.main.served_model_names,
        "--port",
        str(args.port if args.port > 0 else config.main.port),
        "--tensor-parallel-size",
        str(config.vllm.main.tensor_parallel_size),
        "--max-model-len",
        str(config.vllm.main.max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--max-num-batched-tokens",
        str(max_num_batched_tokens),
        "--gpu-memory-utilization",
        str(config.vllm.main.gpu_memory_utilization),
    ]
    if os.environ.get("MM_INFER_LLAMA_TRANSPORT") == "native":
        # Keep EngineCore model metadata separate from the Main tokenizer used
        # by Phase3 and the native DSX worker.  Qwen3.5 metadata is needed for
        # vLLM initialization, while Main token IDs must come from DeepSeek.
        command.extend([
            "--tokenizer",
            os.environ.get("MM_INFER_LLAMA_NATIVE_TOKENIZER", serve_model_path),
        ])
    if main_vllm.language_model_only:
        command.append("--language-model-only")
    command.append("--enable-request-id-headers")
    command.extend(["--generation-config", main_vllm.generation_config])
    if config.main.chat_template:
        command.extend(["--chat-template", config.main.chat_template])
    if config.main.tool_call_parser == "mm_deepseek_v41":
        command.extend(["--tool-parser-plugin", str(
            Path(__file__).resolve().parents[1] / "api" / "deepseek_v41_tools.py")])
    # Native workers own the physical KV state; vLLM's prefix cache is both
    # redundant and, for Qwen3.5's hybrid metadata, can select a coordinator
    # that cannot represent the single scheduler attention group.
    native_transport = os.environ.get("MM_INFER_LLAMA_TRANSPORT") == "native"
    if main_vllm.enable_prefix_caching and not native_transport:
        command.append("--enable-prefix-caching")
    else:
        command.append("--no-enable-prefix-caching")
    # Native sparse Phase3 must observe the canonical commit before the next
    # scheduler step.  vLLM lookahead can submit (step+1) while the previous
    # Domain diff is still committing, which violates the existing ledger
    # identity.  Keep the upstream scheduler unchanged; select its synchronous
    # execution mode only for this backend boundary.
    force_native_sync = (
        native_transport
        and os.environ.get("MM_INFER_LLAMA_SPARSE_MAIN") == "1"
    )
    if main_vllm.async_scheduling and not force_native_sync:
        command.append("--async-scheduling")
    else:
        command.append("--no-async-scheduling")
    # Keep the normal vLLM server unchanged.  Native mode explicitly swaps
    # only the executor so EngineCore and the existing Phase2/Phase3 hooks
    # remain the scheduler and lifecycle owner.
    if native_transport:
        command.extend([
            "--distributed-executor-backend",
            "mm_infer.llama_cpp.executor.LlamaCppExecutor",
        ])
        # Native workers own model execution; vLLM CUDA compilation and graph
        # capture would only add startup cost to the scheduler process.
        command.append("--enforce-eager")
        # Native workers own all model KV state.  The scheduler still needs
        # tokenizer/config metadata, but must not construct Qwen3.5's hybrid
        # attention KV cache (which requires multiple attention groups and is
        # unused by the native executor).
        command.append("--disable-hybrid-kv-cache-manager")
    if main_vllm.speculative.enabled:
        command.extend(
            [
                "--speculative-config",
                json.dumps(
                    {
                        "method": main_vllm.speculative.method,
                        "num_speculative_tokens": (
                            main_vllm.speculative.num_speculative_tokens
                        ),
                        "prompt_lookup_min": main_vllm.speculative.prompt_lookup_min,
                        "prompt_lookup_max": main_vllm.speculative.prompt_lookup_max,
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                ),
            ]
        )
    if config.main.enable_auto_tool_choice:
        command.append("--enable-auto-tool-choice")
        command.extend(["--tool-call-parser", config.main.tool_call_parser])

    env = os.environ.copy()
    env["MM_INFER_ACCELERATION_MODE"] = config.runtime.acceleration_mode
    if config.runtime.acceleration_mode == "optimized":
        env["MM_INFER_PHASE1_ASYNC_DISPATCH"] = "1"
        env["MM_INFER_PHASE1_GPU_FUSION"] = "1"
    env.update(configured_environment(config))
    env["VLLM_USE_V1"] = "1" if config.policy.vllm.use_v1 else "0"
    env["MM_INFER_PHASE2_SCHEDULER_TARGET_FENCE"] = (
        "1" if config.policy.prefill_alignment.mode == "target_fence" else "0"
    )
    env["CUDA_VISIBLE_DEVICES"] = os.getenv(
        "MM_INFER_LLAMA_NATIVE_VISIBLE_DEVICES",
        config.vllm.main.cuda_visible_devices,
    ) if os.environ.get("MM_INFER_LLAMA_TRANSPORT") == "native" else config.vllm.main.cuda_visible_devices
    env["PATH"] = f"{VENV_BIN}:{env.get('PATH', '')}".rstrip(":")
    env["PYTHONPATH"] = f"{SRC_ROOT}:{PROJECT_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    if os.environ.get("MM_INFER_LLAMA_TRANSPORT") == "native":
        # Native Phase3 performs explicit cross-tokenizer conversion; the
        # dual-vLLM startup gate must not reject that supported mode.
        env["MM_INFER_PHASE3_CROSSTOKEN"] = "1"
        # The static config may carry the legacy shared-tokenizer label used
        # by the dual-vLLM service.  Native Phase3 owns the actual Main
        # tokenizer locally; use that identity for the lifecycle check while
        # the converter handles Main<->Domain token mapping.
        # Gateway request IDs use the Main namespace.  Native Main owns the
        # in-process Base/Domain workers, so those requests must still enter
        # the collaboration lifecycle.
        env["MM_INFER_PHASE1_NATIVE_ROUTE_ALL"] = "1"
        # Keep EngineCore in the same process as the native executor. This is
        # the validated benchmark mode and avoids an extra scheduler IPC hop.
        env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        # The Phase3 FM-index extension is imported by the assigner inside
        # EngineCore, so the child process needs its module directory too.
        fmgate_dir = Path(os.environ.get(
            "MM_INFER_PHASE3_FMGATE_DIR",
            str(PROJECT_ROOT / "tokenizer_assets" / "phase3_scripts" / "revfm")))
        fallback_fmgate_dir = Path(
            "/root/my_project/phase3-code/jmuse-fusion/tokenizer_assets/"
            "phase3_scripts/revfm")
        if not any(fmgate_dir.glob("fmgate*.so")) and fallback_fmgate_dir.is_dir():
            fmgate_dir = fallback_fmgate_dir
        env["PYTHONPATH"] = f"{fmgate_dir}:{env['PYTHONPATH']}"
    env["MM_INFER_PHASE1_PROJECT_ROOT"] = str(PROJECT_ROOT)
    env["MM_INFER_PHASE1_LIFECYCLE_HOOK"] = "1"
    env["MM_INFER_PHASE1_DISPATCH_HOOK"] = "1"
    env["MM_INFER_PHASE1_MAIN_HOOK"] = "1"
    env["MM_INFER_PHASE1_COMMIT_HOOK"] = "1"
    env["MM_INFER_PHASE1_DOMAIN_DATA_PLANE_TARGET"] = (
        args.domain_target or selected_domain.endpoint
    )
    env["MM_INFER_CONTROL_PLANE_TARGET"] = args.control_plane_target or (
        f"{config.internal_services.control_plane.bind.host}:"
        f"{config.internal_services.control_plane.bind.port}"
    )
    if os.environ.get("MM_INFER_LLAMA_TRANSPORT") == "native":
        # NativePhase23Backend owns the DomainRuntime in-process; do not make
        # lifecycle cleanup call the external ControlPlane that start.sh
        # intentionally omits in the native service topology.
        env["MM_INFER_CONTROL_PLANE_TARGET"] = ""
    env["MM_INFER_PHASE1_DOMAIN_RPC_TIMEOUT_MS"] = str(
        config.runtime.domain_rpc_timeout_ms
    )
    env["MM_INFER_PHASE1_DIFF_TIMEOUT_MS"] = str(config.runtime.diff_timeout_ms)
    env["MM_INFER_PHASE1_FUSION_WEIGHT"] = str(config.runtime.fusion_weight)
    env["MM_INFER_PHASE1_TOKENIZER_ID"] = config.runtime.tokenizer_id
    if os.environ.get("MM_INFER_LLAMA_TRANSPORT") == "native":
        env["MM_INFER_PHASE1_TOKENIZER_ID"] = serve_model_path
    env["MM_INFER_PHASE1_MODEL_NAME"] = config.main.served_model_name
    env["MM_INFER_CONTROL_PLANE_MODEL_NAME"] = selected_domain.model_name
    env["MM_INFER_PHASE1_DOMAIN_ID"] = selected_domain.service_id
    env["MM_INFER_PHASE1_MAX_MODEL_LEN"] = str(config.vllm.main.max_model_len)
    env["MM_INFER_PHASE1_PROTOCOL_VERSION"] = str(config.runtime.protocol_version)
    env["MM_INFER_PHASE2_SPECULATIVE_ENABLED"] = (
        "1" if main_vllm.speculative.enabled else "0"
    )
    prompt_view = config.prompt_view
    marker_token_ids = _encode_prompt_view_marker(
        config.native.main.tokenizer.path if config.native else config.main.model_path,
        prompt_view.omission_marker,
    )
    env["MM_INFER_PHASE2_DOMAIN_CONTEXT_LIMIT"] = str(
        selected_domain.context_limit
    )
    env["MM_INFER_PHASE2_PROMPT_VIEW_POLICY"] = prompt_view.policy
    env["MM_INFER_PHASE2_PROMPT_VIEW_POLICY_VERSION"] = str(
        prompt_view.policy_version
    )
    env["MM_INFER_PHASE2_PROMPT_VIEW_HEAD_TOKENS"] = str(prompt_view.head_tokens)
    env["MM_INFER_PHASE2_GENERATION_RESERVE_CAP"] = str(
        prompt_view.generation_reserve_cap
    )
    env["MM_INFER_PHASE2_SAFETY_MARGIN_TOKENS"] = str(
        prompt_view.safety_margin_tokens
    )
    env["MM_INFER_PHASE2_OMISSION_MARKER"] = prompt_view.omission_marker
    env["MM_INFER_PHASE2_OMISSION_MARKER_TOKEN_IDS"] = ",".join(
        str(token_id) for token_id in marker_token_ids
    )
    env["MM_INFER_PHASE2_OVERFLOW_BEHAVIOR"] = prompt_view.overflow_behavior
    subquery = config.subquery
    env["MM_INFER_PHASE2_SUBQUERY_ENABLED"] = "1" if subquery.enabled else "0"
    env["MM_INFER_PHASE2_SUBQUERY_WINDOW_TOKENS"] = str(
        subquery.window_tokens
    )
    env["MM_INFER_PHASE2_SUBQUERY_MIN_RECENT_TOKENS"] = str(
        subquery.min_recent_generated_tokens
    )
    env["MM_INFER_PHASE2_SUBQUERY_ROLLOVER_MARGIN_TOKENS"] = str(
        subquery.rollover_margin_tokens
    )
    env["MM_INFER_PHASE2_SUBQUERY_HARD_GUARD"] = str(
        subquery.hard_next_token_guard
    )
    env["MM_INFER_PHASE2_SUBQUERY_MAX_COUNT"] = str(subquery.max_subqueries)
    env["MM_INFER_PHASE2_SUBQUERY_RPC_RETRY_ATTEMPTS"] = str(
        subquery.rpc_retry_attempts
    )
    env["MM_INFER_PHASE1_PREFIX_CACHE_ENABLED"] = (
        "1" if main_vllm.enable_prefix_caching else "0"
    )
    if routing_policy.prefix_cache_from_scheduler or args.prefix_cache_from_scheduler:
        env["MM_INFER_PHASE1_PREFIX_CACHE_FROM_SCHEDULER"] = "1"
    if args.force_external_cached_tokens:
        env["MM_INFER_PHASE1_FORCE_EXTERNAL_CACHED_TOKENS"] = (
            args.force_external_cached_tokens
        )
    if args.force_external_cached_tokens_default >= 0:
        env["MM_INFER_PHASE1_FORCE_EXTERNAL_CACHED_TOKENS_DEFAULT"] = str(
            args.force_external_cached_tokens_default
        )
    if args.trace_path:
        env["MM_INFER_PHASE1_TRACE_PATH"] = args.trace_path
    if important_log_path := os.getenv("MM_INFER_PHASE1_IMPORTANT_LOG_PATH"):
        env["MM_INFER_PHASE1_IMPORTANT_LOG_PATH"] = important_log_path
    if args.domain_route_prompt_prefix_token_ids:
        env["MM_INFER_PHASE1_DOMAIN_ROUTE_PROMPT_PREFIX_TOKEN_IDS"] = (
            args.domain_route_prompt_prefix_token_ids
        )
    if routing_policy.skip_domain_route_prefix_check or args.skip_domain_route_prefix_check:
        env["MM_INFER_PHASE1_DOMAIN_ROUTE_SKIP_PREFIX_CHECK"] = "1"

    enabled_hooks = {
        key
        for key, value in env.items()
        if key.startswith("MM_INFER_PHASE1_")
        and key.endswith("_HOOK")
        and value == "1"
    }
    try:
        runtime_identity = build_runtime_identity(
            report=install_report,
            role="main",
            acceleration_mode=config.runtime.acceleration_mode,
            async_scheduling=main_vllm.async_scheduling,
            enabled_hooks=enabled_hooks,
            speculative_enabled=main_vllm.speculative.enabled,
        )
    except ValueError as exc:
        raise SystemExit(f"Main startup rejected: {exc}") from exc

    if args.once:
        print(
            json.dumps(
                {
                    "entrypoint": "main-api",
                    "command": command,
                    "resolved_max_num_batched_tokens": max_num_batched_tokens,
                    "resolved_max_num_seqs": max_num_seqs,
                    "env": {
                        key: env[key]
                        for key in sorted(env)
                        if key.startswith("MM_INFER_PHASE1_")
                        or key.startswith("MM_INFER_PHASE2_")
                        or key == "MM_INFER_ACCELERATION_MODE"
                        or key == "MM_INFER_CONTROL_PLANE_TARGET"
                        or key == "MM_INFER_CONTROL_PLANE_MODEL_NAME"
                        or key == "CUDA_VISIBLE_DEVICES"
                        or key == "HF_HOME"
                        or key == "VLLM_USE_V1"
                        or key == "VLLM_ENABLE_V1_MULTIPROCESSING"
                        or key == "MM_INFER_LLAMA_TRANSPORT"
                        or key == "MM_INFER_LLAMA_SPARSE_MAIN"
                        or key.startswith("MM_INFER_LLAMA_NATIVE_")
                        or key in {
                            "MM_INFER_LLAMA_BASE_TOKENIZER",
                            "MM_INFER_LLAMA_DOMAIN_TOKENIZER",
                            "MM_INFER_LLAMA_MAIN_CONTEXT",
                            "MM_INFER_LLAMA_MAIN_SEQUENCES",
                            "MM_INFER_LLAMA_RPC_THREADS",
                            "MM_INFER_PHASE3_ASSIGNER_INDEX",
                            "MM_INFER_PHASE3_CROSSTOKEN",
                        }
                        or key == "PATH"
                    },
                    "service_id": config.main.service_id,
                    "model_name": config.main.model_name,
                    "port": args.port if args.port > 0 else config.main.port,
                    "runtime_identity": runtime_identity.as_dict(),
                },
                ensure_ascii=True,
                sort_keys=True,
            )
        )
        return 0

    write_important_log(
        "startup",
        mode="main",
        acceleration_mode=config.runtime.acceleration_mode,
        runtime_identity=runtime_identity.as_dict(),
        async_dispatch=env.get("MM_INFER_PHASE1_ASYNC_DISPATCH", "0"),
        domain_endpoint=env.get("MM_INFER_PHASE1_DOMAIN_DATA_PLANE_TARGET", ""),
        control_plane_endpoint=env.get("MM_INFER_CONTROL_PLANE_TARGET", ""),
        rpc_timeout_ms=env.get("MM_INFER_PHASE1_DOMAIN_RPC_TIMEOUT_MS", ""),
        trace_path=env.get("MM_INFER_PHASE1_TRACE_PATH", ""),
        important_log_path=env.get("MM_INFER_PHASE1_IMPORTANT_LOG_PATH", ""),
    )
    subprocess.run(command, check=True, env=env, cwd=PROJECT_ROOT)
    return 0


def _validate_main_startup_profile(
    *,
    config: object,
    max_num_batched_tokens: int,
    max_num_seqs: int,
) -> None:
    errors: list[str] = []
    gpu_memory_utilization = float(config.vllm.main.gpu_memory_utilization)

    if max_num_batched_tokens <= 0:
        errors.append("resolved max_num_batched_tokens must be positive")
    if max_num_seqs <= 0:
        errors.append("resolved max_num_seqs must be positive")
    if config.vllm.main.max_model_len <= 0:
        errors.append("main.vllm.max_model_len must be positive")
    if not 0.0 < gpu_memory_utilization <= 1.0:
        errors.append("main.gpu_memory_utilization must be within (0, 1]")
    if max_num_batched_tokens < max_num_seqs:
        errors.append(
            "resolved max_num_batched_tokens must be >= resolved max_num_seqs"
        )

    model_profile_hint = (
        f"{config.main.model_name} {config.main.model_path.name}"
    ).lower()
    if "4b" in model_profile_hint and gpu_memory_utilization < 0.20:
        errors.append(
            "main.gpu_memory_utilization below 0.20 is rejected for the formal "
            "4B Main profile because it can fail only after long vLLM startup; "
            "raise it to >= 0.20 or switch to a smaller dev profile"
        )

    if errors:
        raise SystemExit(
            "invalid Main startup profile:\n- " + "\n- ".join(errors)
        )


if __name__ == "__main__":
    raise SystemExit(main())
