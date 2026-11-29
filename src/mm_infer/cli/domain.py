from __future__ import annotations

import argparse
import json
import signal
import os
import time
from pathlib import Path

from mm_infer.config import default_domain_index, load_config, select_domain
from mm_infer.control_plane import GrpcControlPlaneClient
from mm_infer.domain import (
    DualLogitsDeltaDomainRunner,
    DualVllmDomainRunner,
    DualVllmTrigger,
    DomainRuntime,
    TraceBridgeDomainRunner,
    TraceFileLogitsForwardTrigger,
)

from .common import PROJECT_ROOT, configured_environment, configured_path
from mm_infer.domain.runner import DomainRunner
from mm_infer.domain.resident_candidate_runner import ResidentCandidateTrigger
from mm_infer.domain.tokenizer_guardrails import (
    check_sparse_diff_tokenizer_compatibility,
    check_tokenizer_compatibility,
    infer_vocab_size,
    load_special_token_ids,
)
from mm_infer.grpc import RunningDomainDataPlaneServer
from mm_infer.observability import write_important_log
from mm_infer.vllm_bridge.install_contract import (
    VllmInstallContractReport,
    validate_vllm_install_contract,
    VllmInstallContractError,
)
from mm_infer.vllm_bridge.runtime_identity import DOMAIN_HOOKS, build_runtime_identity


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cooperative inference Domain service entrypoint."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to the inference configuration YAML.",
    )
    parser.add_argument(
        "--domain-index",
        type=int,
        default=-1,
        help="Select domain configuration by index.",
    )
    parser.add_argument(
        "--domain-model-name",
        default="",
        help="Select domain configuration by model name.",
    )
    parser.add_argument(
        "--active-domain",
        default="",
        help="Select active Domain by catalog key, model name, or service id.",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Print resolved domain configuration as JSON.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind the DomainDataPlane gRPC server.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Port to bind the DomainDataPlane gRPC server. Default 0 keeps config endpoint port.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Start the server and exit immediately after printing target.",
    )
    parser.add_argument(
        "--validate-runner",
        action="store_true",
        help="Validate runner/model compatibility without loading models or binding ports.",
    )
    parser.add_argument(
        "--control-plane-target",
        default="",
        help="Optional control-plane gRPC target to register this domain with after start.",
    )
    parser.add_argument(
        "--model-version",
        default="",
        help="Diagnostic model version override used for control-plane registration.",
    )
    parser.add_argument(
        "--runner",
        choices=("passive", "trace-bridge", "dual-trace-delta", "dual-vllm"),
        default="",
        help=(
            "Diagnostic backend override. Standard startup uses "
            "vllm.local_domain.runner. "
            "'dual-trace-delta' computes sparse delta from base/domain trace files. "
            "'dual-vllm' loads both base and domain models, computes delta = domain - base."
        ),
    )
    parser.add_argument(
        "--trace-path",
        default="",
        help=(
            "Domain logits_capture JSONL path. Required for trace-bridge."
        ),
    )
    parser.add_argument(
        "--base-trace-path",
        default="",
        help="Base logits_capture JSONL path for --runner=dual-trace-delta.",
    )
    parser.add_argument(
        "--domain-trace-path",
        default="",
        help="Domain logits_capture JSONL path for --runner=dual-trace-delta.",
    )
    parser.add_argument(
        "--domain-model",
        default="",
        help="Override Domain model path used by --runner=dual-vllm.",
    )
    parser.add_argument(
        "--domain-capture-top-k",
        type=int,
        default=0,
        help="Override diagnostic logits capture size (default: 128).",
    )
    parser.add_argument(
        "--base-model",
        default="",
        help="Override base model path for --runner=dual-vllm.",
    )
    parser.add_argument(
        "--phase3-kv-commit-write",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow physical KV relocation on Phase 3 commits (default: config, or off).",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(configured_path(args.config))
    os.environ.update(configured_environment(config))
    os.environ["MM_INFER_PHASE2_SCHEDULER_TARGET_FENCE"] = (
        "1" if config.policy.prefill_alignment.mode == "target_fence" else "0"
    )
    domain_index = args.domain_index if args.domain_index >= 0 else default_domain_index(config)
    try:
        domain = select_domain(
            config,
            domain_index=domain_index,
            domain_model_name=args.domain_model_name,
            active_domain=args.active_domain,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not args.runner:
        local_vllm = config.vllm.local_domain
        args.runner = local_vllm.runner if local_vllm is not None else "passive"
    model_version = args.model_version or domain.model_version
    local_vllm = config.vllm.local_domain
    kv_commit_write = (
        args.phase3_kv_commit_write
        if args.phase3_kv_commit_write is not None
        else local_vllm.phase3_kv_commit_write if local_vllm is not None else False
    )
    payload = {
        "entrypoint": "domain-service",
        "config_path": str(config.source_path),
        "domain_index": config.domains.index(domain),
        "active_domain": domain.key,
        "service_id": domain.service_id,
        "model_name": domain.model_name,
        "description": domain.description,
        "active_by_default": domain.active_by_default,
        "endpoint": domain.endpoint,
        "health_service": domain.health_service,
        "base_model_path": str(domain.base_model_path),
        "domain_model_path": str(domain.domain_model_path),
        "protocol_version": config.runtime.protocol_version,
        "tokenizer_id": config.runtime.tokenizer_id,
        "control_plane_target": args.control_plane_target,
        "model_version": model_version,
        "runner": args.runner,
        "phase3_kv_commit_write": kv_commit_write,
        "trace_path": _resolve_trace_path(args),
        "status": "config_loaded",
    }
    if args.print_json:
        print(json.dumps(payload, ensure_ascii=True, sort_keys=True))
        return 0
    if args.validate_runner:
        _validate_sparse_diff_token_spaces(args=args, config=config, domain=domain)
        install_report = _validate_vllm_contract_for_runner(
            args.runner,
            acceleration_mode=config.runtime.acceleration_mode,
        )
        if install_report is not None:
            payload["runtime_identity"] = build_runtime_identity(
                report=install_report,
                role="domain",
                acceleration_mode=config.runtime.acceleration_mode,
                async_scheduling=False,
                enabled_hooks=(
                    DOMAIN_HOOKS
                    if config.runtime.acceleration_mode == "optimized"
                    else set()
                ),
            ).as_dict()
        payload["status"] = "runner_validated"
        print(json.dumps(payload, ensure_ascii=True, sort_keys=True))
        return 0

    endpoint_host, endpoint_port = _parse_host_port(domain.endpoint)
    bind_host = args.host or endpoint_host
    bind_port = args.port if args.port > 0 else endpoint_port
    install_report = _validate_vllm_contract_for_runner(
        args.runner,
        acceleration_mode=config.runtime.acceleration_mode,
    )
    runtime_identity = None
    if install_report is not None:
        try:
            runtime_identity = build_runtime_identity(
                report=install_report,
                role="domain",
                acceleration_mode=config.runtime.acceleration_mode,
                async_scheduling=False,
                enabled_hooks=(
                    DOMAIN_HOOKS
                    if config.runtime.acceleration_mode == "optimized"
                    else set()
                ),
            )
        except ValueError as exc:
            raise SystemExit(f"Domain startup rejected: {exc}") from exc
        payload["runtime_identity"] = runtime_identity.as_dict()
        print(
            "Domain runtime identity: "
            + json.dumps(runtime_identity.as_dict(), ensure_ascii=True, sort_keys=True),
            flush=True,
        )
        write_important_log(
            "startup",
            mode="domain",
            runtime_identity=runtime_identity.as_dict(),
        )
    runner = _build_runner(args=args, config=config, domain=domain)

    # Preload models eagerly so Domain is ready before Main sends RPCs
    if runner is not None and hasattr(runner, "preload"):
        print("Domain: preloading models...", flush=True)
        runner.preload()
        print("Domain: models loaded, ready to serve.", flush=True)
        _write_domain_worker_status(config=config, runner=runner)

    # Determine vocab_size: use config value if available, otherwise load from tokenizer.
    vocab_size = getattr(config.runtime, "vocab_size", None)
    if vocab_size is None:
        vocab_size = infer_vocab_size(domain.domain_model_path) or 248044

    runtime = DomainRuntime(
        domain_id=domain.service_id,
        tokenizer_id=config.runtime.tokenizer_id,
        vocab_size=vocab_size,
        block_size=4,
        protocol_version=config.runtime.protocol_version,
        max_model_len=_local_vllm(config).model.max_model_len,
        runner=runner,
        target_alignment_timeout_ms=config.policy.prefill_alignment.timeout_ms,
    )
    server = RunningDomainDataPlaneServer(
        runtime=runtime,
        host=bind_host,
        port=bind_port,
    )
    server.start()
    if args.control_plane_target:
        client = GrpcControlPlaneClient(args.control_plane_target, timeout_s=5.0)
        try:
            response = client.register_domain(
                protocol_version=config.runtime.protocol_version,
                service_id=domain.service_id,
                model_name=domain.model_name,
                model_version=model_version,
                endpoint=server.target,
                context_limit=_local_vllm(config).model.max_model_len,
                tokenizer_id=config.runtime.tokenizer_id,
                capabilities=list(domain.capabilities),
                health_service=server.target,
                model_path=str(domain.domain_model_path),
                main_model=domain.main_model,
                diff_base_model=domain.diff_base_model,
                domain_model=domain.domain_model,
            )
        finally:
            client.close()
        if not bool(response.get("accepted")):
            server.stop()
            raise SystemExit(
                "control-plane registration rejected: "
                f"{response.get('error_code') or 'unknown'}"
            )
    print(
        "Formalized Domain service started: "
        f"service_id={payload['service_id']} "
        f"model={payload['model_name']} "
        f"target={server.target}",
        flush=True,
    )
    if args.once:
        server.stop()
        return 0

    shutdown_signal = 0

    def _shutdown(signum: int, frame: object) -> None:
        nonlocal shutdown_signal
        shutdown_signal = signum
        server.request_shutdown()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        shutdown_signal = signal.SIGINT
    finally:
        server.stop()
    if shutdown_signal:
        print(f"Received signal {shutdown_signal}, shutdown complete.", flush=True)
    return 0


def _parse_host_port(value: str) -> tuple[str, int]:
    if ":" not in value:
        raise ValueError(f"invalid host:port value: {value}")
    host, port = value.rsplit(":", 1)
    return host, int(port)


def _write_domain_worker_status(*, config: object, runner: object) -> None:
    raw_path = os.getenv("MM_INFER_PHASE1_DOMAIN_STATUS_PATH", "").strip()
    if not raw_path:
        return
    trigger = getattr(runner, "trigger", None)
    status_fn = getattr(trigger, "worker_status", None)
    status = status_fn() if callable(status_fn) else {"implementation": "baseline"}
    payload = {
        "acceleration_mode": config.runtime.acceleration_mode,
        **status,
    }
    path = Path(raw_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _validate_vllm_contract_for_runner(
    runner: str,
    *,
    acceleration_mode: str = "baseline",
) -> VllmInstallContractReport | None:
    if runner != "dual-vllm":
        return None
    if acceleration_mode == "optimized" and runner != "dual-vllm":
        raise SystemExit(
            "Domain startup rejected: optimized acceleration requires dual-vllm runner"
        )
    try:
        return validate_vllm_install_contract(
            require_resident_logits_hook=acceleration_mode == "optimized"
        )
    except VllmInstallContractError as exc:
        raise SystemExit(f"Domain startup rejected: {exc}") from exc


def _build_runner(*, args: argparse.Namespace, config: object, domain: object) -> DomainRunner | None:
    _validate_sparse_diff_token_spaces(args=args, config=config, domain=domain)
    if args.runner == "passive":
        return None
    local_vllm = _local_vllm(config)
    domain_max_model_len = local_vllm.model.max_model_len
    trace_path = _resolve_trace_path(args)
    if args.runner == "trace-bridge":
        if not trace_path:
            raise SystemExit("--trace-path is required when --runner=trace-bridge")
        return TraceBridgeDomainRunner(trace_path=trace_path)
    if args.runner == "dual-trace-delta":
        if not args.base_trace_path or not args.domain_trace_path:
            raise SystemExit(
                "--base-trace-path and --domain-trace-path are required "
                "when --runner=dual-trace-delta"
            )
        tokenizer_compatibility = _tokenizer_compatibility(config=config, domain=domain)
        _raise_for_union_incompatible(config=config, result=tokenizer_compatibility)
        return DualLogitsDeltaDomainRunner(
            base_trigger=TraceFileLogitsForwardTrigger(
                trace_path=args.base_trace_path
            ),
            domain_trigger=TraceFileLogitsForwardTrigger(
                trace_path=args.domain_trace_path
            ),
            max_model_len=domain_max_model_len,
            tfs_z=config.runtime.tfs_z,
            entropy_guardrail_log_ratio=(
                config.runtime.entropy_guardrail_log_ratio
            ),
            excluded_special_token_ids=(
                load_special_token_ids(domain.domain_model_path)
                if config.runtime.exclude_special_tokens
                else set()
            ),
            excluded_control_token_ids=set(config.runtime.control_token_ids)
            if config.runtime.exclude_control_tokens
            else set(),
            tokenizer_compatible=tokenizer_compatibility.compatible,
        )
    if args.runner == "dual-vllm":
        # Dual vLLM runner: base model + domain model
        base_model_path = args.base_model or str(domain.base_model_path)
        domain_model_path = args.domain_model or str(domain.domain_model_path)

        top_k = (
            args.domain_capture_top_k
            if args.domain_capture_top_k > 0
            else 128
        )

        trace_path = trace_path or "/tmp/mm-infer-alpha/domain-dual-trace.jsonl"
        tokenizer_compatibility = _tokenizer_compatibility(
            config=config,
            domain=domain,
            base_model_path=base_model_path,
            domain_model_path=domain_model_path,
        )
        _raise_for_union_incompatible(config=config, result=tokenizer_compatibility)

        _p3 = os.environ.get("MM_INFER_PHASE3_CROSSTOKEN") == "1"
        local_config = config.vllm.local_domain
        kv_commit_write = getattr(args, "phase3_kv_commit_write", None)
        if kv_commit_write is None:
            kv_commit_write = (
                local_config.phase3_kv_commit_write
                if local_config is not None else False
            )
        trigger_type = (
            ResidentCandidateTrigger
            if _p3 or config.runtime.acceleration_mode == "optimized"
            else DualVllmTrigger
        )
        _tw = int(os.environ.get("MM_INFER_PHASE3_TREE_WIDTH", "4"))
        _td = int(os.environ.get("MM_INFER_PHASE3_TREE_DEPTH", "4"))
        _spec_kwargs = dict(
            speculative_enabled=config.vllm.main.speculative.enabled,
            speculative_method=config.vllm.main.speculative.method,
            num_speculative_tokens=(
                config.vllm.main.speculative.num_speculative_tokens
            ),
            prompt_lookup_min=config.vllm.main.speculative.prompt_lookup_min,
            prompt_lookup_max=config.vllm.main.speculative.prompt_lookup_max,
        )
        if _p3:
            # Fixed native capture uses BFS depth groups. Runtime compact
            # branch-major trees may use dynamic graph modes instead.
            # Never substitute runtime compact choices into this capture tree.
            _spec_kwargs.update(
                speculative_enabled=True,
                speculative_method="external_tree",
                num_speculative_tokens=_tw * _td,
                speculative_token_tree=str([
                    tuple([column] + [0] * level)
                    for level in range(_td)
                    for column in range(_tw)
                ]),
            )
        trigger = trigger_type(
            base_model=base_model_path,
            domain_model=domain_model_path,
            trace_path=trace_path,
            capture_logprob_count=top_k,
            max_model_len=domain_max_model_len,
            max_num_seqs=local_vllm.model.max_num_seqs,
            max_num_batched_tokens=local_vllm.model.max_num_batched_tokens,
            base_gpu_memory_utilization=local_vllm.base.gpu_memory_utilization,
            domain_gpu_memory_utilization=local_vllm.model.gpu_memory_utilization,
            base_tensor_parallel_size=local_vllm.base.tensor_parallel_size,
            domain_tensor_parallel_size=local_vllm.model.tensor_parallel_size,
            base_cuda_devices=local_vllm.base.cuda_visible_devices,
            domain_cuda_devices=local_vllm.model.cuda_visible_devices,
            generated_tokens=local_vllm.generated_tokens,
            max_logprobs=local_vllm.model.max_logprobs,
            enforce_eager=local_vllm.model.enforce_eager,
            enable_prefix_caching=local_vllm.model.enable_prefix_caching,
            project_root=PROJECT_ROOT,
            tfs_z=config.runtime.tfs_z,
            entropy_guardrail_log_ratio=config.runtime.entropy_guardrail_log_ratio,
            excluded_special_token_ids=(
                load_special_token_ids(domain_model_path)
                if config.runtime.exclude_special_tokens
                else set()
            ),
            excluded_control_token_ids=(
                set(config.runtime.control_token_ids)
                if config.runtime.exclude_control_tokens
                else set()
            ),
            tokenizer_compatible=tokenizer_compatibility.compatible,
            **(_spec_kwargs if trigger_type is ResidentCandidateTrigger else {}),
        )
        if _p3:
            from mm_infer.domain.phase3_runner import Phase3DomainRunner
            from mm_infer.domain.phase3_setup import Phase3ServiceSetup

            index = os.environ.get("MM_INFER_PHASE3_ASSIGNER_INDEX", "")
            if not index:
                raise SystemExit(
                    "MM_INFER_PHASE3_ASSIGNER_INDEX is required when "
                    "MM_INFER_PHASE3_CROSSTOKEN=1"
                )
            setup = Phase3ServiceSetup(
                main_tokenizer_path=str(config.main.model_path),
                domain_model_path=str(domain_model_path),
                base_model_path=str(base_model_path),
                committer_script=PROJECT_ROOT / os.environ.get(
                    "MM_INFER_PHASE3_COMMITTER_SCRIPT",
                    "tokenizer_assets/phase3_scripts/committer.py",
                ),
                assigner_script=PROJECT_ROOT / os.environ.get(
                    "MM_INFER_PHASE3_ASSIGNER_SCRIPT",
                    "tokenizer_assets/phase3_scripts/revfm/assigner.py",
                ),
                assigner_index=PROJECT_ROOT / index,
                width=_tw,
                depth=_td,
            )
            return Phase3DomainRunner(
                trigger=trigger,
                max_model_len=domain_max_model_len,
                width=_tw,
                depth=_td,
                kv_commit_write=kv_commit_write,
                session_factory=setup.make_session,
                main_token_piece=lambda token_id: setup.main_pieces[int(token_id)],
            )
        return DualVllmDomainRunner(
            trigger=trigger,
            max_model_len=domain_max_model_len,
        )
    raise SystemExit(f"unsupported --runner={args.runner}")


def _resolve_trace_path(args: argparse.Namespace) -> str:
    if args.trace_path:
        return args.trace_path
    return ""


def _local_vllm(config: object):
    local_vllm = config.vllm.local_domain
    if local_vllm is None:
        raise SystemExit("vllm.local_domain is required for a local vLLM runner")
    return local_vllm


def _tokenizer_compatibility(
    *,
    config: object,
    domain: object,
    base_model_path: str | Path | None = None,
    domain_model_path: str | Path | None = None,
):
    return check_tokenizer_compatibility(
        base_model_path=base_model_path or domain.base_model_path,
        domain_model_path=domain_model_path or domain.domain_model_path,
        guardrails=config.guardrails,
    )


def _validate_sparse_diff_token_spaces(
    *, args: argparse.Namespace, config: object, domain: object
) -> None:
    if args.runner not in {"dual-trace-delta", "dual-vllm"}:
        return
    if os.environ.get("MM_INFER_PHASE3_CROSSTOKEN") == "1":
        # Phase 3 cross-tokenizer mode: Main legitimately differs from the
        # domain pair (the converter emits distributions in Main's token IDs
        # after verifying on the domain side). Base<->Model identity stays
        # enforced: the resident trigger and Phase3ServiceSetup both compare
        # their vocabularies at construction.
        print("phase3-crosstoken: main<->{base,domain} token-space gate waived "
              "(domain pair identity still enforced at engine build)", flush=True)
        return
    result = check_sparse_diff_tokenizer_compatibility(
        main_model_path=config.main.model_path,
        base_model_path=getattr(args, "base_model", "") or domain.base_model_path,
        domain_model_path=getattr(args, "domain_model", "") or domain.domain_model_path,
        guardrails=config.guardrails,
    )
    if result.compatible:
        return
    reasons = ", ".join(result.reasons) or "unknown tokenizer/vocab mismatch"
    raise SystemExit(
        "sparse diff requires Main, Base, and Domain to use identical token IDs: "
        f"{reasons}. Use tokenizer-compatible models or set runner.type=passive "
        "in the Domain profile for a no-op smoke test."
    )


def _raise_for_union_incompatible(*, config: object, result: object) -> None:
    del config
    if result.compatible:
        return
    if os.environ.get("MM_INFER_PHASE3_CROSSTOKEN") == "1":
        # Phase 3 exists precisely because Main may use a DIFFERENT
        # tokenizer: the converter emits distributions already expressed in
        # Main's token IDs, while the domain-side Base<->Model pair keeps its
        # own identity (enforced inside the resident trigger and the Phase 3
        # setup). The union sparse-diff guard is a Phase 1/2 requirement.
        print("phase3-crosstoken: main<->domain union guard waived "
              f"(reasons: {', '.join(result.reasons)})", flush=True)
        return
    reasons = ", ".join(result.reasons) or "unknown tokenizer/vocab mismatch"
    raise SystemExit(
        "TFS union sparse diff requires "
        f"compatible tokenizer/vocab: {reasons}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
