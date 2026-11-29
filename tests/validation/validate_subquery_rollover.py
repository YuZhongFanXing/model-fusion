#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from mm_infer.config import SubQueryConfig, load_config, select_domain
from mm_infer.domain.dual_vllm_runner import DualVllmDomainRunner
from mm_infer.domain.resident_candidate_runner import ResidentCandidateTrigger
from mm_infer.domain.runtime import DomainRuntime
from mm_infer.main.commit import make_token_commit_event
from mm_infer.main.lifecycle import MainRequestLifecycleManager, MainRequestOpenInfo
from mm_infer.main.session import MainDataPlaneBatchItem
from mm_infer.main.batch import advance_domain_batch


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate three protocol-v3 SubQuery rollovers on dual-vLLM"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    config = load_config(args.config)
    domain = select_domain(config, active_domain=config.deployment.active_domain)
    local_vllm = config.vllm.local_domain
    if local_vllm is None or local_vllm.runner != "dual-vllm":
        raise SystemExit("validation requires a local dual-vllm Domain")
    os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / config.environment.hf_home))
    os.environ["MM_INFER_PHASE2_SCHEDULER_TARGET_FENCE"] = (
        "1" if config.policy.prefill_alignment.mode == "target_fence" else "0"
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(PROJECT_ROOT / domain.domain_model_path),
        local_files_only=True,
    )
    prompt_token_ids = tokenizer.encode(
        "天然气安全巡检记录。",
        add_special_tokens=False,
    )
    canonical_tokens = tokenizer.encode(
        "压力温度阀门状态正常。",
        add_special_tokens=False,
    )[:4]
    marker_token_ids = tokenizer.encode(
        config.prompt_view.omission_marker,
        add_special_tokens=False,
    )
    if not prompt_token_ids or len(canonical_tokens) != 4:
        raise RuntimeError("local tokenizer did not produce validation tokens")

    trace_path = PROJECT_ROOT / "var/trace/subquery-rollover-validation.jsonl"
    trigger = ResidentCandidateTrigger(
        base_model=str(PROJECT_ROOT / domain.base_model_path),
        domain_model=str(PROJECT_ROOT / domain.domain_model_path),
        trace_path=trace_path,
        capture_logprob_count=128,
        max_model_len=domain.context_limit,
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
        tokenizer_compatible=True,
    )
    runner = DualVllmDomainRunner(trigger=trigger, max_model_len=domain.context_limit)
    runtime = DomainRuntime(
        domain_id=domain.service_id,
        tokenizer_id=config.runtime.tokenizer_id,
        block_size=4,
        protocol_version=3,
        runner=runner,
        target_alignment_timeout_ms=float(
            config.policy.prefill_alignment.timeout_ms
        ),
    )
    subquery = SubQueryConfig(
        enabled=True,
        window_tokens=1,
        min_recent_generated_tokens=1,
        rollover_margin_tokens=0,
        hard_next_token_guard=1,
        max_subqueries=8,
        rpc_retry_attempts=2,
    )
    manager = MainRequestLifecycleManager(
        domain_client=runtime,
        domain_id=domain.service_id,
        block_size=4,
        protocol_version=3,
        domain_context_limit=domain.context_limit,
        prompt_view_config=config.prompt_view,
        omission_marker_token_ids=tuple(marker_token_ids),
        subquery_config=subquery,
    )
    request_id = "m4-three-subquery-rollovers"
    started = time.perf_counter()
    try:
        runner.preload()
        opened = manager.open_request(
            MainRequestOpenInfo(
                request_id=request_id,
                model_name=domain.model_name,
                prompt_token_ids=prompt_token_ids,
                tokenizer_id=config.runtime.tokenizer_id,
                max_completion_tokens=4,
            )
        )
        if not opened.accepted:
            raise RuntimeError(
                f"initial Domain Open failed: {opened.error_code} {opened.error_message}"
            )
        session = manager.session_for(request_id)
        assert session is not None
        first = advance_domain_batch(
            [
                MainDataPlaneBatchItem(
                    session,
                    request_id,
                    1,
                    1,
                    len(prompt_token_ids),
                    True,
                )
            ]
        )[request_id]
        if first.error_code is not None:
            raise RuntimeError(f"initial target failed: {first.error_message}")

        for step_id, token_id in enumerate(canonical_tokens[:3], start=1):
            event = make_token_commit_event(
                request_id=request_id,
                token_ids=[token_id],
                step_id=step_id,
                dispatch_id=step_id,
                tokens_to_advance=1,
            )
            result = advance_domain_batch(
                [
                    MainDataPlaneBatchItem(
                        session,
                        request_id,
                        step_id + 1,
                        step_id + 1,
                        1,
                        True,
                        event,
                    )
                ]
            )[request_id]
            if result.error_code is not None:
                raise RuntimeError(
                    f"rollover target failed: {result.error_code} {result.error_message}"
                )

        final_event = make_token_commit_event(
            request_id=request_id,
            token_ids=[canonical_tokens[-1]],
            step_id=4,
            dispatch_id=4,
            tokens_to_advance=1,
        )
        terminal = session.finish_with_commit(final_event, finish_reason="finished")
        if not terminal.completed:
            raise RuntimeError(
                f"terminal commit failed: {terminal.error_code} {terminal.error_message}"
            )
        domain_record = runtime.terminal_requests[request_id]
        expected = tuple(canonical_tokens)
        if session.canonical_output_token_ids != expected:
            raise RuntimeError("Main canonical ledger lost or duplicated output tokens")
        if domain_record.canonical_output_token_ids != expected:
            raise RuntimeError("Domain handoff ledger lost or duplicated output tokens")
        if len(session.rollover_records) != 3:
            raise RuntimeError("validation did not cross exactly three rollovers")

        payload = {
            "schema_version": 1,
            "validated_at": datetime.now(timezone.utc).isoformat(),
            "config": str(args.config),
            "request_id": request_id,
            "status": "passed",
            "elapsed_s": time.perf_counter() - started,
            "prompt_size": len(prompt_token_ids),
            "canonical_token_count": len(expected),
            "rollover_count": len(session.rollover_records),
            "rollover_canonical_indices": [
                record.canonical_index for record in session.rollover_records
            ],
            "main_ledger_hash": session.canonical_output_hash,
            "domain_ledger_token_count": domain_record.canonical_index,
            "workers": trigger.worker_status()["workers"],
        }
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True)
                + "\n",
                encoding="utf-8",
            )
        print(json.dumps(payload, ensure_ascii=True, sort_keys=True))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
