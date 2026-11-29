"""Smoke the formal Phase 3 Domain Service over its gRPC protocol."""

from __future__ import annotations

import argparse
from pathlib import Path

from mm_infer.cli.phase3_vllm_backend_probe import _atomic_json
from mm_infer.grpc import GrpcDomainDataPlaneClient
from mm_infer.protocol import (
    CommitTokensMessage,
    MainToDomainStepMessage,
    OpenRequestMessage,
    make_prefix_cache_report,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("--domain-id", required=True)
    parser.add_argument("--main-tokenizer", required=True)
    parser.add_argument("--tokenizer-id", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.main_tokenizer, local_files_only=True, trust_remote_code=True
    )
    prompt_ids = list(
        tokenizer.encode("Explain shale gas permeability briefly.", add_special_tokens=False)
    )
    client = GrpcDomainDataPlaneClient(args.target, timeout_s=600)
    try:
        first = client.open_request(
            OpenRequestMessage(
                1, "phase3-service-a", args.domain_id, "domain", prompt_ids,
                args.tokenizer_id,
            )
        )
        second = client.open_request(
            OpenRequestMessage(
                1, "phase3-service-b", args.domain_id, "domain", prompt_ids,
                args.tokenizer_id,
            )
        )
        if not first.accepted or second.accepted:
            raise RuntimeError("Phase 3 single-active admission contract failed")
        cache = make_prefix_cache_report(
            service_id="main",
            request_id="phase3-service-a",
            prompt_token_ids=prompt_ids,
            tokenizer_id=args.tokenizer_id,
            block_size=4,
            prefix_cache_enabled=False,
            num_local_cached_tokens=0,
        )
        step = client.run_step(
            MainToDomainStepMessage(
                1, "phase3-service-a", 1, args.domain_id, 1, 0, 1, 0,
                True, True, True, cache,
            )
        )
        if step.error_code:
            raise RuntimeError(
                f"Phase 3 RunStep failed: {step.error_code}: {step.error_message}"
            )
        dist = step.sparse_main_vocab_dist
        if dist is None or not dist.token_ids:
            raise RuntimeError("Phase 3 service did not return a dual distribution")
        candidates = [
            (score, token_id)
            for score, token_id in zip(
                dist.domain_logprobs, dist.token_ids, strict=True
            )
            if token_id not in set(tokenizer.all_special_ids)
        ]
        selected = max(candidates)[1]
        ack = client.commit_tokens(
            CommitTokensMessage(
                1, "phase3-service-a", 1, args.domain_id, [selected], True
            )
        )
        result = {
            "mode": "phase3_formal_domain_service_single_stream_smoke",
            "first_open_accepted": first.accepted,
            "second_open_accepted": second.accepted,
            "second_open_error": second.error_message,
            "payload_token_count": len(dist.token_ids),
            "domain_logprob_count": len(dist.domain_logprobs),
            "base_logprob_count": len(dist.base_logprobs),
            "forward_count": dist.forward_count,
            "work": dist.work.as_dict() if dist.work is not None else None,
            "selected_main_token_id": selected,
            "commit_finished": ack.finished,
            "committed_domain_token_ids": list(ack.committed_token_ids),
            "round_depth": dist.round_depth,
            "reached_max_depth": dist.reached_max_depth,
            "committer_seconds": dist.committer_seconds,
            "assigner_seconds": dist.assigner_seconds,
            "tree_forward_seconds": dist.tree_forward_seconds,
            "payload_ready_seconds": dist.payload_ready_seconds,
            "wasted_forwards": ack.wasted_forwards,
            "rebuild_events": ack.rebuild_events,
        }
    finally:
        client.close()

    destination = Path(args.output)
    _atomic_json(destination, result)
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
