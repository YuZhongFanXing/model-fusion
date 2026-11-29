#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from mm_infer.main import (
    StaticSparseDiffProvider,
    build_verification_fusion_contexts,
)
from mm_infer.protocol import (
    CanonicalIdentity,
    PromptViewIdentity,
    SparseDiff,
    VerificationDiffBundle,
    VerificationDiffPosition,
    VerificationPositionKind,
    stable_token_sequence_hash,
)
from mm_infer.vllm_bridge.gpu_fusion import apply_sparse_diffs_to_tensor


def _diff(token_id: int) -> SparseDiff:
    return SparseDiff(
        mode="tfs_corrected_delta",
        score_space="log_probs",
        token_ids=[token_id],
        deltas=[4.0],
        mask_token_count=1,
        payload_bytes=8,
    )


def _bundle(
    *,
    request_id: str,
    proposal: tuple[int, ...],
    winning_tokens: tuple[int, ...],
) -> VerificationDiffBundle:
    return VerificationDiffBundle(
        canonical=CanonicalIdentity(
            PromptViewIdentity(request_id, 0, 0, "spec-validation-view"),
            0,
        ),
        dispatch_id=1,
        proposal_token_ids=proposal,
        proposal_hash=stable_token_sequence_hash(proposal),
        positions=tuple(
            VerificationDiffPosition(
                position_index=index,
                position_kind=(
                    VerificationPositionKind.BONUS
                    if index == len(proposal)
                    else VerificationPositionKind.TARGET
                ),
                prefix_hash=stable_token_sequence_hash(proposal[:index]),
                sparse_diff=_diff(token_id),
            )
            for index, token_id in enumerate(winning_tokens)
        ),
    )


def _run_case(
    *,
    name: str,
    proposal: tuple[int, ...],
    winning_tokens: tuple[int, ...],
    expected: list[int],
) -> dict[str, object]:
    from vllm.v1.sample.rejection_sampler import RejectionSampler, rejection_sample

    device = torch.device("cuda")
    logits = torch.zeros(
        (len(proposal) + 1, 8),
        dtype=torch.float32,
        device=device,
    )
    request_id = f"m7-{name}"
    contexts = build_verification_fusion_contexts(
        request_ids=[request_id],
        tokens_to_advance_by_request={request_id: len(proposal) + 1},
        proposals_by_request={request_id: proposal},
        num_draft_tokens=[len(proposal)],
        row_count=len(proposal) + 1,
    )
    traces = apply_sparse_diffs_to_tensor(
        logits=logits,
        contexts=contexts,
        diff_provider=StaticSparseDiffProvider(
            bundles={
                request_id: _bundle(
                    request_id=request_id,
                    proposal=proposal,
                    winning_tokens=winning_tokens,
                )
            }
        ),
        timeout_s=1.0,
    )
    bonus_token_ids = logits[-1:].argmax(dim=-1, keepdim=True).to(torch.int32)
    output = rejection_sample(
        draft_token_ids=torch.tensor(
            proposal,
            dtype=torch.int64,
            device=device,
        ),
        num_draft_tokens=[len(proposal)],
        max_spec_len=len(proposal),
        cu_num_draft_tokens=torch.tensor(
            [len(proposal)],
            dtype=torch.int32,
            device=device,
        ),
        draft_probs=None,
        target_logits=logits[:-1].contiguous(),
        bonus_token_ids=bonus_token_ids.contiguous(),
        sampling_metadata=SimpleNamespace(
            all_greedy=True,
            all_random=False,
        ),
    )
    parsed, _ = RejectionSampler.parse_output(output, vocab_size=8)
    actual = parsed[0]
    if actual != expected:
        raise RuntimeError(f"{name}: expected={expected}, actual={actual}")
    return {
        "case": name,
        "proposal": list(proposal),
        "position_count": len(traces),
        "position_indices": [trace.position_index for trace in traces],
        "final_token_ids": actual,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate position-aware fusion against native vLLM greedy rejection "
            "sampling on CUDA"
        )
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for speculative rejection validation")

    proposal = (1, 2, 3)
    results = [
        _run_case(
            name="zero_accept_recovered",
            proposal=proposal,
            winning_tokens=(4, 2, 3, 5),
            expected=[4],
        ),
        _run_case(
            name="partial_accept_recovered",
            proposal=proposal,
            winning_tokens=(1, 4, 3, 5),
            expected=[1, 4],
        ),
        _run_case(
            name="all_accept_bonus",
            proposal=proposal,
            winning_tokens=(1, 2, 3, 5),
            expected=[1, 2, 3, 5],
        ),
    ]
    payload = {
        "schema_version": 1,
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "device": torch.cuda.get_device_name(),
        "status": "passed",
        "cases": results,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(payload, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
