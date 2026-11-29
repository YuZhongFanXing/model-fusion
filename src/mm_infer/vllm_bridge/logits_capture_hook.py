from __future__ import annotations

import os

import torch

from mm_infer.domain.captured_logits import CapturedLogitsEntry
from mm_infer.observability import write_trace_event


def capture_from_vllm(
    *,
    scheduler_output: object,
    input_batch: object,
    logits: torch.Tensor,
) -> None:
    if logits.ndim != 2:
        write_trace_event(
            "logits_capture_error",
            error_code="InvalidLogitsShape",
            shape=list(logits.shape),
        )
        return
    top_k = int(os.getenv("MM_INFER_PHASE1_LOGITS_CAPTURE_TOP_K", "4"))
    if top_k <= 0:
        write_trace_event(
            "logits_capture_error",
            error_code="InvalidTopK",
            top_k=top_k,
        )
        return
    req_ids = list(getattr(input_batch, "req_ids", []) or [])
    num_scheduled_tokens = getattr(scheduler_output, "num_scheduled_tokens", {}) or {}
    row_count = int(logits.shape[0])
    vocab_size = int(logits.shape[1])
    entries = []
    for index, request_id in enumerate(req_ids[:row_count]):
        tokens_to_advance = int(num_scheduled_tokens.get(request_id, 0))
        if tokens_to_advance <= 0:
            continue
        values, token_ids = torch.topk(logits[index].detach().float(), k=min(top_k, vocab_size))
        entries.append(
            CapturedLogitsEntry(
                request_id=request_id,
                batch_index=index,
                tokens_to_advance=tokens_to_advance,
                logits_index=tokens_to_advance - 1,
                step_id=None,
                dispatch_id=None,
                vocab_size=vocab_size,
                token_ids=[int(token_id) for token_id in token_ids.cpu().tolist()],
                logits=[float(value) for value in values.cpu().tolist()],
            )
        )
    write_trace_event(
        "logits_capture",
        row_count=row_count,
        vocab_size=vocab_size,
        top_k=min(top_k, vocab_size),
        summaries=[
            {
                "request_id": entry.request_id,
                "batch_index": entry.batch_index,
                "tokens_to_advance": entry.tokens_to_advance,
                "logits_index": entry.logits_index,
                "top_token_ids": entry.token_ids,
                "top_logits": entry.logits,
            }
            for entry in entries
        ],
    )
