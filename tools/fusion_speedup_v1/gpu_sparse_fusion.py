"""GPU-resident sparse-logit fusion overlay for the Phase-1 Main hook.

This module is intentionally outside ``src/``.  ``sitecustomize.py`` installs
it into the already-loaded custom vLLM hook process only when the explicit
speedup environment switches are present.

The reference hook materializes every Main logit on the CPU before applying a
small SparseDiff.  The provider wait, diff validation, error reporting and
trace schema below remain delegated to the reference implementation; only the
small sparse update is performed on the logits tensor itself.
"""

from __future__ import annotations

import importlib
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
import torch

from mm_infer.main import MainFusionTrace, Phase1FusionTimeoutError
from mm_infer.main.fusion import _validate_sparse_diff
from mm_infer.observability.log_policy import important_detail, trace_detail


_reference_hook = importlib.import_module("mm_infer.vllm_bridge.fusion_hook")

# Keep a stable reference so a second sitecustomize import cannot recurse into
# the overlay.  These attributes live only in the inference process.
if not hasattr(_reference_hook, "_jmuse_speedup_original_apply_from_vllm"):
    setattr(
        _reference_hook,
        "_jmuse_speedup_original_apply_from_vllm",
        _reference_hook.apply_from_vllm,
    )
if not hasattr(_reference_hook, "_jmuse_speedup_original_apply_provider"):
    setattr(
        _reference_hook,
        "_jmuse_speedup_original_apply_provider",
        _reference_hook._apply_provider,
    )

_ORIGINAL_APPLY_FROM_VLLM = getattr(
    _reference_hook,
    "_jmuse_speedup_original_apply_from_vllm",
)
_SPAN_WRITE_LOCK = threading.Lock()
_ACTIVATION_WRITE_LOCK = threading.Lock()
_REFERENCE_ORACLE_WRITE_LOCK = threading.Lock()
_ACTIVATION_WRITTEN = False


@dataclass(frozen=True)
class _PreparedUpdate:
    """Validated one-row sparse update, with duplicate token order retained."""

    context: object
    diff: object
    token_ids: tuple[int, ...]
    weighted_deltas: tuple[float, ...]
    unique_token_ids: tuple[int, ...]
    positions_by_token: tuple[int, ...]
    filtered_out_token_ids: tuple[int, ...]
    wait_ms: float
    main_filtered_count: int


def install() -> None:
    """Install the overlay in the current interpreter process.

    The custom vLLM worker imports ``fusion_hook.apply_from_vllm`` lazily.  We
    patch that module object, rather than a wheel file, so a fresh process with
    the overlay directory first on ``PYTHONPATH`` gets the replacement.
    """

    _reference_hook._apply_provider = _apply_provider_gpu  # type: ignore[attr-defined]
    _reference_hook.apply_from_vllm = apply_from_vllm  # type: ignore[attr-defined]

    # ``mm_infer.vllm_bridge`` re-exports the original function.  Updating the
    # re-export keeps direct users consistent with the custom wheel hook.
    bridge = importlib.import_module("mm_infer.vllm_bridge")
    bridge.apply_from_vllm = apply_from_vllm


def apply_from_vllm(
    *,
    scheduler_output: object,
    input_batch: object,
    logits: torch.Tensor,
) -> torch.Tensor:
    """Drop-in replacement that preserves the reference hook control flow."""

    # The captured original resolves ``_apply_provider`` from its module
    # globals, which ``install`` has replaced with ``_apply_provider_gpu``.
    return _ORIGINAL_APPLY_FROM_VLLM(
        scheduler_output=scheduler_output,
        input_batch=input_batch,
        logits=logits,
    )


def _apply_provider_gpu(
    *,
    logits: torch.Tensor,
    contexts: list[object],
    provider: object,
    source: str,
    timeout_s: float,
    weight: float,
    step_id: object,
    dispatch_id: object,
    dispatch_mode: str,
) -> torch.Tensor:
    """Reference-compatible provider application without full-logit D2H.

    All diffs are fetched and validated before any device row is changed.  This
    matches the reference hook's externally visible atomicity: its GPU tensor
    is written only after every context has successfully been processed.
    """

    _write_activation_marker(logits=logits)
    detail = trace_detail()
    need_debug_values = detail == "debug" or important_detail() == "debug"
    need_compare_trace = detail == "debug"
    main_tops = (
        _top_logits_by_request_gpu(logits=logits, contexts=contexts)
        if need_debug_values
        else {}
    )
    wait_start_ts_s = time.time()
    _reference_hook._write_wait_start_traces(
        contexts=contexts,
        provider=provider,
        source=source,
        timeout_s=timeout_s,
        step_id=step_id,
        dispatch_id=dispatch_id,
        dispatch_mode=dispatch_mode,
        wait_start_ts_s=wait_start_ts_s,
    )

    span_start = time.perf_counter()
    try:
        prepared = _prepare_updates(
            logits=logits,
            contexts=contexts,
            provider=provider,
            timeout_s=timeout_s,
            weight=weight,
            excluded_token_ids=_reference_hook._excluded_token_ids_from_env(),
        )
    except Phase1FusionTimeoutError as exc:
        _reference_hook._write_fusion_error(
            event="main_fusion_diff_wait_timeout",
            contexts=contexts,
            source=source,
            timeout_s=timeout_s,
            step_id=step_id,
            dispatch_id=dispatch_id,
            dispatch_mode=dispatch_mode,
            error=str(exc),
        )
        raise
    except KeyError as exc:
        _reference_hook._write_fusion_error(
            event="main_fusion_diff_missing",
            contexts=contexts,
            source=source,
            timeout_s=timeout_s,
            step_id=step_id,
            dispatch_id=dispatch_id,
            dispatch_mode=dispatch_mode,
            error=str(exc),
        )
        raise RuntimeError(f"missing domain sparse diff before main fusion: {exc}") from exc
    except Exception as exc:
        _reference_hook._write_fusion_error(
            event="main_fusion_diff_error",
            contexts=contexts,
            source=source,
            timeout_s=timeout_s,
            step_id=step_id,
            dispatch_id=dispatch_id,
            dispatch_mode=dispatch_mode,
            error=str(exc),
        )
        raise

    # This deliberately remains opt-in.  A reference check materializes a
    # full row on the CPU, so it is useful for correctness gates but would
    # invalidate a speed measurement if it ran by default.
    reference_oracle_path = os.getenv("JMUSE_FUSION_SPEEDUP_REFERENCE_ORACLE_PATH")
    before_values: dict[int, list[float]] = {}
    after_values: dict[int, list[float]] = {}
    apply_start = time.perf_counter()
    for update in prepared:
        reference_row: torch.Tensor | None = None
        reference_error: str | None = None
        if reference_oracle_path:
            try:
                reference_row = _source_equivalent_reference_row(
                    logits=logits,
                    update=update,
                )
            except Exception as exc:  # Debug verification must not abort inference.
                reference_error = f"{type(exc).__name__}: {exc}"
        if need_debug_values:
            before_values[id(update)] = _copy_sparse_values(logits=logits, update=update)
        _apply_single_update(logits=logits, update=update)
        if need_debug_values:
            after_values[id(update)] = _copy_sparse_values(logits=logits, update=update)
        if reference_oracle_path:
            _verify_reference_oracle(
                path=reference_oracle_path,
                logits=logits,
                update=update,
                expected_row=reference_row,
                reference_error=reference_error,
                step_id=step_id,
                dispatch_id=dispatch_id,
            )
    apply_done = time.perf_counter()
    traces = [
        _make_trace(
            update=update,
            before_values=before_values.get(id(update)),
            after_values=after_values.get(id(update)),
        )
        for update in prepared
    ]
    wait_done_ts_s = time.time()
    fused_tops = (
        _top_logits_by_request_gpu(logits=logits, contexts=contexts)
        if need_debug_values
        else {}
    )

    _reference_hook._write_wait_done_traces(
        traces=traces,
        source=source,
        timeout_s=timeout_s,
        step_id=step_id,
        dispatch_id=dispatch_id,
        dispatch_mode=dispatch_mode,
        wait_start_ts_s=wait_start_ts_s,
        wait_done_ts_s=wait_done_ts_s,
        provider=provider,
    )
    _reference_hook._write_fusion_traces(
        traces=traces,
        source=source,
        weight=weight,
        timeout_s=timeout_s,
        step_id=step_id,
        dispatch_id=dispatch_id,
        dispatch_mode=dispatch_mode,
        wait_start_ts_s=wait_start_ts_s,
        wait_done_ts_s=wait_done_ts_s,
        provider=provider,
        main_tops=main_tops,
        fused_tops=fused_tops,
    )
    if need_compare_trace:
        _reference_hook._write_compare_traces(
            traces=traces,
            source=source,
            step_id=step_id,
            dispatch_id=dispatch_id,
            main_tops=main_tops,
            fused_tops=fused_tops,
        )

    _write_span(
        source=source,
        step_id=step_id,
        dispatch_id=dispatch_id,
        dispatch_mode=dispatch_mode,
        detail=detail,
        tensor_device=str(logits.device),
        tensor_dtype=str(logits.dtype),
        row_count=int(logits.shape[0]),
        vocab_size=int(logits.shape[1]),
        context_count=len(prepared),
        sparse_token_count=sum(len(update.token_ids) for update in prepared),
        unique_sparse_token_count=sum(
            len(update.unique_token_ids) for update in prepared
        ),
        filtered_token_count=sum(update.main_filtered_count for update in prepared),
        wait_ms=sum(update.wait_ms for update in prepared),
        host_apply_ms=(apply_done - apply_start) * 1000.0,
        host_total_ms=(time.perf_counter() - span_start) * 1000.0,
    )
    return logits


def _prepare_updates(
    *,
    logits: torch.Tensor,
    contexts: list[object],
    provider: object,
    timeout_s: float,
    weight: float,
    excluded_token_ids: set[int],
) -> list[_PreparedUpdate]:
    if logits.ndim != 2:
        raise ValueError(f"expected 2-D logits, got shape={list(logits.shape)}")
    vocab_size = int(logits.shape[1])
    prepared: list[_PreparedUpdate] = []
    for context in contexts:
        batch_index = int(getattr(context, "batch_index"))
        if not 0 <= batch_index < int(logits.shape[0]):
            raise IndexError(f"invalid batch_index {batch_index}")

        start_s = time.monotonic()
        diff = provider.wait_for_sparse_diff(
            str(getattr(context, "request_id")),
            timeout_s,
        )
        wait_ms = (time.monotonic() - start_s) * 1000.0
        _validate_sparse_diff(diff, vocab_size=vocab_size)

        filtered_pairs = [
            (int(token_id), delta)
            for token_id, delta in zip(diff.token_ids, diff.deltas)
            if token_id not in excluded_token_ids
        ]
        filtered_out_token_ids = tuple(
            int(token_id)
            for token_id in diff.token_ids
            if token_id in excluded_token_ids
        )
        token_ids = tuple(token_id for token_id, _ in filtered_pairs)
        weighted_deltas = tuple(float(delta) * weight for _, delta in filtered_pairs)
        unique_token_ids, positions_by_token = _unique_positions(token_ids)
        prepared.append(
            _PreparedUpdate(
                context=context,
                diff=diff,
                token_ids=token_ids,
                weighted_deltas=weighted_deltas,
                unique_token_ids=unique_token_ids,
                positions_by_token=positions_by_token,
                filtered_out_token_ids=filtered_out_token_ids,
                wait_ms=wait_ms,
                main_filtered_count=len(diff.token_ids) - len(filtered_pairs),
            )
        )
    return prepared


def _unique_positions(token_ids: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    unique_token_ids: list[int] = []
    positions_by_id: dict[int, int] = {}
    positions: list[int] = []
    for token_id in token_ids:
        position = positions_by_id.get(token_id)
        if position is None:
            position = len(unique_token_ids)
            positions_by_id[token_id] = position
            unique_token_ids.append(token_id)
        positions.append(position)
    return tuple(unique_token_ids), tuple(positions)


def _apply_single_update(*, logits: torch.Tensor, update: _PreparedUpdate) -> None:
    if not update.unique_token_ids:
        return
    batch_index = int(getattr(update.context, "batch_index"))
    row = logits[batch_index]
    indices = torch.tensor(
        update.unique_token_ids,
        dtype=torch.long,
        device=logits.device,
    )
    working = row.index_select(0, indices).to(dtype=torch.float64)

    # The normal TFS output has unique token IDs, so this is one small device
    # vector add.  Retaining an ordered path for duplicates mirrors the
    # reference Python loop before its single final cast back to logits.dtype.
    if len(update.unique_token_ids) == len(update.token_ids):
        deltas = torch.tensor(
            update.weighted_deltas,
            dtype=torch.float64,
            device=logits.device,
        )
        working.add_(deltas)
    else:
        for position, delta in zip(
            update.positions_by_token,
            update.weighted_deltas,
        ):
            working[position] = working[position] + delta

    row.index_copy_(0, indices, working.to(dtype=row.dtype))


def _source_equivalent_reference_row(
    *,
    logits: torch.Tensor,
    update: _PreparedUpdate,
) -> torch.Tensor:
    """Build the exact per-row result produced by the source hook.

    The reference implementation first calls ``detach().cpu().tolist()`` on
    Main logits, mutates that Python list in token order, then constructs a
    tensor with the original dtype/device.  This intentionally expensive path
    is restricted to an explicit debug oracle environment variable.
    """

    batch_index = int(getattr(update.context, "batch_index"))
    source_row = logits[batch_index].detach().cpu().tolist()
    for token_id, weighted_delta in zip(update.token_ids, update.weighted_deltas):
        source_row[token_id] += weighted_delta
    return torch.tensor(source_row, dtype=logits.dtype, device=logits.device)


def _verify_reference_oracle(
    *,
    path: str,
    logits: torch.Tensor,
    update: _PreparedUpdate,
    expected_row: torch.Tensor | None,
    reference_error: str | None,
    step_id: object,
    dispatch_id: object,
) -> None:
    """Write one best-effort source-equivalence result for one context.

    Oracle failures are reported as ``equal=false`` but never change the
    inference result.  In particular, an unwritable diagnostic path cannot
    turn an otherwise valid completion into a failed request.
    """

    batch_index = int(getattr(update.context, "batch_index"))
    actual_row = logits[batch_index].detach()
    payload: dict[str, object] = {
        "event": "gpu_sparse_fusion_reference_oracle",
        "ts_s": time.time(),
        "pid": os.getpid(),
        "request_id": str(getattr(update.context, "request_id")),
        "step_id": step_id,
        "dispatch_id": dispatch_id,
        "batch_index": batch_index,
        "equal": False,
        "dtype": str(actual_row.dtype),
        "device": str(actual_row.device),
        "shape": [int(value) for value in actual_row.shape],
        "logits_shape": [int(value) for value in logits.shape],
        "reference_argmax_token_id": None,
        "actual_argmax_token_id": None,
    }
    if expected_row is None:
        payload["oracle_error"] = reference_error or "reference row was not produced"
        _append_reference_oracle_event(path=path, payload=payload)
        return

    try:
        payload["reference_argmax_token_id"] = _argmax_token_id(expected_row)
        payload["actual_argmax_token_id"] = _argmax_token_id(actual_row)
        equal = _rows_bitwise_equal(actual_row=actual_row, expected_row=expected_row)
        payload["equal"] = equal
        if not equal:
            payload["first_mismatch"] = _first_bitwise_mismatch(
                actual_row=actual_row,
                expected_row=expected_row,
            )
    except Exception as exc:  # The debug oracle must not alter inference behavior.
        payload["oracle_error"] = f"{type(exc).__name__}: {exc}"
    _append_reference_oracle_event(path=path, payload=payload)


def _argmax_token_id(row: torch.Tensor) -> int | None:
    if row.numel() == 0:
        return None
    return int(torch.argmax(row).item())


def _rows_bitwise_equal(*, actual_row: torch.Tensor, expected_row: torch.Tensor) -> bool:
    if actual_row.dtype != expected_row.dtype or actual_row.shape != expected_row.shape:
        return False
    return bool(torch.equal(_tensor_bytes(actual_row), _tensor_bytes(expected_row)))


def _first_bitwise_mismatch(
    *,
    actual_row: torch.Tensor,
    expected_row: torch.Tensor,
) -> dict[str, object]:
    """Return a compact diagnostic for the first differing row element."""

    if actual_row.dtype != expected_row.dtype or actual_row.shape != expected_row.shape:
        return {
            "reason": "shape_or_dtype_mismatch",
            "actual_dtype": str(actual_row.dtype),
            "reference_dtype": str(expected_row.dtype),
            "actual_shape": [int(value) for value in actual_row.shape],
            "reference_shape": [int(value) for value in expected_row.shape],
        }

    actual_bytes = _tensor_bytes(actual_row)
    expected_bytes = _tensor_bytes(expected_row)
    differing_byte_offsets = torch.nonzero(
        actual_bytes.ne(expected_bytes),
        as_tuple=False,
    )
    if differing_byte_offsets.numel() == 0:
        # This only occurs for an unsupported tensor representation.  The
        # caller has already established ``equal=False``, so preserve that
        # information instead of raising from optional diagnostics.
        return {"reason": "bitwise_mismatch_not_localized"}

    byte_offset = int(differing_byte_offsets[0].item())
    element_size = actual_row.element_size()
    token_id = byte_offset // element_size
    return {
        "token_id": token_id,
        "actual": _json_scalar(actual_row[token_id].item()),
        "reference": _json_scalar(expected_row[token_id].item()),
        "actual_bytes_hex": _element_bytes_hex(
            tensor_bytes=actual_bytes,
            byte_offset=byte_offset,
            element_size=element_size,
        ),
        "reference_bytes_hex": _element_bytes_hex(
            tensor_bytes=expected_bytes,
            byte_offset=byte_offset,
            element_size=element_size,
        ),
    }


def _tensor_bytes(tensor: torch.Tensor) -> torch.Tensor:
    """View a row's storage bytes without changing its numerical values."""

    return tensor.detach().contiguous().view(torch.uint8).reshape(-1)


def _element_bytes_hex(
    *,
    tensor_bytes: torch.Tensor,
    byte_offset: int,
    element_size: int,
) -> str:
    values = tensor_bytes[byte_offset : byte_offset + element_size].detach().cpu().tolist()
    return bytes(int(value) for value in values).hex()


def _json_scalar(value: object) -> object:
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def _append_reference_oracle_event(*, path: str, payload: dict[str, object]) -> None:
    """Best-effort JSONL output for the opt-in reference oracle."""

    try:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with _REFERENCE_ORACLE_WRITE_LOCK, output_path.open("a", encoding="utf-8") as output:
            output.write(
                json.dumps(payload, ensure_ascii=True, sort_keys=True, default=str) + "\n"
            )
    except (OSError, TypeError, ValueError):
        # Diagnostics are intentionally unable to change inference behavior.
        return


def _copy_sparse_values(
    *,
    logits: torch.Tensor,
    update: _PreparedUpdate,
) -> list[float]:
    """Return only debug-requested sparse values, never the full vocab row."""

    if not update.unique_token_ids:
        return []
    batch_index = int(getattr(update.context, "batch_index"))
    indices = torch.tensor(
        update.unique_token_ids,
        dtype=torch.long,
        device=logits.device,
    )
    unique_values = logits[batch_index].index_select(0, indices).detach().cpu().tolist()
    return [float(unique_values[position]) for position in update.positions_by_token]


def _make_trace(
    *,
    update: _PreparedUpdate,
    before_values: list[float] | None,
    after_values: list[float] | None,
) -> MainFusionTrace:
    diff = update.diff
    return MainFusionTrace(
        request_id=str(getattr(update.context, "request_id")),
        batch_index=int(getattr(update.context, "batch_index")),
        token_ids=list(update.token_ids),
        deltas=list(update.weighted_deltas),
        before_logits=list(before_values or []),
        after_logits=list(after_values or []),
        wait_ms=update.wait_ms,
        mask_token_count=int(diff.mask_token_count),
        payload_bytes=int(diff.payload_bytes),
        filtered_token_count=int(diff.filtered_token_count) + update.main_filtered_count,
        special_filtered_count=int(diff.special_filtered_count),
        control_filtered_count=int(diff.control_filtered_count),
        early_exit_reason=str(diff.early_exit_reason),
        candidate_strategy=str(diff.candidate_strategy),
        tfs_mask_strategy=str(diff.tfs_mask_strategy),
        effective_vocab_size=diff.effective_vocab_size,
        domain_returned_token_ids=list(diff.token_ids),
        filtered_out_token_ids=list(update.filtered_out_token_ids),
    )


def _top_logits_by_request_gpu(
    *,
    logits: torch.Tensor,
    contexts: list[object],
) -> dict[str, tuple[int, float]]:
    tops: dict[str, tuple[int, float]] = {}
    for context in contexts:
        batch_index = int(getattr(context, "batch_index"))
        if not 0 <= batch_index < int(logits.shape[0]):
            continue
        row = logits[batch_index]
        if row.numel() == 0:
            continue
        token_id = int(torch.argmax(row.detach()).item())
        tops[str(getattr(context, "request_id"))] = (
            token_id,
            float(row[token_id].detach().item()),
        )
    return tops


def _write_span(**fields: object) -> None:
    """Best-effort host timing; it must never affect inference correctness."""

    path = os.getenv("JMUSE_FUSION_SPEEDUP_SPAN_PATH")
    if not path:
        return
    payload = {
        "event": "gpu_sparse_fusion_apply",
        "ts_s": time.time(),
        "pid": os.getpid(),
        **fields,
    }
    try:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with _SPAN_WRITE_LOCK, output_path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(payload, ensure_ascii=True, sort_keys=True) + "\n")
    except OSError:
        # Optional profiling must not turn a successful request into a failure.
        return


def _write_activation_marker(*, logits: torch.Tensor) -> None:
    """Prove that a real vLLM worker executed this overlay at least once.

    The harness creates a fresh file for every stack.  Writing once during
    warmup avoids a per-token I/O cost while preventing a healthy server that
    silently fell back to the reference hook from being labeled as GPU fusion.
    """

    global _ACTIVATION_WRITTEN
    path = os.getenv("JMUSE_FUSION_SPEEDUP_ACTIVATION_PATH")
    if not path or _ACTIVATION_WRITTEN:
        return
    with _ACTIVATION_WRITE_LOCK:
        if _ACTIVATION_WRITTEN:
            return
        payload = {
            "event": "gpu_sparse_fusion_activated",
            "ts_s": time.time(),
            "pid": os.getpid(),
            "device": str(logits.device),
            "dtype": str(logits.dtype),
            "shape": [int(value) for value in logits.shape],
        }
        try:
            output_path = Path(path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(payload, ensure_ascii=True, sort_keys=True) + "\n")
        except OSError:
            # The marker is a harness assertion, never an inference failure.
            return
        _ACTIVATION_WRITTEN = True
