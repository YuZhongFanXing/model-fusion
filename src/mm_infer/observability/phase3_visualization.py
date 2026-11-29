"""Opt-in Phase 3 decision trace; no model or legacy runtime dependencies."""
from __future__ import annotations

import json
import math
import os
from mm_infer.phase3_validation.types import BeamSnapshot, ConversionResult, MassLedger, SpecialSymbol

SCHEMA = "phase3.visualization.v1"
TRACE_ENV = "MM_INFER_PHASE3_VISUALIZATION_TRACE_PATH"


def _finite(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _ledger(ledger: MassLedger) -> dict:
    return {key: _finite(getattr(ledger, key)) for key in (
        "remaining", "committed", "unknown", "impossible", "ngram",
        "dropped", "dropped_topk", "dropped_theta", "dropped_numeric",
    )}


def _beam(beam: BeamSnapshot) -> dict:
    path = beam.path
    return {
        "id": "/".join(map(str, path)) if path else "root",
        "parent_id": ("/".join(map(str, path[:-1])) if len(path) > 1 else "root")
        if path else None,
        "path": list(path), "token_id": path[-1] if path else None,
        "mass": [_finite(v) for v in beam.mass],
        "status": beam.status.value, "disposition": beam.disposition,
        "pending_utf8": beam.pending.decode("utf-8", errors="replace"),
        "pending_hex": beam.pending.hex(),
        "terminal_special": beam.terminal_special,
    }


def _round(row) -> dict:
    audit = {key: getattr(row, key) for key in (
        "theta", "tau", "n_before", "topk_dropped", "theta_dropped",
        "n_after", "settled_at_decision", "committed_at_decision",
        "ngram_at_decision", "impossible_at_decision", "unknown_at_decision",
        "active_at_decision", "tau_satisfied", "termination_reason",
        "width_selected_by_model",
    )}
    return {
        "depth": row.depth,
        "roots": [_beam(beam) for beam in row.visualization_roots],
        "beams": [_beam(beam) for beam in row.visualization_beams],
        "candidate_count": row.candidate_count,
        "tail_count": row.tail_count, "committed_count": row.committed_count,
        "impossible_count": row.impossible_count, "ngram_count": row.ngram_count,
        "width_count": row.width_count, "forward_count": row.forward_count,
        "decision_audit": audit,
        "committed_outcomes": [
            {"path": list(path), "token_id": token_id, "method": method,
             "mass": [_finite(v) for v in masses]}
            for path, token_id, method, masses in row.committed_outcomes
        ],
        "ngram_assignments": [
            {"path": list(path), "children": [
                {"token_id": token_id, "probability": _finite(probability)}
                for token_id, probability in children
            ]}
            for path, children in row.ngram_assignments
        ],
        "ledgers": [_ledger(ledger) for ledger in row.ledgers],
    }


def payload_event(request_id: str, determination: int, main_prefix: str,
                  result: ConversionResult, payload) -> dict:
    if len(result.distributions) != 2:
        raise ValueError("Phase 3 visualization trace requires actual Domain and Base rows")
    domain, base = result.distributions
    if domain.token_ids != base.token_ids:
        raise ValueError("Phase 3 visualization trace requires paired distribution IDs")
    return {
        "schema": SCHEMA, "event": "payload",
        "request_id": request_id, "determination": determination,
        "main_prefix": main_prefix,
        "visualization": {
            "rounds": [_round(row) for row in result.trace.rounds],
            "ledgers": [_ledger(ledger) for ledger in result.ledgers],
        },
        "distribution": {
            "token_ids": list(domain.token_ids),
            "domain_logprobs": [_finite(v) for v in domain.logprobs],
            "base_logprobs": [_finite(v) for v in base.logprobs],
        },
        "metrics": {key: getattr(payload, key) for key in (
            "forward_count", "round_depth",
            "reached_max_depth", "committer_seconds", "assigner_seconds",
            "tree_forward_seconds", "payload_ready_seconds",
        )} | {"work": payload.work.as_dict() if payload.work is not None else None},
    }


def commit_event(request_id: str, determination: int, token_ids: tuple[int, ...],
                 pieces: tuple[bytes | SpecialSymbol, ...], domain_tokens: tuple[int, ...],
                 current_main_text: str) -> dict:
    if not token_ids or len(token_ids) != len(pieces):
        raise ValueError("commit trace requires matched nonempty Main token/piece sequence")
    rendered = [f"<special:{piece.name}>" if isinstance(piece, SpecialSymbol)
                else piece.decode("utf-8", "replace") for piece in pieces]
    first = pieces[0]
    is_special = isinstance(first, SpecialSymbol)
    return {
        "schema": SCHEMA, "event": "commit",
        "request_id": request_id, "determination": determination,
        "main_token_id": int(token_ids[0]), "main_piece": rendered[0],
        "main_token_ids": list(token_ids), "main_pieces": rendered,
        "main_piece_hex": None if is_special else first.hex(),
        "main_piece_special": first.name if is_special else None,
        "main_pieces_hex": [None if isinstance(piece, SpecialSymbol) else piece.hex()
                            for piece in pieces],
        "main_pieces_special": [piece.name if isinstance(piece, SpecialSymbol) else None
                                for piece in pieces],
        "domain_tokens": list(domain_tokens),
        "current_main_text": current_main_text,
    }


def append_event(path: str, event: dict) -> None:
    # One append write per event; reject nonstandard JSON float spellings.
    line = (json.dumps(event, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        written = os.write(fd, line)
        if written != len(line):
            raise OSError("short visualization write")
    finally:
        os.close(fd)
