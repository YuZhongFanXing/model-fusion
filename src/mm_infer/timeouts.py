"""Central time budgets for the Phase 3 plane — the ONLY place a timeout
literal may live (user order 2026-10-11). Hierarchy, outermost first; every
inner budget is smaller than the one that contains it, so a stall always
fails from the inside out with the tighter deadline:

    OPERATION_FLOOR  controller pipe floor (config may raise it)
    ENGINE_CONTROL   one engine step's wait for its commit decisions
    SESSION_STEP     transport commit/ack round trip
    GATE_HOLD        a publish blocked on its slot credit

All overridable via their legacy *_MS env names where those exist; the
poll-era budgets (claim slices, heartbeats, fair-round blocks, dial
retries, wildcard proposal waits) died WITH the polling they paced.
"""
import os


def _seconds(ms_env: str, default_s: float) -> float:
    raw = os.environ.get(ms_env, "").strip()
    if not raw:
        return float(default_s)
    return float(raw) / 1000.0


OPERATION_FLOOR_S = 300.0      # controller pipe waits floor (config may raise)
ENGINE_CONTROL_S = _seconds("MM_INFER_PHASE3_CONTROL_TIMEOUT_MS", 120.0)
GATE_HOLD_S = _seconds("MM_INFER_PHASE3_GATE_TIMEOUT_MS", 120.0)
# One engine round's Top-K wait. A round forward is ~22 ms; 30 s is ~1300x
# margin. Must stay BELOW the main-side gRPC deadline (~120 s) so an abort
# cascade never races a live wait (attempt-10 zombie-build class).
TOPK_WAIT_S = _seconds("MM_INFER_PHASE3_TOPK_WAIT_MS", 30.0)
SESSION_STEP_S = 30.0          # transport default (was a bare 30.0 arg)
