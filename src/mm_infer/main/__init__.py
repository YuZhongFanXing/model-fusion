"""Formal Main-side runtime modules."""

from .canonical_ledger import CanonicalLedger, CanonicalLedgerAppend
from .commit import MainTokenCommitEvent
from .dispatch import MainDispatchRegistry, RegisteredDispatchSparseDiffProvider
from .fusion import (
    MainFusionContext,
    MainFusionTrace,
    FusionTimeoutError,
    StaticSparseDiffProvider,
    apply_sparse_diffs_to_logits,
    build_verification_fusion_contexts,

    phase3_dist_to_sparse_diff,)
from .lifecycle import MainRequestLifecycleEvent, MainRequestLifecycleManager, MainRequestOpenInfo
from .prompt_view import (
    COMPLETION_RESERVE_ERROR,
    PROMPT_VIEW_OVERFLOW_ERROR,
    PromptViewBuildResult,
    build_prompt_view,
    prompt_view_build_to_trace_record,
)
from .route_guard import should_route_to_domain
from .session import MainDataPlaneCommitResult, MainDataPlaneSession, MainDataPlaneStepResult

__all__ = [
    "phase3_dist_to_sparse_diff",
    "CanonicalLedger",
    "CanonicalLedgerAppend",
    "MainDataPlaneCommitResult",
    "MainDataPlaneSession",
    "MainDataPlaneStepResult",
    "MainDispatchRegistry",
    "MainFusionContext",
    "MainFusionTrace",
    "MainRequestLifecycleEvent",
    "MainRequestLifecycleManager",
    "MainRequestOpenInfo",
    "MainTokenCommitEvent",
    "PromptViewBuildResult",
    "PROMPT_VIEW_OVERFLOW_ERROR",
    "COMPLETION_RESERVE_ERROR",
    "FusionTimeoutError",
    "RegisteredDispatchSparseDiffProvider",
    "StaticSparseDiffProvider",
    "apply_sparse_diffs_to_logits",
    "build_verification_fusion_contexts",
    "build_prompt_view",
    "prompt_view_build_to_trace_record",
    "should_route_to_domain",
]
