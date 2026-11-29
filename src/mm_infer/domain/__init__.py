"""Formal Domain-side runtime and runner interfaces."""

from .dual_delta_runner import (
    DualLogitsDeltaDomainRunner,
    LogitsForwardResult,
    TraceFileLogitsForwardTrigger,
)
from .dual_vllm_runner import DualVllmDomainRunner, DualVllmTrigger
from .passive_runner import PassiveDomainRunner, PassiveExecutionError
from .runner import (
    DomainCommitTrace,
    DomainForwardTrace,
    DomainRunner,
)
from .runtime import DomainRuntime
from .tfs_sparse_diff import (
    build_candidate_ids,
    tfs_corrected_sparse_diff,
)
from .trace_bridge_runner import TraceBridgeDomainRunner

__all__ = [
    "DomainCommitTrace",
    "DomainForwardTrace",
    "DomainRunner",
    "DomainRuntime",
    "DualLogitsDeltaDomainRunner",
    "DualVllmDomainRunner",
    "DualVllmTrigger",
    "LogitsForwardResult",
    "PassiveDomainRunner",
    "PassiveExecutionError",
    "TraceFileLogitsForwardTrigger",
    "TraceBridgeDomainRunner",
    "build_candidate_ids",
    "tfs_corrected_sparse_diff",
]
