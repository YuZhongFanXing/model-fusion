from __future__ import annotations

from typing import Literal


InferenceErrorCode = Literal[
    "DomainUnavailable",
    "PromptTooLong",
    "DiffTimeout",
    "PayloadMismatch",
    "CacheMismatch",
    "PromptHashMismatch",
    "TokenizerMismatch",
    "InvalidCacheReport",
    "StepAlignmentError",
    "TokenCommitLost",
    "DomainForwardError",
    "FusionError",
    "ProtocolVersionMismatch",
]

CacheGuardrailErrorCode = Literal[
    "CacheMismatch",
    "PromptHashMismatch",
    "TokenizerMismatch",
    "ProtocolVersionMismatch",
    "InvalidCacheReport",
]

INFERENCE_ERROR_CODES: tuple[str, ...] = (
    "DomainUnavailable",
    "PromptTooLong",
    "DiffTimeout",
    "PayloadMismatch",
    "CacheMismatch",
    "PromptHashMismatch",
    "TokenizerMismatch",
    "InvalidCacheReport",
    "StepAlignmentError",
    "TokenCommitLost",
    "DomainForwardError",
    "FusionError",
    "ProtocolVersionMismatch",
)
