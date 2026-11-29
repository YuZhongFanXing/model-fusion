"""Offline validator for Phase 3 cross-tokenizer distribution conversion."""

from mm_infer.phase3_validation.adapters import (
    ClosedPrefixCommitter,
    DeterministicAssigner,
    LookupModel,
)
from mm_infer.phase3_validation.attachment_adapters import (
    AttachmentCommitter,
    AttachmentCorpusAssigner,
)
from mm_infer.phase3_validation.boundary_validation import (
    BoundaryValidationResult,
    validate_tokenizer_boundaries,
)
from mm_infer.phase3_validation.cross_tokenizer_validation import (
    CrossTokenizerValidationResult,
    validate_cross_tokenizer_boundaries,
)
from mm_infer.phase3_validation.converter import Phase3Converter
from mm_infer.phase3_validation.fidelity import (
    DistributionFidelity,
    compare_sparse_distributions,
)
from mm_infer.phase3_validation.exact_fidelity import (
    ExactFidelityResult,
    compare_exact_distribution,
    enumerate_first_main_token_distribution,
)
from mm_infer.phase3_validation.stream import Phase3StreamState, StreamUpdate
from mm_infer.phase3_validation.replay import (
    ReplayResult,
    ReplayStep,
    generate_top1_main_tokens,
    replay_main_tokens,
)
from mm_infer.phase3_validation.torch_model import TorchCausalModelAdapter
from mm_infer.phase3_validation.remote_dual_model import (
    RemoteDualModelAdapter,
    torch_model_worker,
)
from mm_infer.phase3_validation.types import (
    Beam,
    BeamStatus,
    ConversionConfig,
    ConversionResult,
    SpecialSymbol,
)

__all__ = [
    "Beam",
    "BeamStatus",
    "BoundaryValidationResult",
    "ClosedPrefixCommitter",
    "ConversionConfig",
    "ConversionResult",
    "CrossTokenizerValidationResult",
    "DeterministicAssigner",
    "DistributionFidelity",
    "ExactFidelityResult",
    "LookupModel",
    "Phase3Converter",
    "Phase3StreamState",
    "ReplayResult",
    "ReplayStep",
    "SpecialSymbol",
    "StreamUpdate",
    "TorchCausalModelAdapter",
    "RemoteDualModelAdapter",
    "torch_model_worker",
    "AttachmentCommitter",
    "AttachmentCorpusAssigner",
    "validate_tokenizer_boundaries",
    "validate_cross_tokenizer_boundaries",
    "compare_sparse_distributions",
    "compare_exact_distribution",
    "enumerate_first_main_token_distribution",
    "generate_top1_main_tokens",
    "replay_main_tokens",
]
