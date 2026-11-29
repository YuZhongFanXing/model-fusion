"""Thin bridge between the project runtime and the fixed vLLM wheel."""

from .commit_hook import publish_final_from_vllm, publish_from_vllm
from .dispatch_hook import register_from_vllm
from .fusion_hook import apply_from_vllm
from .install_contract import (
    validate_vllm_install_contract,
    VllmInstallContractError,
)
from .lifecycle_hook import abort_from_vllm, finish_from_vllm, open_from_vllm
from .logits_capture_hook import capture_from_vllm

__all__ = [
    "abort_from_vllm",
    "apply_from_vllm",
    "capture_from_vllm",
    "finish_from_vllm",
    "open_from_vllm",
    "publish_from_vllm",
    "publish_final_from_vllm",
    "register_from_vllm",
    "validate_vllm_install_contract",
    "VllmInstallContractError",
]
