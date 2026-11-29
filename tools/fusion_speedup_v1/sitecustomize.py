"""Opt-in process-local installation for the GPU sparse-fusion overlay.

Put this directory first on ``PYTHONPATH`` for the Main vLLM process.  Python
loads ``sitecustomize`` during interpreter startup, before the custom worker
imports the Phase-1 hook lazily.
"""

from __future__ import annotations

import os


if os.getenv("JMUSE_FUSION_MIG_VLLM_PATCH") == "1":
    # vLLM 0.20's NVML CUDA platform assumes CUDA_VISIBLE_DEVICES is an
    # ordinal.  A MIG UUID is a valid CUDA selector but cannot be converted
    # with int().  Use the PyTorch device-properties implementation instead.
    # This is opt-in for the isolated Base/Domain MIG workers only.
    from vllm.platforms import current_platform
    from vllm.platforms.cuda import NonNvmlCudaPlatform

    _platform_type = type(current_platform)
    _platform_type.get_device_capability = NonNvmlCudaPlatform.get_device_capability
    _platform_type.get_device_name = NonNvmlCudaPlatform.get_device_name
    _platform_type.get_device_total_memory = NonNvmlCudaPlatform.get_device_total_memory
    _platform_type.is_fully_connected = NonNvmlCudaPlatform.is_fully_connected


if os.getenv("JMUSE_PHASE3_VLLM_TIMING_PATH", "").strip():
    from mm_infer.phase3_vllm_timing_hook import install as _install_phase3_timing

    _install_phase3_timing()


if os.getenv("JMUSE_PHASE3_VLLM_TREE_POSITION_PATCH") == "1":
    from mm_infer.phase3_vllm_tree_position_patch import install as _install_tree_pos

    _install_tree_pos()


if os.getenv("JMUSE_PHASE3_VLLM_TREE_ACCEPT_PROBE") == "1":
    from mm_infer.phase3_vllm_tree_accept_hook import install as _install_tree_accept

    _install_tree_accept()


if os.getenv("JMUSE_PHASE3_VLLM_EXTERNAL_TREE_TOKEN_IDS", "").strip():
    from mm_infer.phase3_vllm_external_proposer import install as _install_external_tree

    _install_external_tree()


if os.getenv("JMUSE_FUSION_RESIDENT_LOGITS_SOCKET", "").strip():
    from resident_logits_hook import install as _install_resident_logits

    _install_resident_logits()


if (
    os.getenv("JMUSE_FUSION_SPEEDUP_GPU_FUSION") == "1"
    and os.getenv("JMUSE_FUSION_SPEEDUP_ROLE") == "main"
):
    from gpu_sparse_fusion import install

    install()
