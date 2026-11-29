import os
from unittest.mock import patch

import pytest

from mm_infer.llama_cpp.native_worker import NativeLlamaWorker


def test_worker_preserves_parent_cuda_mask():
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}, clear=False):
        env = NativeLlamaWorker._cuda_worker_env("0")
    assert env["CUDA_VISIBLE_DEVICES"] == "1"


def test_worker_rejects_logical_gpu_outside_parent_mask():
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}, clear=False):
        with pytest.raises(ValueError, match="outside CUDA_VISIBLE_DEVICES"):
            NativeLlamaWorker._cuda_worker_env("1")


def test_worker_sets_physical_gpu_without_parent_mask():
    with patch.dict(os.environ, {}, clear=True):
        env = NativeLlamaWorker._cuda_worker_env("1")
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
