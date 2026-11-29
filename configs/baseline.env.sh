# Source from bash before service, test, or maintenance commands.
# Model, tokenizer, engine, placement and budgets are owned by local.yaml.
export MM_INFER_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LLAMA_ROOT="${MM_INFER_PROJECT_ROOT}/models/llama.cpp"
export CUDA_HOME="${MM_INFER_PROJECT_ROOT}/models/build-inputs/cuda-12.4"
export PYTHONHOME="${MM_INFER_PROJECT_ROOT}/.cache/uv/python/cpython-3.12.13-linux-x86_64-gnu"
export PYTHONPATH="${MM_INFER_PROJECT_ROOT}/var/runtime/dsx-site-packages:${MM_INFER_PROJECT_ROOT}/src:${MM_INFER_PROJECT_ROOT}/.venv/lib/python3.12/site-packages:${MM_INFER_PROJECT_ROOT}/tokenizer_assets/phase3_scripts/revfm"
export PYTHON_BIN="${MM_INFER_PROJECT_ROOT}/var/runtime/dsx-validation/bin/python"
export RUNTIME_PYTHON="${MM_INFER_PROJECT_ROOT}/var/runtime/dsx-validation/bin/python"
export VLLM_SUBPROCESS_PYTHON="${MM_INFER_PROJECT_ROOT}/var/runtime/dsx-validation/bin/python"
export MM_INFER_PHASE3_THROUGHPUT_PRESET=1
export MM_INFER_LLAMA_HYBRID_SEQ_CP=1
export MM_INFER_LLAMA_HYBRID_SEQ_CP_CHUNK=1
export DSX_CANDIDATE_KV_CACHE=1
export DSX_CANDIDATE_KV_MODE=step
export DSX_CANDIDATE_INCREMENTAL_PREPARE=1
export DSX_CANDIDATE_CROSS_REQUEST_CACHE=0
export MM_INFER_LLAMA_CUDA_GRAPHS=1
export MM_INFER_LLAMA_BINARY_TREE=1
export MM_INFER_PHASE3_WORKER_METRICS=1
# Record native IPC boundaries during client testing, including the last in-flight operation.
export MM_INFER_LOG_NATIVE_CALLS="${MM_INFER_LOG_NATIVE_CALLS:-1}"
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PATH="${MM_INFER_PROJECT_ROOT}/var/runtime/dsx-validation/bin:$PATH"

export MM_INFER_PYTHON="$PYTHON_BIN"
export MM_INFER_CONFIG="$MM_INFER_PROJECT_ROOT/configs/local.yaml"
