#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
source "$ROOT_DIR/configs/baseline.env.sh"

# The canary uses the same typed execution/tokenizer configuration as Gateway.
# Apply the affinity helper through tests/validation/validate_native_baseline.py.
"$PYTHON_BIN" scripts/smoke_vllm_llama_native.py \
  --config "${CONFIG:-${MM_INFER_CONFIG:-configs/local.yaml}}" "$@"
echo "SMOKE_EXIT=0" >&2
