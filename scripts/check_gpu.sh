#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEVICE="${1:-0}"
PYTHON="${PYTHON:-$ROOT_DIR/.venv/bin/python}"

if [[ ! -x "$PYTHON" ]]; then
  echo "GPU_UNAVAILABLE: Python not found: $PYTHON" >&2
  exit 1
fi

echo "device=$DEVICE"
if command -v nvidia-smi >/dev/null 2>&1; then
  if [[ "$DEVICE" == MIG-* ]]; then
    nvidia-smi -L | grep -F "$DEVICE" || true
  else
    nvidia-smi -i "$DEVICE" \
      --query-gpu=name,uuid,memory.total,memory.used,memory.free,utilization.gpu \
      --format=csv,noheader || true
  fi
else
  echo "warning: nvidia-smi not found" >&2
fi

CUDA_VISIBLE_DEVICES="$DEVICE" "$PYTHON" - <<'PY'
import sys

import torch

print(f"torch={torch.__version__} cuda_runtime={torch.version.cuda}", flush=True)
if not torch.cuda.is_available():
    print("GPU_UNAVAILABLE: torch.cuda.is_available() is false", file=sys.stderr)
    raise SystemExit(1)

device = torch.device("cuda:0")
values = torch.arange(1024, dtype=torch.float32, device=device)
result = (values * values).sum()
torch.cuda.synchronize(device)

print(f"gpu={torch.cuda.get_device_name(device)}")
print(f"test_result={result.item()}")
print("GPU_OK")
PY
