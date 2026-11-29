#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$ROOT_DIR/configs/locks/vllm-runtime.json"
REQUIREMENTS_FILE="$ROOT_DIR/requirements.txt"
VENV_PATH="${VLLM_RUNTIME_VENV:-$ROOT_DIR/.venv}"
WHEEL_PATH="${VLLM_RUNTIME_WHEEL:-}"
PYTHON_VERSION="3.12.13"
TORCH_BACKEND="cu129"
WHEEL_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv)
      VENV_PATH="$2"
      shift 2
      ;;
    --wheel)
      WHEEL_PATH="$2"
      shift 2
      ;;
    --wheel-only)
      WHEEL_ONLY=1
      shift
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$WHEEL_PATH" ]]; then
  mapfile -t wheels < <(find "$ROOT_DIR/artifacts/vllm/wheel" -maxdepth 1 -type f -name 'vllm-*.whl' -print 2>/dev/null)
  if [[ "${#wheels[@]}" -ne 1 ]]; then
    echo "expected exactly one wheel in artifacts/vllm/wheel; pass --wheel explicitly" >&2
    exit 2
  fi
  WHEEL_PATH="${wheels[0]}"
fi

WHEEL_PATH="$(realpath "$WHEEL_PATH")"
VENV_PATH="$(realpath -m "$VENV_PATH")"

if [[ ! -f "$WHEEL_PATH" ]]; then
  echo "vLLM wheel does not exist: $WHEEL_PATH" >&2
  exit 2
fi
if [[ ! -f "$MANIFEST" || ! -f "$REQUIREMENTS_FILE" ]]; then
  echo "runtime manifest or requirements file is missing" >&2
  exit 2
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required to create and install the runtime environment" >&2
  exit 2
fi

if [[ ! -x "$VENV_PATH/bin/python" ]]; then
  if [[ -e "$VENV_PATH" && -n "$(find "$VENV_PATH" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]]; then
    echo "refusing to create a venv in a non-empty directory: $VENV_PATH" >&2
    exit 2
  fi
  echo "Creating $VENV_PATH with CPython $PYTHON_VERSION..."
  uv venv --python "$PYTHON_VERSION" --seed "$VENV_PATH"
fi

PYTHON="$VENV_PATH/bin/python"
actual_python="$("$PYTHON" -c 'import platform; print(platform.python_version())')"
if [[ "$actual_python" != "$PYTHON_VERSION" ]]; then
  echo "Python version mismatch: actual=$actual_python expected=$PYTHON_VERSION" >&2
  exit 1
fi

expected_wheel="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["wheel"]["filename"])' "$MANIFEST")"
expected_sha="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["wheel"]["sha256"])' "$MANIFEST")"
actual_sha="$(sha256sum "$WHEEL_PATH" | cut -d' ' -f1)"
if [[ "$(basename "$WHEEL_PATH")" != "$expected_wheel" ]]; then
  echo "wheel filename mismatch: actual=$(basename "$WHEEL_PATH") expected=$expected_wheel" >&2
  exit 1
fi
if [[ "$actual_sha" != "$expected_sha" ]]; then
  echo "wheel SHA-256 mismatch: actual=$actual_sha expected=$expected_sha" >&2
  exit 1
fi

echo "Installing locked vLLM runtime into $VENV_PATH..."
install_args=(
  --python "$PYTHON"
  --reinstall-package vllm
)
if [[ "$WHEEL_ONLY" == "1" ]]; then
  install_args+=(--no-deps)
else
  install_args+=(
    --torch-backend "$TORCH_BACKEND"
    --requirements "$REQUIREMENTS_FILE"
    --strict
  )
fi
uv pip install "${install_args[@]}" "$WHEEL_PATH"

uv pip check --python "$PYTHON"
PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -m mm_infer.maintenance.verify_vllm_install \
  --manifest "$MANIFEST" \
  --wheel "$WHEEL_PATH"

echo "vllm_runtime_venv=$VENV_PATH"
echo "vllm_runtime_wheel=$WHEEL_PATH"
