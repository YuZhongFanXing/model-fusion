#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCH_DIR="$ROOT_DIR/patches/vllm"
PATCH_MANIFEST="$PATCH_DIR/manifest.json"

VLLM_COMMIT=""
VLLM_VERSION="${VLLM_WHEEL_VERSION:-0.20.1rc1.dev50+g92879e12b.mminfer11}"
VLLM_VARIANT="${VLLM_WHEEL_VARIANT:-cu129}"
SOURCE_ARCHIVE="${VLLM_SOURCE_ARCHIVE:-}"
PYTHON="${VLLM_WHEEL_PYTHON:-$ROOT_DIR/.venv/bin/python}"
OUTPUT_DIR="${VLLM_WHEEL_OUTPUT_DIR:-$ROOT_DIR/artifacts/vllm/wheel}"
BUILD_ROOT="${VLLM_WHEEL_BUILD_ROOT:-}"
COMPAT_BINARY_ROOT="${VLLM_COMPAT_BINARY_ROOT:-}"

if [[ -z "$BUILD_ROOT" ]]; then
  BUILD_ROOT="$(mktemp -d /tmp/mm-infer-vllm-wheel.XXXXXX)"
fi

SOURCE_DIR="$BUILD_ROOT/vllm"
DIST_DIR="$BUILD_ROOT/dist"
BUILD_LOG="$BUILD_ROOT/build.log"

if [[ ! "$VLLM_VERSION" =~ ^0\.20\.1rc1\.dev50\+g92879e12b\.mminfer[0-9]+$ ]]; then
  echo "VLLM_WHEEL_VERSION must match the fixed base and mminferN suffix: $VLLM_VERSION" >&2
  exit 2
fi

case "$(uname -m)" in
  x86_64|aarch64)
    BUILD_PLATFORM_TAG="manylinux_2_31_$(uname -m)"
    PLATFORM_TAG="linux_$(uname -m)"
    ;;
  *)
    echo "unsupported wheel architecture: $(uname -m)" >&2
    exit 2
    ;;
esac

if [[ ! -x "$PYTHON" ]]; then
  echo "wheel build Python is not executable: $PYTHON" >&2
  exit 2
fi
if ! VLLM_COMMIT="$(
  PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$PYTHON" -m mm_infer.maintenance.vllm_patch_manifest \
      --manifest "$PATCH_MANIFEST" \
      --patch-dir "$PATCH_DIR" \
      --skip-runtime-lock \
      --print-upstream-commit
)"; then
  exit 2
fi
if [[ -z "$SOURCE_ARCHIVE" ]]; then
  echo "VLLM_SOURCE_ARCHIVE must name a tar.gz archive of vLLM commit $VLLM_COMMIT" >&2
  exit 2
fi
if [[ -z "$COMPAT_BINARY_ROOT" ]]; then
  echo "VLLM_COMPAT_BINARY_ROOT must name the validated vLLM extension root" >&2
  exit 2
fi
COMPAT_BINARY_ROOT="$(realpath "$COMPAT_BINARY_ROOT")"
if [[ ! -d "$COMPAT_BINARY_ROOT/vllm" ]]; then
  echo "compatible vLLM binary root is missing: $COMPAT_BINARY_ROOT" >&2
  exit 2
fi
if [[ -e "$SOURCE_DIR" ]]; then
  echo "temporary source directory already exists: $SOURCE_DIR" >&2
  exit 2
fi
if [[ ! -f "$SOURCE_ARCHIVE" ]]; then
  echo "vLLM source archive is missing: $SOURCE_ARCHIVE" >&2
  exit 2
fi

mkdir -p "$BUILD_ROOT" "$DIST_DIR" "$OUTPUT_DIR"

echo "Verifying patch manifest and compatible binaries..."
if ! patch_series_output="$(
  PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$PYTHON" -m mm_infer.maintenance.vllm_patch_manifest \
      --manifest "$PATCH_MANIFEST" \
      --patch-dir "$PATCH_DIR" \
      --compat-binary-root "$COMPAT_BINARY_ROOT" \
      --skip-runtime-lock \
      --print-series
)"; then
  exit 2
fi
mapfile -t patch_names <<<"$patch_series_output"
patches=()
for patch_name in "${patch_names[@]}"; do
  patches+=("$PATCH_DIR/$patch_name")
done

if [[ "${#patches[@]}" -eq 0 ]]; then
  echo "patch series is empty" >&2
  exit 2
fi

echo "Extracting vLLM source archive into $SOURCE_DIR..."
mkdir -p "$SOURCE_DIR"
tar -xzf "$SOURCE_ARCHIVE" -C "$SOURCE_DIR"

echo "Checking and applying ${#patches[@]} patches..."
git -C "$SOURCE_DIR" init -q
for patch_path in "${patches[@]}"; do
  git -C "$SOURCE_DIR" apply --recount --check "$patch_path"
  git -C "$SOURCE_DIR" apply --recount "$patch_path"
done

echo "Verifying patched vLLM tree..."
PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON" -m mm_infer.maintenance.vllm_patch_manifest \
    --manifest "$PATCH_MANIFEST" \
    --patch-dir "$PATCH_DIR" \
    --patched-tree-root "$SOURCE_DIR" \
    --skip-runtime-lock \
    --quiet

echo "Building vLLM $VLLM_VERSION with official $VLLM_VARIANT binaries..."
echo "Detailed build output: $BUILD_LOG"
if ! (
  cd "$SOURCE_DIR"
  VLLM_USE_PRECOMPILED=1 \
  VLLM_PRECOMPILED_WHEEL_COMMIT="$VLLM_COMMIT" \
  VLLM_PRECOMPILED_WHEEL_VARIANT="$VLLM_VARIANT" \
  VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX=1 \
  VLLM_VERSION_OVERRIDE="$VLLM_VERSION" \
    "$PYTHON" setup.py bdist_wheel \
      --dist-dir "$DIST_DIR" \
      --plat-name "$BUILD_PLATFORM_TAG"
) >"$BUILD_LOG" 2>&1; then
  echo "vLLM wheel build failed; last 200 log lines:" >&2
  tail -n 200 "$BUILD_LOG" >&2
  exit 1
fi
echo "vLLM wheel packaging completed."

mapfile -t wheels < <(find "$DIST_DIR" -maxdepth 1 -type f -name 'vllm-*.whl' -print)
if [[ "${#wheels[@]}" -ne 1 ]]; then
  echo "expected exactly one vLLM wheel, found ${#wheels[@]} in $DIST_DIR" >&2
  exit 1
fi

built_wheel="${wheels[0]}"
COMPAT_DIST_DIR="$BUILD_ROOT/compat-dist"
mkdir -p "$COMPAT_DIST_DIR"
PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -m mm_infer.maintenance.repack_vllm_wheel \
  --wheel "$built_wheel" \
  --binary-root "$COMPAT_BINARY_ROOT" \
  --output-dir "$COMPAT_DIST_DIR" \
  --platform-tag "$PLATFORM_TAG"
mapfile -t compat_wheels < <(find "$COMPAT_DIST_DIR" -maxdepth 1 -type f -name 'vllm-*.whl' -print)
if [[ "${#compat_wheels[@]}" -ne 1 ]]; then
  echo "expected exactly one compatible wheel, found ${#compat_wheels[@]}" >&2
  exit 1
fi
built_wheel="${compat_wheels[0]}"
wheel_name="$(basename "$built_wheel")"
output_wheel="$OUTPUT_DIR/$wheel_name"

"$PYTHON" -c '
import json
import sys
import zipfile
from hashlib import sha256

wheel_path, expected_version, manifest_path = sys.argv[1:]
with open(manifest_path, encoding="utf-8") as handle:
    expected_hashes = json.load(handle)["patched_tree_sha256"]
with zipfile.ZipFile(wheel_path) as wheel:
    names = set(wheel.namelist())
    required = set(expected_hashes) | {"vllm/_C.abi3.so", "vllm/_moe_C.abi3.so"}
    missing = sorted(required - names)
    if missing:
        raise SystemExit(f"wheel is missing required files: {missing}")
    mismatched = {
        name: sha256(wheel.read(name)).hexdigest()
        for name, expected in expected_hashes.items()
        if sha256(wheel.read(name)).hexdigest() != expected
    }
    if mismatched:
        raise SystemExit(f"wheel contains mismatched patched files: {mismatched}")
    metadata_names = [name for name in names if name.endswith(".dist-info/METADATA")]
    if len(metadata_names) != 1:
        raise SystemExit(f"expected one METADATA file, found {metadata_names}")
    metadata = wheel.read(metadata_names[0]).decode("utf-8")
    if f"Version: {expected_version}\n" not in metadata:
        raise SystemExit(f"wheel metadata does not contain Version: {expected_version}")
' "$built_wheel" "$VLLM_VERSION" "$PATCH_MANIFEST"

if [[ -e "$output_wheel" && "${VLLM_WHEEL_OVERWRITE:-0}" != "1" ]]; then
  echo "output wheel already exists; set VLLM_WHEEL_OVERWRITE=1 to replace it: $output_wheel" >&2
  exit 2
fi

cp "$built_wheel" "$output_wheel"
(
  cd "$OUTPUT_DIR"
  sha256sum "$wheel_name" | tee "$wheel_name.sha256"
)

printf '%s\n' \
  "vllm_commit=$VLLM_COMMIT" \
  "vllm_version=$VLLM_VERSION" \
  "precompiled_variant=$VLLM_VARIANT" \
  "compat_binary_root=$COMPAT_BINARY_ROOT" \
  "source_archive=$SOURCE_ARCHIVE" \
  "platform_tag=$PLATFORM_TAG" \
  "python=$PYTHON" \
  "build_root=$BUILD_ROOT" \
  >"$output_wheel.build-info"

echo "wheel=$output_wheel"
echo "sha256=$output_wheel.sha256"
echo "build_info=$output_wheel.build-info"
echo "temporary_build_root=$BUILD_ROOT"
