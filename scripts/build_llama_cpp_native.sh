#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
LLAMA_ROOT=${LLAMA_ROOT:-$PWD/models/llama.cpp}
RUNTIME_PYTHON=${RUNTIME_PYTHON:-$PWD/var/runtime/dsx-validation/bin/python}
FASTCOMMIT_EXT=$("$RUNTIME_PYTHON" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
FASTCOMMIT_ROOT=tokenizer_assets/phase3_scripts
if [[ ! -f "$FASTCOMMIT_ROOT/fastcommit$FASTCOMMIT_EXT" \
   || "$FASTCOMMIT_ROOT/fastcommit.cpp" -nt "$FASTCOMMIT_ROOT/fastcommit$FASTCOMMIT_EXT" \
   || "$FASTCOMMIT_ROOT/build_fastcommit.sh" -nt "$FASTCOMMIT_ROOT/fastcommit$FASTCOMMIT_EXT" ]]; then
  PY="$RUNTIME_PYTHON" bash "$FASTCOMMIT_ROOT/build_fastcommit.sh"
fi
mkdir -p var/bin
NATIVE_ARCH_FLAGS=()
if [[ "${MM_INFER_LLAMA_NATIVE_MARCH:-}" == "native" ]]; then
  NATIVE_ARCH_FLAGS+=(-march=native)
fi
if [[ "${MM_INFER_LLAMA_FAST_MATH:-1}" != "0" ]]; then
  NATIVE_ARCH_FLAGS+=(-ffast-math)
fi
g++ -std=c++17 -O2 "${NATIVE_ARCH_FLAGS[@]}" -I"$LLAMA_ROOT/include" -I"$LLAMA_ROOT/ggml/include" \
 -I"$LLAMA_ROOT/vendor/nlohmann" src/mm_infer/llama_cpp/native_worker.cpp \
 -L"$LLAMA_ROOT/build-cuda/bin" -Wl,-rpath,"$LLAMA_ROOT/build-cuda/bin" \
 -Wl,-rpath,"$PWD/var/lib/cuda-12.4" -lllama -lggml -lggml-base \
 -o var/bin/llama-native-worker
