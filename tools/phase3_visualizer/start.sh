#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRACE="${1:?Usage: start.sh TRACE.jsonl}"
TRACE="$(realpath "$TRACE")"
[[ -f "$TRACE" ]] || { printf 'Trace does not exist: %s\n' "$TRACE" >&2; exit 2; }
exec python3 "$ROOT_DIR/tools/phase3_visualizer/server.py" \
  --trace "$TRACE" --host "${PHASE3_VISUALIZER_HOST:-127.0.0.1}" \
  --port "${PHASE3_VISUALIZER_PORT:-8787}"
