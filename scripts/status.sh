#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG="${CONFIG:-${MM_INFER_CONFIG:-configs/local.yaml}}"
RUNTIME_DIR_OVERRIDE="${RUNTIME_DIR:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

export PYTHONPATH="$ROOT_DIR/src:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-${MM_INFER_PYTHON:-$ROOT_DIR/.venv/bin/python}}"
if [[ ! -x "$PYTHON_BIN" && -x /root/my_project/phase3-code/jmuse-fusion/.venv/bin/python ]]; then
  PYTHON_BIN=/root/my_project/phase3-code/jmuse-fusion/.venv/bin/python
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3 || command -v python || true)"
fi
if [[ -z "$PYTHON_BIN" || ! -x "$PYTHON_BIN" ]]; then
  echo "unable to find Python; set PYTHON_BIN or MM_INFER_PYTHON" >&2
  exit 127
fi
START_PLAN="$($PYTHON_BIN -m mm_infer.cli.start_plan --config "$CONFIG")"
eval "$START_PLAN"
RUNTIME_DIR="${RUNTIME_DIR_OVERRIDE:-$RUNTIME_DIR}"
BASE_URL="${BASE_URL:-$PUBLIC_BASE_URL}"
"$PYTHON_BIN" -m mm_infer.maintenance.process_registry validate \
  --runtime-dir "$RUNTIME_DIR" --config "$CONFIG"

owned_service_running() {
  "$PYTHON_BIN" -m mm_infer.maintenance.process_registry is-running --pid-file "$1"
}

if ! command -v jq >/dev/null 2>&1; then
  echo "jq is required for scripts/status.sh" >&2
  exit 1
fi

fetch() {
  local path="$1"
  curl -sS --max-time 5 "$BASE_URL$path"
}

echo "config=$CONFIG"
echo "runtime_dir=$RUNTIME_DIR"
echo "base_url=$BASE_URL"
echo "acceleration_mode=$ACCELERATION_MODE"
if [[ "$ACCELERATION_MODE" == "optimized" ]]; then
  echo "fusion_implementation=gpu_sparse_versioned_async"
else
  echo "fusion_implementation=cpu_sparse_sync_dispatch"
fi
echo "main_cuda=$MAIN_CUDA"
echo "domain_base_cuda=$DOMAIN_BASE_CUDA"
echo "domain_cuda=$DOMAIN_CUDA"

for name in control-plane main gateway host-log; do
  pid_file="$RUNTIME_DIR/$name.pid"
  if owned_service_running "$pid_file"; then
    echo "$name=running pid=$(cat "$pid_file")"
  else
    echo "$name=stopped"
  fi
done
worker_status="$RUNTIME_DIR/domain-worker-status.json"
domain_pid_file="$RUNTIME_DIR/domain-$DOMAIN_KEY.pid"
if [[ -f "$worker_status" ]] \
  && [[ -f "$domain_pid_file" ]] \
  && owned_service_running "$domain_pid_file"; then
  jq -r '
    "domain_worker_implementation=\(.implementation // "unknown")",
    (.workers[]? | "domain_worker role=\(.role) pid=\(.pid) device=\(.device_selector)")
  ' "$worker_status"
fi
for pid_file in "$RUNTIME_DIR"/domain*.pid; do
  [[ -e "$pid_file" ]] || continue
  name="$(basename "$pid_file" .pid)"
  if owned_service_running "$pid_file"; then
    echo "$name=running pid=$(cat "$pid_file")"
  else
    echo "$name=stopped"
  fi
done

health="$(fetch /health 2>/dev/null || true)"
if [[ -z "$health" ]]; then
  echo "gateway=unreachable"
  exit 1
fi

echo "$health" | jq -r '
  "gateway_status=\(.status // "unknown")",
  "vllm_backend=\(.checks.vllm_backend.status // "unknown")",
  "control_plane=\(.checks.control_plane.status // "unknown")",
  "registered_model_count=\(.checks.models.registered_model_count // 0)",
  "healthy_domain_count=\(.checks.models.healthy_domain_count // 0)",
  "routable_domain_count=\(.checks.models.routable_domain_count // 0)",
  "unavailable_domain_count=\(.checks.models.unavailable_domain_count // 0)"
'

models="$(fetch '/v1/models?include_unavailable=true&include_inactive=true' 2>/dev/null || true)"
if [[ -n "$models" ]]; then
  echo "models:"
  echo "$models" | jq -r '.data[]? | "  - \(.id) route=\(.mm_infer.route_type // "") status=\(.mm_infer.status // "") routable=\(.mm_infer.routable // true) block=\(.mm_infer.route_block_reason // "")"'
fi
