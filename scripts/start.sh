#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-${MM_INFER_PYTHON:-$ROOT_DIR/.venv/bin/python}}"
if [[ ! -x "$PYTHON_BIN" && -x /root/my_project/phase3-code/jmuse-fusion/.venv/bin/python ]]; then
  PYTHON_BIN=/root/my_project/phase3-code/jmuse-fusion/.venv/bin/python
fi
CLI_BIN_DIR="$(dirname "$PYTHON_BIN")"
# The console commands normally live under .venv/bin/mm-infer-main,
# .venv/bin/mm-infer-domain, .venv/bin/mm-infer-gateway and
# .venv/bin/mm-infer-control-plane; CLI_BIN_DIR also permits the shared
# runtime fallback used by this checkout.
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python runtime not found: $PYTHON_BIN" >&2
  exit 1
fi

CONFIG="${CONFIG:-${MM_INFER_CONFIG:-configs/local.yaml}}"
START_MODE="start"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --check)
      START_MODE="check"
      shift
      ;;
    --dry-run)
      START_MODE="dry-run"
      shift
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

export PYTHONPATH="$ROOT_DIR/src:${PYTHONPATH:-}"
if [[ "${MM_INFER_LLAMA_TRANSPORT:-}" == "native" ]]; then
  # Native Phase3 performs cross-tokenizer conversion explicitly; do not apply
  # the legacy dual-vLLM identity gate during startup validation.
  export MM_INFER_PHASE3_CROSSTOKEN=1
fi
NATIVE_MODE=0
if [[ "${MM_INFER_LLAMA_TRANSPORT:-}" == "native" ]]; then
  NATIVE_MODE=1
  # Native workers use logical GPU indices for their isolated CUDA
  # processes.  The metadata config historically exposed only the Main
  # device (GPU 1), which made a worker configured for logical GPU 1 fail
  # before the service could start.  Native execution needs the full mask;
  # each worker then receives only its selected device in native_worker.py.
  export MM_INFER_LLAMA_NATIVE_VISIBLE_DEVICES="${MM_INFER_LLAMA_NATIVE_VISIBLE_DEVICES:-${MM_INFER_DSX_VISIBLE_GPUS:-0,1}}"
fi
START_PLAN="$("$PYTHON_BIN" -m mm_infer.cli.start_plan --config "$CONFIG")"
eval "$START_PLAN"
export HF_HOME
if [[ "${MM_INFER_LLAMA_TRANSPORT:-}" == "native" ]]; then
  NATIVE_MODE=1
fi

if [[ "${MM_INFER_LLAMA_TRANSPORT:-}" == "native" ]]; then
  for native_var in \
    MM_INFER_LLAMA_NATIVE_MAIN_MODEL \
    MM_INFER_LLAMA_NATIVE_BASE_MODEL \
    MM_INFER_LLAMA_NATIVE_DOMAIN_MODEL \
    MM_INFER_LLAMA_NATIVE_TOKENIZER \
    MM_INFER_LLAMA_BASE_TOKENIZER \
    MM_INFER_LLAMA_DOMAIN_TOKENIZER \
    MM_INFER_PHASE3_ASSIGNER_INDEX; do
    native_path="${!native_var:-}"
    if [[ -z "$native_path" ]]; then
      echo "native startup requires $native_var" >&2
      exit 1
    fi
    if [[ ! -e "$native_path" ]]; then
      echo "$native_var points to missing path: $native_path" >&2
      exit 1
    fi
  done
  native_fmgate_dir="${MM_INFER_PHASE3_FMGATE_DIR:-$ROOT_DIR/tokenizer_assets/phase3_scripts/revfm}"
  if ! compgen -G "$native_fmgate_dir/fmgate*.so" >/dev/null \
      && ! compgen -G "/root/my_project/phase3-code/jmuse-fusion/tokenizer_assets/phase3_scripts/revfm/fmgate*.so" >/dev/null; then
    echo "native startup requires a compiled fmgate extension" >&2
    exit 1
  fi
fi

for cli_path in \
  "$CLI_BIN_DIR/mm-infer-control-plane" \
  "$CLI_BIN_DIR/mm-infer-domain" \
  "$CLI_BIN_DIR/mm-infer-main" \
  "$CLI_BIN_DIR/mm-infer-gateway"; do
  if [[ ! -x "$cli_path" ]]; then
    echo "missing installed console command: $cli_path" >&2
    echo "run: $PYTHON_BIN -m pip install -e . --no-deps" >&2
    exit 1
  fi
done

if [[ "$START_MODE" == "dry-run" ]]; then
  "$PYTHON_BIN" -m mm_infer.cli.start_plan \
    --config "$CONFIG" \
    --format json
  if [[ "$DOMAIN_MODE" == "local" ]]; then
    "$CLI_BIN_DIR/mm-infer-domain" \
      --config "$CONFIG" \
      --validate-runner
  fi
  "$CLI_BIN_DIR/mm-infer-main" \
    --config "$CONFIG" \
    --once
  exit 0
fi

if [[ "$RUNTIME_DIR" != /* ]]; then
  RUNTIME_DIR="$ROOT_DIR/$RUNTIME_DIR"
fi
if [[ "$TRACE_DIR" != /* ]]; then
  TRACE_DIR="$ROOT_DIR/$TRACE_DIR"
fi
mkdir -p "$RUNTIME_DIR" "$TRACE_DIR"
exec 9>"$RUNTIME_DIR/.lifecycle.lock"
flock -n 9 || { echo "another start/stop operation is active" >&2; exit 1; }
"$PYTHON_BIN" -m mm_infer.maintenance.process_registry validate \
  --runtime-dir "$RUNTIME_DIR" --config "$CONFIG"

MAIN_TRACE_PATH="$TRACE_DIR/main-trace.jsonl"
IMPORTANT_LOG_PATH="${MM_INFER_PHASE1_IMPORTANT_LOG_PATH-$TRACE_DIR/main-important.log.txt}"

match_extended_regex_quiet() {
  local pattern="$1"
  if command -v rg >/dev/null 2>&1; then
    rg -q "$pattern"
  else
    grep -Eq "$pattern"
  fi
}

ensure_pid_running() {
  local pid_file="$1"
  local name="$2"
  if [[ ! -f "$pid_file" ]]; then
    echo "$name pid file missing: $pid_file" >&2
    return 1
  fi
  local pid
  pid="$(cat "$pid_file")"
  if ! "$PYTHON_BIN" -m mm_infer.maintenance.process_registry refresh --pid-file "$pid_file"; then
    echo "$name process exited: pid=$pid" >&2
    return 1
  fi
}

wait_http_ready() {
  local url="$1"
  local timeout_s="${2:-180}"
  local pid_file="${3:-}"
  local name="${4:-process}"
  local start_ts
  start_ts="$(date +%s)"
  while true; do
    if curl -sf "$url" >/dev/null 2>&1; then
      return 0
    fi
    if [[ -n "$pid_file" ]]; then
      ensure_pid_running "$pid_file" "$name"
    fi
    if (( "$(date +%s)" - start_ts >= timeout_s )); then
      echo "timeout waiting for $url" >&2
      return 1
    fi
    sleep 1
  done
}

wait_log_ready() {
  local log_file="$1"
  local marker="$2"
  local timeout_s="${3:-300}"
  local pid_file="${4:-}"
  local name="${5:-process}"
  local start_ts
  start_ts="$(date +%s)"
  while true; do
    if [[ -f "$log_file" ]] && grep -q "$marker" "$log_file" 2>/dev/null; then
      return 0
    fi
    if [[ -n "$pid_file" ]]; then
      ensure_pid_running "$pid_file" "$name"
    fi
    if (( "$(date +%s)" - start_ts >= timeout_s )); then
      echo "timeout waiting for '$marker' in $log_file" >&2
      return 1
    fi
    sleep 2
  done
}

wait_tcp_listen() {
  local port="$1"
  local name="$2"
  local timeout_s="${3:-180}"
  local pid_file="${4:-}"
  local start_ts
  start_ts="$(date +%s)"
  while true; do
    if ss -ltn 2>/dev/null | match_extended_regex_quiet ":${port}\\b"; then
      return 0
    fi
    if [[ -n "$pid_file" ]]; then
      ensure_pid_running "$pid_file" "$name"
    fi
    if (( "$(date +%s)" - start_ts >= timeout_s )); then
      echo "timeout waiting for $name to listen on port $port" >&2
      return 1
    fi
    sleep 1
  done
}

start_if_missing() {
  LAST_START_WAS_NEW=0
  local pid_file="$1"
  shift
  local log_file="$1"
  shift
  if [[ -f "$pid_file" ]]; then
    local pid
    pid="$(cat "$pid_file")"
    if "$PYTHON_BIN" -m mm_infer.maintenance.process_registry is-running --pid-file "$pid_file"; then
      echo "already running: pid=$pid ($pid_file)"
      return 0
    fi
    rm -f "$pid_file"
  fi
  "$PYTHON_BIN" -m mm_infer.maintenance.process_registry launch \
    --pid-file "$pid_file" --config "$CONFIG" --log-file "$log_file" -- "$@"
  LAST_START_WAS_NEW=1
}

stop_started_process() {
  local pid_file="$1"
  local name="$2"
  [[ -f "$pid_file" ]] || return 0
  "$PYTHON_BIN" -m mm_infer.maintenance.process_registry stop --pid-file "$pid_file"
}

STARTUP_COMPLETE=0
STARTED_CONTROL_PLANE=0
STARTED_DOMAIN=0
STARTED_MAIN=0
STARTED_GATEWAY=0
STARTED_HOST_LOG=0
LAST_START_WAS_NEW=0

cleanup_incomplete_start() {
  local status=$?
  if (( status == 0 || STARTUP_COMPLETE )); then
    return
  fi
  set +e
  if (( STARTED_GATEWAY )); then
    stop_started_process "$RUNTIME_DIR/gateway.pid" "Gateway"
  fi
  if (( STARTED_MAIN )); then
    stop_started_process "$RUNTIME_DIR/main.pid" "Main"
  fi
  if (( STARTED_DOMAIN )); then
    stop_started_process "$RUNTIME_DIR/domain-$DOMAIN_KEY.pid" "Domain"
  fi
  if (( STARTED_CONTROL_PLANE )); then
    stop_started_process "$RUNTIME_DIR/control-plane.pid" "ControlPlane"
  fi
  if (( STARTED_HOST_LOG )); then
    stop_started_process "$RUNTIME_DIR/host-log.pid" "HostLog"
  fi
}

trap cleanup_incomplete_start EXIT

pid_file_is_running() {
  local pid_file="$1"
  [[ -f "$pid_file" ]] || return 1
  "$PYTHON_BIN" -m mm_infer.maintenance.process_registry is-running --pid-file "$pid_file"
}

DOMAIN_ENDPOINT="$DOMAIN_ENDPOINT"
DOMAIN_HOST="${DOMAIN_ENDPOINT%:*}"
DOMAIN_PORT="${DOMAIN_ENDPOINT##*:}"
check_service_port() {
  local pid_file="$1"
  local port="$2"
  if ! pid_file_is_running "$pid_file"; then
    local listeners
    listeners="$(ss -ltn)"
    if match_extended_regex_quiet ":${port}\\b" <<<"$listeners"; then
      echo "port $port already in use without a matching owned service: $pid_file" >&2
      exit 1
    fi
  fi
}
if [[ "$START_MODE" == "start" ]]; then
  umask 077
  archive_args=()
  for service_pid in "$RUNTIME_DIR"/*.pid; do
    [[ "$service_pid" != "$RUNTIME_DIR/host-log.pid" ]] || continue
    if pid_file_is_running "$service_pid"; then
      archive_args+=(--reuse)
      break
    fi
  done
  if (( ${#archive_args[@]} == 0 )) && pid_file_is_running "$RUNTIME_DIR/host-log.pid"; then
    stop_started_process "$RUNTIME_DIR/host-log.pid" "HostLog"
  fi
  if [[ "$DOMAIN_MODE" == "local" && "$NATIVE_MODE" == "0" ]]; then
    archive_args+=(--domain "$DOMAIN_KEY")
  fi
  MM_INFER_LOG_RUN_DIR="$("$PYTHON_BIN" -m mm_infer.maintenance.run_archive \
    "$TRACE_DIR" "$RUNTIME_DIR" "$CONFIG" "${archive_args[@]}")"
  export MM_INFER_LOG_RUN_DIR
  exec > >(tee -a "$MM_INFER_LOG_RUN_DIR/startup.log" 9>&-) 2>&1
  echo "log_run_dir=$MM_INFER_LOG_RUN_DIR"
  start_if_missing "$RUNTIME_DIR/host-log.pid" "$MM_INFER_LOG_RUN_DIR/collector.log" \
    "$PYTHON_BIN" -m mm_infer.maintenance.host_log
  STARTED_HOST_LOG=$LAST_START_WAS_NEW
fi
check_service_port "$RUNTIME_DIR/control-plane.pid" "$CONTROL_PORT"
check_service_port "$RUNTIME_DIR/main.pid" "$MAIN_PORT"
check_service_port "$RUNTIME_DIR/gateway.pid" "$PUBLIC_PORT"
if [[ "$DOMAIN_MODE" == "local" && "$NATIVE_MODE" == "0" ]]; then
  check_service_port "$RUNTIME_DIR/domain-$DOMAIN_KEY.pid" "$DOMAIN_PORT"
fi
if [[ "$DOMAIN_MODE" == "local" && "$NATIVE_MODE" == "0" ]]; then
    "$CLI_BIN_DIR/mm-infer-domain" \
      --config "$CONFIG" \
      --active-domain "$DOMAIN_KEY" \
      --validate-runner
fi

gpu_requirements=()
if ! pid_file_is_running "$RUNTIME_DIR/main.pid"; then
  gpu_requirements+=(
    --require "main|$MAIN_CUDA|$MAIN_GPU_MEMORY_UTILIZATION"
  )
fi
if [[ "$DOMAIN_MODE" == "local" && "$NATIVE_MODE" == "0" ]]; then
  case "$DOMAIN_RUNNER" in
    dual-vllm)
      if ! pid_file_is_running "$RUNTIME_DIR/domain-$DOMAIN_KEY.pid"; then
        gpu_requirements+=(
          --require "domain-base|$DOMAIN_BASE_CUDA|$DOMAIN_BASE_GPU_MEMORY_UTILIZATION"
          --require "domain|$DOMAIN_CUDA|$DOMAIN_GPU_MEMORY_UTILIZATION"
        )
      fi
      ;;
  esac
fi
if (( ${#gpu_requirements[@]} )); then
  "$PYTHON_BIN" -m mm_infer.maintenance.gpu_preflight \
    "${gpu_requirements[@]}"
else
  echo "GPU preflight skipped: all GPU services are already running"
fi

if [[ "$START_MODE" == "check" ]]; then
  "$PYTHON_BIN" -m mm_infer.cli.start_plan \
    --config "$CONFIG" \
    --format json
  echo "configuration and GPU preflight checks passed"
  exit 0
fi

start_if_missing "$RUNTIME_DIR/control-plane.pid" "$RUNTIME_DIR/control-plane.log" \
  "$CLI_BIN_DIR/mm-infer-control-plane" \
    --config "$CONFIG" \
    --host "$CONTROL_HOST" \
    --port "$CONTROL_PORT"
STARTED_CONTROL_PLANE=$LAST_START_WAS_NEW

wait_tcp_listen "$CONTROL_PORT" "ControlPlane" 60 "$RUNTIME_DIR/control-plane.pid"

main_args=(
  --config "$CONFIG"
  --active-domain "$DOMAIN_KEY"
  --port "$MAIN_PORT"
  --trace-path "$MAIN_TRACE_PATH"
  --control-plane-target "$CONTROL_HOST:$CONTROL_PORT"
)
if [[ "$NATIVE_MODE" == "1" ]]; then
  # Native Main owns the in-process Base/Domain workers.  The legacy
  # prompt-prefix gate applies only to an external Domain service and would
  # silently turn a native request into Main-only inference.
  main_args+=(--skip-domain-route-prefix-check)
fi

if [[ "$DOMAIN_MODE" == "local" && "$NATIVE_MODE" == "0" ]]; then
  start_if_missing "$RUNTIME_DIR/domain-$DOMAIN_KEY.pid" "$RUNTIME_DIR/domain-$DOMAIN_KEY.log" \
    env MM_INFER_ACCELERATION_MODE="$ACCELERATION_MODE" \
      MM_INFER_PHASE1_DOMAIN_STATUS_PATH="$RUNTIME_DIR/domain-worker-status.json" \
    "$CLI_BIN_DIR/mm-infer-domain" \
      --config "$CONFIG" \
    --active-domain "$DOMAIN_KEY" \
      --host "$DOMAIN_HOST" \
      --port "$DOMAIN_PORT" \
      --control-plane-target "$CONTROL_HOST:$CONTROL_PORT"
  STARTED_DOMAIN=$LAST_START_WAS_NEW
  # Main and Domain share GPU 0 in the current two-GPU layout.  Complete
  # Domain's resident Base+Domain preload before starting Main so CUDA graph
  # capture and KV-cache profiling do not overlap at the allocator peak.
  domain_log="$RUNTIME_DIR/domain-$DOMAIN_KEY.log"
  domain_pid="$RUNTIME_DIR/domain-$DOMAIN_KEY.pid"
  echo "waiting for Domain model preload before starting Main..."
  if [[ "$DOMAIN_RUNNER" == "passive" ]]; then
    wait_log_ready "$domain_log" "Formalized Domain service started" 60 "$domain_pid" "Domain"
  else
    wait_log_ready "$domain_log" "ready to serve" "$STARTUP_TIMEOUT_S" "$domain_pid" "Domain"
  fi
  wait_tcp_listen "$DOMAIN_PORT" "Domain" 60 "$domain_pid"
fi

start_if_missing "$RUNTIME_DIR/main.pid" "$RUNTIME_DIR/main.log" \
  env MM_INFER_PHASE1_IMPORTANT_LOG_PATH="$IMPORTANT_LOG_PATH" \
  "$CLI_BIN_DIR/mm-infer-main" "${main_args[@]}"
STARTED_MAIN=$LAST_START_WAS_NEW

echo "waiting for Main model to load..."
wait_http_ready "http://$MAIN_HOST:$MAIN_PORT/health" "$STARTUP_TIMEOUT_S" "$RUNTIME_DIR/main.pid" "Main"

start_if_missing "$RUNTIME_DIR/gateway.pid" "$RUNTIME_DIR/gateway.log" \
  "$CLI_BIN_DIR/mm-infer-gateway" \
    --config "$CONFIG" \
    --host "$PUBLIC_HOST" \
    --port "$PUBLIC_PORT" \
    --public-base-url "$PUBLIC_BASE_URL" \
    --control-plane-target "$CONTROL_HOST:$CONTROL_PORT" \
    --vllm-backend-url "http://$MAIN_HOST:$MAIN_PORT" \
    --main-trace-path "$MAIN_TRACE_PATH" \
    --proxy-timeout-s "$PROXY_TIMEOUT_S"
STARTED_GATEWAY=$LAST_START_WAS_NEW

wait_http_ready "http://$PUBLIC_HOST:$PUBLIC_PORT/health" 180 "$RUNTIME_DIR/gateway.pid" "Gateway"
for pid_file in "$RUNTIME_DIR"/*.pid; do
  "$PYTHON_BIN" -m mm_infer.maintenance.process_registry refresh --pid-file "$pid_file"
done
STARTUP_COMPLETE=1

cat <<EOF
runtime_dir=$RUNTIME_DIR
config=$CONFIG
public_api=http://$PUBLIC_HOST:$PUBLIC_PORT
vllm_backend=http://$MAIN_HOST:$MAIN_PORT
control_plane=$CONTROL_HOST:$CONTROL_PORT
domain=$DOMAIN_ENDPOINT
active_domain=$DOMAIN_KEY
acceleration_mode=$ACCELERATION_MODE
domain_model_name=$DOMAIN_MODEL_NAME
trace_dir=$TRACE_DIR
main_trace=$MAIN_TRACE_PATH
important_log=$IMPORTANT_LOG_PATH
EOF
