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
PYTHON_BIN="${PYTHON_BIN:-${MM_INFER_PYTHON:-.venv/bin/python}}"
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
PROJECT_ROOT="$ROOT_DIR"
mkdir -p "$RUNTIME_DIR"
exec 9>"$RUNTIME_DIR/.lifecycle.lock"
flock -n 9 || { echo "another start/stop operation is active" >&2; exit 1; }
GPU_RELEASE_TIMEOUT_S="${GPU_RELEASE_TIMEOUT_S:-60}"
STOP_SWEEP_PROJECT_PROCESSES="${MM_INFER_STOP_SWEEP_PROJECT_PROCESSES:-0}"

match_extended_regex() {
  local pattern="$1"
  if command -v rg >/dev/null 2>&1; then
    rg "$pattern"
  else
    grep -E "$pattern"
  fi
}

match_extended_regex_quiet() {
  local pattern="$1"
  if command -v rg >/dev/null 2>&1; then
    rg -q "$pattern"
  else
    grep -Eq "$pattern"
  fi
}

kill_tree() {
  local pid="$1"
  local signal="${2:-TERM}"
  local children
  children="$(ps -o pid= --ppid "$pid" 2>/dev/null || true)"
  if [[ -n "$children" ]]; then
    while IFS= read -r child_pid; do
      [[ -z "$child_pid" ]] && continue
      kill_tree "$child_pid" "$signal"
    done <<<"$children"
  fi
  kill -"$signal" "$pid" >/dev/null 2>&1 || true
}

stop_if_running() {
  local pid_file="$1"
  "$PYTHON_BIN" -m mm_infer.maintenance.process_registry stop --pid-file "$pid_file"
}

kill_port_processes() {
  local port="$1"
  local pids
  pids="$(ss -ltnp 2>/dev/null | match_extended_regex ":${port}\\b" | sed -n 's/.*pid=\([0-9]\+\).*/\1/p' | sort -u || true)"
  if [[ -z "$pids" ]]; then
    return 0
  fi
  while IFS= read -r pid; do
    [[ -z "$pid" ]] && continue
    command_line_belongs_to_project "$pid" || continue
    kill_tree "$pid" TERM
  done <<<"$pids"
}

command_line_belongs_to_project() {
  local pid="$1"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  [[ -r "/proc/$pid/cmdline" ]] || return 1
  local cmdline
  cmdline="$(tr '\0' ' ' 2>/dev/null <"/proc/$pid/cmdline" || true)"
  if [[ -n "$cmdline" && "$cmdline" == *"$PROJECT_ROOT"* ]]; then
    return 0
  fi
  local process_cwd
  process_cwd="$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)"
  [[ "$process_cwd" == "$PROJECT_ROOT" ]]
}

nvidia_compute_pids() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "WARNING: nvidia-smi not found; skipping GPU process detection." >&2
    return 2
  fi
  local output
  if ! output="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>&1)"; then
    local first_line
    first_line="$(printf '%s\n' "$output" | sed -n '1p')"
    echo "WARNING: nvidia-smi compute PID query failed: $first_line" >&2
    return 2
  fi
  printf '%s\n' "$output" | while IFS= read -r pid; do
    pid="${pid//[[:space:]]/}"
    [[ "$pid" =~ ^[0-9]+$ ]] && echo "$pid"
  done
}

project_gpu_pids() {
  local rows
  rows="$(nvidia_compute_pids)" || return $?
  if [[ -z "$rows" ]]; then
    return 0
  fi
  while IFS= read -r pid; do
    pid="${pid//[[:space:]]/}"
    [[ -z "$pid" ]] && continue
    [[ "$pid" == "$$" ]] && continue
    command_line_belongs_to_project "$pid" && echo "$pid"
  done <<<"$rows"
  return 0
}

kill_project_gpu_processes() {
  local pids
  pids="$(project_gpu_pids)" || return $?
  if [[ -z "$pids" ]]; then
    return 0
  fi
  echo "stopping project GPU processes:"
  while IFS= read -r pid; do
    [[ -z "$pid" ]] && continue
    ps -o pid=,comm=,args= -p "$pid" 2>/dev/null || true
    kill_tree "$pid" TERM
  done <<<"$pids"
  sleep 3
  pids="$(project_gpu_pids)" || return $?
  if [[ -z "$pids" ]]; then
    return 0
  fi
  echo "force-killing project GPU processes:"
  while IFS= read -r pid; do
    [[ -z "$pid" ]] && continue
    ps -o pid=,comm=,args= -p "$pid" 2>/dev/null || true
    kill_tree "$pid" KILL
  done <<<"$pids"
}

wait_project_gpu_released() {
  local timeout_s="${1:-60}"
  local start_ts
  start_ts="$(date +%s)"
  while true; do
    local pids
    pids="$(project_gpu_pids)" || return $?
    if [[ -z "$pids" ]]; then
      return 0
    fi
    if (( "$(date +%s)" - start_ts >= timeout_s )); then
      return 1
    fi
    sleep 1
  done
}

stop_if_running "$RUNTIME_DIR/gateway.pid" 5
stop_if_running "$RUNTIME_DIR/main.pid" 5
stop_if_running "$RUNTIME_DIR/domain-$DOMAIN_KEY.pid" 5
stop_if_running "$RUNTIME_DIR/domain.pid" 5
stop_if_running "$RUNTIME_DIR/control-plane.pid" 5
stop_if_running "$RUNTIME_DIR/host-log.pid" 5

if [[ "$STOP_SWEEP_PROJECT_PROCESSES" == "1" ]]; then
  for port in "$PUBLIC_PORT" "$MAIN_PORT" "$DOMAIN_PORT" "$CONTROL_PORT"; do
    kill_port_processes "$port"
  done

  GPU_CHECK_SKIPPED=0
  if ! kill_project_gpu_processes; then
    GPU_CHECK_SKIPPED=1
  fi

  if (( GPU_CHECK_SKIPPED )); then
    echo "WARNING: nvidia-smi unavailable; skipped GPU memory verification." >&2
  elif wait_project_gpu_released "$GPU_RELEASE_TIMEOUT_S"; then
    echo "GPU memory released."
  else
    echo "ERROR: project processes still using GPU after ${GPU_RELEASE_TIMEOUT_S}s" >&2
    exit 1
  fi
else
  echo "shared-server stop: skipped repository-wide port and GPU process sweep"
fi

remaining_ports=""
for port in "$PUBLIC_PORT" "$MAIN_PORT" "$DOMAIN_PORT" "$CONTROL_PORT"; do
  if ss -ltn 2>/dev/null | match_extended_regex_quiet ":${port}\\b"; then
    remaining_ports="${remaining_ports}${remaining_ports:+ }$port"
  fi
done
if [[ -n "$remaining_ports" ]]; then
  echo "ERROR: ports still in use after stopping recorded process groups: $remaining_ports" >&2
  echo "Set MM_INFER_STOP_SWEEP_PROJECT_PROCESSES=1 only after confirming no other tests are running." >&2
  exit 1
fi

find "$RUNTIME_DIR" -maxdepth 1 -type s -name 'resident-*.sock' -delete 2>/dev/null || true
find "$RUNTIME_DIR" -maxdepth 1 -type f -name 'resident-*.sock.armed' -delete 2>/dev/null || true

echo "stopped runtime_dir=$RUNTIME_DIR config=$CONFIG"
