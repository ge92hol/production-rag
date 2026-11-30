#!/usr/bin/env bash
# Prod_RAG's local LLM gateway: OMP auth-broker + OMP auth-gateway + LiteLLM.
#
#   RAG app --(LLM_API_KEY, model prod-rag-llm)--> LiteLLM 127.0.0.1:4100/v1
#           --(OMP gateway token)--> OMP auth-gateway 127.0.0.1:4110/v1
#           --> OMP auth-broker 127.0.0.1:8865 (existing local OMP credential store)
#
# Usage: gateway/gateway.sh start|stop|status
# Secrets are never printed: LITELLM_MASTER_KEY is the LLM_API_KEY line of ../.env and
# the OMP gateway bearer comes from `omp auth-gateway token`. Self-contained; reads no
# other project's configuration.
set -euo pipefail
cd "$(dirname "$0")"

OMP_BIN="${OMP_BIN:-/home/george2003/.local/opt/omp/omp}"
BROKER_PORT="${PROD_RAG_BROKER_PORT:-8865}"
OMP_PORT="${PROD_RAG_OMP_PORT:-4110}"
LITELLM_PORT="${PROD_RAG_LITELLM_PORT:-4100}"
RUN_DIR="$PWD/run"
LOG_DIR="$PWD/logs"
COMPONENTS=(broker omp litellm)

listening() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }

pid_of() {  # pid from our pid file, only if that process is still the binary we started
  local file="$RUN_DIR/$1.pid" pid
  [[ -f "$file" ]] || return 1
  pid="$(cat "$file")"
  kill -0 "$pid" 2>/dev/null || return 1
  grep -qaE 'omp|litellm' "/proc/$pid/cmdline" 2>/dev/null || return 1
  echo "$pid"
}

wait_for_port() {  # name port pid
  for _ in $(seq 120); do
    listening "$2" && return 0
    kill -0 "$3" 2>/dev/null || { echo "$1 exited during startup; see $LOG_DIR/$1.log" >&2; return 1; }
    sleep 0.5
  done
  echo "$1 did not open port $2 within 60s; see $LOG_DIR/$1.log" >&2
  kill "$3" 2>/dev/null || true
  return 1
}

launch() {  # name port command...
  local name="$1" port="$2"; shift 2
  if pid_of "$name" >/dev/null && listening "$port"; then
    echo "$name already running (pid $(pid_of "$name"))"; return
  fi
  if listening "$port"; then
    echo "Port $port is in use by a process this script does not own; refusing to start $name" \
         "(override with the PROD_RAG_*_PORT variables)." >&2
    return 1
  fi
  nohup "$@" >"$LOG_DIR/$name.log" 2>&1 &
  echo $! >"$RUN_DIR/$name.pid"
  wait_for_port "$name" "$port" $!
  echo "$name ready on 127.0.0.1:$port (pid $!)"
}

start() {
  mkdir -p "$RUN_DIR" "$LOG_DIR"
  # Never leave a half-started stack behind: any failure stops what this run started.
  STARTED_OK=0
  trap '[[ $STARTED_OK == 1 ]] || { echo "start failed; stopping started components" >&2; stop; }' EXIT
  [[ -x "$OMP_BIN" ]] || { echo "OMP binary not found at $OMP_BIN (set OMP_BIN)" >&2; exit 1; }
  [[ -x .venv/bin/litellm ]] || {
    echo "Missing gateway venv: python -m venv gateway/.venv && gateway/.venv/bin/pip install -r gateway/requirements.txt" >&2
    exit 1; }

  local master_key
  master_key="$(sed -n 's/^LLM_API_KEY=//p' ../.env 2>/dev/null | tail -n1 | sed -E "s/^(['\"])(.*)\1\$/\2/")"
  [[ -n "$master_key" ]] || { echo "Set LLM_API_KEY in Prod_RAG/.env (it is this gateway's client key)" >&2; exit 1; }

  export OMP_AUTH_BROKER_URL="http://127.0.0.1:$BROKER_PORT"
  launch broker "$BROKER_PORT" "$OMP_BIN" auth-broker serve "--bind=127.0.0.1:$BROKER_PORT"
  launch omp "$OMP_PORT" "$OMP_BIN" auth-gateway serve "--bind=127.0.0.1:$OMP_PORT"

  local omp_token
  omp_token="$("$OMP_BIN" auth-gateway token | tail -n1)"
  [[ -n "$omp_token" ]] || { echo "Could not obtain the OMP auth-gateway token" >&2; exit 1; }

  export OMP_GATEWAY_URL="http://127.0.0.1:$OMP_PORT/v1" OMP_GATEWAY_TOKEN="$omp_token"
  .venv/bin/python preflight.py

  export LITELLM_MASTER_KEY="$master_key" DEBUG=false LITELLM_MODE=PRODUCTION \
    LITELLM_LOCAL_MODEL_COST_MAP=True LITELLM_TELEMETRY=False
  launch litellm "$LITELLM_PORT" \
    .venv/bin/litellm --config litellm_config.yaml --host 127.0.0.1 --port "$LITELLM_PORT" --num_workers 1
  STARTED_OK=1
  echo "Prod_RAG gateway: http://127.0.0.1:$LITELLM_PORT/v1 (model alias prod-rag-llm)"
}

stop() {
  local name pid
  for ((i=${#COMPONENTS[@]}-1; i>=0; i--)); do
    name="${COMPONENTS[i]}"
    if pid="$(pid_of "$name")"; then
      kill "$pid" 2>/dev/null || true
      for _ in $(seq 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.25; done
      kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
      echo "stopped $name (pid $pid)"
    fi
    rm -f "$RUN_DIR/$name.pid"
  done
}

status() {
  local name pid
  for name in "${COMPONENTS[@]}"; do
    if pid="$(pid_of "$name")"; then echo "$name: running (pid $pid)"; else echo "$name: stopped"; fi
  done
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  status) status ;;
  *) echo "Usage: $0 start|stop|status" >&2; exit 2 ;;
esac
