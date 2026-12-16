#!/usr/bin/env bash
set -euo pipefail

BASE=${BASE:-/mnt/pd-1m-20261130}
SCRIPT_DIR=$(dirname "$(realpath "$0")")
PREFILL_URL=${PREFILL_URL:-http://192.168.10.78:30001}
DECODE_URL=${DECODE_URL:-http://192.168.6.13:30002}
ROUTER_URL=${ROUTER_URL:-http://127.0.0.1:30000}
LOG_DIR=${LOG_DIR:-$BASE/runs/pd-ready}

wait_for() {
    local url=$1
    local attempt
    for ((attempt = 0; attempt < 180; attempt++)); do
        if curl --noproxy '*' -fsS -m 3 "$url" >/dev/null 2>&1; then
            printf '%s ready\n' "$url"
            return 0
        fi
        sleep 5
    done
    printf '%s did not become ready\n' "$url" >&2
    return 1
}

wait_for "$PREFILL_URL/server_info"
wait_for "$DECODE_URL/server_info"
mkdir -p "$LOG_DIR"
for pidfile in "$LOG_DIR/router.pid" "$LOG_DIR/router-ready.pid"; do
    [[ -s $pidfile ]] || continue
    read -r prior < "$pidfile"
    if [[ -r /proc/$prior/comm ]] && [[ $(<"/proc/$prior/comm") == sgl-router ]]; then
        kill -TERM "$prior"
        for ((attempt = 0; attempt < 60; attempt++)); do
            [[ -r /proc/$prior/comm && $(<"/proc/$prior/comm") == sgl-router ]] || break
            sleep 1
        done
        if [[ -r /proc/$prior/comm && $(<"/proc/$prior/comm") == sgl-router ]]; then
            printf 'Router PID %s did not exit; not starting a second router.\n' "$prior" >&2
            exit 1
        fi
    fi
done
setsid bash "$SCRIPT_DIR/serve_pd_1p1d.sh" router > "$LOG_DIR/router-ready.log" 2>&1 < /dev/null &
router_pid=$!
printf '%s\n' "$router_pid" > "$LOG_DIR/router-ready.pid"
wait_for "$ROUTER_URL/readiness"
kill -0 "$router_pid"
for role in prefill decode; do
    url=$PREFILL_URL
    [[ $role == prefill ]] || url=$DECODE_URL
    curl --noproxy '*' -fsS -m 10 "$url/server_info" > "$LOG_DIR/$role-server-info.json"
    curl --noproxy '*' -fsS -m 10 "$url/model_info" > "$LOG_DIR/$role-model-info.json"
done

curl --noproxy '*' -fsS -m 180 -H 'Content-Type: application/json' \
    --data '{"model":"dsv4","messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":8,"ignore_eos":true,"temperature":0}' \
    "$ROUTER_URL/v1/chat/completions" | tee "$LOG_DIR/smoke.json"
python3 - "$LOG_DIR/smoke.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as file:
    response = json.load(file)
assert response["usage"]["completion_tokens"] == 8, response
PY
