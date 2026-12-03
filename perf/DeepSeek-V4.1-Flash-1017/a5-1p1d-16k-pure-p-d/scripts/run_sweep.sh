#!/usr/bin/env bash
set -euo pipefail

role=${1:?Usage: bash run_sweep.sh prefill|decode}
scenario_dir=$(dirname "$(realpath "$0")")
SERVE_SCRIPT=${SERVE_SCRIPT:-$scenario_dir/serve_pd.sh}
BENCH_SCRIPT=${BENCH_SCRIPT:-$scenario_dir/bench_ais.sh}
LOG_ROOT=${LOG_ROOT:-$HOME/perf/DeepSeek-V4.1-Flash-1017/a5-1p1d-16k-pure-p-d}
case $role in
    prefill)
        export HOST_IP=${P_HOST:-192.168.10.78} HOST_PORT=${P_PORT:-30001}
        concurrencies=${CONCURRENCIES:-8 16 32 48 64}
        smoke_output=1
        ;;
    decode)
        if [[ ${TRANSFER:-fake} == fake ]]; then
            export HOST_IP=127.0.0.1
        else
            export HOST_IP=${D_HOST:-192.168.6.13}
        fi
        export HOST_PORT=${D_PORT:-30002}
        concurrencies=${CONCURRENCIES:-32 64 96 128 160 192}
        smoke_output=65
        ;;
    *) printf 'Unknown role: %s\n' "$role" >&2; exit 2 ;;
esac
export LOG_ROOT
mkdir -p "$LOG_ROOT"
exec 9> "$LOG_ROOT/sweep.lock"
flock -n 9
if [[ $(npu-smi info | grep -c 'No running processes found in NPU') != 8 ]]; then
    printf 'The sweep requires eight idle NPUs.\n' >&2
    exit 1
fi
run=$(mktemp -d "$LOG_ROOT/$role-${MOE:-deepep}-replay${BOUNDED_REPLAY:-0}.XXXXXX")
printf 'Experiment: %s\n' "$run"
exec > >(tee -a "$run/driver.log") 2>&1

setsid bash "$SERVE_SCRIPT" "$role" > "$run/server.log" 2>&1 9>&- &
pid=$!
printf '%s\n' "$pid" > "$run/server.pid"
stop_server() {
    if ps -g "$pid" -o stat= | grep '^[^Z]' >/dev/null; then
        kill -TERM -- "-$pid" 2>/dev/null || true
    fi
    for ((attempt=0; attempt<10; attempt++)); do
        if ! ps -g "$pid" -o stat= | grep '^[^Z]' >/dev/null; then break; fi
        sleep 1
    done
    if ps -g "$pid" -o stat= | grep '^[^Z]' >/dev/null; then
        kill -KILL -- "-$pid" 2>/dev/null || true
    fi
    wait "$pid" 2>/dev/null || true
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

health_url="http://$HOST_IP:$HOST_PORT/model_info"
for ((attempt=1; attempt<=180; attempt++)); do
    if curl -fsS --max-time 3 "$health_url" >/dev/null 2>&1; then break; fi
    if ! kill -0 "$pid" 2>/dev/null; then
        printf 'Server exited. See %s/server.log\n' "$run" >&2
        exit 1
    fi
    sleep 5
done
curl -fsS --max-time 5 "$health_url" >/dev/null
printf 'SERVER_READY\n'
RUN_DIR="$run/smoke" CONCURRENCY=4 DATA_NUM=8 WARMUP_REQUESTS=0 OUT_LEN=$smoke_output \
    SUMMARIZER=default_perf bash "$BENCH_SCRIPT" "$role"
printf 'SMOKE_OK\n'

for cc in $concurrencies; do
    RUN_DIR="$run/c$cc" CONCURRENCY=$cc SUMMARIZER=stable_stage bash "$BENCH_SCRIPT" "$role"
    printf 'CASE_OK c=%s\n' "$cc"
done
printf 'SWEEP_DONE\n'
