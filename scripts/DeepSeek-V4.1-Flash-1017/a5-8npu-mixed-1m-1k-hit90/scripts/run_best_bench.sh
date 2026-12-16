#!/usr/bin/env bash
set -euo pipefail

# Single-node 8-NPU A5 mixed 1M/1K/90%-hit benchmark runner (Champion: mixed-cfg10b).
# Usage:
#   bash run_best_bench.sh              # default: single run at C=128 (DATA_NUM=128, SEED=101280)
#   CONCURRENCY=96 DATA_NUM=192 SEED=109600 bash run_best_bench.sh
#   MODE=sweep bash run_best_bench.sh   # run C=48 / 64 / 96 / 128 in sequence

SCRIPT_DIR=$(dirname "$(realpath "$0")")
BASE=${BASE:-/mnt/pd-1m-20261130}
PORT=${PORT:-30000}
ROUTER_HOST=${ROUTER_HOST:-127.0.0.1}
PREFILL_URL=${PREFILL_URL:-http://${ROUTER_HOST}:${PORT}}
IN_LEN=${IN_LEN:-1000000}
OUT_LEN=${OUT_LEN:-1024}
HIT_PCT=${HIT_PCT:-90}
NPU_NUM=${NPU_NUM:-8}
DP=${DP:-8}
MODE=${MODE:-single}
TAG=${TAG:-mixed-cfg10b-$(date -u +%Y%m%dT%H%M%S)}

run_one() {
    local cc=$1 dn=$2 seed=$3 name=$4
    local out_dir="${RUN_DIR:-$BASE/runs/${name}}"
    echo "=== START ${name} (cc=${cc} data_num=${dn} seed=${seed} hit=${HIT_PCT}%) $(date -u +%FT%TZ) ==="
    rm -rf "$out_dir"
    BASE="$BASE" \
    ROUTER_HOST="$ROUTER_HOST" \
    ROUTER_PORT="$PORT" \
    PREFILL_URL="$PREFILL_URL" \
    NPU_NUM="$NPU_NUM" \
    DP="$DP" \
    IN_LEN="$IN_LEN" \
    OUT_LEN="$OUT_LEN" \
    HIT_PCT="$HIT_PCT" \
    CONCURRENCY="$cc" \
    DATA_NUM="$dn" \
    SEED="$seed" \
    RUN_DIR="$out_dir" \
        bash "$SCRIPT_DIR/bench_ais.sh"
    echo "=== SUMMARY ${name} $(date -u +%FT%TZ) ==="
    cat "$out_dir/aisbench_result.csv"
    cat "$out_dir/verification.json"
}

if [[ $MODE == sweep ]]; then
    unset RUN_DIR
    run_one 48  96  104800 "${TAG}-c48"
    run_one 64  128 106400 "${TAG}-c64"
    run_one 96  192 109600 "${TAG}-c96"
    run_one 128 128 101280 "${TAG}-c128"
else
    CC=${CONCURRENCY:-128}
    DN=${DATA_NUM:-128}
    SD=${SEED:-101280}
    run_one "$CC" "$DN" "$SD" "${TAG}-c${CC}"
fi
