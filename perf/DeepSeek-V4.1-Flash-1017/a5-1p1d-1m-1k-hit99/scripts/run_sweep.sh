#!/usr/bin/env bash
set -euo pipefail

BASE=${BASE:-/mnt/pd-1m-20261130}
SMOKE_JSON=${SMOKE_JSON:-$BASE/runs/pd-ready/smoke.json}
RUN_TAG=${RUN_TAG:-$(date -u +%Y%m%dT%H%M%S)}
CONCURRENCY_LIST=${CONCURRENCY_LIST:-8 16 24}
STACK_DIR=${STACK_DIR:-$HOME/aisbench}
VENV_BIN=${VENV_BIN:-$STACK_DIR/venv/bin}
export BASE STACK_DIR VENV_BIN

for ((attempt = 0; attempt < 240; attempt++)); do
    if [[ -s $SMOKE_JSON && -x $VENV_BIN/ais_bench ]]; then
        break
    fi
    sleep 5
done
"$VENV_BIN/python" - "$SMOKE_JSON" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as file:
    assert json.load(file)["usage"]["completion_tokens"] == 8
PY

script=$(dirname "$(realpath "$0")")/bench_ais.sh
if [[ ${SHORT_PROBE:-1} == 1 ]]; then
    IN_LEN=8192 OUT_LEN=16 CONCURRENCY=2 DATA_NUM=8 SEED=2 \
        RUN_DIR=$BASE/runs/$RUN_TAG-ais-probe-8k bash "$script"
fi
SEED_OFFSET=${SEED_OFFSET:-200000}
for concurrency in $CONCURRENCY_LIST; do
    CONCURRENCY=$concurrency DATA_NUM=$((concurrency * 4)) SEED=$((SEED_OFFSET + concurrency * 10000)) \
        RUN_DIR=$BASE/runs/$RUN_TAG-ais-1m-c$concurrency bash "$script"
done
