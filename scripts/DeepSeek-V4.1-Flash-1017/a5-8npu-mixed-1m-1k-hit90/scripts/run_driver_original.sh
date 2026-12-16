#!/usr/bin/env bash
set -eo pipefail
RUN_DIR=/mnt/pd-1m-20261130/runs/mixed-cfg10b-a2av-fuse-c9k-m84-b16-ms
SERVE_SCRIPT=/mnt/share/y00627667/scripts/DeepSeek-V4.1-Flash-1017/A5/serve_mixed_single_node.sh
BENCH_SCRIPT=/mnt/share/y00627667/scripts/DeepSeek-V4.1-Flash-1017/perf/bench_ais.sh

echo "=== LAUNCH SERVER $(date -u +%FT%TZ) ==="
SPEC=0 \
MEM_FRACTION=0.84 \
GRAPH=1 \
GRAPH_BS="1 2 4 8 12 16" \
MAX_RUNNING=128 \
CHUNKED_PREFILL=73728 \
MAX_PREFILL_TOKENS=131072 \
PREFILL_DECODE_INTERVAL=0 \
EP_SIZE=8 \
MOE_A2A_BACKEND=ascend_ops \
MOE_ASCEND_OPS_CONFIG='{"prefill":"alltoallv","decode":"low_latency"}' \
DISPATCH=16 \
SGLANG_OPT_FUSE_WQA_WKV=1 \
SGLANG_NPU_USE_MULTI_STREAM=1 \
SGLANG_ENABLE_WAR_BARRIER=1 \
SGLANG_FORCE_COARSE_WAR_BARRIER=0 \
HCCL_EXEC_TIMEOUT=600 \
ACL_DEVICE_SYNC_TIMEOUT=600 \
  bash "$SERVE_SCRIPT" mixed > "$RUN_DIR/server.log" 2>&1 &
SERVER_PID=$!
echo "$SERVER_PID" > "$RUN_DIR/server.pid"

for i in $(seq 1 360); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "SERVER_EXITED_EARLY $(date -u +%FT%TZ)"
    tail -n 50 "$RUN_DIR/server.log"
    exit 1
  fi
  if curl -sf http://127.0.0.1:30000/health >/dev/null 2>&1; then
    echo "SERVER_READY $(date -u +%FT%TZ)"
    break
  fi
  sleep 2
done
if ! curl -sf http://127.0.0.1:30000/health >/dev/null 2>&1; then
  echo "SERVER_TIMEOUT $(date -u +%FT%TZ)"
  exit 1
fi

grep -E "Capture .*NPU graph end|max_total_num_tokens=|DSV4 pool sizes" "$RUN_DIR/server.log" | grep "DP0 TP0" | tail -n 8 || true

python3 - <<'PY'
import json, urllib.request
req = urllib.request.Request(
    "http://127.0.0.1:30000/v1/chat/completions",
    data=json.dumps({
        "model": "dsv4",
        "messages": [{"role": "user", "content": "Say hello in 5 words."}],
        "max_tokens": 16,
        "temperature": 0.0,
    }).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=120) as resp:
    d = json.loads(resp.read().decode())
print("SMOKE_OK", d.get("usage"), d["choices"][0]["message"].get("content", "")[:60])
PY

(
  max_hbm=0
  while kill -0 "$SERVER_PID" 2>/dev/null; do
    cur=$(npu-smi info 2>/dev/null | grep -oE '[0-9]+[[:space:]]*/[[:space:]]*98304' | awk -F/ '{gsub(/ /,"",$1); if($1+0 > m) m=$1+0} END{print m+0}')
    if [ "${cur:-0}" -gt "$max_hbm" ]; then
      max_hbm=$cur
      echo "HBM_PEAK $(date -u +%FT%TZ) max_mb=${max_hbm}/98304" >> "$RUN_DIR/hbm_peak.log"
    fi
    sleep 5
  done
) &
SAMPLER_PID=$!
trap 'kill "$SAMPLER_PID" 2>/dev/null || true' EXIT

run_case() {
  local name=$1 cc=$2 dn=$3 seed=$4
  local out_dir="/mnt/pd-1m-20261130/runs/${name}"
  echo "=== START ${name} (cc=${cc} data_num=${dn} seed=${seed} hit=90) $(date -u +%FT%TZ) ==="
  rm -rf "$out_dir"
  NPU_NUM=8 \
  IN_LEN=1000000 \
  OUT_LEN=1024 \
  HIT_PCT=90 \
  CONCURRENCY="$cc" \
  DATA_NUM="$dn" \
  SEED="$seed" \
  URL="http://127.0.0.1:30000" \
  PREFILL_URL="http://127.0.0.1:30000" \
  RUN_DIR="$out_dir" \
    bash "$BENCH_SCRIPT" 2>&1 | tee "$RUN_DIR/${name}.log"
  echo "=== SUMMARY ${name} $(date -u +%FT%TZ) ==="
  cat "$out_dir/aisbench_result.csv" 2>/dev/null || true
  cat "$out_dir/verification.json" 2>/dev/null || true
  grep "DP0 TP0 EP0" "$RUN_DIR/server.log" | grep "Decode batch" | tail -n 5 || true
  tail -n 3 "$RUN_DIR/hbm_peak.log" 2>/dev/null || true
}

run_case mixed-cfg10b-c48 48 96 104800
run_case mixed-cfg10b-c64 64 128 106400
run_case mixed-cfg10b-c96 96 192 109600
run_case mixed-cfg10b-c128 128 128 101280

echo "=== ALL_DONE $(date -u +%FT%TZ) ==="
