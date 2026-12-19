#!/usr/bin/env bash
# Use one native prefix warmup per DP rank. The 128 measured requests emit one token for TTFT.
set -euo pipefail
umask 077
script=$(realpath "$0")
metrics_url=http://127.0.0.1:30000/metrics
cd "$HOME/aisbench/tools"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
mkdir -p "$HOME/logs"
exec 9>"$HOME/logs/bench-l1.lock"
flock -n 9 || { printf 'AISBench is busy on this host.\n' >&2; exit 1; }
log=$(mktemp "$HOME/logs/bench-a5-prefill-64k-l1-cc32-$(date +%Y%m%d-%H%M%S)-XXXXXX.log")
printf 'Benchmark log: %s\n' "$log"
sha256sum "$script" > "$log.sha256"

collector=$(dirname "$script")/../../aisbench_metrics.py
if [[ -f $collector ]]; then
    capture=(python3 -I "$collector" "$log" "$metrics_url")
else
    printf 'Missing %s, skipping cache metrics.\n' "$collector" >&2
    capture=(cat)
fi

PYTHONUNBUFFERED=1 python3 aisbench_test.py \
    --input_len 65536 \
    --output_len 1 \
    --data_num 128 \
    --concurrency 32 \
    --dataset_type prefix_cache \
    --repeat_rate 90% \
    --prefix_num 1 \
    --prefix_test \
    --dp 8 \
    --npu_num 8 \
    --request_rate 0 \
    --seed 1 \
    --test_type stream 2>&1 | "${capture[@]}" 2>&1 | tee "$log"

# The first report covers warmup. Reuse the second for the official stable window.
mapfile -t outputs < <(awk '/aisbench.log copied to: / {print $NF}' "$log")
if [[ ${#outputs[@]} != 2 || ${outputs[1]} != "$HOME/aisbench/outputs/"* ]]; then
    printf 'Missing formal AISBench output. Check %s\n' "$log" >&2
    exit 1
fi
out=${outputs[1]}
folder=performances/vllm-api-stream-chat
mkdir "$out/stable"
mkdir -p "$out/stable/$folder"
cp -r --reflink=auto "$out/$folder/"{gsm8k_details.jsonl,db_data} "$out/stable/$folder/"
ais_bench \
    --models vllm_api_chat_temp \
    --datasets gsm8k_gen_0_shot_cot_str_perf \
    --mode perf_viz \
    --summarizer stable_stage \
    --work-dir "$out" \
    --reuse stable 2>&1 | tee "$out/stable/summary.log" | tee -a "$log"
