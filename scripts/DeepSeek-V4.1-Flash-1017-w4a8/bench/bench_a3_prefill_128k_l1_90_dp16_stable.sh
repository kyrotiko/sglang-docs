#!/usr/bin/env bash
# 在新启动的 DP16 服务上只用 AISBench 原生前缀预热；不额外触发 EPLB。
set -euo pipefail
umask 077
cd "$HOME/aisbench/tools"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$HOME/logs"
log=$(mktemp "$HOME/logs/bench-a3-128k-l1-90-dp16-stable-$(date +%Y%m%d-%H%M%S)-XXXXXX.log")
printf 'Benchmark log: %s\n' "$log"

python3 aisbench_test.py \
    --input_len 131072 --output_len 1 \
    --dataset_type prefix_cache --prefix_num 1 --repeat_rate 0.9 --prefix_test \
    --data_num 160 --concurrency 16 --request_rate 0 \
    --dp 16 --npu_num 8 2>&1 | tee "$log"

# 前缀轮只有一波，不能算稳态。对正式轮原始时间戳离线汇总，不重发或覆盖原始结果。
mapfile -t outputs < <(awk '/aisbench.log copied to: / {print $NF}' "$log")
[[ ${#outputs[@]} == 2 && ${outputs[1]} == "$HOME/aisbench/outputs/"* ]] || exit 1
out=${outputs[1]}
folder=performances/vllm-api-stream-chat
mkdir "$out/stable"
mkdir -p "$out/stable/$folder"
cp -r --reflink=auto "$out/$folder/"{gsm8k_details.jsonl,db_data} "$out/stable/$folder/"
ais_bench --models vllm_api_chat_temp --datasets gsm8k_gen_0_shot_cot_str_perf \
    --mode perf_viz --summarizer stable_stage --work-dir "$out" --reuse stable 2>&1 | tee -a "$log"
