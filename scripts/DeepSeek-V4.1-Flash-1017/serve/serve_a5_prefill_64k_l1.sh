#!/usr/bin/env bash
# Ascend 950DT, single node. Keep the service settings from AkiYangDev/sglang#25.
set -eo pipefail
umask 077
src="$HOME/repos/sglang-ascend"
revision=1633629bb62eef364074aee22327bdd0563d9b0b
if [[ $(git -C "$src" rev-parse HEAD) != "$revision" ]]; then
    printf 'Expected Ascend/sglang %s in %s\n' "$revision" "$src" >&2
    exit 1
fi
mkdir -p "$HOME/logs"
run=$(mktemp -d "$HOME/logs/serve-a5-prefill-64k-l1-$(date +%Y%m%d-%H%M%S)-XXXXXX")
printf 'Service log: %s/startup.log\n' "$run"
exec > >(tee "$run/startup.log") 2>&1
printf '%s\n' "$$" > "$run/server.pid"
sha256sum "$0"

source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
driver=/usr/local/Ascend/driver/lib64
export LD_LIBRARY_PATH="$driver/driver:$driver/common:$driver:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$src/python${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ASCEND_USE_FIA=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
unset ASCEND_LAUNCH_BLOCKING HCCL_HOST_SOCKET_PORT_RANGE HCCL_DETERMINISTIC

export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$HOME/.cache"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch"
export DG_JIT_CACHE_DIR="$XDG_CACHE_HOME/deepgemm"
export CANNBOTDSL_CACHE_DIR="$XDG_CACHE_HOME/cannbotdsl"
export SGLANG_DG_CACHE_DIR="$XDG_CACHE_HOME/sgldg"

export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export HCCL_CONNECT_TIMEOUT=120
export HCCL_EXEC_TIMEOUT=600
export HCCL_BUFFSIZE=400
export HCCL_OP_EXPANSION_MODE=AIV
export OMP_NUM_THREADS=2
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export INF_NAN_MODE_FORCE_DISABLE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_NPU_USE_MULTI_STREAM=1
export SGL_IDLE_COALESCE_MS=180
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export SGLANG_OPT_FUSE_WQA_WKV=1
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_GRAPH_MAX_SEQ=131072
export SGLANG_DEFAULT_THINKING=1
export SGLANG_DSV4_REASONING_EFFORT=max
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1
export SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_LOG_EXPERT_LOCATION_METADATA=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=288
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export DEEPEP_HCCL_BUFFSIZE=1800

# DP8 divides the global chunk into 13184 rows per attention rank.
exec python3 -m sglang.launch_server \
    --model-path /mnt/share/weight/DeepSeek-V4.1-Flash-1017 \
    --served-model-name dsv4 \
    --host 127.0.0.1 \
    --port 30000 \
    --tp-size 8 \
    --attn-dp-size 8 \
    --enable-dp-lm-head \
    --tokenizer-worker-num 8 \
    --device npu \
    --page-size 128 \
    --trust-remote-code \
    --attention-backend dsv4 \
    --language-model-only \
    --max-running-requests 64 \
    --load-balance-method round_robin \
    --disable-overlap-schedule \
    --swa-prefix-tails 256 \
    --context-length 135168 \
    --max-total-tokens 327680 \
    --mem-fraction-static 0.84 \
    --max-prefill-tokens 131072 \
    --chunked-prefill-size 105472 \
    --prefill-max-requests 1 \
    --pp-max-micro-batch-size 1 \
    --kv-cache-dtype auto \
    --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"]}' \
    --reasoning-parser deepseek-v4 \
    --ep-size 8 \
    --moe-a2a-backend ascend_ops \
    --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}' \
    --enable-eplb \
    --ep-dispatch-algorithm dynamic \
    --ep-num-redundant-experts 16 \
    --eplb-rebalance-num-iterations 32 \
    --expert-distribution-recorder-buffer-size 16 \
    --enable-metrics \
    --enable-cache-report \
    --cuda-graph-backend-prefill disabled \
    --cuda-graph-backend-decode disabled \
    --enable-decoder-swa-bounded-replay \
    --watchdog-timeout 1800 \
    --skip-server-warmup
