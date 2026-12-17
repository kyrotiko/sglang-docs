#!/usr/bin/env bash
# A3 B069.post2 + Ascend/sglang release/20261215；128K 单前缀，保留设备端 Radix Cache。
set -eo pipefail
umask 077
src=$HOME/repos/sglang-ascend-1633629b
revision=1633629bb62eef364074aee22327bdd0563d9b0b
if [[ $(git -C "$src" rev-parse HEAD) != "$revision" ]]; then
    printf '需要 %s 中的 Ascend/sglang %s\n' "$src" "$revision" >&2
    exit 1
fi
mkdir -p "$HOME/logs"
run=$(mktemp -d "$HOME/logs/serve-a3-l1-replay-1920-$(date +%Y%m%d-%H%M%S)-XXXXXX")
printf 'Service log: %s/startup.log\n' "$run"
exec > >(tee "$run/startup.log") 2>&1
printf '%s\n' "$$" > "$run/server.pid"
sha256sum "$0"

source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export PYTHONPATH="$src/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
python3 -c 'import importlib.util; print("SGLang:", importlib.util.find_spec("sglang").origin)'
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_IF_BASE_PORT=61800
export HCCL_CONNECT_TIMEOUT=300 HCCL_EXEC_TIMEOUT=1800 HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=400 DEEPEP_HCCL_BUFFSIZE=1400
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_SET_CPU_AFFINITY=1 TASK_QUEUE_ENABLE=1 STREAMS_PER_DEVICE=32 INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_DEFAULT_THINKING=0 SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_OPT_FUSE_WQA_WKV=1 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=4096
export SGLANG_NPU_USE_MULTI_STREAM=1 SGLANG_NPU_A3_FUSED_ENGRAM_GATE=1
export SGLANG_OPT_SCHEDULER_SHM_SYNC=1 SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE=1
export SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1 SGLANG_NPU_USE_FIAS_V2_BSND=1
export SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=1 SGLANG_NPU_DSV41_PAGED_INDEXER=0
export SGL_MEGA_MOE_ARCH22_IMPL=ascendc SGLANG_NPU_MEGA_MOE_FAST_PREP=1
export SGLANG_NPU_MEGA_MOE_FUSE_SHARED_EXPERT=1
export SGLANG_OPT_DSV41_A3_DP_INFLIGHT=1 SGLANG_OPT_DSV41_A3_DP_FEEDBACK=1
export SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE=128
export SGLANG_OPT_DSV41_A3_EPLB_BOOTSTRAP=1
export SGLANG_OPT_DSV41_A3_EPLB_SHARD=1
export SGLANG_OPT_DSV41_A3_EPLB_BULK_COPY=1
export SGL_IDLE_COALESCE_MS=150 SGL_IDLE_COALESCE_QUIET_MS=45

# 每组 1920 行，7 步扣除首块 128 行 SWA 回放后可容纳 13312 个新 token。
exec python3 -m sglang.launch_server \
    --model-path /home/weights/DeepSeek-V4.1-Flash-1017-w4a8 \
    --served-model-name dsv4 --host 127.0.0.1 --port 30000 \
    --device npu --attention-backend dsv4 \
    --tp-size 16 --ep-size 16 --attn-dp-size 16 --enable-dp-lm-head \
    --engram-config '{"placement":"cpu","replication":"per_node"}' \
    --moe-a2a-backend ascend_ops --disable-shared-experts-fusion \
    --moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op","fused_op_max_tokens_per_rank":1920}' \
    --skip-server-warmup --cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled \
    --enable-encoder-swa-bounded-replay --enable-decoder-swa-bounded-replay \
    --context-length 139264 --page-size 128 --mem-fraction-static 0.76 \
    --max-total-tokens 163840 --max-running-requests 64 --swa-full-tokens-ratio 0.7 \
    --max-prefill-tokens 131072 --chunked-prefill-size 30720 \
    --load-balance-method total_requests --load-snapshot-publish-interval 1 \
    --enable-eplb --ep-dispatch-algorithm dynamic --ep-num-redundant-experts 64 \
    --eplb-rebalance-num-iterations 512 --expert-distribution-recorder-buffer-size 128 \
    --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"],"quantization_config":null}' \
    --language-model-only --reasoning-parser deepseek-v4 --trust-remote-code \
    --enable-metrics --enable-cache-report --tokenizer-worker-num 8 --detokenizer-worker-num 4
