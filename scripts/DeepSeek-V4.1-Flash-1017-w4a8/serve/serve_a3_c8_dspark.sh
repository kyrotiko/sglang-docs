#!/usr/bin/env bash
set -e

REPO="$HOME/repos/sglang-kyrotiko-48cc843e-hccl-b58d9186"
MODEL="/home/weights/DeepSeek-V4.1-Flash-1017-w4a8"

cd "$REPO"
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export PYTHONPATH="$REPO/python:$PYTHONPATH"

export XDG_CACHE_HOME="$HOME/.cache"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch"
export CANNBOTDSL_CACHE_DIR="$XDG_CACHE_HOME/cannbotdsl"

export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export HCCL_IF_BASE_PORT=61800
export HCCL_CONNECT_TIMEOUT=300
export HCCL_EXEC_TIMEOUT=900
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=400
export DEEPEP_HCCL_BUFFSIZE=1400
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=16

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export STREAMS_PER_DEVICE=32
export INF_NAN_MODE_FORCE_DISABLE=1

export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0
export SGLANG_DEFAULT_THINKING=0
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_FP8_WO_A_GEMM=False

exec python3 -m sglang.launch_server \
    --model-path "$MODEL" \
    --served-model-name dsv4 \
    --host 127.0.0.1 \
    --port 30000 \
    --device npu \
    --attention-backend dsv4 \
    --quantization modelslim \
    --dtype bfloat16 \
    --kv-cache-dtype int8 \
    --tp-size 16 \
    --ep-size 16 \
    --attn-dp-size 16 \
    --enable-dp-lm-head \
    --engram-config '{"placement":"cpu","replication":"per_node","pool":{"store_url":"tcp://127.0.0.1:24681"}}' \
    --moe-a2a-backend ascend_ops \
    --disable-shared-experts-fusion \
    --speculative-algorithm DSPARK \
    --speculative-dspark-block-size 5 \
    --speculative-draft-model-path "$MODEL" \
    --speculative-draft-model-quantization modelslim \
    --cuda-graph-backend-prefill disabled \
    --cuda-graph-bs-decode 1 2 \
    --context-length 8192 \
    --page-size 128 \
    --mem-fraction-static 0.92 \
    --max-total-tokens 65536 \
    --swa-full-tokens-ratio 0.25 \
    --max-running-requests 32 \
    --chunked-prefill-size 4096 \
    --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"],"quantization_config":null}' \
    --language-model-only \
    --reasoning-parser deepseek-v4 \
    --enable-metrics \
    --enable-cache-report \
    --trust-remote-code
