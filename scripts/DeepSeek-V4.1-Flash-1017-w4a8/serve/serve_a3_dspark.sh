#!/usr/bin/env bash
# Ascend A3 单机 8 卡（16 个 NPU 设备），仅使用设备端 KV 缓存。
set -eo pipefail

source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=400
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_FP8_WO_A_GEMM=False

# 草稿权重随主模型提供。B069 的 DSpark 在 Attention DP 下要求启用 DP LM Head。
exec python3 -m sglang.launch_server \
    --model-path /home/weights/DeepSeek-V4.1-Flash-1017-w4a8 \
    --served-model-name dsv4 \
    --host 127.0.0.1 --port 30000 \
    --device npu --attention-backend dsv4 \
    --tp-size 16 --ep-size 16 --attn-dp-size 16 --enable-dp-lm-head \
    --moe-a2a-backend ascend_ops \
    --speculative-algorithm DSPARK --speculative-dspark-block-size 5 \
    --cuda-graph-backend-decode disabled \
    --page-size 128 --mem-fraction-static 0.85 \
    --max-running-requests 64 --chunked-prefill-size 32768 \
    --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"],"quantization_config":null}' \
    --language-model-only --reasoning-parser deepseek-v4 \
    --trust-remote-code
