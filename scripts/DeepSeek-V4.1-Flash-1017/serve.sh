#!/usr/bin/env bash
# 在已安装 SGLang 的 Ascend A5 单机 8 卡容器内执行。
set -eo pipefail

source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=400 DEEPEP_HCCL_BUFFSIZE=1800
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_FP8_WO_A_GEMM=False

exec python3 -m sglang.launch_server \
    --model-path /mnt/share/weight/DeepSeek-V4.1-Flash-1017 \
    --served-model-name dsv4 \
    --host 127.0.0.1 --port 30000 \
    --device npu --attention-backend dsv4 \
    --tp-size 8 --ep-size 8 --attn-dp-size 8 --enable-dp-lm-head \
    --moe-a2a-backend deepep --deepep-mode auto \
    --page-size 128 --mem-fraction-static 0.83 \
    --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"]}' \
    --language-model-only --reasoning-parser deepseek-v4 \
    --trust-remote-code
