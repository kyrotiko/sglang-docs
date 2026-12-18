#!/usr/bin/env bash
set -eo pipefail
umask 077
src=$HOME/repos/sglang-kyrotiko-48cc843e
rev=48cc843e34728db8ed3ceb9e7fed6f6bd888ba2d
model=/home/weights/DeepSeek-V4.1-Flash-1017-w4a8
cd "$src"
test "$(git rev-parse HEAD)" = "$rev"
test -z "$(git status --porcelain --untracked-files=no)"
mkdir -p "$HOME/logs"
run=$(mktemp -d "$HOME/logs/serve-a3-c8-dspark-tp8-$(date +%Y%m%d-%H%M%S)-XXXXXX")
printf '%s\n' "$run"
exec > "$run/startup.log" 2>&1
trial=$(mktemp -d "$run/trial-XXXXXX")
trap 'printf "%s\n" "$?" > "$trial/exit.code"' EXIT
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15
export PYTHONPATH="$src/python${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME=$HOME/.cache TRITON_CACHE_DIR=$HOME/.cache/triton
export TORCH_EXTENSIONS_DIR=$HOME/.cache/torch CANNBOTDSL_CACHE_DIR=$HOME/.cache/cannbotdsl
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_IF_BASE_PORT=61800
export HCCL_CONNECT_TIMEOUT=300 HCCL_EXEC_TIMEOUT=900 HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=400 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1 STREAMS_PER_DEVICE=32 INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0
export SGLANG_DEFAULT_THINKING=0 SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False SGLANG_OPT_FP8_WO_A_GEMM=False
{
    date -Is; hostname -I; git rev-parse HEAD; git status -sb; sha256sum "$0"
    printf 'A3 standalone %s %s %s\n' "$run" "$CONTAINER_ID" "$IMAGE_ID"
    python3 -c 'import sglang,importlib.metadata as m; print(sglang.__file__, m.version("sgl-kernel-npu"))'
} | tee "$trial/environment.log"
cp "$0" "$trial/serve.sh"
set -x
setsid python3 -m sglang.launch_server \
    --model-path "$model" \
    --served-model-name dsv4 \
    --host 127.0.0.1 --port 30015 \
    --device npu --attention-backend dsv4 \
    --quantization modelslim --dtype bfloat16 --kv-cache-dtype int8 \
    --tp-size 8 --ep-size 8 --attn-dp-size 1 \
    --engram-config '{"placement":"cpu","replication":"per_node","pool":{"store_url":"tcp://127.0.0.1:24681"}}' \
    --moe-a2a-backend ascend_ops --disable-shared-experts-fusion \
    --speculative-algorithm DSPARK --speculative-dspark-block-size 5 \
    --speculative-draft-model-path "$model" \
    --speculative-draft-model-quantization modelslim \
    --cuda-graph-backend-prefill disabled --cuda-graph-bs-decode 1 2 \
    --context-length 8192 --page-size 128 --mem-fraction-static 0.91 \
    --max-total-tokens 65536 --swa-full-tokens-ratio 0.25 \
    --max-running-requests 32 --chunked-prefill-size 4096 \
    --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"],"quantization_config":null}' \
    --language-model-only --reasoning-parser deepseek-v4 \
    --enable-metrics --enable-cache-report --trust-remote-code &
pid=$!
printf '%s\n' "$pid" > "$run/server.pid"
wait "$pid"
