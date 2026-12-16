#!/usr/bin/env bash
set -eo pipefail

ROLE=${1:?pass prefill, decode, or router}
BASE=${BASE:-/mnt/pd-1m-20261130}
P_HOST=${P_HOST:-192.168.10.78}
D_HOST=${D_HOST:-192.168.6.13}
NIC_IFNAME=${NIC_IFNAME:-enp39s0f3}
P_PORT=${P_PORT:-30001}
D_PORT=${D_PORT:-30002}
ROUTER_PORT=${ROUTER_PORT:-30000}
BOOTSTRAP_PORT=${BOOTSTRAP_PORT:-8998}
MODEL_PATH=${MODEL_PATH:-/mnt/share/weight/DeepSeek-V4.1-Flash-1017}
SGLANG_REPO=${SGLANG_REPO:-$HOME/repos/sglang-dsv41-a5-final}
SGLANG_REVISION=b4507d7a679b0a772b9590dba3f24b1f7533194e
CONTEXT_LEN=${CONTEXT_LEN:-1048576}
SPEC=${SPEC:-0}

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY ASCEND_LAUNCH_BLOCKING
if [[ $ROLE == router ]]; then
    cmd=(sgl-router --model-id dsv4 --no-tokenizer
        --worker-urls "http://$P_HOST:$P_PORT" "http://$D_HOST:$D_PORT"
        --host 127.0.0.1 --port "$ROUTER_PORT"
        --request-timeout-secs 3600 --stream-idle-timeout-secs 3600
        --stale-request-timeout-secs 7200 --retry-max-attempts 1)
    printf ' %q' "${cmd[@]}"; printf '\n'
    exec "${cmd[@]}"
fi

[[ $ROLE == prefill || $ROLE == decode ]]
if [[ ! -f $SGLANG_REPO/.git/index || $(git -C "$SGLANG_REPO" rev-parse HEAD) != "$SGLANG_REVISION" ]]; then
    printf 'Expected the completed SGLang checkout at %s, revision %s.\n' "$SGLANG_REPO" "$SGLANG_REVISION" >&2
    exit 1
fi
test -f "$MODEL_PATH/.snapshot-verified"

source /usr/local/Ascend/cann-9.2.0/set_env.sh
export ASCEND_TOOLKIT_LATEST_HOME=/usr/local/Ascend/cann-9.2.0
source /usr/local/Ascend/nnal/atb/set_env.sh
if [[ -f /usr/local/memfabric_hybrid/set_env.sh ]]; then
    source /usr/local/memfabric_hybrid/set_env.sh
fi
export PYTHONPATH="$SGLANG_REPO/python${PYTHONPATH:+:$PYTHONPATH}"
export HCCL_CONNECT_TIMEOUT=300 HCCL_EXEC_TIMEOUT=68 HCCL_OP_EXPANSION_MODE=AIV ACL_DEVICE_SYNC_TIMEOUT=60
export HCCL_SOCKET_IFNAME="$NIC_IFNAME" GLOO_SOCKET_IFNAME="$NIC_IFNAME"
export HCCL_BUFFSIZE=400 STREAMS_PER_DEVICE=32 TRANSFORMERS_VERBOSITY=error
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_SET_CPU_AFFINITY=1 TASK_QUEUE_ENABLE=1 INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_DSPARK_FAST_KERNEL=0
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1 DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_DSV4_FP4_EXPERTS=True SGLANG_OPT_FUSE_WQA_WKV=0 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False SGLANG_OPT_USE_TILELANG_MHC_POST=False SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_NATIVE_ATTN=0 SGLANG_DSV4_DBG_ATTN=1 SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1 SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_OPT_USE_HC_TRITON=0 SGLANG_OPT_USE_HC_TILELANG=0
export SGLANG_DSV4_GRAPH_MAX_SEQ="$CONTEXT_LEN"
export ASCEND_MF_STORE_URL=${ASCEND_MF_STORE_URL:-tcp://$P_HOST:24670}
export ASCEND_MF_TRANSFER_PROTOCOL=${ASCEND_MF_TRANSFER_PROTOCOL:-device_urma}
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=3600 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=3600
export SGLANG_ADMIN_API_KEY=${SGLANG_ADMIN_API_KEY:-sglang-admin}
export CANNBOTDSL_CACHE_DIR=${CANNBOTDSL_CACHE_DIR:-$BASE/cannbot_cache}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$BASE/torch_extensions}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$BASE/triton_cache}
export CCACHE_DIR=${CCACHE_DIR:-$BASE/ccache}
export CCACHE_TEMPDIR=${CCACHE_TEMPDIR:-$CCACHE_DIR/tmp}
mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CANNBOTDSL_CACHE_DIR" "$CCACHE_TEMPDIR"

common=(--model-path "$MODEL_PATH" --served-model-name dsv4
    --context-length "$CONTEXT_LEN" --page-size 128 --trust-remote-code --device npu
    --attention-backend dsv4 --enable-dp-lm-head --watchdog-timeout 9000
    --kv-cache-dtype auto --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"]}'
    --reasoning-parser deepseek-v4 --language-model-only --disaggregation-transfer-backend ascend
    --tp-size 8 --attn-dp-size 8 --nccl-port 25001 --base-gpu-id 0
    --moe-a2a-backend deepep --enable-metrics --enable-cache-report --disable-prefill-cuda-graph)

spec=()
if [[ $SPEC == 1 ]]; then
    spec=(--speculative-algorithm DSPARK --speculative-draft-attention-backend ascend
        --speculative-num-draft-tokens 6 --speculative-dspark-block-size 5)
fi

if [[ $ROLE == prefill ]]; then
    export SGLANG_HOST_IP="$P_HOST" DEEPEP_HCCL_BUFFSIZE=2048
    export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${P_DISPATCH:-150}
    export SGLANG_ENABLE_WAR_BARRIER=1 SGLANG_FORCE_COARSE_WAR_BARRIER=1
    role=(--host "$P_HOST" --port "$P_PORT" --disaggregation-mode prefill
        --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" --deepep-mode normal --disable-decode-cuda-graph
        --mem-fraction-static "${P_MEM_FRACTION:-0.82}" --max-running-requests "${P_MAX_RUNNING:-64}"
        --prefill-max-requests "${P_MAX_PREFILL_REQUESTS:-8}" --chunked-prefill-size "${P_CHUNK:-65536}"
        --max-prefill-tokens 131072 --load-balance-method round_robin --ep-dispatch-algorithm static)
else
    export SGLANG_HOST_IP="$D_HOST" DEEPEP_HCCL_BUFFSIZE=1800
    export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${D_DISPATCH:-64}
    export SGLANG_NPU_USE_MULTI_STREAM=1
    graph=(--disable-decode-cuda-graph)
    if [[ ${D_GRAPH:-1} == 1 ]]; then
        read -r -a graph_sizes <<< "${GRAPH_BS:-1 2 4 8}"
        graph=(--cuda-graph-bs-decode "${graph_sizes[@]}")
    fi
    role=(--host "$D_HOST" --port "$D_PORT" --disaggregation-mode decode
        --deepep-mode auto --disable-radix-cache --prefill-max-requests 1 --chunked-prefill-size -1
        --mem-fraction-static "${D_MEM_FRACTION:-0.82}" --max-running-requests "${D_MAX_RUNNING:-256}"
        "${graph[@]}")
fi

cmd=(python3 -m sglang.launch_server "${common[@]}" "${role[@]}" "${spec[@]}")
printf 'revision=%s role=%s protocol=%s store=%s interface=%s\n' \
    "$SGLANG_REVISION" "$ROLE" "$ASCEND_MF_TRANSFER_PROTOCOL" "$ASCEND_MF_STORE_URL" "$NIC_IFNAME"
printf ' %q' "${cmd[@]}"; printf '\n'
exec "${cmd[@]}"
