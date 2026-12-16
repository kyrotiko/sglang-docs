#!/usr/bin/env bash
set -eo pipefail

role=${1:?Usage: bash serve_pd.sh prefill|decode|router}
P_HOST=${P_HOST:-192.168.10.78}
D_HOST=${D_HOST:-192.168.6.13}
P_PORT=${P_PORT:-30001}
D_PORT=${D_PORT:-30002}
if [[ $role == prefill ]]; then
    TRANSFER=${TRANSFER:-ascend}
else
    TRANSFER=${TRANSFER:-fake}
fi
MODEL_PATH=${MODEL_PATH:-/mnt/share/weight/DeepSeek-V4.1-Flash-1017}
SGLANG_REPO=${SGLANG_REPO:-$HOME/repos/sglang-release-20261215}
revision=16f56c2193abeb34cb946cd88e15fdaed98145d5
CACHE_DIR=${CACHE_DIR:-$HOME/.cache}

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY ASCEND_LAUNCH_BLOCKING
if [[ $role == router ]]; then
    cmd=(sgl-router --model-id dsv4 --no-tokenizer
        --worker-urls "http://$P_HOST:$P_PORT" "http://$D_HOST:$D_PORT"
        --host 127.0.0.1 --port "${ROUTER_PORT:-30000}"
        --request-timeout-secs 3600 --stream-idle-timeout-secs 3600
        --retry-max-attempts 1)
    printf ' %q' "${cmd[@]}"; printf '\n'
    exec "${cmd[@]}"
fi
if [[ $role != prefill && $role != decode ]] || [[ $TRANSFER != fake && $TRANSFER != ascend ]]; then
    printf 'Expected prefill or decode and TRANSFER=fake or ascend.\n' >&2
    exit 2
fi
if [[ $(git -C "$SGLANG_REPO" rev-parse HEAD) != "$revision" ]]; then
    printf 'Expected SGLang revision %s in %s.\n' "$revision" "$SGLANG_REPO" >&2
    exit 1
fi
if [[ ! -f $MODEL_PATH/.snapshot-verified ]]; then
    printf 'Missing verified weights at %s.\n' "$MODEL_PATH" >&2
    exit 1
fi

source /usr/local/Ascend/cann-9.2.0/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
if [[ -f /usr/local/memfabric_hybrid/set_env.sh ]]; then
    source /usr/local/memfabric_hybrid/set_env.sh
fi
export ASCEND_TOOLKIT_LATEST_HOME=/usr/local/Ascend/cann-9.2.0
export PYTHONPATH="$SGLANG_REPO/python${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$CACHE_DIR/torch_extensions}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$CACHE_DIR/triton}
export CANNBOTDSL_CACHE_DIR=${CANNBOTDSL_CACHE_DIR:-$CACHE_DIR/cannbot}
export CCACHE_DIR=${CCACHE_DIR:-$CACHE_DIR/ccache}
export CCACHE_TEMPDIR=${CCACHE_TEMPDIR:-$CCACHE_DIR/tmp}
mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CANNBOTDSL_CACHE_DIR" "$CCACHE_TEMPDIR"

if [[ $role == prefill ]]; then
    host=$P_HOST port=$P_PORT
else
    host=$D_HOST port=$D_PORT
fi
nic=${NIC_IFNAME:-enp39s0f3}
if [[ $TRANSFER == fake ]]; then
    host=127.0.0.1 nic=lo
fi
export SGLANG_HOST_IP="$host" HCCL_SOCKET_IFNAME="$nic" GLOO_SOCKET_IFNAME="$nic"
export ASCEND_MF_STORE_URL=${ASCEND_MF_STORE_URL:-tcp://$P_HOST:24670}
export ASCEND_MF_TRANSFER_PROTOCOL=${ASCEND_MF_TRANSFER_PROTOCOL:-device_urma}
export HCCL_CONNECT_TIMEOUT=300 HCCL_EXEC_TIMEOUT=600 ACL_DEVICE_SYNC_TIMEOUT=600
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=400 STREAMS_PER_DEVICE=32
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_SET_CPU_AFFINITY=1 TASK_QUEUE_ENABLE=1 INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 SGLANG_ENABLE_SPEC_V2=1 SGLANG_RAGGED_VERIFY_MODE=static
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1 DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_DSV4_FP4_EXPERTS=True SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_FUSE_WQA_WKV=${FUSE_WQA_WKV:-0}
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False SGLANG_OPT_USE_TILELANG_MHC_POST=False SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_NATIVE_ATTN=0 SGLANG_DSV4_DBG_ATTN=1 SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1 SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_OPT_USE_HC_TRITON=0 SGLANG_OPT_USE_HC_TILELANG=0
export SGLANG_DSV4_GRAPH_MAX_SEQ=${CONTEXT_LEN:-32768}
export SGLANG_ENABLE_WAR_BARRIER=1 SGLANG_FORCE_COARSE_WAR_BARRIER=${COARSE_WAR:-1}
export SGLANG_NPU_USE_MULTI_STREAM=${MULTI_STREAM:-1}
export DEEPEP_HCCL_BUFFSIZE=${DEEPEP_HCCL_BUFFSIZE:-1800}
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${DISPATCH_TOKENS:-150}

args=(--model-path "$MODEL_PATH" --served-model-name dsv4 --language-model-only
    --host "$host" --port "$port" --trust-remote-code --device npu --attention-backend dsv4
    --context-length "$SGLANG_DSV4_GRAPH_MAX_SEQ" --page-size 128 --kv-cache-dtype auto
    --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"]}'
    --tp-size 8 --attn-dp-size 8 --enable-dp-lm-head --ep-size 8 --nccl-port 25001
    --mem-fraction-static "${MEM_FRACTION:-0.80}" --max-total-tokens "${MAX_TOTAL_TOKENS:-524288}"
    --max-running-requests "${MAX_RUNNING:-192}" --watchdog-timeout 9000
    --enable-metrics --enable-cache-report --skip-server-warmup
    --disaggregation-mode "$role" --disaggregation-transfer-backend "$TRANSFER"
    --disable-prefill-cuda-graph)
case ${MOE:-deepep} in
    deepep) args+=(--moe-a2a-backend deepep) ;;
    ascend_ops) args+=(--moe-a2a-backend ascend_ops --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}') ;;
    megamoe)
        moe_config='{"prefill":"fused_op","decode":"low_latency"}'
        if [[ $role == decode ]]; then
            moe_config='{"prefill":"alltoallv","decode":"fused_op"}'
        fi
        args+=(--moe-a2a-backend ascend_ops --moe-ascend-ops-config "$moe_config") ;;
    *) printf 'Unknown MoE configuration: %s\n' "$MOE" >&2; exit 2 ;;
esac
if [[ ${BOUNDED_REPLAY:-0} == 1 ]]; then
    args+=(--enable-decoder-swa-bounded-replay)
else
    args+=(--no-enable-decoder-swa-bounded-replay)
fi
if [[ ${DSPARK:-0} == 1 ]]; then
    args+=(--speculative-algorithm DSPARK --speculative-draft-attention-backend ascend
        --speculative-num-draft-tokens 6 --speculative-dspark-block-size 5)
fi
if [[ $role == prefill ]]; then
    args+=(--disaggregation-bootstrap-port 8998 --disable-decode-cuda-graph --disable-radix-cache
        --chunked-prefill-size "${P_CHUNK:-65536}" --max-prefill-tokens "${P_MAX_PREFILL_TOKENS:-131072}"
        --prefill-max-requests "${P_MAX_PREFILL_REQUESTS:-8}" --load-balance-method round_robin)
    if [[ ${MOE:-deepep} == deepep ]]; then
        args+=(--deepep-mode normal)
    fi
else
    read -r -a graph_sizes <<< "${D_GRAPH_BS:-1 2 4 8 12 16 20 24}"
    args+=(--chunked-prefill-size -1 --disable-radix-cache --prefill-max-requests 1
        --cuda-graph-bs-decode "${graph_sizes[@]}" --stream-interval "${D_STREAM_INTERVAL:-8}")
    if [[ ${MOE:-deepep} == deepep ]]; then
        args+=(--deepep-mode auto)
    fi
fi

printf 'revision=%s role=%s transfer=%s cache=%s dispatch_tokens=%s coarse_war=%s multi_stream=%s fuse_wqa_wkv=%s\n' \
    "$revision" "$role" "$TRANSFER" "$CACHE_DIR" "$SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK" \
    "$SGLANG_FORCE_COARSE_WAR_BARRIER" "$SGLANG_NPU_USE_MULTI_STREAM" "$SGLANG_OPT_FUSE_WQA_WKV"
printf ' %q' python3 -m sglang.launch_server "${args[@]}"; printf '\n'
exec python3 -m sglang.launch_server "${args[@]}"
