#!/usr/bin/env bash
set -eo pipefail

ROLE=${1:?pass mixed or router}
BASE=${BASE:-/mnt/pd-1m-20261130}
SCRIPT_DIR=$(dirname "$(realpath "$0")")
P_HOST=${P_HOST:-192.168.10.78}
PORT=${PORT:-30000}
MODEL_PATH=${MODEL_PATH:-/mnt/share/weight/DeepSeek-V4.1-Flash-1017}
SGLANG_REPO=${SGLANG_REPO:-$HOME/repos/sglang-dsv41-a5-final}
SGLANG_REVISION=b4507d7a679b0a772b9590dba3f24b1f7533194e
CONTEXT_LEN=${CONTEXT_LEN:-1048576}
SPEC=${SPEC:-0}

if [[ $ROLE == router ]]; then
    exec sgl-router --model-id dsv4 --no-tokenizer \
        --worker-urls "http://$P_HOST:$PORT" --host 127.0.0.1 --port "${ROUTER_PORT:-30001}" \
        --request-timeout-secs 3600 --stream-idle-timeout-secs 3600 \
        --stale-request-timeout-secs 7200 --retry-max-attempts 1
fi
[[ $ROLE == mixed ]]

if [[ ! -f $SGLANG_REPO/.git/index || $(git -C "$SGLANG_REPO" rev-parse HEAD) != "$SGLANG_REVISION" ]]; then
    printf 'Expected the completed SGLang checkout at %s, revision %s.\n' "$SGLANG_REPO" "$SGLANG_REVISION" >&2
    exit 1
fi
test -f "$MODEL_PATH/.snapshot-verified"

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY ASCEND_LAUNCH_BLOCKING

if [[ -w /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]]; then
    echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null
fi
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0

source /usr/local/Ascend/cann-9.2.0/set_env.sh
export ASCEND_TOOLKIT_LATEST_HOME=/usr/local/Ascend/cann-9.2.0
source /usr/local/Ascend/nnal/atb/set_env.sh
if [[ -f /usr/local/memfabric_hybrid/set_env.sh ]]; then
    source /usr/local/memfabric_hybrid/set_env.sh
fi

export PYTHONPATH="$SGLANG_REPO/python${PYTHONPATH:+:$PYTHONPATH}"
export HCCL_CONNECT_TIMEOUT=300 HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-600} HCCL_OP_EXPANSION_MODE=AIV ACL_DEVICE_SYNC_TIMEOUT=${ACL_DEVICE_SYNC_TIMEOUT:-600}
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export HCCL_BUFFSIZE=400 DEEPEP_HCCL_BUFFSIZE=${DEEPEP_HCCL_BUFFSIZE:-1800} STREAMS_PER_DEVICE=32 TRANSFORMERS_VERBOSITY=error
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_SET_CPU_AFFINITY=1 TASK_QUEUE_ENABLE=1 INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_ENABLE_WAR_BARRIER=${SGLANG_ENABLE_WAR_BARRIER:-1}
export SGLANG_FORCE_COARSE_WAR_BARRIER=${SGLANG_FORCE_COARSE_WAR_BARRIER:-0}
export SGLANG_NPU_USE_MULTI_STREAM=${SGLANG_NPU_USE_MULTI_STREAM:-1}
export SGLANG_DEFAULT_THINKING=1 SGLANG_DSV4_REASONING_EFFORT=max
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_DSPARK_FAST_KERNEL=0
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1 DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${DISPATCH:-16}
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_DSV4_FP4_EXPERTS=True SGLANG_OPT_FUSE_WQA_WKV=${SGLANG_OPT_FUSE_WQA_WKV:-1} SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_NPU_BF16_WO_A_GEMM=${SGLANG_OPT_NPU_BF16_WO_A_GEMM:-0}
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False SGLANG_OPT_USE_TILELANG_MHC_POST=False SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_NATIVE_ATTN=0 SGLANG_DSV4_DBG_ATTN=1 SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1 SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_OPT_USE_HC_TRITON=0 SGLANG_OPT_USE_HC_TILELANG=0
export SGLANG_DSV4_GRAPH_MAX_SEQ="$CONTEXT_LEN"
export SGLANG_ADMIN_API_KEY=${SGLANG_ADMIN_API_KEY:-sglang-admin}
# obsfs rejects the hard links ccache and PyTorch extension builds need.
export CANNBOTDSL_CACHE_DIR=${CANNBOTDSL_CACHE_DIR:-$BASE/cannbot_cache}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$BASE/torch_extensions}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$BASE/triton_cache}
export CCACHE_DIR=${CCACHE_DIR:-$BASE/ccache}
export CCACHE_TEMPDIR=${CCACHE_TEMPDIR:-$CCACHE_DIR/tmp}
mkdir -p "$CANNBOTDSL_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CCACHE_TEMPDIR"

spec=()
if [[ $SPEC == 1 ]]; then
    spec=(--speculative-algorithm DSPARK --speculative-draft-attention-backend ascend
        --speculative-num-draft-tokens 6 --speculative-dspark-block-size 5)
fi

graph=(--disable-cuda-graph)
if [[ ${GRAPH:-1} == 1 ]]; then
    read -r -a graph_sizes <<< "${GRAPH_BS:-1 2 4 8 12 16}"
    graph=(--cuda-graph-bs-decode "${graph_sizes[@]}")
fi

pdi_args=()
if [[ ${PREFILL_DECODE_INTERVAL:-0} != 0 ]]; then
    pdi_args=(--prefill-decode-interval "$PREFILL_DECODE_INTERVAL"
        --prefill-decode-interval-min-bs "${PREFILL_DECODE_INTERVAL_MIN_BS:-1}")
fi

moe_backend=${MOE_A2A_BACKEND:-ascend_ops}
moe_args=(--moe-a2a-backend "$moe_backend")
if [[ $moe_backend == deepep ]]; then
    moe_args+=(--deepep-mode "${DEEPEP_MODE:-auto}")
elif [[ $moe_backend == ascend_ops ]]; then
    ascend_cfg=${MOE_ASCEND_OPS_CONFIG-'{"prefill":"alltoallv","decode":"low_latency"}'}
    if [[ -n $ascend_cfg ]]; then
        moe_args+=(--moe-ascend-ops-config "$ascend_cfg")
    fi
fi

ep_args=()
if [[ -n ${EP_SIZE-8} ]]; then
    ep_args=(--ep-size "${EP_SIZE-8}")
fi

prefill_graph_args=()
if [[ -n ${PREFILL_GRAPH_BACKEND:-} ]]; then
    prefill_graph_args+=(--cuda-graph-backend-prefill "$PREFILL_GRAPH_BACKEND")
fi
if [[ -n ${PREFILL_GRAPH_BS:-} ]]; then
    read -r -a pgraph_sizes <<< "$PREFILL_GRAPH_BS"
    prefill_graph_args+=(--cuda-graph-bs-prefill "${pgraph_sizes[@]}")
fi

extra=()
if [[ -n ${EXTRA_ARGS:-} ]]; then
    read -r -a extra <<< "$EXTRA_ARGS"
fi

cmd=(python3 -m sglang.launch_server
    --model-path "$MODEL_PATH" --served-model-name dsv4 --host 0.0.0.0 --port "$PORT"
    --context-length "$CONTEXT_LEN" --tp-size 8 "${ep_args[@]}" --page-size 128 --trust-remote-code --device npu
    --attention-backend dsv4 --attn-dp-size 8 --enable-dp-lm-head --watchdog-timeout 9000
    --max-running-requests "${MAX_RUNNING:-128}" --mem-fraction-static "${MEM_FRACTION:-0.84}"
    --max-prefill-tokens "${MAX_PREFILL_TOKENS:-131072}" --chunked-prefill-size "${CHUNKED_PREFILL:-73728}"
    --kv-cache-dtype auto --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"]}'
    --reasoning-parser deepseek-v4 --language-model-only "${moe_args[@]}"
    --enable-metrics --enable-cache-report "${graph[@]}" "${prefill_graph_args[@]}" "${pdi_args[@]}")
printf 'revision=%s role=%s context=%s spec=%s graph=%s mem=%s chunk=%s max_running=%s pdi=%s moe=%s fuse_wqa=%s\n' \
    "$SGLANG_REVISION" "$ROLE" "$CONTEXT_LEN" "$SPEC" "${GRAPH:-1}" "${MEM_FRACTION:-0.84}" \
    "${CHUNKED_PREFILL:-73728}" "${MAX_RUNNING:-128}" "${PREFILL_DECODE_INTERVAL:-0}" \
    "$moe_backend" "$SGLANG_OPT_FUSE_WQA_WKV"
printf ' %q' "${cmd[@]}" "${spec[@]}" "${extra[@]}"; printf '\n'
exec "${cmd[@]}" "${spec[@]}" "${extra[@]}"
