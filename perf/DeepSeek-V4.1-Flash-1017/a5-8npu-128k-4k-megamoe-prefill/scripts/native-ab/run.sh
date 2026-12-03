#!/usr/bin/env bash
set -eo pipefail
arm=${1:?Set prefill mode to allgather or fused_op}
model=${2:?Set a model path}; out=${3:?Set a result path}; shift 3
root=$(cd -- "$(dirname -- "$0")" && pwd -P)
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
if [[ -r /usr/local/memfabric_hybrid/set_env.sh ]]; then source /usr/local/memfabric_hybrid/set_env.sh; fi
export PYTHONPATH="$root/source/python${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export P8_CPU_LAYOUT='144-155;156-167;48-59;60-71;72-83;84-95;168-179;180-191'
export CANNBOTDSL_CACHE_DIR="$root/cannbot-cache"
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_CONNECT_TIMEOUT=300 HCCL_EXEC_TIMEOUT=900
export SGLANG_DSV4_NATIVE_ATTN=0 SGLANG_DSV4_DBG_ATTN=1 SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0 SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
unset SGLANG_ENABLE_SPEC_V2 SGLANG_RAGGED_VERIFY_MODE SGLANG_SIMULATE_ACC_LEN SGLANG_SIMULATE_ACC_METHOD SGLANG_DSPARK_FAST_KERNEL FORCE_DRAFT_MODEL_NON_QUANT
unset SGLANG_SCHEDULER_SKIP_ALL_GATHER SGLANG_SET_CPU_AFFINITY ASCEND_LAUNCH_BLOCKING PER_STREAM_QUEUE
exec python3 -u "$root/bench_ag.py" "$model" "$out" --prefill-mode "$arm" "$@"
