#!/usr/bin/env bash
set -eo pipefail
: "${SGLANG_SRC:?Set SGLANG_SRC to the patched 780faa074 checkout in the B060 container}"
cd "$(dirname "$0")"
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
if test -f /usr/local/memfabric_hybrid/set_env.sh; then source /usr/local/memfabric_hybrid/set_env.sh; fi
export PYTHONPATH="$SGLANG_SRC/python:${PYTHONPATH:-}"
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_CONNECT_TIMEOUT=300 HCCL_EXEC_TIMEOUT=900
export SGLANG_DSV4_NATIVE_ATTN=0 SGLANG_DSV4_DBG_ATTN=1 SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0 SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export CANNBOTDSL_CACHE_DIR="${CANNBOTDSL_CACHE_DIR:-$SGLANG_SRC/offline-cannbot-cache}"
unset SGLANG_ENABLE_SPEC_V2 SGLANG_RAGGED_VERIFY_MODE SGLANG_SIMULATE_ACC_LEN SGLANG_SIMULATE_ACC_METHOD SGLANG_DSPARK_FAST_KERNEL FORCE_DRAFT_MODEL_NON_QUANT
exec python3 bench_ag_profile.py "$@"
