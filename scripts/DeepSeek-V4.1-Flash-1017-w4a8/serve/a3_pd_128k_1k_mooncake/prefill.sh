#!/usr/bin/env bash
# A3 B069.post2, 1P1D, prefill on 192.168.25.213.
set -eo pipefail
umask 077
src=$HOME/repos/sglang-ascend-1633629b
revision=1633629bb62eef364074aee22327bdd0563d9b0b
if [[ $(git -C "$src" rev-parse HEAD) != "$revision" ]]; then
    printf '需要 %s 中的 Ascend/sglang %s\n' "$src" "$revision" >&2
    exit 1
fi
mkdir -p "$HOME/logs"
run=$(mktemp -d "$HOME/logs/serve-a3-pd-l3-prefill-$(date +%Y%m%d-%H%M%S)-XXXXXX")
printf 'Service log: %s/startup.log\n' "$run"
exec > >(tee "$run/startup.log") 2>&1
printf '%s\n' "$$" > "$run/server.pid"
sha256sum "$0"

source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export PYTHONPATH="$src/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
python3 -c 'import importlib.util; print("SGLang:", importlib.util.find_spec("sglang").origin)'
export HCCL_SOCKET_IFNAME=enp196s0f0
export GLOO_SOCKET_IFNAME=enp196s0f0
export HCCL_IF_BASE_PORT=61800
export HCCL_CONNECT_TIMEOUT=300
export HCCL_EXEC_TIMEOUT=1800
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=400
export DEEPEP_HCCL_BUFFSIZE=1400
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export STREAMS_PER_DEVICE=32
export INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_DEFAULT_THINKING=0
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_OPT_FUSE_WQA_WKV=1
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1920
export SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_NPU_A3_FUSED_ENGRAM_GATE=1
export SGLANG_OPT_SCHEDULER_SHM_SYNC=1
export SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE=1
export SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1
export SGLANG_NPU_USE_FIAS_V2_BSND=1
export SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=1
export SGLANG_NPU_DSV41_PAGED_INDEXER=0
export SGL_MEGA_MOE_ARCH22_IMPL=ascendc
export SGLANG_NPU_MEGA_MOE_FAST_PREP=1
export SGLANG_NPU_MEGA_MOE_FUSE_SHARED_EXPERT=1
export SGLANG_OPT_DSV41_A3_DP_INFLIGHT=1
export SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE=128
export SGLANG_OPT_DSV41_A3_EPLB_BOOTSTRAP=1
export SGLANG_OPT_DSV41_A3_EPLB_SHARD=1
export SGLANG_OPT_DSV41_A3_EPLB_BULK_COPY=1
export SGLANG_HOST_IP=192.168.25.213
export ASCEND_MF_STORE_URL=tcp://192.168.25.213:24670
export ASCEND_MF_TRANSFER_PROTOCOL=sdma
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=300
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=300
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0
export SGLANG_DSPARK_USE_GREEDY_DRAFT=1
export SGLANG_DSPARK_FOLDED_PROPOSAL=1
export SGLANG_DSPARK_FUSED_ACCEPT_TAIL=1
export SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1
export SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1
export SGLANG_OPT_DSV41_DSPARK_POST_FOLD=1
export SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1
export SGLANG_NPU_DSPARK_BF16_WO_A=1
export SGLANG_NPU_DSPARK_MEGA_MHC=1
export SGLANG_OPT_DSV41_A3_VERIFY_FUSION=1
export SGLANG_OPT_DSV41_A3_ENGRAM_PREFETCH=1
export SGLANG_OPT_DSV41_A3_PACKED_GATE=1
export SGLANG_OPT_DSV41_A3_VERIFY_MASK=1
export SGLANG_OPT_DSV41_A3_GATE_DRAW_OVERLAP=1
export SGLANG_OPT_DSV41_A3_MHC_GATE_OVERLAP=1
export SGL_IDLE_COALESCE_MS=0
export SGL_IDLE_COALESCE_QUIET_MS=0
export SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=1

# Host-local Mooncake and the cross-node SDMA transfer use separate engines.
export SGLANG_HICACHE_MOONCAKE_REUSE_TE=0
export MC_USE_TENT=1
unset MF_PROTOCOL MF_STORE_PROTOCOL
export MC_TENT_CONF="$run/memfabric_tent.json"
libs=$(python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path

print(":".join(str(Path(find_spec(name).origin).parent / sub) for name, sub in (
    ("memfabric_hybrid", "lib"), ("mooncake", ""),
)))
PY
)
export LD_LIBRARY_PATH="$libs:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
cat > "$MC_TENT_CONF" <<'JSON'
{
    "metadata_type": "p2p",
    "rpc_server_hostname": "127.0.0.1",
    "rpc_server_port": 0,
    "log_level": "info",
    "transports": {
        "memfabric": {"enable": false},
        "ascend_direct": {"enable": false},
        "rdma": {"enable": false},
        "tcp": {"enable": true},
        "shm": {"enable": false},
        "gds": {"enable": false},
        "hp_tcp": {"enable": false},
        "fabric": {"enable": false},
        "mnnvl": {"enable": false},
        "nvlink": {"enable": false}
    },
    "policy": [
        {"name": "default_memory", "segment_type": "memory", "transports": ["tcp"]}
    ]
}
JSON

# Attention TP is 1. Each of the 16 DP ranks contributes 32 GiB to the shared store.
MODEL=/home/weights/DeepSeek-V4.1-Flash-1017-w4a8
exec python3 -m sglang.launch_server \
    --model-path "$MODEL" \
    --served-model-name dsv4 \
    --host 192.168.25.213 \
    --port 30001 \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend ascend \
    --disaggregation-bootstrap-port 18998 \
    --watchdog-timeout 1200 \
    --device npu \
    --attention-backend dsv4 \
    --page-size 128 \
    --trust-remote-code \
    --tp-size 16 \
    --ep-size 16 \
    --attn-dp-size 16 \
    --enable-dp-lm-head \
    --engram-config '{
        "placement": "cpu",
        "replication": "per_node",
        "pool": {
            "store_url": "tcp://127.0.0.1:24680"
        }
    }' \
    --moe-a2a-backend ascend_ops \
    --disable-shared-experts-fusion \
    --moe-ascend-ops-config '{
        "prefill": "fused_op",
        "decode": "fused_op",
        "fused_op_max_tokens_per_rank": 1920
    }' \
    --speculative-algorithm DSPARK \
    --speculative-draft-model-path "$MODEL" \
    --speculative-draft-model-quantization modelslim \
    --speculative-draft-attention-backend ascend \
    --speculative-num-draft-tokens 8 \
    --speculative-dspark-block-size 7 \
    --speculative-moe-a2a-backend ascend_ops \
    --speculative-moe-ascend-ops-config '{
        "prefill": "alltoallv",
        "decode": "low_latency"
    }' \
    --skip-server-warmup \
    --cuda-graph-backend-prefill disabled \
    --cuda-graph-backend-decode disabled \
    --enable-encoder-swa-bounded-replay \
    --enable-decoder-swa-bounded-replay \
    --context-length 139264 \
    --mem-fraction-static 0.81 \
    --swa-full-tokens-ratio 0.25 \
    --max-total-tokens 1048576 \
    --max-running-requests 96 \
    --max-prefill-tokens 131072 \
    --chunked-prefill-size 30720 \
    --load-balance-method round_robin \
    --load-snapshot-publish-interval 1 \
    --enable-eplb \
    --ep-dispatch-algorithm dynamic \
    --ep-num-redundant-experts 64 \
    --eplb-rebalance-num-iterations 512 \
    --expert-distribution-recorder-buffer-size 128 \
    --json-model-override-args '{
        "architectures": [
            "DeepseekV4ForCausalLM"
        ],
        "quantization_config": null
    }' \
    --language-model-only \
    --reasoning-parser deepseek-v4 \
    --enable-metrics \
    --enable-cache-report \
    --enable-hierarchical-cache \
    --hicache-io-backend kernel_ascend \
    --hicache-mem-layout page_first \
    --hicache-ratio 4 \
    --hicache-write-policy write_through \
    --hicache-storage-backend mooncake \
    --hicache-storage-prefetch-policy wait_complete \
    --hicache-storage-backend-extra-config '{
        "master_server_address": "127.0.0.1:50051",
        "master_metrics_port": 39003,
        "metadata_server": "P2PHANDSHAKE",
        "protocol": "tcp",
        "local_hostname": "127.0.0.1",
        "global_segment_size": "32gb",
        "extra_backend_tag": "a3-pd-1017-128k-l3"
    }' \
    --tokenizer-worker-num 8 \
    --detokenizer-worker-num 4
