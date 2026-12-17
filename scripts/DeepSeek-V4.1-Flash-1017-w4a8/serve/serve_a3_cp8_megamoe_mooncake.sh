#!/usr/bin/env bash
# RP4 A3 B066 / 128K/1 / CP8 / AscendOps Prefill MegaMoE / SLI17092
# bash /home/y00627667/scripts/serve/mooncake_sli17092_cp8_megamoe.sh
# The two sourced files are inlined below; run on 216 from a path under /home.
# Run one fixed recipe in yy_test. Paths are the same on the host and in the container.
#[[ $# == 0 ]] || { printf 'This recipe takes no arguments.
#' >&2; exit 2; }
#if [[ ! -e /.dockerenv && ! -e /run/.containerenv ]]; then
#    flags=(-i)
#    if [[ -t 0 && -t 1 ]]; then flags+=(-t); fi
#    exec docker exec "${flags[@]}" yy_test bash "$(realpath "$0")"
#fi
#umask 077
#export HOME=/home/y00627667
#WORK_DIR=$HOME
#export PATH="/usr/local/python3.12.15/bin:$PATH"
#cd "$WORK_DIR" || exit 1
#mkdir -p "$HOME/logs/rp4/serve" || exit 1
#log=$(mktemp "$HOME/logs/rp4/serve/$(basename "$0" .sh)-$(date +%Y%m%d-%H%M%S)-XXXXXX.log") || exit 1
#printf 'Service log: %s
#' "$log"
#exec > >(tee -a "$log") 2>&1
export MODEL_PATH=/home/weights/DeepSeek-V4.1-Flash-1017-w4a8
export HICACHE_DRAM_SIZE=2GB
export CHUNKED_PREFILL_SIZE=16384
export SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=0
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# ===== Ascend Environment =====
export HCCL_CONNECT_TIMEOUT=300
export HCCL_EXEC_TIMEOUT=1800
export HCCL_OP_EXPANSION_MODE=AIV
export ACL_DEVICE_SYNC_TIMEOUT=60
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export TRANSFORMERS_VERBOSITY=error

# Host 网络下不同容器共享回环地址，HCCL 端口段需独立。
export HCCL_SOCKET_IFNAME=lo
export HCCL_IF_BASE_PORT=61000
export GLOO_SOCKET_IFNAME=lo
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_DEFAULT_THINKING=1
export SGLANG_DSV4_REASONING_EFFORT=max
export HCCL_BUFFSIZE=400
export DEEPEP_HCCL_BUFFSIZE=1800
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

# ===== DSPARK =====
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_FAST_KERNEL=0
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=150
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_NATIVE_ATTN=0
export SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1
export SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_OPT_USE_HC_TRITON=0
export SGLANG_OPT_USE_HC_TILELANG=0
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export SGLANG_DSV4_GRAPH_MAX_SEQ=131072
export SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0

# ===== Tunables =====
PORT=30000
SERVED_MODEL_NAME=dsv4
TP_SIZE=16
ATTN_DP_SIZE=2
PREFILL_TEST_ARGS=()
MOONCAKE_GLOBAL_SEGMENT_SIZE=
MEM_FRACTION=0.75
MAX_RUNNING_REQUESTS=32
MAX_PREFILL_TOKENS=32768
MOE_A2A_BACKEND=deepep
DEEPEP_MODE=auto
ATTENTION_BACKEND=ascend
TOKENIZER_WORKERS=16
ENABLE_DP_LM_HEAD=1
DP_LM_HEAD_ARG=()
if [[ "$ENABLE_DP_LM_HEAD" == 1 ]]; then DP_LM_HEAD_ARG=(--enable-dp-lm-head); fi


#export SGLANG_PATH="$WORK_DIR/repos/sglang-ascend/python"
#export SGL_KERNEL_NPU_PATH="$WORK_DIR/deps/rp4/sgl-kernel-npu-sli17092"
# CP8 = TP16 / attention DP2. Attention TP becomes 1 instead of 8.
# Mooncake divides by attention TP: 4 GiB / 1 x 16 ranks = 64 GiB as in the baseline.
# Matched CP1 / CP8 single-token tests: reserve KV capacity and omit decode-only graph capture.
MEM_FRACTION=0.85
# The ARCH22 fused dispatcher checks the DP-local unsharded count; protect the 4096-row limit.
CHUNKED_PREFILL_SIZE=8192
PREFILL_TEST_ARGS=(--cuda-graph-backend-decode disabled --enable-prefill-cp --cp-strategy interleave)
MOE_A2A_BACKEND=ascend_ops
PREFILL_TEST_ARGS+=(--moe-ascend-ops-config '{"prefill":"fused_op","decode":"low_latency","fused_op_max_tokens_per_rank":4096}')
# Allow scratch memory for the W4A8 fused kernel on A3. Match the DeepEP control.
PREFILL_TEST_ARGS+=(--max-total-tokens 589824)
MOONCAKE_GLOBAL_SEGMENT_SIZE=4GB

export MOONCAKE_GLOBAL_SEGMENT_SIZE
export MOONCAKE_MASTER_PORT=50051
export MOONCAKE_MASTER_METRICS_PORT=39003
export MF_TRANSFER_TIMEOUT=10000

#export PYTHONPATH="$SGLANG_PATH${SGL_KERNEL_NPU_PATH:+:$SGL_KERNEL_NPU_PATH}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING
set +u
for f in /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash \
         /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash; do
  [[ -f "$f" ]] && source "$f"
done
#export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
#_MF_LIBS=$(python3 - <<'PY'
#from importlib.util import find_spec
#from pathlib import Path
#print(':'.join(str(Path(find_spec(mod).origin).parent / sub)
#               for mod, sub in [('memfabric_hybrid', 'lib'), ('mooncake', '')]))
#PY
#) || exit 1
#export LD_LIBRARY_PATH="${_MF_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
#command -v mooncake_master || exit 1
#printf 'launcher pid=%s\n' "$$"
#git -C "$SGLANG_PATH" log -1 --format='SGLang %h %D' || exit 1
#python3 - <<'PY' || exit 1
#from importlib.util import find_spec
#import os
#from pathlib import Path
#from mooncake.store import MooncakeDistributedStore
#for name in ('sglang', 'sgl_kernel_npu', 'mooncake', 'memfabric_hybrid'):
#    path = Path(find_spec(name).origin).resolve()
#    print(f'{name}: {path}')
#    if name == 'sglang' and not path.is_relative_to(Path(os.environ['SGLANG_PATH']).resolve()):
#        raise SystemExit('Unexpected SGLang source path')
#    if name == 'sgl_kernel_npu':
#        overlay = os.environ['SGL_KERNEL_NPU_PATH']
#        if overlay and not path.is_relative_to(Path(overlay).resolve()):
#            raise SystemExit('Expected A3 SLI overlay: ' + overlay)
#        if not overlay and 'site-packages' not in path.parts:
#            raise SystemExit('Expected stock B066 sgl_kernel_npu')
#    if name in ('mooncake', 'memfabric_hybrid') and 'site-packages' not in path.parts:
#        raise SystemExit(f'Expected the installed {name}, got {path}')
#for method in ('batch_get_into', 'batch_put_from', 'register_buffer'):
#    if not hasattr(MooncakeDistributedStore, method):
#        raise RuntimeError(f'installed mooncake store lacks {method}')
#PY
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"

# Mooncake/MemFabric 动态库路径：libmf_smem.so 在 memfabric_hybrid/lib 下。
_MF_LIBS=$(python3 - <<'PY'
import os
parts = []
for mod, sub in (("memfabric_hybrid", "lib"), ("mooncake", None)):
    try:
        m = __import__(mod)
        p = os.path.dirname(m.__file__)
        if sub:
            p = os.path.join(p, sub)
        if os.path.isdir(p):
            parts.append(p)
    except Exception:
        pass
print(":".join(parts))
PY
)
[[ -n "$_MF_LIBS" ]] && export LD_LIBRARY_PATH="${_MF_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# ===== HiCache L3 / Mooncake =====
HICACHE_RATIO=2
export MC_USE_TENT=1
export MF_PROTOCOL=device_sdma
export MF_STORE_PROTOCOL=device_sdma
export SGLANG_HICACHE_MOONCAKE_REUSE_TE=0

l3_dir=$(mktemp -d "${TMPDIR:-/tmp}/p64-l3-mooncake.XXXXXX") || exit 1
export MC_TENT_CONF="$l3_dir/memfabric_tent.json"
master_pid=
server_pid=
cleanup() {
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
  if [[ -n "$master_pid" ]]; then
    kill "$master_pid" 2>/dev/null || true
    wait "$master_pid" 2>/dev/null || true
  fi
  rm -f -- "$l3_dir/memfabric_tent.json" "$l3_dir/local.json"
  rmdir -- "$l3_dir" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

python3 - "$l3_dir" "$TP_SIZE" "$HICACHE_DRAM_SIZE" "$MOONCAKE_GLOBAL_SEGMENT_SIZE" \
  "$MOONCAKE_MASTER_PORT" "$MOONCAKE_MASTER_METRICS_PORT" "$PORT" <<'PY' || exit 1
import json
import re
import socket
import sys
from pathlib import Path

directory = Path(sys.argv[1])
tp_size = int(sys.argv[2])
per_rank = sys.argv[3]
total_override = sys.argv[4]
ports = [int(p) for p in sys.argv[5:8]]
UNITS = {
    '': 1, 'b': 1, 'k': 1 << 10, 'm': 1 << 20, 'g': 1 << 30, 't': 1 << 40,
    'kb': 1 << 10, 'mb': 1 << 20, 'gb': 1 << 30, 'tb': 1 << 40,
}

def to_bytes(text):
    match = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]*)\s*', text)
    if not match or match.group(2).lower() not in UNITS:
        raise SystemExit(f'Unsupported size: {text!r}')
    return int(float(match.group(1)) * UNITS[match.group(2).lower()])

if len(set(ports)) != 3 or any(not 1025 <= port <= 65535 for port in ports):
    raise SystemExit('Mooncake master and SGLang require three distinct ports between 1025 and 65535')
for port in ports:
    with socket.socket() as probe:
        try:
            probe.bind(('127.0.0.1', port))
        except OSError as exc:
            raise SystemExit(f'Port 127.0.0.1:{port} is unavailable: {exc}') from exc

total_bytes = to_bytes(total_override) if total_override else to_bytes(per_rank) * tp_size
if tp_size <= 0 or total_bytes <= 0 or total_bytes % tp_size:
    raise SystemExit(f'Mooncake store size {total_bytes} must be a positive multiple of tp_size {tp_size}')

(directory / 'memfabric_tent.json').write_text(json.dumps({
    'metadata_type': 'p2p',
    'rpc_server_hostname': '127.0.0.1',
    'rpc_server_port': 0,
    'log_level': 'info',
    'transports': {
        'memfabric': {'enable': True},
        'ascend_direct': {'enable': False},
        'rdma': {'enable': False},
        'tcp': {'enable': False},
        'shm': {'enable': False},
        'gds': {'enable': False},
        'hp_tcp': {'enable': False},
        'fabric': {'enable': False},
        'mnnvl': {'enable': False},
        'nvlink': {'enable': False},
    },
    'policy': [
        {'name': 'default_memory', 'segment_type': 'memory', 'transports': ['memfabric']},
    ],
}, indent=2), encoding='utf-8')
(directory / 'local.json').write_text(json.dumps({
    'master_server_address': f'127.0.0.1:{ports[0]}',
    'master_metrics_port': ports[1],
    'metadata_server': 'P2PHANDSHAKE',
    'protocol': 'ascend',
    'global_segment_size': total_bytes,
    'local_hostname': '127.0.0.1',
    'extra_backend_tag': 'dsv4-p90-l3',
}, indent=2), encoding='utf-8')
print(f'Mooncake store: {total_bytes / 1024**3:.2f} GiB configured (before attention-DP replication), '
      f'{total_bytes // tp_size / 1024**3:.2f} GiB nominal per TP rank, protocol=ascend (TENT/MemFabric)')
PY

# B066 的 gflags 帮助使用单横线；单机服务仅绑定回环地址。
master_flags=(--eviction_high_watermark_ratio=0.95 --rpc_address=127.0.0.1
              "--rpc_port=$MOONCAKE_MASTER_PORT" --metrics_host=127.0.0.1
              "--metrics_port=$MOONCAKE_MASTER_METRICS_PORT")
mooncake_master "${master_flags[@]}" &
master_pid=$!
python3 - "$master_pid" "$MOONCAKE_MASTER_PORT" <<'PY' || exit 1
import os
import socket
import sys
import time
pid, port = map(int, sys.argv[1:])
deadline = time.monotonic() + 60
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
    except ProcessLookupError as exc:
        raise SystemExit('Mooncake master exited before it opened its RPC port') from exc
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=0.5):
            break
    except OSError:
        time.sleep(0.2)
else:
    raise SystemExit(f'Mooncake master did not listen on {port}')
PY

printf 'DSV4.1 A3 PURE-PREFILL (standalone) 127.0.0.1:%s\n' "$PORT"
printf 'model=%s tp=%s attn-dp=%s attention=%s mem-fraction=%s\n' "$MODEL_PATH" "$TP_SIZE" "$ATTN_DP_SIZE" "$ATTENTION_BACKEND" "$MEM_FRACTION"
printf 'max-running-req=%s max-prefill=%s chunked-prefill=%s hicache-ratio=%s\n' "$MAX_RUNNING_REQUESTS" "$MAX_PREFILL_TOKENS" "$CHUNKED_PREFILL_SIZE" "$HICACHE_RATIO"
printf 'l3=mooncake master=127.0.0.1:%s TENT/MemFabric device_sdma\n' "$MOONCAKE_MASTER_PORT"

python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host 127.0.0.1 --port "$PORT" \
  --tp-size "$TP_SIZE" \
  --page-size 128 \
  --trust-remote-code \
  --device npu \
  --attention-backend "$ATTENTION_BACKEND" \
  --attn-dp-size "$ATTN_DP_SIZE" \
  "${PREFILL_TEST_ARGS[@]}" \
  "${DP_LM_HEAD_ARG[@]}" \
  --watchdog-timeout 9000 \
  --max-running-requests "$MAX_RUNNING_REQUESTS" \
  --mem-fraction-static "$MEM_FRACTION" \
  --max-prefill-tokens "$MAX_PREFILL_TOKENS" \
  --chunked-prefill-size "$CHUNKED_PREFILL_SIZE" \
  --kv-cache-dtype auto \
  --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"], "quantization_config": null}' \
  --reasoning-parser deepseek-v4 \
  --language-model-only \
  --moe-a2a-backend "$MOE_A2A_BACKEND" --deepep-mode "$DEEPEP_MODE" \
  --enable-metrics \
  --enable-cache-report \
  --enable-hierarchical-cache \
  --hicache-io-backend kernel_ascend \
  --hicache-mem-layout page_first \
  --hicache-ratio "$HICACHE_RATIO" \
  --hicache-write-policy write_through \
  --hicache-storage-backend mooncake \
  --hicache-storage-prefetch-policy wait_complete \
  --hicache-storage-backend-extra-config "@$l3_dir/local.json" \
  --tokenizer-worker-num "$TOKENIZER_WORKERS" &
server_pid=$!
printf 'server pid=%s, Mooncake master pid=%s\n' "$server_pid" "$master_pid"
wait "$server_pid"
status=$?
server_pid=
exit "$status"
