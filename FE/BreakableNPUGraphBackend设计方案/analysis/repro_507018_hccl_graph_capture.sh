#!/bin/bash
# 507018 最小复现：AICPU 算子 → 含 HCCL 的 NPUGraph 捕获 → AICPU 算子
#
# 现象：CANN 25.5.0 / 固件 7.8.0.5（C23）上，第 3 步报
#       error code is 507018, kernelName=SparseFlashMlaMetadata,
#       msg: execute kernel param invalid
#       26.1.1 / 9.0.0.9（C10）上全部通过。
#
# 用法（在能 docker 的宿主上，容器名默认 yy_test）：
#   bash repro_507018_hccl_graph_capture.sh            # 默认 PRE=1，即失败配置
#   PRE=0 bash repro_507018_hccl_graph_capture.sh      # 对照：不先调 AICPU 算子
#   SEGS=1 bash repro_507018_hccl_graph_capture.sh     # 改捕获段数
#   ON_CS=1 bash repro_507018_hccl_graph_capture.sh    # 第 3 步放到捕获 stream
#
# 要求：目标机 16 张 NPU 可用；若已有其他 HCCL 任务在同一批卡上，
#       已默认使用独立端口段（63100-63300），避免 EI0020 端口冲突。
#
# 预期输出（旧驱动/固件）：
#   16 pre-meta OK
#   16 cap OK
#   16 meta128 FAIL cs=0 segs=3 RuntimeError: ... error code is 507018
# 新驱动/固件：
#   16 meta128 OK cs=0 segs=3
set +e

CALL_L=${CALL_L:-128}
ON_CS=${ON_CS:-0}
SEGS=${SEGS:-3}
PRE=${PRE:-1}
PORT=${PORT:-29861}
CONTAINER=${CONTAINER:-yy_test}

docker exec -i \
    -e CALL_L="$CALL_L" -e ON_CS="$ON_CS" -e SEGS="$SEGS" -e PRE="$PRE" -e PORT="$PORT" \
    "$CONTAINER" bash -s <<'INNER'
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_BUFFSIZE=1000
export HCCL_IF_BASE_PORT=63100 HCCL_IF_BASE_PORT_RANGE=63100-63300
export HCCL_NPU_SOCKET_PORT_RANGE=63100-63300

cat > /tmp/repro17.py <<'PY'
import os
import torch
import torch_npu
import torch.distributed as dist
from datetime import timedelta

rank = int(os.environ["RANK"])
port = int(os.environ["PORT"])
CALL_L = int(os.environ["CALL_L"])
ON_CS = int(os.environ["ON_CS"])
SEGS = int(os.environ["SEGS"])
PRE = int(os.environ["PRE"])

torch.npu.set_device(0)
dist.init_process_group(
    "hccl",
    init_method=f"tcp://127.0.0.1:{port}",
    world_size=16,
    rank=rank,
    timeout=timedelta(minutes=5),
)
from sgl_kernel_npu.operators import attention as A


def log(m):
    print(f"[r{rank}] {m}", flush=True)


def meta(L):
    """DSV4-Flash 真实配置：heads 64/TP16=4, head_dim 512, win 127."""
    cu = torch.tensor([0, L], dtype=torch.int32, device="npu")
    kv = torch.tensor([L], dtype=torch.int32, device="npu")
    return A.sparse_flash_mla_metadata(
        4, 1, 512,
        cu_seqlens_q=cu,
        seqused_ori_kv=kv,
        seqused_q=(cu[1:] - cu[:-1]).to(torch.int32),
        cmp_ratio=1,
        ori_mask_mode=4,
        cmp_mask_mode=0,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        batch_size=1,
        has_ori_kv=True,
        has_cmp_kv=False,
    )


if PRE:  # (1) capture 前先执行 AICPU 算子
    meta(512)
    meta(128)
    torch_npu.npu.synchronize()
    log("pre-meta OK")

x = torch.randn(512, 512, dtype=torch.bfloat16, device="npu")
w = torch.randn(512, 512, dtype=torch.bfloat16, device="npu")
pool = torch.npu.graph_pool_handle()
cs = torch.npu.Stream()
keep = []  # 必须保活：pool token 在活图归零后不可复用（NPUCachingAllocator 断言）

with torch.npu.stream(cs):  # (2) 图内含 HCCL 集合通信
    for _ in range(SEGS):
        g = torch.npu.NPUGraph()
        g.capture_begin(pool=pool, capture_error_mode="global")
        y = torch.matmul(x, w)
        dist.all_reduce(y)
        g.capture_end()
        keep.append(g)

torch_npu.npu.synchronize()
log("cap OK")
dist.barrier()

try:  # (3) capture 后再执行 AICPU 算子
    if ON_CS:
        with torch.npu.stream(cs):
            meta(CALL_L)
            torch_npu.npu.synchronize()
    else:
        meta(CALL_L)
        torch_npu.npu.synchronize()
    log(f"meta{CALL_L} OK cs={ON_CS} segs={SEGS}")
except Exception as e:
    log(
        f"meta{CALL_L} FAIL cs={ON_CS} segs={SEGS} {type(e).__name__}: "
        + str(e).splitlines()[0][:150]
    )

dist.destroy_process_group()
PY

pids=""
for i in $(seq 0 15); do
    ASCEND_RT_VISIBLE_DEVICES=$i RANK=$i PORT=$PORT python3 /tmp/repro17.py \
        > /tmp/r17.$i.log 2>&1 &
    pids="$pids $!"
done
wait $pids

echo "---- summary ----"
grep -h "cap OK\|meta.* OK\|meta.* FAIL" /tmp/r17.*.log \
    | sed 's/\[r[0-9]*\] //' | sort | uniq -c | head
INNER
