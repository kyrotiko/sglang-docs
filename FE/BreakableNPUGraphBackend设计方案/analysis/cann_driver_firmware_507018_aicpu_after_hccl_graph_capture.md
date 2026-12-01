# 507018（SparseFlashMlaMetadata aicpu exception）根因定位：驱动/固件代差

记录 breakable prefill graph 在 A3 上 `SparseFlashMlaMetadata ... 507018` 的定位过程。
结论：**该错误由宿主机驱动/固件代差（25.5.0 / 7.8.0.5 vs 26.1.1 / 9.0.0.9）引起，
与镜像、算子包构建、机器硬件、负载均无关，不是 SGLang 逻辑缺陷。**
复现不需要模型、不需要启动 sglang 服务。

- 日期：2026-12-01
- 验证机器：61.47.19.66 / .68 / .69 / .70（.67 因满载 + NPU0 Alarm 跳过）
- 相关背景：`cann92_kernel_metadata_abi_divergence.md`（QLI 2048/1024）、
  PR53732 验证报告（DSV4 replay 507018）

## 1. 现象

A3 + CANN 9.2 镜像上，DSV4-Flash w8a8 的 breakable prefill graph：

- 512 桶 capture 成功；
- 第二个桶（128）capture 阶段报错，或单桶 512 时首个请求 replay 报错；
- 报错形态固定：

```text
RuntimeError: operator():../torch_npu/csrc/aten/common/LocalScalarDenseNpu.cpp:24
NPU function error: c10_npu::acl::AclrtSynchronizeStreamWithTimeout(copy_stream),
error code is 507018
AI CPU kernel execution failed, ... kernelName=SparseFlashMlaMetadata,
msg: execute kernel param invalid
Fail when using backend: breakable for prefill runner.
```

补充观察：报错机器上 capture 明显偏慢（日志中 `185.77s/it`，对照机器约 12–15s），
但实测算力与单算子时延与正常机器一致（见 §3），慢在宿主机侧，不是卡故障。

## 2. 环境对照（决定性差异只有一个）

| 机器 | 驱动 | 固件 | 驱动 Innerversion | 镜像 | sgl_kernel_npu 构建 | 结果 |
|---|---|---|---|---|---|---|
| 61.47.19.69 | **25.5.0** | **7.8.0.5.216** | V100R001C23SPC005B219 | cann9.2.0-a3-B060 | `...5af727da65_tp_3247f4a518` | **FAIL 16/16** |
| 61.47.19.70 | **25.5.0** | **7.8.0.5.216** | V100R001C23SPC005B219 | cann9.2.0-a3-B060 | `...5af727da65_tp_3247f4a518` | **FAIL 16/16** |
| 61.47.19.66 | 26.1.1 | 9.0.0.9.220 | V100R001C10SPC009B220 | cann9.2.0-a3-B060 | `...5af727da65_tp_3247f4a518` | PASS |
| 61.47.19.68 | 26.1.1 | 9.0.0.9.220 | V100R001C10SPC009B220 | **cann9.2.0-a3-B050** | **`...e679f6ca83_tp_30e43b27d9`** | PASS |

`.68` 这一组是最强证据：**镜像不同（B050 vs B060）、算子包构建不同、机器不同，
只有驱动/固件代与正常组相同 → 通过**。因此决定因素是驱动/固件代差。

已排除的项（两台/多台实测一致）：

| 项 | .69 / .70 | .66 / .68 | 结论 |
|---|---|---|---|
| 板卡 | IT22HMDA_4_S，20 AICore，1650MHz | 同 | 一致 |
| bf16 4096³ 算力 | 245.6 TFLOPS | 245.2 TFLOPS | 一致 |
| metadata 算子时延 | 冷 2.8s / 热 0.29ms | 冷 3.3s / 热 0.29ms | 一致 |
| `op-timeout` | 4295ms | 4295ms | 一致，非超时设置 |
| `aicpu-config` | 设备不支持查询 | 同 | — |
| torch / torch_npu / triton | 2.13.0 / 2.13.0 / 3.6.0 | 同 | 一致 |
| sglang 代码 | `fix/npu-prefill-graph-b060 @ 891b418020` | 同 | 一致（.68 镜像内构建号不同，仍通过） |

## 3. 最小复现（无模型、无服务，16 rank，约 60 行）

触发条件三段，缺一不可（见 §4 矩阵）：

1. **先**执行 AICPU 算子 `sparse_flash_mla_metadata`（512 / 128）；
2. 在 side stream 上用共享 pool 捕获 NPUGraph，**图内含 HCCL 集合通信**（all_reduce）；
3. **再**执行 `sparse_flash_mla_metadata`。

25.5.0 / 7.8.0.5：16/16 rank 在步骤 3 报 507018；26.1.1 / 9.0.0.9：16/16 通过。

运行方式：在 `yy_test` 容器内执行脚本（脚本见 §8），
`PRE=1 CALL_L=128 ON_CS=0 SEGS=3 PORT=29861 bash repro.sh`。

关键参数取自 DSV4-Flash 真实配置：`num_heads_q=64/TP16=4`、`head_dim=512`、
`ori_win_left=127`、`layout_q=TND`、`layout_kv=PA_BBND`。

注意：若目标机器上已有其他 HCCL 任务，需要独立端口段，否则 HCCL 初始化会报 EI0020
（单卡多进程端口冲突），与本文的 507018 无关：

```bash
export HCCL_IF_BASE_PORT=63100 HCCL_IF_BASE_PORT_RANGE=63100-63300
export HCCL_NPU_SOCKET_PORT_RANGE=63100-63300
```

## 4. 控制变量矩阵（.69，驱动 25.5.0 / 7.8.0.5）

| 实验 | ① 先调 AICPU | ② 图内 HCCL | ③ 再调 AICPU | 结果 |
|---|---|---|---|---|
| A | ✔ | ✘（无捕获） | ✔ | OK |
| B | ✘ | ✔ | ✔ | OK |
| C | ✔ | ✔（图内无集合通信） | ✔ | OK |
| D | ✔ | ✔（图内含 all_reduce） | ✔ | **FAIL 16/16（507018）** |

即在旧驱动/固件上，**"AICPU 算子 → 含 HCCL 的图捕获 → AICPU 算子"** 这一组合才触发。
把 ③ 放到捕获 stream 上执行、增加 `dist.barrier()`、减少/增加段数都不能规避
（见实验记录），说明不是简单的跨流顺序或段数问题，而是旧固件在 HCCL 图捕获后
AICPU 执行上下文被破坏。

## 5. 与 SGLang 代码路径的对应

该触发链正是 prefill graph 捕获循环的顺序（本地仓库定位，B060 overlay 行号可能偏移）：

1. `PrefillCudaGraphRunner.capture_one_shape()`：先
   `_init_forward_metadata_for_capture()`，即 **AICPU metadata 先执行**
   （`prefill_cuda_graph_runner.py`）；
2. `BreakableNPUGraphBackend.capture_one()` → `capture_one` 内捕获 transformer body，
   MoE 走 `ascend_ops` allgather，**HCCL 集合通信被记录进图**
   （`hardware_backend/npu/graph_runner/breakable_npu_graph_backend.py`）；
3. 下一个桶再次 `capture_prepare()` → `init_forward_metadata()` →
   `_kernel_metadata_from_parts()` 调 `sparse_flash_mla_metadata`
   （`hardware_backend/npu/attention/ascend_dsv4_backend.py:4410/4544`）→ **507018**。

单桶 512 的首个 replay 也报同一错误，是因为 replay 前同样要重建 metadata，
而上一轮 capture 已经把设备置于该状态。

这解释了此前两个"看似矛盾"的观测：
- 单桶也失败（与桶数量无关）；
- 降 `mem-fraction` 只消除 OOM，不消除 507018。

## 6. 结论

1. **根因**：CANN 25.5.0 / 固件 7.8.0.5（C23 分支）上，HCCL 集合通信被捕获进
   NPUGraph 之后，后续 AICPU 算子执行异常，报 `507018 / execute kernel param invalid`。
   26.1.1 / 9.0.0.9（C10 分支）无此问题。镜像 `cann9.2.0-a3-*` 属 C10 代，与 26.x 驱动配套。
2. **不是 SGLang 缺陷**：同一镜像、同一代码、同一算子包构建，仅驱动/固件不同即复现/不复现。
   此前 PR53732 报告中把 507018 归为"产品问题"应改判为**环境（驱动/固件代差）相关**。
3. **不是超时设置**：两台 `op-timeout` 相同（4295ms）；`AclrtSynchronize...` 只是暴露点。
4. **不是"卡慢"**：算力与算子时延一致；旧机器 capture 慢属宿主机负载副作用，最多放大问题。

## 7. 建议

1. 将 61.47.19.69 / .70 的**驱动 + 固件升级到 26.1.1 / 9.0.0.9**（与 .66 / .68 一致），
   预期直接消除 507018；升级前不要在这两台上验证 prefill graph 特性。
2. 以本文最小复现向 Ascend 报 bug：旧固件 + HCCL 图捕获 + AICPU 算子。
3. 验证统一使用 .66 / .68；`.67` 因 HBM≈98%、AICore 91%、NPU0 Alarm 且有他人任务，
   本轮跳过（其镜像与算子包构建与 .68 相同，不影响结论）。

## 8. 附录：复现脚本

可执行版本见同目录：[`repro_507018_hccl_graph_capture.sh`](repro_507018_hccl_graph_capture.sh)
（默认 `PRE=1`，即失败配置；`PRE=0` 为对照）。下面为同一脚本的清单，便于直接阅读。

在对端机器 `yy_test` 容器内运行。依赖：`torch_npu`、`sgl_kernel_npu`、16 张卡空闲。

```bash
set +e
# 用法: PRE=1 CALL_L=128 ON_CS=0 SEGS=3 PORT=29861 bash repro.sh
CALL_L=${CALL_L:-128}; ON_CS=${ON_CS:-0}; SEGS=${SEGS:-3}; PRE=${PRE:-0}; PORT=${PORT:-29801}
docker exec -i -e CALL_L="$CALL_L" -e ON_CS="$ON_CS" -e SEGS="$SEGS" -e PRE="$PRE" -e PORT="$PORT" yy_test bash -s <<'INNER'
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_BUFFSIZE=1000
# 与已有 HCCL 任务共存时必须换端口段，否则 EI0020
export HCCL_IF_BASE_PORT=63100 HCCL_IF_BASE_PORT_RANGE=63100-63300
export HCCL_NPU_SOCKET_PORT_RANGE=63100-63300
cat > /tmp/repro17.py <<'PY'
import os, torch, torch_npu, torch.distributed as dist
from datetime import timedelta
rank=int(os.environ["RANK"]); port=int(os.environ["PORT"])
CALL_L=int(os.environ["CALL_L"]); ON_CS=int(os.environ["ON_CS"])
SEGS=int(os.environ["SEGS"]); PRE=int(os.environ["PRE"])
torch.npu.set_device(0)
dist.init_process_group("hccl", init_method=f"tcp://127.0.0.1:{port}",
                        world_size=16, rank=rank, timeout=timedelta(minutes=5))
from sgl_kernel_npu.operators import attention as A

def log(m): print(f"[r{rank}] {m}", flush=True)

def meta(L):
    cu = torch.tensor([0, L], dtype=torch.int32, device='npu')
    kv = torch.tensor([L], dtype=torch.int32, device='npu')
    return A.sparse_flash_mla_metadata(
        4, 1, 512,
        cu_seqlens_q=cu, seqused_ori_kv=kv,
        seqused_q=(cu[1:] - cu[:-1]).to(torch.int32),
        cmp_ratio=1, ori_mask_mode=4, cmp_mask_mode=0,
        ori_win_left=127, ori_win_right=0,
        layout_q='TND', layout_kv='PA_BBND',
        batch_size=1, has_ori_kv=True, has_cmp_kv=False)

if PRE:                                   # ① capture 前先跑 AICPU 算子
    meta(512); meta(128); torch_npu.npu.synchronize(); log("pre-meta OK")

x = torch.randn(512, 512, dtype=torch.bfloat16, device='npu')
w = torch.randn(512, 512, dtype=torch.bfloat16, device='npu')
pool = torch.npu.graph_pool_handle(); cs = torch.npu.Stream(); keep = []
with torch.npu.stream(cs):
    for _ in range(SEGS):                 # ② 图内含 HCCL 集合通信
        g = torch.npu.NPUGraph(); g.capture_begin(pool=pool, capture_error_mode="global")
        y = torch.matmul(x, w); dist.all_reduce(y); g.capture_end(); keep.append(g)
torch_npu.npu.synchronize(); log("cap OK"); dist.barrier()

try:                                      # ③ capture 后再跑 AICPU 算子
    if ON_CS:
        with torch.npu.stream(cs): meta(CALL_L); torch_npu.npu.synchronize()
    else:
        meta(CALL_L); torch_npu.npu.synchronize()
    log(f"meta{CALL_L} OK cs={ON_CS} segs={SEGS}")
except Exception as e:
    log(f"meta{CALL_L} FAIL cs={ON_CS} segs={SEGS} {type(e).__name__}: "
        + str(e).splitlines()[0][:150])
dist.destroy_process_group()
PY
pids=""
for i in $(seq 0 15); do
  ASCEND_RT_VISIBLE_DEVICES=$i RANK=$i PORT=$PORT python3 /tmp/repro17.py \
    > /tmp/r17.$i.log 2>&1 & pids="$pids $!"
done
wait $pids
grep -h "cap OK\|meta.* OK\|meta.* FAIL" /tmp/r17.*.log | sed 's/\[r[0-9]*\] //' | sort | uniq -c | head
INNER
```

预期输出（旧驱动/固件）：

```text
     16 pre-meta OK
     16 cap OK
     16 meta128 FAIL cs=0 segs=3 RuntimeError: npuSynchronizeDevice:... error code is 507018
```

新驱动/固件：`16 meta128 OK cs=0 segs=3`。

## 9. 现场与清理

- 全程未启动 sglang 服务，仅在 `yy_test` 容器内跑短程序；
- 61.47.19.70：与在线 `dsv4` 服务共存（独立 HCCL 端口），事后核验
  `/health_generate` 200、`/v1/models` 正常；
- 61.47.19.68：容器原为 stopped，测试后已 `docker stop` 还原；
- 各机无残留进程；容器内 `/tmp/repro16.*.log`、`/tmp/r17.*.log` 为测试日志。
