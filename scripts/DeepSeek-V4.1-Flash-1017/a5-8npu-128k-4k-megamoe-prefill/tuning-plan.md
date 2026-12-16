# `dsv41-perf-1202`：4K Prefill 降低 Device Free 的候选与 A/B 顺序

基底：`randgun/sglang:dsv41-perf-1202` @ `ca30f063269bf1e790de1559a9edd28eaff63229`。本文是在 22022 留给同事跑回归期间做的静态分析，**没有启动 NPU 试验、没有更改分支源码**。旧 21K 优化配方的结果见 [实测归档](README.md)，不能算作该分支的成绩。

## 时间先花在哪

旧 MegaMoE 采集轮八卡公共设备窗口 **206.41 ms/步**，八卡同时空闲 **15.51 ms/步（7.51%）**，单卡平均空闲 **24.86 ms/步（12.05%）**。差额 **9.36 ms/卡/步**是“本卡空闲但至少一张其他卡在工作”，不直接等于可以从整步墙钟扣掉的时间。

按八卡首个 4096 行融合核、首个 128 行融合核、最后一个融合核的中位边界切分；是核边界，不等于精确的模型层起止：

| 区段 | 八卡同时空闲（ms/步，三步平均） | 优先看什么 |
| --- | ---: | --- |
| 第一个 MegaMoE 核前 | 8.01 | batch 准入、首层前的元数据与同步；一处 0.84–0.94 ms 空洞与 `gloo:all_gather` 重合，调用来源待定位 |
| 4096 行融合核区间 | 0.00 | 没有明显的整组空洞；仍可查核本身耗时和部分 rank 空闲 |
| 128 行融合核区间 | 0.46 | 尾段小图、跨 rank 到达差，不能把这里当全部空闲来源 |
| 最后一个 MegaMoE 核后 | 7.04 | 最大单次空洞 4.36–4.62 ms，位于 `scheduler.process_batch_result`；三步八卡的 token D2H 同步均在空洞开始前完成 |

最大单次空洞平均 **4.48 ms**。假设只消掉这一段且其他操作不变，在 **采集窗口**内的理想上限约 **+2.22%**，不是无 profiler 吞吐预测。先加 `process_batch_result_prefill`、`RequestRetirer.release`、`release_kv_cache`、`UnifiedRadixCache.insert` 和 allocator 释放的窄标记；不先跳过请求退休、KV 提交或回收，也不先改 D2H。

**改代码前的 CPU 排除实验**：在 B060 的 CPython 3.12.15 用 `ca30f06` 的原始 `RadixKey.match_at`，不导入 Torch、不申请 NPU。每例 25 次，124K 整段命中中位 **151 µs**，在 128K 长边的 124K 处发生首个差异 **222 µs**，三次 128K token 数组切片/对齐 **139 µs**。这是单调用微基准，排除“一个长前缀比较就占了 4.48 ms”的假设，不能推断整个 checkpoint 开销。若新分支仍有空洞，先确认是 key 构造与重复遍历、页分配器提交，还是其他收尾工作，再在归属模块改等价的快路径；保留前缀锁、页引用计数、SWA 回收和输出顺序。

## 候选和优先级

| 优先级 | 单变量候选 | 决策边界 |
| --- | --- | --- |
| P0 | 新分支 `ascend_ops` / `allgather`，同步、eager、`trivial`，12 个本地核 | 原样 `ca30f06` 在 B060 的 mHC `auto` 选择处失败；补回同一行已验证的 mHC 兼容修复后，实测 **15,876.67 token/s/卡**。尚无新分支 Device Free，旧配方两个尾段图不在分支里。 |
| 已测降速 | `--moe-ascend-ops-config '{"prefill":"fused_op","decode":"low_latency"}'`，其他不变 | 同机仅改模式，实测 **1,313.11 token/s/卡（−91.73%）**；8 rank 检查通过 4096/128 两段 dispatcher，不能当默认。若继续查，只做按形状拆开的 provider/通信采集。这个原生 CANN 路径不等价于 #2 的实验内核。[完整 A/B](worklog.md#当前实验状态) |
| P1 | `--log-level info` → `warning`，保留逐 rank JSON | 旧 recipe 首轮/采集都每步打 Prefill 日志（每轮 448 行，含建前缀）；单测多进程日志 I/O。`SGLANG_LOG_FORWARD_ITERS=0` 仅去掉序号，不关日志。 |
| P1 | `TASK_QUEUE_ENABLE=1` → `2` | 单测 TorchNPU 的二级提交队列，观察 host 提交、HBM 峰值、队列卡住和输出。原脚本在生成计划时把它写死为 1，须在独立实验入口改计划并核对生效，外面 export 不算。`ASCEND_LAUNCH_BLOCKING` 必须保持关闭。 |
| P2 | 开常规 CPU/NPU overlap scheduler | 可能把收尾藏到下一批 forward 后面。不能只从当前离线 runner 去掉 `--disable-overlap-schedule`：现有 runner 强制同步并逐步同步设备。用实际 overlap loop，计入 drain、请求数和首 token P50；它不是 `--enable-two-batch-overlap`。旧实验 10 步窗口 +4.65%，同实验 19 步窗口 −2.68%，不能默认采用。 |
| P2 | 绑定每 rank 12 vs 8 个本地 CPU 核，各 rank 掩码不重叠 | 先查实际线程亲和性和慢 rank；不往远端 NUMA 扩。不要同时启用 `SGLANG_SET_CPU_AFFINITY=1` 覆盖实验绑核。必要时单测 `PER_STREAM_QUEUE=1`（TorchNPU 实验能力），不和 TaskQueue=2 或多流一起试。 |

不要直接把 `SGLANG_SCHEDULER_SKIP_ALL_GATHER=1` 用在 DP8：分支通过这个协议协调各 rank 的 token 数、是否有 Extend 和图投票等。`SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH` 只在符合分支条件的 overlap 场景影响 group 选择；旧同步 trace 的 Gloo 空洞还没定位到这条调用，不能靠名字改。也不关 radix cache、不改 124K 命中、不把 4K 改更大的 chunk 来稀释空闲率。后续可以另做 8K/16K 的吞吐—时延档位测试。Rust TreeCore 默认会选择可用后端，当前 NPU 设备路径退回 Python；不是强行开一个 Rust 开关就能加速。

代码锚点（固定 HEAD）：[Ascend MoE 选择](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py#L197-L245)、[arch35 MXFP4/MXFP8](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/hardware_backend/npu/moe/mega_moe.py#L322-L390)、[DP group 选择](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/managers/scheduler_components/dp_attn.py#L707-L763)。

## 开图：分段图可选，但先过正确性

新分支只把这个 A5 负载的 Prefill 分段图作为独立实验；整段 capture 和 CUDA 那条独立 128 行尾部 runner 不适用于 NPU。旧 21K 的 15 层 reader 图、4 层稀疏 Indexer 图是另一套补丁，不能用环境变量在此分支打开。

**前置修复 [sgl-project/sglang#53732](https://github.com/sgl-project/sglang/pull/53732)**：虽然上游 PR 仍是 Open，`ca30f06` 的分支历史和源码已包含三项修复：[`54bf9c6`](https://github.com/randgun/sglang/commit/54bf9c6) 按各个算子的 ABI 宽度分配 metadata，采集时的 AllGather 行数改用真实 rank 局部宽度；[`9b16fa3`](https://github.com/randgun/sglang/commit/9b16fa3) 在 NPU Prefill 图作用域中禁用 DSA/Indexer query sharding，避免捕获和回放行布局不一致。不重复应用上游 diff。该修复不替代本次 **A5 V4.1 + 124K 命中**的回放元数据验证。

- **Eager 对照**：`--enable-decoder-swa-bounded-replay --cuda-graph-backend-prefill=disabled --disable-decode-cuda-graph`。不是 Decode 负载，不开 Decode 图。
- **分段图候选**：不传旧的 `--disable-prefill-cuda-graph`，改成 `--cuda-graph-backend-prefill=breakable --cuda-graph-bs-prefill 4096`。保留 `--chunked-prefill-size 32768`（在 DP8 下是每 rank 4096），保留 bounded replay，CP/DCP/PP=1。首轮只查 **每卡 1 请求、八卡都在同一 4096 bucket**；不同时改 idle-rank fallback、TBO、`torch.compile`。
- **不能和原生 fused_op 叠加**：NPU breakable 构造时要求 `ascend_ops` 的 Prefill 为 `allgather`；`alltoallv` 和 `fused_op` 都会被拒。因此比较“eager AllGather vs 分段图 AllGather”和“eager AllGather vs eager fused_op”两组，不能把最快的两个开关直接拼起来。
- **已发现的风险**：图用零前缀 dummy capture，实测 replay 命中 124K。代码里的 capture buffer 刷新包含通用序列/页表和 kernel metadata，但没有看到专门刷新 V4.1 attention 读取的窗口索引/长度和压缩侧 top-k 等输入；不能把“捕图成功”当成“长前缀回放正确”。先用两个不同前缀及请求槽复用同一个 4096 bucket，强制确认非 eager fallback，再跟 eager 对首 token、logits、KV 写入和实际索引。失败则保留 eager，补齐元数据契约后再跑吞吐，不靠改 flag 绕过校验。

[A5 分段图 MoE 限制](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/hardware_backend/npu/graph_runner/breakable_npu_graph_backend.py#L57-L77) · [捕获 metadata 刷新](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/hardware_backend/npu/attention/dsv4_prefill_graph.py#L197-L239) · [V4.1 Attention 的输入](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2600-L2654)。

## 验收

固定模型、输入种子、DP8/EP8/CP1、KV 容量、命中和输出 token。每次只改一项，先测无 profiler 的吞吐；保留历史 10 步窗口方便对照，同时看更长窗口、完整 drain 和每步分布。各 rank 必须通过请求/缓存命中/新算量校验；图和算子改动对 eager 做同输入输出校验，必要时检查 FP32 logits 和 cache 写入，另记录 graph 捕获/回放/回退计数、峰值 HBM 与首 token P50。正收益再采三步 trace，报告同时空闲的 ms、占比和单卡空闲；不能接受吞吐不涨、只把空闲率压低的组合。
