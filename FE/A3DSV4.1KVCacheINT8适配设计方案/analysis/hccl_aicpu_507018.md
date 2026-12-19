# A3 启动排障：Engram、HCCL 与 DSpark 的 507018

[返回总览](../README.md) · [代码交付范围](../design/code_change_plan.md) · [启动与复现](../validation/reproduction.md)

**结论：** 在这批 A3 的 CPU Engram 场景中，预热顺序决定了后续自定义 AiCPU 元数据调用能否成功。未引入 C8 的父提交同样复现。C8 改变了首次触发的位置，不是本次缺陷的来源。

时间使用容器内 UTC。下文的机器尾号代表不同的 A3 主机，未特别注明的实机目录均相对 `yy_test` 的 `$HOME/logs/`。

## 1. 先分开三个启动问题

| 现象 | 排查依据 | 处理方式 |
| --- | --- | --- |
| MoE 通信缓冲不足 | 首个设备断言 `realWinSize >= minWinSize`；需要 1072693248 B，实际 419430400 B | 保留普通通信组 `HCCL_BUFFSIZE=400`，为单独的专家通信组设置 `DEEPEP_HCCL_BUFFSIZE=1400` |
| `capture_bs=[]` | TP8、注意力 DP2 时注意力 TP 为 4。草稿宽 5，候选批量 1、2 均不满足对齐 | 补充档位 4、8，保留对齐检查。不要靠关掉整个图模式来掩盖配置错误 |
| 显存不足 | 早期 TP16 设备常驻 Engram、默认分发预留下，申请 410 MiB 时只余 350.45 MiB | 先将 Engram 放主机，并按图最大批量核算专家分发容量。后续另做设备常驻对照，证实卸载不是 DSpark 的前提 |

8K 的两档验证图最多每路 `2 × 6 = 12` 个验证位置，分发容量设置为 16。后续五档图每路最多 `10 × 6 = 60` 个验证位置，容量随之提高到 64。不能只扩大图批量而沿用旧容量。

## 2. 为什么 BF16 在主图报错，C8 却在草稿图报错

A3 的自定义 AiCPU 算子 `SparseFlashMlaMetadata` 为 BF16 注意力生成调度表。首次执行 HCCL 集合通信时会启动通信进程 HCCP。如果此前已启动自定义 AiCPU 进程，特定运行环境下自定义任务可能被派发给 HCCP。C8 主模型不调用这个元数据算子，因而可以完成主图捕获；直到 BF16 草稿建图才首次暴露问题。BF16 主模型本身就要调用它，因此会更早失败。

最初异常出现在后续 `.cpu()` 同步处。在诊断检出中紧跟元数据算子执行设备同步，才确认真正失败的调用。修改窗口宽度、KV 长度、top-k、执行流、复制张量、预热一次普通元数据或关闭 `expandable_segments`，都未解决问题。单独换流、运行索引算子、运行 C8 图、提前调用一次 BF16 算子后换流，合计 32 次独立调用均通过。

215 设备日志显示自定义 AiCPU 进程为 32274，HCCP 为 1773，而失败时 `device pid user` 指向 1773；驱动报 `Grp sched_mode does not match`。进一步去掉模型、Engram、C8 和图捕获，只调换一次 `all_reduce` 与元数据调用的顺序，长度张量不变：

| 顺序 | 8 个设备的结果 |
| --- | --- |
| `all_reduce` → 元数据 → 元数据 | 两次均成功，8/8 |
| 元数据 → `all_reduce` → 元数据 | 第一次成功，第二次全部报 `507018`，算子错误码 `0x2a` |

该实验可解释错误机制，不说明所有 A3 机器都会失败。215 的顺序实验保存在 `trial-dspark-hccl-rFDaGj/`，跨流实验在 `trial-dspark-metadata-c7JuDp/`。

## 3. 实机对照与版本差异

下表均开启 DSpark，TP16、EP16、注意力 DP16，块大小 5。CPU Offload 指将 Engram 权重表放到主机内存，不是把主 KV 或 DSpark 放到 CPU。

| 机器 / 镜像后缀 | 源码 | 主 KV | Engram | 结果 | 启动目录 |
| --- | --- | --- | --- | --- | --- |
| 214 / post2 | `c6e55fd03b`，无任何 C8 代码 | BF16 | CPU | 主图失败，未进入草稿图 | `serve-a3-dspark-compare-before-c8-bf16-20261219-021712-Bfunzd` |
| 213 / post2 | `48cc843e34` | BF16 | CPU | 主图失败，未进入草稿图 | `serve-a3-dspark-compare-bf16-20261219-021238-n4sEzL` |
| 214 / post2 | `48cc843e34` | INT8 | CPU | 主图 16 路通过，草稿图失败 | `serve-a3-dspark-compare-int8-20261219-021304-nXXoqk` |
| 213 / post2 | `d750b3f208`，实验修复版 | BF16 | CPU | 主图、草稿图、HTTP 均通过 | `serve-a3-dspark-compare-fixed-bf16-20261219-021639-6YrHvR` |
| 213 / post2 | Ascend `5bd6c13ed5` | BF16 | CPU | 通过，图后 DP0 余 17.62 GB | `serve-a3-dspark-release-5bd6c13e-bf16-20261219-023054-6ubfpW` |
| 213 / post2 | Ascend `5bd6c13ed5` | BF16 | 设备 | 通过，图后 DP0 余 5.75 GB | `serve-a3-dspark-release-5bd6c13e-device-20261219-023804-wyVmdr` |
| 214 / post5 | `c6e55fd03b` | BF16 | 设备 | 两阶段建图及双路 96 token 通过 | `serve-a3-dspark-baseline-c6e55fd0-device-post5-20261219-024336-JroZF8` |

前三组都在 16 个设备上报 `507018 / 0x2a`，启动进程随后退出 137。**问题早于 C8，C8 改变的是首次触发位置。** 213 上同一发布版只删除 `--engram-config` 的两组结果证明 DSpark 不依赖 CPU 卸载，代价是每个设备少约 12 GB 可用显存。214 的 post2 设备常驻试验因更换容器中断，不计结果；post5 的成功不能用来单独归因镜像或卸载开关。

发布版已有 [Engram 专用预热](https://github.com/Ascend/sglang/blob/5bd6c13ed57409f10dc012e25ebc81dd954471b5/python/sglang/srt/hardware_backend/npu/modules/engram_offload.py#L354)，在[初始化 MemFabric 之前调用](https://github.com/Ascend/sglang/blob/5bd6c13ed57409f10dc012e25ebc81dd954471b5/python/sglang/srt/hardware_backend/npu/modules/engram_offload.py#L407)，来自 Ascend 提交 `bb5a44fa46`。启动日志中可查 `prewarmed HCCL tp_group ... before MemFabric init`。独立的通用预热补丁不属于 C8 功能交付，不能假设所有分支都有它。

## 4. 如何判断是不是同一个问题

1. 核对第一条设备错误的算子名、错误码和当时处于主模型还是草稿图捕获。先排除前面的通信容量断言和显存不足。
2. 记录设备、驱动、固件、镜像和源码，确认实际启动顺序。纯 C8 版本先对照 `--pre-warm-nccl`；Ascend 发布分支查 Engram 专用预热日志。不要用关闭图、改窗口长度或更换 KV 精度掩盖现象。
3. 如果预热顺序正确仍失败，再核对[另一组 A3 驱动与固件对照](../../BreakableNPUGraphBackend设计方案/analysis/cann_driver_firmware_507018_aicpu_after_hccl_graph_capture.md)。该记录属于另一批设备和预填充图，不能只凭同一个 `507018` 就断定根因相同。
