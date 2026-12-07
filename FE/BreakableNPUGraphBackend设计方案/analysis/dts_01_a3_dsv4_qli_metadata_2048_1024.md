# 提单 1｜A3 DSV4-Flash-W8A8：预填充录图时 QLI 报 metadata 长度 2048，要求 1024

**结论（2026-12-07 核对）：** QLI 长度错误已修复。B050 的 A3 16 卡精度 CI 已通过（180/198）；B060 已验证能通过原失败的录图阶段，但下表所列 B060 复跑未完成全量精度评测。不能把 B050 的通过记录作 B060 的验收结果。

## 1. 原因分析

服务启动时会用样例输入预先记录一批计算，处理真实提示词时再回放，这就是预填充图（prefill graph）。录图时需要给每个算子预留一个固定地址的数组，存放描述本次计算的数据（metadata）。数组长度由**读取它的算子**规定，不是越长越安全。

- **外部接口变化：** [sgl-kernel-npu #939](https://github.com/sgl-project/sgl-kernel-npu/pull/939) 适配 CANN 9.2。在 A3 上，稀疏注意力的 metadata 从 1024 变为 **2048 个 int32**；用于选择历史 token 的索引算子 QLI（`QuantLightningIndexerV2`）仍要求**恰好 1024 个 int32**。
- **SGLang 缺陷引入：** [sglang #49481](https://github.com/sgl-project/sglang/pull/49481) 新增预填充图时，取所有 metadata 数组中的最大长度，然后给每个算子都按这个长度分配。于是 QLI 也收到 2048，启动预热直接报 `EZ0015: metadata shape size 2048, must be 1024`，尚未开始答题。上游改变了一个算子的接口，缺陷是框架错误地假定所有算子等长。

## 2. 修改文件清单

[主仓修复 #53732（Files）](https://github.com/sgl-project/sglang/pull/53732/files) · [Ascend 发布分支修复 #1529（Files，已合入 `release/20261215`）](https://github.com/Ascend/sglang/pull/1529/files)。以下只列本提单相关文件：

| 文件 | 修改 |
| --- | --- |
| `python/sglang/srt/hardware_backend/npu/attention/dsv4_prefill_graph.py` | 去掉统一宽度，分别为各算子分配录图数组。 |
| `test/registered/unit/npu/graph_runner/test_dsv4_prefill_graph_metadata.py` | 用 2048 和 1024 混合输入做回归，检查每个数组的长度。 |

## 3. 处理意见

在**包含修复的代码或镜像**上重新跑 A3 16 卡 DSV4-W8A8 GPQA CI，不要只重试旧提交。验收分两步：启动预热、录图不再报 QLI 长度错误；随后跑完 198 题并检查精度。若要验收 **B060**，建议固定到已验证可通过录图的 `26.0.rc3 / 9.0.0.3.220` 驱动/固件节点，使用已提高的用例超时预算重新跑。若报 `SparseFlashMlaMetadata 507018`，按[独立的驱动/固件问题](cann_driver_firmware_507018_aicpu_after_hccl_graph_capture.md)跟踪，不要回退本修复。

## 4. 实现说明

录图前先按正常路径生成一次各算子的 metadata，以它们的实际输出作样本。修复前是“找出最长的数组，所有数组都照它分配”；修复后是“每个数组用自己的 `tensor.numel()` 分配”。这样稀疏注意力拿 2048，QLI 拿 1024；回放仍向已分配的数组原地更新数据，不改变地址。无需硬编码 CANN 版本，也没有改算子本身。

## 5. 开发人员测试报告

| 场景 | CI 链接 | 核对结果 |
| --- | --- | --- |
| 修复前，A3 / B060 | [主仓原始失败 job](https://github.com/sgl-project/sglang/actions/runs/46096195872/job/140828789662) | 预热调用 QLI 时报 2048/1024，服务未就绪，无精度成绩。 |
| 修复后，A3 16 卡 / B050 | [Ascend `sr1-acc-16-npu-a3`，通过](https://github.com/Ascend/sglang/actions/runs/46608796447/job/142508413377) | 应用 B050 对应补丁，128/512 两档录图通过；GPQA Diamond **180/198（90.9%）**，高于基线 87.4%。这是该 job 的结果，不是整条工作流的状态。 |
| 修复后，A3 16 卡 / B060 | [Ascend 复跑：录图通过，评测超时](https://github.com/Ascend/sglang/actions/runs/46838873228/job/143325361169) | 单 128 档成功录图并进入评测，未再报 `EZ0015`；5400 秒时测试超时，不能记为精度通过。 |

[原始提单](https://github.com/EdwardXuy/log-doc/blob/main/sglang-prefill-graph-dts-2026-11-28/dts提单-1-a3-dsv4-qli-metadata-2048.txt) · [算子接口及引入提交详解](cann92_kernel_metadata_abi_divergence.md)
