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

**【代码片段，修改部分用红色字体标出】**

![修改前统一按 metadata_ints 分配；修改后按各 tensor.numel() 分配。红字标出变更行。](assets/dts01-qli-code.svg)

录图前先按正常路径生成一次各算子的 metadata。修复前用最长的数组作为所有算子的长度；修复后，每个算子只按自己输出的元素数 `tensor.numel()` 分配。这样稀疏注意力拿 2048 个元素，QLI 拿 1024 个；回放仍在原地址更新数据。[完整代码差异（#1529）](https://github.com/Ascend/sglang/pull/1529/files)

**【代码修改部分是否有注释】** 是。`dsv4_prefill_graph.py` 的分配语句前注明：CANN 9.2 稀疏注意力需要 2048 个 int32，QLI 只接受 1024 个。源码注释未写问题单号、日期或姓名；问题关联见[原始提单](https://github.com/EdwardXuy/log-doc/blob/main/sglang-prefill-graph-dts-2026-11-28/dts提单-1-a3-dsv4-qli-metadata-2048.txt)，修改人 `kyrotiko`、修改日期 2026-12-01（UTC）见 [Git 提交记录](https://github.com/kyrotiko/sglang/commit/b362376108eda8a8c0ef3c222e227c961cce9e03)。

**【性能验证结果】** 已做代码层面评估：修改的是录图时的数组分配，不增加每次回放执行的算子。未做单项性能对比；[PR 性能说明](https://github.com/sgl-project/sglang/pull/53732#issue-creation-box)是书面记录，未见单独的性能讨论纪要或项目经理审核要求。下列 GPQA 分数只验证正确性，不作为性能数据。

## 5. 开发人员测试报告

**【产品环境自验过程】** 使用 Ascend A3 单节点 16 卡、CANN 9.2、DSV4-Flash-W8A8，开启 `breakable` 预填充图，专家通信使用 `ascend_ops`、`prefill=allgather`。在包含修复的环境重启服务以重新录图；先检查日志能否越过原 QLI 报错点，再运行 GPQA Diamond 的 198 道题。B050 和 B060 分开记录。以下是既有真机 CI 的非串口日志，本次整理报告未重新执行测试。

**【产品环境自验结果及记录】**

| 场景 | CI 链接 | 核对结果 |
| --- | --- | --- |
| 修复前，A3 / B060 | [主仓原始失败 job](https://github.com/sgl-project/sglang/actions/runs/46096195872/job/140828789662) | 预热调用 QLI 时报 2048/1024，服务未就绪，无精度成绩。 |
| 修复后，A3 16 卡 / B050 | [Ascend `sr1-acc-16-npu-a3`，通过](https://github.com/Ascend/sglang/actions/runs/46608796447/job/142508413377) | 应用 B050 对应补丁，128/512 两档录图通过；GPQA Diamond **180/198（90.9%）**，高于基线 87.4%。这是该 job 的结果，不是整条工作流的状态。 |
| 修复后，A3 16 卡 / B060 | [Ascend 复跑：录图通过，评测超时](https://github.com/Ascend/sglang/actions/runs/46838873228/job/143325361169) | 单 128 档成功录图并进入评测，未再报 `EZ0015`；5400 秒时测试超时，不能记为精度通过。 |

**【是否需要向其他版本同步该问题】：是（需抄送所有 TSE）。** Ascend `release/20261215` 已合入 [#1529](https://github.com/Ascend/sglang/pull/1529)；SGLang `main` 通过 [#53732](https://github.com/sgl-project/sglang/pull/53732) 同步，核对时尚未合入。本报告未执行抄送。

[原始提单](https://github.com/EdwardXuy/log-doc/blob/main/sglang-prefill-graph-dts-2026-11-28/dts提单-1-a3-dsv4-qli-metadata-2048.txt) · [算子接口及引入提交详解](cann92_kernel_metadata_abi_divergence.md)
