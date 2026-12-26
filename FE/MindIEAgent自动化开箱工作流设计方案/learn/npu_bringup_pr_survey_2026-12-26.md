# SGLang Ascend 新模型首批支持与后续调优 PR 调研

2026-12-26 · [返回工作流总览](../README.md) · [当前调优流程](../design/mindie_bringup_workflow_design.md#33-s4-常用性能特性适配)

**首批最常改的是模型实际走的计算路径、状态缓存和权重解释。** 具备草稿模型或预测头的新架构，常在同一批提交里处理 Decode 图和投机验证。首批能推理、特性代码已合入、目标负载有收益是三个不同的结论。

## 样本与判定方法

本次定向抽查 [sgl-project/sglang](https://github.com/sgl-project/sglang) 已合入 `main` 的 60 个 PR。通过 GitHub 搜索 NPU、Ascend、模型名，再由本地合入历史反查未按同一格式命名的提交。核对 GitHub `merged_at`、`merge_commit_sha` 和合入时的改动文件。对首批样本和关键案例进一步比对正文、生产代码、测试及结果说明。日期按 UTC。

- 选取 13 个模型或版本较早的、明确面向 Ascend 文本推理的代表性适配 PR。这里的“首批”指可定位的 NPU 主适配工作。模型可能已能复用通用后端，或先在其他分支运行。无法据此认定全社区第一次运行或模型发布当天的支持范围。
- 另 47 个 PR 用于核对后续补齐、特定平台或精度、专项适配、回归修复和性能对照。避免把同一模型不同平台的支持重复计入首批。例如 [#57060](https://github.com/sgl-project/sglang/pull/57060) 标题像 GLM-5.3-Flash 首发，实际重点在混合缓存分层、预取与传输。
- 只分析文本路径。未独立复跑 NPU 实验，表中的数字来自 PR 作者。无正文数值的截图、模板勾选、只有启动参数和仅在其他提交验证的结果均不补记为当前合入版本的实测通过。样本有意覆盖复杂架构，不估计全仓支持率。

## 13 个首批样本

“改”表示合入代码中可定位的图捕获、回放适配，或明确投机方案的草稿、验证、状态处理。“参”表示只据启动配置可见。“接口”表示有相关入口或容量处理，尚不足以归为该项的具体实现。“—”表示本次没找到足够证据。所有记号都不代表端到端收益。

| 合入日期 | 模型与主 PR | 首批文本路径的主要改动 | 图 | 投机 | 后续证据与边界 |
| --- | --- | --- | --- | --- | --- |
| 2025-09-12 | [Qwen3-Next #10379](https://github.com/sgl-project/sglang/pull/10379) | 混合线性注意力、递归状态更新、因果卷积及设备适配 | — | — | [#16164](https://github.com/sgl-project/sglang/pull/16164) 再修 TP+EP 与 W8A8 权重前缀 |
| 2026-01-18 | [GPT-OSS #14197](https://github.com/sgl-project/sglang/pull/14197) | 滑窗、Attention Sink、SwiGLU 数值语义 | — | — | BF16 120B 的 GSM8K 256 题为 84.4%，未给性能对照 |
| 02-12 | [Qwen3.5 #18544](https://github.com/sgl-project/sglang/pull/18544) | 加载前缀、ModelSlim 映射、内核导入和专家配置 | 参 | — | [MTP #20918](https://github.com/sgl-project/sglang/pull/20918)、[前缀复用 #23891](https://github.com/sgl-project/sglang/pull/23891)、[分块 #25839](https://github.com/sgl-project/sglang/pull/25839) 分别合入 |
| 02-26 | [Kimi K2.5 #19331](https://github.com/sgl-project/sglang/pull/19331) | compressed-tensors 与 DeepEP MoE 的量化映射、专家配置 | 参 | — | 同一命令里分块大小出现两次，需查实际解析值 |
| 04-02 | [GLM-4.7-Flash #21408](https://github.com/sgl-project/sglang/pull/21408) | Prefix、Chunked Prefill、Decode 图下头数补齐与 RoPE 形状 | 改 | — | [#28516](https://github.com/sgl-project/sglang/pull/28516) 对 MTP 补齐同类头数约束。随后 [#29829](https://github.com/sgl-project/sglang/pull/29829) 修复关闭图时 DeepEP + MTP 的批量不一致 |
| 06-18 | [DeepSeek-V4 #25144](https://github.com/sgl-project/sglang/pull/25144) | 稀疏注意力、压缩与滑窗缓存、分配器、图缓冲、W8A8 | 改 | 接口 | 启动样例关闭 Radix、分块和 Overlap。[#28980](https://github.com/sgl-project/sglang/pull/28980) 再补 V4 Flash 的 MTP 状态和回放 |
| 08-12 | [Kimi K3 #33465](https://github.com/sgl-project/sglang/pull/33465) | 混合注意力、递归状态提交、量化 MoE、DeepEP、DSpark 图路径 | 改 | 改 | 报告注明性能测自拆分前版本。[#38125](https://github.com/sgl-project/sglang/pull/38125) 后续开启精度用例的 L1 前缀缓存 |
| 08-13 | [MiniMax M3 #32941](https://github.com/sgl-project/sglang/pull/32941) | 稀疏注意力、W8A8 加载、EAGLE3 验证和按草稿长度分配图缓冲 | 改 | 改 | 标题明确为第一部分。正文将完整 FuseEP 标为进行中，模型与 M3.1 的具体量化版本有区别 |
| 11-10 | [LongCat 2.0 #47917](https://github.com/sgl-project/sglang/pull/47917) | INT8 加载、稀疏索引、n-gram 历史、NEXTN/MTP 与流同步 | 接口 | 改 | 该路径限 `topk=1`，索引 KV 用 BF16。给出单层验证时间，整模收益未知 |
| 11-17 | [Qwen3.8-Flash-Next #37570](https://github.com/sgl-project/sglang/pull/37570) | 块稀疏注意力、KV 零拷贝视图、回放元数据、NEXTN/MTP | 改 | 改 | TP8 BF16 有短请求和长输入分块测试，保留四轮绝对性能及异常首轮 |
| 11-17 | [GLM-5.3-Flash #43305](https://github.com/sgl-project/sglang/pull/43305) | 混合 DSA/KDA、图元数据、压缩索引页、ModelSlim 别名与 NEXTN 草稿 | 改 | 改 | 报告给出精度，速度栏为空。[#51787](https://github.com/sgl-project/sglang/pull/51787) 修草稿索引页步长，[#52774](https://github.com/sgl-project/sglang/pull/52774) 再适配 C8 KV |
| 11-20 | [DeepSeek-V4.1 A5 #47660](https://github.com/sgl-project/sglang/pull/47660) | 新 KV 与索引布局、Decode 图、DSpark 静态验证、配套算子 | 改 | 改 | [A3 W8A8 #50205](https://github.com/sgl-project/sglang/pull/50205)、[紧凑验证 #52849](https://github.com/sgl-project/sglang/pull/52849)、[Prefill 图 #52427](https://github.com/sgl-project/sglang/pull/52427) 分批补齐 |
| 11-20 | [Kimi K3.1 #48420](https://github.com/sgl-project/sglang/pull/48420) | 混合注意力的 NPU DSA 索引池、混合精度投影拆分 | 参 | — | TP8×PP3 下 GSM8K 200 题 99%，尚无专门吞吐基准。[#52518](https://github.com/sgl-project/sglang/pull/52518) 再补 DFlash |

### 可以直接从样本复核的观察

- **11/13** 直接改了注意力算子、索引或状态缓存执行路径。Qwen3.5 和 Kimi K2.5 的主要改动集中在已有实现的接入、量化和配置，未把导入条件算成计算路径开发。
- **9/13** 涉及量化权重映射、量化投影、分派或布局。包括 Qwen3.5、Kimi K2.5、DeepSeek-V4、Kimi K3、MiniMax M3、LongCat 2.0、GLM-5.3、DeepSeek-V4.1、Kimi K3.1。不能据此认定其他精度也通过。
- **7/13** 有明确图路径改动，另有 **3/13** 只看到图档位配置。**6/13** 有具体投机方案适配，集中于 8 月以来选取的 7 个样本。该组以大型新架构为主。投机适配可先做设计准备，等基础服务稳定再单独验证。
- **5/13** 的正文示例明确关闭 Radix，分别为 Qwen3.5、Kimi K2.5、DeepSeek-V4、Kimi K3、Qwen3.8-Flash-Next。示例关掉缓存无法证明后端不支持缓存，更不能推导纯 D 已验证。
- **0/13** 在首批样本中给出动态 EPLB 开关收益对照。Qwen3.5、Kimi K2.5 提供专家布局信息，与实际统计负载、迁移权重和验证收益有区别。

## 最值得复用的工程经验

### S1–S3 先核实模型特有的语义和状态

1. **按投影确认精度，再决定哪些权重能合并。** [Kimi K3.1 合入代码](https://github.com/sgl-project/sglang/blob/28e576357488645398401d3badf44a24fc661cdf/python/sglang/srt/models/kimi_k3.py#L243) 中，某些权重的 Q/K/V 量化而 gate 保留浮点，只能合前三项。还要对照 [MiMo-V2.5 #29131](https://github.com/sgl-project/sglang/pull/29131) 的量化前缀回退、[Qwen3.5 Dense #32745](https://github.com/sgl-project/sglang/pull/32745) 的归一化与尺度布局、[MiniMax #58326](https://github.com/sgl-project/sglang/pull/58326) 的激活缩放与偏移。能加载但精度不对时，优先定位最早发生差异的算子输入和输出。
2. **用同一条输入验证状态如何延续。** 对有状态模型比较整段 Prefill、跨块 Prefill、命中前缀后续写及逐 token 重放。检查页边界前后、实际有效长度、索引槽和递归状态。[Qwen 分块修复](https://github.com/sgl-project/sglang/blob/190488e9a84ba34661618aab5668239e2ce22f0e/python/sglang/srt/hardware_backend/npu/attention/ascend_gdn_backend.py#L353) 涉及状态布局。GLM 的 512 token 页按 4 倍压缩后只有 128 行索引，误用原页长会越界。这些一致性检查归入 G3，独立数值参考仍由 G2 负责。
3. **验证实际安装包与特性约束。** 查看所用 wheel 是否包含配套算子、接口是否改名，并以同版本代码检查启用条件。例如 [V4.1 首批校验函数](https://github.com/sgl-project/sglang/blob/843d27c9e297e0b921213889a78d6ec91abf41d1/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2675-L2702) 对无投机直接返回，开启投机时才限制方案和验证布局。这一处检查无法证明关闭投机就能跑完整服务。后来的紧凑验证还需要相应算子包。

### S4 优先覆盖高风险的特性组合

| 触发条件 | 最小对照与检查 | 可查案例 |
| --- | --- | --- |
| 模型具备草稿或预测头 | 先跑非投机路径。对可用组合比较图开关与投机开关，观察 target verify、draft decode、draft extend 的真实回放。加入未满批、空闲 rank、部分接受、拒绝和跨页，检查接受后的历史状态 | [MiMo MTP #25455](https://github.com/sgl-project/sglang/pull/25455)、[配套手测 #28223](https://github.com/sgl-project/sglang/pull/28223)、[DFlash #37565](https://github.com/sgl-project/sglang/pull/37565)、[Kimi 空闲 rank #52518](https://github.com/sgl-project/sglang/pull/52518) |
| 长输入或 KV 容量受限 | 分开评价 Prefill CP 和 Decode CP。前者检查跨 rank 的因果边界与空查询，后者检查 KV 和索引分片、全局 Top-K、通信开销和接受长度 | [DeepSeek #39427](https://github.com/sgl-project/sglang/pull/39427)、[Kimi #52066](https://github.com/sgl-project/sglang/pull/52066)、[Kimi 分层预取 #53323](https://github.com/sgl-project/sglang/pull/53323) |
| MoE 有共享专家或负载失衡 | 分别测共享专家并行与共享专家融合，核对路由权重、流汇合、图回放。动态负载均衡要检查迁移后权重、物理布局、图地址及回退 | [A5 适配 #39589](https://github.com/sgl-project/sglang/pull/39589)、[共享融合 #49341](https://github.com/sgl-project/sglang/pull/49341)、[捕获修复 #53214](https://github.com/sgl-project/sglang/pull/53214)、[量化专家迁移 #51129](https://github.com/sgl-project/sglang/pull/51129) |
| 切换架构、量化或算子后端 | 复测基础与优化两条路径。按实际权重分支选择实现。保留上一条通过的配置，避免把某种精度或芯片上的通过外推至另一种 | [GLM A5 #38250](https://github.com/sgl-project/sglang/pull/38250)、[LongCat A5 #58684](https://github.com/sgl-project/sglang/pull/58684)、[GLM 参数回退 #31388](https://github.com/sgl-project/sglang/pull/31388) |

### S5 先看能否少做计算和搬运

- **减少重复工作。** 检查可否在加载时折叠常量、预排布局、复用已计算索引或只给实际使用的层分配缓存。[MiMo #40890](https://github.com/sgl-project/sglang/pull/40890) 将固定缩放折入输出投影，同时检查存储未缩放 V 后的全部消费者。[GLM #44436](https://github.com/sgl-project/sglang/pull/44436) 仅给重新计算 Top-K 的层分配索引槽，KV 容量从 55.5K 增至 63.5K token。容量增幅不能直接换算成吞吐增幅。
- **按阶段和形状选择实现。** [Qwen #52107](https://github.com/sgl-project/sglang/pull/52107) 直接传块 ID，避免逐 token 展开，短历史无需筛选时跳过排序，按前缀与页表形状选择 Attention 后端。早期版本在 A3、TP16/EP16、Attention DP2、8192/128、C32 下平均整批耗时从 32.80 s 降至 10.36 s。该对照包含多项改动，不能单独归功于某个算子。
- **用已有融合实现时先比语义。** 关注 [Qwen 的拆分、归一化和 RoPE #23925](https://github.com/sgl-project/sglang/pull/23925)、[GLM 的拆分与归一化 #29509](https://github.com/sgl-project/sglang/pull/29509)、[Kimi 投影预处理 #47373](https://github.com/sgl-project/sglang/pull/47373)、[裁剪激活与 INT8 量化 #53474](https://github.com/sgl-project/sglang/pull/53474)。重点核对舍入、裁剪顺序、量化尺度及 padding 行。只在现有实现无法覆盖且有热点证据时考虑自研。
- **定位等待发生在哪里。** [#35676](https://github.com/sgl-project/sglang/pull/35676) 将部分元数据生成移至 Host，[#46483](https://github.com/sgl-project/sglang/pull/46483) 则减少 Host 序列长度镜像。优化方向取决于数据由谁产生、下一步由谁消费、是否引入同步以及设备是否因此空等。

## 性能案例与误读风险

| PR | 原始场景和观察 | 对本工作流的启发 |
| --- | --- | --- |
| [MiMo #25455](https://github.com/sgl-project/sglang/pull/25455) | 3500/1500、C64、64 条。相同图模式加 MTP，输出 1249.33 → 1743.84 tok/s，平均 TPOT 45.87 → 28.36 ms | 保持图配置一致再测投机。此处是混合流量和均值 |
| [GLM #51185](https://github.com/sgl-project/sglang/pull/51185) | 950DT、65536/1、C8、128 条。开启 Prefill CP 后输入吞吐 +11.44%，TTFT p95 32.05 → 28.59 s | 纯 P 方向可复用。16K 仍需重新测试通信成本 |
| [DeepSeek #46805](https://github.com/sgl-project/sglang/pull/46805) | 16K/1K、256 条、无限速。消除动态布尔索引和读回导致的调度等待。作者分别报告投机路径吞吐 +15.4%、非投机路径 +9.7% | 两个不同对照，不能相加。优先看设备空闲前的 CPU 同步，不能据此宣称纯 D 通过 |
| [DeepSeek #54913](https://github.com/sgl-project/sglang/pull/54913) | 950DT、8 条、6/128。Host 验证准备 6.047 → 1.514 ms，关闭采集后的 TPOT 中位数 3.861 → 3.864 ms | 大部分准备工作已被计算覆盖。单 rank 的局部改善需用全体 rank 和服务指标复核 |
| [EPLB #47574](https://github.com/sgl-project/sglang/pull/47574) | PD 分离、16388/12288、C256。单组 AISBench 稳态输出 +4.72%，P99 TTFT 45.96 → 53.05 s，P99 TPOT 22.88 → 23.96 ms | 专家均衡要计入迁移成本和尾延迟。后续 [迁移实现对照 #49701](https://github.com/sgl-project/sglang/pull/49701) 迁移更快，同次比较全程输出吞吐低 2.23% |
| [Kimi #51689](https://github.com/sgl-project/sglang/pull/51689) | 64K 模拟 Decode，DCP 1 → 2 后容量 +42.30%，同并发 22 吞吐 −18.16%，按各自最大并发 22 与 32 比较则 +17.61%。另一组整模 C4，平均 TPOT 26.09 → 33.95 ms | 分开报告容量、同并发性能、各自最佳工作点。模拟缺少真实提示 KV，不作整模判据 |
| [DeepSeek #53057](https://github.com/sgl-project/sglang/pull/53057) | 16K/1K、C8、零命中。跨节点及镜像的历史输出吞吐对比 +44.8%。新配置平均 TPOT 19.86 ms，p95 为 25.53 ms | 无法据此单独归因于融合算子。测试缓存不满足纯 D，分位也没有达标 |

## 对现有工作流的建议

保留当前 S4 七项和 S5 六步。优先把三个问题放进已有检查点，无需增加阶段或要求所有模型跑全量排列组合。

1. **S1/S2** 能否从最接近的首批适配 PR 及其后续修复，定位一项易错的模型语义、所需算子版本和最小复现输入？把它记入已有的模型契约和算子目录。
2. **S3/S4** 同一条提示分块、命中前缀、接受部分草稿后，其状态是否与逐 token 重放一致？只对实际涉及的组合测一次边界。真实 100% 缓存仍按每条请求检查。
3. **S5** 收益来自少做计算、少搬数据、减少等待，还是仅仅能承载更多请求？先用同一配置和并发做对照，再单独摸高。原始数据、失败轮次和生效版本一起保留。

上述案例只用于选实验。当前验收仍以相同输入、设备、精度和负载的官方 AISBench 全程结果为准。纯 P 为 16384/1、缓存 0、TTFT p95 < 6 s。纯 D 为 16384/1024、逐条缓存 16384、TPOT p95 < 20 ms。两者独立测量，质量与回退证据按[工作流验收规则](../design/mindie_bringup_workflow_design.md#35-延迟约束下的吞吐择优)核实。
