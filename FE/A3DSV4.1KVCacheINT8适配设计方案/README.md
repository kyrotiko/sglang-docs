# A3 DeepSeek-V4.1 Flash 主 KV Cache INT8 适配（W4A8C8）

**需求：** 在 Ascend A3 上复用 `DeepSeek-V4.1-Flash-1017-w4a8` 权重，用 `--kv-cache-dtype int8` 将主模型的窗口与压缩缓存切换为 INT8，减少长上下文占用。默认 `auto` 仍为 BF16；查询 Q、索引 K 和 DSpark 草稿 KV 不量化。

**截至 2026-12-19：** 纯 C8 功能已实现，单机读写、图回放、128K 输入与短请求并发验证通过。全量精度对照已完成，GPQA Diamond 观察到 3.03 个百分点的下降，尚未约定验收阈值。未测正式稳态吞吐。

## 交付与实测版本

| 项目 | 版本和边界 |
| --- | --- |
| 当前交付（2026-12-21） | [个人分支 `dsv41-a3-c8-kv-cache`](https://github.com/kyrotiko/sglang/tree/dsv41-a3-c8-kv-cache) 已变基到 `3cee4aad0c`，共 3 笔提交。[查看截至 `e35bb26dd6` 的完整差异](https://github.com/kyrotiko/sglang/compare/3cee4aad0ce1522cd759dbc924cb118664e0e30b...e35bb26dd6b34e43e8f6fc3ce362c669e4040a4b)。此版本尚未重跑 A3 实机评测 |
| 首版与实测基线 | 前期分析用 `025d7e90dd`，首版从 `c6e55fd03b` 开发。下方实测及代码走读以 [C8 首版 `48cc843e34`](https://github.com/kyrotiko/sglang/commit/48cc843e34728db8ed3ceb9e7fed6f6bd888ba2d) 为基础 |
| 全量评测 | 213 用 BF16，214 用 INT8；都使用 `48cc843e34` 加相同 HCCL 预热补丁 `b58d9186…`，都开启 CPU Engram、DSpark 和思考模式 |
| 手测入口 | [serve/mix/serve_c8.sh](../../scripts/DeepSeek-V4.1-Flash-1017-w4a8/serve/mix/serve_c8.sh)，文档仓 `a8591df`，默认端口 `30000`。复现前先核对 `REPO` 指向的检出 |

> 预热修复已从功能分支移除。上游主线在引入 C8 之前也能复现 `507018`；Ascend 发布分支则已有 Engram 专用预热。不要把带补丁的组合测试当成纯 C8 分支默认启动的结果。详见[故障对照](analysis/hccl_aicpu_507018.md)。

## 验收摘要

| 项目 | 结果 | 如何解读 |
| --- | --- | --- |
| [显存](design/memory_budget.md) | 主 KV 单行 1024 → 528 B，减少 **48.44%** | 本配置每完整 token 预算减少 **44.46%**；同容量下 DP0 图捕获后可用显存增加 **2.26 GB** |
| [CPU 与设备算子](validation/a3_operator_probe_2026-12-18.md) | [601 项 CPU 回归](validation/acceptance_plan.md)通过，A3 六组数值对照通过 | 算子参考使用同一份 INT8 缓存解出的值，不代替模型精度测试 |
| [整模功能](validation/a3_e2e_result_2026-12-19.md) | 131072 token 输入检索正确，重复命中 130944 token（99.90%）；另测 160 个短请求全部完成 | 不是 160 条 128K 请求同时驻留。主模型和草稿模型均捕获 `1/2/4/8/10` 五档验证图 |
| [AIME 2026](validation/evalscope_accuracy_2026-12-19.md) | BF16 **233/240（97.08%）**，C8 **231/240（96.25%）** | 每题 8 次取平均，C8 低 **0.83 个百分点** |
| [GPQA Diamond](validation/evalscope_accuracy_2026-12-19.md) | BF16 **182/198（91.92%）**，C8 **176/198（88.89%）** | 每题 1 次，C8 低 **3.03 个百分点**；12 道题判分不同，需多轮复测 |

## 遗留项

- [ ] **A3 V4.1 Indexer K INT8 适配（单独跟进，不阻塞主 KV 交付）**。本轮 `--kv-cache-dtype int8` 只量化 SWA 和 C1/C2 主 KV，Indexer K 保持 BF16（256 B/行）。

  截至 2026-12-21，[sgl-kernel-npu PR #1045](https://github.com/sgl-project/sgl-kernel-npu/pull/1045) 已实现 A3 INT8 候选块生成与重排，尚未合入主线。后续优先复用该 PR 和[配套 SGLang 分支](https://github.com/AndyLi429/sglang/tree/codex/dsv41-a3-cann92-int8-indexer)，本轮不重复开发。接入时固定主 KV 为 C8，对比 BF16 与 INT8 索引器的 Top-K 选择、图回放、整模精度和性能。

## 先看动画：一条 KV 变小以后，怎么读回来？

[打开交互学习页](learn/dsv41-a3-c8-kv-cache-viz.html) · [单独打开 48 秒 SVG 动画](learn/dsv41-a3-c8-flow.svg) · [对照新手代码走读](design/code_walkthrough.md)

<details>
<summary>展开六幕动画：行宽对比、量化、打包、写入、两路读取与合并</summary>

![A3 C8 主缓存改造：同一行从 1024 B 变为 528 B，通过四个刻度还原数值，分路读回后统一算权重。](learn/dsv41-a3-c8-flow.svg)

</details>

用浏览器打开本地 HTML 可以暂停、拖动和改参数。试试第 4 幕：把位置从 `128` 切到 `129`，观察窗口为什么每步都写，而 C2 要等两个位置配成一对才写。图中的地址和数值是教学示例。

## 文档索引

### `analysis/` 前期分析与故障定位

| 文档 | 回答的问题 |
| --- | --- |
| [需求边界、差距和取舍](analysis/gap_analysis.md) | 为什么量化索引 K 不够？V4、DSA、A5 各有哪些做法可以复用？ |
| [改动前的代码调用链](analysis/code_map.md) | 用户参数经过哪些模块？一个 token 的窗口、压缩记录和候选位置如何产生？ |
| [Engram、HCCL 与 DSpark 的 507018](analysis/hccl_aicpu_507018.md) | 为什么 BF16 在主图失败，C8 却在草稿图失败？不开 Engram 卸载能否运行？ |

### `design/` 技术设计与开发方案

| 文档 | 回答的问题 |
| --- | --- |
| [新手代码走读：跟着位置 129 读完 C8](design/code_walkthrough.md) | 从命令行到一条注意力输出，逐行解释关键 Python 和 PyTorch 写法。含 4 个可独立运行的 CPU 实验、单测走读和自测题 |
| [主 KV 记录与注意力设计](design/c8_kv_cache.md) | 528 B 如何排布？如何量化、写入、按页读取、合并 softmax、处理 sink 和回放？ |
| [显存预算与生命周期](design/memory_budget.md) | 为什么单行节省和总预算节省不同？共享源层、草稿池、预留页怎样计价？ |
| [开发步骤与代码改动清单](design/code_change_plan.md) | 哪些文件真的发生了变化？在哪些函数做决策？如何检查交付边界？ |

### `validation/` 验收、实测报告与复现

| 文档 | 内容 |
| --- | --- |
| [验收矩阵与 CPU 回归](validation/acceptance_plan.md) | 通过条件、测试命令、明确限制、待验证场景及后续优先级 |
| [A3 单算子数值报告](validation/a3_operator_probe_2026-12-18.md) | 215 的真实量化写入、两路读取、稠密参考误差和图回放 |
| [A3 整模回归报告](validation/a3_e2e_result_2026-12-19.md) | 8K 到 128K、前缀缓存、160 个短请求、投机效率与输出差异 |
| [EvalScope 全量精度报告](validation/evalscope_accuracy_2026-12-19.md) | 876 个判分结果、差异题号、输出长度、截断、显存和原始报告位置 |
| [版本与复现指南](validation/reproduction.md) | 区分三种源码，核对镜像、脚本哈希、启动配置和评测参数 |

## 建议阅读顺序

- **第一次接触 KV Cache**：先看[窗口、压缩池与索引示例](../DeepSeekV4.1HiCacheL2独立设计方案/learn/dsv41-kv-structure-viz.html)了解各个池的分工（示例用 A5 的索引格式），再看[A3 C8 离线交互学习页](learn/dsv41-a3-c8-kv-cache-viz.html)，跟着[新手代码走读](design/code_walkthrough.md)在 CPU 上算出一条记录的地址、字节和注意力结果。
- **准备评审或移植**：对照[原有调用链](analysis/code_map.md)和[实际代码改动](design/code_change_plan.md)，重点复核[容量公式](design/memory_budget.md)及[尚未验收的组合](validation/acceptance_plan.md)。
- **准备验收**：从[全量精度报告](validation/evalscope_accuracy_2026-12-19.md)查看原始证据，按[复现指南](validation/reproduction.md)固定版本。启动异常先看[排障记录](analysis/hccl_aicpu_507018.md)。
