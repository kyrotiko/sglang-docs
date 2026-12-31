# SGLang Ascend 新模型全自动开箱工作流

**[Codex 快速上手](USAGE.md)**：下载分支，在 SGLang 仓库根目录启动 Agent，发送提示词。

**[本地过程看板](design/bringup-dashboard.md)** 按需开启，在浏览器跟踪当前阶段、逐轮查看改动、回放预填充与解码的性能变化。

**[Runner 远端执行器](design/runner.md)** 只在已绑定的远端容器中运行命令或脚本，原样返回输出与退出码。支持[后台作业及文件传输](design/runner.md#2-接口)和[断线接续](design/runner.md#3-执行与故障边界)。业务判断由 Agent 负责。

**[中文评审版](design/v9.0.0-zh-CN/README.md)**：从[七项修订](design/v9.0.0-zh-CN/README.md#本轮评审重点)或[主工作流](design/v9.0.0-zh-CN/SKILL.md)开始。按 EvalScope 原生结果判定，达到 80% 即通过；[试验回执](design/trial-records.md)自动更新状态和看板的部分仍在离线验证。

一次 `npu-model-bringup` 任务覆盖环境准备、模型识别、文本服务适配、基线测量、基础性能诊断、特性与算子优化及复测交付。

**[PM 按整模目标推进](design/mindie_bringup_workflow_design.md#31-阶段划分)。** 前期先把模型跑通并建立可信基线。S3.5 从 P/D 轨迹看全局，修正基础路径异常。S4 开发和验证特性，选定能共同工作的配置。S5 再按这套配置的实际形状和关键路径排序，深入优化算子和 Host。

**每项调优先说清预期收益。** 未达预期时，在切换配置前[对照轨迹查因](design/mindie_bringup_workflow_design.md#特性收益未达预期时如何处理)。当前特性缺失、未生效或实现有缺陷，立即适配、修复并复测。已证实的独立性能限制留作 S5 复核线索。回滚后仍缺原因或复测证据的项目保持未决。

**纯 P 和纯 D 独立调优、独立交付。** 两边均以约 16K 输入起测，各自选择启动参数、压测参数和最佳并发。纯 P 输出 1 token，在 平均 TTFT < 6 秒下最大化输入吞吐。纯 D 预热后复用大部分前缀，输出 1,024 token，在 平均 TPOT < 20 毫秒下最大化输出吞吐。并发 32、64 条请求只是起点。分别保留各自的 `serve` 与 `bench` 脚本、实测命中率和成绩，允许 P 少量命中、D 少量补算。

**调优策略正在评审。** [已发布流程](design/mindie_bringup_workflow_design.md#33-s4-常用性能特性适配)按既定顺序验证适用特性。[中文评审稿](design/v9.0.0-zh-CN/SKILL.md#s4-特性开发)保留阶段顺序，建议 S4 由 PM 根据 P、D 各自的瓶颈和依赖安排试验，S5 根据整模收益决定继续深入、转向或结束优化。

## 当前状态

**S3 看能否正常回答，S6 才测准确率。** S3 复用同配置的 S2 问答，缺证据时用 `curl` 问一个简单问题，不跑题集。G1、G3、G4 通过即可调优，G2 保留 `pending`。S6 停服前用 E0 准备的 EvalScope 和 `assets/eval/eval_gpqa.sh` 对每条不同的最终推理路径运行 GPQA-Diamond 全量 198 题，并发 16，输出预算由脚本配置，默认准确率 ≥80% 即通过。详见[判定与复测](design/mindie_bringup_workflow_design.md#32-正确性门-g1g4)。即使温度为零，输出不完全一致也不代表答错。低分或有实际故障证据时，才按需做[首个分歧定位](design/npu-model-bringup-skill-design.md#按需分支定位第一个数值分歧)。

**[让准备工作与实测并行](design/npu-model-bringup-skill-design.md#33-并发与设备使用)**。E0 完成后，PM 采集一次，三路分析先交付启动结论。服务负责人同步准备脚本，获准进入 S2 后加载整模，在加载期间准备后续验收。同配置复用服务，正式 P、D 分开测量，当场检查编译和采集记录，只补测无效阶段。设备仍按逻辑 ID 加锁，整模默认使用全部授权设备。

[工作流版本记录](VERSIONS.md) 关联 skill 提交、配套文档快照与验证范围。

- 架构总览、总体设计、skill 契约和首次实机穿刺计划已落盘。
- Skill 位于 `sglang/.agents/skills/npu-model-bringup/`。E0 一个 Python 入口调度七个步骤（六个 Shell 任务和准确率环境准备）；E0 仍自动安装并核验 MindIE-Agent，后续仅调用它的知识库检索与精读。主机检查、文件传输和远端执行使用严格 SSH 与原生 Docker。用户数据只读挂载指定模型目录。仅安装或无计算授权时用 `static-only`。
- **[产物保存在运行 Codex 的协调端](design/mindie_bringup_workflow_design.md#4-工作区与产物契约)**。PM 和 Worker 共用本轮私有目录，状态、报告、补丁和脚本都在这里。目标容器只接收执行所需的内容。实测结果回传，超大轨迹在本地留有可核验的索引。
- **版本边界** 从 v5.0.0 起增加 S3.5，保留 S1～S6 的原编号。历史试验按当时的步骤、目标和工具记录，不能据此认定新流程已通过。
- 首次实机穿刺：A3 目标机 + 授权容器，试点模型 **MiniMax-M3.1-Flash-W4A8**；具体机器地址、代理、容器名与路径属于实例环境参数，只记录在 [validation/pilot_a3_minimax_m3_1_w4a8.md](validation/pilot_a3_minimax_m3_1_w4a8.md)，通用设计与 skill 不包含任何个人机器信息，目标是可在全新机器上按 E0 从零跑通。
- **基础文本 bring-up 已实测跑通（2026-12-24）**：在 A3 2.4 + `cann9.2.0-a3-B091` + 全新隔离容器/Codex 会话上按当时的流程完成了从环境准备到 S3 基础文本服务的 smoke。G1 通过（8 rank 真实加载）、G3/G4 基础范围通过，G2 按独立参考缺失记为 `unverifiable`；TP8 最小服务成功响应 `1+1=2`，验证后服务已清理。**该次历史容器当时仅映射 8 张卡。当前工作流默认使用全部授权逻辑设备，不再硬编码 TP8 或卡数。** 当前 SGLang 只做文本路径，多模态/视觉塔不作为验收范围。完整结果、4 个最小补丁和遗留 gap 见 [validation/basic_bringup_result_2026-12-24.md](validation/basic_bringup_result_2026-12-24.md)。
- **知识检索审计**：已回查 run8/run9/run12 均实际查询 MindIE KB + 克隆知识库/算子仓，并把检索不到的知识缺口整理给知识工程同事，见 [validation/knowledge_retrieval_gaps_2026-12-24.md](validation/knowledge_retrieval_gaps_2026-12-24.md)；skill 已要求每次运行产出 `KNOWLEDGE_LOG.md` 记录查询、命中/未命中与 `knowledge_gap`。

## 目录

```text
USAGE.md           仓库根目录启动方法和 Codex 提示词
design/            总体设计与 skill 契约
learn/             上游模型开箱与调优经验
validation/        实机穿刺、验收计划与报告
architecture.html  一页架构图（可交互，悬停查看模块详情）
```

## 文档索引

| 文档 | 内容 |
| --- | --- |
| [architecture.html](architecture.html) | 四层架构（L0 编排 / L1 能力模块 / L2 原生工具与知识库 / L3 目标环境）与知识库双源、闭环阶段一页图 |
| [MiniMax 性能平台期复盘](validation/minimax_performance_plateau_2026-12-30.md) | run40 的 26 个正式测量点、图回放与融合收益、回切对照、延迟差距和 S5 退出依据 |
| [v9.0.0 验证与验收方法](validation/profiling_validation_v9.md) | 离线验证范围、P/D 独立择优、性能诊断与算子优化的实机验收检查 |
| [learn/npu_bringup_pr_survey_2026-12-26.md](learn/npu_bringup_pr_survey_2026-12-26.md) | 13 个首批样本与 47 个相关 PR。如何将上游修复转成边界测试，见 [S1 检索与交接](design/npu-model-bringup-skill-design.md#s1-contract静态模型契约与参考资料) |
| [design/mindie_bringup_workflow_design.md](design/mindie_bringup_workflow_design.md) | 总体设计：阶段与 G1–G4、特性适配、融合算子与 profiling、延迟约束下的吞吐选择、权限与恢复 |
| [design/npu-model-bringup-skill-design.md](design/npu-model-bringup-skill-design.md) | `npu-model-bringup` skill 契约：触发方式、输入输出、PM/worker 协议、阶段执行手册、证据与防作弊规则 |
| [validation/e0_bootstrap_2026-12-26.md](validation/e0_bootstrap_2026-12-26.md) | E0 脚本与启动、AISBench 模板：A3/A5 冷启动对照、HAL 误加载、离线复验、会话开销和纯 P / 纯 D 干跑 |
| [validation/s1_contract_2026-12-26.md](validation/s1_contract_2026-12-26.md) | S1 自动采集：历史清单回放、A3/A5 量化模型与 BF16 对照，索引重复键、兼容模板、未完成项与输出量 |
| [validation/run20_progress_2026-12-26.md](validation/run20_progress_2026-12-26.md) | run20 上下文压缩后重复阅读的复盘、检测器离线回放、G6 与 V10 的 AISBench 纯 P 对照及纯 D 卡点 |
| [validation/pilot_a3_minimax_m3_1_w4a8.md](validation/pilot_a3_minimax_m3_1_w4a8.md) | 首次 A3 实机穿刺计划：前置条件、命令、阶段验收与记录格式（含遗留问题 L1–L3） |
| [validation/basic_bringup_result_2026-12-24.md](validation/basic_bringup_result_2026-12-24.md) | 2026-12-24 基础文本 bring-up 实测结果：E0–S3 门禁、4 个最小补丁、最小服务与基本请求、遗留 gap |
| [validation/knowledge_retrieval_gaps_2026-12-24.md](validation/knowledge_retrieval_gaps_2026-12-24.md) | 知识库检索行为审计与知识缺口（KG-01～KG-09，给知识工程同事改进用） |
| [validation/mindie_agent_issues_2026-12-22.md](validation/mindie_agent_issues_2026-12-22.md) | Codex 隔离调试中遇到的 MindIE-Agent 报错/异常清单（反馈开发者用，MA-01～MA-26） |
| [validation/overall_test_report_2026-12-25.md](validation/overall_test_report_2026-12-25.md) | 历史试验报告（2026-12-25）：此前方案、实测结果、未完成项与阻塞点 |
| [validation/mindie_swarm_test_report_2026-12-25.md](validation/mindie_swarm_test_report_2026-12-25.md) | `/mindie-swarm` 专项试验报告：官方模板提示词、16 卡 C32 基线/优化/profile/ABBA/质量结果、产出物、观察问题与当前阻塞点 |
| [validation/tuning_rounds_summary_2026-12-25.md](validation/tuning_rounds_summary_2026-12-25.md) | 2026-12-24 晚—2026-12-25 S5 调优轮次汇总：10 个配置/29 个服务窗口/4 组 ABBA，每轮改动、收益、质量结果与失败尝试 |

## 建议阅读顺序

1. [使用说明](USAGE.md) — 从完整 SGLang 仓库启动 Codex，发起开箱任务。
2. [架构总览](architecture.html) — 了解整体分层与模块分工。
3. [总体设计](design/mindie_bringup_workflow_design.md) — 查阅阶段、门禁和产物约定。
4. [执行手册](design/npu-model-bringup-skill-design.md) — 了解各阶段分工与恢复方法。

## 约定

- 设计文档放 `design/`，实机计划、验收与实测报告放 `validation/`。
- 模型启动/压测脚本按完整模型名归档到仓库根目录 [`scripts/`](../../scripts/README.md)，本目录只放方案与验证记录。
- MindIE-Agent 侧机制以 v0.2.0 源码/CLI 实测为准；上游升级后需复核命令与行为差异。
