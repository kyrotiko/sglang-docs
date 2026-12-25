# 基于 MindIE-Agent 的 SGLang 新模型全自动开箱工作流

本目录汇总 **SGLang × Ascend NPU 新模型全自动开箱工作流** 的设计：用一次 `/npu-model-bringup` 触发，自动完成「预检 → 模型契约 → 模型适配 → G1–G4 正确性门 → 性能上限评估与目标锁定 → 性能收敛 → 交付与知识回流」闭环，停止门锚定 **≥ 0.8× 校准后的性能上限**。

- **MindIE-Agent**：提供引擎无关的确定性原语（环境/权重预检、知识库、因果仿真、profiling、故障诊断、实验台账、远端文件/命令与无守护进程租约队列），统一 `--json` 契约。
- **自建薄层**：提供 SGLang 领域判据、门禁、serving harness、启动脚本规范、知识层与 L0 编排状态机。
- **Agent / worker**：承担模型适配、kernel 重写、瓶颈定位与调优等非确定性工作；每个结论都要有落盘证据。性能上限评估与收敛阶段（S4 CEILING → S5 CONVERGE）优先复用 MindIE-Agent 的标定、仿真与 `mindie-swarm` 执行引擎（先锁定 `PERF_CEILING.md` / `ENDSTATE.md` 的目标基线，再显式传递 `target_ratio` 与 G1–G4 回归契约），不可用时回退到裁剪版循环。

## 当前状态

- 架构总览、总体设计、skill 契约和首次实机穿刺计划已落盘。
- 开箱 skill 实现在 `sglang` 仓 `.agents/skills/npu-model-bringup/`（当前工作区 `.claude/skills/npu-model-bringup` 已挂接，便于直接调用 `/npu-model-bringup`）；包含 **E0 环境自举**：初始化只收集必要信息（模型/权重来源、目标机器、已有容器或镜像、仓库/ref、NPU 共享/独享模式），随后自动检查/安装 MindIE-Agent 并接入当前客户端、配置/注册目标机器、按需新建隔离容器（默认只把用户指定的模型目录只读挂载，不默认挂载宿主机 `/home` 等路径，调试产物留在容器本地）、拉取并检出 SGLang 主仓、kernel 仓 `main`、CANN 知识库 `cannbot-knowledge` `master`、SGLang 知识库 `sglang-kb` `main` 与 CANN 算子库 `ops-transformer`（匹配 CANN 版本的分支，如 `9.2.0`）、核对容器/挂载/权重；之后先执行 **S1 CONTRACT**（产出 `MODEL_CONTRACT.md`、`REFERENCES.md` 与 `OPERATOR_CATALOG.md`：结构/权重与驱动契约、来源/置信度、适配差距、多源参考输出与容差计划、已有算子/内核能力与缺口），再进入 S2 适配、S3 基线与 G1–G4；通过 **S4 CEILING** 评估并锁定 `PERF_CEILING.md` / `ENDSTATE.md` 的性能上限、校准证据、`target_ratio` 与目标 SLO 后，才进入 S5 CONVERGE 优化和 S6 DELIVER 交付。
- 首次实机穿刺：A3 目标机 + 授权容器，试点模型 **MiniMax-M3.1-Flash-W4A8**；具体机器地址、代理、容器名与路径属于实例环境参数，只记录在 [validation/pilot_a3_minimax_m3_1_w4a8.md](validation/pilot_a3_minimax_m3_1_w4a8.md)，通用设计与 skill 不包含任何个人机器信息，目标是可在全新机器上按 E0 从零跑通。
- **基础文本 bring-up 已实测跑通（2026-12-24）**：在 A3 2.4 + `cann9.2.0-a3-B091` + 全新隔离容器/Codex 会话上完成 E0 → S0 → S1 → S2(G1) → S3 基础文本服务 smoke。G1 通过（8 rank 真实加载）、G3/G4 基础范围通过，G2 按独立参考缺失记为 `unverifiable`；TP8 最小服务成功响应 `1+1=2`，验证后服务已清理。**该次历史容器当时仅映射 8 张卡；后续工作流已改为默认使用目标机全部可用 NPU 卡，不再硬编码 TP8/卡数。** 当前 SGLang 只做文本路径，多模态/视觉塔不作为验收范围。完整结果、4 个最小补丁和遗留 gap 见 [validation/basic_bringup_result_2026-12-24.md](validation/basic_bringup_result_2026-12-24.md)。
- **知识检索审计**：已回查 run8/run9/run12 均实际查询 MindIE KB + 克隆知识库/算子仓，并把检索不到的知识缺口整理给知识工程同事，见 [validation/knowledge_retrieval_gaps_2026-12-24.md](validation/knowledge_retrieval_gaps_2026-12-24.md)；skill 已要求每次运行产出 `KNOWLEDGE_LOG.md` 记录查询、命中/未命中与 `knowledge_gap`。

## 目录

```text
design/            总体设计与 skill 契约
validation/        实机穿刺、验收计划与报告
architecture.html  一页架构图（可交互，悬停查看模块详情）
```

## 文档索引

| 文档 | 内容 |
| --- | --- |
| [architecture.html](architecture.html) | 四层架构（L0 编排 / L1 能力模块 / L2 MindIE 底座 / L3 目标环境）与知识库双源、闭环阶段一页图 |
| [design/mindie_bringup_workflow_design.md](design/mindie_bringup_workflow_design.md) | 总体设计：角色边界、状态机、G1–G4、性能上限评估（S4 CEILING）与目标锁定、性能收敛与停止门、工作区契约、知识回流、安全纪律、失败恢复 |
| [design/npu-model-bringup-skill-design.md](design/npu-model-bringup-skill-design.md) | `npu-model-bringup` skill 契约：触发方式、输入输出、PM/worker 协议、阶段执行手册、证据与防作弊规则 |
| [validation/pilot_a3_minimax_m3_1_w4a8.md](validation/pilot_a3_minimax_m3_1_w4a8.md) | 首次 A3 实机穿刺计划：前置条件、命令、阶段验收与记录格式（含遗留问题 L1–L3） |
| [validation/basic_bringup_result_2026-12-24.md](validation/basic_bringup_result_2026-12-24.md) | 2026-12-24 基础文本 bring-up 实测结果：E0–S3 门禁、4 个最小补丁、最小服务与基本请求、遗留 gap |
| [validation/knowledge_retrieval_gaps_2026-12-24.md](validation/knowledge_retrieval_gaps_2026-12-24.md) | 知识库检索行为审计与知识缺口（KG-01～KG-09，给知识工程同事改进用） |
| [validation/mindie_agent_issues_2026-12-22.md](validation/mindie_agent_issues_2026-12-22.md) | Codex 隔离调试中遇到的 MindIE-Agent v0.2.0 报错/异常清单（反馈开发者用，MA-01～MA-22） |
| [validation/overall_test_report_2026-12-25.md](validation/overall_test_report_2026-12-25.md) | 整体试验报告（2026-12-25）：E0–S4 基础与自动上限、S5 `/mindie-swarm` 试验条件/目标/过程/结果（当前最佳 348.16 tok/s）、未完成项、问题与阻塞点 |
| [validation/mindie_swarm_test_report_2026-12-25.md](validation/mindie_swarm_test_report_2026-12-25.md) | `/mindie-swarm` 专项试验报告：官方模板提示词、16 卡 C32 基线/优化/profile/ABBA/质量结果、产出物、观察问题与当前阻塞点 |
| [validation/tuning_rounds_summary_2026-12-25.md](validation/tuning_rounds_summary_2026-12-25.md) | 2026-12-24 晚—2026-12-25 S5 调优轮次汇总：10 个配置/29 个服务窗口/4 组 ABBA，每轮改动、收益、质量结果与失败尝试 |

## 建议阅读顺序

1. [architecture.html](architecture.html) — 先看整体分层与模块分工。
2. [design/mindie_bringup_workflow_design.md](design/mindie_bringup_workflow_design.md) — 读清状态机、门禁定义和产物契约。
3. [design/npu-model-bringup-skill-design.md](design/npu-model-bringup-skill-design.md) — 看 skill 如何把状态机执行下去。
4. [validation/pilot_a3_minimax_m3_1_w4a8.md](validation/pilot_a3_minimax_m3_1_w4a8.md) — 上机前核对条件与步骤。

## 约定

- 设计文档放 `design/`，实机计划、验收与实测报告放 `validation/`。
- 模型启动/压测脚本按完整模型名归档到仓库根目录 [`scripts/`](../../scripts/README.md)，本目录只放方案与验证记录。
- MindIE-Agent 侧机制以 v0.2.0 源码/CLI 实测为准；上游升级后需复核命令与行为差异。
