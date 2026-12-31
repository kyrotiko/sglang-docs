# npu-model-bringup v9.0.0 中文评审版

**[从主工作流 SKILL.md 开始](SKILL.md)** · [返回方案总览](../../README.md)

**评审基线：** docs 提交 `510da7f` 是英文 Skill `90378f2f8f` 的原始中文译文，后续评审调整了章节。本轮对应[英文工作流 `656cd26a6e`](https://github.com/kyrotiko/sglang/tree/656cd26a6e9ff012588454172eaf92a77c863134/.agents/skills/npu-model-bringup)，见 [PR #63219](https://github.com/sgl-project/sglang/pull/63219)。看板仅展示本轮公开记录，不读取客户端会话。新建环境时显式配置 `mindie.client`。已完成 E0 的试验保留原配置、回执和工作流版本，不原地改写。历史结果保留原判定。

## 本轮评审重点

- **精度验收**：[按原生分数判断，达到 80% 即通过](references/gates.md#g2-gpqa-diamond-准确率)。超时和触顶不再单独否决达标结果。
- **试验与状态管理**：[Runner 设计](../runner.md)定义执行入口与断线恢复；[本地记录原型](../trial-records.md)验证回执重放和状态投影。沿用[原有记录模板](references/state-templates.md)。
- **稳定性验证**：[按需选场景，成功即继续](references/gates.md#g3-状态图与投机解码)。
- **性能优化**：[保留配置上的整模决策](references/performance-tuning.md#s5-优化并确认运行点)；[门槛附近的并发搜索](references/performance-tuning.md#分别搜索-p-和-d-的并发度)。
- **Agent 分工**：[由谁执行、独立复核与切阶段](SKILL.md#全程分工与边界)。
- **Windows**：[直接用环境入口](references/environment.md#准备)，脚本负责解释器选择和 MindIE 诊断。
- **Dashboard**：[按回执展示进展](references/dashboard.md#随试验更新)；[新旧看板的实现边界](../bringup-dashboard.md#从试验回执更新进度本轮评审)。

## 评审导航

先看总纲中的目标、执行、注意事项和完成条件。总纲把手册链接放在对应动作旁：写明「按……执行」的步骤必须遵循，故障分诊等步骤在条件触发后必须执行，只有标明「可选」的内容可以跳过。下表用于快速定位，不要求所有角色通读全部手册。

| 阶段 | 本阶段要决定什么 | 对应操作与验收章节 |
| --- | --- | --- |
| [E0 环境准备](SKILL.md#e0-环境准备) | 目标环境是否可用、是否符合授权？ | [环境准备与回执](references/environment.md) |
| [S1 模型契约](SKILL.md#s1-模型契约) | 第一版服务怎么启动？ | [检查点与知识检索](references/model-contract.md) · [算子能力](references/operator-catalog.md) |
| [S2 整模适配](SKILL.md#s2-整模适配) | 完整模型能否加载并正确回答？ | [服务启动](references/adaptation.md) · [故障分诊](references/runtime-debugging.md#故障分诊) |
| [S3 性能基线](SKILL.md#s3-性能基线) | 两侧的计时是否可信？ | [验收口径](references/gates.md) · [AISBench](references/measurement.md#aisbench) |
| [S3.5 基线诊断](SKILL.md#s35-基线诊断) | 哪些是基线异常，哪些只是热点线索？ | [原生采集与核验](references/profiling.md) · [基线诊断](references/performance-tuning.md#s35-基线诊断) |
| [S4 特性开发](SKILL.md#s4-特性开发) | 哪条执行路径值得先试？其他实现中的做法能否移植到当前模型？ | [方向选择](references/performance-tuning.md#s4-选择执行路径) · [寻找可移植方案](references/performance-tuning.md#从其他实现寻找方案) · [候选验证](references/performance-tuning.md#验证候选特性) · [特性判定](references/gates.md#特性结果) |
| [S5 深度优化](SKILL.md#s5-深度优化) | 继续改当前热点能改变整模结果吗？哪套部署值得交付？ | [整模决策](references/performance-tuning.md#s5-优化并确认运行点) · [算子开发](references/performance-tuning.md#优化实测确认的算子) · [并发搜索](references/performance-tuning.md#分别搜索-p-和-d-的并发度) |
| [S6 验收交付](SKILL.md#s6-验收交付) | 最终方案是否通过验收、能否复现？ | [EvalScope 评测](references/measurement.md#s6-评测) · [G2 判定](references/gates.md#g2-gpqa-diamond-准确率)；挂起时做[挂起定位](references/runtime-debugging.md#挂起定位)，有效低分时做[精度排查](references/precision-debugging.md) |

跨阶段：[分工与边界](SKILL.md#全程分工与边界) · [交接、恢复和调优检查](SKILL.md#跨阶段处理) · [运行时故障定位](references/runtime-debugging.md) · [目录与记录模板](references/state-templates.md)。

## 运行时故障定位速查

- 启动或加载失败：从[故障分诊](references/runtime-debugging.md#故障分诊)确认首错，区分[加载问题](references/runtime-debugging.md#启动与加载)、[进程退出与内存](references/runtime-debugging.md#内存与进程退出)和[设备异常](references/runtime-debugging.md#设备首错)。
- 无报错但不再推进：先[从请求追到等待对象](references/runtime-debugging.md#从请求追到等待对象)，再查[通信与调度](references/runtime-debugging.md#通信与调度)或[图捕获与回放](references/runtime-debugging.md#图捕获与回放)。
- 反复尝试仍不清楚原因：[选择对照](references/runtime-debugging.md#选择最有区分度的实验) · [长度边界对照示例](references/runtime-debugging.md#示例检验一个疑似长度边界) · [缩减复现](references/runtime-debugging.md#最小化失败用例) · [何时换方法](references/runtime-debugging.md#何时换方法) · [修复与回归](references/runtime-debugging.md#修复与回归)。
- 查证依据：[本地源码与知识库检索](references/runtime-debugging.md#本地查证顺序) · [外部资料与历史修复](references/runtime-debugging.md#外部资料与历史修复)。

## 全部文件对照

| 中文译文 | 英文原文（固定版本） | 内容 |
| --- | --- | --- |
| [主工作流](SKILL.md) | [SKILL.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/SKILL.md) | 全程分工、八个阶段的目标与完成条件、跨阶段处理 |
| [环境准备与恢复](references/environment.md) | [environment.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/environment.md) | E0 配置、检查、安装、验收与异常恢复 |
| [模型契约](references/model-contract.md) | [model-contract.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/model-contract.md) | S1 单次采集、本地导入、知识检索与启动决策 |
| [算子能力目录](references/operator-catalog.md) | [operator-catalog.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/operator-catalog.md) | 算子来源、适用条件和实际分发证据 |
| [适配与服务](references/adaptation.md) | [adaptation.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/adaptation.md) | S2–S3 整模启动、设备锁和服务复用 |
| [运行时故障定位](references/runtime-debugging.md) | [原 adaptation.md 第 13–34 行](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/adaptation.md#L13-L34) | 扩展原分诊流程：首错、通信与图执行、最小复现、对照验证和整模回归 |
| [正确性与性能门禁](references/gates.md) | [gates.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/gates.md) | G1–G4、有效测量和特性结案条件 |
| [测量脚本](references/measurement.md) | [measurement.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/measurement.md) | AISBench 负载、计时窗口、稳态汇总与 EvalScope 评测 |
| [原生 Profiling](references/profiling.md) | [原 performance-tuning.md 第 5–104 行](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/performance-tuning.md#L5-L104) | 采集、停采、导出核验与图回放检查 |
| [调优指南](references/performance-tuning.md) | [performance-tuning.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/performance-tuning.md) | 基线诊断、收益验证、特性开发、深度优化与并发搜索 |
| [精度排查](references/precision-debugging.md) | [precision-debugging.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/precision-debugging.md) | 触发条件、最小对照、首个分歧与修复验证 |
| [运行记录模板](references/state-templates.md) | [state-templates.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/state-templates.md) | 产物传输、共享状态、验收目标、瓶颈记录和试验元数据 |
| [可选本地看板](references/dashboard.md) | [dashboard.md（看板 PR 基线）](https://github.com/sgl-project/sglang/blob/e077604fe870e1d10d73e4bdd18488798fc5ccf2/.agents/skills/npu-model-bringup/references/dashboard.md) | 用户主动开启、进度来源、隐私与降级 |

## 阅读约定

- **PM** 负责整模决策、派工与验收；**Worker** 负责具体工作。**协调端**指运行 Agent 的环境，**目标端**指模型所在的执行环境。一次运行可以包含多次试验。
- **P/D** 分别指预填充与解码；**C32/N64** 指客户端并发 32、总请求数 64。**TTFT** 是首个 token 的等待时间，**TPOT** 是首个 token 之后平均生成每个 token 的耗时。延迟取 AISBench 正式 `total` 行的 `Average` 列。
- 性能比较中，**A** 为已验证的对照，**B** 为候选，**B′** 为修复后的候选。B′ 对 B 表示恢复了多少，B′ 对 A 表示实际净收益。
- 译文只供评审，不是可安装的第二套 Skill。章节链接在中文稿内跳转。脚本和配置使用本地 `$SKILL/assets/` 路径，GitHub 链接只供评审时对照英文原文。命令和 JSON 保留原文；Markdown 模板中的填写提示译成中文，字段名和状态值不变。文中的 `$SKILL` 始终指实际安装的英文 Skill 目录。
