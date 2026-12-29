# npu-model-bringup v9.0.0 中文评审版

**[从主工作流 SKILL.md 开始](SKILL.md)** · [返回方案总览](../../README.md) · [英文原件与脚本](https://github.com/kyrotiko/sglang/tree/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup)

这是 Agent 实际接收的工作流指令及配套手册的简体中文译文，固定对应 `90378f2f8fe26332efb956720c77e2500133fe66`，不随分支更新。**同名中英文文件的行号一一对应。** 批注时直接写相对路径和行号即可，例如 `SKILL.md:47` 或 `references/performance-tuning.md:204`。

## 评审导航

| 想核对的问题 | 直接定位 |
| --- | --- |
| PM 在什么情况下应该立即修复，什么情况下只记录热点？ | [整模决策](SKILL.md#整模决策) · [等待与核验](SKILL.md#等待与核验) · [进度与恢复](SKILL.md#进度与恢复) |
| 每一阶段交付什么，工作在哪里停止？ | [各阶段任务](SKILL.md#各阶段任务) · [设备使用与归属](references/adaptation.md#设备使用与归属) |
| P 和 D 可以分别调整哪些参数？怎样才算搜过并发？ | [测量与达标口径](references/gates.md#调优检查s3s5) · [并发搜索与停止依据](references/performance-tuning.md#分别搜索-p-和-d-的并发度) |
| 何时补采轨迹？回滚后能否结束调查？ | [预期收益与修复](references/performance-tuning.md#预期收益与修复) · [特性结果判定](references/gates.md#特性结果) |
| 何时开始深入改算子？改完如何证明整模受益？ | [S3.5 基线诊断](references/performance-tuning.md#s35-基线诊断) · [S4 选择执行路径](references/performance-tuning.md#s4-选择执行路径) · [S5 优化与复测](references/performance-tuning.md#s5-优化并确认运行点) |
| 如何区分服务挂起、评测无效和真实低分？ | [挂起分诊](references/adaptation.md#服务或评测期间挂起) · [G2 准确率](references/gates.md#g2-gpqa-diamond-准确率) · [精度排查](references/precision-debugging.md) |

## 全部文件对照

| 中文译文 | 英文原文（固定版本） | 内容 |
| --- | --- | --- |
| [主工作流](SKILL.md) | [SKILL.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/SKILL.md) | 入口、权限、PM 与 Worker 分工、E0 至 S6 的任务和交接 |
| [环境准备与恢复](references/environment.md) | [environment.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/environment.md) | E0 配置、检查、安装、验收与异常恢复 |
| [模型契约](references/model-contract.md) | [model-contract.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/model-contract.md) | S1 单次采集、本地导入、知识检索与启动决策 |
| [算子能力目录](references/operator-catalog.md) | [operator-catalog.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/operator-catalog.md) | 算子来源、适用条件和实际分发证据 |
| [适配与服务](references/adaptation.md) | [adaptation.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/adaptation.md) | S2–S3 整模启动、设备锁、故障处理和服务复用 |
| [正确性与性能门禁](references/gates.md) | [gates.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/gates.md) | G1–G4、有效测量和特性结案条件 |
| [测量脚本](references/measurement.md) | [measurement.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/measurement.md) | AISBench 负载、计时窗口、稳态汇总与 EvalScope 评测 |
| [调优指南](references/performance-tuning.md) | [performance-tuning.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/performance-tuning.md) | 原生 Profiling、基线诊断、特性验证、深度优化与并发搜索 |
| [精度排查](references/precision-debugging.md) | [precision-debugging.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/precision-debugging.md) | 触发条件、最小对照、首个分歧与修复验证 |
| [运行记录模板](references/state-templates.md) | [state-templates.md](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/references/state-templates.md) | 产物传输、共享状态、验收目标、瓶颈记录和试验元数据 |

## 阅读约定

- **PM** 负责整模决策、派工与验收；**Worker** 负责具体工作。**协调端**指运行 Agent 的环境，**目标端**指模型所在的执行环境。一次运行可以包含多次试验。
- **P/D** 分别指预填充与解码；**C32/N64** 指客户端并发 32、总请求数 64。**TTFT** 是首个 token 的等待时间，**TPOT** 是首个 token 之后平均生成每个 token 的耗时。**p95** 表示第 95 百分位数。
- 性能比较中，**A** 为已验证的对照，**B** 为候选，**B′** 为修复后的候选。B′ 对 B 表示恢复了多少，B′ 对 A 表示实际净收益。
- 译文只供评审，不是可安装的第二套 Skill。章节链接在中文译文内跳转，脚本和配置链接指向对应提交的原文件。命令和 JSON 保留原文；Markdown 模板中的填写提示译成中文，字段名和状态值不变。文中的 `$SKILL` 始终指实际安装的英文 Skill 目录。
