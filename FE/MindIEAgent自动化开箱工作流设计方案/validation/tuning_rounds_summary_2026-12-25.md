# MiniMax-M3.1-Flash-W4A8 S5 调优轮次与尝试汇总（2026-12-24 晚 — 2026-12-25）

**简体中文** · [总体设计](../design/mindie_bringup_workflow_design.md) · [整体试验报告](overall_test_report_2026-12-25.md) · [`/mindie-swarm` 专项报告](mindie_swarm_test_report_2026-12-25.md)

> 本文汇总从 2026-12-24 晚开始的高并发 S5 性能优化：每轮改了什么、收益多少、做了多少尝试、哪些被回退或未正式提升。仅记录模型/硬件平台/实验与结果，不包含具体机器标识、容器名或访问配置。

## 1. 实验口径

| 项 | 内容 |
| --- | --- |
| 模型 | MiniMax-M3.1-Flash-W4A8（基础文本路径；W4A8 混合量化、原 W8 例外层保持不变） |
| 硬件平台 | A3，16 个逻辑 NPU die；B091 软件栈（CANN 9.2.0） |
| 代码基线 | SGLang `82b32b6a4df355a954a7308411a08963a251d1b4` + 4 个基础适配补丁 |
| 工作负载 | 固定 GSM8K 构造输入 `P16384/O1024/C32`，要求强制输出、无前缀缓存复用、缓存命中 0 |
| SLO | 每请求 TTFT ≤ 6 s 且 TPOT < 10 ms（同时满足才记联合达标） |
| 质量口径 | 冻结 dev64 相对质量 + 自然 EOS/截断/重复检查；G2 无独立参考，始终 `unverifiable` |
| 保留集 | holdout 始终密封，未读取 |
| 指标说明 | 吞吐为所有完成输出 token / 测试墙钟时间；TTFT/TPOT 取逐请求 p95（另给均值时注明）；单臂结果只作诊断，不替代独立 ABBA |

## 2. 总量总览

- **主服务级不同配置/候选：10 个**
  - A_eager、F_combined_eager、G_decode_graph、I_attnDP2_graph、J_TP8_DP2_graph、J_G6_view、J_TP_AIV、I_globalTP-AIV、G6+W4 OAI、G6+index pair
- **主服务级完整 C32 服务窗口：29 个**
  - 首轮 16 卡阶段：12 个（8 个配置/单臂 + J/G6 正式 ABBA 4 臂）
  - 恢复后 16 卡阶段：17 个（G6 确认、J/G6 ABBA 4 臂、N64、OAI ON/OFF 2 臂、OAI ABBA 4 臂、pair 单臂、pair ABBA 4 臂）
- **正式平衡 ABBA：4 组**（共 16 臂）
  - 首轮 J/G6、恢复后 J/G6、恢复后 index pair、恢复后 OAI
- **N64 稳定性：1 组**（恢复后 G6，64 请求）
- **知识检索：152 条实际查询命令**，11 条未命中，整理 **11 项候选/门禁**（S5-00～S5-10）
- **另有多轮单元/内核/机制实验与负向尝试**：FIA prep、grouped FIA、OAI、index 共享、AIV 通信、GMM、preNZ、主 attention Gen3、DSpark、共享专家重叠/CMO 等

## 3. 主服务级调优轮次

### 3.1 首轮 16 卡阶段

| 轮次 | 配置 | 具体改动 | 输出 tok/s | TTFT p95 | TPOT p95 | 收益/相对变化 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| R0 | `A_eager` | 初始 eager 配置（无 graph） | 41.89 | 467.93 s | 726.33 ms | 基线 1.00× | 32/32；SLO 0/32 |
| R1 | `F_combined_eager` | 元数据/索引核组合：FIA prep 热点无锁向量化 `reduce8` 等 | 75.37 | 85.11 s | 417.74 ms | **+79.9% vs A**（1.80×） | 32/32；A/F 含首次编译 |
| R2 | `G_decode_graph` | 启用 decode NPUGraph 全图捕获/回放，修 graph/OAI/metadata 路径 | 199.84 | 84.95 s | 153.10 ms | **+165% vs F**（4.77× 基线） | 32/32 |
| R3 | `I_attnDP2_graph` | 改为全局 TP16 + attention DP2，保留 graph | 262.43 | 59.86 s | 115.66 ms | **+31.3% vs G**（6.26× 基线） | 32/32 |
| R4 | `J_TP8_DP2_graph` | 改为两个独立 TP8 副本（TP8×DP2）+ graph | 314.46 | 47.19 s | 97.03 ms | **+19.8% vs I**（7.51× 基线） | 32/32 |
| R5 | **`J_G6_view`** | prefill 改用 grouped BSND CANN FIA（`G6`、`view` 输出、`BQ=64`）+ reduce8 prep | **348.16** | **37.20 s** | **87.89 ms** | **+10.7% vs J**（8.31× 基线）；正式 ABBA +10.76% | 当前主候选；SLO 0/32 |
| R6 | `J_TP_AIV` | TP 通信域小消息 AllReduce 走 AIV | 317.43 | 47.22 s | 96.07 ms | +0.94% vs J | **不显著、未采用** |
| R7 | `I_globalTP-AIV v2` | I 拓扑开启全局 TP16 域 AIV | 265.44 | 60.14 s | 114.28 ms | +1.15% vs I | **未采用** |

补充：首轮还对 J/G6 做了正式 A-B-B-A（4 臂）并完成真实回滚：J 313.96/314.66 tok/s，G6 347.86/348.40 tok/s，顺序平衡增益约 **+10.76%**；四臂 0/32 联合达标。

### 3.2 恢复后 16 卡阶段

| 轮次 | 配置/实验 | 具体改动 | 结果 | 相对收益 | 质量/状态 |
| --- | --- | --- | --- | --- | --- |
| V0 | G6 单次确认 | 恢复 J+G6 release 配置 | 347.02 tok/s；TTFT p95 37.58 s；TPOT p95 88.23 ms | 复验 | 32/32 |
| V1 | J/G6 ABBA + 回滚 | J/G6 四臂交替重启 | J 314.32 / G6 347.86 / G6 347.83 / J 314.51 | **平衡 +10.63%**；回滚偏差 +0.0624% | 32/32/32/32 |
| V2 | G6 N64 | 同配置 64 请求稳定性 | 348.28 tok/s；TTFT p95 37.97 s；TPOT p95 88.70 ms | 稳定性诊断 | 64/64 完成；SLO 0/64；首 EOS 前复读 54/64 |
| R8 | W4 分段激活 OAI | W4 分段激活 ON/OFF 单臂 + 独立 ABBA/rollback | ON 单臂 357.34 vs OFF 346.90（+3.01%）；ABBA：ON 均值 **357.92** vs OFF **346.69** | **平衡 +3.24%**；回滚 -0.01%；重复 +0.12% | 32/32 token 一致；SLO 0/32；28/32 复读；QA parity 未过；**未正式提升** |
| R9 | 同头索引分片 v2（pair） | 同一 index 头分担评分，再用 H16 合并主核；v2 修 v1 `epoch` KeyError | 单臂 358.50 tok/s；ABBA pair 均值 **358.87** vs G6 **347.58** | **平衡 +3.25%**；回滚 +0.10%；重复 +0.08% | 32/32 token 一致；SLO 0/32；28/32 复读；QA parity 未过；**未正式提升** |

当前阶段状态：`OAI_ABBA_DONE`，下一步为 TP 域 AIV 独立 ABBA（4 臂已准备）、继续定位复读根因，以及主 attention/GMM 与组合验证。

## 4. 探索性/单元/机制尝试

这些尝试没有都进入主服务配置，但都是实际做过的实验：

| 方向 | 具体尝试 | 观察结果 | 状态 |
| --- | --- | --- | --- |
| FIA prep | 真实 profile 发现 `_fia_prep_kernel` 120 次调用约 11.927 s；改为无锁/向量化 `reduce8` | prep+FIA 局部约 10–12×；进入 F/G6 底座 | 已采用 |
| Grouped FIA | 早期 grouped FIA 尝试；最终 `G6`（grouped BSND CANN FIA, mode=view, BQ=64） | 早期 0.83–0.86× 失败；G6 服务级约 +10.7~10.8% | G6 已采用；早期失败已归档 |
| OAI 融合 | 大/小 capacity fused 对比；分段 OAI 单算子与整模 | 大 capacity fused 慢 1.587×；小 capacity native fused 采用；L20 分段 OAI 约 6.401→4.766 ms（eager）、6.431→4.697 ms（graph）；48 CPU 用例通过 | 分段 OAI 仅单臂/ABBA 诊断，复读未解，未正式提升 |
| Index 共享 | v1 shadow；v2 修复 `epoch` capture 回执；16 rank shadow/pair、144 份回执 | v1 KeyError 失败并归档；v2 全层对齐、32/32 token 一致；CPU 因果性检查 78,234 行次通过 | v2 ABBA +3.25%，质量 parity 未过，未正式提升 |
| AIV 通信 | TP8 小 AllReduce 五个 ABBA；TP 域 AIV；I 全局 TP16 AIV；TP 域 AIV ABBA 准备 | 小 AllReduce 最大时延中位 64.37→15.09 µs；J+AIV 服务 +0.94%，I+global AIV +1.15% | 整模未采用；TP 域 AIV ABBA 待跑 |
| GMM/preNZ | W8 native、W4 oracle、自研 grouped GMM、preNZ W13 | W8 native 0.125–0.18× 太慢；W4 oracle invalid；grouped GMM 257 行边界通过；preNZ W13 1.803→1.544 ms（约 1.138× 重放），但破坏/改变输入 X 状态 | 不接入服务 |
| 主 attention Gen3 | 修正 L0B K/N 块顺序，真实输入回放、冷/热缓存对照 | 冷缓存 stock 227.29 µs → 新核 111.97 µs（另一 AIV 实现 221.65→113.24 µs，约 2×）；热缓存有 21–24% 顺序效应 | 仅单元，未整模集成 |
| Dense TND | Dense TND 路径尝试 | 被 CANN mask 约束拒绝 | 失败归档 |
| DSpark/投机 | checkpoint 草稿权重/索引键核查、CPU verify 链、设备图测试 | 88,420 个索引键未匹配指定 draft head；CPU 两版各 744/744 行长度错位、539 行末页不符；设备图拒绝投机验证 | 未适配，停在诊断/不兼容 |
| 共享专家重叠/CMO/EP | 模型 CUDA 备用流分支、NPU ep=1/A2A none 路径检查 | 只在 CUDA 分支构造备用流；当前 NPU 无 CMO 调用点，shared expert 重叠/新流依赖缺失 | 未适配，停在诊断/不启用 |
| 量化/preNZ 变体 | preNZ、输入恢复、量化副作用核验 | 输出相等但 X 状态 6/6 不等；串行回填盈亏平衡点高于 1.555 TB/s | 拒绝接入 |
| 质量/复读 | dev64 与 32 条性能输出逐 token 审计 | G6/J/OAI ON/OFF/pair 均约 28–29/32 首 EOS 前复读；QA 59–61/64 波动，parity 未稳定通过 | 未解决，阻塞正式提升 |

## 5. 失败/回退与风险记录

- 首轮阶段单卡自定义寄存器探针 `synchronize 507015` 后出现硬件告警，故障 die 隔离并停用；未复位/清警；后续在健康 16 卡环境恢复验证。
- 早期 grouped FIA 速度 0.83–0.86×，回退。
- OAI 大 capacity fused 慢 1.587×，回退到 `torch_nosync`/小容量路径。
- index 共享 v1 因 `epoch` 回执缺字段失败，v2 修复后才通过。
- GMM W8 native 明显变慢；preNZ 有输入副作用，均拒绝接入。
- DSpark/投机与共享专家/CMO/EP 仅完成诊断/准入判断，**尚未完成代码适配**（需要额外 draft head/verify/commit/图兼容或 NPU stream/event 依赖实现，当前列为待适配工单）。
- 所有不提升为正式结果的单臂/诊断窗口均保留原始证据，未把单臂收益叠加或冒充正式提升。

## 6. 当前结论

1. **吞吐提升显著但尚未正式转正**：从 41.89 tok/s 基线提升到 `J_G6_view` 约 348.16 tok/s（约 8.31×）；诊断中 OAI 约 357.9、index pair 约 358.9 tok/s（约 8.54–8.57×），但都只到单臂/单独 ABBA 诊断，尚未组合或正式签核。
2. **SLO 未达标**：TTFT p95 仍约 37–38 s（目标 ≤6 s），TPOT p95 约 85–88 ms（目标 <10 ms），完整 32 请求窗口均为 0/32 联合达标。
3. **质量复读未解决**：G6/J/OAI ON/OFF/pair 性能输出约 28–29/32 在首 EOS 前触发重复模式；G2 缺独立参考，始终 `unverifiable`。
4. **正式状态**：`goal_converged=false`，`final_signoff=false`，holdout 未拆封；尚无正式提升/部署晋级。
5. **下一步**：TP 域 AIV 独立 ABBA/rollback；OAI 与 pair 的组合与质量复核；首 EOS 前复读根因定位；主 attention/GMM 整模验证；将 DSpark/投机、共享专家/CMO/EP 等未适配项转为显式代码适配工单。

## 7. 说明

- 本文合并首轮 16 卡与恢复后 16 卡两个阶段的完整服务窗口；跨阶段只继承同一模型、权重、量化、评测口径和配置补丁，不把不同阶段的不同机窗口混作同一统计样本。
- 所有数字来自实际实验账本/汇总报告；单臂与正式 ABBA 分开标注，所有未通过门禁的结果均未写成正式收益。
