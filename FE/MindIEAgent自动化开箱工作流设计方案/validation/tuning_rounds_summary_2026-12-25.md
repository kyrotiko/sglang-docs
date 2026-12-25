# MiniMax-M3.1-Flash-W4A8 S5 调优轮次与尝试汇总（2026-12-24 晚 — 2026-12-25）

**简体中文** · [总体设计](../design/mindie_bringup_workflow_design.md) · [整体试验报告](overall_test_report_2026-12-25.md) · [`/mindie-swarm` 专项报告](mindie_swarm_test_report_2026-12-25.md)

> 本文汇总从 2026-12-24 晚开始的 S5 性能优化：按“已采纳收益”和“未采纳尝试”两张表列出每轮改了什么、收益多少、为什么采用或未采用。不含具体机器标识、容器名或访问配置。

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
| 指标说明 | 吞吐为所有完成输出 token / 测试墙钟时间；TTFT/TPOT 取逐请求 p95；单臂结果只作诊断，不替代独立 ABBA |

## 2. 总量总览

- **主服务级不同配置/候选：10 个**
  - A_eager、F_combined_eager、G_decode_graph、I_attnDP2_graph、J_TP8_DP2_graph、J_G6_view、J_TP_AIV、I_globalTP-AIV、G6+W4 OAI、G6+index pair
- **主服务级完整 C32 服务窗口：29 个**
  - 首轮 16 卡：12 个（8 个配置/单臂 + J/G6 正式 ABBA 4 臂）
  - 恢复后 16 卡：17 个（G6 确认、J/G6 ABBA 4 臂、N64、OAI ON/OFF 2 臂、OAI ABBA 4 臂、pair 单臂、pair ABBA 4 臂）
- **正式平衡 ABBA：4 组**（共 16 臂）：首轮 J/G6、恢复后 J/G6、恢复后 index pair、恢复后 OAI
- **N64 稳定性：1 组**（恢复后 G6，64 请求）
- **知识检索：152 条实际查询命令**，11 条未命中，整理 **11 项候选/门禁**（S5-00～S5-10）
- **主服务级基线 → 当前主候选**：A_eager **41.89 tok/s** → `J_G6_view` **348.16 tok/s**（约 **8.31×**）；单因子诊断中 OAI 约 357.9、index pair 约 358.9 tok/s（约 8.54–8.57×），但未正式采纳

## 3. 已采纳收益

下表只列真正进入当前主候选 `J_G6_view` 配置栈的改动：

| 轮次/改动 | 具体改了什么 | 性能结果/收益 | 采用情况与验证 |
| --- | --- | --- | --- |
| R0 `A_eager`（基线） | 初始 eager 配置 | 41.89 tok/s；TTFT p95 467.93 s；TPOT p95 726.33 ms；SLO 0/32 | 作为全部收益的比较基线 |
| R1 元数据与索引核组合（`F_combined_eager`） | 修复 FIA prep 热点：真实 profile 发现 `_fia_prep_kernel` 120 次调用约 11.927 s，改为无锁/向量化 `reduce8` 等元数据/索引核优化 | 41.89 → **75.37 tok/s**；TTFT p95 85.11 s；TPOT p95 417.74 ms；**+79.9% vs A（1.80×）** | 已采用为后续底座；A/F 窗口含首次编译，跨配置比值只作观察 |
| R2 解码 NPUGraph（`G_decode_graph`） | 启用 decode NPUGraph 全图捕获/回放，修 graph/OAI/metadata 路径 | 75.37 → **199.84 tok/s**；TTFT p95 84.95 s；TPOT p95 153.10 ms；**+165% vs F（4.77× 基线）** | 已采用；后续配置均保留 |
| R3/R4 拓扑收敛到 TP8×DP2（`I_attnDP2_graph` → `J_TP8_DP2_graph`） | I：全局 TP16 + attention DP2（262.43 tok/s）；J：两个独立 TP8 副本 + graph（314.46 tok/s） | I → J：**+19.8%**；J 为 **7.51× 基线**；TTFT p95 47.19 s；TPOT p95 97.03 ms | 最终采用 **TP8×DP2（J）**；I 仅保留为中间折叠/对照，不再作为主配置 |
| R5 Grouped CANN FIA（`J_G6_view`） | prefill 改用 grouped BSND CANN FIA（`G6`、`view` 输出、`BQ=64`）+ reduce8 prep | J → G6：314.46 → **348.16 tok/s**；TTFT p95 **37.20 s**；TPOT p95 **87.89 ms**；单臂 **+10.7% vs J**；正式 ABBA：首轮 **+10.76%**，恢复后 **+10.63%**（回滚偏差 +0.0624%） | **当前主候选**（8.31× 基线）；恢复后确认 347.02 tok/s，N64 348.28 tok/s / 64 请求完成；尚未最终签核：SLO 仍 0/32~0/64、首 EOS 前复读未解、G2 `unverifiable`、holdout 未拆封 |

## 4. 未采纳的收益与尝试

下表列出没有进入当前最终配置的尝试，并说明未采纳原因：

| 方向/尝试 | 做了什么/改了什么 | 观测结果/收益 | 为什么未采纳 |
| --- | --- | --- | --- |
| W4 分段激活 OAI（`G6+OAI`） | 对 W4 激活做分段/分块 OAI；ON/OFF 单臂 + 独立 ABBA + 回滚 | 单臂 ON 357.34 vs OFF 346.90 tok/s（**+3.01%**）；ABBA ON 均值 **357.92** vs OFF **346.69**（**平衡 +3.24%**，回滚 -0.01%，重复 +0.12%）；W4 预检 0/1728/1728/0 | 32/32 输出与 G6 B1 逐 token 相同；首 EOS 前复读 28/32 未解决；QA parity 未通过；只作单因子诊断/单独 ABBA，未组合也未正式提升 |
| 同头索引分片 v2（`G6+pair`） | 同一 index 头分担评分，再用 H16 合并主核；v1 因 `epoch` 回执缺字段失败并归档，v2 修复后通过 | 单臂 **358.50 tok/s**；ABBA pair 均值 **358.87** vs G6 **347.58**（**平衡 +3.25%**，回滚 +0.10%，重复 +0.08%）；32/32 token 与 G6 一致 | QA parity 未通过（四臂 59/60/60/61 of 64）；28/32 首 EOS 前复读未解；只作单因子诊断/单独 ABBA，未组合也未正式提升 |
| TP 通信域小消息 AIV（`J+TP_AIV`） | TP 通信域小消息 AllReduce 走 AIV | J → 317.43 tok/s（**+0.94%**）；更早期单元小 AllReduce 时延 64.37→15.09 µs | 整模收益不显著，证据不足以加入候选；不采纳 |
| 全局 TP16 AIV（`I+globalTP-AIV v2`） | 在 I 拓扑全局域开启 AIV | I 262.43 → 265.44 tok/s（**+1.15%**）；TTFT/TPOT 仍差 | 收益小且拓扑不及 J；不采纳 |
| TP 域 AIV 独立 ABBA | 已准备 G6 vs tp 的 4 臂 ABBA 材料 | 尚未完成 | 待执行；当前不作为已采纳收益 |
| 大容量 OAI fused | 大/小 capacity 对比 OAI 融合 | 大 capacity fused 慢 **1.587×**；回退 `torch_nosync` / 小容量 native fused | 负收益，回退 |
| 早期 grouped FIA | grouped FIA 早期版本 | 0.83–0.86×，失败 | 性能退化，未采用；后续 G6 重新实现才成功 |
| GMM W8 native / W4 oracle | 尝试 W8 native 分组 GMM、W4 stock oracle | W8 native 0.125–0.18× 太慢；W4 oracle invalid | 明显慢或无效，未采用 |
| preNZ（W13/W2） | W4 preNZ 减少输入转换；单算子/真实调用核验 | W13 prefill 1.803→1.544 ms（约 **1.138×** 单元重放）；但输出相等时输入 X 状态 6/6 不等；串行回填盈亏平衡点高于 1.555 TB/s | 破坏/改变输入 X 状态，副作用不可接受，拒绝接入 |
| 主 attention Gen3 | 修正 L0B K/N 块顺序，真实输入回放、冷/热缓存对照 | 冷缓存 stock 227.29 µs → 新核 111.97 µs（另一 AIV 实现 221.65→113.24 µs，约 2×） | 热缓存有 21–24% 顺序效应，仅单元验证，未做整模收益/稳定性验证，未集成 |
| 自研原生寄存器/WS256 路径 | 自研主 attention/WS256 寄存器探针与设备试验 | 首次同步异常/设备告警，故障版本已隔离；未重跑故障构建 | 设备/同步风险高，禁用并保留故障证据 |
| Dense TND | TND 路径尝试 | 被 CANN mask 约束拒绝 | 平台约束拒绝，未采用 |
| DSpark/投机 | 草稿权重/索引键核查、CPU verify 链、设备图测试 | 88,420 个索引键未匹配指定 draft head；CPU 两版各 744/744 行长度错位、539 行末页不符；设备图拒绝投机验证 | 需要 draft head/verify/commit/状态回滚代码适配；当前未适配，未采用 |
| 共享专家重叠/CMO/EP | 检查模型 CUDA 备用流分支和 NPU `ep=1/A2A none` 路径 | 只在 CUDA 分支构造备用流；当前 NPU 无 CMO 调用点，shared expert 重叠和新流依赖缺失 | 需要 NPU stream/event 依赖与图兼容代码适配；当前未适配，未采用 |
| 冻结质量/复读问题 | dev64 与性能输出逐 token 审计 | G6/J/OAI ON/OFF/pair 均约 28–29/32 首 EOS 前复读；QA 59–61/64 波动，parity 未稳定通过 | 阻断正式提升；与具体加速项分开记录 |

## 5. 当前状态与下一步

- 当前主候选：`J_G6_view`（**348.16 tok/s，约 8.31× 基线**）；尚未正式签核
- 诊断最好单因子：index pair 约 **358.9 tok/s**（+3.25% vs G6），OAI 约 **357.9 tok/s**（+3.24% vs G6），但均因质量 parity/复读/未组合未转正
- SLO 仍未达标：TTFT p95 约 37–38 s（目标 ≤6 s），TPOT p95 约 85–88 ms（目标 <10 ms），完整 C32 窗口均 0/32 联合达标
- `goal_converged=false`，`final_signoff=false`，holdout 未拆封，G2=`unverifiable`
- 下一步：完成 TP 域 AIV 独立 ABBA；推进 OAI/pair 组合与复读根因定位；主 attention/GMM 整模验证；把 DSpark/投机、共享专家/CMO/EP 等未适配项转为显式代码适配工单
