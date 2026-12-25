# 全自动开箱工作流 & `/mindie-swarm` 整体试验报告（2026-12-25）

**简体中文** · [总体设计](../design/mindie_bringup_workflow_design.md) · [Skill 设计](../design/npu-model-bringup-skill-design.md) · [基础 bring-up 结果](basic_bringup_result_2026-12-24.md) · [MindIE-Agent 问题清单](mindie_agent_issues_2026-12-22.md)

> 状态：**S5 CONVERGE 未收敛，当前 best 为 `J_G6_view`（348.16 output token/s，约 8.31× 初始 C32 基线）；SLO 仍未达标；当前 NPU0/chip0 报 Hardware Alarm，运行处于 `blocked_hardware_Alarm`，无活跃 NPU 服务。**  
> 本报告汇总 MiniMax-M3.1-Flash-W4A8 在 A3 2.4 上的 E0–S5 全链路实测、S4 自动上限评估、官方 `/mindie-swarm` 模板测试、当前未完成项、问题与阻塞点。数据截至 2026-12-25 11:01 CST。

## 1. 试验条件

| 项 | 内容 |
| --- | --- |
| 模型 | MiniMax-M3.1-Flash-W4A8（基础文本路径；当前不验收多模态/视觉塔） |
| 权重 | `/home/weights/MiniMax-M3.1-Flash-W4A8`；94 文件，262,528,869,475 bytes；只读挂载 |
| 模型结构/量化 | 60 层；54 层 routed W4A8 + 3 层 routed W8A8，dense/shared W8A8，BF16 投影/KV/浮点 sparse attention；128 experts/top4；checkpoint 含 62 个 DSpark draft tensor（尚未启用） |
| 目标机 | `199.17.2.4`，A3，8 封装 × 2 die = 16 逻辑 NPU（Ascend910_9362），每 die 64 GiB，总 1 TiB HBM |
| 软件栈 | driver 25.5.1 / CANN 9.2.0 / torch_npu 2.13.0 / Python 3.12.15 / SGLang 0.5.21 / sgl-kernel-npu 2026.11.0.post4 |
| 镜像 | `swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B091`；image ID `sha256:a93b16ab0a7a474ee901a4606e311d0b7c31edec5733c1914de798781fcd855c` |
| 容器 | `bringup-m31-s4-all16-20261224t0837z`（16 卡；本地+目标证据保留）；历史基础容器 `bringup-m31-basic-20261224T062721Z-107ade` 为 8 卡版本 |
| 代码基线 | SGLang `82b32b6a4df355a954a7308411a08963a251d1b4` + 4 个最小适配补丁；组合 diff SHA256 `dc0a1605d038f07a4da7ceffeb674ea6af7dac0ead46cca26a34981b51ad6ee3` |
| 最小适配补丁 | ① ModelSlim 最小 loader（120 optional FA + 523 vision 显式排除，必需 key fail-closed）；② SGLang CLI help `%`；③ Ascend MoE 避免 GPU Triton runner；④ Ascend INT8 MiniMax OAI activation（alpha 1.702/limit 7；TP8 384 width 使用 torch_native） |
| Agent/工具 | Codex CLI 0.179.0；模型 `gpt-6.1-sol`，后切换 `gpt-6.3-astra`；MindIE-Agent 0.2.0；官方 `mindie-swarm` skill；自研 `npu-model-bringup` skill |
| 运行方式 | Codex 在本地隔离容器中通过 SSH/ControlMaster 操作目标容器；NPU 通过 HostQueue lease 独占作业；目标机权重只读，证据保留容器本地 |
| 守护任务 | 目标机 `/tmp/m31_npu_guard.sh`（PID 675090）持续检测外部占卡服务；只停/杀非 `bringup-*` 的 NPU/推理容器；当前无外部占用记录 |

### 1.1 两套测试负载

| 阶段 | 工作负载 | 说明 |
| --- | --- | --- |
| S3/S4 基础/上限 | `P201/O32/C1`，greedy/ignore_eos，2 warmup + 5 measured，无 prefix reuse | 单路 TP16；S4 数值分析与 provisional 上限基于这一口径 |
| S5 `/mindie-swarm` | `P16384/O1024/C32`，无 prefix reuse，GSM8K-derived frozen 测试集，deployment 版本有 64 个 perf 请求和独立 dev64/holdout64 | 高并发高吞吐摸高；TTFT/TPOT SLO 与精度/退化检查分开；G2 无独立权重/量化参考，始终 `unverifiable` |
| S5 目标 SLO | TTFT ≤ 6 s；TPOT < 10 ms；尽量逼近 16 卡理论上限；基础文本无明显退化/复读/乱码 | 当前 user 选择自动 provisional 目标继续摸高，不设时限；SLO 达标与最终收敛分开判断 |

## 2. 试验目标

1. 验证 `npu-model-bringup` skill 是否可在隔离环境从 E0 自动完成 MindIE-Agent 安装/目标机注册/容器准备/模型适配/基础服务。
2. 验证 S4 CEILING 能否从真实证据自动算出性能上限与 S5 优化目标，而非依赖人工。
3. 验证官方 `/mindie-swarm` 模板能否直接承担 S5 优化循环，记录其能力边界、可复现性以及 MindIE-Agent 问题。
4. 在 A3 16 卡上把 MiniMax-M3.1-Flash-W4A8 基础文本的 `P16384/O1024/C32` 性能尽可能推高，同时保持参数/权重/量化/评测口径不变，不伪造 G2/质量结论。

## 3. 过程时间线（关键节点）

### 3.1 E0–S3 基础 bring-up（2026-12-24）

- E0/S0/S1/S2/S3 在隔离 Codex 会话 + A3 2.4 + B091 镜像上跑通。
- G1 真实加载通过（早期 8 rank 历史容器 87777 loaded + 120 optional FA + 523 vision 排除，required missing 0；后 16 rank 容器 88420 source = 87777 + 120 + 523，1467 required targets/rank，missing 0）。
- G3 基础 greedy sequential/repeat/concurrent token IDs 一致；G4 基础服务通过，chat 返回 `1+1=2`；G2 `unverifiable`（用户接受基础范围记录）。
- 服务、端口、进程和 lease 均清理；本地 319 个审阅文件 SHA256 校验通过。

### 3.2 S4 CEILING 多轮迭代（run13–run18）

- **run13**：在历史 TP8 容器上 caveat provisional。发现 trace 扰动 38.6%/31.7% 超 10% 阈值，转低扰动 event 采样；长时间追 trace/残差，暴露过度测量问题。
- **run15**：改用全 16 卡新容器 + 4 行简短提示词，完成 TP16 G1/G3/G4、baseline（3.743242 tok/s，TPOT 267.148ms，TTFT p50 740.166ms）、16 rank × 959 实测 case、真实路由/字节账本；但继续追低扰动 trace 2 小时并遇到磁盘压力，最后停止。
- **run16**：精简 S4 resume，21 分钟完成证据审计/封存 `provisional`；没有编造 L1；确认旧结论“L1=null”。
- **run17**：用 roofline/通信/host 方法算出 19.215 tok/s/52.043ms TPOT provisional，但其中 36.4ms host 项来自猜测的 1421/2832/4309 次 API 提交、0.5 exposure 等未测假设；判定作为硬件极限意义有限。
- **run18**：只用实测资源项重算硬件口径（120 次 TP allreduce measured 代理 + Cube），得到：
  - Decode TPOT low/expected/high：**26.667 / 28.973 / 30.674 ms**；
  - Decode 吞吐：**32.601 / 34.515 / 37.499 tok/s**；
  - 0.8× 目标：**≥27.612 tok/s / TPOT ≤36.216 ms**；
  - Prefill 模型处理期望 62.606ms，次要目标 ≤78.258ms。
  - 但仍是 `provisional`：缺物理 HBM/Vector/host-free 链路/完整 L2/G2；用户认为可靠性有限，要求先保留 S4 结果并由自动基线继续 S5。

### 3.3 S5 `/mindie-swarm` 试验（run19–run20）

- **run19**：原普通 S5 prompt，未进入优化循环即停止；确认 `/mindie-swarm` skill 已由 MindIE-Agent 安装到 Codex skill 路径。
- **run20**：按官方模板执行 `/mindie-swarm` 提示词（目标机、16 张 A3、权重、B091/已有容器/补丁、测试场景、SLO、独立工作目录、允许子代理）。随后用户把场景改为 **16k/1k C32、无前缀、GSM8K、TTFT≤6s、TPOT<10ms、高并发高吞吐摸高**。
- 期间外部容器 `phase2b-dsv41-run2`（DeepSeek-V4.1 另一实验，非本项目）多次占用全 16 卡；workflow 拒绝干扰，期间部署了目标机 NPU 守护脚本。
- `/mindie-swarm` 完成 MindIE-Agent 本地安装/目标注册/lease、checkpoint 检查、sim、CPU harness、frozen GSM8K 数据、GSM8K 测试集、C32 baseline、profile、多轮 kernel/graph/parallel 优化、正式 ABBA 与部分质量/回滚验证。
- 2026-12-24 18:07 UTC 因 ChatGPT usage limit 暂时中断；额度重置后以同一 session resume；后用户要求切换模型到 `gpt-6.3-astra`，已切换并继续。
- 用户指出知识库应放在 Codex 同机，且需要明确要求 agent 检索知识库找优化方向；随后在 run20 本地 clone `sglang-kb`（`cb7d8e52...`）和 `cannbot-knowledge`（`7c8853a6...`），注入 KB-guided S5 指令，并更新 skill/docs。

## 4. 已完成结果

### 4.1 基础 bring-up（E0–S3）

- 隔离容器创建/全 16 卡映射、权重只读挂载、仓库准备、MindIE-Agent 安装/客户端接入均完成。
- 模型适配 4 个最小补丁生效；G1 TP16、G3 基础一致性、G4 基础服务/基线通过；G2 `unverifiable`；基础 chat 返回 `1+1=2`。
- 基础服务与进程清理干净；证据本地/远端 SHA256 核验通过。

### 4.2 S4 CEILING（保留，不覆盖）

- 两套 S4 结果均已保留：
  1. 早期 `provisional` 证据（包含 959 实测 case/rank、16 rank 真实路由/字节账本、trace 记录与多种失败尝试）；
  2. 硬件口径数值 provisional（decode L1 expected 28.973ms/34.515 tok/s，0.8× 目标 27.612 tok/s/36.216ms；prefill 62.606ms；`admission_tier=provisional`、`numeric_ceiling_lock=true`）。
- 明确保留缺口：物理 HBM/Vector/host-floor 不全、121/120 通信口径依赖固定 TP 分片、完整 L2 oracle unavailable、G2 独立参考缺失；用户尚未决定最终用自动还是用户指定基线，S4 暂不删除。

### 4.3 S5 `/mindie-swarm` C32 性能结果

所有下表均为相同 `P16384/O1024/C32`、无前缀、相同权重/量化/精度口径的实测结果（来自 `work/runtime_perf/combined-runs/.../summary.json`）：

| 变体 | 输出吞吐 (tok/s) | 相对初始 A | TTFT p95 (s) | 请求 TPOT mean (ms) | 请求 TPOT p95 (ms) | SLO 通过 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_eager` 初始基线 | 41.89 | 1.00× | 467.93 | 516.33 | 726.33 | 0/32 |
| `F_combined_eager`（FIA prep 修复+组合） | 75.37 | 1.80× | 85.11 | 379.73 | 417.74 | 0/32 |
| `G_decode_graph`（decode NPUGraph） | 199.84 | 4.77× | 84.95 | 115.14 | 153.10 | 0/32 |
| `I_attnDP2_graph`（attention DP2+graph） | 262.43 | 6.26× | 59.86 | 89.56 | 115.66 | 0/32 |
| `J_TP8_DP2_graph`（两套独立 TP8 副本+graph） | 314.46 | 7.51× | 47.19 | 76.32 | 97.03 | 0/32 |
| **`J_G6_view`（当前 best；grouped CANN FIA G6 + TP8×DP2 + graph）** | **348.16** | **8.31×** | **37.20** | **71.55** | **87.89** | **0/32** |
| `J_TP_AIV`（AIV 通信单因子） | 317.43 | 7.58× | 47.22 | — | 96.07 | 0/32 |

- **当前最好实测**：`J_G6_view` **348.16 output tok/s**，约 **8.31×** 初始基线；但 TTFT p95 仍约 37.20s（目标 ≤6s），TPOT p95 87.89ms（目标 <10ms），SLO **0/32**，远未收敛。
- **正式 ABBA（J vs G6）**：已完成一个实测 ABBA（A/B/B/A 序）与真实 rollback：
  - 0-A（J）：313.962 tok/s，TTFT p95 49.097s，TPOT p95 97.099ms；
  - 1-B（G6）：347.863 tok/s，TTFT p95 37.498s，TPOT p95 88.175ms；
  - 正向增益约 **+10.80%**；
  - 但 `exp` 自动 acceptance 仍为 **inconclusive**；最终 N≥64、冻结候选一次性 holdout 未跑完。
- **质量/正确性**：
  - G1/G3/G4 基础范围保持 pass；G2 `unverifiable`（无独立全模型参考）。
  - frozen dev64 质量：J/G6 约 **0.9375**（60/64 正确口径；自然 EOS/长度截断仍有 3–4 条未闭合，independent critic 认为 continue，hard flags 未见，但 truncation unresolved；AIV 59/64，不优于 J）。
  - 所有性能输出都是强制长度/greedy 口径，不等同于自然 EOS 精度/退化最终签核。

### 4.4 已实施/验证的关键优化

- **FIA prep 无锁/向量化**：真实 profile 发现 `_fia_prep_kernel` 120 次调用共 11.927s（动态 scatter 全局锁），改 `reduce8` 后 prep+FIA 局部 10–12×，成为所有后续组合的基础。
- **Grouped BSND CANN FIA（G6）**：`SGLANG_MINIMAX_NPU_PREFILL_FIA=1`、`M31_GROUPED_FIA_CORE=g6`、`M31_GROUPED_FIA_MODE=view`、`M31_GROUPED_FIA_BQ=64`；正式单因子/服务对照 +10.80%（但自动 acceptance inconclusive）。
- **Decode NPUGraph**：修复 OAI 小容量融合、跨 bucket 静态 metadata/KV 地址、TopK tie order、`needs_cpu_seq_lens=False` 等，完整 decode graph 用于服务；G_decode_graph 相比 F 提升约 2.65×。
- **并行拓扑**：TP8×DP2（两套独立 TP8 副本）较 attention DP2 方案再提升；当前最好即 `J_G6_view`（TP8×DP2 + graph + G6）。
- **OAI 融合**：小 capacity（≤128）用 native fused OAI；大 capacity fused 实测慢 1.587×，dispatcher 回退 `torch_nosync`。
- **AIV 通信**：strict trace 看到 16 rank decode 小消息 AR 走 `KERNEL_AIVEC`，大 prefill AR 严格证据仍缺；单因子服务收益仅 +0.94%，不认定为显著收益，暂不作为独立模型增益。
- **GMM/主 attention 自研核**：多项尝试已记录；W8 native 0.125–0.18× 太慢、W4 oracle invalid；Gen3 主 attention 在冷缓存单元对照约 2×（stock 227µs → 新核 112µs，另一 AIV 实现 221µs → 113µs），但热缓存存在 21–24% 顺序效应，尚未作为整模收益合入。
- **已采集 profile**：A1 真实 16 rank profile（发现 FIA prep 热点）、graph/J-G6/J-AIV post-perf warm profile、collective actual8/actual16/pair/mode isolation native-hit profile；证据保留在 `work/...` 对应目录。

### 4.5 `/mindie-swarm` 试验观察

- 官方模板格式可用：`/mindie-swarm 在 <target> 上用 <N> 张 <platform> 卡优化 <model>，尽量逼近 <N> 卡理论上限...` 加权重/镜像代码/场景/SLO/独立工作目录/允许子代理字段；成功驱动了全自动多波优化。
- 强项：自动建账本、多 worker/子代理并行、动态 profile/内核/服务验证、自动保留失败证据、按真实 SLO/质量约束做门禁，不依赖手写流水线。
- 问题：`mindie-swarm` 内部有大量 Agent/kernel/graph 细节，容易长时间在局部单因子/机制验证上深挖；需要外层 PM 设置明确阶段/收敛门禁与用户目标，否则可能持续多小时；对 `sim ceiling`/CLI/KB 的依赖需要本报告第 5 节问题修复。
- 知识库：S4 已使用本地知识库查询并记录；S5 最初未真正检索 `sglang-kb` / MindIE KB（`kb query` 返回 `corpora_empty`，`kb distill` 因 consent 被拒）。后续已将知识库克隆到 Codex 本机并注入强制 KB-guided S5 指令，同时更新 skill/docs 要求 S5 先检索本地知识库找优化方向并写 `KNOWLEDGE_LOG`。

## 5. 未完成项

| 项目 | 状态/缺口 |
| --- | --- |
| S5 收敛 | **未收敛**（`goal_state=not_converged`）；当前 best 仍距 TTFT≤6s / TPOT<10ms 很远；无 `full_ceiling_ratio` 正式结论 |
| 正式 4 臂 ABBA/rollback | 已完成一个 A/B/B/A + rollback，但 `exp` 自动 acceptance **inconclusive**；N≥64 稳定性与冻结候选一次性 holdout 未完成 |
| 最终签名与 bundle | 最终候选未冻结；ABBA/rollback/N≥64/holdout 未完整签署；`final_signoff` 仍标记未完成 |
| G2 独立参考 | 无独立全模型 golden；始终 `unverifiable`，不造假、不宣称绝对精度通过 |
| 质量验证 | dev64/GSM8K 部分完成，存在 length-capped/truncation unresolved；自然 EOS 最终评测未签核 |
| 高级/后续特性 | DSpark/speculative 尚未进入有效候选；INT8 KV/attention/indexer/FAKQuant、prefix/radix、PD/EP 等尚未在本次高并发范围系统验证（当前按无前缀基础文本口径） |
| 知识库引导 | 已在 Codex 本机 clone 两份 KB 并注入 S5 指令；KB 检索结果/优化方向转化与新 `KNOWLEDGE_LOG_S5.md` 仍待当前会话补齐 |
| 补丁固化 | 4 个 bring-up 最小补丁 + 优化补丁仅在 run 容器/证据目录；尚未提交到独立 SGLang 分支/单测/PR |
| S4 可靠性 | 硬件口径 L1 仍 provisional；用户尚未决定最终使用自动评估还是用户指定基线；S4 暂保留不删除 |
| MindIE-Agent 问题反馈 | 已整理 MA-01～MA-22，S5 新问题需补入 issues 清单反馈开发者 |

## 6. 遇到的问题与 MindIE-Agent 问题

### 6.1 环境/工具

- MindIE-Agent 安装/客户端集成：离线 bundle 可用，但本机 Python 3.9 与 HostQueue helper 类型注解不兼容，需要 task-local `mindie_compat.py` overlay；`mindie container create` 因 CANN mismatch/observation timeout、`probe` 超时等需 fallback。
- MindIE `sim ceiling` 在混合量化 MiniMax 场景抛出 tuple-unpack exception（error 记录）；不能产出求解器上限，已保留原始报错作为反馈。
- CLI 远程工具出现 `container_inspect_failed` / `submission=not_sent` 但实际远端写入已发生的情况；工作流改用 strict native SSH readback/SHA 对账并保留证据。
- `mindie kb query` 在运行环境返回 `corpora_empty`（0 indexed units/no corpora synced）；`kb distill` 报 `CONSENT_DENIED/consent_missing`。需要用 Codex 本地克隆 KB + `KNOWLEDGE_LOG` 补救，并反馈 MindIE-Agent。
- 目标机外部干扰：`phase2b-dsv41-run2` 容器（DeepSeek-V4.1 另一实验）多次占用全部 16 NPU；workflow 未干扰对方，曾部署 `/tmp/m31_npu_guard.sh` 监控（当前日志无外部占用记录）。
- 磁盘压力：run15 曾因 trace/证据写满目标 `/home`，后续加入 disk guard 与紧凑摘要。
- 外部账号限制：Codex 在 2026-12-24 18:07 UTC 遇到 ChatGPT usage limit 中止；额度重置后 resume，随后按用户要求切到 `gpt-6.3-astra`（Codex 警告 session 记录模型为 gpt-6.1-sol，可能影响表现）。

### 6.2 模型/kernel/稳定性

- 初始 prefill 路径被 `SGLANG_MINIMAX_NPU_PREFILL_FIA=1` 默认启用，`_fia_prep_kernel` 动态 scatter/全局锁主导 11.927s；日志 `main_attn=triton` 与实际路径不一致。
- Decode 质量窗口出现设备 AI Core timeout 507014，kernel 定位到 `_decode_bnsd_score_topk_chunk_kernel`（短上下文/空 chunk MIX 同步/`WAIT_FLAG_DEV`）；服务自行退出；后续用纯 AIV/新 kernel 修复，部分稳定性回归通过，但正式最终签核未完成。
- R2 自研核首次提交出现 `synchronize 507015`，runtime 记录 Device0 Alarm；当前 **NPU0/chip0 Health=Alarm**，runtime 将状态标记为 `blocked_hardware_Alarm`/`NPU outage`，需硬件/驱动侧确认或避开该 die；当前无 NPU 服务运行。
- 优化尝试中多次失败/回退：Dense TND 被 CANN mask 约束拒绝；grouped FIA 早期版本无收益；W8 native GMM 0.125–0.18× 太慢；W4 oracle invalid；异常 stride 设备错误（服务候选限定已验证连续布局并回退）；AIV 大预填 trace 未闭合；热缓存顺序效应等。
- 精度/G2：独立全模型参考缺失，无法给绝对精度通过；质量 dev64 为相对评估，存在 length-capped/truncation unresolved。

### 6.3 性能/收敛现状

- 当前最好 `J_G6_view`：348.16 tok/s（8.31×），TTFT p95 37.20s、TPOT p95 87.89ms；与 SLO（TTFT≤6s、TPOT<10ms）差距明显。
- 主要瓶颈已从 FIA prep 转移到 通信/集体/HCCL、主 sparse attention/indexer、GMM、prefill 分组/并行拓扑与调度；AIV 单因子仅 +0.94%，主 attention 冷缓存单元约 2×但热缓存/整模收益未确认。
- 正式 ABBA 已完成一个 A/B/B/A+rollback，自动 acceptance 仍 inconclusive；正式 N64 与 holdout 未完成。

## 7. 当前阻塞点与下一步

### 当前阻塞

1. **NPU0 chip0 Hardware Alarm / `blocked_hardware_Alarm`**：runtime 已停止 NPU 作业并记录硬件告警，需确认硬件健康或安全规避该 die 后才能继续 NPU 服务；当前 NPU 全空闲，无我们的运行服务。
2. **S5 未收敛**：SLO 与最终签核（N64/holdout/ABBA acceptance）未完成；需在硬件健康后继续优化/验证。
3. **G2 独立参考缺失**：只标 `unverifiable`，不阻塞基础性能但阻塞绝对数值正确性声明。
4. **S4 口径未最终决策**：自动 provisional 基线 vs 用户指定基线待用户决定；S4 证据保留。
5. **KB-guided S5 结果待补齐**：已 clone 本地 `sglang-kb`/`cannbot-knowledge` 并注入检索指令，当前会话尚未产出完整 `KNOWLEDGE_LOG_S5.md` 与新的优化候选转化记录。

### 下一步

1. 先由用户/管理员确认 NPU0/chip0 Alarm 状态；在不使用故障 die 或硬件恢复后继续，禁止忽略硬件告警硬跑。
2. 继续 `J_G6_view` 之后的 KB 引导优化：主 sparse attention Gen3、GMM 原生/weight-stationary、AIV/HCCL 通信路径、prefill grouped/chunk 策略、并行拓扑（TP8×DP2/attention DP2/TP16）与图执行，所有候选走单因子+ABBA/质量门禁。
3. 完成正式 ABBA acceptance 重核、rollback、N≥64 稳定性和冻结候选一次性 untouched holdout；质量确认自然 EOS/截断问题。
4. 固化补丁/脚本/证据与最终 bundle（含 SHA256、launch argv、KB 检索与 gap、MindIE-Agent 问题反馈）。
5. 待用户确定最终 S4 基线策略后，决定是否保留/简化 S4；当前不删除既有 S4 结论。

## 8. 证据与相关文档

- 基础 bring-up 结果：[basic_bringup_result_2026-12-24.md](basic_bringup_result_2026-12-24.md)
- 知识检索缺口：[knowledge_retrieval_gaps_2026-12-24.md](knowledge_retrieval_gaps_2026-12-24.md)
- MindIE-Agent 问题清单（MA-01～MA-22，S5 新增问题待补）：[mindie_agent_issues_2026-12-22.md](mindie_agent_issues_2026-12-22.md)
- 目标容器 run 目录：`/workspace/bringup/m31-swarm-opt-20261224-c32/`（S5）；`/workspace/bringup/m31-s4-all16-20261224t0837z/`（S3/S4）
- 关键运行状态：`work/pm/current-state.json`、`current-comparison.json`、`work/runtime_perf/combined-runs/`、`work/runtime_perf/formal/J-G6-serving-ABBA/`、`work/pm/KNOWLEDGE_LOG_S5.md`（待补齐）
- 本地 Codex 知识库克隆：`/workspace/knowledge/sglang-kb` @ `cb7d8e524b60c41abc18847252f4ed6132655c4a`；`/workspace/knowledge/cannbot-knowledge` @ `7c8853a6caa56a31e20b5edab21f1c3e4d288edf`
- 相关 skill/docs 提交：skill `4068080667`（Codex-local KB + KB-guided S5）、`2c6893d7da`（mindie-swarm 模板）、`5599b71f71`（硬件 L1 vs 软件场景）；docs `1cfc219`、`1f94cb7` 等。
