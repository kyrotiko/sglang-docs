# `/mindie-swarm` 专项试验报告（A3 16 卡 · MiniMax-M3.1-Flash-W4A8）

**简体中文** · [总体设计](../design/mindie_bringup_workflow_design.md) · [Skill 设计](../design/npu-model-bringup-skill-design.md) · [整体试验报告](overall_test_report_2026-12-25.md)

> 结论先行：官方 `/mindie-swarm` 模板成功驱动了全自动优化，从初始 C32 基线 **41.89 token/s** 推到当前最好 **348.16 token/s（8.31×）**，并产出了 profile、实验账本、补丁/overlay、ABBA 与质量证据；但**尚未收敛**，TTFT p95 37.20s / TPOT p95 87.89ms 与 SLO（TTFT ≤6s、TPOT <10ms）差距仍大；当前 NPU0/chip0 报 Hardware Alarm，处于 `blocked_hardware_Alarm`，无活跃 NPU 服务。

## 1. 试验对象与条件

| 项 | 内容 |
| --- | --- |
| 被测 skill | 官方 **`mindie-swarm`**（MindIE-Agent v0.2.0 自带，安装于 Codex 技能目录 `/root/.codex/skills/mindie-swarm`） |
| 外层工作流 | 自研 `npu-model-bringup` skill 的 S5 CONVERGE 阶段；由官方 `/mindie-swarm` 模板直接驱动优化循环 |
| 模型/权重 | MiniMax-M3.1-Flash-W4A8；权重 `/home/weights/MiniMax-M3.1-Flash-W4A8`（94 文件，262,528,869,475 B，只读）；基础文本路径，不做多模态 |
| 模型事实 | 60 层；54 层 routed W4A8 + 3 层 routed W8A8，dense/shared W8A8，BF16 投影/KV/浮点 sparse attention；128 experts/top4；62 个 DSpark draft tensor 存在但未启用 |
| 硬件 | `199.17.2.4`（A3）；8 封装 × 2 die = 16 逻辑 NPU（Ascend910_9362），64 GiB/die，总 1 TiB HBM |
| 软件/镜像 | driver 25.5.1 / CANN 9.2.0 / torch_npu 2.13.0 / Python 3.12.15 / SGLang 0.5.21 / sgl-kernel-npu 2026.11.0.post4；镜像 `swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B091`（ID `sha256:a93b16ab...`） |
| 目标容器 | `bringup-m31-s4-all16-20261224t0837z`（全 16 卡；权重只读挂载；运行证据保留在容器本地） |
| 代码基线 | SGLang `82b32b6a4df355a954a7308411a08963a251d1b4` + 4 个 bring-up 最小补丁（diff `dc0a1605...`） |
| 独立工作目录 | 目标容器内 `/workspace/bringup/m31-swarm-opt-20261224-c32` |
| Agent 与模型 | Codex CLI 0.179.0；先用 `gpt-6.1-sol`，中途按用户要求切到 `gpt-6.3-astra`（同一 session resume）；reasoning effort max |
| 知识库 | 原始 `npu-model-bringup` E0 在目标容器曾 clone `cannbot-knowledge`、`sglang-kb`、`ops-transformer`；S5 发现 MindIE `kb query` 返回 `corpora_empty`、`kb distill` consent_denied；随后在 Codex 本机重新 clone `/workspace/knowledge/sglang-kb` @ `cb7d8e52...` 与 `/workspace/knowledge/cannbot-knowledge` @ `7c8853a6...`，并注入 KB-guided S5 指令 |
| 守护任务 | 目标机 `/tmp/m31_npu_guard.sh`（PID 675090）监控非本项目 NPU 服务；仅操作外部分配到 2.4 的容器/进程；目前无外部占用记录 |

### 1.1 实际发送给 `/mindie-swarm` 的模板

```text
/mindie-swarm 在 199.17.2.4 上用 16 张 A3 卡优化 MiniMax-M3.1-Flash-W4A8 基础文本，尽量逼近 16 卡理论上限，以高并发高吞吐摸高为目标：
- 模型权重：/home/weights/MiniMax-M3.1-Flash-W4A8
- 预装镜像与代码版本（可选，留空由 Agent 自动识别；本机已有镜像会直接复用，不必重新拉镜像）：
  swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B091；已有容器 bringup-m31-s4-all16-20261224t0837z（SGLang 82b32b6a + 已有基础适配补丁与 S4 证据）可复用
- 测试场景：输入 16k、输出 1k、并发 32、无前缀缓存复用，测试集基于 GSM8K 构造
- SLO 约束：TPOT < 10 ms，TTFT ≤ 6 s，保证模型精度无明显劣化、无复读或乱码；G2 缺独立参考，不做绝对精度通过声明
- 独立工作目录：199.17.2.4 上的 /workspace/bringup/m31-swarm-opt-20261224-c32
- 允许并行使用子代理推进，产出完整对比数据、理论上限分析与可复现补丁。
```

## 2. 试验目标与判定口径

- **性能目标**：`P16384/O1024/C32`、无 prefix reuse、greedy/ignore_eos、GSM8K-derived frozen 测试集，尽可能提高端到端 output token/s，接近 16 卡理论上限。
- **SLO**：TTFT ≤ 6 s，TPOT < 10 ms；每个请求独立统计，不以平均掩盖尾延迟。
- **质量**：frozen dev64 / GSM8K 相对质量、自然 EOS/无复读乱码；独立 holdout 仅在冻结最终候选后使用一次。G2 无独立权重/量化参考，始终 `unverifiable`，不宣称绝对精度通过。
- **实验纪律**：相同权重/量化/评测口径；不改 workload/precision/topology 来凑结果；性能窗口与 profile 分离；每个候选保留成功/失败证据；ABBA/rollback + N≥64 + untouched holdout 后才算正式收敛。

## 3. 试验过程

### 3.1 环境与启动阶段

1. 在隔离 Codex 容器内安装 MindIE-Agent 0.2.0，并确认 `/root/.codex/skills/mindie-swarm/SKILL.md` 可用；注册目标机 `199.17.2.4`。
2. 目标机 `phase2b-dsv41-run2`（其他团队的 DeepSeek-V4.1 实验）多次占用全部 16 卡；`/mindie-swarm` 按约束不干扰外部服务，采用 preflight/guard 等资源释放后启动。
3. 创建 `work/`、`tools/`、PM 账本，完成 checkpoint 检查（62 shards、258,394,410,496 B，`structurally_valid/hardware_compatible`、异构量化），完成 `sim ceiling`（**失败：tuple-unpack exception**，保留原始记录，未使用 fallback 分母）。
4. 准备 GPU/NPU 独立 harness `bench_c32.py`、GSM8K 16k token-ID 精确测试集（perf64/warmup8、dev64、holdout64 分离，holdout 未消费）、A/B/C 配置和 ABBA 控制器。
5. 本地知识库/诊断问题：初始 `mindie kb query` 返回 `corpora_empty`，`kb distill` 报 `consent_missing`；这些作为知识/工具缺口保留。

### 3.2 基线测量

首个完整 C32 基线 `A_eager`（32/32 请求成功，physical token counts 匹配，`cached_tokens=0`，no-prefix 证明通过）：

| 指标 | 数值 |
| --- | ---: |
| 输出吞吐 | 41.89 token/s |
| TTFT p95 | 467.93 s |
| 请求 TPOT p95 | 726.33 ms |
| weighted TPOT | 516.33 ms |
| SLO 通过 | 0/32 |
| 备注 | 包含首次 page-bucket JIT，非最终 warm sign-off |

### 3.3 profile 发现与优化波次

- **真实 profile（16 rank EXTEND/DECODE）**发现 prefill 最大热点：
  - `_fia_prep_kernel` 120 次调用约 **11.927 s**；
  - 同窗口 FIA 本体约 439ms、W4 GMM 约 270ms；
  - 根因：prep 处理 int32 metadata，但动态 scatter 触发全局锁和大量标量指令；日志 `main_attn=triton` 但默认 `SGLANG_MINIMAX_NPU_PREFILL_FIA=1` 实际执行 FIA prep。
- **FIA prep 改写**：无锁/向量化 `reduce8`，在真实 chunk 上元数据/KV 长度/完整 FIA 输出逐项一致，prep+FIA 局部约 **10–12×**；异常 stride 走回退。
- **Grouped BSND CANN FIA（G6）**：`M31_GROUPED_FIA_CORE=g6`、`M31_GROUPED_FIA_MODE=view`、`M31_GROUPED_FIA_BQ=64`，与 TP8×DP2 + graph 组合成为当前 best。
- **OAI SwiGLU 融合**：小 capacity（≤128）走 native fused，大 capacity fused 实测慢 1.587×，dispatcher 回退 `torch_nosync`。
- **NPUGraph**：修复 OAI 小容量融合、跨 bucket 静态 metadata/TopK tie order、FIA host update/fence、cast cache 泄漏等；完整 decode graph 上线。单 die G1：OAI 8 cases、attention 2 epochs、device hits 64/64 等通过。
- **并行/拓扑**：
  - `A` eager → `F_combined_eager`（FIA prep 修复 + 组合）→ `G_decode_graph` → `I_attnDP2_graph`（attention DP2）→ `J_TP8_DP2_graph`（两套独立 TP8 副本）；
  - `I` 全局 TP16/attention DP2 保留对比（虽然吞吐低于 J，但有更高专家权重复用潜力，未剔除）。
- **通信/核心优化**：
  - AIV Graph 通信：同封装多 die 小消息延迟低于默认 AICPU；strict trace 看到 16 rank decode 小 AR 走 `KERNEL_AIVEC`；但单因子服务收益仅 **+0.94%**（317.43 vs 314.46 tok/s），不认定为显著模型增益；大 prefill AR 严格证据未闭合。
  - GMM：W8 native 正确但 0.125–0.18× 太慢；W4 oracle invalid；自研分组核/weight-stationary 在推进；完整层收益未测。
  - 主 attention Gen3：冷缓存单元对照新核约 **2×**（stock 227.29µs → 111.97µs；另一 AIV 实现 221.65µs → 113.24µs），但热缓存存在 21–24% 顺序效应，尚未作为整模收益。
  - Dense TND 被 CANN mask 约束拒绝；早期 grouped FIA/其他尝试有失败记录，均保留。
- **profile/验证证据**：A1 真实 profile、graph/J-G6/J-AIV post-perf warm profile、collective actual8/actual16/pair native-hit profile；strict AIV/HCCL 与部分 host-gap 仍待收口。

### 3.4 正式 ABBA、质量与模型切换

- 正式 ABBA（J vs G6）：
  - 0-A（J）：313.962 tok/s，TTFT p95 49.097s，TPOT p95 97.099ms；
  - 1-B（G6）：347.863 tok/s，TTFT p95 37.498s，TPOT p95 88.175ms；
  - 正向吞吐 **+10.80%**；已完成一个完整 A/B/B/A 实测与 rollback，`exp` 自动 acceptance **inconclusive**；最终 N≥64/holdout 未完成。
- 质量（frozen dev64，相对口径）：J/G6 约 **0.9375**；AIV 约 59/64；自然 EOS/截断仍未完全闭合（independent critic 结论 continue，未见 hard flags，truncation unresolved）；G2 始终 `unverifiable`。
- 会话过程：2026-12-24 18:07 UTC 因 ChatGPT usage limit 中断，额度重置后 resume；按用户要求从 `gpt-6.1-sol` 切换到 `gpt-6.3-astra`（Codex 警告 session 记录模型不同可能影响表现）。
- 用户指出 S5 缺少知识库引导后：在 Codex 本机 clone `sglang-kb` 与 `cannbot-knowledge`，注入“先检索 KB 找优化方向、记录 KNOWLEDGE_LOG_S5.md、再转化为候选实验”的指令，并恢复会话继续。

## 4. 试验结果

### 4.1 性能对比（同一 16k/1k/C32 no-prefix 评测口径）

| 变体 | 输出吞吐 (tok/s) | 相对初始 | TTFT p95 (s) | TPOT mean (ms) | TPOT p95 (ms) | SLO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_eager` | 41.89 | 1.00× | 467.93 | 516.33 | 726.33 | 0/32 |
| `F_combined_eager` | 75.37 | 1.80× | 85.11 | 379.73 | 417.74 | 0/32 |
| `G_decode_graph` | 199.84 | 4.77× | 84.95 | 115.14 | 153.10 | 0/32 |
| `I_attnDP2_graph` | 262.43 | 6.26× | 59.86 | 89.56 | 115.66 | 0/32 |
| `J_TP8_DP2_graph` | 314.46 | 7.51× | 47.19 | 76.32 | 97.03 | 0/32 |
| **`J_G6_view`（best）** | **348.16** | **8.31×** | **37.20** | **71.55** | **87.89** | **0/32** |
| `J_TP_AIV` | 317.43 | 7.58× | 47.22 | — | 96.07 | 0/32 |

### 4.2 `/mindie-swarm` 产出物

- 实验账本/进展：`work/pm/exp-ledger.sqlite3`、`PROGRESS.md`、`BOARD.md`、`pm/STATUS.md`、`pm/current-state.json`、`pm/current-comparison.json`、`events.jsonl`、`pending-orders.json`；
- 多组源码/overlay/配置/补丁与 SHA256（graph_enabler、prefill_attention_core、fia_prep_core、collective_core、prefill/FIA、decode、gmm 等）；
- 可复现配置、启动脚本、raw `summary.json`、profile 目录、ABBA 计划/结果；
- 质量/审计报告与失败记录；
- 证明：`/mindie-swarm` 在真实 16 卡上完成了从建立 baseline 到多轮优化/验证/回归/证据封存的自动化闭环，并把吞吐提升到 8.31×。

## 5. `/mindie-swarm` 使用观察

### 做得好的方面

- 能自主完成环境验证、checkpoint 检查、harness 构造、基线测量、profile 分析、kernel/graph/parallel 候选生成与验证；
- 证据纪律强：失败路径、异常、原始 log/hash、配置/启动参数均保留；不轻易把单点/compile-only 宣称成正式收益；
- 支持并行子代理/工作流，能在多个优化方向（FIA、OAI、graph、拓扑、AIV、GMM、attention）同时推进；
- 能发现问题并修正方向（如发现 FIA prep 真正热点、发现大 capacity fused 负收益后 dispatcher 回退、发现 TopK tie order/图地址问题并修复）；
- 最终给出 current-best/ABBA/质量/未决项，并保持 G2 `unverifiable` 诚实标记。

### 需要外层/用户注意的问题

1. **容易长时间深挖局部机制**：内部有多层 worker/单元验证/微基准循环，若用户未给明确阶段/收敛/时间目标，可能数小时持续优化；需要外层 PM 定期汇总结论/设定验收边界。
2. **依赖 sim/tool 能力**：`sim ceiling` 在本模型 tuple-unpack 失败；CLI 出现过 `container_inspect_failed/submission=not_sent`，需 SSH/readback 对账；不能把这些工具错误当成模型结论。
3. **知识库默认不自动用**：S5 初期没有真正检索 `sglang-kb`/MindIE KB；`mindie kb query` 出现 `corpora_empty`，distill consent_missing。需要把 KB clone 到 Codex 本机并在提示/工作流中明确要求 KB-guided 优化（已更新 skill/docs 并注入）。
4. **profile 需管理员权限/严格证据**：API profiling 早期 403（admin key 未配）；strict AIV/HCCL TaskType/大 prefill AR 等仍需补 trace 证据。
5. **资源环境耦合**：目标机被外部容器反复占用会打断/延迟实验；硬件 Alarm（NPU0/chip0）会直接阻塞；需要资源独占/守护与硬件健康检查。
6. **模型切换与会话**：session 原以 gpt-6.1-sol 记录，切换 gpt-6.3-astra 有兼容性 warning；额度限制会中止运行，需要额度/恢复机制。
7. **SLO 与最终签核**：当前即使有 8.31× 提升，TTFT/TPOT 仍远未达标，不能把 current best 当收敛；正式 N≥64/holdout/ABBA acceptance 未完成。

## 6. 当前阻塞点

1. **NPU0/chip0 Hardware Alarm**：`npu-smi info -t health -i 0` 显示 Chip 0 `Health=Alarm`（Chip 1/MCU OK）；runtime 标记 `blocked_hardware_Alarm`/NPU outage，当前无活跃 NPU 服务；需管理员/硬件侧确认或规避故障 die 后才能继续 NPU 实验。
2. **S5 未收敛**：当前 best 348.16 tok/s，SLO 0/32；N≥64、holdout、最终 ABBA acceptance/rollback 仍待完成。
3. **KB-guided S5 产出待补齐**：本地 KB 已 clone 并注入指令，但 `KNOWLEDGE_LOG_S5.md` 及由 KB 驱动的下一步实验尚未完成。
4. **G2 独立参考缺失**：始终 `unverifiable`，不可宣称绝对精度通过。
5. **部分候选机制未闭合**：AIV 大 prefill AR/严格 TaskType、GMM 完整层性能、主 attention Gen3 整模收益、质量截断问题。

## 7. 证据路径

- 本地隔离会话日志：`C:\Users\admin\AppData\Local\Temp\codex-skill-test-run20\codex-run.log`（及 `codex-run-before-*.log`）
- 目标容器工作目录：`/workspace/bringup/m31-swarm-opt-20261224-c32/`
  - `work/pm/current-state.json`、`current-comparison.json`、`events.jsonl`
  - `work/runtime_perf/combined-runs/`（A/F/G/I/J/J_G6/J_AIV 等）
  - `work/runtime_perf/formal/J-G6-serving-ABBA/`（`comparison.json`、`live-ledger.json`、preflight/rollback 证据）
  - `work/graph_enabler/REPORT.md`、`work/fia_prep_core/REPORT.md`、`work/quality_critic_g6/critic.json`
- 本地 Codex 知识库：`/workspace/knowledge/sglang-kb` @ `cb7d8e52...`，`/workspace/knowledge/cannbot-knowledge` @ `7c8853a6...`
- 相关文档：[overall_test_report_2026-12-25.md](overall_test_report_2026-12-25.md)、[basic_bringup_result_2026-12-24.md](basic_bringup_result_2026-12-24.md)、[mindie_agent_issues_2026-12-22.md](mindie_agent_issues_2026-12-22.md)、[knowledge_retrieval_gaps_2026-12-24.md](knowledge_retrieval_gaps_2026-12-24.md)
- skill/docs 提交：skill `4068080667`（Codex-local KB + KB-guided S5）、`2c6893d7da`（官方 mindie-swarm 模板）、`5599b71f71`（L1 资源口径）；docs `1cfc219`、`200022a`。
