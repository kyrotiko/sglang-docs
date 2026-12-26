# 基于 MindIE-Agent 的 SGLang 新模型全自动开箱工作流设计

**简体中文** · [架构总览](../architecture.html) · [Skill 设计](npu-model-bringup-skill-design.md) · [实机穿刺计划](../validation/pilot_a3_minimax_m3_1_w4a8.md)

> 一次 `/npu-model-bringup` 调用，把「模型权重 + 目标 A3 机器 + 工作负载/SLO」变成经过 G1–G4 门禁验证、在优化前锁定校准性能上限、收敛到 ≥ 0.8× 目标上限、可复现且有知识沉淀的 SGLang Ascend 服务。

---

## 1. 目标与非目标

### 1.1 目标

给定：

- 模型名/权重目录（目标机器上的 `<weights_path>`；权重缺失时可提供 Hugging Face / ModelScope 等来源与 revision）
- 目标环境（目标 Ascend 主机；已有容器名，或用户授权用于新建隔离容器的镜像；主机地址、SSH 配置、容器名/镜像、挂载由用户提供或从目标配置解析；**默认只把用户指定的模型目录只读挂载进容器，不默认挂载宿主机 `/home`、工作/证据目录或其他用户数据路径**；工具自动挂载的编译器缓存目录如 ccache/compile cache 属于可接受的运行时挂载；**NPU 访问模式**：`shared` 走 HostQueue lease，或 `exclusive` 用户确认独享、无需租约；**NPU 设备默认使用目标机全部可用卡**：新容器映射全部设备，TP/topology/性能上限按全部可见卡计算，除非用户明确要求限制卡数，不得在工作流或脚本中硬编码 TP8/8 卡子集）
- 工作负载与 SLO（输入/输出长度、并发、前缀复用、TTFT/TPOT/吞吐约束、精度验收集）
- 代码仓库（默认 SGLang 主仓 `https://github.com/sgl-project/sglang.git` @ `main`、kernel 仓 `https://github.com/sgl-project/sgl-kernel-npu.git` @ `main`、CANN 算子库 `https://gitcode.com/cann/ops-transformer.git` @ 与目标 CANN 版本匹配的分支（如 9.2.0；无匹配分支才用 master）作为目标容器内运行/编译代码；benchmark 工具链 AISBench benchmark `https://github.com/AISBench/benchmark.git` @ `main` 与 AISBench auto tools `https://github.com/rayn-zzz/aisbench_auto_tools_prefix.git` @ `main` 在目标容器内准备并配置 `config.py`，S3/S5 性能与 prefix-cache 测试必须基于该工具；CANN 知识库 `https://gitcode.com/cann/cannbot-knowledge.git` @ `master` 与 SGLang 知识库 `https://gitcode.com/pengpengR/sglang-kb.git` @ `main` 是给 Codex/agent 检索的只读知识库，**默认克隆/更新在 Codex/协作者所在机器/本地会话工作区（记录 `KB_ROOT`），而不是只放目标容器**；若 Codex 与目标同机则本地路径可在该机；允许用户覆盖 URL/fork/ref；E0 负责拉取/检出或复用干净检出）

工作流自动完成：

0. **E0 环境自举（优先脚本化）**：在全新机器上也可从零开始：初始化时只向用户收集缺失的必要信息（模型、目标机器、镜像或已有容器、权重路径/来源、仓库/ref、可选工作负载与 SLO），不要求用户预装 MindIE-Agent 或手工配置环境；**优先执行 E0 bootstrap 脚本（draft，实机调试验证通过后强制）**，脚本固定完成本机 Python/git/curl/ssh、MindIE-Agent 检查/安装/`doctor`、目标机 SSH 校验/`host add`/`probe`、容器/镜像/挂载/权重/NPU 核对（按需创建需用户授权）、目标容器内 SGLang/kernel/ops-transformer 仓库准备、**AISBench benchmark + `aisbench_auto_tools_prefix` 安装与 `config.py` 生成/验证**、Codex 本机知识库克隆，并输出紧凑 `E0_RESULT.json`；AI 仅在脚本报告 blocker/需要用户决策时介入。脚本未启用时按现有 E0 清单继续。按需下载权重并校验（不覆盖已有 dirty 检出）。任何一项无法在权限内修复则以明确 blocker 结束，不进入后续阶段。
1. **S0 预检**：环境/容器/权重/精度方向/dispatch 可用性检查，查询知识库，估算 `M_fit` 与物理上限，写死门禁阈值。
2. **S1 模型契约与参考源**：读权重目录自带配置/量化描述/tokenizer/chat template/索引与 safetensors header，对照 SGLang/vLLM-Ascend/HF/cannbot-knowledge/算子参考实现，产出 `MODEL_CONTRACT.md`（结构、权重与驱动契约、来源/置信度、适配差距）与 `REFERENCES.md`（多源黄金参考输出、提示、容差计划）；CPU 仿真只作性能先验，不作数值参考。没有独立参考时记录 `G2 unverifiable` 缺口，不阻塞 S2 适配；最迟在 S3 执行 G2 前补独立参考或由用户明确确认接受 unverifiable。
3. **S2 适配**：按契约差距清单完成模型代码/权重加载/配置适配，通过 G1 loader 门。
4. **S3 基线**：按仓库规范写启动脚本，按访问模式启动服务，依次通过 G2 数值、G3 状态/图/投机、G4 serving 门，记录 baseline KPI 与 profile。
5. **S4 性能上限与目标基线（CEILING）**：在模型适配和基线通过后、任何调优开始前，按统一工作负载计算三层性能上限（L0 理论上界、L1 校准后可达成上限、L2 oracle 最佳内核组合上界），结合容量/算力/显存/通信/latency floor、microbench 实测校准与 trace 对账，产出 `PERF_CEILING.md` 并在 `ENDSTATE.md` 锁定 metric、workload digest、precision、topology、目标 KPI/SLO 与 `target_ratio`；无法建立时显式标 `provisional/unavailable` 并请用户记录目标，不伪造数字。
6. **S5 收敛**：profiling → 缺口分解 → L1/L2/L3 分级优化 → 实验台账记录 → 合并重测，直到满足停止条件；`r = achieved / calibrated ceiling`，不得在优化中改写 S4 锁定的上限定义。
7. **S6 交付**：保存报告、脚本、补丁、实验记录；把可复用结论回流本地知识库并做 lint/redact。

### 1.2 非目标

- 不替代模型代码评审和上游 PR 流程；自动产出需经人工复核才能合入主线。
- 不自动重建/删除用户声明的容器，不修改其他用户的进程、容器或共享环境，不升级驱动/CANN。
- 不在没有证据时宣称通过或达标；无法推进时以明确 blocker 结束，而不是伪造成功率。
- 第一版只覆盖**单机 A3 混部**；双机/PD 分离、A5 作为后续扩展，通过同一状态机与门禁定义扩展。
- 当前 SGLang 开箱优先**文本路径**；多模态/视觉塔不作为当前验收范围（2026-12-24 用户确认）。文本路径可使用 `--language-model-only` 等原生开关排除视觉权重，但必须逐项记录排除项与适用边界。

### 1.3 角色与边界

| 角色 | 负责 | 不负责 |
| --- | --- | --- |
| **MindIE-Agent（L2）** | 引擎无关的确定性原语：`check`、`kb`、`sim`、`profiler`、`dbg`/`diag`、`kernel`、`exp`、`workflow`、`remote`/`lease`/`host`/`container`；统一 `--json` 契约 | 不理解 SGLang 语义，不替 SGLang 做判据 |
| **自建薄层（L1）** | SGLang 领域判据、G1–G4 门禁与证据格式、serving harness、脚本规范、SGLang local 知识层、编排状态机（L0） | 不重复实现 MindIE 已经提供的底层解析/执行能力 |
| **Agent / worker** | 模型适配、kernel 重写、瓶颈分析、配置调优等非确定性工作；每项结论有落盘证据 | 不直接改写门禁阈值、不跳过 lease 抢卡、不跨权限操作他人资源 |
| **用户** | 提供模型、目标机器、SLO 与预算；仅在门禁放宽/越权操作/预算终止时确认 | 不需要人工盯守每一轮迭代 |

---

## 2. 分层架构

### 2.1 四层职责

```text
L0 编排层（自建 PM 状态机，skill: npu-model-bringup）
    环境自举（检查/安装 MindIE-Agent、客户端接入、机器注册）
    · 阶段推进 · worker 调度 · 门禁裁决 · 停止裁决
        │ 判据下发 / 证据上报
        ▼
L1 能力模块层（自建薄层：SGLang 特化判据）
    预检 · 知识 · 模型适配 · 启动配置 · 数值验证 · 服务探针
    调试分诊 · 缺口分析 · 优化执行 · 实验台账 · 知识回流 · 资源底座
        │ 确定性执行下沉
        ▼
L2 MindIE-Agent 底座（引擎无关原语）
    check / kb / sim / profiler / dbg+diag / kernel / exp / workflow / remote+lease+host+container
        │ SSH FastLane + 托管 job + lease 自动分卡
        ▼
L3 目标环境（用户指定的 Ascend 主机/容器）
    容器 <container> · N×Ascend（A2/A3/A5）· <weights_root>/<model> · <work_root>/<run_id>/
```

> **命名说明**：`architecture.html` 中 L2 部分按概念模块标注 `workflows`、`coord`、`core`。在 MindIE-Agent v0.2.0 中，对应的实际 CLI 顶层子命令是 `workflow`、`lease` / `host` / `container` / `remote` 等；`coord`、`core` 是内部包名。实施时以 `mindie <subcommand> --help` 为准，并在文档中区分「包模块」与「CLI 子命令」。

### 2.2 L1 能力模块

| 模块 | 自建判据 / 语义 | 使用底座 | 主要产物 |
| --- | --- | --- | --- |
| 预检 | SGLang↔torch_npu↔CANN 兼容矩阵；权重/量化/架构兼容判定；容量 `M_fit` 与物理上限 | `check env/checkpoint`、`sim` | `ENDSTATE.md`、预检表 |
| 知识 | SGLang local 域检索路由；条件匹配判 `apply` / `reference` | `kb`、MCP `kb_query` / `kb_explain`、`cannbot-knowledge` 只读参考 | `CONTEXT.md` 中 pinned refs |
| 模型契约 | 从权重目录自带 config/量化/自带代码/tokenizer/索引+safetensors header 与 SGLang/vLLM/HF/知识库参考，提取结构、权重与驱动契约、来源/置信度、适配差距；规划多源黄金参考与容差；查询已有算子/内核能力 | safetensors header/文件解析、AutoConfig/tokenizer 探测、多源参考实现、`cannbot-knowledge`/`sgl-kernel-npu` 算子检索、目标运行时探测、`mindie kernel`/`profiler inspect-op*` | `MODEL_CONTRACT.md`、`REFERENCES.md`、`OPERATOR_CATALOG.md` |
| 模型适配 | 模型结构/权重加载/配置差异分析与 patch（agent 核心工作） | `remote`（读写/补丁/搜索） | 模型代码 patch、G1 证据 |
| 启动配置 | cookbook / 参考配置 → Ascend flag、并行与 graph 模式选择 | `remote`、`lease` | `serve.sh`、`start.argv` |
| 数值验证 | 参考对齐（logits/输出/精度切片）、阈值预注册 | `remote`、`kernel`（按需） | G2 报告与原始对比 |
| 服务探针 | 真实 tokenizer harness、`/metrics` 判读、TTFT/TPOT 分位、preemption/KV 利用率 | `remote`、`lease` | G4 报告、`trials/<id>/` |
| 性能上限（S4 CEILING） | 统一工作负载与精度/拓扑下的 L0/L1/L2 上限；容量 `M_fit`、compute/memory/communication/latency floor、prefill/decode 分开、MoE top-k、混合量化、DSpark 接受率与 PD 分离；microbench 校准与 trace 对账；锁定目标基线 | `sim ceiling`（仅先验）、`workflow calibrate-stack`、`profiler`/microbench、`remote` | `PERF_CEILING.md`、`ENDSTATE.md` 锁定目标 |
| 调试分诊 | SGLang 错误签名（HCCL、AICPU 算子拒绝、graph capture、OOM、NaN）路由 | `dbg decode-code/triage/exception/sanitize`、`diag` | 分诊记录、修复补丁 |
| 缺口分析 | 基于 S4 锁定的 `PERF_CEILING.md`，做 SGLang 步时 Amdahl 归因：`T_obs = L_compulsory + Δ_core + Δ_outer`；prefill/decode 分开 | `profiler analyze/op-pipe`、`sim reconcile` | `BOTTLENECKS.md` |
| 优化执行 | L1 配置 / L2 使能 / L3 kernel 工单；kernel scaffold→build→verify | `kernel`、`remote`、`lease` | 候选实验、补丁、验收证据 |
| 实验台账 | 单因子对照、serving AB/BA、回滚验收、停止门参数化 | `exp` | 实验记录、promote/rollback 记录 |
| 知识回流 | distill 契约、evidence 诚实性、lint/redact/git 治理 | `kb distill/lint/redact` | local KB 单元、治理报告 |
| 资源底座 | 共享机纪律、独占窗口、lease 与端口/心跳/释放 | `lease`、`remote`、`coord`/`core` | lease 记录、trial 元数据 |

### 2.3 L2 MindIE-Agent 底座对应关系（v0.2.0 核实）

| L2 概念模块 | CLI / 入口 | 在工作流中的用途 |
| --- | --- | --- |
| 检查 | `mindie check env/checkpoint/comm/fabric/preflight` | 零 NPU 产出的环境与权重预检；`checkpoint` 支持 `<target>:<remote_dir>` 远程探测 |
| 知识 | `mindie kb query/explain/distill/sync/lint/redact`、MCP `kb_query`/`kb_explain` | 知识检索、精读、里程碑蒸馏与治理 |
| 仿真 | `mindie sim catalog/ceiling/predict/sweep/compare/reconcile/formula-score` | 物理上限、`M_fit`、拓扑与量化比较；内置 `minimax-m3.1-flash` 模型档案 |
| Profiling | `mindie profiler capture/analyze/bench/inspect-op-abi/export-sim-case` | 远端原地流式分析 msprof、算子热点与 ABI 查询 |
| 诊断 | `mindie dbg decode-code/triage/exception/sanitize/precision/compare-traces/...`、`mindie diag` | CANN/RTS 报错解码、plog 流式分诊、精度与图回放证据 |
| Kernel | `mindie kernel scaffold/init/tile-solve/check/build/jit/verify/overlay` | L3 热点算子工单、构建、验证与零侵入 overlay |
| 实验 | `mindie exp init/record/gate/compare/promote/rollback/journal/factor-contrast` | 候选实验、AB/BA 门禁、Critic 停止裁决与知识晋级 |
| 工作流 | `mindie workflow calibrate-stack/status/resume/reconcile/abort` | 可恢复的硬件栈标定；为 `sim` 提供实测硅片参数 |
| 远端与租约 | `mindie remote ...`、`mindie host/probe/container`、`mindie lease run/acquire/...` | SSH 文件/命令/任务、主机与容器清单、无守护进程 NPU/端口/编译槽位租约 |
| 生命周期/宿主集成 | `mindie install/uninstall/update/doctor/sharing` | E0 安装/宿主接入/健康体检、双槽位升级与回滚、隐私分级 |

**v0.2.0 已确认的限制/缺口（工作流必须显式处理，不能假装通过）：**

- `mindie check env --framework` 目前只接受 `vllm-ascend`；SGLang 的框架特化检查由 L1 自建（通用 env 检查可复用）。
- `kernel` 面向 Direct-ELF / MegaKernel 工单与构建；SGLang 侧 Triton-Ascend / `ascend_ops` 的接入需要验证，不预设底座全覆盖。
- `sim` 的认证档位（`certified_shipping`）需要精确认证覆盖；新模型缺失认证时显式使用 `structural_probe` / `counterfactual_hypothesis` 并标注其证据等级。
- 远端 SSH 在企业代理环境需要 `~/.ssh/config` 的 `ProxyCommand` 等配置，MindIE-Agent 侧才能直接访问 A3（详见试点计划前置条件）。

---

### 2.4 固定流程代码化（脚本化 E0 与测试模板）

为了减少模型上下文和推理消耗，**确定的、可重复的环境步骤不再逐条交给 AI 记忆**，而是沉淀为脚本 + 模板：

- **E0 bootstrap 脚本**：`scripts/e0_bootstrap.py`（draft，先在实机调试验证后再纳入 skill 强制流程；调试通过前保留现有 E0 检查清单作为回退）接收一份 JSON 配置（目标机/容器/权重/仓库/AISBench/知识库路径等），按固定阶段执行并输出紧凑的 `E0_RESULT.json`：
  - `local`：本机 Python≥3.11/git/curl/ssh、MindIE-Agent 检查/安装/`doctor`
  - `host`：SSH 主机校验、`mindie host list/probe/add`
  - `container`：容器/镜像/挂载/设备数/权重/NPU 健康检查（只在显式授权时创建）
  - `repos`：目标容器内 SGLang/kernel/ops-transformer 与 AISBench benchmark/auto-tools 仓库准备
  - `benchmark`：AISBench 安装验证、`config.py` 生成
  - `kb`：Codex 本机知识库仓库准备
  - 支持 `--phase`、`--dry-run`、`--json`；默认只读/幂等，不写密钥、不挂载宿主 `/home`、不重置设备。
  - **AI 只读取紧凑结果**：`status=ok` 直接进入 S0；失败时只针对 `blockers[].step` 给出的具体错误/修复建议处理，不再在上下文中背全部固定步骤。
- **测试脚本模板**（skill `assets/templates/`）：
  - `serve/mix/serve.sh.tpl`：通用 SGLang-Ascend 启动脚本模板；模型/后端专有参数放 `MODEL_ENV_FILE`/`MODEL_ARGS_FILE`，模板只保留通用参数与 `ENABLE_DSPARK/ENABLE_OVERLAP_SCHEDULE/ENABLE_RADIX_CACHE/ENABLE_EPLB/ENABLE_MEGAMOE` 等开关；支持 `SERVE_DRY_RUN=1` 仅打印 argv。
  - `bench/bench_aisbench.sh.tpl`：基于 `aisbench_auto_tools_prefix` + AISBench 的通用压测模板；固定 `MODE=P_ONLY`（输出 1 token、normal 数据集、无前缀 → prefill/TTFT）与 `MODE=D_ONLY`（`prefix_cache`、`repeat_rate=100%`、`prefix_test`、固定前缀 seed、服务 radix cache 开启并校验 100% cache 命中 → decode/TPOT），包含锁、日志、SHA256、metrics 采集、正式输出识别和 `stable_stage` 汇总；支持 `BENCH_DRY_RUN=1`。
  - 两个模板中的占位符由模型/场景配置填充；示例中的 DeepSeek 专有 flag（`dsv4` attention、DeepSeek env、EPLB/MegaMoE DeepSeek 参数等）不进入通用模板，放入模型 profile。
- **模板/脚本调试流程**：模板和 bootstrap 脚本可先在实机（不占 NPU 的 `--dry-run`/环境检查阶段）验证，通过后再把脚本路径写入 skill 的强制 E0 流程；实机调试证据记录在工作目录。

## 3. 状态机与门禁

### 3.1 阶段划分

```text
E0 ENVIRONMENT ─► S0 PREFLIGHT ─► S1 CONTRACT ─► S2 ADAPT ─► S3 BASELINE ─► S4 CEILING ─► S5 CONVERGE ─► S6 DELIVER
      │                │               │              │             │              │               │
      └─ blocker ◄─────┴─ blocker ◄────┴─ 契约/参考缺失 ┴─ 失败分诊 ◄─┴─ G1-G4 失败 ──┴─ 目标未锁定 ◄─┴─ budget/硬件墙/blocked
```

| 阶段 | 进入条件 | 关键动作 | 退出条件 |
| --- | --- | --- | --- |
| **E0 ENVIRONMENT** | `/npu-model-bringup` 启动（新会话/环境可能漂移时必须执行） | 检查 MindIE-Agent 是否存在并 `mindie doctor`；未安装则按官方/源码离线回退路径安装并接入当前客户端；检查/配置 SSH（含代理/主机指纹校验）并 `host add`/`probe`；核对容器、挂载、权重、源码仓库与 NPU/lease 状态 | 所有 E0 检查通过并把环境证据写入 `CONTEXT.md`；否则记录精确检查项/命令输出与修复建议，以 `blocked` 结束 |
| **S0 PREFLIGHT** | E0 通过，用户提供模型/目标/工作负载 | 初始化 `work/<run_id>/` 与状态文件；运行 env/checkpoint 预检与 `sim`；查询知识库；写先工作负载、停止目标与 G2 阈值草案到 `ENDSTATE.md` | 预检通过，或记录明确 blocker 并以 `blocked` 结束 |
| **S1 CONTRACT** | S0 通过 | 读权重目录自带 config/量化描述/自带代码/tokenizer/chat template/索引与 safetensors header；对照 SGLang/vLLM/HF/cannbot-knowledge/算子参考实现；产出 `MODEL_CONTRACT.md`（结构+权重/量化布局+驱动契约+来源/置信度+适配差距）与 `REFERENCES.md`（多源黄金参考输出/提示/容差计划）；检索并产出 `OPERATOR_CATALOG.md`（所需算子 vs 现有 `sgl_kernel_npu`/SGLang/CANN/KB 算子卡/目标镜像运行时能力及内核工单）；准备 G2/G3 参考与阈值草案 | 契约字段都有来源/置信度；算子目录记录候选/约束/可用性与缺口；参考来源与容差计划已记录（无独立参考时记录 `G2 unverifiable` 缺口）；G2 参考决策最迟在 S3 执行 G2 前完成，不阻塞 S2 适配 |
| **S2 ADAPT** | S1 通过 | 按契约差距清单编写模型代码/权重映射/量化加载/配置 patch；CPU 侧单测；同步到目标仓库 | G1 loader 门通过；否则在 S2 内迭代或阻塞 |
| **S3 BASELINE** | G1 通过 | 用 `serve/mix/serve.sh.tpl` 生成启动脚本（按 `scripts/<Model>/serve/mix/` 规范，专有参数进 profile）；按访问模式启动基线服务（`shared` 走 lease，`exclusive` 在授权容器内托管后台作业）；依次执行 G2/G3/G4；失败进入分诊修复回路；记录 baseline KPI 与 profile | G1–G4 全通过，得到基线 KPI 与 trial 证据 |
| **S4 CEILING** | G1–G4 通过 | 在调优前、固定同一 metric/workload digest/precision/topology 下评估 L0/L1/L2 性能上限：容量 `M_fit`、compute/memory/communication/latency floor、prefill/decode 分开；运行目标机 microbench 校准硬件参数并记录 bundle hash/准入档位；用 baseline trace 做 `L_compulsory`/`Δ_core`/`Δ_outer` 对账；写 `PERF_CEILING.md` 并在 `ENDSTATE.md` 锁定 `target_ratio`、目标 KPI/SLO 与更新策略；无法建立时显式标 `provisional/unavailable` 并请用户确认 | `PERF_CEILING.md` 与 `ENDSTATE.md` 目标锁定；否则以 `blocked` 或用户记录的 provisional target 进入 S5 |
| **S5 CONVERGE** | S4 目标锁定（或用户确认 provisional） | **优先复用 MindIE-Agent `mindie-swarm` 作为优化执行引擎**（若当前宿主可用且用户允许；传入已锁定的 `PERF_CEILING`/ENDSTATE/工作负载/G2–G4 回归契约/`target_ratio`/工作目录；不可用时执行内置裁剪版循环）：采集 baseline profile → 缺口分解 → L1/L2/L3 优化 → 回归子集 → AB/BA → 合并重测；每轮更新 `BOTTLENECKS.md` 与实验台账；**性能测试必须使用 `bench/bench_aisbench.sh.tpl` 基于 AISBench，纯 P（`MODE=P_ONLY`、输出 1 token、无前缀）/纯 D（`MODE=D_ONLY`、`prefix_cache` 100% + `prefix_test` + radix cache）分开测，禁止手写 HTTP 压测**；`r = achieved / calibrated ceiling` | 达到停止门（见 3.5）或预算/硬件墙/阻塞 |
| **S6 DELIVER** | 停止裁决完成 | 停服、释放租约、清理临时进程；同步脚本/补丁回仓库；写最终报告；`kb distill` + lint/redact；更新验证记录 | 交付物完整、可复现、无残留进程/租约 |

**S1 CONTRACT 产物要点**：

- `MODEL_CONTRACT.md`：模型身份/文件哈希、模块图（attention/KV/state、MoE、norm/RoPE、多模态塔、spec/dspark）、权重命名与量化方案（W4A8/W8A8/QK/KV 混合条目、packing/scales）、tokenizer/chat template/特殊 token/推荐采样、serving/并行/图约束、未知项与冲突、适配差距清单；**每个关键字段标注来源与置信度**（`authoritative` 权重自带 / `reference-code` 参考实现 / `inferred` 推断 / `unverified` 未验证）
- `REFERENCES.md`：多源参考矩阵（HF/official 实现、vLLM-Ascend/MindIE/其他平台 SGLang、模型自带 best_practice/demo、公开评测集、层/切片 fp32 参考、引擎内部一致性检查），固定确定性提示与 token ids、期望证据类型（logits/logprobs/文本/精度分数）、tokenizer/template hash、按精度区分的容差与 golden 存放位置
- **算子/内核能力目录**（`OPERATOR_CATALOG.md`）：把契约中的必需算子映射到 `sgl-kernel-npu` docs/wrappers/csrc、SGLang 现有 ops、`cannbot-knowledge`（`apis/sgl_kernel_npu/`、`knowledge/ops/**`）、`sglang-kb`（`wiki/算子与编译/**` 等）、CANN `ops-transformer` 算子库（attention/MoE/MC2/GMM/MHC/posembedding 等，使用匹配 CANN 版本的分支）、CANN 内置算子及**目标镜像实际安装的运行时**（源码存在 ≠ 镜像已编译/暴露）；记录 layout/dtype/量化/SKU/ABI 约束、可用性与 kernel 工单，先查已有再写新算子
- **CPU 仿真只作性能先验**：`mindie sim` 不能当数值/正确性 oracle；性能上限也必须结合标定 bundle、实测 microbench/AB 与 trace 交叉验证，具体方法见 3.3（S4 CEILING）
- 没有独立参考源时记录 `G2 unverifiable` 缺口，不阻塞 S2 适配与模型拉起；执行或接受 G2 前必须补独立参考或经用户明确确认接受 unverifiable，不能伪造参考或通过

**PM 约束**：状态文件（`STATE.md`/`CONTEXT.md`/`ENDSTATE.md`/`BOTTLENECKS.md`）只由 PM 写；worker 只写自己的子目录并向 PM 回报摘要 + 产物路径。PM 不持有 NPU lease，不直接执行设备操作。

### 3.2 正确性门 G1–G4

每道门必须产出**可复查的原始证据**（日志、脚本、对比文件、SHA256）与结论；门禁阈值在 S0/S1 CONTRACT 写入 `ENDSTATE.md`，必须在运行 G2 前锁定，不得在测试后回改（确需放宽须用户明确确认并记录）。

| 门 | 名称 | 核心判据 | 必交证据 |
| --- | --- | --- | --- |
| **G1** | Loader / Config | 权重可被正确解析与加载：`model_type`/architecture 被识别；权重键 100% 映射（缺失/多余键为 0 或逐项有说明）；量化格式（如 W4A8）识别正确；模型可完成初始化/构造 | 加载日志、key 映射报告、配置解析输出、CPU 单测结果 |
| **G2** | 数值对齐 | 固定 prompt 切片上 logits/输出与可信参考对齐：记录 max abs/rel error、cosine、top-k/argmax 一致率；无 NaN/Inf；文本输出在确定性配置下可重复；量化误差在预注册阈值内 | 对比脚本、原始张量/统计文件、阈值与实际值、运行参数与 seed |
| **G3** | 状态 / 图 / 投机 | 前缀缓存复用与新鲜请求结果一致；多轮/并发无串扰；若开启 NPU Graph，replay 与 eager 数值/输出一致（或差异有解释与阈值）；若开启投机解码，接受率合理且输出与非投机在容差内一致 | 对比脚本与结果、graph 开关对照、状态 checksum、投机接受率 |
| **G4** | Serving 端到端 | 按模型 cookbook 推荐配置起步（无页面时记录差距并说明偏离）；真实 tokenizer 几何下请求成功；`/health`/`/server_info` 正常；TTFT/TPOT 分位、吞吐、preemption=0、KV 利用率等指标落盘；精度评测使用 `sgl-eval` 并报告所用 harness/设置 | 压测/探针脚本、`/metrics` 前后快照、日志、指标汇总、trial 元数据 |

> **门禁失败处理**：先取报错/日志 → `mindie dbg decode-code` / `triage` / `exception` + KB 错误签名 → 形成假设 → 最小修复 → 从**最早失败的阶段**重跑并保留每次尝试记录。禁止用“先跳过/注释掉检查”的方式过关；任何范围裁剪需用户确认并写入 `STATE.md` 的 `waivers`。

### 3.3 性能上限与目标基线（S4 CEILING，优化前锁定）

S4 CEILING 位于 G1–G4 通过之后、任何性能调优之前。目标是在**固定指标、固定工作负载 digest、固定精度/量化与拓扑**下，先给出可解释、可校准、可复查的性能上限，并锁定为后续优化的停止门基线；禁止先调优、再倒推一个好看的上限。

> **精简流程（快速且准确）**：复用 S3 baseline/契约证据，先按模型主导项算资源包络、再测关键算子；微基准合并为一份脚本，测代表性/主导 shape 与 rank 对称抽检，失败只修受影响用例并重跑；trace 仅作按需诊断，用标准 profiler/msprof 最小采集窗口（代表 rank + 全 rank 计数），不把扰动阈值当锁门条件，也不为追阈值自写 native ACL/msprof C-API 探针；残差按测量不确定性预注册容差并一次对账修正，仍不闭合就记录 gap/`provisional`；profiling 前检查磁盘余量（`15 GiB + 预期输出`）。不要重复重载 16 卡或反复造测量工具。

- **三层上限**（这里的 L0/L1/L2 指性能上限层级，区别于 S5 优化动作的 L1 配置/L2 使能/L3 kernel）：
  - **L0 理论上界**：由模型结构、峰值算力/带宽/互联带宽与工作负载推出的解析上界，假设所有算子满效率、无气泡；用于发现数量级错误，**不作为停止门分母**。
  - **L1 校准后可达成上限（硅片资源包络）**：用目标机峰值型 microbench / 标定 bundle 校准有效 HBM 带宽、Cube/Vector 吞吐、互联带宽/延迟和 launch floor，再按 compulsory 字节/FLOPs/通信量 + 必要串行 floor 组合得到；**不能把当前模型算子耗时直接相加当作 L1**（那会把现有 kernel 低效固化进分母）。**推荐作为 S5 停止门分母**，`r = achieved / L1`。标定 bundle 必须记录 hash、准入档位和误差来源。
  - **L2 oracle 最佳内核组合上界**：逐算子采用目标机实测最优现有实现（或已有最强 kernel 组合）拼出的实际 kernel 组合上限，用于判断"现有实现组合 / 继续改 kernel 还有多少空间"；当前算子耗时组合只作诊断或 L2 输入，不作为 L1。若优化后超过 L1，说明资源包络/overlap 假设有误，必须按 S4 更新策略重开标定，不能静默移动分母。
- **容量与上下界分解**：同一工作负载分别计算 prefill 与 decode 的容量 `M_fit`、compute floor、memory floor、communication floor、latency floor，并显式建模 MoE top-k 激活量、混合量化（如 W4A8/W8A8/QK/V 不同精度）、DSpark 接受率、前缀复用与 PD 分离拓扑等因子。单步上界按 `T_step ≥ max(T_comp, T_mem, T_comm) + T_serial_unavoidable` 估计，容量不足或无法驻留的候选拓扑直接排除。
- **microbench 校准**：在目标镜像/驱动/CANN/PyTorch 版本上实测 HBM 带宽、GEMM（BF16/FP16/INT8/W4A8 等目标精度）、attention prefill/decode、MoE grouped GEMM/dispatch/combine、集合通信、launch/graph replay 开销与 host gap；记录命令、形状、工具版本、原始输出与 SHA256。不得用纸面峰值或其它平台数据替代目标机实测。
- **trace 对账**：尽可能用独立 measurement-only trace trial 校验 `T_obs = L_compulsory + Δ_core + Δ_outer` 残差并记录 profiler 自身开销，避免把 profiled step 当 baseline；trace 是诊断证据，不要求满足某个硬性扰动阈值才能锁定，高扰动 trace 保留作定性参考即可，未校准 baseline + 资源包络 + 计数器/event 也可承担定量闭环；若 `L_compulsory` 与 microbench 估计偏差过大，在有界预算内先复核上限模型/算子形状/精度/覆盖假设并重测，仍无法闭合则记录 gap 并标 `provisional`，不要无限追自定义 profiler 探针。基线 profile 路径、关键计数器和残差结论写入 `PERF_CEILING.md`。
- **完整 L1 准入**：lockable L1 需覆盖 mandatory 算子族的代表性真实 shape/quant ABI 与主导 shape（秩对称/抽检即可，不要求逐层×逐卡笛卡尔积）、cold 路由与字节账本、TP/EP 通信延迟与带宽、host/launch、power/frequency 快照，以及残差闭合（按测量不确定性预注册容差，复杂 MoE/eager 默认约 ≤15% 或明确解释）；覆盖不足做有界修复尝试（如单证据项最多 3 次失败尝试，受时间/磁盘安全余量约束），只有覆盖完整且残差闭合才标 `calibrated_l1`，否则如实标 `provisional/unavailable` 并记录缺口/尝试过程。
- **`mindie sim ceiling` 只作先验**：用于结构级 sanity check、候选拓扑排序和发现模型档案缺口；其认证档位与误差必须标注，不能把仿真数字直接当作锁定上限。`sim` 的预算耗尽/超时/不支持等异常如实记录，不伪造结果。
- **目标锁定**：写 `PERF_CEILING.md` 并更新 `ENDSTATE.md`，锁定 metric、workload digest、precision/quant、topology、baseline KPI 与 profile 路径、硬件/软件快照、L0/L1/L2 或明确缺口、微基准证据与 hash、覆盖矩阵/残差、trace 对账结论、`target_ratio`（默认 0.8）、目标 KPI/SLO、准入档位与更新策略。没有该锁定不得开始 S5（除非用户明确记录 provisional target）。
- **无法评估时**：标 `ceiling: provisional/unavailable`，写清缺失证据（如 `sim` 不支持、无标定 bundle、microbench 失败、工作负载不完整），向用户请求明确的目标/SLO 或接受 provisional 上限并记录决定；不编造数字，不把 provisional `r` 说成校准比值。若用户要求继续，S5 中所有 `r` 必须带 `provisional` 标签。
- **更新策略**：只有在工作负载、精度/量化、拓扑、硬件/软件栈或校准证据发生实质变化时才允许重新打开 S4；每次更新记录原因、旧/新 `PERF_CEILING.md` hash 与审批人，禁止在 S5 中为了凑 `r` 下调上限定义。

### 3.4 性能缺口分解与优化（S5 CONVERGE）

- 使用 S4 在 `PERF_CEILING.md` / `ENDSTATE.md` 锁定的指标、工作负载 digest 与校准上限（L1，或用户确认的 provisional 目标）作为唯一计算口径；不得在 S5 中改变工作负载、精度或拓扑定义。
- 统一在**同一工作负载**上计算收敛比：

```text
r = 实际达成的性能 / 锁定的校准上限对应性能
  = T_ceiling / T_observed（延迟类指标）
  = Throughput_observed / Throughput_ceiling（吞吐类指标）
```

- 缺口按 SGLang 组件分解（prefill 与 decode 分开排序）：

```text
T_obs = L_compulsory + Δ_core + Δ_outer
```

  - `L_compulsory`：不可约的强制计算/访存/通信下界。
  - `Δ_core`：核心算法/数据流低效（冗余访存、未融合、利用率低）。
  - `Δ_outer`：外层调度、dispatch、同步气泡、host 间隙、段间 eager 开销等。

- 优化优先级：
  - **L1 配置**：并行/图模式/块大小/调度/mem fraction 等，成本低、先筛。
  - **L2 使能**：prefix cache、投机解码、PD 分离、KV 量化等框架能力，需与模型语义兼容。
  - **L3 Kernel**：热点算子重写（AscendC / Direct-ELF / Triton-Ascend 等），走 `mindie kernel` 的工单/构建/verify；每次只验证一个可独立归因的改动。
- **与 `mindie-swarm` 的边界**：`mindie-swarm` 是 MindIE-Agent 自带的多 agent 自主优化 swarm（Engine-agnostic 的优化执行协议），适合作为 S5 的优化引擎；但它不覆盖全新机器的 MindIE-Agent 安装/宿主接入/机器注册（E0），也没有 SGLang 模型适配、G1–G4 正确性门与 S4 CEILING 上限锁定。`npu-model-bringup` 保留外层 PM、E0/S1/S2/S3/S4/G1–G4 与最终停止裁决权，在 G1–G4 通过且 S4 目标锁定后把优化阶段交给 `mindie-swarm`（显式传递 `target_ratio`，如默认 0.8，而非其内置默认 0.65，并附上 `PERF_CEILING.md` 与校准 bundle hash）；不可用时回退到本文的裁剪版 S5 循环。
- 实验纪律：每个改动是一个可独立回滚的候选；必须记录源码提交、配置哈希、脚本 SHA256、工作负载 digest；**服务级收益须经 AB/BA + 回滚验收**（`exp factor-contrast`）才可 `promote`。

### 3.5 停止裁决

| 裁决 | 条件 | 产物 |
| --- | --- | --- |
| `stop_converged` | `r ≥ target_ratio`（默认 0.8）且 G1–G4 仍通过、Critic 无未解决高杠杆缺口、剩余缺口有证据说明 | 最终候选 + 完整报告 + 实验记录 |
| `stop_budget` | 用户给定时间/轮次预算耗尽，或主要热点均撞上经验证的硬件物理墙（附计数器/microbench 证据） | 当前最优已验证候选 + 缺口清单 + 继续所需条件 |
| `stop_blocked` | 外部阻塞（缺权重/驱动/算子、权限、机器故障等），无法在权限内继续 | 精确报错、已尝试动作、下一步建议 |
| `stop_interrupted` | 用户中断 | 保留可恢复状态，不丢已通过门禁的证据 |

**防作弊红线**：

- 不得伪造 `r`，不得通过降低工作负载/并发/精度要求凑 `r`；每个 rate/ratio 必须绑定工作负载标签与 digest。
- 不得把仿真值/纸面规格当作实测；若只做了推测性分析，状态标为 hypothesis。
- 未通过的门不得标记为通过；`waivers` 必须记录确认人与范围。

---

## 4. 工作区与产物契约

在目标容器文件系统内选择一个可写工作根 `<work_root>`（容器本地目录，如 `/workspace/bringup/<run_id>` 或容器内 home 下的 `bringup/<run_id>`；**不默认挂载到宿主机**，避免把调试产物持久化到宿主 `/home`；仅当用户显式要求持久化时才按其提供的精确 mount 规格挂载并记录）；为每次运行创建独立目录：

```text
<container-local work_root>/<run_id>/
├── STATE.md            # PM 状态机快照：当前阶段、门禁状态、r、下一步、blockers、waivers
├── CONTEXT.md          # 共享锚点：目标/容器/镜像 digest/源码 commit/模型路径/脚本 sha/KB refs
├── KNOWLEDGE_LOG.md    # 知识检索审计：查询/条件/pinned refs/命中-未命中 + knowledge_gap 条目
├── MODEL_CONTRACT.md   # S1：模型结构/权重量化/驱动契约 + 字段来源与置信度 + 适配差距
├── REFERENCES.md       # S1：多源参考输出矩阵、黄金提示、容差计划与缺口
├── OPERATOR_CATALOG.md # S1/S2/S5：必需算子 vs 可用 API/kernel + 约束 + 缺口/工单
├── PERF_CEILING.md     # S4：L0/L1/L2 上限、容量/compute/memory/通信/latency floor、microbench 校准与 trace 对账、目标锁定
├── ENDSTATE.md         # 锁定：工作负载、SLO、G2 阈值、topology、M_fit、PERF_CEILING 目标、target_ratio
├── BOTTLENECKS.md      # 当前 profile 证据、prefill/decode 缺口分解、候选优化排序
├── trials/<trial-id>/
│   ├── meta.json       # 机器 IP/角色/时区/容器/镜像 ID/源码 commit/脚本哈希/参数/输出路径/退出码
│   ├── serve/          # startup.log、server.pid、start.argv、启动参数快照
│   ├── profiles/       # msprof / trace 摘要或原始路径
│   └── results/        # 数值对比、探针、精度、指标快照
├── reports/
│   ├── gates.md        # G1–G4 逐项结论与证据链接
│   └── final-report.md # 交付总结
└── scripts/            # 本轮实际运行脚本副本（与仓库对应版本 SHA256 一致）
```

**约定**：

- 所有重产物（profile、日志、张量对比）留在目标机器；PM/worker 只把摘要和路径带回上下文。
- 每次试验先落盘 `meta.json`，包含可复现所需的全部身份字段；`serve/start.argv` 从 `/proc/<pid>/cmdline` 原样保存。
- 脚本最终按模型完整名同步回工作区约定的脚本目录（若存在文档/脚本仓库则按其 `scripts/<完整模型名>/` 规范；否则回写用户指定的仓库/目录），并记录 `sha256sum`。

---

## 5. 知识库双源治理

### 5.1 双源与合并语义

- **local 层（自建，git 管理）**：`sglang/bringup/*`（开箱流程蒸馏）、`sglang/npu-contracts/*`（L1 契约）、`sglang/serving/*`（启动/门控 SOP）、`sglang/pitfalls/*`（踩坑与错误签名）。
- **feed 层（MindIE-Agent 上游只读）**：`vllm-ascend/*`、`operators/*`、`infer-core/serving/sglang/*` 等；`kb sync` 原子更新，不碰 local。
- **外部领域参考（Codex/协作者机器本地克隆，E0 准备）**：`cannbot-knowledge`（`https://gitcode.com/cann/cannbot-knowledge.git` @ `master`）与 `sglang-kb`（`https://gitcode.com/pengpengR/sglang-kb.git` @ `main`，wiki/运行环境、推理服务、算子与编译、模型支持矩阵、部署配方、FAQ/环境变量/算子开发等）作为只读 SGLang/Ascend 知识参考，含 `knowledge/model/inference/**/sglang*`、`apis/sgl_kernel_npu/` 与 `wiki/**`；**克隆在 Codex 运行所在机器（`KB_ROOT`），因为它们是给 Codex 检索的，不是目标模型运行依赖**；查询记录路径与 commit，不直接当作 MindIE `kb_query` 单元。
- 查询时透明合并；同一 `unit_id` 下 local 实测结论可覆盖 feed。`conditions`（`framework` / `soc` / `revision` / 模型/量化/runtime）决定单元是 `apply` 还是仅作 `reference`。
- 每次进入 S0 与分诊时检索并精读（一次一个 pinned `refs=["id@REV"]`），将实际使用的单元与 revision 写入 `CONTEXT.md`。
- **检索必须可审计**：每次运行在 `<run_id>/KNOWLEDGE_LOG.md` 记录实际执行的知识库查询/精读、条件、命中/未命中、`ready_to_apply`/缺失条件、克隆知识库/算子仓搜索路径与 commit；只命中邻接/通用卡或完全没有命中时，记录明确 `knowledge_gap` 条目供知识工程改进。不得只凭“查过了”声称有知识，也不得跳过检索。已有缺口汇总见 [validation/knowledge_retrieval_gaps_2026-12-24.md](../validation/knowledge_retrieval_gaps_2026-12-24.md)。

### 5.2 回流规则

- 只有通过门禁或经实机证据验证的结论才能标为实证；未跑实验的推断标记为 hypothesis。
- 交付阶段（S6）用 `mindie kb distill` 生成 local 单元（必填 `conditions`、证据文件路径、根因与修复），执行 `mindie kb lint`、`mindie kb redact` 后再纳入团队共享流程。
- 隐私档位保持 `local-only`（默认）时仅写本地；对外发布需显式授权与脱敏检查。

---

## 6. 资源、安全与权限纪律

1. **目标确认**：每次操作前确认目标 IP/别名、用户声明的容器名（或目标配置默认绑定，不假设固定名称）、镜像 ID、源码 commit 与工作目录；不得按芯片名猜目标。**挂载纪律**：新建隔离容器默认只把用户指定的模型权重目录作为用户数据只读挂载到容器（`<weights_path>:<weights_path>:ro`），不默认挂载宿主机 `/home`、用户 home、工作目录、证据目录或仓库目录；工具自动挂载的编译器/运行时缓存目录（如 ccache/compile cache）可接受，不视为违规；运行状态/证据/仓库克隆均保存在容器本地文件系统，确需保留到宿主机时必须由用户显式提供精确的额外挂载规格并记录。开始服务/评测前先读模型 cookbook（`sglang/docs/cookbook/...`），遵循仓库 `.claude/rules/*`（cookbook-first、sgl-eval、修改组件前必读 skill 等）。
   - **环境自举的权限边界**：E0 允许在本机安装/修复 MindIE-Agent、修改当前用户 PATH/宿主集成、注册目标主机与校验 SSH；密码/口令只能由用户交互输入，绝不写入对话/脚本/日志；不允许为了连通性关闭主机密钥校验；容器创建/重建/删除仍需用户显式授权。
2. **只用个人容器**：不操作他人容器/进程；容器创建、重建、删除需用户显式授权；共享权重只读使用。
3. **NPU 访问纪律**：`shared` 模式下所有 NPU 任务走 `mindie lease run <target> --count N --service-port auto --wait ... --timeout ... -- <cmd>`，长服务用 `--background` 并保留 lease 记录，PM 自身不持租约，任务结束/失败必须释放；`exclusive` 模式（用户确认独享）不要求 lease/HostQueue，在授权容器内以托管后台作业运行并记录 job/pid/log/端口、结束时清理，仍不得碰其他容器/进程。
4. **不破坏共享环境**：不全局 `pip install`/升级 CANN/驱动，不改系统 PATH 和他人目录；编译/缓存放 `$HOME/.cache` 下的约定目录。
5. **破坏性命令先确认**：`rm -rf`、`docker rm`、`pkill` 他人进程等禁止擅自执行；`mindie` 的远端破坏性守卫拒绝时不得绕过。
6. **凭据与隐私**：密钥、token、密码不写入脚本、日志或仓库；`local-only` 模式下控制面不对外发数据。
7. **可观测性**：每次启动/试验有独立目录与日志；失败保留现场证据；结束时确认无残留服务进程和 lease。

---

## 7. 失败与恢复

- **分诊回路**：门禁失败 → 收集报错/日志/退出码 → `mindie dbg`（`decode-code`/`triage`/`exception`/`sanitize`）+ KB 错误签名 → 假设 → 最小修复 → 重跑最早失败门并追加记录。**模型/loader/量化/算子/启动类报错是 S2/S3 适配输入，不是自动 blocker**：先查知识库/源码/算子目录并实现最小适配补丁，再重试；只有真正缺权限/权重/硬件/驱动等外部阻塞，或记录完整适配尝试与预算耗尽后才写 `blocked`。达到单阶段重试/预算上限仍无法推进时，写 `blocked` 并给出可操作建议。
- **恢复（resume）**：新会话先读 `STATE.md`、`CONTEXT.md`，核对目标上实际进程/lease/产物是否与记录一致；从上一次**证据校验通过**的阶段继续，不假设中断前阶段已完成；不重复已通过的昂贵试验。
- **不确定结果**：远端写/命令返回 result unknown 时先对账（读回文件/日志/进程状态）再决定是否重试，避免盲目重放。
- **长任务**：`lease run --background` 或 MindIE 托管 job；SSH 断线不应导致进程被杀（与 `$HOME/logs` 记录保持一致）。

---

## 8. 试点与验收

- **试点实例**：A3 目标机 + 授权容器，模型 `MiniMax-M3.1-Flash-W4A8`（具体机器地址、代理、容器与路径只记录在 [validation/pilot_a3_minimax_m3_1_w4a8.md](../validation/pilot_a3_minimax_m3_1_w4a8.md) 的实例参数中，不应写入通用流程或 skill）。`sglang` 仓库已有 `minimax_m3.py` / `minimax_m3_vl.py` / `minimax_common` / `dspark_minimax.py`，先判断现有实现与 W4A8 权重/配置的差距。
- **已完成的实测**：2026-12-24 在 A3 2.4 + B091 镜像 + 全新隔离容器/Codex 会话上完成基础文本 bring-up：E0/S0/S1/S2(G1) 与 S3 基础文本服务 smoke 跑通，G1=pass、G2=unverifiable、G3/G4 基础范围 pass；产出 4 个最小适配补丁，并验证 TP8 服务响应 `1+1=2` 后干净退出。完整证据、补丁和剩余 gap 见 [validation/basic_bringup_result_2026-12-24.md](../validation/basic_bringup_result_2026-12-24.md)。当前按用户要求只做文本路径，多模态不纳入当前验收。
- **流程本身的验收**（详见 [validation/pilot_a3_minimax_m3_1_w4a8.md](../validation/pilot_a3_minimax_m3_1_w4a8.md)）：
  0. E0 能在未安装 MindIE-Agent 的环境完成安装/接入并输出 `mindie doctor` OK；能完成目标机注册、主机指纹校验、容器/挂载/权重/仓库核对，证据写入 `CONTEXT.md`；
  1. S0 在目标机产出完整 `CONTEXT.md`/`ENDSTATE.md`，预检结论与真实机器一致；
  2. S1 能产出带来源/置信度的 `MODEL_CONTRACT.md` 与多源 `REFERENCES.md`（含独立参考或显式 `G2 unverifiable` 决策）；
  3. S2 能给出差距清单并完成可加载的适配（或其阻塞原因明确）；报错时按适配循环继续修复，不把首个错误当 blocker；
  4. S3 能按访问模式启动服务并通过 G1–G4（失败时能给出真实分诊结论，而不是假通过）；首次拉起使用最小路径（默认/auto KV cache、文本优先、关闭高级特性）；
  5. S4 CEILING 能在优化前产出 `PERF_CEILING.md`（L0/L1/L2 或显式 provisional 缺口、microbench 证据与 trace 对账），并在 `ENDSTATE.md` 锁定 metric/workload/precision/topology/`target_ratio`/目标 SLO；
  6. S5 能在锁定的上限与工作负载上产出 baseline profile、缺口分解与至少一轮有证据的优化/对照；
  7. 中断后能从 `STATE.md` 恢复，不重复已完成门禁；
  8. S6 产出完整报告、同步脚本并生成通过 lint/redact 的 local KB 单元。

---

## 9. 风险与开放问题

| 风险/问题 | 当前处理 |
| --- | --- |
| 本机未装 MindIE-Agent / 无可用 Python>=3.11 / GitCode release 端点返回 HTML 或 404 | E0 先探测 Python 与已有安装；官方安装脚本用 Python 校验内容不是 HTML；发布端点不可用时走仓库源码 clone + `build_release.py` + `install.py --airgap --bundle-dir` 离线安装；隐私 `consent_schema_invalid` 用 `mindie sharing set local-only` 修复；安装后必须复跑 `mindie doctor` |
| 目标机未注册/SSH 代理不通/无可用容器 | E0 配置 `~/.ssh/config` 代理别名、校验主机指纹、`host add`/`probe`；用户给镜像未给容器名时新建唯一命名的隔离容器，不覆盖/重建已有容器；无镜像/容器时向用户追问 |
| 目标镜像自带 dirty 仓库与旧 commit / 仓库缺失 | 保留原 dirty 检出并记录 commit/diff hash，另行 clone 干净的主仓/kernel 仓 `main` 到 `<work_root>/repos/`，通过 `PYTHONPATH` 指向干净检出并记录最终 `sglang.__file__` |
| **已知工具问题**：`mindie container create` 在大量参数/额外挂载时可能生成超过 10 KiB 上限的 provisioning 脚本（`provision_script_too_large`，实测 10682 > 10240 bytes） | 默认只挂载用户指定的模型目录以减少脚本长度；仍超限时精简参数重试，或回退目标侧 `docker create`（保持同样只读模型挂载策略和容器本地工作目录），记录完整命令；详见验证文档 L3 |
| 目标宿主 Python 过旧导致 HostQueue/lease 失败、或 probe 因 FUSE `df` 超时 | E0 仅在 `shared` 模式把 `mindie lease status <alias> --json` 作为门禁；`exclusive` 模式用户确认独享后记录 `lease: not_required` 并跳过。`probe` 超时记录 `probe: degraded` 与证据，用只读 `npu-smi`/容器盘点替代，不伪造成功 |
| **遗留问题**：MindIE-Agent v0.2.0 HostQueue 助手在目标宿主 `python3` 3.9 上因 `str \| None` 语法报 TypeError，导致 `lease status/run` 失败 | 例如 A3 宿主机常见 Python 3.9.9；需宿主提供 ≥3.10/3.11 或上游修复 HostQueue 兼容。当前独享机器用 `exclusive` 模式绕过并记录此遗留问题；共享机器升级宿主/工具前不跳过 lease 门禁 |
| `sim` 对 `minimax-m3.1-flash` 的 A3 认证覆盖不完整或仿真超时 | 先 `sim catalog` / `sim ceiling` 实测；缺失/超时时显式用 `structural_probe`/`counterfactual_hypothesis`，并记录档位；S4 优先用目标机 microbench 与 `calibrate-stack` 校准 L1 上限，`sim` 只作先验；无法校准时标 `provisional/unavailable` 并请用户确认目标 |
| `check env --framework` v0.2.0 仅支持 `vllm-ascend` | SGLang 专用检查由 L1 自建，只复用通用 env 检查 |
| SGLang `/metrics` 与 harness 细节随版本变化 | harness 以目标 commit 源码为准，结果与脚本 SHA256 绑定 |
| `kernel` 底座主要覆盖 Direct-ELF/MegaKernel，与 Triton-Ascend/`ascend_ops` 的衔接待验证 | 第一版 L3 优先走 SGLang 现有算子包与 `ascend_ops`，kernel 底座通过网关门禁使用 |
| A3 机器经 SOCKS5 代理访问，MindIE-Agent 远端工具需配置 ProxyCommand | 试点前置条件中显式配置并 `mindie host add`/`probe` 验证 |
| local KB 的 git 共享工作流尚未完全固化 | 先按 `mindie kb distill` + lint/redact 生成受控 local 单元，仓库同步在 S6 记录 |
| 新模型缺少独立数值参考，或只用 CPU 仿真当参考 | S1 CONTRACT 建多源参考矩阵（HF/vLLM-Ascend/MindIE/其他平台 SGLang/评测集/切片 fp32），记录 tokenizer/template hash 与按精度容差；无参考时标 `G2 unverifiable` 缺口，不阻塞 S2/S3 拉起；执行或接受 G2 前补参考或由用户确认接受 unverifiable；CPU sim 只作性能先验，不作正确性 oracle |
| 权重目录结构/驱动契约与 SGLang 实现不一致（新架构、混合量化、dspark/多模态） | S1 CONTRACT 先产出带来源/置信度的 `MODEL_CONTRACT.md` 与差距清单；S2 按差距适配，禁止跳过契约直接改代码或猜参数 |
| 试点模型口径曾有 `w8a8` / `w4a8` 差异 | 当前实机可用权重为 `W4A8`；以 `W4A8` 为第一轮穿刺，`w8a8` 作为后续对照时重新记录 `conditions` 与阈值 |
