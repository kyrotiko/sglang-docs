# 基于 MindIE-Agent 的 SGLang 新模型全自动开箱工作流设计

**简体中文** · [架构总览](../architecture.html) · [Skill 设计](npu-model-bringup-skill-design.md) · [实机穿刺计划](../validation/pilot_a3_minimax_m3_1_w4a8.md)

> 从模型权重和目标机器出发，交付可复现的文本服务。先改到能正确运行，再按预定次序适配常用特性与融合算子，最后依据 profiling 定向优化。在首 token 和后续 token 延迟约束内追求实测吞吐。

---

## 1. 目标与非目标

### 1.1 目标

给定：

- 模型名/权重目录（目标机器上的 `<weights_path>`；权重缺失时可提供 Hugging Face / ModelScope 等来源与 revision）
- 目标环境：Ascend A3/A5，指定 SSH 目标、运行容器或可信镜像。新容器需用户明确授权特权、host 网络及 IPC；默认只把指定模型目录作为用户数据只读挂载。仅安装或未授权计算时为静态模式。
- 默认负载：GSM8K 16,384 输入、1,024 输出，并发 32 起测。按纯 P、纯 D 两组实验独立检验 TTFT p95 < 6 秒和 TPOT p95 < 20 毫秒。
- 代码仓库（默认 SGLang 主仓 `https://github.com/sgl-project/sglang.git` @ `main`、kernel 仓 `https://github.com/sgl-project/sgl-kernel-npu.git` @ `main`、CANN 算子库 `https://gitcode.com/cann/ops-transformer.git` @ 与目标 CANN 版本匹配的分支（如 9.2.0；无匹配分支才用 master）作为目标容器内运行/编译代码；benchmark 工具链 AISBench benchmark `https://github.com/AISBench/benchmark.git` @ `master` 与 AISBench auto tools `https://github.com/rayn-zzz/aisbench_auto_tools_prefix.git` @ `main` 在目标容器内准备并配置 `config.py`，S3/S4/S5 性能与 prefix-cache 测试必须基于该工具；CANN 知识库 `https://gitcode.com/cann/cannbot-knowledge.git` @ `master` 与 SGLang 知识库 `https://gitcode.com/pengpengR/sglang-kb.git` @ `main` 是给 Codex/agent 检索的只读知识库，**默认克隆/更新在 Codex/协作者所在机器/本地会话工作区（记录 `KB_ROOT`），而不是只放目标容器**；若 Codex 与目标同机则本地路径可在该机；允许用户覆盖 URL/fork/ref；E0 负责拉取/检出或复用干净检出）

工作流自动完成：

0. **E0 环境自举**：无论是用户提供镜像还是已有容器，首个环境操作都由 `scripts/e0/e0_bootstrap.py` 执行。MindIE 负责当前客户端安装、主机注册和设备探测；新容器只使用原生 Docker，先核验再按 ID 启动。脚本同时准备运行仓、AISBench 和本地知识库，输出简短回执。
1. **S1 模型契约与参考源**：直接使用 E0 已核验的权重路径采集配置、量化、tokenizer、分片头和索引，按摘要检索知识库、核对参考实现，产出 `MODEL_CONTRACT.md`、`OPERATOR_CATALOG.md` 和 `REFERENCES.md`。在 `ENDSTATE.md` 中补齐候选拓扑和精度容差；缺少独立参考按 §3.2 处理。
2. **S2 适配**：按契约差距清单完成模型代码/权重加载/配置适配，通过 G1 loader 门。
3. **S3 基线**：启动最小文本服务，检查正确性与状态，分开测量纯 P 和纯 D。
4. **S4 特性适配**：并行拓扑 → Attention/KV → 调度与分块 → NPU 图 → 投机 → 多流与 overlap → 通信与 MoE。按适用性逐项对照。
5. **S5 融合与分析**：复用现成融合 → profiling → 热点优化 → Host 优化 → 显存、批量与并发摸高 → 同口径复测验收。
6. **S6 交付**：保存报告、脚本、补丁、实验记录；把可复用结论回流本地知识库并做 lint/redact。

### 1.2 非目标

- 不替代模型代码评审和上游 PR 流程；自动产出需经人工复核才能合入主线。
- 不自动重建/删除用户声明的容器，不修改其他用户的进程、容器或共享环境，不升级驱动/CANN。
- 不在没有证据时宣称通过或达标；无法推进时以明确 blocker 结束，而不是伪造成功率。
- 单机 A3/A5 共用环境准备流程和脚本样例；A5 实机验证范围以验证记录为准。多机与 PD 分离部署另行验证。
- 当前 SGLang 开箱优先**文本路径**；多模态/视觉塔不作为当前验收范围（2026-12-24 用户确认）。文本路径可使用 `--language-model-only` 等原生开关排除视觉权重，但必须逐项记录排除项与适用边界。

### 1.3 角色与边界

| 角色 | 负责 | 不负责 |
| --- | --- | --- |
| **MindIE-Agent（L2）** | 安装、接入、主机探测、`check`、`kb`、`profiler`、`dbg`、`kernel`、`exp` 与远端作业 | 不决定优化优先级、不接管设备分配 |
| **自建薄层（L1）** | SGLang 领域判据、G1–G4 门禁与证据格式、serving harness、脚本规范、SGLang local 知识层、编排状态机（L0） | 不重复实现 MindIE 已经提供的底层解析/执行能力 |
| **Agent / worker** | 执行一个特性或算子的适配、测试、取证和回退 | 不越过授权、改阈值或替 PM 宣布整体通过 |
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
    环境自举 · 知识 · 模型适配 · 启动配置 · 数值验证 · 服务探针
    调试分诊 · 缺口分析 · 优化执行 · 实验台账 · 知识回流 · 资源底座
        │ 确定性执行下沉
        ▼
L2 MindIE-Agent 底座（引擎无关原语）
    check / kb / profiler / dbg+diag / kernel / exp / remote
        │ SSH + 远端托管作业
        ▼
L3 目标环境（用户指定的 Ascend 主机/容器）
    容器 <container> · N×Ascend（A3/A5）· <weights_root>/<model> · <work_root>/<run_id>/
```

### 2.2 L1 能力模块

| 模块 | 自建判据 / 语义 | 使用底座 | 主要产物 |
| --- | --- | --- | --- |
| 环境自举 | E0 核验镜像栈、设备与权重目录，记录实际导入来源 | `host/probe`、原生 Docker、目标实测 | 环境清单与运行上下文 |
| 知识 | SGLang local 域检索路由；条件匹配判 `apply` / `reference` | `kb`、MCP `kb_query` / `kb_explain`、`cannbot-knowledge` 只读参考 | `CONTEXT.md` 中 pinned refs |
| 模型契约 | 从权重目录自带 config/量化/自带代码/tokenizer/索引+safetensors header 与 SGLang/vLLM/HF/知识库参考，提取结构、权重与驱动契约、来源/置信度、适配差距；规划多源黄金参考与容差；查询已有算子/内核能力 | safetensors header/文件解析、AutoConfig/tokenizer 探测、多源参考实现、`cannbot-knowledge`/`sgl-kernel-npu` 算子检索、目标运行时探测、`mindie kernel`/`profiler inspect-op*` | `MODEL_CONTRACT.md`、`REFERENCES.md`、`OPERATOR_CATALOG.md` |
| 模型适配 | 模型结构/权重加载/配置差异分析与 patch（agent 核心工作） | `remote`（读写/补丁/搜索） | 模型代码 patch、G1 证据 |
| 启动配置 | cookbook 与实测适配参数、端口、全卡拓扑 | 远端托管作业 | 服务脚本、PID 与日志 |
| 数值验证 | 参考对齐（logits/输出/精度切片）、阈值预注册 | `remote`、`kernel`（按需） | G2 报告与原始对比 |
| 服务测量 | 官方 AISBench 分测、逐条长度与缓存、p95 和全程吞吐 | 脚本、服务计数器 | 原始 total、独立 stable、请求明细 |
| 常用特性 | 并行与缓存、调度、图、投机、多流、通信及适用的 MoE 优化 | 代码、设备探针 | 特性开关、回退、对照 |
| 调试分诊 | SGLang 错误签名（HCCL、AICPU 算子拒绝、graph capture、OOM、NaN）路由 | `dbg decode-code/triage/exception/sanitize`、`diag` | 分诊记录、修复补丁 |
| 算子复用 | CANN 官方 / 模型厂商优先，核实实际分发 | 算子目录和目标运行时 | 可用性、数值、吞吐 |
| 热点优化 | 复用后再定位热点，按证据开发必要的融合 | profiler、kernel | 瓶颈和补丁 |
| 实验台账 | 同负载对照、质量与回滚、延迟达标下的吞吐排序 | exp | 每组原始结果、达标判定 |
| 知识回流 | distill 契约、evidence 诚实性、lint/redact/git 治理 | `kb distill/lint/redact` | local KB 单元、治理报告 |
| 资源 | 授权范围、设备与端口核验、进程归属和清理 | 原生 Docker、远端作业 | 容器 ID、PID、端口与设备状态 |

### 2.3 L2 MindIE-Agent 底座对应关系（v0.2.0 核实）

| L2 概念模块 | CLI / 入口 | 在工作流中的用途 |
| --- | --- | --- |
| 辅助诊断 | `mindie check env`、`mindie check checkpoint` | 仅在排查具体环境或权重疑点时使用，不作为开箱前置条件或加载成功证据 |
| 知识 | `mindie kb query/explain/distill/sync/lint/redact`、MCP `kb_query`/`kb_explain` | 知识检索、精读、里程碑蒸馏与治理 |
| Profiling | `mindie profiler capture/analyze/inspect-op-abi` | S1 查 ABI；S5 复用现成实现后采集和分析 |
| 诊断 | `mindie dbg decode-code/triage/exception/sanitize/precision/compare-traces/...`、`mindie diag` | CANN/RTS 报错解码、plog 流式分诊、精度与图回放证据 |
| Kernel | `mindie kernel scaffold/init/tile-solve/check/build/jit/verify/overlay` | L3 热点算子工单、构建、验证与零侵入 overlay |
| 实验 | `mindie exp record/compare/factor-contrast` | 记录受控比较和回退 |
| 远端 | `mindie remote ...`、`mindie host/probe` | 注册、核验、托管作业与状态核对；容器创建只走原生 Docker |
| 生命周期/宿主集成 | `mindie install/uninstall/update/doctor/sharing` | E0 安装/宿主接入/健康体检、双槽位升级与回滚、隐私分级 |

**v0.2.0 已确认的限制/缺口（工作流必须显式处理，不能假装通过）：**

- `mindie check env --framework` 目前只接受 `vllm-ascend`；SGLang 的框架特化检查由 L1 自建（通用 env 检查可复用）。
- `kernel` 面向 Direct-ELF / MegaKernel 工单与构建；SGLang 侧 Triton-Ascend / `ascend_ops` 的接入需要验证，不预设底座全覆盖。
- 远端 SSH 在企业代理环境需要 `~/.ssh/config` 的 `ProxyCommand` 等配置，MindIE-Agent 侧才能直接访问 A3（详见试点计划前置条件）。

---

### 2.4 环境自举与脚本样例

**环境安装交给脚本，服务和压测命令由 Agent 直接编写。** E0 安装流程固定；S3 以后以一份启动和两份独立压测 Shell 样例为起点，按模型和特性改副本。配置就在实跑脚本中，不要求另写场景文件。Agent 直接核对 AISBench 官方结果和逐条请求明细。样例随 SGLang 仓的 `.agents/skills/npu-model-bringup/assets/` 分发。

| 时机 | 输入 | 脚本负责 | 交给 AI |
| --- | --- | --- | --- |
| E0 | 私有配置：平台、SSH 别名、访问模式、镜像或已有容器、权重和工作目录 | `scripts/e0/e0_bootstrap.py` 统一校验输入、调度六个任务并汇总证据 | 只看状态、失败步骤和结果路径，保留 `E0_RESULT.json` 和新容器的 `E0_CONTAINER.json` |
| S1 | E0 权重目录、独立试验目录 | `scripts/s1/collect.py` 在目标容器采集配置、量化层段、分片头与索引、提示词和 token ID | 先读 `summary.json`，按问题查证据。核对实际加载器和驱动方式，判断适配差距和参考可信度 |
| S1–S5 | 已知公开的架构或特性词 | `scripts/lookup_prs.py` 查官方 SGLang 或 NPU 算子仓。GitHub 不可用或未命中时直接查本地 `git log`，仅本地模式不联网 | 从[首批适配与后续修复](../learn/npu_bringup_pr_survey_2026-12-26.md)提炼边界测试。优先用已有完整历史，浅克隆缺少记录时继续核对固定版本源码和本地知识库 |
| S3 | E0 回执、cookbook、模型与压测契约 | `assets/serve/serve.sh` 与 `assets/bench/` 下的纯 P、纯 D 两份 C32 脚本分别提供实跑样例 | 在独立副本直接改路径、拓扑、后端、端口和负载，保存实际启动脚本、纯 P 和纯 D 脚本并验证 |
| S4/S5 | 同一负载、基线与单项变更 | 沿用基线脚本，按试验改副本，冻结语料、逐条验证和延迟判据 | 核实实际生效、质量、回滚和收益 |

**一个 Python 入口，六个按职责命名的 Shell 任务。** 下面的任务与 `--phase` 一一对应，AI 不逐个执行；失败时只处理回执指向的步骤。

| 阶段 | 文件（相对 `scripts/e0/`） | 工作范围 |
| --- | --- | --- |
| local | `install_mindie.sh` | 在协调端安装当前客户端并复核 doctor |
| host | `setup_host.sh` | 核实 SSH、注册并探测目标机，记录健康情况和繁忙设备 |
| container | `create_container.sh` | 在目标宿主机核验或创建容器，核对设备、权重和镜像内运行时 |
| repos | `prepare_repos.sh` | 准备 SGLang、kernel、CANN 对应版本算子库以及两份 AISBench 仓库，支持协调端中转 |
| benchmark | `prepare_aisbench.sh` | 生成私有配置和 CLI、按目标架构补齐依赖、只验证入口，不发压 |
| kb | `prepare_kb.sh` | 两份知识库只放在协调端，校验内容和版本 |

**A3 和 A5 共用同一流程。** 平台声明、实机型号、设备清单和镜像标记分开核验。以实际设备数做拓扑、以物理卡数做单卡吞吐归一化，不推断每卡 die 数。A5（950 系列）新建容器及启动脚本设置 `ASCEND_USE_FIA=1`；A3 不自动注入此设置。创建前检查 Docker 数据目录（至少 1 GiB 可用，仅为准备步骤下限）和共享权重挂载，不能用共享盘余量代替 Docker 盘余量。镜像、权重、共享盘和代理由调用环境给出，不把试点机器的值作为默认值。

**新建与复验。** 若镜像的 `LD_LIBRARY_PATH` 把 `devlib/device` 放在已有的驱动 HAL 目录之前且挂载源包含真实驱动库，仅为新容器调整搜索顺序。回执记录实际加载的 `hal_library`，仍须以运行时计数和映射一致为准。不修改镜像、宿主驱动或已有容器，不在宿主转储环境。算子仓优先选择与容器 CANN 同名的分支；上游未提供时记录实际 `master` 引用及提交。保留原始完整回执和创建绑定，离线复验按同一容器、镜像、CANN、路径及来源确认引用和提交，不能把缺少版本分支的浅克隆当作上游没有该版本的证明。见 [A5 实测与复验](../validation/e0_bootstrap_2026-12-26.md)。

新建容器仅对用户明确授权的可信镜像使用原生 Docker，参考 [手动创建脚本](../../../scripts/create_container.sh) 的设备枚举、镜像核验及 `--privileged --network host --ipc host`。特权容器不是安全沙箱。不挂整个 `/mnt`、用户 HOME 或权重根目录，不重建或删除旧容器。只有 `--apply` 准备缺失资源，核验和预演不创建。PM 复用 `phase=all, status=ok` 回执，初始化运行目录并记录运行上下文。若只请求环境准备，到此停止；否则直接进入 S1。

## 3. 状态机与门禁

### 3.1 阶段划分

```text
E0 ENVIRONMENT → S1 CONTRACT → S2 ADAPT → S3 BASELINE
    → S4 FEATURES → S5 FUSION & PROFILE → S6 DELIVER
```

S3 完成基础服务验证并记录初始实测值。S4 和 S5 的先后顺序由工作流规定，Agent 负责具体实现与回退。每项按「假设与适用条件 → 最小改动 → 功能与数值验证 → 同负载实测 → 保留或回退」执行。失败的独立项保留下一步，不阻塞其他可执行对照。`stop_after` 到界即停。恢复旧任务时按已验证产物重新定位，不按同名阶段直接跳转。

### 3.2 正确性门 G1–G4

每道门必须产出**可复查的原始证据**（日志、脚本、对比文件、SHA256）与结论；初始化确定负载和延迟要求，S1 补齐精度参考与阈值并写入 `ENDSTATE.md`，必须在运行 G2 前锁定，不得在测试后回改（确需放宽须用户明确确认并记录）。

| 门 | 名称 | 核心判据 | 必交证据 |
| --- | --- | --- | --- |
| **G1** | Loader / Config | 权重可被正确解析与加载：`model_type`/architecture 被识别；权重键 100% 映射（缺失/多余键为 0 或逐项有说明）；量化格式（如 W4A8）识别正确；模型可完成初始化/构造 | 加载日志、key 映射报告、配置解析输出、CPU 单测结果 |
| **G2** | 数值对齐 | 固定 prompt 切片上 logits/输出与可信参考对齐：记录 max abs/rel error、cosine、top-k/argmax 一致率；无 NaN/Inf；文本输出在确定性配置下可重复；量化误差在预注册阈值内 | 对比脚本、原始张量/统计文件、阈值与实际值、运行参数与 seed |
| **G3** | 状态 / 图 / 投机 | 按启用路径对比整段与分块、前缀命中与新请求、跨页前后、并发与槽位复用。图覆盖未满批及空闲 rank。投机部分接受或拒绝后，与已提交前缀逐 token 重放核对状态和下一 token | 记录容差、状态校验、图回放与回退、接受率与接受长度。内部一致性不能替代 G2 |
| **G4** | Serving 端到端 | 按模型 cookbook 推荐配置起步（无页面时记录差距并说明偏离）；真实 tokenizer 几何下请求成功；`/health`/`/server_info` 正常；TTFT/TPOT 分位、吞吐、preemption=0、KV 利用率等指标落盘；精度评测使用 `sgl-eval` 并报告所用 harness/设置 | 压测/探针脚本、`/metrics` 前后快照、日志、指标汇总、trial 元数据 |

> **门禁失败处理**：先取报错/日志 → `mindie dbg decode-code` / `triage` / `exception` + KB 错误签名 → 形成假设 → 最小修复 → 从**最早失败的阶段**重跑并保留每次尝试记录。禁止用“先跳过/注释掉检查”的方式过关；任何范围裁剪需用户确认并写入 `STATE.md` 的 `waivers`。

无独立数值参考时标记 G2 为 `unverifiable`，可继续基础适配与基线；在用户明确接受该缺口前不进入优化，不把接受写成数值通过。

### 3.3 S4 常用性能特性适配

以实测基线为对照，优先查实际运行版本的 SGLang 官方调优资料，再用协调端两份知识库、MindIE KB、源码和目标运行时核实适用条件。文档缺项不等于不支持；相近模型的配方只作候选。每项都要证明确实执行，不能只记录开关。不支持或未启用时先定位差距并做最小适配；确认缺权重、硬件不适用或已实测不可用时，记录证据、影响和下一步，保留其他可运行路径。

| 顺序 | 适配方向 | 关键验证 |
| --- | --- | --- |
| 1 | 并行拓扑 | 同一设备集合和负载，按模型核对 TP、独立副本、Attention DP、EP，长输入按需试 CP。记录实际分组、显存余量和 P/D 实测值；选定后建立新对照 |
| 2 | Attention 与 KV/状态缓存 | 分别核实 P、D 实际后端、分页、布局和前缀复用，验证命中、回退和输出一致性。不擅改注意力语义、窗口或精度 |
| 3 | 调度与批处理 | 固定客户端并发，分开试分块预填充和准入限制。核对每个 rank 实际分块、批量、排队、抢占、TTFT 与显存峰值 |
| 4 | NPU 图 | 先 decode 后按支持情况试 prefill。按实际批量和对齐要求选择图档位，验证捕获、回放、回退、填充、显存与数值 |
| 5 | 投机推理 | 用兼容方案与非投机对照，核实提议、验证、提交、拒绝回滚、输出一致性、接受长度和纯 D 收益。拓扑或投机深度变化后复核图档位与通信容量 |
| 6 | 多流与 overlap | 独立测试调度、拷贝、通信与计算重叠，适用时再试共享专家重叠。检查流依赖、缓冲区生命周期、图兼容和并发正确性，不以投机为前提 |
| 7 | 通信与 MoE | 多卡先比较集合通信路径。仅路由专家模型再验证分发、合并、缓冲容量；专家负载实测不均时才试 EPLB 与冗余专家，在同一 EP 拓扑比较开关、迁移成本和收益 |

S4 把已验证的可运行配置、对照结果、回退方式和未解决项交给 S5。未满足延迟条件的配置可以用于定位问题，不可当作达标交付。

### 3.4 S5 融合、分析与实测择优

1. **复用融合算子**：优先 CANN 官方或模型厂商的实现。对照安装版本、ABI、形状、布局、精度和量化补偿，补接入层，验证实际分发、数值、服务收益和回退。
2. **采集 profiling**：在已验证的组合上分开采集短 P/D 窗口，在 `BOTTLENECKS.md` 记录关键路径、形状、开销和证据。不要累加重叠区段。缺少完整命中证据的 D 只作诊断。
3. **定向优化热点**：现成实现未覆盖且热点明确时，再开发融合算子或改调度。验证边界、数值、回退，关闭 profiling 复测。S2 正确性修复不受此顺序限制。
4. **优化 Host**：仅在有 CPU 侧瓶颈证据时，检查分词与反分词、进程亲和性、元数据准备和同步等待。只调整授权范围内的服务，不改宿主全局设置。
5. **显存、批量与并发摸高**：按最终图、投机和通信缓冲开销复核 KV 余量、最大运行请求数和批量。固定服务配置后再改变客户端并发，区分提交、准入和设备实际批量。
6. **复测验收**：按 §3.5 核对相同负载下的收益、质量与回退，记录各阶段最佳达标点和联合可行点。没有可行点时按未达标交付，不放宽要求。

### 3.5 延迟约束下的吞吐择优

| 测试 | 每条正式请求 | 严格条件 | 比较指标 |
| --- | --- | --- | --- |
| 纯 P | 输入 16,384，输出 1，关闭 radix，缓存 0 | 首 token 延迟 TTFT p95 < 6,000 ms | 输入 token/s |
| 纯 D | 输入 16,384，输出 1,024，开启 radix，预热后命中 16,384 | 首 token 后每个输出 token 的平均耗时 TPOT p95 < 20 ms | 输出 token/s |

- 官方 AISBench total 为主，stable 复用同一结果。用每条请求计算延迟，再对全体请求按线性插值取 p95，不先四舍五入。等于门槛不合格。任一请求失败、缓存不符、缺证据或正式窗口发生运行时编译，均不能用于晋级。保留原始失败结果。
- 以并发 32、64 条请求为起点。比较并行拓扑时固定设备集合、输入、采样、精度、并发和请求数，只改变切分方案及必需的配套项；后续特性在选定的同一拓扑、同一负载下对照。若用户未固定并发，超标先向下找可行点，达标后向上探测、在临界区间细化；更大并发需要更多请求时建立新比较组并重测对照。单独保留 C32 数据，不以降并发冒充 C32 达标。
- 分别保存 P 与 D 各自达标的最高吞吐；联合推荐必须同配置同并发、两阶段均过线（允许各自的输出和缓存测试设置）。两项吞吐不可相加。若存在取舍，只保留没有被其他达标配置同时超越的组合，报告权衡。精度、复读与回退不通过不得晋级。
- 每个方向用基线/候选交替顺序 AB/BA 复测和回滚确认。完成固定方向、热点验证及有效并发搜索后，无可复现收益即可结束；若没有可行点，给最接近的诊断结果、超标项及下一验证，不宣称达标或全局最优。保留用户显式停止或外部阻塞的原因。

## 4. 工作区与产物契约

在目标容器文件系统内选择一个可写工作根 `<work_root>`（容器本地目录，如 `/workspace/bringup/<run_id>` 或容器内 home 下的 `bringup/<run_id>`；**不默认挂载到宿主机**，避免把调试产物持久化到宿主 `/home`；仅当用户显式要求持久化时才按其提供的精确 mount 规格挂载并记录）；为每次运行创建独立目录：

```text
<container-local work_root>/<run_id>/
├── STATE.md            # PM 状态机快照：当前阶段、门禁状态、在途作业、下一步、blockers、waivers
├── CONTEXT.md          # 共享锚点：目标/容器/镜像 digest/源码 commit/模型路径/脚本 sha/KB refs
├── KNOWLEDGE_LOG.md    # 知识检索审计：查询/条件/pinned refs/命中-未命中 + knowledge_gap 条目
├── MODEL_CONTRACT.md   # S1：模型结构/权重量化/驱动契约 + 字段来源与置信度 + 适配差距
├── REFERENCES.md       # S1：多源参考输出矩阵、黄金提示、容差计划与缺口
├── OPERATOR_CATALOG.md # S1/S2/S4/S5：必需算子 vs 可用 API/kernel + 约束 + 缺口/工单
├── ENDSTATE.md         # 工作负载、延迟分位与严格阈值、质量要求、拓扑与并发搜索范围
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
- 在 S1 采集后、失败分诊和选择调优项时检索并精读（一次一个 pinned `refs=["id@REV"]`），将实际使用的单元与 revision 写入 `CONTEXT.md`。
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
3. **NPU 访问纪律**：仅安装、检查或授权不明确时 `static-only`，不运行计算。授权后采用 `direct`，启动前核对全部设备健康与占用、容器、端口、脚本和工作目录，冲突时等候或做 CPU 工作。只操作授权容器中的本次服务。
4. **不破坏共享环境**：不全局 `pip install`/升级 CANN/驱动，不改系统 PATH 和他人目录；编译/缓存放 `$HOME/.cache` 下的约定目录。
5. **破坏性命令先确认**：`rm -rf`、`docker rm`、`pkill` 他人进程等禁止擅自执行；`mindie` 的远端破坏性守卫拒绝时不得绕过。
6. **凭据与隐私**：密钥、token、密码不写入脚本、日志或仓库；`local-only` 模式下控制面不对外发数据。
7. **可观测性**：每次启动与压测有独立目录、作业 ID、PID、进程组和端口记录。保留失败现场，结束时只停止本轮服务，确认设备和端口无残留。

---

## 7. 失败与恢复

- **分诊回路**：门禁失败 → 收集报错/日志/退出码 → `mindie dbg`（`decode-code`/`triage`/`exception`/`sanitize`）+ KB 错误签名 → 假设 → 最小修复 → 重跑最早失败门并追加记录。**模型/loader/量化/算子/启动类报错是 S2/S3 适配输入，不是自动 blocker**：先查知识库/源码/算子目录并实现最小适配补丁，再重试；只有真正缺权限/权重/硬件/驱动等外部阻塞，或记录完整适配尝试与预算耗尽后才写 `blocked`。达到单阶段重试/预算上限仍无法推进时，写 `blocked` 并给出可操作建议。
- **恢复**：优先读短状态，核对原作业、实际进程和产物；上一次返回不明时不得重复投递。
- **不确定结果**：远端写/命令返回 result unknown 时先对账（读回文件/日志/进程状态）再决定是否重试，避免盲目重放。
- **长任务**：直接托管远端作业，保存真实退出码、验收结论和回收记录。等待命令返回成功不等于作业或指标通过。

---

## 8. 试点与验收

- **试点实例**：A3 目标机 + 授权容器，模型 `MiniMax-M3.1-Flash-W4A8`（具体机器地址、代理、容器与路径只记录在 [validation/pilot_a3_minimax_m3_1_w4a8.md](../validation/pilot_a3_minimax_m3_1_w4a8.md) 的实例参数中，不应写入通用流程或 skill）。`sglang` 仓库已有 `minimax_m3.py` / `minimax_m3_vl.py` / `minimax_common` / `dspark_minimax.py`，先判断现有实现与 W4A8 权重/配置的差距。
- **已完成的实测**：2026-12-24 在 A3 2.4 + B091 镜像 + 全新隔离容器/Codex 会话上完成基础文本 bring-up：从环境准备、模型契约、S2(G1) 到 S3 基础文本服务 smoke 跑通，G1=pass、G2=unverifiable、G3/G4 基础范围 pass；产出 4 个最小适配补丁，并验证 TP8 服务响应 `1+1=2` 后干净退出。完整证据、补丁和剩余 gap 见 [validation/basic_bringup_result_2026-12-24.md](../validation/basic_bringup_result_2026-12-24.md)。当前按用户要求只做文本路径，多模态不纳入当前验收。
- **流程本身的验收**（详见 [validation/pilot_a3_minimax_m3_1_w4a8.md](../validation/pilot_a3_minimax_m3_1_w4a8.md)）：
  0. E0 能在未安装 MindIE-Agent 的环境完成安装/接入并输出 `mindie doctor` OK；能完成目标机注册、主机指纹校验、容器/挂载/权重/仓库核对，证据写入 `CONTEXT.md`；
  1. S1 直接复用 E0 清单并补齐 `ENDSTATE.md`，产出带来源/置信度的 `MODEL_CONTRACT.md` 与多源 `REFERENCES.md`（含独立参考或显式 `G2 unverifiable` 决策）；
  2. S2 能给出差距清单并完成可加载的适配（或其阻塞原因明确）；报错时按适配循环继续修复，不把首个错误当 blocker；
  3. S3 能按访问模式启动服务并通过 G1–G4（失败时能给出真实分诊结论，而不是假通过）；首次拉起使用最小路径（默认/auto KV cache、文本优先、关闭高级特性）；
  4. S4 逐项记录常见特性的启用证据、最小适配、质量、回退和实测结果；
  5. S5 先复用官方/厂商融合实现，后采集 profiling，按证据完成热点和 Host 优化、容量摸高与复测验收；
  6. S6 产出完整报告、同步脚本并生成通过 lint/redact 的 local KB 单元。

中断后能从 `STATE.md` 恢复，不重复已完成门禁。

---

## 9. 风险与开放问题

| 风险/问题 | 当前处理 |
| --- | --- |
| 本机未装 MindIE-Agent / 无可用 Python>=3.11 / GitCode release 端点返回 HTML 或 404 | E0 先探测 Python 与已有安装；官方安装脚本用 Python 校验内容不是 HTML；发布端点不可用时走仓库源码 clone + `build_release.py` + `install.py --airgap --bundle-dir` 离线安装；隐私 `consent_schema_invalid` 用 `mindie sharing set local-only` 修复；安装后必须复跑 `mindie doctor` |
| 目标机未注册/SSH 代理不通/无可用容器 | E0 配置 `~/.ssh/config` 代理别名、校验主机指纹、`host add`/`probe`；用户仅给镜像时确认特权和 host 网络/IPC 授权后创建唯一命名的容器，不覆盖/重建已有容器；无镜像/容器时向用户追问 |
| 目标镜像自带 dirty 仓库与旧 commit / 仓库缺失 | 保留原 dirty 检出并记录 commit/diff hash，另行 clone 干净的主仓/kernel 仓 `main` 到 `<work_root>/repos/`，通过 `PYTHONPATH` 指向干净检出并记录最终 `sglang.__file__` |
| 创建时受工具预检或脚本大小限制 | 创建容器只使用原生 Docker，不再经 MindIE 创建或回退到其创建接口。只读挂载指定模型目录和必需的 Ascend 运行时文件；历史问题记录仍供工具开发者参考。 |
| 主机探测超时或占用信息不完整 | 先复核 SSH、设备、磁盘挂载与进程状态；确认安全前不执行计算 |
| `check env --framework` v0.2.0 仅支持 `vllm-ascend` | SGLang 专用检查由 L1 自建，按需参考通用诊断结果 |
| SGLang `/metrics` 与 harness 细节随版本变化 | harness 以目标 commit 源码为准，结果与脚本 SHA256 绑定 |
| `kernel` 底座主要覆盖 Direct-ELF/MegaKernel，与 Triton-Ascend/`ascend_ops` 的衔接待验证 | 第一版 L3 优先走 SGLang 现有算子包与 `ascend_ops`，kernel 底座通过网关门禁使用 |
| A3 机器经 SOCKS5 代理访问，MindIE-Agent 远端工具需配置 ProxyCommand | 试点前置条件中显式配置并 `mindie host add`/`probe` 验证 |
| local KB 的 git 共享工作流尚未完全固化 | 先按 `mindie kb distill` + lint/redact 生成受控 local 单元，仓库同步在 S6 记录 |
| 缺少独立数值参考 | 参考源、门禁与已确认例外见 §3.2；CPU 性能仿真不能替代数值参考 |
| 权重目录结构/驱动契约与 SGLang 实现不一致（新架构、混合量化、dspark/多模态） | S1 CONTRACT 先产出带来源/置信度的 `MODEL_CONTRACT.md` 与差距清单；S2 按差距适配，禁止跳过契约直接改代码或猜参数 |
| 试点模型口径曾有 `w8a8` / `w4a8` 差异 | 当前实机可用权重为 `W4A8`；以 `W4A8` 为第一轮穿刺，`w8a8` 作为后续对照时重新记录 `conditions` 与阈值 |
