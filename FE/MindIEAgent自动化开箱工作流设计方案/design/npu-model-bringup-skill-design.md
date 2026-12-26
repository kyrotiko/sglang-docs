# `npu-model-bringup` Skill 设计

**简体中文** · [架构总览](../architecture.html) · [总体设计](mindie_bringup_workflow_design.md) · [实机穿刺计划](../validation/pilot_a3_minimax_m3_1_w4a8.md)

> 实现位置：`sglang/.agents/skills/npu-model-bringup/`（当前工作区 `.claude/skills/npu-model-bringup` 已挂接）。Skill 只负责 L0 编排；具体判据与底座映射见[总体设计](mindie_bringup_workflow_design.md)。

---

## 1. 定位与触发

- **名称**：`npu-model-bringup`。
- **调用方式**：显式 `/npu-model-bringup`（frontmatter `disable-model-invocation: true`，避免普通对话误触发）。
- **职责**：作为 Bring-up PM，执行「环境自举 E0 → 预检 → 模型契约 → 适配 → G1–G4 → 性能上限评估与目标锁定（S4 CEILING）→ 性能收敛 → 交付/回流」完整状态机；按热点/瓶颈调度 worker；维护 `STATE.md` 等状态文件；裁决停止条件。E0 包括检查/安装 MindIE-Agent 并接入当前客户端、配置/注册目标机器与核对容器/权重/仓库（详见 skill 内 `references/environment-setup.md`）。
- **不做什么**：不代替 worker 写大量模型/kernel 代码（可并行委派）；不持有 NPU lease；不静默放宽门禁；不自动 commit/push 仓库；不在未获用户授权时重建/删除容器。

## 2. 输入契约

`/npu-model-bringup` 后可以自然语言给参数；缺失的必填项才向用户追问，其余用默认值。

| 参数 | 必填 | 说明 / 默认 |
| --- | --- | --- |
| 模型名/完整量化名 | 是 | 如 `<ModelName>-<Quant>`；用于脚本目录命名与 KB conditions |
| 目标机器 / 容器 | 是 | MindIE-Agent 已注册 alias 或 `[user@]host:port`；容器名由用户提供或目标配置的默认绑定给出；若用户只给镜像未给容器名，视为授权 E0 新建唯一命名的隔离容器（不覆盖/重建已有容器）。不得按芯片名猜目标 |
| 权重路径 | 否 | 目标机器上的模型目录；由用户提供或从目标配置/挂载解析，不假设固定根目录；缺失时可由用户提供来源下载并校验 |
| 代码仓库 | 否 | 默认 SGLang 主仓 `https://github.com/sgl-project/sglang.git` @ `main`、kernel 仓 `https://github.com/sgl-project/sgl-kernel-npu.git` @ `main`、CANN 算子库 `https://gitcode.com/cann/ops-transformer.git` @ 匹配目标 CANN 版本的分支（如 `9.2.0`，无匹配分支才用 `master`）在目标容器内拉取/检出；知识库 `cannbot-knowledge` @ `master` 与 `sglang-kb` @ `main` 是给 Codex 检索的，默认在 Codex/协作者机器本地拉取/更新并记录 `KB_ROOT`（不要求放目标容器）；允许用户覆盖 URL/fork/ref |
| NPU 访问模式 | 否 | `shared`（走 HostQueue lease）、`exclusive`（用户确认机器独享，无需租约）或 `static-only`（用户显式要求只读/不执行 NPU 计算，跳过 lease/NPU 计算并记录 `lease: not_required (static_only: no NPU compute)`，不冒充 `exclusive`）；未说明时询问一次，未知默认 `shared`；记录到 `CONTEXT.md` |
| NPU 设备使用 | 否 | **默认使用目标机全部可用 NPU 设备**：新建容器映射全部设备（`--device-ids 0..N-1` / 全部 `davinci*`），TP/topology/性能上限按全部可见卡计算；只有用户显式要求时才可使用更少卡数；不得硬编码 TP8/8 卡子集；记录 `npu_devices host=N visible=M` 到 `CONTEXT.md` |
| 停止阶段 `stop_after` | 否 | 可选阶段边界（如 `S1` / `S2` / `S3 basic smoke`）；到达后记录 `status: done` 并停止，不自动推进；写入 `STATE.md` / `ENDSTATE.md` |
| 工作根 `<work_root>` | 否 | **目标容器内**可写目录（容器本地文件系统，不默认挂载宿主机）；E0 解析并写入 `CONTEXT.md`，不写死绝对路径；如用户显式要求宿主持久化，按其提供的精确额外挂载规格执行 |
| 源码仓库（目标机内路径）+ commit | 否 | 默认要求用户确认；记录到 `CONTEXT.md`，未指定时先探测并让用户确认基线 |
| 工作负载与 SLO | 否 | prompt/output tokens、并发、前缀复用、TTFT/TPOT、目标吞吐；未给时在 S0 与用户确认或采用已有仓库脚本规格并明确标注 |
| 精度验收集 | 否 | 参考对齐方式/基线精度；未给时用固定 prompt 切片先做 G2/G3，G4 标注为待补 |
| `target_ratio` | 否 | 停止门收敛比，默认 `0.8` |
| 预算 | 否 | 时间/尝试轮次上限；未给时在 S4 目标锁定后由 PM 持续循环直至收敛或需升级 |
| 本机 Python / MindIE-Agent 安装信息 | 否 | E0 自动探测 Python>=3.11 与已有 `mindie`；未安装时自动安装（可用 `MINDIE_PYTHON` 指定解释器；发布端点不可用时走源码构建离线安装）；用户也可提供已 clone 的源码目录 |

**核对优先级**：目标地址/容器身份/镜像 ID/源码 commit/权重路径必须先核对并写入 `CONTEXT.md`，否则不得开始任何写操作。

## 3. PM / Worker 协议

### 3.1 PM 职责

1. 初始化并在每次阶段转换时更新 `<work_root>/<run_id>/` 状态文件；PM 是这些文件的唯一写者。
2. 用并行 worker（Claude `Agent` 子代理或等价机制）处理可独立的子任务（模型适配、错误分诊、kernel/配置优化、文档/报告整理）；给每个 worker 干净上下文和明确验收条件。
3. 对 worker 回报**核验落盘产物**（文件存在、大小/哈希、命令输出）后才采信；不只看文字总结。
4. 在门禁与停止裁决上保持严格：证据不足 = 未通过；需要放宽时只向用户确认并记录 `waivers`。
5. 所有重任务在目标机器执行；本地只做轻量阅读、汇总与决策。

### 3.2 Worker Brief 必含字段

```text
作用域：本轮唯一目标（例如「定位 G2 logits 偏差来源」）
目标/身份：target alias、container、权重路径、源码路径与 commit、run_id
输入：相关文件/日志/证据路径、已知 KB refs
约束：只用授权容器 <container>；NPU 必须走 lease run；不碰他人资源；不修改 ENDSTATE 阈值
交付：改动文件/patch、命令、原始证据路径、结论与未解决问题
返回：≤200 字摘要 + 产物路径列表（不要粘贴大日志/完整 trace）
```

### 3.3 并发与 slot 纪律

- 默认串行执行「改服务配置/重启服务」类实验（共享卡与端口），可并行的只读分析/CPU 侧编译/不占卡的准备任务可并行。
- 任何 NPU 任务用 `mindie lease run ... --count K --service-port auto --wait ... --timeout ... -- <cmd>`；长服务用 `--background`，记录 lease id/端口，结束时确认释放。
- 同一时刻最多一个服务占用分配到的 NPU；新实验前确认旧服务已停止（`server.pid`/进程/端口/lease 状态一致）。

## 4. 阶段执行手册

> 以下命令在本地（装有 MindIE-Agent 的机器）或经 MCP `remote_*` 在目标执行；`mindie` 与 `mindie-agent` 等价。所有 CLI 调用优先 `--json`。遇到不认识的参数先 `--help` / `--schema`，不要猜。详细环境安装/修复步骤见 skill 的 `references/environment-setup.md`。

### E0 ENVIRONMENT（必须先完成）

**优先脚本化**：skill 提供 `scripts/e0_bootstrap.py`（draft，实机调试验证后再纳入强制流程）和 `assets/templates/e0/e0.example.json`，按 `local/host/container/repos/benchmark/kb` 阶段执行固定 E0 流程并输出紧凑 `E0_RESULT.json`；AI 读取结果并只在 `blockers[]` 上介入。脚本未就绪或失败时回退到下面的手工检查清单。S3/S5 的启动与压测脚本分别从 `assets/templates/serve/mix/serve.sh.tpl` 和 `assets/templates/bench/bench_aisbench.sh.tpl` 渲染，模型专有参数放 profile，避免在提示词/上下文中重复固定流程。

0. **初始化信息收集**：解析用户一句话输入，缺什么问什么（模型名/权重路径或来源、目标机器、已有容器名或镜像、仓库 URL/ref 等）；不要求用户预装 MindIE-Agent 或手工配环境；若用户给了镜像未给容器名，视为授权新建隔离容器；随后全部环境准备由 E0 自动完成。
1. **MindIE-Agent 检查/安装**：定位 `mindie`（PATH 或默认安装路径，必要时用完整路径）；`mindie --version` + `mindie doctor --json`。若未安装：确认 Python >=3.11（Windows 跳过 `WindowsApps` 0 字节假桩）→ 运行官方 `install.sh`/`install.ps1`（用 Python 校验下载内容不是 HTML）或 `scripts/install.py`；若 GitCode release 端点返回 HTML/404，克隆源码到 SGLang 仓库外，按 `references/environment-setup.md` 执行 `build_release.py` + `install.py --airgap --bundle-dir ... --host auto --json`。已知 v0.2.0 隐私 bug 用 `mindie sharing set local-only --updated-by install --json` 修复并复跑 `mindie doctor --json`。
2. **当前客户端接入**：检查 `mindie doctor` 的 host 状态；未接入时 `mindie install --host auto --json`（或显式宿主 id，如 `cc`）。若新 MCP 工具/skill 当前会话不可见，提示用户重启客户端；期间用 `mindie` CLI 继续（含 `mindie kb query/explain` CLI 回退），不能因此跳步。
3. **目标机器配置**：`mindie host list --json`；未注册时先验证 SSH（代理/跳板在 `~/.ssh/config` 配置 `ProxyCommand`；核对主机指纹，禁止关闭校验；密码只能交互输入），再 `mindie host add <alias> --machine-type <A2|A3|A5> --json` 或 `mindie remote auth setup ... --prompt --save-default --discover --json`；验证 `mindie doctor --remote --json` 与一次远程命令往返；`probe` 超时按 `references/environment-setup.md` 的降级流程处理（记录 `probe: degraded` 与证据，不伪造成功）。
4. **容器/挂载/权重/仓库核对与必要获取**：`mindie container list/inspect <alias>`；用户未给容器名但给了镜像时，用 `mindie container create <alias> --image <image> --name <new> --framework generic --no-bind --mount <weights_path>:<weights_path>:ro --json` 新建隔离容器（不覆盖/重建已有容器；**默认只把用户指定的模型目录作为用户数据只读挂载；不默认挂载宿主机 `/home`、工作/证据目录或仓库目录**；工具自动挂载的编译器缓存目录如 ccache/compile cache 可接受，不视为违规；运行产物与仓库克隆保存在容器本地 `/work`/`<work_root>`；若 `container create` 因 `provision_script_too_large` 等失败，精简参数重试或回退到目标侧 `docker create`，同样只挂模型目录 + 必需的 Ascend 运行时装备挂载，记录完整命令）；核对镜像 ID/labels、mounts（确认无意外宿主 home/工作/证据目录挂载，缓存目录允许）、权重文件数/大小、`python3`/`torch_npu`/CANN、`npu-smi info`、宿主/容器 Python 版本；运行时仓库默认为 SGLang 主仓 `main`、kernel 仓 `main` 与 CANN 算子库 `ops-transformer`（匹配 CANN 分支），拉到目标容器内 `<work_root>/repos/`（干净已有检出可 fetch/checkout；dirty 检出保留并另 clone，记录 remote/ref/commit/dirty/diff hash 与 `sglang.__file__`；HTTP/2 RPC 错误可重试 `-c http.version=HTTP/1.1`，仍失败用用户批准的 mirror/proxy URL）；**benchmark 工具链必须在 E0 准备：目标容器内拉取/验证 AISBench benchmark 与 `aisbench_auto_tools_prefix`，安装/验证 `ais_bench` CLI 并配置 `config.py`（WORK_PATH/DATASET_PATH/MODEL_PATH/MODEL_NAME/HOST_IP/HOST_PORT/OUTPUT_DIR），S3/S5 性能与 prefix-cache 测试必须基于该工具**；知识库 `cannbot-knowledge`/`sglang-kb` 则在 Codex/协作者机器本地克隆/更新并记录 `KB_ROOT`；权重缺失且用户提供来源与 revision 时检查空间、后台下载并校验 manifest/checksum。
5. **Lease/HostQueue 就绪 + 记录**：`shared` 模式验证 `mindie lease status <alias> --json`（HostQueue 跑在宿主 `python3` 上，版本不兼容时记录 blocker，不擅自改宿主 Python）；`exclusive` 模式用户确认独享后跳过并要求记录 `lease: not_required (exclusive)`（遗留问题见总体设计/验证记录）；把 E0 证据（版本、doctor、probe 结果/降级、容器/镜像 labels/挂载/权重/仓库 remote/ref/commit/dirty、宿主/容器 Python、访问模式与 lease 状态、`<work_root>`）写入 `CONTEXT.md`，更新 `STATE.md` 为 `S0` 或 `blocked`（精确命令/输出/修复建议）。E0 未通过不得进入 S0。

### S0 PREFLIGHT（只读 + 状态落盘）

1. **创建运行目录与状态骨架**：在目标机器 `<work_root>/<run_id>/` 下创建 `STATE.md`、`CONTEXT.md`、`ENDSTATE.md`、`BOTTLENECKS.md`、`trials/`、`reports/`、`scripts/`。
2. **目标与容器核验**：`mindie host list --json` / `mindie probe <alias> --json`（或 `remote_Bash`：`hostname; date; npu-smi info`）；核对 `docker ps`、`docker inspect <container>`（镜像 ID、权重根与工作根挂载及权限）；确认权重目录存在、文件数/大小与预期一致；确认仓库 commit、工作树状态、容器内 `sglang.__file__`。
3. **环境/权重预检**：
   - `mindie check env <target> --json`（v0.2.0 的 `--framework` 仅支持 vllm-ascend；SGLang 规则在 L1 另行核对并在结果中注明）
   - `mindie check checkpoint <target>:<权重路径> --arch A3 --tp <候选值> --json`（如权重格式/架构不兼容立即记录 blocker）
   - 检查 NPU 当前占用（`npu-smi info` / lease status），确认宿主机与容器可见的可用卡数并默认使用**全部可用卡**（除非用户显式限制卡数）；`check checkpoint --tp`、`sim --num-devices` 与后续 topology 均按可见全部卡记录。
4. **仿真与容量（先验）**：`mindie sim catalog <model-id> --json` 确认模型档案；`mindie sim ceiling --model <catalog-id 或本地 config 目录> --hardware a3 --num-devices <N> --quant <w4a8|...> --prompt-tokens ... --output-tokens ... --json` 得到 `M_fit`/结构级物理上限先验；模型不在 catalog 或仿真超时/预算耗尽时记录缺口，不阻塞基线（可先跑 `structural_probe` 档位并标注）。`sim` 只在 S4 CEILING 中作为先验输入，不能当作校准上限锁定；若已有 `calibrate-stack` 标定 bundle，记录其路径/档位/供 S4 使用。
5. **知识检索（S0/S1 以及 S5 优化方向都必须查）**：通过 MCP `kb_query`（framework=sglang 优先，未命中查 feed 相邻模型类比）/CLI `mindie kb query` 检索；用 `kb_explain` 一次读一个 pinned ref；同时检索 **Codex 本地的 `sglang-kb`/`cannbot-knowledge` 克隆**（`KB_ROOT`），从 `sglang-kb/wiki/index.md` 与相关主题（推理服务/算子与编译/运行环境/并行/量化/attention/MoE/kernel/graph/spec/FAQ/优化）及 `cannbot-knowledge` optimizations/apis/ops 找优化方向，不能只靠自己分析；把 refs 与适用条件写入 `CONTEXT.md`，把实际查询、命中/未命中、`ready_to_apply`/缺失条件以及克隆知识库/算子仓检索结果和 `knowledge_gap` 写入 `KNOWLEDGE_LOG.md`。若 `kb query` 返回 `corpora_empty` 或 distill 被拒，记录缺口并使用本地克隆。
6. **锁定契约草案**：在 `ENDSTATE.md` 写入：工作负载、SLO、G2 阈值（max abs/rel、cosine、top-k 等；若参考源尚未确定可先写草案，在 S1 CONTRACT 结束前锁定）、`target_ratio`（默认 0.8）、`M_fit` 初值、候选拓扑与量化；性能上限与最终 SLO 目标留待 S4 CEILING 锁定。更新 `STATE.md` 为 `S1` 或 `blocked`。

### S1 CONTRACT（模型结构、驱动契约与参考输出）

详细清单与模板见 skill `references/model-contract.md`。

1. **读权重目录自带契约**（只读，不擅自执行 checkpoint 内任意外部 Python）：`config.json`/`configuration*`、自带 `modeling_*.py`/`processing_*.py`/`image_processor.py`/`video_processor.py`、`quant_model_description.json`/量化配置、tokenizer/chat template/特殊 token/`generation_config.json`、`*_best_practice.yaml`/README、权重 index 与 safetensors 8 字节 header（只读 names/shapes/dtypes，不加载全部 tensor）。
2. **对照参考实现**：SGLang 模型/后端/量化/spec 代码与 cookbook/cli 配置、`sgl-kernel-npu` API、克隆的 `cannbot-knowledge`（`knowledge/model/inference/**/sglang*`、`apis/sgl_kernel_npu/`、`knowledge/ops/**`）、`sglang-kb`（`wiki/运行环境/`、`wiki/推理服务/`、`wiki/算子与编译/`、`SCHEMA.md`、`wiki/index.md`），以及可用的 HF/官方模型仓/vLLM-Ascend/MindIE 参考实现；记录冲突与适用条件，并把查询、命中/未命中及 `knowledge_gap` 记录到 `KNOWLEDGE_LOG.md`。
3. **必要时的只读运行时探测**：meta-device 配置/模块树、tokenizer/chat template 渲染出的精确 token ids、safetensors header 参数表；不加载完整大权重，不在 CPU 上硬跑整模。
4. **算子/内核能力检索**（`references/operator-catalog.md`）：从契约推导必需算子；搜索克隆的 `cannbot-knowledge`（`apis/sgl_kernel_npu/`、`knowledge/ops/**`、SGLang kernel guides）、`sglang-kb`（`wiki/算子与编译/**` 等）、CANN `ops-transformer` 算子库（匹配 CANN 版本的分支：attention/MoE/MC2/GMM/MHC/posembedding/docs/tests）、`sgl-kernel-npu` docs/wrappers/csrc/tests、SGLang 现有 ops、**目标容器实际安装的运行时**（源码存在 ≠ 镜像已暴露）以及 MindIE-Agent `kernel`/`profiler inspect-op*`；产出 `OPERATOR_CATALOG.md`（候选 API/kernel、layout/dtype/量化/SKU/ABI 约束、可用性、缺口与内核工单），写新 kernel 前先查已有实现。
5. 产出 `MODEL_CONTRACT.md`：模型身份/哈希、模块图（attention/KV/state、MoE、norm/RoPE、多模态、spec/dspark）、权重命名与量化布局（W4A8/W8A8/QK/KV 混合条目、packing/scales）、prompt/tokenizer 协议、serving/并行/图约束、未知项与冲突、**适配差距清单**；每个关键字段标注来源与置信度（`authoritative`/`reference-code`/`inferred`/`unverified`）。
6. 产出 `REFERENCES.md`：多源参考输出矩阵（HF / vLLM-Ascend / MindIE / 其他平台 SGLang / 公开评测集 / 层或切片 fp32 参考 / 引擎内部一致性），固定确定性提示与 token ids、期望证据类型（logits/logprobs/文本/精度分数）、tokenizer/template hash、按量化精度区分的容差与 golden 存放位置，并在 `ENDSTATE.md` 锁定 G2/G3 阈值。**CPU 仿真只作性能先验，不作数值 oracle**；无独立数值参考时记录 `G2 unverifiable` 缺口，不阻塞 S2 适配与模型拉起；最迟在 S3 执行或接受 G2 前补参考或由用户明确确认接受 unverifiable，不伪造通过。
7. 更新 `CONTEXT.md`、`KNOWLEDGE_LOG.md`、`reports/gates.md` 与 `STATE.md`（转 `S2` 或 `blocked`；G2 参考缺口本身不阻塞 S2）。

### S2 ADAPT

1. 委派适配 worker（干净上下文）：读取 `MODEL_CONTRACT.md` 的差距清单与权重命名/量化布局；对照 SGLang `python/sglang/srt/models/` 现有实现，逐项完成模型类/权重映射/量化算子/配置字段/processor 适配。**最小可用路径优先**：先用默认/auto KV cache、可用浮点 attention 路径和文本路径跑通基础加载/服务，不要把 checkpoint 量化元数据中的 INT8/FA 字段直接变成强制 CLI 参数；高级特性记录为后续 work order。
2. 先做 CPU 可验证检查（配置解析、导入、权重键映射、small-shape CPU 单测），再同步改动到目标机 `$REPO`（`remote_ApplyPatch` / `remote_Edit` / `remote_Write`）；记录 patch 文件、SHA256 与 commit。**模型类/config/key 映射/量化 scheme/算子适配属于适配工作**；遇到报错按“报错 → 查知识库/源码/算子目录 → 打补丁 → 重测”循环，不把首个不支持直接当 blocker。
3. 运行 G1 loader 证据采集（见 `references/gates.md`）；更新 `reports/gates.md` 与 `STATE.md`。只有真正缺权限/权重/硬件/驱动等外部阻塞，或记录完整适配尝试/预算耗尽后才转 `blocked` 并写清原因。

### S3 BASELINE

1. **写启动入口**：先读模型在 `sglang/docs/cookbook/` 的推荐配置（仓库 `cookbook-first` 规则）；遵循工作区/文档仓的脚本规范（若存在则放进其 `scripts/<完整模型名>/serve/{mix,pd}/`，否则放在 `<run_id>/scripts/` 并记录）；显式 `REPO`、`MODEL`、`PYTHONPATH`、环境变量、`exec python3 -m sglang.launch_server`（端口按约定/约定默认）；同步到目标机并核对 `sha256sum`；记录 `start.argv` 采集方式。
2. **按访问模式启动**：`shared` 用 `mindie lease run <target> --container <c> --count <N> --service-port auto --wait 60 --background --timeout <s> -- <启动命令>`；`exclusive` 在授权容器内用对应容器的托管后台作业启动（记录 job/pid/log/端口）；两种方式都等待就绪日志并 curl `/health`（或 `/health_generate`）。**首次拉起使用最小路径**：默认/auto KV cache，文本优先，关闭 graph/spec/DSpark/optional quantized attention；验证 `/health`、`/server_info` 和一个简单文本请求后，再逐项启用高级特性并回归。
3. **G1–G4 执行**：按 `references/gates.md` 逐项产出证据并更新 `reports/gates.md`；G4 需真实 tokenizer 探针、指标快照与 trial 元数据。G2 独立参考缺失时记录 `unverifiable` 并请用户确认；在用户明确接受该缺口时，可继续基本服务 smoke，但不得声称数值通过。
4. **失败回路**：失败时停在当前门，采集日志/错误码 → `mindie dbg decode-code/triage/exception/sanitize` + `kb_query` → 委派分诊/适配 worker 给最小修复（模型/loader/quant/kernel/config）→ 从最早失败门重跑；每次尝试新建 `trials/<id>/`，不覆盖历史。不要在首个启动/适配报错处直接停止。
5. 全部通过后记录 baseline KPI（TTFT/TPOT/吞吐/指标）、profile 路径与 trial 证据，转 S4 CEILING；此时不得开始任何调优。

### S4 CEILING（性能上限评估与目标基线锁定，优化前）

> **精简流程（快速且准确）**：复用 S3 baseline/契约证据，不重复重载 16 卡；先按模型主导项算资源包络再测关键算子，微基准合并为一份脚本并只做代表性/主导 shape 与 rank 对称抽检（失败时只修受影响用例并重跑）；trace 仅作按需诊断，用标准 profiler/msprof 最小采集窗口（代表 rank + 全 rank 计数），不把扰动阈值当锁门条件，也不为追阈值自写 native ACL/msprof C-API 探针；残差按测量不确定性预注册容差并一次对账修正，仍不闭合就如实记录 gap/`provisional`；profiling 前检查磁盘余量（`15 GiB + 预期输出`）。详见 `references/performance-ceiling.md`「Lean S4 workflow」。


详细方法、公式与模板见 skill `references/performance-ceiling.md`；`PERF_CEILING.md` 是 S5 的唯一目标口径。

1. **固定口径**：读取 `MODEL_CONTRACT.md`、`REFERENCES.md`、S3 baseline KPI/profile、`CONTEXT.md` 中的硬件/软件/镜像/CANN/torch_npu 快照；确认 metric、workload digest、precision/quant、候选 topology 与访问模式（prefill/decode 分开，缓存/前缀复用/PD/DSpark/MoE top-k 显式记录）。
2. **计算上限**：按 3.3 节用 roofline 方法论（Williams 等；LLM-Viewer/LLM 层间 roofline；NVlabs SOLAR 全图 fused/unfused 公式）+ 分布式通信 roofline + host/launch 开销分解计算 L0 理论上界、L1 硅片资源包络（标定可达 HBM/GEMM/通信/host 资源率 + compulsory FLOPs/bytes/通信/host 开销 + 不可重叠依赖串行链）、L2 oracle 最佳现有 kernel 组合上界；当前算子耗时组合只作诊断/L2，不作为 L1。始终输出数值 L1 low/expected/high（latency + throughput），覆盖不完整就输出带假设/不确定度的数值 provisional L1，不止留 null。分解容量 `M_fit` 与 compute/memory/communication/latency floor，检查 `T_phase ≥ max(T_comp, T_mem, T_comm, T_host) + T_serial_unavoidable` 与容量约束，不可行拓扑直接排除。
3. **目标机校准**：在目标容器内运行 microbench（HBM 带宽、GEMM 目标精度、attention prefill/decode、MoE grouped GEMM/dispatch/combine、集合通信、launch/graph replay/host gap，以及 cold 路由/字节账本），记录形状/dtype/命令/工具版本/原始输出/SHA256；有可用 `mindie workflow calibrate-stack` bundle 时优先采用并记录 hash 与准入档位；`mindie sim ceiling` 只作先验与 sanity check。覆盖不足需继续修 measurement harness/补 case，不直接停在 partial。
4. **可选 trace/counter 合理性检查（不阻塞）**：比较分析得到的 L1 边界与未插桩 baseline；若观测快于模型上限，修模型/标定，否则差值作为 S5 优化空间。trace 仅按需诊断，不作为产出数值上限的前提，不追扰动阈值/逐毫秒拟合。
5. **锁定数值上限与优化目标**：写 `PERF_CEILING.md`（metric/workload digest/precision/topology/baseline KPI/硬件快照/数值 L1 low/expected/high 的 latency+throughput/微基准证据与 hash/覆盖与不确定度/`target_ratio`/数值 S5 目标/准入档位/更新策略），同步锁定 `ENDSTATE.md`；mandatory coverage 完整锁 `calibrated_l1`，否则仍输出数值 `provisional` L1 与数值优化目标并写清 gap；默认 `target_ratio=0.8`（吞吐目标 `0.8×L1_expected_throughput`，延迟目标 `L1_expected_latency/0.8`），用户另有 KPI/SLO 时以用户为准。S4 不执行优化。
6. **无法评估时**：标 `ceiling: provisional/unavailable`，写清缺失证据并向用户请求明确 target/SLO 或接受 provisional 上限；用户决定写入 `STATE.md`/`ENDSTATE.md` 后才能继续，S5 的 `r` 必须带 `provisional` 标签。不得编造上限或把仿真值/纸面峰值当实测。
7. 更新 `CONTEXT.md`、`reports/gates.md` 与 `STATE.md`（转 `S5` 或 `blocked`）；S4 锁定前不得进入 S5。

### S5 CONVERGE

> **优先复用 `mindie-swarm`**：若当前客户端可加载 MindIE-Agent 的 `mindie-swarm` skill 且用户允许，G1–G4 通过且 S4 CEILING 目标锁定后，将优化循环委托给它；交接内容包括已锁定的 `PERF_CEILING.md` / `ENDSTATE.md`、工作负载 digest、校准 bundle 与 hash、G2–G4 回归契约、目标/容器/权重/仓库、`target_ratio`（要求其停止裁决显式使用 `--ceiling-target-ratio <target>`，不能沿用其默认 0.65）以及共享工作目录。本 skill 保留外层 PM 职责：核验其产物、拒绝回归 G2–G4 的候选、最终停止裁决；不得让它绕过 E0/S1/S2/S3/S4 或降低门禁阈值。若 `mindie-swarm` 不可用或用户拒绝，执行下面的内置循环。

1. **采 profile & 缺口分解**：在已分配的 NPU 上下文（lease 或独占容器）内采集短 decode/prefill profile（msprof）；`mindie profiler analyze --root <path> --auto-step --target <host> --json`（或捕获后远程分析）；把热点算子/通信/气泡与 `T_obs = L_compulsory + Δ_core + Δ_outer` 写入 `BOTTLENECKS.md`（含 shapes/dtypes/callers/百分比/prefill、decode 分开）。
2. **选择下一优化**：按优先级选一个可归因、收益潜力最大的项（L1 配置 → L2 使能 → L3 kernel）；在 `STATE.md` 写清假设、验收指标与回滚方式；必要时委派 worker。
3. **实验执行**：单因子改动 → 使用服务级回归子集（G2/G3 最小集合 + G4 探针）确认无退化 → 测量 → 记录 trial 与实验台账（`mindie exp` / `journal` / `factor-contrast`）；只有通过 AB/BA 与回滚验收的改动才合并为候选；失败则回滚并记录。
4. **刷新 profile**：出现 ≥5% 步时/吞吐变化或重大合并后重新采集 profile、更新 `BOTTLENECKS.md`，重新排优先级。
5. **停止检查**：每轮合并后重测同一工作负载的 `r = achieved / PERF_CEILING 校准上限`；满足 `r ≥ target_ratio` 且门禁回归通过、Critic 无未解决高杠杆缺口时，调用 `mindie exp journal critic`（`--verdict stop_converged --achieved-ceiling-ratio <r> --goal-mode ceiling_ratio --ceiling-target-ratio <target>`）；预算/硬件墙/阻塞按 3.5 记录对应 verdict。不得通过降低工作负载、精度或改写 S4 上限定义来凑 `r`；provisional 目标的 `r` 必须标注 provisional。

### S6 DELIVER

1. 停服并释放租约（确认进程/端口/lease 清空）；保留日志与证据。
2. 生成 `reports/final-report.md`：最终配置与命令、源码 commit、脚本 SHA256、G1–G4 结果、`PERF_CEILING.md` 锁定摘要（上限层级/校准档位/hash/workload digest/target_ratio/目标 SLO）、baseline vs 最终 KPI 与 `r`、实验记录、剩余缺口/阻塞（provisional 上限须显式标注）。
3. 把实跑脚本/辅助文件同步回用户指定的脚本/文档仓库位置（若配置了文档仓则按其 `scripts/<完整模型名>/` 规范）并核对 `sha256sum`；更新验证记录与索引。
4. 知识回流：对可复用结论执行 `mindie kb distill`（带 `conditions`、evidence 文件、根因/修复）→ `mindie kb lint` → `mindie kb redact`（dry-run 先行）；记录单元 refs 与证据等级（实证/hypothesis）。
5. 输出给用户的最终摘要（表格 + 路径），说明可复现入口、未解决问题与是否自动合入（默认不 commit/push）。

## 5. 状态文件与证据

- 模板与字段、G1–G4 的详细检查项、证据格式、失败分诊对照表见 skill 目录 `references/gates.md`；S4 性能上限评估方法与 `PERF_CEILING.md` 模板见 `references/performance-ceiling.md`；PM 与 worker 必须遵守。
- 状态文件只由 PM 写；任何门禁结论在 `reports/gates.md` 里必须能追到具体 trial 目录/日志/脚本/哈希。
- 精度评测遵循仓库 `sgl-eval` 规则（独立虚拟环境、固定 harness/设置、显式采样参数）；修改特定组件前按仓库规则读取必读 skill（如 `speculative-naming`、`large-class-style`、`env-var-conventions`、`kernel-organization`）。
- 上下文节省原则：worker 返回摘要 + 路径；PM 需要细节时按需读取指定文件/行段，避免把大日志整块读入。

## 6. 防误用 / 红线

- 不按芯片名猜主机；先核对 alias/IP、hostname、容器、镜像 digest、时区。
- `shared` 模式无 lease 不跑 NPU；`exclusive` 模式须用户确认独享并记录访问模式，仍只在授权容器内运行托管作业；不抢占他人卡/端口；不 `docker rm`/重建容器；不全局安装/升级环境；不修改他人文件。
- 不伪造门禁通过、不跳过 G1–G4、不事后放宽阈值；`waivers` 必须用户确认并记录。
- 不改 `ENDSTATE.md` 里的工作负载/阈值来迎合结果；不得在 S5 中修改 S4 锁定的 `PERF_CEILING.md` 口径、工作负载 digest、精度或拓扑；确需更新上限时按 S4 更新策略记录原因/hash/审批人并重开 S4。实验身份（commit/config/script/workload digest）必须随结果一起记录。
- 发现上游/MindIE 能力缺口如实写入报告与 KB（含证据等级），不把它包装成“已支持”。

## 7. 按需复用 SGLang 仓库 skills

`sglang` 仓 `.agents/skills/` 里的同级 skill 是可选参考，**按需调用即可，不是必过流程**：有用时用原生 `@skill` 或读取其 `SKILL.md`，结果留在当前 trial，记录 NPU 偏离；不引入额外协议、不因 skill 不可用而阻塞。常见例子：

- S2/S3 修改代码、内核、测试或服务故障时：`@kernel-organization`、`@large-class-style`、`@env-var-conventions`、`@speculative-naming`、`@sglang-prod-incident-triage`、`@debug-distributed-hang` 等按需参考
- S4/S5 需要 profile/trace 分析时：`@generate-profile`、`@llm-torch-profiler-analysis` 可选使用（独立 measurement-only trial，测扰动，不把 profiled step 当 baseline）
- 后续 graph/logprob/cookbook 等阶段按需参考相应同级 skill

## 8. 首个实机测试（Skill 验收）

2026-12-24 基础文本 bring-up 已在 A3 2.4 + B091 + 全新隔离容器/Codex 会话上实测跑通，详见 [基础 bring-up 实测结果](../validation/basic_bringup_result_2026-12-24.md)：

- 已完成 E0 环境自举（含 MindIE 安装/隐私修复/SSH/容器/权重/仓库核对）与 S0/S1 预检、契约、算子目录；
- G1 8 rank 真实加载通过（88420 源 key = 87777 加载 + 120 可选 FA + 523 文本路径视觉排除，必需缺失 0）；
- 最小文本服务 TP8 成功拉起，`/health`、`/server_info`、`/generate`、`/v1/chat/completions` HTTP 200，基本 chat 请求返回 `1+1=2`；
- G2 缺独立参考，显式记录 `unverifiable`；G3/G4 基础范围通过；服务已清理；
- 当前用户确认 SGLang 只做文本，多模态/视觉塔不作为当前验收范围；
- 产出 4 个最小适配补丁（loader/CLI/ModelSlim Ascend runner/OAI activation），并发现、修复了 skill 的最小路径、报错适配循环、static-only/stop_after 与 G2 非阻塞规则。

仍需按 [实机穿刺计划](../validation/pilot_a3_minimax_m3_1_w4a8.md) 继续验收：

- 独立 G2 参考；
- INT8 KV/attention/indexer/FAKQuant、DSpark/投机、NPU Graph、prefix/cache、PD/Router 等高级特性（逐项启用并回归）；
- S4 CEILING 在优化前产出 `PERF_CEILING.md`（L0/L1/L2 或显式 provisional、microbench 证据与 hash、trace 对账）并锁定 `ENDSTATE.md`；
- S5/S6 收敛、交付、脚本回流、KB distill/lint/redact。
