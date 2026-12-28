# `npu-model-bringup` Skill 设计

**简体中文** · [架构总览](../architecture.html) · [总体设计](mindie_bringup_workflow_design.md) · [实机穿刺计划](../validation/pilot_a3_minimax_m3_1_w4a8.md)

> 实现位置：`sglang/.agents/skills/npu-model-bringup/`（当前工作区 `.claude/skills/npu-model-bringup` 已挂接）。Skill 只负责 L0 编排；具体判据与底座映射见[总体设计](mindie_bringup_workflow_design.md)。

---

## 1. 定位与触发

- **名称**：`npu-model-bringup`。
- **调用方式**：显式 `/npu-model-bringup`（frontmatter `disable-model-invocation: true`，避免普通对话误触发）。
- **职责**：PM 按 E0 环境自举 → S1 模型契约 → S2 适配 → S3 正确性与基线 → S3.5 基础性能诊断 → S4 特性适配 → S5 融合算子与 profiling → S6 交付推进。按可测的独立目标分派，不把优化方向交给自由探索。
- **边界**：只在授权容器内运行。未授权计算时只做静态工作；不调整用户要求，不干扰已有任务。

## 2. 输入契约

`/npu-model-bringup` 后可以自然语言给参数；缺失的必填项才向用户追问，其余用默认值。

| 参数 | 必填 | 说明 / 默认 |
| --- | --- | --- |
| 模型名/完整量化名 | 是 | 如 `<ModelName>-<Quant>`；用于脚本目录命名与 KB conditions |
| 目标机器 / 容器 | 是 | 已核验的 SSH alias 或 `[user@]host:port`；容器名由用户提供或目标配置的默认绑定给出；若用户只给镜像未给容器名，确认特权及 host 网络/IPC 授权后，由 E0 创建唯一命名的容器（不覆盖/重建已有容器）。不得按芯片名猜目标 |
| 权重路径 | 否 | 目标机器上的模型目录；由用户提供或从目标配置/挂载解析，不假设固定根目录；缺失时可由用户提供来源下载并校验 |
| 代码仓库 | 否 | 默认 SGLang 主仓 `https://github.com/sgl-project/sglang.git` @ `main`、kernel 仓 `https://github.com/sgl-project/sgl-kernel-npu.git` @ `main`、CANN 算子库 `https://gitcode.com/cann/ops-transformer.git` @ 匹配目标 CANN 版本的分支（如 `9.2.0`，无匹配分支才用 `master`）在目标容器内拉取/检出；知识库 `cannbot-knowledge` @ `master` 与 `sglang-kb` @ `main` 是给 Codex 检索的，默认在 Codex/协作者机器本地拉取/更新并记录 `KB_ROOT`（不要求放目标容器）；允许用户覆盖 URL/fork/ref |
| 执行范围 | 否 | 从用户意图确定，不额外要求选择资源管理方式。明确授权实跑时 `target.npu_mode=direct`；仅安装、不占卡或授权不明时 `static-only`（缺省），不得启动服务、发压、采集 profiling 或执行 NPU 计算 |
| 设备使用 | 否 | 独立验证按需选用授权逻辑设备；整模加载、服务和正式基线默认使用全部授权设备，不因繁忙缩卡。物理封装数仅用于归一化 |
| 停止阶段 `stop_after` | 否 | 可选阶段边界（如 `S1` / `S2` / `S3 basic smoke`）；到达后记录 `status: done` 并停止，不自动推进；写入 `STATE.md` / `ENDSTATE.md` |
| 工作根 `<work_root>` | 否 | **目标容器内**可写目录（容器本地文件系统，不默认挂载宿主机）；E0 解析并写入 `CONTEXT.md`，不写死绝对路径；如用户显式要求宿主持久化，按其提供的精确额外挂载规格执行 |
| 源码仓库（目标机内路径）+ commit | 否 | 默认使用 E0 核验的检出，记录提交与实际导入路径；不为默认分支额外追问 |
| 负载与 SLO | 否 | 初始化时确定采样、负载、延迟门槛与并发搜索范围。默认 GSM8K，目标 16K/1K（模板小幅开销按实记录），起点 C32/N64；纯 P TTFT p95 < 6 s，纯 D TPOT p95 < 20 ms，分别提高达标的输入与输出吞吐 |
| 精度验收 | 否 | 固定 EvalScope GPQA-Diamond 全量 198 题，内置 `acc` 默认 ≥70% 正常；模型采样参数与阈值须在看到结果前锁定。短提示、逐 Token 比较和独立参考不作为准确率门槛 |
| 试验范围 | 否 | 尊重显式预算和停止阶段。默认走完整固定顺序，不设自动时间截断 |
| 本机 Python / MindIE-Agent 安装信息 | 否 | E0 自动探测 Python>=3.11 与已有 `mindie`；未安装时自动安装（可用 `MINDIE_PYTHON` 指定解释器；发布端点不可用时走源码构建离线安装）；用户也可提供已 clone 的源码目录 |

**核对优先级**：E0 Worker 先核对目标、镜像、容器与挂载，完成环境建档；进入 S1 前由 PM 核验回执。未通过前不得修改模型或启动服务。

## 3. PM 与专项 Worker（v0.3.0）

### 3.1 上下文隔离

PM 负责确认授权范围、分解任务、协调冲突、阶段转换、验收和向用户报告。Worker 在任务和用户授权内自主安排验证，不逐次申请设备。优先用客户端原生子代理。**是否继承主线程历史由 PM 按任务决定**。例如，独立环境准备通常只需授权和输入；连续排障若依赖多轮试验中排除的假设，可以继承相关历史。Codex 的 `fork_context` 不设固定值。继承不扩大授权，不向无关 Worker 传递私有资料。需要时可在新会话使用 `codex exec --subagents`。不嵌套启动其他 CLI。客户端不支持、用户禁止或权限不足时，记录原因，按相同边界串行执行；创建结果不明先对账。

| 阶段 | 分给谁 | PM 做什么 |
| --- | --- | --- |
| E0 | 一个独立环境 Worker，包含配置、首次完整执行、修复、资料准备和运行目录初始化 | 提供明确授权与运行标识。只核验本地摘要、绑定和产物，不读安装器、不重复探测 |
| S1 | 结构与驱动、知识库与历史修复、算子与 ABI 三个只读分析 Worker，容量允许时并行 | 运行一次采集器，按证据合并差距、确定 GPQA 生成参数与最小 S2 测试。不为常规验收另建独立推理栈 |
| S2 | 在授权内自主安排 CPU、真实 NPU 算子、模型加载或最小服务，复现、修复并回归 | 明确缺口、验收条件和代码修改范围；核对组合补丁，协调冲突，不逐个调度设备操作 |
| S3 | 接续或启动服务，一次真实问答、状态验证和 AISBench 基线 | 核对服务归属和实际配置，复用有效证据，判定 G1、G3、G4，G2 保留 `pending` |
| S3.5 | 服务负责人分别短采 P 和 D，审计基础路径和 S2 补丁，优先修复已确认的瓶颈并复验 | 核查关键路径、未解释区间和正式复测，保留原始基线并指定 S4 对照 |
| S4 | 按七个固定方向逐个派适用的特性 Worker | 保持单变量对照。S4/S5 工单均写明持平或退化时的 profiling 要求，分别记录配置选择和原因核验状态 |
| S5 | 现成融合、独立 Profiling 分析、单热点修复、容量与吞吐实测、独立复核 | 审查关键路径、质量与回退；区分同负载收益与最大达标工作点 |
| S6 | 服务负责人在最终配置上跑完整 G2，再停服；交付 Worker 整理报告和复现清单 | 核实 G1–G4、进程清理与证据，签发最终结论，不自动发布 |

### 3.2 交接与核验

工单只给一个目标、授权范围、必要路径和版本、指定章节、可写目录、验收条件和停止点。Worker 不递归派工，按需阅读指定章节。每份返回不超过 200 字的结论、未解决项和证据路径，大文件留在负责机器。PM 验证文件、哈希、进程状态及关键数字，疑点只查对应片段。无新增任务协议或统一 JSON 模板。

### 3.3 并发与设备使用

- 配置及输出使用本次独占目录。E0 仅负责初始环境资料；PM 接管后独占状态、门禁、阈值与正式交付文件。S1 采集器由 PM 调用。多个 Worker 只写分开的试验目录，不共享写同一份契约或知识日志。
- `direct` 下，S2 起 Worker 在授权范围内自选能回答问题的最少设备。例如单卡算子用 `{2}`，双卡通信验证用 `{4,5}`，两者可并行。需要 `{2,4}` 的任务必须等冲突解除，或选择同等拓扑的空闲组。样例编号不是默认值。整模加载、服务和正式测量默认锁全部授权逻辑设备，不因忙碌缩卡；小规模验证不能代替整模验收。
- **每个逻辑设备一把锁**。同一目标容器内，所有 Worker 对同一 `$RUN` 下的 `npu-<ID>.lock` 逐个非阻塞加锁，按映射前的逻辑 ID 去重、升序获取。未拿全就释放已拿到的锁，不带锁等候。全卡任务用同一组逐卡锁，不另设全局锁。进入前台作业前复查容器、设备映射、健康、显存、占用和端口，锁保持到作业或服务退出。锁文件不删除，避免同名不同文件导致锁失效。
- 仅在本次进程限制可见设备，核对并记录实际 rank 与原始设备 ID 的对应关系。跨进程互斥只约束遵守约定的 Worker；仍按 `npu-smi info`、`docker inspect/top`、`ss -ltnp` 及回执对账。不抢占外部作业，不改宿主或容器全局配置，不为验证重建容器。
- **冲突才协调**。PM 用客户端原生等待接收任一 Worker 的交付或阻塞说明。比如 A 已有服务，B 要测同一配置，PM 将用例转给 A；若 B 必须换配置，A 清理并确认释放后再通知 B 继续。服务交接要确认容器 ID、PID、进程组、端口、日志和接收方；关闭子代理不代表作业退出。共享源码、构建缓存和 AISBench 工具目录也不并写。

### 3.4 避免压缩上下文后重复调研

**以新证据判断进展，不限制总耗时。** 提交前分配唯一试验 ID。PM 在等待前写明已分派的 Worker 和实机在途作业；启动检查同时关注就绪、进程退出和首个调度器致命错误。提交、确认、失败或排除假设后，PM 更新短 `STATE.md`，只保留当前阶段与对照项、最后一条已验证事实及证据路径、在途作业、PID 和端口、下一条具体动作和未解决的依赖。完整日志保留在试验目录，不把它们当作恢复入口。

- 压缩或换会话后先看短状态与相关证据片段。已提交或结果不明时先查原作业，正在编译、加载、发压时等待回执，不重新投递、不重启、不把耗时记为空转。
- 同一问题第二次排查没有新证据时，改为能区分两个假设的最小探针、测试或可回退补丁。如果问题只影响某个指标，独立记录复现、影响面和下一条验证动作，先做不受影响的对照。再次陷入时，由 PM 核实无在途后更换 Worker，按任务决定是否继承历史，避免重复无效排查。
- 常规开箱不依赖外部监控。复盘 Codex 行为时，可在文档仓单独使用[事件回放工具](../validation/tools/watch_progress.py)，用法见 [run20 记录](../validation/run20_progress_2026-12-26.md)。

[run20 实例和检测器回放](../validation/run20_progress_2026-12-26.md)：纯 D 探针两臂都少命中一页，先完成不受影响的纯 P 对照。

## 4. 阶段执行手册

> E0 在协调端安装并核验 MindIE-Agent。后续仅用它的知识库查询与精读（CLI 使用回执的 `evidence.local.cli`，无需 PATH 或远端注册）。所有目标操作通过已核验 SSH 路由与原生 Docker，断线后先核实在途作业。

### E0 ENVIRONMENT（必须先完成）

PM 派出单个 E0 Worker，在协调端独立运行目录从 `assets/config/e0.example.json` 生成私有配置。用户只给镜像时填 `container.image`，确认授权后设置 `container.privileged=true`；已有授权容器改填 `container.name`。Codex 自动识别客户端，不把主机名用作客户端 ID。两种路径都先执行以下脚本，不让 AI 预先手动安装、探测、创建或拉仓：

```bash
python3 -I "$SKILL/scripts/e0/e0_bootstrap.py" --config e0.json --apply --json
```

- 私有目录用于保存本轮产物。需要安装时，PM 应保留用户已授权的协调端 MindIE-Agent 安装路径和所选客户端接入路径。沿用已有隔离，不额外封装执行器；如写入权限冲突，先报告，不自行绕过。SSH 临时目录过长时，仅关闭连接复用，仍使用原主机密钥校验、代理与身份配置。
- 首次安装使用 `--apply`，只做环境安装而不执行 NPU 计算时配合 `static-only`。仅核验时省略 `--apply`。`--dry-run` 不连接目标，不作为通过依据。`--phase` 用于定位失败项，修复后再完整复验。
- `scripts/e0/e0_bootstrap.py` 是唯一环境入口。七个步骤包括六个 Shell 任务和优先复用目标镜像的 `accuracy` 验收（见[总体设计](mindie_bringup_workflow_design.md#24-环境自举与脚本样例)）。A3/A5 按实际设备 ID 配置并行度，AISBench 单卡指标按实测物理卡数归一化。新容器只使用原生 Docker，参数包括 `--privileged --network host --ipc host`。启动前核对镜像、归属标签、全部设备、只读权重和运行时挂载。`E0_CONTAINER.json` 绑定同一次运行，拒绝名称冲突或重建。已有容器不重启。主机健康与占用通过原生 `npu-smi` 和设备节点核验。
- 无外网的目标容器由协调端中转浅克隆的 Git 对象，并在容器内检出、核验提交。压测依赖只放在工作目录。用实际 CLI 的模块路径验证 GSM8K 与流式客户端，不以 `--help` 成功代替。模型级 `stream` 与所选客户端一致，不改上游模板。
- E0 Worker 只调用 `scripts/e0/e0_bootstrap.py`，不需要逐一读取或执行 Python 模块与 shell 子任务。阶段进度写 stderr，stdout 只给简短回执。成功时归档 `E0_RESULT.json` 并补充 `CONTEXT.md`。仅当回执为 `blocked` 时，按 `blockers[].step` 查询 `references/e0-recovery.md` 的对应行。
- 工具检出、配置与运行日志留在容器工作目录；知识库保留在协调端。只读环境禁止自行安装、改挂载或抢卡。实测范围见 [验证记录](../validation/e0_bootstrap_2026-12-26.md)。
- 只有完整回执 `phase=all, status=ok` 才通过。Worker 核实导入路径差异，初始化容器内独占运行目录和 `CONTEXT.md`。PM 使用同一入口的 `--handoff <回执SHA256>` 离线核对摘要，与授权和运行位置比对，接管后初始化 `STATE.md` 和 `ENDSTATE.md`。仅核验时不写目标机，预演不当通过。
- 只做环境准备或指定 `stop_after=E0` 时到此停止，否则直接进入 S1。不重复盘点或执行整套通用检查。

### S1 CONTRACT（模型结构、驱动契约与参考输出）

详细清单见 skill `references/model-contract.md`。PM 将 `scripts/s1/` 三个文件一起同步到目标容器本次运行目录，核对哈希。使用容器内 Python 3.11+，设置 `RUN` 为运行目录，`WEIGHTS` 为 E0 已核验的只读模型目录，`TRIAL` 为新试验 ID。

```bash
python3 -I -B "$RUN/scripts/s1/collect.py" --weights "$WEIGHTS" --run "$RUN" --out "$RUN/trials/$TRIAL/s1"
```

v0.1.2 开始，先按状态模板初始化 `STATE.md`（S1、无在途作业）。`--run` 在静态采集后自动写入证据摘要、SHA256、试验号和下一步。`MODEL_CONTRACT.md` 只补充静态事实，不覆盖已有判断；`invalid` 只记录失败。确认原始采集绑定和版本后，沿用原试验号并加 `--resume-summary-sha256 "$SAVED_SHA256"` 可直接恢复交接，不重扫权重。

1. **先读摘要再分派三个专项**：`collect.py` 提取配置、量化和逐层例外；`weights.py` 仅读取 safetensors 的 8 字节长度和 JSON 头，按各索引实际引用的分片核对；`prompts.py` 用本地 tokenizer 和沙箱模板记录固定输入。只把简短回执和 `summary.json` 放入上下文。按需查 `metadata.json`、`weights.json`、`prompts.json` 或筛选 `tensors.jsonl`；不要全量打印。`partial` 保留已采到的证据，按项复核；`invalid` 先定位损坏或缺失的文件。禁止执行未授权的权重目录 Python。静态结果不等于 G1 通过，也不提供独立数值答案。见 [A3/A5 静态实测](../validation/s1_contract_2026-12-26.md)。
2. **检索与对照**：根据采集结果中的架构、量化和硬件查询 MindIE KB（优先 `framework=sglang`，`kb_explain` 一次只读一个固定版本的引用），并检索协调端两份知识库；对照 SGLang 模型/后端/量化/spec 代码与 cookbook/cli 配置、`sgl-kernel-npu` API、克隆的 `cannbot-knowledge`（`knowledge/model/inference/**/sglang*`、`apis/sgl_kernel_npu/`、`knowledge/ops/**`）、`sglang-kb`（`wiki/运行环境/`、`wiki/推理服务/`、`wiki/算子与编译/`、`SCHEMA.md`、`wiki/index.md`），以及可用的 HF/官方模型仓/vLLM-Ascend/MindIE 参考实现；记录冲突与适用条件，并把查询、命中/未命中及 `knowledge_gap` 记录到 `KNOWLEDGE_LOG.md`。
   - 允许公开检索时，在协调端用 `python3 -I -B "$SKILL/scripts/lookup_prs.py" --public-topic "$PUBLIC_TOPIC"` 查同类模型的早期适配、后续修复和优化。按需加 `--repo sgl-kernel-npu` 查相关算子。仅使用已知公开的模型族、架构或特性词，禁止发送内部模型名、权重路径、日志或配置。工具独立于容器里的三份采集脚本，无需登录或预装 `gh`。
   - GitHub 不通、限流、只返回部分结果或未命中时，脚本自动检索本地 `git log` 和合入差异。默认从当前目录和 skill 向上查找检出，也可用 `--checkout` 指定已有完整仓库。仅本地模式加 `--local-only`，不访问 GitHub。协调机没有相应仓库时，可同步该脚本到目标容器，以 `--local-only --checkout "$REPO"` 查询对应仓库。浅克隆会标明历史不全，不自动拉取历史。
   - 根据[上游案例](../learn/npu_bringup_pr_survey_2026-12-26.md)的经验，按提交核对代码和测试，区分示例参数、实现、实测及对应版本。为相关缺口保留一项边界测试。在 `KNOWLEDGE_LOG.md` 分开记录线上和本地的命中、提交、适用条件及缺口。本地无 PR 号的提交也能作为线索。未命中时继续核对固定版本源码和本地知识库。
3. **必要时的只读运行时探测**：meta-device 配置/模块树、tokenizer/chat template 渲染出的精确 token ids、safetensors header 参数表；不加载完整大权重，不在 CPU 上硬跑整模。
4. **算子/内核能力检索**（`references/operator-catalog.md`）：从契约推导必需算子；搜索克隆的 `cannbot-knowledge`（`apis/sgl_kernel_npu/`、`knowledge/ops/**`、SGLang kernel guides）、`sglang-kb`（`wiki/算子与编译/**` 等）、CANN `ops-transformer` 算子库（匹配 CANN 版本的分支：attention/MoE/MC2/GMM/MHC/posembedding/docs/tests）、`sgl-kernel-npu` docs/wrappers/csrc/tests、SGLang 现有 ops、**目标容器实际安装的运行时**（源码存在 ≠ 镜像已暴露）与安装包中的算子签名；产出 `OPERATOR_CATALOG.md`（候选 API/kernel、layout/dtype/量化/SKU/ABI 约束、可用性、缺口与内核工单），写新 kernel 前先查已有实现。
5. 产出 `MODEL_CONTRACT.md`：模型身份/哈希、模块图（attention/KV/state、MoE、norm/RoPE、多模态、spec/dspark）、权重命名与量化布局（W4A8/W8A8/QK/KV 混合条目、packing/scales）、prompt/tokenizer 协议、serving/并行/图约束、未知项与冲突、**适配差距清单**；每个关键字段标注来源与置信度（`authoritative`/`reference-code`/`inferred`/`unverified`）。
6. 在 `REFERENCES.md` 记录模型推荐的模板、采样参数和生成预算及来源。`ENDSTATE.md` 锁定拓扑、EvalScope 版本、题集摘要、正确率下限和上述参数。独立 logits、FP32 切片和同输入重复性仅用于有针对性的诊断，不作为准入要求。
7. 更新 `CONTEXT.md`、`KNOWLEDGE_LOG.md`、`reports/gates.md` 与 `STATE.md`（转 `S2` 或 `blocked`）。

### S2 ADAPT

1. 按每个待验证的缺口委派专项适配 worker：读取 `MODEL_CONTRACT.md` 的差距清单与权重命名/量化布局；对照 SGLang `python/sglang/srt/models/` 现有实现，逐项完成模型类/权重映射/量化算子/配置字段/processor 适配。**最小可用路径优先**：先用默认/auto KV cache、可用浮点 attention 路径和文本路径跑通基础加载/服务，不要把 checkpoint 量化元数据中的 INT8/FA 字段直接变成强制 CLI 参数；高级特性记录为后续 work order。
   - 按 S1 记录的边界样例，逐投影核对混精度、尺度与偏移、切分顺序和激活公式。合并权重前检查各分支能否共用量化与布局，记录实际安装的算子包版本。基础路径保持模型精度，先推迟非必需加速。
2. **用能回答问题的最小实测**。纯配置、键映射、数学语义等可直接在 CPU 上验证。若必须伪造 `torch_npu`、算子、设备发现或通信才能运行，已授权 `direct` 时优先用真实设备，不等待无关 CPU 套件或模拟环境跑通。Worker 可自行发起授权范围内的算子测试、真实加载、最小服务和失败重试，无需等待 PM 逐次许可。`static-only` 只做授权静态工作，列出未验项。
3. 实机前核对容器、只读权重、实际代码和补丁、设备健康与占用、端口。按[并发与设备使用](#33-并发与设备使用)选卡；整模任务不因忙碌缩卡。将脚本或补丁通过 SSH 与 `docker exec -i` 同步，保留脚本、提交、SHA256、退出码和失败证据。按“复现 → 查证 → 最小修复 → 原用例重测”推进，不因首次失败结束。目标是用集成后的最小文本路径完成一次请求。若在 S2 停止，按约定清理或明确交接，不自动留下服务。

### S3 BASELINE

1. **复用或启动**：优先接续 S2 已验证的服务。核对实际加载的版本和补丁、权重、拓扑、启动参数、PID/进程组、端口与健康状态。保留原负责人，或明确完成所有权转移。变更影响运行路径、残留调试钩子或服务已退出时才重启；归属不明先对账。需要新脚本时先读模型 cookbook、S1 契约和成功的 E0 完整回执。Agent 参考 `assets/serve/serve.sh`，以及 `assets/bench/` 下的纯 P（`bench_16k_0k_r0_p0_cc32_rr0_n64.sh`）和纯 D（`bench_16k_1k_r100_p1_cc32_rr0_n64.sh`），在独立试验目录中编写本模型的实际脚本，不改公共样例。启动脚本写清路径、模型名、平台环境、并行度、后端和真实特性参数；压测脚本核实工具目录、服务端点、DP、物理卡数与场景。保存为 `scripts/<完整模型名>/serve/mix/serve.sh`、`bench/bench_<规格>.sh`，两份压测脚本均固定并发 32、正式 64 条，不传阶段参数。变体另存，不覆盖基线。
2. **实跑核验**：样例是真实命令，静态任务只读和 `bash -n`，不执行脚本。授权实跑后按 E0 实际设备和模型调整参数。兼容的单组 MoE 优先让 TP、EP、Attention DP 都等于逻辑设备数，示例 A3 为 16；不要再把独立副本 `--dp-size` 也设成 16。AISBench 的 `--npu_num` 按物理卡数（示例 8），纯 D 的 `--dp` 按需要预热的缓存副本数（示例 16）。纯 P 示例用 `--disable-radix-cache` 减少复用。已有服务仅命中少量公共前缀时可直接测 P。纯 D 开启 radix，用原生 `--prefix_test` 预热，`--repeat_rate 100%` 指数据重复率。两组分开测，记录实际命中率。脚本同步并核验 SHA256，核实权重和 KV 缓存的显存需求、设备与端口空闲、`tools/config.py`、`/health` 及 `/server_info` 后发压。
   - `serve.sh` 展示常用调优参数，不是初次拉起必须具备的能力。最小路径先关闭图和可选融合；S4/S5 再逐项叠加。按模型与实机复核上下文、内存、页大小、请求数和图 batch。示例 `30720 / 16 = 1920` 是每个 Attention DP rank 的分块大小，额外 JSON 字段 `fused_op_max_tokens_per_rank` 仅用于明确支持它的版本。`--trust-remote-code` 仅对已审核并获授权的模型代码保留。
3. **基础验收**：S3 检查 G1 加载、G3 状态、G4 服务。复用 S2 同配置的真实问答，否则按 `references/gates.md` 用一次 `curl` 提问。最终回答应正常结束、切题且正确，措辞不限。空答、乱码、循环或仅 HTTP 200 不算通过。截断则增加输出预算再试。
4. **失败回路**：失败时停在当前门，采集日志/错误码 → 各 rank 日志、CANN 诊断和知识库检索 → 委派分诊/适配 worker 给最小修复（模型/loader/quant/kernel/config）→ 从最早失败门重跑；每次尝试新建 `trials/<id>/`，不覆盖历史。不要在首个启动/适配报错处直接停止。
5. 以官方 AISBench 记录未采集 profiling 的基线。性能不达标是调优的起点。派发或启动 S3.5、S4 或 S5 前（含恢复），PM 核实 G1、G3、G4 均通过，已知故障均已解决。G2 按计划留待 S6，不需豁免。推理路径改变时，复查一次问答和受影响的检查项，不逐个候选跑 GPQA。

### S2/S3 按需分支：定位第一个数值分歧

只有 GPQA 有效低分、明确数值或状态缺陷，或用户单独要求可复现性测试时，才进行该诊断。温度为 0 时的自然生成差异不能单独触发失败或阻塞验收。PM 将失败样本、标准和服务归属交给一名负责人。具体操作以 skill 的 `references/precision-debugging.md` 为准。

1. **分类**：先验证相同形状重复推理，再改变批大小、行序和相邻请求，最后按需比较状态复用、图和并行路径。相同条件已失败就先查这一对，不继续枚举开关。模型自身对照可辅助定位 G3，不能替代 G2 的正式 GPQA 评测。
2. **固定历史**：冻结实际输入与生成 Token ID、位置及采样。逐步检查采样前后的分数与决策；出现分歧后向两侧喂入同一串 Token，不让不同历史混入下一步。首次选词差异不等于首次数值差异。
3. **从层到算子**：先对齐逻辑行、分片及归约边界，验证 embedding。按层保留小摘要，找最后相同、首次不同的位置，再对异常层的算子输入、输出和隐含状态取证。区分微小舍入、离散选择翻转与状态错误。检查干预后问题仍能复现。
4. **独立重放**：在最小必要设备组重放捕获输入，只改变一个变量，检查差异消失并能重新引入。结论区分“已复现”“已定位”“已验证修复”，用原用例与原阈值复验；探针未命中、参考不等价或未能复现的部分明确留空。

参考上游实证：[逐算子摘要定位 Top-K](https://github.com/sgl-project/sglang/pull/49815)、[固定输入比较 Logprob](https://github.com/sgl-project/sglang/pull/42611)、[MoE 跨块重排](https://github.com/sgl-project/sglang/pull/58404)、[Ascend 路由回读与确定性](https://github.com/sgl-project/sglang/pull/50295)、[A3 激活隔离](https://github.com/sgl-project/sglang/pull/58326)。这些是诊断方法的来源，不是其他模型、量化或硬件的根因证明。

### S3.5 BASELINE DIAGNOSIS

PM 复用 S3 服务负责人，按[基础性能诊断](mindie_bringup_workflow_design.md#s35-基础性能诊断)分别短采 P、D，核查 Host 下发与设备空闲、通信及同步、Attention、Indexer、KV 和 S2 补丁。分析者读轨迹，服务仍由原负责人控制。先修复有实测依据的基础瓶颈，再复查受影响的门禁、轨迹和关闭采集后的正式成绩。没有可验证的修复时保留 S3 对照。

PM 在 `BOTTLENECKS.md` 保留两阶段证据与配置选择，在 `STATE.md` 记录 `stage: S3.5`、在途试验和未决项。进入 S4 或恢复时核对已验证的对照、证据路径和适用形状，只补缺失或已失效的部分。`stop_after=S3` 在基线后停，`stop_after=S3.5` 在诊断及修复复验后停，均不提前派发下一阶段。

### S4 FEATURES（按顺序实际适配）

S4/S5 先按 skill 的 `references/performance-tuning.md` 查实际运行版本的 SGLang 官方资料：按目标查 Ascend 参数调优指南，按平台查特性矩阵，按模型和量化查最佳实践；批处理与显存问题参考通用调优指南，调优过程中按需查 profiling 与算子指南。只读相关章节，不整篇加载。再与协调端两份知识库和 MindIE KB 交叉核对。把版本、章节、适用条件及拟验证改动写入 `KNOWLEDGE_LOG.md`，同一问题且版本未变时复用记录。

每项记录基线、实际改动、功能生效证据、回退开关和同口径结果。缺适配代码要补齐并重测。确实不适用的能力写明证据、影响范围和后续动作。

在 S4、S5 遇到持平或退化，当前 Worker 按[特性诊断规则](mindie_bringup_workflow_design.md#特性持平或变慢时如何判定)采集并分析对照和候选的短时 profiling。PM 可先保留对照配置。只有轨迹证明特性生效并解释实测结果时，才能判定当前场景无收益。恢复和交付时保留尚未查清的原因与下一步。

1. 先确定全卡切分方案，再建立同拓扑对照。长输入的 Prefill CP 和减少 KV 复制的 Decode CP 分别验证，记录跨卡归并的精度与通信代价。
2. 按长度、批量、稀疏率和页表形状核对 Attention 路径。检查索引展开、重复排序和可复用结果，保持注意力语义及精度。
3. 固定并发，分别比较分块预填充和准入策略。检查排队、抢占和实际批量，以及分块边界的状态传递。
4. 先试 Decode 图，再按适用性试 Prefill 图。检查未满批、空闲 rank、图回放时元数据更新和回退。
5. 对投机方案分别检查草稿、验证、草稿扩展。比较有效验证行与填充，按条件试紧凑验证。部分接受或拒绝后，用已提交前缀核对缓存位置、有效长度与回滚，不比对自由生成的下一 token。
6. 独立检查调度、传输及通信计算重叠。共享专家多流与融合分开测，核对图捕获时流是否正确汇合。
7. 先看集合通信，再验证专家分发与合并。有负载不均证据时，在相同 EP 拓扑对照 EPLB 和冗余专家，计入迁移成本及尾延迟，复核迁移后的量化布局和图地址。

### S5 FUSION & PROFILE（按实测结果择优）

1. 从 `OPERATOR_CATALOG.md` 选择现成融合实现，CANN 官方或模型厂商优先。验证安装版本、实际分发、数值和回退。
2. 对最佳组合分开采集短 P/D profiling。对照各 rank 上 Host 准备、通信和设备空闲时间，找出真正阻塞请求的步骤，记录在 `BOTTLENECKS.md`。
3. 优先去掉每轮重复的类型转换、转置和索引展开。在加载时折叠常量或重排权重前，检查缓存和草稿在内的所有消费者。仍有实测热点才考虑开发新融合算子，关闭采集后复测。
4. 有 Host 瓶颈时，沿关键路径检查动态索引、标量读回、设备到主机的拷贝和元数据同步。输入供给不足再看分词与进程亲和性。
5. 核对 KV、索引池、工作区的重复分配和预留，调整显存余量、批量和最大请求数，再固定服务搜索并发。分别报告容量变化、同并发性能和达标最大吞吐，保留原始 C32 结果。
6. 按[对照与择优规则](mindie_bringup_workflow_design.md#35-延迟约束下的吞吐择优)复测。继续用官方 AISBench、冻结语料和同口径 P/D 明细，区分预热、全程与原生稳态。AB/BA、质量和回退通过后才可晋级；D 缺证据不阻塞 P，不能以不完整的对照宣布达标。

### S6 DELIVER

1. **最终准确率**：先在最终配置上完成 G2，再停止本任务服务。用 E0 选定的 EvalScope、原始完整回执和 `assets/eval/eval_gpqa.sh`，按[统一判据](mindie_bringup_workflow_design.md#32-正确性门-g1g4)全量评测；只连核验过的回环端点或授权 SSH 隧道。保留 198 条预测和评审、原生报告及退出码。无效或低分按原因修复，重新验证受影响的路径并完整复测。确认进程、端口和设备已清理，保留失败及回滚证据。
2. 生成 `reports/final-report.md`：配置、源码、脚本 SHA256、G1–G4，逐项改动与收益、两阶段实际吞吐与 p95、可用工作点、未通过项及复现命令。
3. 把实跑脚本/辅助文件同步回用户指定的脚本/文档仓库位置（若配置了文档仓则按其 `scripts/<完整模型名>/` 规范）并核对 `sha256sum`；更新验证记录与索引。
4. 知识回流：将可复用结论、适用条件、证据、根因和修复写入本地报告，区分实证和假设；对外发布另需脱敏与授权。
5. 输出给用户的最终摘要（表格 + 路径），说明可复现入口、未解决问题与是否自动合入（默认不 commit/push）。

## 5. 状态文件与证据

- 状态与证据按 skill `references/gates.md`，固定执行次序与复测标准见 S3.5、S4、S5。
- 状态文件只由 PM 写；任何门禁结论在 `reports/gates.md` 里必须能追到具体 trial 目录/日志/脚本/哈希。
- 本开箱工作流按指定的 EvalScope GPQA-Diamond 协议验收，不改变仓库其他 CI 评测规则；修改特定组件前按仓库规则读取必读 skill（如 `speculative-naming`、`large-class-style`、`env-var-conventions`、`kernel-organization`）。
- 上下文节省原则：worker 返回摘要 + 路径；PM 需要细节时按需读取指定文件/行段，避免把大日志整块读入。

## 6. 防误用 / 红线

- 不按芯片名猜主机；先核对 alias/IP、hostname、容器、镜像 digest、时区。
- 无授权或设备、端口有冲突不运行；不终止无关作业。
- 不伪造门禁通过、不跳过 G1–G4、不事后放宽阈值；`waivers` 必须用户确认并记录。
- 按[整组负载](mindie_bringup_workflow_design.md#35-延迟约束下的吞吐择优)判断 P/D，允许 P 少量命中、D 少量补算。比较时保持语料一致，吞吐高也须满足延迟条件。
- 发现上游/MindIE 能力缺口如实写入报告与 KB（含证据等级），不把它包装成“已支持”。

## 7. 按需复用 SGLang 仓库 skills

`sglang` 仓 `.agents/skills/` 里的同级 skill 是可选参考，**按需调用即可，不是必过流程**：有用时用原生 `@skill` 或读取其 `SKILL.md`，结果留在当前 trial，记录 NPU 偏离；不引入额外协议、不因 skill 不可用而阻塞。常见例子：

- S2/S3 修改代码、内核、测试或服务故障时：`@kernel-organization`、`@large-class-style`、`@env-var-conventions`、`@speculative-naming`、`@sglang-prod-incident-triage`、`@debug-distributed-hang` 等按需参考
- S3.5 至 S5 可以使用 `@generate-profile`、`@llm-torch-profiler-analysis` 辅助采集和分析。工具可选。S3.5 必须分析基础路径，后续持平或退化时按特性诊断规则取证。正式计时关闭采集。
- 后续 graph/logprob/cookbook 等阶段按需参考相应同级 skill

## 8. 首个实机测试（Skill 验收）

2026-12-24 基础文本 bring-up 已在 A3 2.4 + B091 + 全新隔离容器/Codex 会话上实测跑通，详见 [基础 bring-up 实测结果](../validation/basic_bringup_result_2026-12-24.md)：

- 已完成 E0 环境自举（含 MindIE 安装/隐私修复/SSH/容器/权重/仓库核对）与模型契约、算子目录；
- G1 8 rank 真实加载通过（88420 源 key = 87777 加载 + 120 可选 FA + 523 文本路径视觉排除，必需缺失 0）；
- 最小文本服务 TP8 成功拉起，`/health`、`/server_info`、`/generate`、`/v1/chat/completions` HTTP 200，基本 chat 请求返回 `1+1=2`；
- G2 缺独立参考，显式记录 `unverifiable`；G3/G4 基础范围通过；服务已清理；
- 当前用户确认 SGLang 只做文本，多模态/视觉塔不作为当前验收范围；
- 产出 4 个最小适配补丁（loader/CLI/ModelSlim Ascend runner/OAI activation），并发现、修复了 skill 的最小路径、报错适配循环、static-only/stop_after 与 G2 非阻塞规则。

仍需按 [实机穿刺计划](../validation/pilot_a3_minimax_m3_1_w4a8.md) 继续验收：

- 按现行 G2 协议完成 EvalScope GPQA-Diamond 整模评测；上述历史 smoke 不补判；
- INT8 KV/attention/indexer/FAKQuant、DSpark/投机、NPU Graph、prefix/cache、PD/Router 等高级特性（逐项启用并回归）；
- S3.5 验证基线短采、关键路径归因、S2 补丁审计、修复复测和中断恢复。
- S4 按实际能力验证并行、Attention/KV、调度、图、投机、多流与通信，适用时再测 MoE 负载均衡。
- S5 验证融合、profiling、定向优化与并发择优，S6 交付、脚本回流与知识治理。
