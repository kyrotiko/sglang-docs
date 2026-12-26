# 首次 A3 实机穿刺计划：MiniMax-M3.1-Flash-W4A8

**简体中文** · [架构总览](../architecture.html) · [总体设计](../design/mindie_bringup_workflow_design.md) · [Skill 设计](../design/npu-model-bringup-skill-design.md)

> 状态：历史穿刺计划已保留；2026-12-24 已在 A3 2.4 + B091 上完成基础文本 bring-up 实测，详见 [基础 bring-up 实测结果](basic_bringup_result_2026-12-24.md)。目标是在 A3 机器上跑通 `/npu-model-bringup` 状态机，检验门禁、证据与交付链路，不预设必须一次收敛。
>
> 说明：本文件是当前环境的一份**具体试点实例**（含实际主机地址、代理、容器名与路径）；通用设计、skill 与模板使用占位参数，不包含任何个人机器信息。

## 1. 目标与资产

| 项目 | 内容 |
| --- | --- |
| 目标机器 | `192.168.25.214`（主）、`192.168.25.212`（备）——蓝区 A3，经本机 SOCKS5 `127.0.0.1:1081` 访问 |
| 容器 | `yy_test`（A3 镜像如 `cann9.2.0-a3-B090`，以实机 `docker inspect` 为准） |
| 权重 | `/home/weights/MiniMax-M3.1-Flash-W4A8`（214/212 均已同步，245G、92 个文件，SHA256 全量通过；`yy_test` 内 `/home/weights` 只读挂载） |
| 模型档案 | `architectures: MiniMaxM3SparseForConditionalGeneration`，`model_type: minimax_m3_vl`；`sim catalog` 已有 `minimax-m3.1-flash` |
| SGLang 现状 | `python/sglang/srt/models/` 已有 `minimax_m3.py`、`minimax_m3_vl.py`、`minimax_common/`、`dspark_minimax.py`；启动前需核对目标 commit 与容器内安装版本 |
| 工作目录 | 目标容器内的工作目录（如容器本地 `/workspace/bringup/<run_id>/`；**不默认挂载宿主机 `/home`**，仅将用户指定的模型目录只读挂载进容器） |
| 目标收敛比 | 默认 `r ≥ 0.8`，`r = achieved / S4 CEILING 锁定的校准上限`（先记录基线；`sim` 仅作先验，无法校准时标 `provisional` 并经用户确认） |

## 2. 上机前置条件（由 skill E0 自动检查/执行）

> 以下每一步都包含在 `/npu-model-bringup` 的 E0 环境自举中；上机前不需要手工准备，只需在 E0 报 `blocked` 时按提示处理。当前已知状态：本机已安装 MindIE-Agent 0.2.0（`mindie doctor` OK），但 `C:\Users\admin\.mindie\machines.json` 尚未注册 214/212；`~/.ssh/config` 尚未配置 A3 代理别名。

1. **本地 MindIE-Agent 可用**：`mindie doctor` 为 OK；如缺失，由 `scripts/e0/e0_bootstrap.py` 自动安装；若回执为 `blocked`，再查 `references/e0-recovery.md`。
2. **SSH 代理配置（让 MindIE-Agent 的 ssh 子进程能直连 A3）**：在 `~/.ssh/config` 增加（或者直接使用 PowerShell/cmd 验证过的相同配置）：

   ```sshconfig
   Host a3-214
       HostName 192.168.25.214
       User root
       IdentityFile C:/Users/admin/.ssh/id_ed25519
       ProxyCommand connect -5 -S 127.0.0.1:1081 %h %p

   Host a3-212
       HostName 192.168.25.212
       User root
       IdentityFile C:/Users/admin/.ssh/id_ed25519
       ProxyCommand connect -5 -S 127.0.0.1:1081 %h %p
   ```

   注意确认 MindIE-Agent 的 SSH 子进程能找到 `connect`（当前 Git Bash 中在 `/ucrt64/bin/connect`，若 ssh 子进程 PATH 找不到，将 `ProxyCommand` 写成 `connect` 的实际绝对路径）。配置后验证：

   ```bash
   mindie host add a3-214 --machine-type A3 --json
   mindie host add a3-212 --machine-type A3 --json
   mindie probe a3-214 --json
   mindie doctor --remote
   ```

   主机指纹已核对并写入 `known_hosts`：214 `SHA256:gUgCXhuqDuK1enRsjA5c/RFoluMHfM5oj8XjGstMxuo`，212 `SHA256:ySOyb08PAF6Jua95I5YhusuMjUKssAPtlqjHymKngUA`。
3. **容器与仓库**：登录 `yy_test` 核对该镜像、`/home/weights` 只读挂载、`/home/y00627667` 读写挂载；核对 SGLang 源码目录/commit、`python3`/`torch_npu`/CANN 版本；`npu-smi info` 确认卡状态。**本次 212 试点按用户声明确认为独享机器：NPU 访问模式记 `exclusive`，无需 HostQueue lease**；lease 检查跳过并记录 `lease: not_required`。
4. **磁盘与缓存**：`/home` 剩余空间满足日志/编译缓存；`TRITON_CACHE_DIR` 等按约定放在 `$HOME/.cache` 下。

## 3. 分阶段穿刺步骤

### P0：E0 环境自举 + S0 预检

先由 skill 执行 E0（`mindie doctor`、客户端接入、SSH/代理、`host add`/`probe`、容器/挂载/权重/仓库核对）。随后在 214 上（可先只读）：

```bash
mindie check env a3-214 --json
mindie check checkpoint a3-214:/home/weights/MiniMax-M3.1-Flash-W4A8 --arch A3 --tp 8 --json
mindie sim catalog minimax-m3.1-flash --json
mindie sim ceiling --model minimax-m3.1-flash --hardware a3 --num-devices 8 --quant w4a8 \
  --prompt-tokens <工作负载> --output-tokens <工作负载> --json
```

同时通过 MCP `kb_query` 查询 `sglang`/`minimax`/`A3` 相关知识，`kb_explain` 读取 pinned refs。产出 `CONTEXT.md`、`ENDSTATE.md`、`STATE.md`（阈值、工作负载、`M_fit` 初值与仿真上限先验、候选拓扑先写死；最终性能上限留待 S4 CEILING 校准并锁定）。

**通过条件**：目标/容器/权重/仓库身份核对无误；`check env` 无阻塞错误；`check checkpoint` 无架构/权重格式不兼容；已记录 `sim` 结果与档位（若 `sim` 对 w4a8 或该模型报缺口，记录后用允许档位继续，不阻塞基线）。

### P1：S1 CONTRACT 模型契约与参考源

从权重目录读取 `config.json`、`configuration_minimax_m3_vl.py`、`quant_model_description.json`、两个权重 index、safetensors header、`chat_template.jinja`、`processing_minimax.py`、`image_processor.py`、`video_processor.py`、`MiniMax-M3.1_best_practice.yaml` 等，对照 SGLang `minimax_m3*` 实现、cookbook、`cannbot-knowledge`（`knowledge/model/inference/**/sglang*`、`apis/sgl_kernel_npu/`）、`sglang-kb`（`wiki/运行环境/`、`wiki/推理服务/`、`wiki/算子与编译/`）及可用的 vLLM-Ascend/HF 参考实现，产出：

- `MODEL_CONTRACT.md`：模块/attention/KV/state/MoE/量化布局/prompt 协议/驱动契约/适配差距；每个字段带来源与置信度
- `OPERATOR_CATALOG.md`：模型所需算子对照 `sgl-kernel-npu`、SGLang、cannbot-knowledge（`apis/sgl_kernel_npu/`、`knowledge/ops/**`）、CANN `ops-transformer`（匹配 CANN 版本分支）、目标镜像实际运行时能力与缺口/工单
- `REFERENCES.md`：多源黄金参考输出计划（同权重其他引擎/HF/标准评测/切片参考），固定确定性提示、tokenizer/template hash、按 W4A8 精度区分的容差，并在 `ENDSTATE.md` 锁定 G2/G3 阈值；无独立参考则显式标 `G2 unverifiable`。CPU 仿真只作性能先验，不作数值参考

**通过条件**：`MODEL_CONTRACT.md`、`REFERENCES.md` 完整，契约字段有来源/置信度，参考源或 `G2 unverifiable` 缺口已记录；G2 参考缺口不阻塞进入 S2，最迟在 S3 执行/接受 G2 前补参考或由用户确认接受 unverifiable。

### P2：S2 适配（G1）

按 `MODEL_CONTRACT.md` 的差距清单检查权重键命名、量化格式 W4A8、dspark 草稿模型、多模态字段等；在目标机 CPU 上做导入/配置解析/权重映射检查；必要时写 patch 并记录 SHA256。**通过条件**：G1 证据齐全（见 skill `references/gates.md`）。

### P3：S3 基线与 G2–G4

按 `sglang-docs/CLAUDE.md` 规范创建首批启动脚本：

```text
sglang-docs/scripts/MiniMax-M3.1-Flash-W4A8/serve/mix/serve.sh
```

同步到 `yy_test` 内工作目录，按 `mindie lease run a3-214 --container yy_test --count 8 --service-port auto --wait 60 --background --timeout ... -- <启动命令>` 启动；记录 lease/端口/PID/`start.argv`。依次完成：

- **G2**：固定 prompt 切片 logits/输出的参考对比（阈值已在 `ENDSTATE.md` 预注册；无可用参考时先记录缺口，不伪造通过）。
- **G3**：前缀缓存复用一致性、并发隔离、graph（如启用）replay vs eager、投机（如启用）接受率与输出一致性。
- **G4**：真实 tokenizer 探针与 `/metrics` 快照、TTFT/TPOT 分位、preemption=0、KV 利用率与 trial 元数据。

**通过条件**：门禁要么有证据通过，要么给出真实分诊结论/blocker；任何一次失败都保留 trial 目录与日志；记录 baseline KPI 与 profile 路径后转 S4 CEILING。

### P4：S4 CEILING 性能上限评估与目标基线锁定

在调优前固定指标/workload digest/精度/量化/拓扑，完成：

- **L0/L1/L2 上限**：分别计算理论解析上界、目标机校准后可达成上限（S5 停止门分母）与 oracle 最佳内核组合上界；分解 `M_fit`、compute/memory/communication/latency floor，并按 prefill/decode 分开、显式处理 MoE top-k、W4A8/W8A8 混合量化、DSpark 接受率等因子。
- **目标机 microbench**：实测 HBM 带宽、GEMM（目标精度）、attention prefill/decode、MoE grouped GEMM/dispatch/combine、集合通信、launch/graph/host gap；记录命令、形状、原始输出与 SHA256。若 `mindie workflow calibrate-stack` 可用则记录 bundle hash 与准入档位；`sim ceiling` 只作先验，不直接当锁定上限。
- **trace 对账**：用 P3 baseline profile 核对 `T_obs = L_compulsory + Δ_core + Δ_outer` 与 `L_compulsory` 残差，偏差过大先复核形状/精度/拓扑假设。
- **产出与锁定**：写 `PERF_CEILING.md`，更新 `ENDSTATE.md` 锁定 metric/workload digest/precision/topology/baseline KPI 与 profile 路径/硬件软件快照/L0-L2 或显式 `provisional/unavailable`/微基准证据与 hash/admission tier/trace 对账/`target_ratio`/目标 KPI/SLO/更新策略。
- 若 `sim` 超时或校准证据不足，如实标 `provisional/unavailable` 并向用户请求明确 target/SLO 或记录接受 provisional 的决定；不编造数字。

**通过条件**：`PERF_CEILING.md` 与 `ENDSTATE.md` 已锁定（或用户明确记录 provisional 目标）后，才允许进入 S5。

### P5：S5 性能收敛首轮

采集短 profile（msprof）→ `mindie profiler analyze --root <path> --auto-step --target a3-214 --json` → 基于 P4 锁定上限写 `BOTTLENECKS.md`（prefill/decode 分开、形状/dtype/调用者/占比）→ 计算 baseline `r = achieved / PERF_CEILING 校准上限` → 选一个最高杠杆项（L1 配置或 L2 使能；暂不默认动 L3 kernel，除非热点证据明确）→ AB/BA + 回归 → 记录到实验台账。若预算内无法达到 `target_ratio`，记录 `stop_budget` 或继续；不得降工作负载、精度或改写 S4 上限定义凑数。

### P6：S6 交付与恢复验证

- 停服、释放租约，确认无残留进程；
- 产出 `reports/final-report.md`、`reports/gates.md`（含 `PERF_CEILING.md` 锁定摘要：上限层级、校准档位/hash、workload digest、`target_ratio`、目标 SLO、baseline vs 最终 KPI 与 `r`），同步实际运行脚本回 `sglang-docs/scripts/MiniMax-M3.1-Flash-W4A8/` 并核对 `sha256sum`；
- 用 `mindie kb distill` 记录本轮发现（如 W4A8 权重映射、Ascend 启动参数、报错签名），`kb lint`/`kb redact` 通过；
- **恢复测试**：在 S3 或 S5 中人为中断一次（或停掉会话），重新读取 `STATE.md` 确认能定位最近通过的门与在途 lease/trial，不重复已完成步骤。

## 4. 结果记录模板

每轮试验创建 `/home/y00627667/work/<run_id>/trials/<trial-id>/meta.json`（示例字段）：

```json
{
  "run_id": "<run_id>",
  "trial_id": "<trial-id>",
  "machine_ip": "192.168.25.214",
  "role": "mix",
  "timezone": "Asia/Shanghai",
  "container": "yy_test",
  "image_id": "<docker inspect 镜像 ID>",
  "source_commit": "<sglang repo commit>",
  "script_path": "sglang-docs/scripts/MiniMax-M3.1-Flash-W4A8/serve/mix/serve.sh",
  "script_sha256": "<sha256>",
  "params": {"tp": 8, "dp": 1, "quant": "w4a8", "model_path": "/home/weights/MiniMax-M3.1-Flash-W4A8"},
  "workload_digest": "<fixed prompt/output/concurrency descriptor>",
  "perf_ceiling_snapshot": "<PERF_CEILING.md sha256 + admission tier + target_ratio>",
  "exit_code": 0,
  "outputs": ["serve/startup.log", "profiles/", "results/"]
}
```

## 5. 风险与预期阻塞

- 214/212 如按共享机器使用，可能被其他任务占卡或占用端口：先查 lease/queue，必要时换机或等待，不抢占；本次 212 按独享声明走 `exclusive` 模式。

## 6. 已知遗留问题（2026-12-22 记录）

| 编号 | 问题 | 现象与证据 | 当前处理 / 后续 |
| --- | --- | --- | --- |
| L1 | **MindIE-Agent v0.2.0 HostQueue 助手不兼容目标宿主 Python 3.9** | 212 宿主机 `/usr/bin/python3` 为 3.9.9；`mindie lease status 192.168.25.212 --json` 返回 `host_queue_empty_response`，助手加载 `mindie_agent/core/process.py` 时 `TypeError: unsupported operand type(s) for \|: 'type' and 'NoneType'`（租约助手通过 SSH 在宿主上以 `python3` 执行，容器 Python 3.12 无法替代）。见 Codex 测试 run2 `trials/e0-bootstrap/results/lease-status-initial.stdout` | 本次用户确认机器独享，`exclusive` 模式跳过 lease 门禁并记录 `lease: not_required`；共享机器场景需宿主提供 Python ≥3.10/3.11 或修复 MindIE-Agent HostQueue 兼容性。后续跟进上游修复 |
| L2 | `mindie probe` 在宿主 FUSE 挂载上因 `df` 卡住而超时 | 212 宿主 `df` 遇 `fuse.mfs` 进入 D 状态，`mindie probe` 触发 `probe_deadline_exceeded`；`--timeout` 无法扩大内部约 15s 上限。见 Codex 测试 run1/run2 诊断日志 | Skill 已支持记录 `probe: degraded` + 证据，并用只读 `npu-smi`/容器盘点继续；上游可考虑将 probe 的 `df` 限定到相关挂载或加 kill-after |
| L3 | **MindIE-Agent v0.2.0 `mindie container create` 生成的远端 provisioning 脚本超过 10 KiB 上限** | 使用 `--framework generic --no-bind --no-privileged --device-ids 0..15 --shm-size 32g --owner ...` 加两个 `--mount` 时返回 `{"error_code":"provision_script_too_large","exit_code":1,"message":"Provision script size 10682 bytes exceeds 10240 bytes."}`；见 Codex 测试 run3 `trials/e0-bootstrap/results/container-create.meta.json` / `container-create.stdout`（同一轮 fallback 目标侧 `docker create` 成功） | Skill 已改为默认只挂载用户指定的模型目录（去掉额外 `work_root` mount，减少脚本长度）；仍超限时精简参数（少传 `--device-ids`/`--owner`/缩短名称等）重试，或回退到目标侧 `docker create`（保留相同挂载策略并记录完整命令）。上游可提高 10 KiB 上限或精简生成脚本 |
- `mindie check env --framework` 在 v0.2.0 仅支持 `vllm-ascend`：SGLang 环境项需自建检查并如实记录。
- `sim` 对 `minimax-m3.1-flash` + A3 + `w4a8` 的认证覆盖可能不足：记录档位（`structural_probe`/`counterfactual_hypothesis`），不要伪称认证值。
- 模型是 W4A8 + 多模态 `minimax_m3_vl` 架构，SGLang Ascend 侧可能缺量化算子/权重映射/dspark 支持：在 S1/S2/G1 阶段如实暴露，不绕过。
- 远端工具经 SOCKS5：先验证 `mindie probe`/`remote_Bash` 可用再开始；不要在未验证时假设主机可达。

## 7. 2026-12-24 基础文本 bring-up 实测摘要

详见 [basic_bringup_result_2026-12-24.md](basic_bringup_result_2026-12-24.md)。

- 目标：A3 `199.17.2.4`，镜像 `cann9.2.0-a3-B091`，容器 `bringup-m31-basic-20261224T062721Z-107ade`
- 范围：E0 → S0 → S1 → S2(G1) → S3 基础文本服务 smoke；`stop_after=S3 basic smoke`，未进入 S4/S5
- 结果：G1 PASS（8 TP rank，88420 源 key = 87777 加载 + 120 可选 FA + 523 文本路径视觉排除，必需缺失 0）；G2=`unverifiable`（用户接受）；G3/G4 基础范围 PASS；服务优雅停止并清理
- 基本 chat 请求返回：`<mm:think>We need answer only number. 1+1=2.</mm:think>2`
- 适配：4 个最小补丁（ModelSlim 基础 loader、CLI `%`、Ascend MoE runner、MiniMax OAI activation），组合补丁 SHA256 `051280875cf290cd59bcad3f4f1a30558a43aae2083a21dc61a43a12fee2b7d8`
- 当前用户确认 SGLang 只做文本，多模态/视觉塔暂不纳入验收
- 后续：补独立 G2 参考，逐项启用文本相关高级特性（INT8 KV/attention/indexer、DSpark、graph、prefix/cache、PD/Router 等）并做回归，再进入 S4 CEILING
