# MindIE-Agent v0.2.0 实测问题清单

**记录日期**：2026-12-22  
**测试环境**：Codex CLI 0.179.0 隔离容器（Linux，Python 3.11.2）→ 通过 SSH 操作 A3 212（宿主 Python 3.9.9）；目标镜像 `swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B070`（容器内 Python 3.12.15、torch_npu 2.13.0、CANN 9.2.0）；MindIE-Agent 均从源码 `c0c3e2f39372354441c436827caa09a149dc4df6` 以 `--airgap` 离线安装（v0.2.0）。  
**说明**：以下均为实测遇到的 MindIE-Agent 报错/异常或需要开发者确认的行为；环境侧问题单列在最后，不混入工具缺陷结论。

## 1. 安装与分发

| ID | 能力/命令 | 实际报错 / 输出 | 复现与证据 | 影响与临时绕过 |
| --- | --- | --- | --- | --- |
| MA-01 | 官方安装脚本下载 | `curl -fsSL https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/install.sh` 返回 `<!DOCTYPE html>` 页面；`releases/download/v0.2.0/...` 返回 404 | 多次独立运行均复现；安装流程保存了被拒绝的 HTML 响应 | 官方在线安装不可用；改用源码 `build_release.py` + `install.py --airgap --bundle-dir` |
| MA-02 | `scripts/install.py` 初始化 `privacy.json` / `mindie doctor` | 初始写 `"scope_key": "global"`，但 `mindie_agent/core/consent.py` 只接受 `local`/`explicit_global`/`tier_only`/`project_roots`；`doctor` exit=1：`privacy.json is unreadable or corrupt (consent_schema_invalid)`、`CONSENT_UNAVAILABLE` | 每次全新安装后首次 `mindie doctor --json` 必现 | 用 `mindie sharing set local-only --updated-by install --json` 重写后恢复；建议修复 installer 初始值或做兼容 |

## 2. 主机注册、probe 与租约

| ID | 能力/命令 | 实际报错 / 输出 | 复现与证据 | 影响与临时绕过 |
| --- | --- | --- | --- | --- |
| MA-03 | `mindie host add 192.168.25.212 --machine-type A3 --json` | `error_code: probe_deadline_exceeded`，`"ok": false`，但 `"registered": true`；登记结果 `reachable:false`、`tags:["unreachable"]`，命令 exit=1 | 在 `mindie probe` 超时的机器上复现；`host list` 可见已注册记录 | 部分成功语义不清晰（失败却已写入 registry），调用方需额外检查 `host list`；建议明确返回 receipt 或分离注册与探测 |
| MA-04 | `mindie probe <alias> --json` / `mindie probe --refresh --timeout 60` | `probe_deadline_exceeded` / `Host probe exceeded 10.00s global deadline` / `ssh probe timed out`（实际约 14.75s）；`--timeout` 无法扩大内部上限 | 212 宿主 `df` 遇 `fuse.mfs`（`192.168.25.209:9421`）进入 D 状态 `/proc/<pid>/wchan=request_wait_answer`；重放官方 probe 脚本停在 `===DF=== timeout 3 df -PT -BG \| tail -n +2`（exit=124）；`df` 进程残留需清理 | `probe` 无法返回硬件/容器信息，且内部 deadline 不可配；建议 probe 的 `df` 限定到目标挂载/加 `--kill-after`/隔离或异步，并提供分步骤诊断入口 |
| MA-05 | `mindie lease status 192.168.25.212 --json` | exit=1，`host_queue_empty_response`；远端 helper `/var/tmp/mindie-coord/v2/scripts/hq-*.py` 经宿主 `/usr/lib64/python3.9/runpy.py` 加载 `mindie_agent/core/process.py` 报 `TypeError: unsupported operand type(s) for \|: 'type' and 'NoneType'` | 212 宿主 `/usr/bin/python3` 为 3.9.9；容器 Python 3.12 正常；见测试 run1/2 的 `lease-status-initial.stdout` | 租约在 Python 3.9 宿主上不可用；文档未说明 HostQueue 需要宿主 Python ≥3.10/3.11；建议兼容 3.9 语法或明确要求/可配置宿主解释器。本次用户声明独享，改用 `exclusive` 模式 |

## 3. 容器创建

> **2026-12-26 更新（MA-15 复现）**：run21 的 `IMAGE_CANN_MISMATCH` 回执明确是 `submission=not_sent`、`effect_state=not_applied`。MindIE-Agent 0.2.0 的 `coord/image_resolver.py:209` 比较宿主 Toolkit 与镜像标记的主次版本。本次宿主 Toolkit 8.5.0、驱动 25.5.1，容器 Toolkit 9.2.0，未挂宿主 Toolkit。原生 Docker 用该镜像创建成功；这不代表设备运行时可用，`-8020` 与运行时计数 0 需单独定位。**自 run22 起，工作流只用原生 Docker 创建容器。** 下文保留历史回执供工具开发者复现，不是当前操作指引。

| ID | 能力/命令 | 实际报错 / 输出 | 复现与证据 | 影响与临时绕过 |
| --- | --- | --- | --- | --- |
| MA-06 | `mindie container create <alias> --image <image> --name <name> --framework generic --no-bind --no-privileged --device-ids 0..15 --shm-size 32g --owner <run> --mount <weights>:<weights>:ro --mount <work_root>:<work_root>:rw --timeout 180 --json` | exit=1：`{"error_code":"provision_script_too_large","message":"Provision script size 10682 bytes exceeds 10240 bytes."}` | 测试 run3 `trials/e0-bootstrap/results/container-create.*`；同轮目标侧 `docker create` 成功 | 约 10 KiB 上限未在文档体现，参数稍多即失败；最小参数（仅镜像/名称/`--framework generic --no-bind --mount weights:ro`）在 run5 成功；建议提高上限或精简生成脚本/明确说明 |
| MA-07 | `mindie container create` 成功回执（`receipt_warning`） | `"/opt/mindie-agent is missing on 192.168.25.212; container ... lacks mounted mindie-agent CLI and kernel templates. Sync /opt/mindie-agent to enable them."` | run5 容器创建回执；容器内没有 `/opt/mindie-agent` | 非致命 warning，但会让容器内缺 mindie-agent CLI/kernel templates；需在安装/文档中说明如何同步或自动处理 |
| MA-08 | `mindie container create` 自动挂载宿主缓存 | 默认额外挂载 `/var/tmp/mindie-compile-cache/root -> /var/cache/mindie-compile`、ccache 等缓存目录 | run5 `docker inspect` mount 列表（13 个挂载，含 2 个编译缓存） | 缓存挂载本身可接受（用户确认）；仅记录以便文档说明默认挂载范围，不视为故障 |
| MA-14 | `mindie container create <alias> --image ... --name ... --framework generic --no-bind --mount <weights>:<weights>:ro --json` | exit=1，`{"error_code":"container_observation_error","message":"Fail-closed abort inspecting container 'bringup-minimax-m31-flash-w4a8-20261223T103957Z' on 199.17.2.4: ssh command timed out"}`；容器未实际创建，随后目标侧直接 SSH + `docker create` 成功 | run7（2026-12-23，目标 199.17.2.4）日志与 `trials/e0/results/container-create.json` | 创建后快速观测/检查在 SSH 上超时导致 fail-closed abort；建议排查观测命令的 SSH 超时/df 挂载依赖，或在确认容器不存在后提供可重试路径；当前需用严格 SSH 确认不存在后回退 `docker create` |

## 4. S0 预检 / 仿真 / 知识

| ID | 能力/命令 | 实际报错 / 输出 | 复现与证据 | 影响与临时绕过 |
| --- | --- | --- | --- | --- |
| MA-09 | `mindie sim catalog MiniMax-M3.1-Flash-W4A8 --json` | exit=2，`INVALID_ARGUMENTS` / `[SIM_CATALOG_NOT_FOUND] name='MiniMax-M3.1-Flash-W4A8': Catalog entry 'MiniMax-M3.1-Flash-W4A8' not found in models or hardware SKUs.` | 同一 catalog 有别名 `MiniMax-M3.1-Flash` / `minimax-m3.1-flash`，但不接受带量化后缀的完整模型名 | 用户给的完整模型名无法直接查 catalog；建议支持规格化/模糊匹配或在错误中列出最接近匹配项 |
| MA-10 | `mindie sim ceiling --model /home/weights/MiniMax-M3.1-Flash-W4A8 --hardware a3 --num-devices 16 --quant w4a8 --prompt-tokens 4096 --output-tokens 128 --max-num-seqs 1 --admission-tier structural_probe --no-auto-calibration --budget-s 180 --json --stdout-only` | exit=3，`SIM_BUDGET_EXHAUSTED`；`completed_cells=1`，`feasible_cells=0`，`points[].status=budget_exhausted`、`coverage_status=deadline_exceeded`；30s 首跑和 180s 重试都无可用 ceiling 数值。run7 另以 `--model minimax-m3.1-flash --budget-s 20 --admission-tier structural_probe` 在 120s 外部上限内未返回（exit 124 timeout），无 ceiling | 测试 run5 `trials/s0-001` / `s0-003`、run7 `trials/s0-followup/results/sim-ceiling-structural.json`；`sim catalog` 的 A3 SKU 为 `Ascend910_9392`，仅 16/20 primitives 已标定 | 无法得到物理上限/达标比率；建议排查该模型+A3+w4a8 求解收敛/超预算问题，或在 output 中给出可操作诊断（如缺 primitives/模型覆盖） |
| MA-11 | `mindie check checkpoint <weights> --arch A3 --tp 16 --json` | 返回 `valid:true` 但 `declared_quantization: "W8A8_DYNAMIC"`、`quantization_family:"int8"`、`quantization_schemes` 同时含 `W4A8_DYNAMIC`/`W8A8_DYNAMIC`；模型实际为 `MiniMax-M3.1-Flash-W4A8` 混合量化 | 测试 run5 `trials/s0-001/results/check-checkpoint-tp16.stdout`；`quant_model_description.json` 中 W4A8_DYNAMIC 条目 82,944 条、W8A8_DYNAMIC 3,997 条 | 顶层 `declared_quantization` 容易被误读为纯 W8A8，可能误导后续容量/兼容性判断；建议返回混合量化摘要或标注 dominant/mixed |
| MA-12 | `mindie check env --framework`（SGLang 场景） | CLI 仅接受 `vllm-ascend`；默认输出 `framework: "vllm-ascend"`，无 SGLang 规则集 | `mindie check env --help` 与 run5 `check-env` 输出 | SGLang 场景只能用通用项，需在文档明确并考虑支持 sglang 规则集 |
| MA-13 | `mindie remote job wait --job-id <id> --timeout 30 --json` | 作业仍运行时返回 `is_error:true`、exit=11、`error_code:"job_wait_timeout"`、`message:"Timed out waiting for remote job ... (still running)."`、`effect_state:"unknown"` | 测试 run5 等待 180s sim ceiling 作业时出现；稍后作业自行完成（exit 0） | `wait` 超时被表达为 error/unknown；调用方需额外 `status/list` 对账；建议文档说明或返回可区分的 still_running 状态 |

## 5. 环境侧问题（非 MindIE-Agent 缺陷，单列避免误报）

- **GitHub 拉取**：212 容器直连 GitHub 时 `git clone` 出现 `RPC failed; curl 16 Error in the HTTP2 framing layer`、HTTP/1.1 超时；用户提供临时代理 `https://v4.gh-proxy.org/https://github.com/kyrotiko/sglang.git` 后可用。属网络环境，不属于 MindIE-Agent 代码缺陷。
- **非特权容器 NPU 不可见**：手动 `docker create`（无 `--privileged`，仅显式 device/mount）时 `torch_npu.npu.device_count()==0`，出现 `dcmi model initialized failed, because the device is used. ret is -8020`；重建为 `--privileged` 后 `device_count=16`。属 Ascend 容器/设备配置细节（`mindie container create` 默认 privileged），供 skill 环境配置参考。
- **Codex internal**：`failed to renew cache TTL: EOF while parsing a value` 为 Codex CLI 自身日志，不记为 MindIE-Agent 问题。

## 6. 2026-12-24 补充实测（A3 2.3/2.4，B091）

**补充环境**：Codex CLI 0.179.0 隔离容器（Linux，Python 3.11.2）→ 通过 SSH 操作 A3 `199.17.2.3` / `199.17.2.4`；目标镜像 `swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B091`（容器内 Python 3.12.15、torch_npu 2.13.0、CANN 9.2.0）；MindIE-Agent v0.2.0 由源码构建后离线安装。以下仍是实测异常或需开发者确认的行为，环境侧问题不混入。

| ID | 能力/命令 | 实际报错 / 输出 | 复现与证据 | 影响与临时绕过 |
| --- | --- | --- | --- | --- |
| MA-15 | `mindie container create <alias> --image ...B091 ... --json` | exit=2，`error_code: image_cann_mismatch`：`Image '...B091' declares CANN 9.2.0 (major.minor=9.2), which mismatches host CANN 8.5.0 (major.minor=8.5).`；建议选择 CANN 8.5.x 镜像，原因为宿主机 toolkit/probe 版本与目标镜像不一致 | 2026-12-24 A3 2.3 run9 `trials/e0-local/evidence/container-create.log`、`container-create.json`（`effect_state:not_applied`）；同一镜像用目标侧 Docker create 可正常运行，容器内 CANN/torch_npu/设备可见性验证通过 | 拒绝创建但不提示如何确认目标镜像实际 CANN 版本；建议允许显式覆盖该检查或支持以镜像内 CANN 为准，并在错误中给出检测到的双方版本来源；当前回退到目标侧 `docker create` 使用精确镜像 ID |
| MA-16 | `mindie host add <alias> --machine-type A3 --json`（从已有 `~/.ssh/config` 自动导入） | `registered:true`，但 `machine.identity_file: null`、`probe.error_code: probe_deadline_exceeded`；随后 `mindie doctor --remote` 报告 `readable identity files=0 ... credentials unverified for 1 target(s) without an identity file` | 2026-12-24 run9 `trials/e0-local/evidence/host-add.log`、`e0-register-explicit-key`、`doctor-remote.log`；run12 同一问题再次出现，显式加 `--identity-file <path>` 后注册成功并可 SSH/probe | 自动导入未把 `~/.ssh/config` 的 IdentityFile 写入 registry，后续命令误用无身份文件路径；建议自动导入 IdentityFile 或在 `host add` 输出中明确提示必须显式传 `--identity-file` |
| MA-17 | `mindie check checkpoint <target>:<weights_path> --arch A3 --tp 16 --json` | `is_error:true`、`error_code: remote_python_nonzero_exit`，远端助手抛 `RuntimeError: The MindIE checkpoint helper requires Python 3.11 or newer`；目标宿主 `/usr/bin/python3` 为 3.9.9 | 2026-12-24 run9 `trials/s0-preflight/results/checkpoint.json`（调用失败）；在容器 Python 3.12 中运行官方 wheel 的 check checkpoint，`trials/s0-checkpoint-native/results/checkpoint.json` 成功（`valid:true`、`structurally_valid:true`、62 shards complete、`fits_hbm:null`） | 未说明远端 checkpoint helper 需要 Python ≥3.11，也不自动选择容器内 Python；建议文档/错误信息给出运行时要求，或支持指定远端 Python 解释器；当前在目标容器隔离使用官方 wheel 验证 |
| MA-18 | `mindie container list/inspect <alias> --name <container> --json`（容器已由 Docker fallback 创建后） | `error_code: container_observation_error`，`Failed to inspect container '...' on <target>: ssh command timed out`；同一时期严格 SSH + `docker inspect` 可成功 | 2026-12-24 run9 `trials/e0-local/evidence/container-inspect-final.log`、`container-list.log`；run8/run12 也出现容器清单/观测瞬态超时，详见对应 `tool-and-skill-issues.md` | 容器已存在但工具 fail-closed，调用方需把工具观测超时与容器真实状态分开；建议复用严格 SSH 连接/缩小 inspect 命令，或在超时后自动回退原生 Docker 检查 |
| MA-19 | `mindie profiler inspect-op[-abi]` / `mindie kernel` 算子 ABI 查询 | 部分常见算子名称 lookup 返回 `not catalogued`（如 GroupedMatmul / SparseFlashAttention / QuantMatmul 等），退出码 2 原样保留；同镜像 `libopapi` 静态符号/头文件可见但工具无法给出完整 ABI 卡；RmsNorm、SwiGlu 可查 | 2026-12-24 run8 `reports/issues.md` I11、`trials/s1-abi-*`、`trials/s1-runtime/elf-symbols.json`；run9 `OPERATOR_CATALOG.md` 与 ABI 查询证据 | 算子目录会误以为这些 ABI 不存在；建议扩充 registry/别名匹配，并在输出中区分“registry 未收录”和“镜像/库中不存在”；当前通过静态 ELF/头文件/源码检索补证，不伪造 ABI 通过 |
| MA-20 | `mindie dbg triage <startup.log> --json` | 返回 `status: diagnosed` 且成功抽取 Python traceback，但 `root_cause_category: unclassified_error`、`root_cause_code: null`，`next_actions` 仅为“Inspect original traceback...” | 2026-12-24 run12 `reports/triage-s3-basic-01.json`；真实异常为 `AttributeError: 'AscendQuantInfo' object has no attribute 'use_mxfp8'`（SGLang MoE Triton runner 误分发），后续靠代码阅读定位 | 对明显 Python/算子分发异常没有分类，降低自动分诊价值；建议增加 Python exception/架构分发错误类别或保留候选根因；当前保留原始 traceback 并人工/代码分析 |
| MA-21 | `mindie kb distill`（在 `/workspace` Windows bind mount 上） | exit=10，`error_code: DRVFS_UNSUPPORTED`：`Refusing writable runtime/SQLite WAL on WSL2 DrvFS (drvfs): /workspace/.../knowledge`；改用原生 Linux 路径 `/root/.local/share/mindie-agent/...` 后成功（`ok:true`，local-only，model_calls=0） | 2026-12-24 run12 `reports/kb-distill.json`、`reports/kb-distill-native.json`、`reports/tool-skill-issues.md` | 错误信息和 remediation 明确，但需要调用方知道 `MINDIE_DATA_HOME`/workspace 必须在原生文件系统；建议在文档中更醒目说明或提供显式 locale/data-home 覆盖；当前改用容器原生数据目录 |
| MA-22 | 源码/离线安装后的 `mindie doctor` / 客户端 MCP 集成 | 源码构建版本字符串带 `0.2.0-local`，`doctor` 报 `restart_required` warning；当前 Codex 会话未热加载 MCP 工具，需重启客户端；同一会话改用 CLI/原生 SSH fallback 可继续 | 2026-12-24 run9/run12 `reports/tool-and-skill-issues.md`、`mindie-doctor-*.json`；run8 I03 同类现象 | 离线源码构建版本与已安装版本字符串不一致时给出 restart 警告但未提供一键刷新/无版本归一化；建议统一版本显示或说明重启范围；当前 CLI fallback，等待客户端重启后使用 MCP |

## 7. 2026-12-26 补充实测（run20 与 E0 复验）

| ID | 能力/命令 | 实际报错 / 输出 | 复现与证据 | 影响与临时绕过 |
| --- | --- | --- | --- | --- |
| MA-23 | `remote job wait` 返回成功，内层作业失败 | 外层 `outcome=succeeded, exit_code=0`，内层 `payload.state=failed, payload.exit_code=3, drained_clean=false` | 2026-12-26 run20，`run20-v10-dspark-p-only-20261226t0741z` 的 `completed.json`，试验因正式窗口中有编译而未通过 | 属于两层状态语义易误读，并非 CLI 伪造成功。建议帮助和摘要明确并列 `wait`、`job`、`drain` 结果；工作流检查内层回执、试验 gate 与 cleanup |
| MA-24 | 作业终止时 `hostqueue_release` 钩子失败 | `drain_observation_unavailable: Cannot scan container ...: Helper did not complete before its deadline: docker`；本次服务已回收，但 `lease status` 仍为 `active, ttl_elapsed=true` | 同一试验 `completed.full-payload.json` 的 `exit_hooks_receipt.hooks` 与容器中 `cleanup.json` 对账，设备无计算进程、服务端口无监听，原进程组已退出 | 核实仅本作业后用 `lease release <id> --target <alias> --settle` 正常释放，再查租约、端口、编译槽均为空，未强制回收。建议对观测超时提供可重试核验、清晰的待处理状态和安全恢复指令 |
| MA-25 | run26 原生 Docker 容器的 `mindie remote bash` 检查间歇失败 | 完整 ID 和容器名各失败一次，均为 `exit=1, container_inspect_failed, submission=not_sent, effect_state=not_applied, retryable=false`。`message`、`original_error` 在 `Failed to inspect container '<identifier>': ` 后为空 | 2026-12-26 UTC：10:52:50 ID 失败 `op_16f419f6ebf87d2a`（15.10 s）；10:53:28 同容器名称成功 `op_a0a931446a7371a2`（`completed/0`）；10:53:55 名称失败 `op_9e964e9c1bf4ae89`（15.05 s）。`v010.rollout.jsonl:241,258,267` | 严格 SSH 下 `docker inspect` 与只读 `docker exec` 通过。耗时为 Codex 记录的命令总耗时，不足以证明内部超时。请区分连接、超时与 Docker 退出，并返回脱敏错误详情。 |
| MA-26 | run26 `mindie container list --json` | `container_list_failed, exit_code=1, exit_status=124, ok=false`，`Docker inventory command exited with code 124: ssh command timed out` | UTC 11:36:14，`v011.rollout.jsonl:804`。同一 Shell 随后执行 `mindie host list --json` 成功，整个命令退出码为 0，不能代表第一条查询成功 | 容器清单不可用不代表容器不存在。应分开检查各条 JSON 回执，建议返回分阶段计时、有效超时与重试策略。不能据此推定 MA-25 的根因。 |

**run26 安装与客户端边界**：E0 `evidence.local` 显示 `mindie-agent 0.2.0`、`installed=true, repaired_privacy=true, doctor_ok=true`。安装脚本仅在新装且 `privacy` 命中 `consent_schema_invalid` 时设置此修复标记，按 MA-02 复现记录，并非 E0 最终失败。另两项单列为集成限制，不计作 MindIE 后端错误：UTC 11:18:34，`remote_ls` 被 Codex 取消，`interactive approval is unavailable in exec mode`（`v011.rollout.jsonl:21`）；11:18:38，`mindie --help` 返回 `command not found`（127，`:33`），该次安装使用 `--no-shell-rc`，私有 CLI 文件存在，通过绝对路径可运行。4 份 `kb query` 和 2 份 `kb explain` 留存回执均成功，其中 2 份查询有 `stripped_l3_ids_truncated` 警告，未计为失败。

**run27 安装复现（2026-12-26）**：工作流 v0.3.0 新环境 E0 原始回执 `evidence.local` 为 `mindie-agent 0.2.0`、`client=codex`、`installed=true`、`repaired_privacy=true`、`doctor_ok=true`。按安装脚本的判断条件记录为 MA-02 再现，非新的后端报错。交接校验的 `KeyError: 'benchmark'` 属于工作流字段错配；`unsupported call: update_plan` 和派工参数缺少 `type` 属于 Codex 工具调用，均不计入 MindIE 错误。

**run27 KB 调用记录（2026-12-26）**：`kb explain` 精读 GMM/SwiGLU 卡片时 `op_c4cfad5ebd826ff1` 外层命令因后续 `head` 返回 0，实际回执 `exit_code=2`、`KB_TOKEN_BUDGET_TOO_SMALL`、`matched_count=1`、`admitted_count=0`。同条件按 `minimum_tokens=6048` 复验成功，另存正文哈希与 `spill.sha256` 一致；不要将空预览当成未命中。`kb query` 也有 `stripped_l3_ids_truncated` 警告。两者是预算与展示行为，未判定服务故障。

**E0 补充复现（2026-12-26）**：run23 和 run24 新装 0.2.0 均复现 MA-02；首次回执 `installed=true, repaired_privacy=true`，仅新安装自动设置 local-only 后 doctor 通过。另一次 A5 只读预检间歇复现 MA-04，独立 SSH 连接复用、仅对 `probe_deadline_exceeded` 重试一次后通过，未证明超时根因。见 [E0 实机记录](e0_bootstrap_2026-12-26.md)。

**run25 外部观测（2026-12-26，非 Codex 安装命令）**：向 A5 传输仓库归档期间，额外发起的 `mindie remote bash --host-only --timeout 45 --json` 只读核验在外层 60 秒截止时仍无回执（`subprocess.TimeoutExpired`）。随后 `remote job list --active-only` 返回 `exit=1, tcp_unreachable`、`tcp_unreachable_not_sent: Stream closed at frame boundary`，不能以空列表证明前一条命令没有执行。同期严格 SSH 连接也变慢，但可查到新容器与原有计算进程。未证明是带宽、代理、SSH 还是工具自身导致；建议将连接、提交及回执等待分别计时，并明确命令超时是否涵盖建连。该观测不能替代 E0 自身的退出码及回执。

**区分工具限制和工作流故障**：复盘时 `remote bash` 拒绝将 shell 脚本从标准输入交给 `bash`，返回 `exit=10, dangerous_command_blocked (shell_stdin_exec)`；未追加确认，改为协调端离线计算库路径，远端只执行直接的设备计数检查。此项是预期安全限制。run24 的 HAL 占位库误加载及复验时 `ops-transformer: ref mismatch` 分别属于镜像环境和开箱脚本，不归为 MindIE 缺陷。

**既有问题补充复现（2026-12-24）**：MA-03/MA-04（`host add` probe deadline / `probe` 10s 上限）在 2.3/2.4 均复现，`host add` 仍返回 `registered:true` 同时 `probe_deadline_exceeded`；MA-09/MA-10（`sim catalog` 对带量化后缀完整名不匹配、`sim ceiling` 报 `SIM_BUDGET_EXHAUSTED` 或超时）在 `run9` S0 仍复现；MA-12（`check env --framework` 仅接受 `vllm-ascend`）仍复现且 `valid:true` 不代表 SGLang 专项通过；MA-13（`remote job wait` 的 SSH/uncertain-11 需通过 status/native 证据对账）在 2.3 的 G1 作业中出现。
