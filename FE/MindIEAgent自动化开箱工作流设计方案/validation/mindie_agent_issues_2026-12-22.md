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
