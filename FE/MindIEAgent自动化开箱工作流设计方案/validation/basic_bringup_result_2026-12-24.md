# Basic text bring-up 实测结果：MiniMax-M3.1-Flash-W4A8（2026-12-24）

本记录是 `npu-model-bringup` 工作流在 **A3 2.4 + B091 镜像 + 全新隔离容器/Codex 会话** 上完成的最小基础文本 bring-up 结果。用户明确当前 SGLang 只做文本路径，**多模态/视觉塔不需要作为当前验收范围**。

## 1. 实例与范围

- 目标机：`199.17.2.4`（A3）
- 镜像：`swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B091`
- 容器：`bringup-m31-basic-20261224T062721Z-107ade`
- 权重：`/home/weights/MiniMax-M3.1-Flash-W4A8`（只读，94 文件，262,528,869,475 bytes）
- 源码基线：官方 SGLang main `82b32b6a4df355a954a7308411a08963a251d1b4`（干净 clone，记录在容器本地 `repos/sglang-main`）
- 范围：E0 → S0 → S1 → S2(G1) → S3 基础服务 smoke；`stop_after=S3 basic smoke`，不进入 S4/S5
- 访问模式：`exclusive`（用户确认机器可用；先检查 `npu-smi`，不干扰其他容器/进程）
- 历史说明：本次容器创建时只映射了 8 张 NPU（davinci0..7），因此基础服务/补丁验证使用 TP8；2026-12-24 后续已修正 skill/设计：**默认使用目标机全部可用 NPU 卡（不硬编码 TP8），映射全部设备**；后续 S4/16 卡复测应使用映射全部设备的容器，本记录保留为 TP8 基础 bring-up 证据。

## 2. 门禁结果

| 阶段/门禁 | 结果 | 关键证据/边界 |
| --- | --- | --- |
| E0 | 通过（带降级恢复） | MindIE-Agent 安装/隐私修复/SSH/容器/运行时/权重核对；工具问题见 [mindie_agent_issues_2026-12-22.md](mindie_agent_issues_2026-12-22.md) |
| S0 | 结构预检通过，通用项降级 | `check checkpoint` 结构验证通过；`check env` 仅有 `vllm-ascend` 规则集；`sim` 无可用结果 |
| S1 | 契约/算子目录/reference plan 完成 | `MODEL_CONTRACT.md`、`REFERENCES.md`、`OPERATOR_CATALOG.md` 等；独立数值参考缺失，G2 标 `unverifiable` |
| G1 loader | **PASS（8 个 TP rank）** | 88420 个主源张量 = 87777 实际加载 + 120 显式未消费 FA 校准数据（auto/BF16、`scheme=None`）+ 523 个文本路径视觉张量显式排除；必需 target/融合分量缺失 0；每 rank 约 30.30GB，BF16 KV 2048 tokens，无 OOM |
| G2 数值对齐 | **unverifiable** | 缺独立全模型参考；用户明确接受，不声称数值通过，不用算例/CPU 算子测试冒充 G2 |
| G3 基础状态 | **PASS（basic eager）** | 重复 greedy token IDs 一致；顺序/并发 1-token、8-token 请求 token IDs 一致；graph/spec/prefix/PD 未启用也不在本次范围 |
| G4 基础服务 | **PASS（basic scope）** | `/health`、`/server_info`、`/generate`、`/v1/chat/completions` 均 HTTP 200 |
| 清理 | **PASS** | 服务 SIGTERM 后 exit 0；无 server 进程、zombie、监听端口或 NPU 运行进程 |

## 3. 适配补丁

本轮实际修改均为最小补丁，未自动 commit/push：

| 补丁 | 目的 |
| --- | --- |
| `0001-minimax-modelslim-basic-loader.patch` | ModelSlim 基础文本 loader 适配：严格校验必需 key，显式处理 120 个可选 `fa_v.scale/offset` 与 523 个 text-only 视觉权重；不静默忽略必需权重 |
| `0002-cli-help-percent.patch` | 修复 SGLang CLI help 中未转义的 `%` 格式化问题 |
| `0003-modelslim-ascend-moe-runner.patch` | 避免 ModelSlim 在 Ascend 上误选 GPU Triton runner，接到现有 Ascend runner |
| `0004-ascend-int8-minimax-oai-activation.patch` | 适配 MiniMax clamped OAI activation；TP8 专家宽度 384 不满足现有量化 Triton 宽度约束时改用已有 `torch_native` 实现 |

组合补丁：`patches/basic-bringup-combined.patch`  
SHA256：`051280875cf290cd59bcad3f4f1a30558a43aae2083a21dc61a43a12fee2b7d8`

## 4. 最小服务与基本请求

- 启动脚本：容器内 `scripts/serve-basic.sh`
- 参数要点：TP8 / DP1 / EP1 / PP1、`--language-model-only`、`--attention-backend ascend`、默认/auto KV cache（实际走 BF16）、不启用 graph/radix cache/overlap schedule/spec/DSpark/INT8 attention
- 端口：`127.0.0.1:30431`
- 实际 chat 请求（greedy，max tokens 16，checkpoint chat 模板）：

```text
<mm:think>We need answer only number. 1+1=2.</mm:think>2
```

- 服务 PID/端口/argv/启动日志/请求响应/指标快照/清理证明均在运行目录 `trials/s3-basic-03/results/`。
- 历史 trial `s3-basic-01`（加载后 warmup 因 ModelSlim runner 误分发失败）、`s3-basic-02`（HTTP 200 但 OAI activation 适配未完成、输出乱码）均保留，`s3-basic-03` 为最终验证。

## 5. 工作流经验与后续 gap

- **先最小路径再堆特性**：默认/auto KV cache、文本路径、eager 先拉起基本服务，再逐项启用高级特性；不能因为 checkpoint 带 INT8/FA 元数据就预先强制 `--kv-cache-dtype int8`。
- **报错循环适配**：缺模型类/config/key 映射/量化 scheme/算子适配是 S2/S3 适配工作，按“报错 → 查知识库/源码/算子目录 → 打补丁 → 重测”循环；只有真正外部阻塞才停止。
- **G2 参考缺口不阻塞基础适配**：`G2 unverifiable` 必须如实记录，不能伪造；但不应阻止模型加载或基础服务 smoke。
- **多模态不是当前目标**：当前 SGLang 只做文本；视觉塔/投影器暂不作为验收范围，后续如需再单独开启。

后续 gap（详见运行目录 `reports/remaining-gaps.md`）：

1. 独立 G2 参考（同权重其他引擎/fp32 slice/评测集）仍缺；
2. INT8 KV/attention、`QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL`/FAKQuant、indexer 量化尚未启用；
3. DSpark/投机、NPU Graph、prefix/cache、PD/Router 尚未验证；
4. S4 CEILING 性能上限评估与 S5 优化尚未开始；TP8 已可行但不宣称最少卡数；
5. 完整视觉/多模态（当前用户明确不需要）。

## 6. 证据索引

运行目录（容器本地 `/workspace/bringup/m31-basic-20261224T062721Z-107ade`，本地审阅副本含 SHA 校验）：

- `reports/final-report.md`
- `reports/gates.md`
- `reports/experiments.md`
- `reports/remaining-gaps.md`
- `reports/tool-skill-issues.md`
- `patches/`
- `scripts/serve-basic.sh`
- `trials/s3-basic-03/results/`
- `ARTIFACTS.sha256`（319 个证据文件；本地/目标端 SHA 校验通过）
