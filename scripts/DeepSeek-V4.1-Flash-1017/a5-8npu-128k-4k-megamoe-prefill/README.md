# DeepSeek-V4.1-Flash-1017 — A5 单机 128K/4K Prefill 与 Device Free

2026-12-03，22022，单机 8× Ascend 950DT。MegaMoE 优化组合首轮 **20,949.85 新算 token/s/卡**，换输入复测 **21,172.71**，比本机 AllGather 基线高 **35.80%**。同配置的独立采集轮中，八卡同时 Device Free 为 **7.51%（15.51 ms/步）**；AllGather 是 **5.80%（15.29 ms/步）**。优化后的公共设备窗口更短，绝对空闲时间基本不变。

[本次复现 issue](https://github.com/kyrotiko/sglang/issues/3) · [原 21K 优化与复现包](https://github.com/AkiYangDev/sglang/issues/2) · [AllGather 基线与采集包](https://github.com/AkiYangDev/sglang/issues/3) · [机器可读实测摘要](logs/measurement-summary.json)

继续开发：[内网 Agent 交接](agent-handoff.md) · [背景、目标与进度](worklog.md) · [启动和采集脚本](scripts/README.md) · [调优计划](tuning-plan.md) · [DeepInfer Prefill overlap 分析（供评审）](deepinfer-prefill-overlap.md)。

## 测试口径

- `yy_test` / CANN 9.2 B060，Python 3.12、torch-npu 2.13.0。Attention DP8 / EP8 / CP1，每 rank 绑定 12 个本地 CPU 核。
- 每请求输入 **131,072** token，命中 **126,976**，每卡每步只新算 **4,096**，生成 1 token。用固定轮转路由、decoder SWA bounded replay、离线同步 Scheduler；没有 HTTP 服务、DSpark 或投机验证。
- 每 rank 24 条正式请求，预热 5 步后取零基编号 5–14 的 10 步。八卡公共墙钟是最早开始到最晚结束；每卡新算吞吐 = `40,960 / 公共墙钟（秒）`。权重加载、冷编译、建前缀不计入。这个数字不是从零算 128K 的速度，也不是线上 TTFT。
- 两组各有 **384 个逻辑专家 + 32 个冗余副本**，`--ep-dispatch-algorithm static`，**不启用动态 EPLB**。AllGather 的初始布局为 `trivial`；优化组用 `p27-uniform-replicas.json` 固定副本摆放，运行时不根据流量重排。

## 吞吐与校验

| 配置 | 新算 token/s/卡 | 八卡平均步时 | 完成请求 | 对本机 AllGather |
| --- | ---: | ---: | ---: | ---: |
| AllGather 基线，正式计时 | 15,590.59 | 262.723 ms | 192/192 | — |
| MegaMoE 优化组合，首轮 | **20,949.85** | 195.515 ms | 192/192 | +34.37% |
| MegaMoE 优化组合，换输入复测 | **21,172.71** | 193.457 ms | 192/192 | +35.80% |
| AllGather 采集进程，开启 profiler 前 | 15,820.30 | 258.908 ms | 192/192 | — |
| MegaMoE 采集进程，换输入配方，开启 profiler 前 | **21,543.85** | 190.124 ms | 192/192 | — |

原记录的同口径成绩分别是 AllGather 15,661.32、MegaMoE 首轮 21,589.68、换输入 21,526.08；本机分别低 0.45%、2.96%、1.64%。首轮未达到约定的 21,000 门槛，换输入复测达标后才采集。一次额外的 AllGather 复跑以 SIGTERM 退出，未生成成绩，不纳入对照。

- **基线源码**：`randgun/sglang` 固定提交 `e9e9bbfbfd6d6d01401426f2123c542bce17dc2b` + `b060-base.patch`、`reader-offline.patch`、`source-graph.patch`。`780faa074` 是原实验标记，不是 checkout HEAD。
- **优化源码**：22023 找到原始 `p27-uniform-meta` / `p27-meta-holdout`，将实际源码快照、原压测入口、双形状 MegaMoE 依赖和 Indexer AICPU 产物整理成便携 ZIP，迁到 22022。传输 SHA-256 一致，6 个关键 SGLang 模块与原记录匹配。`randgun/sglang:dsv41-perf-1202` 的 HEAD `ca30f06` 不是等价替代。
- **走到的路径**：前 20 层 4096 行与后 20 层 128 行均走 MegaMoE；另加 BF16 `wo_a` 投影、Engram 预取、静态专家均摊、Lightning Indexer metadata 优化。三轮优化组各过 **320/320 个卡×层首调用对照**，无回退；**32 次 Engram、64 次 Indexer** 对照通过。吞吐差是整个优化组合，不是单独一个开关的收益。
- **正确性边界**：相同换输入配方的正式轮和采集轮，192 条中 177 条首 token 一致。没有测任务级精度、多 token Decode、真实流量路由或线上时延。

## 如何重跑

准备匹配的 B060 容器、模型权重及空闲 8 卡。三个命令组串行执行，不与其他 8 卡任务并跑。启动脚本完整版与 profiler 插桩见 [本次复现 issue](https://github.com/kyrotiko/sglang/issues/3)。

**AllGather**：从 [#3 release](https://github.com/AkiYangDev/sglang/releases/tag/950dt-allgather-exclusive-20261202) 解压 `sglang-950dt-allgather-repro.zip`，在包目录执行：

```bash
MODEL=/mnt/share/weight/DeepSeek-V4.1-Flash-1017
bash run.sh "$MODEL"
```

**MegaMoE**：22022 已解压的便携包目录见下文。正式跑前用 `--check` 检查生效配置和源码校验，不启动八卡 worker。`--out` 必须不存在；本机的 `local12` 拓扑换节点时需核对。

```bash
MODEL=/mnt/share/weight/DeepSeek-V4.1-Flash-1017
OUT=$(mktemp -d /tmp/dsv41-prefill.XXXXXX)
set -o pipefail
bash run.sh 4k --model "$MODEL" --check
bash run.sh 4k --model "$MODEL" --out "$OUT/first" 2>&1 | tee "$OUT/first.log"
bash run.sh 4k-repeat --model "$MODEL" --out "$OUT/repeat" 2>&1 | tee "$OUT/repeat.log"
```

以 `result.json` 的 `prefill_tokens_per_s_per_npu_all_ranks` 为主。`plan.json` 校验静态布局、实际入参和输入种子，`effective.json` 校验导入源码及生效配置。`rank-*.json` 可重算八卡窗口并验证请求口径；优化组的 `mega-*.json`、`engram-*.json` 和 `index-meta-*.json` 验证实际走到的优化。

## Profiling（首轮对照）

AllGather 使用 [纯主模型采集包](https://github.com/AkiYangDev/sglang/releases/download/950dt-allgather-exclusive-20261202/sglang-950dt-pure-prefill-allgather.zip)。MegaMoE 用换输入配方的单独副本，确认计划一致，只给请求循环中的步骤 **18–20** 加 Level1 CPU/NPU profiler。步骤 5–14 的计时不受该窗口影响。每组 **8 份 trace、24/24 rank-step** 验证通过。

从 `Ascend Hardware` 轨按每 rank 的 step 标记取事件，排除 NOTIFY/EVENT，合并单卡工作区间。取八卡设备活动跨度的交集，在公共窗口内统计**八张卡同时无工作**的时长。设备通信算忙；该指标不是单卡空闲相加，也不是计算利用率。

| 步（零基） | AllGather 公共窗口 | AllGather 八卡同时空闲 | MegaMoE 公共窗口 | MegaMoE 八卡同时空闲 |
| ---: | ---: | ---: | ---: | ---: |
| 18 | 264.445 ms | 14.448 ms · 5.46% | 206.163 ms | 14.948 ms · 7.25% |
| 19 | 264.257 ms | 15.928 ms · 6.03% | 206.150 ms | 16.064 ms · 7.79% |
| 20 | 262.568 ms | 15.501 ms · 5.90% | 206.925 ms | 15.511 ms · 7.50% |
| **合计** | **791.271 ms** | **45.877 ms · 5.80%** | **619.238 ms** | **46.523 ms · 7.51%** |

每卡空闲率取八卡平均是 AllGather **10.91%**、MegaMoE **12.05%**。MegaMoE 三步每步八卡同时空闲只多 **0.22 ms**，公共设备窗口每步少 **57.34 ms**；不能因为空闲率上涨就判断性能下降。`Communication` 轨每 rank-step 的命名事件由 **161 次 AllGather + 40 次 ReduceScatter** 变为 **1 次 AllGather、未见 ReduceScatter**；这不代表融合内核不做设备通信。后续按融合核边界切分的空闲、以及 `dsv41-perf-1202` 的候选见 [调优计划](tuning-plan.md)。

## 原始文件（22022）

持久目录：`/mnt/share/dsv41-prefill-22022.QKD8kF/`。以下按该目录相对路径列出：

| 内容 | 路径 |
| --- | --- |
| 基线结果 | `allgather/results/pure-20261203-024712-220368/result.json` |
| 优化首轮 / 换输入复测 | `megamoe-4k-run.DS2mNj/result/` / `megamoe-4k-repeat.DK9vUl/result/` |
| 优化 ZIP / 已解压入口 | `megamoe-21k.nm2nPu/dsv41-950dt-4k-megamoe-22023.zip` / `megamoe-21k.nm2nPu/kit/run.sh` |
| Device Free 持久摘要 | `profile.tACuSg/device-free.json` / `megamoe-device-free.wy2LGP/device-free.json` |
| AllGather 原始 trace | `profile.tACuSg/capture/mindstudio/` |

优化 ZIP SHA-256：`0de71c26721f69c2b930fc8232c4550195e535ccdf3bfc7c5882e57241a94372`。MegaMoE 原始 trace 位于宿主机 **`/tmp/dsv41-megamoe-profile.Mf8Pj5/capture/mindstudio/`**，宿主机重启会清空；数值已单独保存在持久摘要中。未将 ZIP、模型权重或原始 trace 加入 docs 仓。
