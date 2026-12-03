# 128K/4K Prefill 工作交接 · 2026-12-03

[实测归档](README.md) · [启动及采集脚本](scripts/README.md) · [内网 Agent 交接](agent-handoff.md) · [调优计划与准确性边界](tuning-plan.md) · [GitHub 实测报告](https://github.com/kyrotiko/sglang/issues/3)

## 背景与目标

在单机 8 张 Ascend 950DT 上，对 DeepSeek-V4.1-Flash-1017 做离线同步 Prefill。每条 128K 输入中 124K 命中缓存，每卡每步实际新算 4K，生成一个 token；不是从头算 128K，也不是 HTTP 服务压测。先复现原报告的 21K、找到八卡同时空闲落在哪，再在团队基底 `randgun/sglang:dsv41-perf-1202` 的固定 HEAD 上验证改动。

**主目标是同负载下更高的无 profiler 吞吐**。八卡同时空闲的毫秒数、单卡平均 Free、峰值 HBM 和首 token P50 是解释指标；不能只压低空闲百分比。后端、图模式、线程设置等每次只变一个，不改变缓存命中、输出长度或静态专家布局来换数字。Raw trace 窗口是第 18–20 步，与正式计时的第 5–14 步分开。

## 已完成

| 项目 | 结果与证据 |
| --- | --- |
| 独立复现旧基线 | 22022、`randgun/sglang` 的 `e9e9bbf` + 三补丁，AllGather **15,590.59 新算 token/s/卡**，192/192 条完成；首次实验基线并不是新分支。 |
| 找到并移植实际 21K 配方 | 22023 原实验目录，选择 `p27-uniform-meta` 和 `p27-meta-holdout`，把源码快照、实验入口、vendor 与 AICPU 产物打包迁到 22022。ZIP 校验一致，6 个关键 SGLang 模块与原记录匹配。 |
| 复现 21K | 首轮 **20,949.85**、换输入 **21,172.71** 新算 token/s/卡（较本机基线 +35.80%），各 192/192；优化是双形状 MegaMoE、`wo_a`、Engram 预取、静态专家均摊、Indexer metadata 合在一起，不是开启动态 EPLB。 |
| 两组独立采集八卡 trace | 各 8 份 trace、24/24 rank-step。AllGather：**5.80%，15.29 ms/步**八卡同时空闲；21K 配方：**7.51%，15.51 ms/步**。在旧配方图里，最大约 **4.48 ms** 的空洞在 token D2H 完成后的请求收尾中，不在 MegaMoE 计算段。 |
| 确定团队基底 | 后续用 `dsv41-perf-1202` @ `ca30f063269bf1e790de1559a9edd28eaff63229`。分支已包含 [#53732](https://github.com/sgl-project/sglang/pull/53732) 的等价修复，无需重复移植。分支不包含旧配方的两组局部尾段图；A5 长前缀 breakable 的元数据和图正确性仍待单独验证。 |
| 新分支原样启动验证 | 22022 AllGather 已通过参数解析、权重加载和启动；首条前缀预热在 `deepseek_v4_mhc.py` 的 `pre_mix` / `return_pre` 调用报错，B060 的 `sgl_kernel_npu` 不接受默认 `impl="auto"`。各 rank 退出，**没有吞吐输出**；`fused_op` 当轮没有启动。 |
| 新分支 B060 兼容对照 | 在隔离工作树中，只补回已经用于旧 B060 成功跑的一行 `impl="cann_recipes_infer_cann920"`，两组共享；`git apply --check` 和两组配置预检通过，计划差异仅 `ascend_ops` 的 Prefill 模式。原分支未修改。 |

## 当前实验状态

**兼容 A/B 两组完成**（2026-12-03，至 07:44 UTC），不启用 profiler 或 `:30000`。实际生效配置和请求完全同口径，只变更 AscendOps Prefill 模式。[实测摘要](logs/native-ab-summary.json)

| `ca30f06` + 同一行 B060 兼容修复 | 新算 token/s/卡 | 八卡平均步时 | 完成请求 |
| --- | ---: | ---: | ---: |
| AllGather | **15,876.67** | **257.989 ms** | 192/192 |
| 原生 `fused_op` | **1,313.11** | **3,119.308 ms** | 192/192 |

两组首个 4K 预热步都做了 8 rank 的 dispatcher 形状校验：每 rank 有 20 次 4096 行、20 次 128 行调用。同输入首 token **183/192** 一致；这不是任务级精度结论。相对 AllGather，原生 `fused_op` 的吞吐 **−91.73%**，10 个计时步均慢（每步八卡包络 **2.10–4.71 s**），不是首步编译摊进成绩。尚无这一轮的 profiler 归因。静态代码只确认 A5 包装层传实际行数，不支持“已确定把 128 行补齐到 4096 所致”的解释。

- 22022 原样失败目录：`/mnt/share/dsv41-prefill-22022.QKD8kF/branch-4k-native-ab.HNsdir/`，看 `allgather/driver.log`。
- 22022 兼容组目录：`/mnt/share/dsv41-prefill-22022.QKD8kF/branch-4k-native-b060-ab.EpzoYY/`，查看 `{allgather,fused_op}/{driver.log,result/result.json}`。

## 下一步

当前主线是**已验证的 21K MegaMoE 实验版 + 批间 overlap**，按 [内网 Agent 交接](agent-handoff.md) 先跑同步对照，再在隔离副本接原生 `event_loop_overlap`，用连续 19 步含尾批 drain 的同口径验证吞吐。新分支的 AllGather / `fused_op` A/B 保留作历史参考，不是这次的对照或默认启动方式。

如果 overlap 在 MegaMoE 上仍盖不住空洞，先用 trace 定位 DP 同步、输入搬运、KV 读写 fence 或请求收尾，再确定生产代码的改动点。[DeepInfer 对照与设计边界](deepinfer-prefill-overlap.md)
