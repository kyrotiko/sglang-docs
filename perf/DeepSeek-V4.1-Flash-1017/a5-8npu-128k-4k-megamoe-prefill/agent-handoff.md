# 内网 Agent 交接：MegaMoE 4K Prefill 批间 overlap

目标：在空闲的单机 8× Ascend 950DT 上，**先复测已经跑通的 21K 实验版 MegaMoE，再只改变 CPU/NPU 调度方式**，看 Prefill 批间的空洞和无 profiler 的吞吐是否改善。当前没有新机实测，也没有已经验收的 overlap 入口。

读者入口：[已有成绩与原始文件](README.md) · [DeepInfer 对照分析](deepinfer-prefill-overlap.md) · [原启动与采集脚本](scripts/README.md) · [历史工作记录](worklog.md)。

## 0. 给 agent 的任务边界

- **用原 21K 便携包的双形状 MegaMoE**，不是 `ca30f06` 原生 `ascend_ops:fused_op`，也不再把 AllGather 作为本次对照。虽然便携包的计划可能仍显示 `"prefill":"allgather"`，第一个暖机请求之后会在 Scheduler 内装入实验版 MegaMoE。应以 `mega-*.json` 和 trace 验证实际执行路径，不能仅凭 CLI 名称下结论。
- **只跑离线 Scheduler，不启动 HTTP 服务或监听 30000**。不用 AISBench；本轮使用包内同一份离线驱动。8 张卡必须在整轮期间独占，不停别人的进程。
- 只做“同步 vs overlap”这一项改动。先不合 [bc75507](https://github.com/fooling/sglang/commit/bc755077f379dad44ca55c887605dc525c186048)，不启用 breakable、TBO、投机或动态 EPLB，不换内核、专家布局及缓存口径。`dsv41-perf-1202` 还是长期开发基底；本轮先在已验证的实验快照上回答调度问题，不把它的结果写成新分支成绩。
- **已有可运行的部分**：同步 `4k-repeat` 吞吐、同步版 Level1 profiling、Device Free 汇总。**需在隔离副本新增的部分**：`event_loop_overlap` 实验驱动和对照采集。不要把现成 `--check` 或打开一个开关当作 overlap 已实现。

## 1. 准备与预检

在目标宿主机先查 `npu-smi info`，确认 8 张 950DT 空闲；在匹配的 **CANN 9.2 B060、torch-npu 2.13.0** 容器内跑。确认同一版 `DeepSeek-V4.1-Flash-1017` 权重可读，`npu-smi info -t topo -i 0` 与便携包 `pure-allgather/bind_cpu.py` 的 `local12` 绑定一致；每 rank 12 个本地核，掩码不重叠且在容器 cpuset 内。换机有差异时，单独记录适配，并让 A/B 用同一份绑核表。

需要两个输入：

1. 从原实验整理的 **`dsv41-950dt-4k-megamoe-22023.zip`**（不含权重）。现有副本在 22022 的 `/mnt/share/dsv41-prefill-22022.QKD8kF/megamoe-21k.nm2nPu/`；按内网审批路径转交，不从公开 Issue 猜包名。SHA-256：`0de71c26721f69c2b930fc8232c4550195e535ccdf3bfc7c5882e57241a94372`。这个 ZIP 不是上游 Issue 同名或同摘要的全量 sweep 包。
2. 本实验文档目录里的 `scripts/profiling/`（包含同步版 profiler 补丁、汇总器及其 `bundle/` 依赖）。如果只能拿到源码分支、没有上述实验 ZIP 或其等价快照，**先报缺包**；普通 SGLang checkout 不会跑出同一条 21K 路径。

下面在 **容器内**执行。给 `MODEL`、`KIT_ZIP`、`SCRIPTS` 和持久目录填实际路径：

```bash
set -euo pipefail
MODEL=/mnt/share/weight/DeepSeek-V4.1-Flash-1017
KIT_ZIP=/path/to/dsv41-950dt-4k-megamoe-22023.zip
SCRIPTS=/path/to/a5-8npu-128k-4k-megamoe-prefill/scripts
RUN=$(mktemp -d /mnt/share/dsv41-mega-overlap.XXXXXX)

test -r "$MODEL/config.json"
test -r "$SCRIPTS/profiling/megamoe-profile-window.patch"
printf '%s  %s\n' 0de71c26721f69c2b930fc8232c4550195e535ccdf3bfc7c5882e57241a94372 "$KIT_ZIP" | sha256sum -c -
mkdir "$RUN/kit"
unzip -q "$KIT_ZIP" -d "$RUN/kit"
KIT="$RUN/kit"
export CANNBOTDSL_CACHE_DIR="$RUN/cannbot-cache"

bash "$KIT/run.sh" 4k-repeat --model "$MODEL" --plan >"$RUN/sync.plan.json"
bash "$KIT/run.sh" 4k-repeat --model "$MODEL" --check >"$RUN/sync.check.log" 2>&1
```

`--check` 只解析配置并核对 6 个关键 SGLang 模块的源码哈希，不跑权重。核对 DP8/EP8/CP1、每 rank 新算 4,096、`speculative_algorithm=null`、同步 Scheduler、静态布局 `p27-uniform-replicas.json`，并确认源码来自 ZIP，不是镜像自带的 checkout。首轮模型加载、编译、建前缀可能用时数分钟，不计入稳态吞吐。`--out` 目标必须不存在。

## 2. 先跑已验证的同步对照（不带 profiler）

```bash
bash "$KIT/run.sh" 4k-repeat --model "$MODEL" --out "$RUN/sync" \
  >"$RUN/sync.log" 2>&1
```

取 `result.json` 的 `prefill_tokens_per_s_per_npu_all_ranks`，不是 DP0 单卡计时。已在 22022 得到 **21,172.71**（换输入配方的独立无 profiler 轮，10 步窗口）；同配方另一采集进程的 profiler 前窗口是 **21,543.85**。这只是参考，不要求跨机器逐数字一致。

同步轮以下条件不通过，就不继续比较：

- 192/192 条完成，每 rank 24 条，投机验证 0 步；每条 131,072 输入、126,976 命中、4,096 新算、1 输出。
- 8 份 `mega-*.json`，每 rank 40 层接受首调校验、每层 23 次使用，无回退；另外保留 `engram-*.json` 和 `index-meta-*.json`。
- 主测窗口仍为零基 5–14（10 步），方便与历史值核对。后续连续 overlap 对照要用**双方同样的 19 步窗口**，不能直接拿本条命令报告的 10 步成绩与 B 组比。

## 3. 给 agent 的 overlap 实现与测量任务

在新目录复制 `KIT`（保留原包和同步轮输出），从 `pure-allgather/bench_meta_holdout.py` 派生实验入口。这个入口已有固定种子 **302471056660006**、384+32 的静态布局、`wo_a`、Engram 预取、Indexer 调度和双形状 MegaMoE 的安装/校验。**这些都不变。** 具体任务：

1. 加两个明确模式：同步对照、原生 overlap。两组用同一份启动封装、输入种子、KV 容量、CPU 绑核、暖机及校验代码。对照保持 `--disable-overlap-schedule`；候选不传它，并由 `--check`/`effective.json` 确认 `disable_overlap_schedule=false`、实际 `scheduler.enable_overlap=True`。不要只删一个 flag：原驱动断言同步，并在每步 `device_module.synchronize()`。
2. 保留同样的 24 条/rank、前 5 步预热及验证。第 0 步检查预热 AllGather 形状和布局；第 1 步按原配方安装融合和其他优化。**不要删除或绕过**原来的逐请求、320 个卡×层、Engram 和 Indexer 校验。若候选用同步方式完成建前缀和暖机，须在进计时循环前确认它已退役且没有遗留结果。
3. 候选把剩余 **零基 5–23，共 19 步**交给原生 `Scheduler.event_loop_overlap()`，只观察实际调度、提交、退役，不去改 KV 所有权、强行绕过依赖等待或者跳过 DP 同步。不要计时循环里每步做全设备同步；第 19 批结果退役并完成最终 drain 后才结束计时。同步组也从第 5 步计到第 23 步完成。保留 10 步统计仅作附注，不能代替 19 步主结论。详情见 [DeepInfer 对照](deepinfer-prefill-overlap.md)。
4. **分开跑吞吐和 trace**。正式跑时关 profiler，八卡共同墙钟从最早的第 5 步开始到最后一个 rank 的第 23 步完成；候选必须含尾批 drain。每卡吞吐 = `19 × 4096 / 公共墙钟秒数`；平均步时 = `公共墙钟毫秒数 / 19`。同时记录逐请求首 token 延迟的 P50（同一计时定义）与同输入首 token 的匹配数；不要把“各批提交速度”当完成吞吐。
5. 如果优化后的 19 步吞吐有收益或要定位慢点，再单独采集，用明确的 batch ID 标记 `schedule_start/end`、`forward_submit`、`process_batch_result`，对齐设备第一/最后任务的时间戳。检查 `schedule(N+1)` 是否覆盖在第 N 批设备执行内，`post_process(N)` 是否覆盖在 `forward(N+1)` 内；有等待再查 Gloo、输入 H2D 和 KV 读写 fence。重叠中的请求不共用一个跨批的嵌套 `record_function` span，**不要直接拿仅支持同步 marker 的分析器去算 overlap trace**。

## 4. 可直接跑的同步版 profiling（单独一轮）

用 [现成采集步骤](scripts/README.md#旧-21k-megamoe单独采三步)：给便携包复制新目录，试贴 `megamoe-profile-window.patch`，单独运行 `4k-repeat`。Level1 只采零基 18–20；不要把这些步当成正式吞吐。从 `capture/mindstudio/` 保存 8 份 trace， `summarize-megamoe.py` 输出 24/24 rank-step 校验和 `device-free.json`。

已测的同步版对照：八卡同时 Free **15.51 ms/步（7.51%）**，单卡平均 **24.86 ms/步（12.05%）**；最大八卡共同空洞约 **4.48 ms**，在上一批 token D2H 完成后的 `process_batch_result`。这是要对准的窗口，不是要求新机数值完全一致。通信算忙，排除 NOTIFY/EVENT；报 **ms 和百分比**，不要把单卡空闲率误当全组吞吐余量。

## 5. agent 回传什么

| 类别 | 最小交付 |
| --- | --- |
| 运行身份 | 机器/系统版本（不含凭据）、CANN/TorchNPU、实验包 SHA-256、入口和改动 diff、实际启用 overlap 值、CPU 亲和与输入种子。 |
| 无 profiler A/B | 同窗口的八卡公共步时、新算 token/s/卡、请求完成数、首 token 匹配、P50 和峰值 HBM。附 `plan.json`、`effective.json`、`result.json` 和逐 rank JSON。 |
| Profiling | trace 路径、采集编号、批间 markers、八卡同时与单卡平均 Free（ms / %）及最长空洞两侧的操作；未采 trace 就明确写未采。 |
| 失败 / 跳过 | 第一个实质错误、受影响阶段和日志位置；没有完整窗口就不报成绩。若无独占八卡，只做 `--check`，不要启动，也不要把预检算作跑通。 |

原始 trace 若写 `/tmp`，测完把必要摘要先拷到持久目录；宿主机重启会清空。**验收看无 profiler 的同口径吞吐是否真涨**，不能只看 Free 比例下降。
