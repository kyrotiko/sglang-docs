# DeepSeek-V4.1-Flash-1017 — 单机 8 卡 A5 混部（1M / 1K / 90% 命中）性能报告

本目录归档单机 8 卡 Ascend 950DT 混部（TP8 / EP8 / attention-DP8）在 **1,000,000 输入 / 1,024 输出 / 90% 前缀命中**场景下的**最优配置（`mixed-cfg10b`）**完整启动脚本、压测脚本与实测日志。

- **最高整轮输出吞吐**：**`313.94 token/s`**（`C=128`，单卡 `39.24 tok/s/NPU`，较同机基线 `C=48` `251.61 token/s` 提升 **+24.8%**，较 `C=8` `164.55 token/s` 提升 **+90.8%**）
- **多波稳态最高输出吞吐**：**`306.45 token/s`**（`C=96`，192 条请求 = 2×C 全通过）
- **单卡纯 Decode 稳态峰值**：**`470–471 tok/s`**（`bs=16`，8 卡聚合 `~3,768 tok/s`，1K Decode 仅占整轮单请求耗时的 `8.4%`）
- **全量校验**：全部 4 档（`C=48/64/96/128` 共 544 条请求）均通过 `validate_ais_run.py`（100% 成功、输出均为 `1,024`、服务端 `/metrics` 实测 `device_hit_pct = 89.9940%–89.9941%`、HBM 峰值 `97,887 / 98,304 MB` 零报错）。

## 1. 测试环境与软件版本

| 项目 | 值 |
| --- | --- |
| 硬件 | 单台 Ascend 950DT ×8（`22023`，每卡 96 GB / `98,304 MB` HBM） |
| 镜像与 CANN | `yy_test`，CANN `9.2.0` B060 |
| SGLang | `BourneSun0527/sglang1` 分支 `dsv41-a5-final`，提交 `b4507d7a679b0a772b9590dba3f24b1f7533194e` |
| 模型权重 | `/mnt/share/weight/DeepSeek-V4.1-Flash-1017` |
| AISBench | `AISBench/benchmark`，`f983fb0052ed2b9e3a75bd96b833f40adc16985c` |
| 前缀工具 | `rayn-zzz/aisbench_auto_tools_prefix`，`c8af996bdbcd2e665675c8e3e282671fdb7c95bf` |
| 负载口径 | `IN_LEN=1000000`，`OUT_LEN=1024`，`HIT_PCT=90`（900K 共享前缀 + 100K 未命中后缀），`context_len=1048576` |

## 2. 最优配置（`mixed-cfg10b`）4 档详细成绩

全部数据来自归档目录 [`logs/`](logs/)（均不含 warmup，按 AISBench `default_perf` 整轮输出吞吐口径）：

| 并发 | 请求数 (成功) | 实测命中率 | 输出吞吐 (`token/s`) | 单卡输出 (`tok/s/NPU`) | TTFT Avg / P90 | TPOT Avg / P90 | ITL P90 | E2EL P90 | 单卡纯 Decode 稳态 | KV 池占用 | 日志归档 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 48 | 96 (96/96) | `89.9940%` | `279.56` | `34.94` | `89.45 s` / `143.90 s` | `83.6 ms` / `140.4 ms` | `28.3 ms` | `176.56 s` | `~208 tok/s` (`bs=6`) | `57%` | [`logs/c48/`](logs/c48/) |
| 64 | 128 (128/128) | `89.9941%` | `293.84` | `36.73` | `111.58 s` / `188.12 s` | `107.9 ms` / `187.8 ms` | `29.5 ms` | `224.66 s` | `~277 tok/s` (`bs=8`) | `65%` | [`logs/c64/`](logs/c64/) |
| 96 | 192 (192/192) | `89.9941%` | **`306.45`** | **`38.31`** | `158.23 s` / `267.04 s` | `157.5 ms` / `261.5 ms` | `31.9 ms` | `323.69 s` | **`~385–411 tok/s`** (`bs=12`) | `80%` | [`logs/c96/`](logs/c96/) |
| **128** | **128 (128/128)** | **`89.9941%`** | **`313.94`** | **`39.24`** | `205.17 s` / `354.53 s` | `205.3 ms` / `354.2 ms` | `34.9 ms` | `417.02 s` | **`~470–471 tok/s`** (`bs=16`) | `95%` | [`logs/c128/`](logs/c128/) |

服务端静态资源与峰值（详见 [`logs/server_summary.txt`](logs/server_summary.txt) 与 [`logs/hbm_peak.log`](logs/hbm_peak.log)）：
- KV 池容量（单卡）：`full=2,643,072`、`swa=43,136`、`c4=660,768`、`c128=20,649`（可无排队同时驻留 16 条 1M/90% 命中请求）
- Decode NPU Graph 捕获：`bs=[1, 2, 4, 8, 12, 16]`，耗时 `53.02 s`，占用 `6.04 GB`，捕获后空闲显存 `9.97 GB`
- 全程 4 档压测 HBM 峰值：`97,887 / 98,304 MB`（安全无 OOM）

## 3. 调优过程横向对比（过程日志已清理，结论保留于此）

| 配置 / 并发 | 关键参数变化 | 输出吞吐 (`token/s`) | 相对基线 `C=48` | 说明 |
| --- | --- | ---: | ---: | --- |
| 基线 cfg3 `C=8` | `SPEC=0`, `deepep`, `8K/rank`, `m=0.82`, `bs=1..8`, `FUSE_WQA=0`, `MS=0` | `164.55` | `-34.6%` | 单卡 `bs=1`，Decode 仅 `~52 tok/s` |
| 基线 cfg3 `C=32` | 同上 | `233.60` | `-7.2%` | 单卡 `bs=4`，Decode `~150 tok/s` |
| 基线 cfg3 `C=48` | 同上 | `251.61` | `0.0%` | 91% KV 池占用，无法再提并发 |
| 中间 cfg8 `C=48` | `ascend_ops (alltoallv/ll)` + `EP=8` + `FUSE_WQA=1` + `DISPATCH=16` + `10K/rank` + `m=0.82` | `273.76` | `+8.8%` | 同并发提速 +8.8%；`C=56` 因 `m=0.82` KV 池在 6 条/卡满 95% 回落至 `263.06` |
| 中间 cfg9 `C=48` / `C=64` | `SPEC=1` DSPARK + `ascend_ops` + `7.5K/rank` + `m=0.845` | `261.94` / `201.64` | `+4.1%` / `-19.9%` | 单卡纯 Decode 虽达 `503–526 tok/s`，但变长接受致 DP8 错峰，单卡切入 25 s Prefill 通过 MLP 同步拖停其余 7 卡 |
| **最优 cfg10b `C=48 / 64 / 96 / 128`** | **`SPEC=0` + `ascend_ops (alltoallv/ll)` + `FUSE_WQA=1` + `DISPATCH=16` + `MS=1` + `CWAR=0` + `9.2K/rank` + `m=0.84` + `bs=1..16`** | **`279.56` / `293.84` / `306.45` / `313.94`** | **`+11.1%` ~ `+24.8%`** | **全面最优，兼顾零 256K 边界报错与高并发无排队** |

### 关键技术结论与已排除边界

1. **瓶颈分解**：在 `C=128`（单请求单卡总耗时 `26.09 s`）下，1K Decode 已压缩至仅 **`2.18 s`（8.4%）**，其余 **91.6%（`23.91 s`）** 均为每条请求 100K 未命中后缀的 Prefill 计算。
2. **256K 边界 `507015` 算子 trap 规避**：`CHUNKED_PREFILL=65536`（`8,192/rank`）在第 32 块精确踩中 `262,144` token（`c4=65,536`）时会在 `kernel_Quant_lightning_indexer_0ll37K+0x2028` 触发 `507015`（`subErrType: 0x4`）。采用不整除 `262,144` 的 **`CHUNKED_PREFILL=73728`（`9,216/rank`，按 `258,048 → 267,264` 跨过边界）** 后彻底规避，后续数百条 1M 请求零报错。
3. **DSPARK（`SPEC=1`）在单机混部 DP8 不适合冲吞吐**：变长接受导致 8 张 DP 卡完成错峰，跨卡 MLP 同步将正在 Decode 的卡拖停等待 Prefill；单机混部冲吞吐使用 `SPEC=0` 严格锁步最优。
4. **已实测排除的显存/功能边界**：
   - `16K/rank` chunk（`CHUNKED_PREFILL=131072`）：首个 chunk 即打满 96 GB HBM（`98,298 / 98,304 MB`）卡死；
   - `ascend_ops` `prefill="fused_op"`（MegaMoE）：启动期对称 EP 缓冲区额外申请 `801 MB` 触发 `EL0019` 显存不足；
   - `ascend_ops` `prefill="allgather"`（`7.5K` / `4.5K/rank`）：DP8 × AllGather 在每卡展开 8 倍 MoE 激活，均在 `HcclAllGather` 触顶 HBM（`98,230–98,235 / 98,304 MB`）；
   - `--cuda-graph-backend-prefill breakable`：当前提交 `b4507d7` 缺少 DSV4.1 `compress_ratio=0` metadata 暂不支持；
   - `--prefill-decode-interval 32`：纯吞吐场景默认关闭（`PREFILL_DECODE_INTERVAL=0`）。

## 4. 一键复现命令（A5 `yy_test` 容器内）

`scripts/serve_mixed_single_node.sh` 已将 `mixed-cfg10b` 参数设为默认值，并与 `22023:/mnt/share/y00627667/scripts/DeepSeek-V4.1-Flash-1017/A5/serve_mixed_single_node.sh` 保持一致。

```bash
# 1. 启动服务（默认即 mixed-cfg10b 最优参数）
SCRIPTS_DIR=<本目录>/scripts
bash "$SCRIPTS_DIR/serve_mixed_single_node.sh" mixed > /mnt/pd-1m-20261130/runs/mixed-best-server.log 2>&1 &

# 等待就绪
until curl -sf http://127.0.0.1:30000/health >/dev/null; do sleep 2; done

# 2. 运行最高吞吐点压测（默认 C=128, DATA_NUM=128, 1M/1K/90% 命中）
bash "$SCRIPTS_DIR/run_best_bench.sh"

# 或顺序扫全 4 档（C=48 / 64 / 96 / 128）
MODE=sweep bash "$SCRIPTS_DIR/run_best_bench.sh"
```

## 5. 目录清单

- **启动与压测脚本**（[`scripts/`](scripts/)）：
  - [`scripts/serve_mixed_single_node.sh`](scripts/serve_mixed_single_node.sh) — 最优配置服务启动脚本
  - [`scripts/run_best_bench.sh`](scripts/run_best_bench.sh) — 最优配置一键压测脚本（支持单点与 4 档 sweep）
  - [`scripts/bench_ais.sh`](scripts/bench_ais.sh) — 单轮 AISBench 压测核心脚本
  - [`scripts/run_driver_original.sh`](scripts/run_driver_original.sh) — 当次 `22023` 实测原版编排脚本（供完整审计）
  - [`scripts/sglang_prefix_metrics.py`](scripts/sglang_prefix_metrics.py) — `/metrics` 服务端前缀命中计数采集
  - [`scripts/validate_ais_run.py`](scripts/validate_ais_run.py) — 成功率、长度、命中率全量校验脚本
- **实测日志与报告**（[`logs/`](logs/)）：
  - [`logs/server.log`](logs/server.log) — 完整 SGLang 服务端日志（启动、KV 池、图捕获及 4 档压测全程）
  - [`logs/server_summary.txt`](logs/server_summary.txt) — 服务端关键指标与 HBM 峰值摘要
  - [`logs/hbm_peak.log`](logs/hbm_peak.log) — 全程 5 秒间隔 HBM 峰值采样曲线
  - [`logs/driver.log`](logs/driver.log) — 原版编排脚本完整控制台输出
  - [`logs/c128/`](logs/c128/)、[`logs/c96/`](logs/c96/)、[`logs/c64/`](logs/c64/)、[`logs/c48/`](logs/c48/) — 各档并发的完整 AISBench 结果（`aisbench_result.csv`、`gsm8k.csv`、`gsm8k.json`、`gsm8k_plot.html`、`verification.json`、`prefill-cache-snapshots.jsonl`、`command.txt`、`config.py`、`console.log`、`aisbench.log`）
