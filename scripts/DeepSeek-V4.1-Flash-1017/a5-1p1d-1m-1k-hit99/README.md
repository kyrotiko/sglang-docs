# DeepSeek-V4.1-Flash-1017 — 双机 16 卡 A5 1P1D（1M / 1K / 99% 命中）基线报告

使用两台 Ascend 950DT ×8（`22022` 作为 Prefill，`22023` 作为 Decode + Router），每台启用 TP8 / attention-DP8，P 与 D 之间通过 `device_urma` 传输 KV，HTTP / HCCL / GLOO / memfabric store 使用内网 `enp39s0f3`。

## 1. 测试环境与软件版本

| 项目 | 值 |
| --- | --- |
| SGLang | `BourneSun0527/sglang1` 的 `dsv41-a5-final`，`b4507d7a679b0a772b9590dba3f24b1f7533194e` |
| 镜像与 CANN | 两台 `yy_test`，CANN `9.2.0` B060，`memfabric_hybrid 1.5.0.dev20261127` |
| 模型权重 | `/mnt/share/weight/DeepSeek-V4.1-Flash-1017` |
| AISBench | `AISBench/benchmark`，`f983fb0052ed2b9e3a75bd96b833f40adc16985c` |
| 前缀工具 | `rayn-zzz/aisbench_auto_tools_prefix`，`c8af996bdbcd2e665675c8e3e282671fdb7c95bf` |
| 序列与缓存 | `IN_LEN=1000000`、`OUT_LEN=1024`、`HIT_PCT=99`、`context_len=1048576`；P 开启 radix cache，两端关闭 DSPARK，D 捕获 batch `1/2/4/8` |

## 2. 实测成绩（2026-11-30）

P/D 每 rank 逻辑 KV 槽位分别为 `1,652,096` / `1,591,808`（D 未开 radix cache，当前单 rank 同时驻留 1 条完整 1M 请求）。全部 3 档通过 `validate_ais_run.py` 校验（输出均为 `1,024`）：

| 运行 | 并发 | 成功 | P 端实测命中 | 输出吞吐 (`token/s`) | TTFT P90 | TPOT P90 | E2E P90 | 日志归档 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline C8 | 8 | 32/32 | `98.9947%` | `305.62` | `8.440 s` | `18.3 ms` | `27.135 s` | [`logs/ais-1m-c8/`](logs/ais-1m-c8/) |
| Baseline C16 | 16 | 64/64 | `98.9948%` | `340.62` | `33.829 s` | `18.3 ms` | `52.980 s` | [`logs/ais-1m-c16/`](logs/ais-1m-c16/) |
| **Baseline C24** | **24** | **96/96** | **`98.9947%`** | **`342.66`** | `52.521 s` | `18.4 ms` | `71.168 s` | [`logs/ais-1m-c24/`](logs/ais-1m-c24/) |

- `C8` 预热约 `220.4 s` 未计入正式测量；`C16` / `C24` 复用同一已热前缀与不同后缀。
- `C16` 较 `C8` 吞吐提升 `+11.45%`；`C24` 仅再提升 `+0.60%` 但 TTFT P90 增加 `18.69 s`。若后续继续调优 1P1D，可优先按每 token `1,630 B` 评估提升 `D_MEM_FRACTION=0.84` 以增大 D 侧并行解码 batch。

## 3. 复现命令

```bash
# 22022（Prefill）
bash scripts/serve_pd_1p1d.sh prefill

# 22023（Decode）
bash scripts/serve_pd_1p1d.sh decode

# 22023（就绪检查、拉起 router 并跑压测）
bash scripts/check_pd.sh
bash scripts/run_sweep.sh
```

## 4. 目录清单

- **脚本**（[`scripts/`](scripts/)）：`serve_pd_1p1d.sh`、`check_pd.sh`、`setup_aisbench.sh`、`bench_ais.sh`、`run_sweep.sh`、`check_dataset.py`、`sglang_prefix_metrics.py`、`validate_ais_run.py`
- **日志**（[`logs/`](logs/)）：[`ais-1m-c8/`](logs/ais-1m-c8/)、[`ais-1m-c16/`](logs/ais-1m-c16/)、[`ais-1m-c24/`](logs/ais-1m-c24/)
