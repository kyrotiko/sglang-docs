# DeepSeek-V4.1-Flash-1017 — A5 1P1D 的 16K 纯 P / 纯 D 稳态摸测

## 环境

- 两台 Ascend 950DT ×8：`22022` Prefill，`22023` Decode，单角色 TP8 / attention-DP8 / EP8。
- [Ascend/sglang `release/20261215`](https://github.com/Ascend/sglang/tree/release/20261215) @ `16f56c2193abeb34cb946cd88e15fdaed98145d5`。
- CANN `9.2.0` B061，独立容器 `yy_pd_release_20261215`。B060 对照在 V4.1 Decode 图捕获期间因 `mhc_pre_dpskv4` 的 `impl="auto"` 不兼容 `pre_mix` / `return_pre` 而退出。
- 权重在 `/mnt/share/weight/DeepSeek-V4.1-Flash-1017`；两台容器的 `$HOME` 都在本地 ext4，缓存根目录为 `$HOME/.cache`，新日志在 `$HOME/perf/DeepSeek-V4.1-Flash-1017/a5-1p1d-16k-pure-p-d/`。
- AISBench `3.1.0` @ `f983fb0052ed2b9e3a75bd96b833f40adc16985c`，入口 `$HOME/aisbench/venv/bin/ais_bench`；封装 `$HOME/aisbench/tools` @ `c8af996bdbcd2e665675c8e3e282671fdb7c95bf`。沿用 [安装脚本](../a5-1p1d-1m-1k-hit99/scripts/setup_aisbench.sh) 的 editable install。

## 测量口径

| 场景 | 请求 | 主指标 |
| --- | --- | --- |
| 纯 P | 16,384 token 输入目标，禁用 radix cache。直连 Prefill worker，采样首 token，不启动 Decode 处理该请求。 | AISBench `stable` 的 **Input Token Throughput**，并检查设备、主机和存储缓存命中增量都为零。 |
| 纯 D | 16,384 token 输入目标，使用 SGLang 的 fake prefill 跳过真实 P 和跨机 KV 传输；API 输出 1,025 token，其中 1 个是虚拟交接 token。 | AISBench `stable` 的 **Output Token Throughput**，另列扣除虚拟交接 token 后的 1,024 实际 Decode token/s。 |

输入长度按服务端 usage 校验，包含 chat 模板额外 token。正式轮用 `$HOME/aisbench/tools` 的 `DEFAULT_PERFORMANCE_TEST = "stable_stage"`，预热另跑，不纳入正式成绩。`verification.json` 记录稳态窗口长度和全轮最大单请求时延；AISBench 建议正式稳态窗口不短于该时延的三倍。纯 P 和纯 D 独立测得，不能当作真实跨机 1P1D 端到端吞吐。

## 脚本

- [`scripts/create_container.sh`](scripts/create_container.sh)：使用本机 B061 镜像新建独立测试容器，不替换现有容器。
- [`scripts/serve_pd.sh`](scripts/serve_pd.sh)：支持 `prefill`、`decode`、`router`。测纯 D 时默认 `TRANSFER=fake`；若验证真实 PD 链路，两端都用 `TRANSFER=ascend` 并通过 router 发请求。
- [`scripts/bench_ais.sh`](scripts/bench_ais.sh)：复用原 AISBench 封装，准备预热与正式数据，归档参数、日志及校验产物。
- [`scripts/run_sweep.sh`](scripts/run_sweep.sh)：确认八张 NPU 空闲后启动单角色服务，跑连通性测试及指定并发，完成后退出该服务。`MOE=megamoe` 启用对应角色的 `ascend_ops` / `fused_op`；`BOUNDED_REPLAY=1` 显式开启 decoder SWA bounded replay，主要对比纯 P。

## 实测结果（2026-12-02）

本轮最佳均为 AISBench 稳态实测：**纯 P 85,177.39 输入 token/s**（C=32，DeepEP + bounded replay）；**纯 D 7,216.49 输出 token/s**（C=160，DeepEP）。两项是独立压测，不是端到端吞吐。Router 曾发现并正确注册两个真实 PD worker，`/readiness` 返回 200，但未完成真实请求的跨机 KV 传输校验。本轮测试已暂停。

### 纯 D：DeepEP 小图基线

`22023` DeepEP 基线：B061、Decode 图 `[1, 2, 4, 8]`、关闭多流、最多 64 个活跃请求（8/rank），每 rank `524,288` 个逻辑 KV 槽位。三档均通过长度和成功率校验，稳态窗口均超过本轮最大单请求时延的三倍。

| 并发 | 正式请求通过 | 稳态请求数 | 稳态时长 | 纯 D 输出吞吐（token/s） | 归档 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 32 | 192/192 | 160 | 87.420 s | 1,874.18 | [`c32`](logs/decode-deepep/c32/verification.json) |
| **64** | **384/384** | **320** | **95.323 s** | **3,437.58** | [`c64`](logs/decode-deepep/c64/verification.json) |
| 96 | 576/576 | 479 | 164.028 s | 2,990.32 | [`c96`](logs/decode-deepep/c96/verification.json) |

吞吐已扣除虚拟交接 token。C=96 仍使用 64 活跃请求上限，不能解读为每 rank 都用 `bs=12` 做 Decode。原生 AISBench 结果、配置、驱动及服务端日志见 [`logs/decode-deepep/`](logs/decode-deepep/)；完整请求细节保留在 `22023:$HOME/perf/DeepSeek-V4.1-Flash-1017/a5-1p1d-16k-pure-p-d/decode-deepep-replay0.aLvzzT/`。

在同镜像、同版本以及空闲的 8 卡环境中复测 DeepEP 最优并发：

```bash
D_GRAPH_BS='1 2 4 8' MAX_RUNNING=64 CONCURRENCIES=64 MULTI_STREAM=0 \
  bash scripts/run_sweep.sh decode
```

`22023` 此前的 B061 大图配置在首档 `bs=24` 捕获时设备日志报 `507014`，未生成成绩。小图对照同时改变了捕获范围和多流，不能归因为其中单个参数。

同一图档与活跃请求上限下，MegaMoE C=64 的纯 D 稳态成绩为 **3,040.58 token/s**（384/384，稳态窗口 107.769 s），比 DeepEP C=64 低 **11.5%**。见 [`logs/decode-megamoe/c64/verification.json`](logs/decode-megamoe/c64/verification.json)。MegaMoE C=96 主动取消，不记录成绩。

### 纯 D：128 活跃请求、扩大图档

`22023` 的真实 Ascend PD Decode worker 使用 `TRANSFER=ascend`，图档 `[1, 2, 4, 8, 12, 16]`，关闭多流，上限 128 个活跃请求（16/rank）。纯 D 请求仍使用虚拟交接直接打 D，不经过 router 和真实 KV 传输。

| 并发 | 正式请求通过 | 稳态请求数 | 稳态时长 | 纯 D 输出吞吐（token/s） | 归档 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 96 | 576/576 | 480 | 102.794 s | 4,781.58 | [`c96`](logs/decode-deepep-wide/c96/verification.json) |
| **128** | **768/768** | **640** | **107.131 s** | **6,117.39** | [`c128`](logs/decode-deepep-wide/c128/verification.json) |

两档稳态窗口均超过全量最大请求时延的三倍。C=128 的原生 AISBench 输出吞吐是 6,123.36 token/s，扣除每请求一个虚拟交接 token 后为 6,117.39 token/s；比 DeepEP 小图 C=64 高 **78.0%**。见 [`logs/decode-deepep-wide/`](logs/decode-deepep-wide/)。

### 纯 D：160 活跃请求、扩大到 `bs=20`

保持 DeepEP、Ascend 传输后端、关闭多流，将活跃请求上限增至 160（20/rank），图档 `[1, 2, 4, 8, 12, 16, 20]`。C=160 正式请求 **960/960** 通过；稳态 800 条、113.518 秒，全轮最大请求时延 28.646 秒。原生 AISBench **7,223.54 token/s**，扣除虚拟交接 token 后 **7,216.49 token/s**，比 C=128 高 **18.0%**。见 [`logs/decode-deepep-c160/`](logs/decode-deepep-c160/)。

同配置复测需要 Ascend store（如已启动的 Prefill worker）：

```bash
TRANSFER=ascend D_GRAPH_BS='1 2 4 8 12 16 20' MAX_RUNNING=160 \
  CONCURRENCIES=160 MULTI_STREAM=0 bash scripts/run_sweep.sh decode
```

### 纯 P：DeepEP 基线

`22022` 使用 Ascend PD Prefill worker（`TRANSFER=ascend`），请求直发 P。`P_CHUNK=65536`（8,192/rank）、`P_MAX_PREFILL_REQUESTS=8`，关闭 bounded replay。全量计数验证设备、主机和存储均零命中，各档稳态窗口都超过最大请求时延的三倍。

| 并发 | 正式请求通过 | 稳态请求数 | 稳态时长 | 纯 P 输入吞吐（token/s） | 归档 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 8 | 48/48 | 40 | 14.155 s | 46,310.52 | [`c8`](logs/prefill-deepep/c8/verification.json) |
| 16 | 96/96 | 80 | 26.289 s | 49,871.09 | [`c16`](logs/prefill-deepep/c16/verification.json) |
| **32** | **192/192** | **160** | **48.521 s** | **54,040.47** | [`c32`](logs/prefill-deepep/c32/verification.json) |

基线日志见 [`logs/prefill-deepep/`](logs/prefill-deepep/)。首轮另一容器重新占卡导致显存不足，未产生性能数据。

### 纯 P：DeepEP + decoder SWA bounded replay

同样的 P 参数，只加 `--enable-decoder-swa-bounded-replay`。两档全量校验通过，P 端零缓存命中；稳态窗口均超过最大请求时延的三倍。

| 并发 | 正式请求通过 | 稳态请求数 | 稳态时长 | 纯 P 输入吞吐（token/s） | 同并发提升 | 归档 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16 | 96/96 | 80 | 16.898 s | 77,587.16 | +55.6% | [`c16`](logs/prefill-bounded-replay/c16/verification.json) |
| **32** | **192/192** | **160** | **30.784 s** | **85,177.39** | **+57.6%** | [`c32`](logs/prefill-bounded-replay/c32/verification.json) |

服务和 AISBench 日志见 [`logs/prefill-bounded-replay/`](logs/prefill-bounded-replay/)。复测本轮最高纯 P 吞吐：

```bash
TRANSFER=ascend BOUNDED_REPLAY=1 CONCURRENCIES=32 bash scripts/run_sweep.sh prefill
```
