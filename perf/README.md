# 性能摸测归档（`perf/`）

按 `perf/<模型>/<测试场景>/` 组织，每个场景目录自包含启动脚本（`scripts/`）、压测与校验脚本（`scripts/`）以及最终生效配置对应的实测日志（`logs/`）。

## DeepSeek-V4.1-Flash-1017

| 测试场景 | 拓扑 | 负载口径 | 最佳整轮输出吞吐 | 文档与归档 |
| --- | --- | --- | ---: | --- |
| 单机 8 卡 A5 混部（最优配置 `mixed-cfg10b`） | 1×8 Ascend 950DT（TP8 / EP8 / DP8） | 1M 输入 / 1K 输出 / 90% 命中 | **`313.94 token/s`**（`C=128`，单卡 `39.24 tok/s`） | [`DeepSeek-V4.1-Flash-1017/a5-8npu-mixed-1m-1k-hit90/`](DeepSeek-V4.1-Flash-1017/a5-8npu-mixed-1m-1k-hit90/README.md) |
| 双机 16 卡 A5 1P1D（基线） | 2×8 Ascend 950DT（1P1D，`device_urma`） | 1M 输入 / 1K 输出 / 99% 命中 | **`342.66 token/s`**（`C=24`） | [`DeepSeek-V4.1-Flash-1017/a5-1p1d-1m-1k-hit99/`](DeepSeek-V4.1-Flash-1017/a5-1p1d-1m-1k-hit99/README.md) |
