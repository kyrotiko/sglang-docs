# A3 DeepSeek-V4.1 Flash KV Cache INT8

`DeepSeek-V4.1-Flash-1017-w4a8` 在 A3 上有两个独立开关。`--kv-cache-dtype int8` 压缩注意力实际读取的主 KV，`--indexer-kv-cache-dtype int8` 压缩筛选历史位置用的索引 K。框架默认两者均为 BF16，[手动启动脚本](../../scripts/DeepSeek-V4.1-Flash-1017-w4a8/serve/mix/serve_c8.sh)默认两者均为 INT8。DSpark 草稿保持 BF16。

| 想了解什么 | 从这里开始 |
| --- | --- |
| 为什么选 608 B，旧版为什么慢 | [需求与方案取舍](analysis/gap_analysis.md) |
| 两个 PR 各改了什么，如何计算显存 | [读写格式与实现分工](design/c8_kv_cache.md) |
| 第一次读代码 | [跟着位置 129 走一遍](design/code_walkthrough.md) · [写主 KV](design/code_walkthrough.md#writer) · [选历史位置](design/code_walkthrough.md#indexer) · [融合读取](design/code_walkthrough.md#reader) |
| 怎么启动和复测 | [服务、AISBench 与 EvalScope](validation/reproduction.md) |
| 实测结果和原始报告在哪 | [四组功能、性能与 GPQA](validation/results.md) |

**2026-12-24 单机实测**　四组配置共 20/20 个功能请求成功。128K 输入、1K 输出、并发 32、实测前缀命中 89.94% 时，双 INT8 相对双 BF16 全程输出吞吐提高 34.22%，稳态提高 36.11%。GPQA Diamond 分别答对 179 和 177 题，共 198 题。这轮同时切换两个开关，无法单独估计其中一个的收益。

[框架 PR #61166](https://github.com/sgl-project/sglang/pull/61166) · [算子 PR #1295](https://github.com/sgl-project/sgl-kernel-npu/pull/1295) · [旧版 528 B 交互页与动画](analysis/gap_analysis.md#history)
