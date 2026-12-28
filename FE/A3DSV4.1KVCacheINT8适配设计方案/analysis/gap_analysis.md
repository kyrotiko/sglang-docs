# 为什么选择 608 B 融合注意力

[总览](../README.md) · [当前设计](../design/c8_kv_cache.md) · [实测报告](../validation/results.md)

## 要压缩的两份数据

W4A8 描述权重和激活。推理时还要保存历史状态，供下一次生成时查询。这里的 C8 指主 KV 缓存使用 INT8 编码。模型为每个已存位置保存一条 512 维共享向量，注意力的 K 和 V 共用它，按 BF16 计算占 `512 × 2 = 1024 B`。

索引 K 负责挑选历史位置。只压缩索引，相当于缩小目录，正文占用仍然不变。主 KV 和索引 K 会分别影响读出的数值和选中的位置，所以保留两个开关。DSA 曾在 [#42224](https://github.com/sgl-project/sglang/pull/42224) 引入索引开关，在 [#49502](https://github.com/sgl-project/sglang/pull/49502) 增加主 KV INT8，随后在 [#53662](https://github.com/sgl-project/sglang/pull/53662) 调整默认联动。A3 V4.1 用自己的缓存池，省略索引开关时仍用 BF16。

| 原有实现 | 可以复用 | 需要补齐 |
| --- | --- | --- |
| A3 V4 / V4.1 | 页分配、滑窗、压缩状态、图回放 | 旧入口强制 BF16。显式 INT8 要一路保留到容量规划、建池、写入、读取和传输。 |
| DSA | 动态量化经验和第一版稀疏读算子 | V4.1 要同时读滑窗和压缩历史，两者使用不同的页表。 |
| A5 V4.1 | 用布局选择算子、索引源层共享 | A5 的 FP8 / FP4 编码与 A3 不同。即使两种记录碰巧同宽，算子也不能互换。 |

<a id="history"></a>
## 528 B 旧版为何被替换

首版把 512 维全部量化，另存 4 个 FP32 缩放系数，共 528 B。带压缩历史的层要分别读两次，再用两侧的最大值、指数和与 sink 合并。40 层共有 78 次主注意力读取。正式方案让读算子一次处理两侧，每层读一次，并保留 BF16 位置编码。

| 2026 年试验 | 当时的比较与结论 |
| --- | --- |
| 12 月 18–19 日，首版 `48cc843e34` | 六组设备数值对照通过，131072 token 检索重复命中 130944。双机分组、带实验预热补丁时，BF16 / 528 B 的 AIME 2026 为 233 / 231（共 240），GPQA 为 182 / 176（共 198）。[当时的完整报告](https://github.com/kyrotiko/sglang-docs/blob/4a72a69eda7c842dd1a3a5c99ed0367bc70afff5/FE/A3DSV4.1KVCacheINT8适配设计方案/validation/evalscope_accuracy_2026-12-19.md) |
| 12 月 22 日，纯主 KV `e35bb26dd6` | B090 同机，仅切主 KV。AIME 2026 均为 234/240，GPQA 182 → 181/198。128K/1K、并发 32 的全程吞吐 348.52 → 283.09 tok/s（−18.77%），稳态下降 19.21%。两轮服务种子和额外预热有差异。 |
| 12 月 22 日，独立索引联调 | 框架 `701134afd1` 配算子 `0ab7c655b2`，14 项设备测试通过，四组开关共 20/20 个请求成功。主 KV 仍为旧版。 |
| 12 月 23 日，定位与 P0 | 设备记录显示独立合并耗时增量最大，其次为额外读取和写回。只用 Ascend C 融合合并后，该环节耗时减少约 89%，整机吞吐仅从 320.19 提升到 331.35 tok/s（+3.49%）。GPQA 补跑缺失 7 题后为 178/198。 |
| 12 月 23–24 日，608 B | 改用配套写入器和融合读算子，去掉框架的两路合并。先验证七个算子，再验证完整 wheel 与整模。[正式数据](../validation/results.md)单独以同机双 BF16 为基线。 |

[旧版交互页](../learn/dsv41-a3-c8-kv-cache-viz.html) · [48 秒 SVG 动画](../learn/dsv41-a3-c8-flow.svg) · [528 B 逐行教程存档](https://github.com/kyrotiko/sglang-docs/blob/4a72a69eda7c842dd1a3a5c99ed0367bc70afff5/FE/A3DSV4.1KVCacheINT8适配设计方案/design/code_walkthrough.md)

<details>
<summary>旧版原始记录（相对当次容器的 $HOME/logs/）</summary>

| 试验 | 归档 |
| --- | --- |
| 12 月 22 日精度 | `serve-a3-mainkv-bfloat16-20261222-084840-qYhuqZ/trial-wrZP7y`、`serve-a3-mainkv-int8-20261222-095105-uHTmkK/trial-Ub3Q5P/paired-tx62r7as.json` |
| 12 月 22 日性能 | `serve-a3-mainkv-perf-bfloat16-20261222-131954-H8L5rG/trial-F5s5yP`、`serve-a3-mainkv-perf-int8-20261222-134847-yTDTVU/trial-MLnGl2/paired-3vf70wdi.json` |
| 独立索引 | `build-a3-indexer-20261222-071358-PIPf2R`、`serve-a3-kv-int8-index-int8-20261222-080545-rwwlKw/trial-gw5USU` |
| 两路读取与 P0 | `serve-a3-mainkv-profile-int8-20261223-014624-RUMc3k/trial-iJwLDE`、`serve-a3-mainkv-merge-int8-20261223-022016-y8HV9u/trial-0uCdIt/fusion-t6pkawy0.json` |
| P0 性能和精度 | `serve-a3-p0-fused-int8-20261223-025052-xwbVge/trial-ngCzqy/paired-gxqmt8z0.json`、`serve-a3-p0-gpqa-resume-20261223-103258-ZESyUJ/trial-fLLOTL/gpqa_diamond/20261223_103418/reports/dsv4/gpqa_diamond.json` |
| 608 B 单卡探针 | `build-a3-cann608-20261223-112920-ccjRX3/trial-PqbQqD` |

</details>

<a id="startup"></a>
## 启动阶段的 507018

在早期 A3 镜像上，CPU Engram 与 DSpark 同开时，首次 HCCL 通信和自定义 AiCPU 的初始化顺序会影响图捕获。未引入 C8 的 `c6e55fd03b` 同样能复现。首版 BF16 在主图触发，528 B 主模型绕过该元数据算子，直到 BF16 草稿图才触发。

当前脚本使用内置 `--pre-warm-nccl`，两个 PR 都不包含当时的启动补丁。再次遇到 `507018` 时，先检查首个失败算子、图捕获阶段和预热顺序，再核对驱动、固件与镜像。[原始排障对照](https://github.com/kyrotiko/sglang-docs/blob/4a72a69eda7c842dd1a3a5c99ed0367bc70afff5/FE/A3DSV4.1KVCacheINT8适配设计方案/analysis/hccl_aicpu_507018.md)保留了不同版本的启动日志路径。
