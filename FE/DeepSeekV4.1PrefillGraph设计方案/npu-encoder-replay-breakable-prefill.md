# A5 V4.1 Encoder replay 与 Breakable Prefill

基底 `45ebda9e03` 包含 #81、#117 和 #118。#118 的 `--yoco_clip 140` 在 V4.1、CP1 下同时开启 Encoder 和 Decoder SWA bounded replay。Encoder 恢复请求窗口，主池因此没有分页 SWA 地址映射。`Dsv41PrefillGraphMetadata` 无条件翻译分页 SWA 槽会在捕获初始化触发断言。用真实映射方法做 CPU 探针已复现，分页对照成功分配 2048 行。

## 执行

1. 预填充回放前从本批请求与折叠下界生成精确 `NPUWindowLayout`，拿到 staging、读写、历史和 ring 提交地址；生成后再适配当前图桶容量。保留 request window 和现有分页主池的不同坐标。压缩和 Indexer 用完整历史；压缩写地址沿用 eager 对折叠行的过滤，并保留 C2 配对次序。
2. 每个图桶持有固定地址的窗口布局和 SWA 页表。回放先更新布局，再激活它。Padding 的稀疏读长为零，写到无读者的 workspace 行，提交只命中预留页里的 sink。窗口的只读零行保持为零。对于较短的 batch，提交规则仍按有效序列末尾计算。
3. 外层 MQSMLA 图执行窗口历史 staging、SWA 写、Attention 和每层提交。切到 Decoder 尾部时保持全 extend 的源层压缩预写，通过原有图断点进入本批精确的 eager 尾部布局。将结果写入与外层固定 scatter 对接的缓冲区，退出恢复 full 布局。分页 SWA 继续用原有双图路径。

## 生命周期

| 时刻 | 布局与地址 |
| --- | --- |
| Capture | 按桶分配固定形状的布局。填入连续 dummy 位置并使用保留请求槽，不复用真实请求的 ring 地址。 |
| Replay prep | 从 live layout 按有效行刷新固定张量。先更新历史与 commit，再刷新匹配的算子表和尾部 scatter。 |
| Replay | 激活外层布局后提交图。尾部断点用本批布局，结束后恢复外层布局。 |
| Fallback | 按 DP graph admission 共同选择 eager。request-window 层不使用分页 fallback。 |
| Exception | 清理本次回放的 host 引用和尾部切换标记。图池持有固定缓冲直至该图释放。 |

首版覆盖 A5 MQSMLA、CP/DCP/PP1 的普通文本 Prefill，每个 rank 的图按现有约束容纳一个请求。带 request window 的 Decoder 尾部走 eager 断点。生产形状来自实际桶和窗口大小，2K 用于验收。DSpark 等额外读者需有与真实 replay 一致的 selector 才能用此图。

## 验证

同一图桶先跑冷请求，再跑另一个槽位的短 folded hit，最后继续该请求读回 committed ring。CPU 检查固定地址、有效行、padding、skip slots、历史下界、真实 KV 提交和尾部选择。A5 检查两次实际外图回放、非零命中和 eager 对照，另测 2K 稳态吞吐。
