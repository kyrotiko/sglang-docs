# GLM-5.3-w8a8 开 prefill graph 掉精度：DSA query 布局 capture/replay 不一致

- 日期：2026-12-01（定位与修复）；2026-12-02 整理
- A3 双节点，每节点 16 个计算芯片（die），`tp=32`，`attn-dp=8`。
- 配置：GLM-5.3-w8a8，`--cuda-graph-backend-prefill breakable`，
  buckets `128 256 384 512 768 1024`，NEXTN 3/1/4，`--disable-radix-cache`

## 0. 结论摘要

开 prefill graph 掉精度的直接原因是：**prefill graph 的 capture 与 replay 对
同一批 DSA query 采用了不同的布局**。不是数值误差，是 token 级的数据错位：
模型看到的 prompt 尾部被替换成别的 rank 的 query 行，表现为"问题被截断/乱码"。

- capture 用满 bucket 的假请求，`DSA token-shard` 与 `DSA indexer
  query sharding` 都生效，布局被录进图；
- replay 用真实 batch，attention-DP MAX_LEN padding 让两个规划器在 eager
  侧返回 `None`，而图里跑的还是 capture 时的 sharded/local 布局；
- eager attention 把"每 rank 自己的 top-k 行"当成全宽 top-k 解释，后续 token
  的注意力读错行。

修复：在 `is_in_prefill_graph_scope()` 内禁用这两个 query 规划器，使 capture
与 replay 使用同一套（非 shard）布局。修复必须在 capture 前生效（重启），
运行期开关无法改变已录好的图。

修复后全量 GPQA Diamond 198 题：**178/198 = 89.9%**（用例基线 0.912；
修复前同机开图为 29/55、2/28）。

## 1. 现象与判据

- 关图 GPQA ≈ 0.94（60 题）。
- 开图（`--moe-a2a-backend ascend_ops`，prefill=allgather）部分评测 29/55；
  受控 28 题 A/B（concurrency 8、greedy、max_tokens 4096）为 **2/28**。
- 错题的 reasoning 里出现明确证据，模型看到的 prompt 不是完整原文：

```text
The user's message appears to be cut off or garbled.
question text and answer options appear to be cut off after "and"
0000216994 00000000000 0000216994 00000000000 ...
Go ahead and share the question!
```

判据：不是"算错"，而是输入被替换/截断；且同一 prompt 在关图时输出正常，
说明问题在图路径本身，而不是模型或采样。

## 2. 根因

### 2.1 两个规划器都用"实时长度"决定布局

`python/sglang/srt/layers/attention/dsa/dsa_token_shard.py`

- `_build_dsa_token_shard_plan()` 用 `extend_seq_lens_cpu` 推出
  `num_tokens` / `num_tokens_pad`；
- `num_rows = forward_batch.input_ids.shape[0]`，即 MAX_LEN padding 后的宽度；
- `num_rows > plan.num_tokens_pad` 时拒绝：
  `DSA token-shard is off for batches padded past the plan (...)`。

`python/sglang/srt/layers/attention/dsa/dsa_npu_indexer.py`

- `_get_indexer_query_shard()` 同样按实时长度判断，`num_tokens` 不在
  `[shard.total, padded]` 内时拒绝；
- `_IndexerQueryShard.resolve()` 在 indexer 内部决定 top-k 是
  "每 rank 自己的行"（local，**跳过 top-k all-gather**）还是全宽：它调用
  `get_dsa_token_shard_plan(forward_batch)`，`plan is not None` 就走 local。

### 2.2 capture 与 replay 的输入天然不同

capture 用**满 bucket 的假请求**（例如 512 token），`rows == tok == pad`，
两个规划器都生效：

```text
DSA token-shard is ON: the attention query is sharded across 4 ranks at extend
DSA indexer query sharding is active: prefill indexer queries split across attn_tp_size=4
DSA token-shard: skipping the indexer top-k all-gather; each rank keeps the rows it scored
```

replay 用真实 batch，attention-DP MAX_LEN 会把每个 rank pad 到全局最宽值，
`num_rows`（bucket 宽度）大于 `plan.num_tokens_pad`（真实 token 的对齐宽度）：

```text
DSA token-shard is off for batches padded past the plan (512 rows for 487 tokens): attention-DP MAX_LEN padding
DSA indexer query sharding is off for this forward: num_tokens=512 is outside [487, 488]
```

同一份日志里还有 `128 rows for 6 tokens`、`num_tokens=128 is outside [6, 8]`
（小 batch / 短请求被 MAX_LEN padding 放大时同样触发）。

### 2.3 错位如何变成错误答案

- capture 时 `resolve()` 看到 plan 有效 → `local=True` → **跳过 top-k
  all-gather**，返回"每 rank 只持有自己那几行"的 top-k。这个 Python 分支和
  它省掉的 collective 一起被录进图。
- replay 时图里跑的仍然是 local 行；而 attention 是 eager 断点，会重新调用
  `get_dsa_token_shard_plan(forward_batch)`。MAX_LEN padding 让它返回 `None`，
  于是 `forward_mla_attention_npu()` 按**全宽 top-k** 解释（该分支没有宽度
  校验），每行读到的是别的 rank 的 top-k / 错误的 KV 位置。
- 越靠后的 token 越容易错位，所以模型表现得像"只看到前半段 prompt"。

## 3. 定位过程与证据链

1. **从失败样本反推**：29/55 的错题里直接出现"cut off / garbled / share the
   question"，排除"数值精度/采样"这类解释。
2. **日志对照**：开图运行的 capture 侧是 `DSA token-shard is ON` /
   `indexer query sharding is active`；replay 侧出现 32 次 token-shard 拒绝
   （16 rank × 2 种形状）与 36 次 indexer 拒绝；**关图运行的同类日志为 0 次**
   （`srv_off.log`），说明拒绝只发生在图路径。
3. **代码闭环**：`resolve()` 的 local 分支跳过 all-gather；attention 的
   `plan is None` 分支不做宽度校验——两者对同一张 top-k 的行数理解不同。
4. **受控 A/B**：同一批 28 题、concurrency 8、greedy：
   - 原逻辑：2/28，含 3 道明确"问题没传进来"；
   - 修复（capture 前生效）：16/28，12 道错全部是 max_tokens 截断，
     tail 全是对题目的正常推理，无 corrupt。
5. **全量验证**：198 题官方配置 178/198 = 89.9%。

> 一个必须记住的验证细节：**布局是在 capture 时录进图的**。运行期的文件
> 开关无法改变已经录好的图；只看 replay 侧日志出现 `is off for this
> forward` 不代表 capture 也是 off——replay 侧 off、capture 侧 ON 恰恰是
> 本 bug 的表现。A/B 必须在 capture 之前就让修复生效（改代码后重启）。

## 4. 修复方案

### 4.1 代码

`python/sglang/srt/layers/attention/dsa/dsa_token_shard.py`

```python
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)

def _build_dsa_token_shard_plan(forward_batch) -> Optional[DsaTokenShardPlan]:
    if is_in_prefill_graph_scope():
        # Capture records the dummy full bucket; replay can refuse this plan
        # after MAX_LEN padding. Both sides must use the captured layout.
        print_info_once(
            "DSA token-shard is off: prefill graph captures one layout"
        )
        return None
```

`python/sglang/srt/layers/attention/dsa/dsa_npu_indexer.py`

```python
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)

def _get_indexer_query_shard(forward_batch, num_tokens):
    if is_in_prefill_graph_scope():
        # Same contract as the token shard: the captured indexer must use the
        # layout the eager attention plans at replay.
        print_info_once(
            "DSA indexer query sharding is off: prefill graph captures one layout"
        )
        return None
```

### 4.2 为什么这样修

- `is_in_prefill_graph_scope()` 在 capture（`PrefillCudaGraphRunner._run_forward`
  → `_prefill_forward_context`）和 replay（`_execute_body_capture` →
  `_prefill_forward_context`）都为 True，两侧判定必然一致；
- eager prefill（不开图）不在 scope 内，仍保留 query-shard 优化；
- decode 不受影响（规划器本身就只对 EXTEND/MIXED 生效）；
- 修复必须在 capture 前生效：改代码后重启，或在启动脚本里固定。

### 4.3 性能影响

一次 DeepEP prefill 性能分析中，`LightningIndexer` 耗时占 **0.058%**，
`SparseFlashAttention` 占 1.9%，`allgatherAicpuKernel` 占 10%，
`CamMoeDispatchNormal` 占 7%。禁用 query 分片也会改变 top-k 的 all-gather 通信量。
单次算子占比无法量化整机代价，还需在相同后端、输入长度和并发下对照修复前后的吞吐与首 token 延迟。

## 5. 验证结果

| 条件 | capture 布局 | max_tokens | 准确率 | 错题性质 |
|---|---|---|---|---|
| 开图 + 原逻辑 | sharded | 4096 | **2/28 = 0.071** | 3 道明确"问题没传进来"，14 道无 ANSWER |
| 开图 + 修复（capture 前生效） | unsharded | 4096 | **16/28 = 0.571** | 12 错全部是无 ANSWER（推理超长被截断），无 corrupt |
| 开图 + 修复，官方配置 | unsharded | 131072 | **178/198 = 89.9%** | 基线 0.912；1 道采样退化，其余为正常推理错误 |

- 官方配置：GPQA Diamond 198 题，temperature 1.0、top_p 0.95、
  max_tokens 131072、batch 32；耗时 1h40m。
- 输出目录（容器内）：`/tmp/outputs/20261201_170452/`，日志 `/tmp/eval_full.log`。
- 唯一一道内容异常的响应（idx 96，16k token 退化输出）与数据集中任何一道题
  都不匹配，判为 temperature 1.0 下的采样退化，不是 prompt 串题。
- 辅助探针：16 并发、长度 35~843 token、回显唯一验证词，修复后 **16/16**，
  且 16 个 rank 都有图 replay 指纹，确认走的是图而不是回退 eager。

## 6. 排除项

- **Indexer 页表（block_table）不是原因**：cuda-graph metadata 的
  `block_tables` 是 `graph_metadata["block_tables"]` 的静态切片
  （`ascend_backend.py:1172`），replay 在 `_apply_cuda_graph_metadata` 里
  `.copy_()` 原地刷新，地址稳定且数据是实时的。
- **不是 padding 本身**：padding 只在它让两个规划器在 capture/replay 之间
  产生分歧时才致错。

## 7. 另一个独立问题：DeepEP 路径的 LOW_LATENCY 截断

`--moe-a2a-backend deepep --deepep-mode auto` 时，capture 期间
`set_is_extend_in_batch(False)` 会让 `deepep._get_impl()` 把 `auto` 解析成
LOW_LATENCY（decode 路径），配合
`SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32` 截断长 prompt。该问题在
**单请求**即可复现（>32 token 即丢尾巴），与本文的并发/MAX_LEN 触发条件不同。

- `ascend_ops.py:258` 已有兜底：
  `is_prefill = get_is_extend_in_batch() or is_in_prefill_graph_scope()`；
- `deepep.py::_get_impl()` 没有 scope 项；
- 修复同样是在 `_get_impl()` 加 `is_in_prefill_graph_scope()`（一行），
  保持 capture/replay 与 eager prefill 都走 NORMAL。本次未合入该改动。

## 8. 后续建议

1. 把本修复合入分支后，补一个 CI 回归用例：开 prefill graph + 混合长度并发
   （保证触发 MAX_LEN padding）+ 精度断言，避免同类布局漂移再次引入。
2. 长期可以保留 query-shard 优化：让规划器基于 **padding 后的宽度**做决策
   （capture 的 bucket 与 replay 的 MAX_LEN 都是已知量），而不是基于实时
   token 数；在做到之前，scope 内禁用是成本最低的正确解。
3. DSV4 等同样使用这两个规划器的模型需要跑一遍带 prefill graph 的 CI，
   确认禁用 shard 后精度与性能都符合预期。
