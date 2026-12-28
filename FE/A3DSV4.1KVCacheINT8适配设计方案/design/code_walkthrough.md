# A3 DeepSeek-V4.1 C8 代码走读：跟着位置 129，从写入 608 B 到读出注意力

[特性总览](../README.md) · [框架 PR #61166](https://github.com/sgl-project/sglang/pull/61166/files) · [Kernel PR #1295](https://github.com/sgl-project/sgl-kernel-npu/pull/1295/files) · [复测步骤](../validation/reproduction.md) · [实测结果](../validation/results.md)

如果你刚打开 `ascend_dsv4_backend.py`，**先跳到[第 2587 行](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2587-L2595)，不要从文件第一行往下读。** 这里有一句很普通的 `attn_out, _ = self._a3_attention_ops.attention(...)`。把鼠标停在这行，带着三个问题往回找：

1. `ori_kv` 和 `cmp_kv` 是谁写的？为什么形状最后一维是 **608**，查询却还是 **512**？
2. `cmp_sparse_indices` 存的是哪一行的**编号**，还是那一行的**内容**？为什么有时它是 `64`，但真正要读显存里的第 `192` 行？
3. 这里没写 `int8`，也没看到窗口和压缩结果相加。到底从哪选中了 INT8，谁做了合并？

下面用同一个请求回答这三件事。第一次只关心主 KV，可以跳过第 6 节的索引实现；评审 Kernel PR 则从第 9 节的接口表反查调用方。

## 0. 先对齐版本和阅读路线

**读 PR 时先分清「本次修改」和「沿途会经过的旧代码」。** `models/deepseek_v4.py`、`layers/attention/dsv4/dsv41_sparse.py` 以及共享池里的来源层映射是已有逻辑，用来回答「谁在调用」。这次框架改的是配置、布局、计价、池和 NPU 后端；新文件 `dsv41_int8_indexer.py` 专门处理 INT8 检索。先把下面这张调用顺序表留在旁边：

```text
启动时一次   两个 dtype → 行布局 → 规划器算容量 → 池分配 → 后端选择读算子和索引器
每批请求     位置 + 完整槽 → 窗口槽、压缩槽、各自页表、真实长度、注意力调度表
每个主层     模型先把窗口 KV 送到 store_cache
             ├─ 是压缩来源？生成压缩主 KV，再从旋转前的副本生成索引 K
             ├─ 有索引器？用当前层的索引 Q 检索，发布本组可读取的逻辑编号
             └─ 后端 forward → _forward_low_ratio_attention → 本层注意力输出
```

这是数据依赖顺序，不表示每层都跑完所有步骤。`self` 指当前对象：在后端方法中是后端，在池方法中是池。`fm` 存本轮的元数据，`pool` 持有跨轮保留的张量。遇到 `a, _ = f()`，先追第一个返回值；`_` 表示这里不使用另一项。

源码链接固定在下表的提交。SGLang 决定写入时机、地址和缓存格式，Kernel 负责把这批张量交给设备实现。

| 打开哪份代码 | 先看什么 | 不要混淆 |
| --- | --- | --- |
| [SGLang `5c97b17289`](https://github.com/kyrotiko/sglang/tree/5c97b17289492d6399c139d84111cc12bebe293e) | [布局](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py#L31-L51) → [写入](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L1060-L1110) → [选位置](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/dsv41_int8_indexer.py#L51-L113) → [读取](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2552-L2607) | 以 `e45c438358` 为基线。先看功能提交 `479f8d3466`，再看 `5c97b17289` 的布局和算子选路调整。 |
| [sgl-kernel-npu `5edfbd108d`](https://github.com/kyrotiko/sgl-kernel-npu/commit/5edfbd108d2d46b0b69e10289bc38b2d89e5280e) | [硬件选择](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/python/sgl_kernel_npu/sgl_kernel_npu/operators/utils/a3_int8.py#L10-L34) → [写算子](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/python/sgl_kernel_npu/sgl_kernel_npu/operators/mem_cache/kv_compress_epilog.py#L53-L69) → [读算子](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/python/sgl_kernel_npu/sgl_kernel_npu/operators/attention/mixed_quant_sparse_flash_mla.py#L90-L100) → [打包清单](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/third_party/profiles/cann-9.2.0/ops_transformer_dsv4.json#L44-L66) | 这是框架要配套使用的 wheel（可安装的 Python 算子包）。不是要求手改机器上的 CANN，也不是在 SGLang 里手写一套注意力。 |

示例使用 `DeepSeek-V4.1-Flash-1017-w4a8`、A3、CANN 9.2.0 和单机混合部署。层号、窗口和候选参数来自这份模型配置。12 月 24 日实测早于本页的框架快照，12 月 28 日的 PD 和候选参数校验又晚于本快照，详见[版本记录](../validation/results.md#versions)。

| 想解决的问题 | 建议直接读 |
| --- | --- |
| 以前看过旧版，这次改在哪里？ | [新旧对照](#changes) → [主 KV 写入](#writer) → [融合读取](#reader) |
| 想从头理解框架 | [概念与参数](#flags) → [创建池](#pools) → [算地址](#address) → [跟模型走](#model) |
| 重点看 Indexer K | [层之间如何共享](#ownership) → [两级选位置](#indexer) → [回放为什么不能提前算](#replay) |
| 要 review 两个 PR | [跨仓接口](#kernel) → [预算](#memory) → [按症状找测试](#tests) |

正文标「摘录」的是固定提交中的代码片段，去掉了外围缩进；「简化」省略无关分支，不能替换生产代码。标「CPU 实验」的代码框均可单独运行，实验 B、D 需要 PyTorch，其余只需 Python。它们解释约定，不模拟 NPU 的全部数值细节。

<a id="changes"></a>
## 1. 如果你记得 528 B，先把这几处换过来

最容易看错的是：**这次不是把旧代码里的 `528` 改成 `608`。** 读写双方换了一套约定。老代码把整条向量量化后存入另一种算子能读的格式；现在的格式专门和一次能读两种历史的算子配对。

| 看代码时找什么 | 首版 528 B，仅作对照 | 当前两个 PR |
| --- | --- | --- |
| 主 KV 写入 | 框架把 512 个值分 4 组量化、拼接 scale，再按槽写 | `kv_compress_epilog` 接收整行 BF16 和槽号，一次调用完成量化、打包、分散写入 |
| 主 KV 内容 | 512 个 INT8 + 4 个 FP32 scale | 保留 64 个 BF16 位置分量，只量化另外 448 个分量，7 个 BF16 scale，外加对齐 |
| 有压缩历史的层 | 两次读取，Python/PyTorch 按两边统计量合并 | 一次 `mixed_quant_sparse_flash_mla` 同时处理窗口、压缩内容和 sink |
| 注意力调度表 | 旧读法不需要这套融合调度表 | `mixed_quant_sparse_flash_mla_metadata` 与读取成对，捕图后原地刷新 |
| 索引 K | 纯主 KV 版本仍为 BF16 | 额外开关独立选择 BF16 或 INT8；INT8 还有自己的 Q 量化、候选和重排 |

看到 `dynamic_quant` 时，先确认输入来自哪条路径。`A3Int8Indexer.quantize()` 量化索引 Q/K，608 B 主 KV 则由 `kv_compress_epilog` 写入。旧版的两次读取和 P0 合并实验见[方案取舍](../analysis/gap_analysis.md#history)。

<a id="flags"></a>
## 2. 两个 `int8` 各管什么

### 2.1 先用一个请求认识三种数据

用户输入「我的城市是杭州。我的城市是……」。模型预测后一个词时要查前文。一个 **token** 是分词器切出来的单位，未必等于一个字。每层会把每个位置算出的一串数字保存起来，后续位置不必从头计算全部历史。这些按层保留的数据叫 **KV Cache**。

- **Q（查询）**：当前位置想找什么。**K（键）**：拿来和 Q 算相关性。**V（值）**：相关性变成权重后，按权重取回的内容。这条路径使用一个共享的 512 维表示，不是两份各 512 维的 K、V。不同的查询头可以用不同的权重读取同一份历史。
- **窗口 `swa` / `ori`**：每层都看最近最多 128 个位置，包含当前位置。SWA 是滑动窗口注意力。`ori_kv` 是窗口数据，不是「压缩之前的所有历史」。
- **压缩主 KV `cmp`**：另一条路径从模型输入生成的历史表示。C1 每个位置一行；C2 每两个位置完成一行。C1 即使没减少行数，也不是拿窗口内容复制一份。
- **索引 K `index_k`**：给压缩主 KV 做检索用的 128 维小向量。它相当于目录，索引器返回的是「去读哪些编号」，不是输出向量。窗口不用靠这份目录选择位置。

下文的 `ratio` 指 `compress_ratio`。`0` 只看窗口，`1` 看窗口和 C1，`2` 看窗口和 C2。**C2 减少行数，C8 减少一行占用的字节数**，两者可以叠加。`W4A8` 是已有权重和激活的量化方案，打开 `C8` 不会改权重文件，也不要求把主注意力 Q 转成 INT8。

### 2.2 四种组合：先看你实际传了什么

| 命令行中额外指定的参数 | 窗口和压缩主 KV | 索引 K | DSpark 草稿 KV |
| --- | --- | --- | --- |
| 都不传 | BF16，1,024 B | BF16，256 B | BF16 |
| `--kv-cache-dtype int8` | **608 B** | BF16，256 B | BF16 |
| `--indexer-kv-cache-dtype int8` | BF16，1,024 B | **130 B** | BF16 |
| 两个都传 | **608 B** | **130 B** | BF16 |

表中是框架默认值。[手测脚本](../../../scripts/DeepSeek-V4.1-Flash-1017-w4a8/serve/mix/serve_c8.sh)默认开启两项 INT8，四种启动方式见[复测步骤](../validation/reproduction.md)。

**另一个容易混淆的默认值**：部分 DSA（另一条稀疏注意力路径）在主 KV 为 INT8、索引参数未指定时，会在[自己的 MLA 池](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/memory_pool_npu.py#L990-L1005)里选择 INT8 索引。V4.1 不使用那个池。不要把 DSA 的默认联动照搬到这张表，也不要把脚本变量 `INDEX_K=bfloat16` 当成支持 `--indexer-kv-cache-dtype bfloat16` 的证据。

### 2.3 从字符串到后端对象：每一层只回答一个问题

1. **入口能收到什么？** [fields/model.py](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/arg_groups/fields/model.py#L278-L337) 里两个参数原本就有；本次修改帮助信息。命令行读到的是字符串 `"int8"`，还没有分配显存。
2. **模型默认值会不会覆盖用户输入？** [overrides.py](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/arg_groups/overrides.py#L1239-L1258) 先判断架构名；对不属于这个架构的模型返回 `{}`，表示本规则不覆盖任何字段。这里架构名相同不能区分 V4 和 V4.1。
3. **这个模型能否使用此格式？** [主 KV 校验](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/arg_groups/kv_cache_hook.py#L197-L240) 检查 NPU、BF16 计算类型和模型。V4.1 用 `DeepseekV41Config.model_type` 判断；DSA 特有的旋转宽度和融合写入条件只对 DSA 检查。[索引参数校验](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/arg_groups/kv_cache_hook.py#L466-L500) 独立执行。能通过通用校验，不代表每种硬件上都有对应算子。
4. **实际类型和存储格式是什么？** [kv_cache_dtype.py](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/mem_cache/kv_cache_dtype.py#L173-L181) 把主 KV 名字变成 `torch.int8`。接下来还要配上行布局、页长和对应算子；单改张量类型不能让读端知道 scale 在哪里。

摘录，`_deepseek_v4_kv_cache_dtype`：

```python
kv_cache_dtype = view.kv_cache_dtype
if view.device == "npu":
    kv_cache_dtype = "int8" if kv_cache_dtype == "int8" else "bfloat16"
elif kv_cache_dtype == "auto":
    kv_cache_dtype = "fp8_e4m3"
```

把中间这行念成「如果用户明确要 INT8，就保留；否则 NPU 走 BF16」。它解决的是**默认值**，不负责判断「某型号能不能读」。所以不要把 `or view.kv_cache_dtype == "int8"` 塞进上面的模型名判断，也不要从这几行推断所有 NPU、所有 V4 都支持 INT8。

<a id="pools"></a>
## 3. 从类型到显存：谁定义一行，谁决定有几行

磁盘上的代码里有多个名字带 `pool` 的类。把它们想成三个问题就容易读了：**格式说明书**给出一个格子多宽，**规划器**算能放多少格子，**内存池**真的申请空间并保管它。

| 源码位置 | 读到这里要记住的返回值或动作 |
| --- | --- |
| [主 KV 布局选择](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py#L208-L223) | 对 A3，`torch.bfloat16 → V41_BF16`、`torch.int8 → V41_C8`；窗口、C1、C2 都遵循这个选择。A5 的窗口和压缩行是另一套格式。 |
| [主 KV 的 `kv_info`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py#L115-L140) | C8 要求 `(448, 64)`。`448 / 64 = 7` 组，原始宽度 `448 × 1 + (64 + 7) × 2 = 590 B`，按 32 B 向上对齐得到 `608 B`。 |
| [索引布局 `for_v41` 和 `row_info`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py#L173-L205) | A3 不传索引参数选 BF16，显式 `int8` 才选 INT8。`row_info(128)` 返回 K 元素数、scale 元素数以及各自 dtype。 |
| [规划器入口](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/model_executor/pool_configurator.py#L2319-L2325) → [NPU 规划器](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_pool_configurator.py#L18-L73) | 先按布局换算行成本和草稿成本，再交给通用规划逻辑。具体数字见[第 10 节](#memory)。 |
| [装配 NPU 池](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/mem_cache/kv_cache_configurator.py#L2505-L2519) → [NPU 总池](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L460-L505) | `kv_layout_kwargs` 是传给池构造函数的一组命名参数。主模型传索引精度，草稿只传 `npu_window_generation="v4"`，两条路径互斥。 |
| [申请主 KV](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L82-L120) / [申请索引 K 和 scale](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L268-L303) | 最终看到真的 `torch.zeros(...)`。这里的形状和 dtype 比单看参数值更有说服力。 |

### 3.1 如何读 `shape` 和 `dtype`

张量就是有形状的多维数组。`shape` 说明每一维有几个元素，`dtype` 说明每个元素占几个字节。BF16、FP16 都是 2 字节，FP32 是 4 字节，INT8、UINT8 都是 1 字节。`P` 表示该池的物理页数，`S` 是每页槽数，`T` 是这轮查询总行数。下表只看**一层的一份缓冲区**，各池的 `P` 不一定相同。

| 张量 | 本例形状 | 最后一维的含义 |
| --- | --- | --- |
| 主注意力 Q | `[T, 64, 512]` BF16 | 每个查询头的 512 个数。此处 64 是头数，不是量化组长 |
| 写入前的主 KV | `[行数, 512]` BF16 | 512 个数；C2 的写入行数不一定等于 `T` |
| C8 窗口或 C1 | `[P, 128, 1, 608]` INT8 | 每行 608 字节，`1` 表示共享 KV 头 |
| C8 的 C2 | `[P, 64, 1, 608]` INT8 | 一页容纳 64 个完整对，行格式与窗口相同 |
| INT8 索引 K | `[P, S, 1, 128]` INT8 | 一行 128 个量化值 |
| 索引 K 的 scale | `[P, S, 1, 1]` FP16 | 同一个槽另存 1 个反量化系数，不在 128 个整数末尾拼接 |
| 索引 Q / Q 的 scale | `[T, 32, 128]` INT8 / `[T, 32]` FP16 | 每行每个索引头一把刻度尺，临时使用，不存成历史 K |

`[P,S,1,D]` 在池代码中称为 `PA_ND`，调用此处 CANN 接口时传 `layout_kv="PA_BBND"`（索引是 `layout_k`）。这是两层接口对分页张量的命名；没有再申请一份同样大的缓存。`TND` 表示把不同请求的新查询拼在第一维，其余两维是头数和每头宽度。

### 3.2 三处看起来反直觉的代码

- [`_uses_pa_nd`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L136-L164) 决定申请和导出的页形状。V4.1 子类始终返回 `True`，让 BF16 和 INT8 都使用 `[页, 槽, 1, 行宽]`。旧 V4 的基类仍按存储类型选择布局。
- [共享工厂传 `force_fp4=True`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L1846-L1860)：为什么还能拿到 INT8？沿调用跟到 [NPU 的 `_make_indexer_pool`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L658-L679)。这个历史形参在此处进入 V4.1 专用池，真正的格式来自 `layout=self.v41_indexer_layout`；再看[构造函数](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L373-L392)，只有实际布局为 FP4 才把 `use_fp4_indexer` 设为真。
- [后端构造](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L3370-L3397)中，窗口池布局决定 `self._a3_attention_ops` 里的调度和计算函数。索引布局单独决定是否创建 `self._int8_indexer`，因此主 KV 为 BF16 时也能做 INT8 检索。

<a id="address"></a>
## 4. 同一个位置，为什么一会儿是 129，一会儿是 385、641、192、64？

### 4.1 先把本轮的四个查询排出来

请求 A 已经有位置 `0…127`，本轮新加 `128、129、130`；请求 B 刚进来，只有位置 `0`。位置从零开始。下面是普通前向的教学页表，不是机器固定分配的地址。

```text
positions               = [128, 129, 130, 0]   # 4 行查询，行号 0、1、2、3
actual_seq_lengths_q_pa = [0, 3, 4]            # A 占 [0,3)，B 占 [3,4)
seq_lens                = [131, 1]             # 每个请求截至本轮结束的总长度
block_tables            = [[1, 3], [2, 0]]     # 完整逻辑页 -> 物理页
swa_page_table          = [[2, 5], [4, 0]]     # 窗口另有页表；B 的第 2 项是占位
```

**页表**像一本书的存放清单：第 2 页内容不必放在第 2 格书架。页表查到物理页之后，`槽号 = 物理页号 × 每页行数 + 页内偏移`。槽号只在指定的池内有意义。这里完整页长 128，A 的第二个逻辑页映射到完整物理页 3、窗口物理页 5。

| 批内行号 | 请求内位置 | 完整槽 `out_cache_loc` | 窗口槽 `swa_loc` | 本行可见的窗口 | 可见 C2 行数 | 是否产生新 C2 行 |
| ---: | ---: | ---: | ---: | --- | ---: | --- |
| 0 | A:128 | 384 | 640 | 1…128 | 64 | 否，前半个对 |
| **1** | **A:129** | **385** | **641** | **2…129** | **65** | **是，写入物理槽 192** |
| 2 | A:130 | 386 | 642 | 3…130 | 65 | 否，等待 131 |
| 3 | B:0 | 256 | 512 | 0 | 0 | 否，这是另一个请求 |

追踪加粗这行：

1. 请求内位置 **129** 是第 130 个 token。`divmod(129, 128) = (1, 1)`：逻辑页 1，偏移 1。
2. 完整槽 **385** = `3 × 128 + 1`。窗口槽 **641** = `5 × 128 + 1`。窗口写入要用后者，不能直接把 `out_cache_loc` 拿来用。
3. 位置 128、129 组成第 65 对，因此 **C2 逻辑编号是 64**。它用起点 `128` 做压缩侧位置编码，不能拿物理槽号做旋转。
4. C2 页长 64。查完整页表的逻辑页 `64 // 64 = 1` 得到物理页 3，所以 C2 物理槽是 **192** = `3 × 64 + 0`，也等于 `385 // 2`。
5. 若索引器返回了 `64`，Attention 按 C2 页表找到 `192`。如果你把 `192` 塞进 `cmp_sparse_indices`，算子会把它当成逻辑编号再查一遍。对这行而言甚至根本没有 193 条可读的 C2 历史。

### 4.2 为什么 `out_loc // 2` 不能单独使用

读 [`_dsv41_ratio_row_values`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2755-L2785)，再读[配对结果如何压紧](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2827-L2858)和[预留输出行数](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2879-L2905)。只看本例，排除额外回放筛选后，简化成：

```python
writable = out_loc >= page_size
keep = (positions % 2 == 1) & writable
pair_start = (positions // 2) * 2
physical_slot = out_loc // 2
```

`&` 对每一行分别做逻辑与。完整池第 0 页是保留页，不能发布成真实压缩记录。`384 // 2` 和 `385 // 2` 都等于 192，但只有位置 129 可以写这一对。跨请求也不能把 A 的 130 和 B 的 0 凑成一对。

C1 不改变行顺序。C2 把完成配对的行按原顺序挪到前面，剩下部分填 `-1`。本例容量 `min(4, 4 // 2 + 2) = 4`，所以 `c2_loc = [192, -1, -1, -1]`。**批内查询行 1 对应压缩写入行 0**。这就是为什么按查询行号给压缩输出下标会出错。还没完成的半对由压缩器的请求状态保存，不写一条假的主 KV。

### 4.3 索引页为什么还要展开一次

[构造压缩页表和索引页表](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2900-L2924)时，压缩主 KV 可以沿用完整页号，但索引池用[自身的页长](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L557-L569)。以索引页长 `S=64` 为例，看 [`expand_index_page_table`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/layers/attention/dsv4/metadata.py#L428-L462)：

- C2：每个完整页对应 `128 / 2 = 64` 行索引 K，正好是一张索引页。完整表 `[1,3]` 不变。
- C1：每个完整页对应 128 行索引 K，要拆成两张索引页。`[1,3] → [2,3,6,7]`。逻辑位置 129 查第 `129 // 64 = 2` 项，得到物理索引页 6，槽号 `6 × 64 + 1 = 385`，仍与 C1 主 KV 的扁平槽号一致。

这解释了一个看似矛盾的现象：**同一条压缩记录的索引 K 和主 KV 可以共享写入槽号，但读取时不一定能共享页表。** 它们也不共享显存；即使都是第 385 行，存的内容和字节数都不同。

### CPU 实验 A：从查询位置到物理地址，再从逻辑候选读回来

```python
pages = [[1, 3], [2, 0]]
windows = [[2, 5], [4, 0]]
batch = [(0, 128), (0, 129), (0, 130), (1, 0)]

def slot(table, logical, size):
    page, offset = divmod(logical, size)
    return table[page] * size + offset

full = [slot(pages[b], p, 128) for b, p in batch]
swa = [slot(windows[b], p, 128) for b, p in batch]
closed = [loc // 2 for (_, p), loc in zip(batch, full) if p % 2 and loc >= 128]
capacity = min(len(batch), len(batch) // 2 + len(pages))
c2 = closed + [-1] * (capacity - len(closed))
assert (full[1], swa[1]) == (385, 641)
assert c2 == [192, -1, -1, -1]
assert slot(pages[0], 64, 64) == c2[0]
c1_index = [2 * p + i for p in pages[0] for i in (0, 1)]
assert slot(c1_index, 129, 64) == full[1]
print(full, swa, c2, c1_index)
```

试着把 A 的完整页号 `3` 改成 `7`。先别改断言：你能解释为什么 `385`、`192` 变了，而 `641` 和逻辑编号 `64` 都没变吗？

<a id="model"></a>
## 5. 沿模型走一层：窗口和压缩主 KV 在哪里写

<a id="ownership"></a>
### 5.1 先看层号，决定这一层做多少工作

`deepseek_v4.py` 是已有的模型调用点，不是这次新写的算子。先打开 [MQALayer 创建 compressor 和 indexer 的条件](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/models/deepseek_v4.py#L1585-L1601)，再打开 [DeepseekV41Indexer 的角色定义](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py#L236-L254)。不要把下面三件事等同起来：

| 问题 | 判断依据 | 本次 1017 模型 |
| --- | --- | --- |
| 这一层有没有自己的压缩主 KV 和索引 K？ | `kv_source_layer_ids`，索引器里对应 `owns_k` | 2、8、14、20 |
| 这一层要不要重新计算 Top-K？ | `index_source_layer_ids` 决定是否构造 indexer | 2、8、14、20、24、28、32、36 |
| 它是发候选块还是接收候选块？ | `candidate_source_layer_id` 和候选块配置 | 20 发布；24、28、32、36 各用自己的 Q 重排 |

例如第 2 层生成 C2 历史和索引，第 3 层仍写自己的窗口，但复用所在组的压缩内容和候选位置。第 20 层生成 C1 历史和候选块；第 24 层没有新的压缩主 KV，却会对同一份历史重新打分。看[共享层到实际池下标的映射](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L2045-L2072)：先找同一压缩比、不晚于当前层的最近来源，再取它在来源列表中的序号。`layer_id=24` 不意味着要从 C1 池取第 24 份缓存。

### 5.2 窗口：为什么存完后还要写 `kv = None`

顺着 [模型的 `_is_npu` 分支](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/models/deepseek_v4.py#L2561-L2600) 读：输入 `x` 经投影得到 Q 和 KV，各自做所需的归一化，再做 RoPE（用位置决定旋转角度，让向量携带位置信息）。此时 KV 仍有 512 个 BF16 分量。**RoPE 是数学运算，量化是存储编码，不是一回事。**

```python
attn_backend.store_cache(
    layer_id=self.layer_id,
    swa_k=kv_for_cache,
    forward_batch=forward_batch,
)
kv = None
```

`store_cache` 已经把内容写到池里。`kv = None` 只是让这个局部变量不再指向临时向量，不会清除池。继续看[准备 `attn_k` 的位置](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/models/deepseek_v4.py#L3045-L3052)和[传入 `save_kv_cache` 的位置](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/models/deepseek_v4.py#L3093-L3139)：这里不需要再存一遍，真正读取时从池里取数据。不要把占位用的 `q` 当成写入缓存的 K。

[后端 `store_cache`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L6012-L6026) 先用 [`get_swa_out_cache_loc`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L5972-L6010) 取本轮的窗口槽号，再调 [`set_swa_buffer`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L1013-L1025)。图回放可以直接用已刷新的 `swa_loc`；普通分页路径也可从完整槽映射到窗口槽。回到例子，目标是本层窗口池的槽 **641**。

### 5.3 压缩：为什么有 `latent = kv.clone()`

[模型调用 `forward_low_ratio_sources`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/models/deepseek_v4.py#L2686-L2699) → [后端按本层角色准备数据](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1395-L1440) → [`_low_ratio_compress`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1501-L1573)。它先对齐本轮有效查询行数，再决定是否要算压缩和索引。C1 做投影；C2 用投影、门控和请求状态把一对位置聚成一行。两者之后都会归一化。

下面是**简化**的数据流，不是把窗口向量压缩成 C2：

```text
本层输入 x → C1 投影或 C2 配对 → 归一化后的 512 维向量
                                   ├─ kv：对末 64 维做 RoPE → 压缩主 KV 写入器
                                   └─ latent = kv.clone()：保留旋转前内容
                                         → 索引投影 wk → 归一化 → 索引自己的 RoPE → 索引池
```

`apply_rotary_mul_inplace` 会直接改原张量。若改成 `latent = kv`，两个变量指向同一份数据，后面索引投影会收到已经做过主 KV 旋转的值。`clone()` 是在**分叉前留一份原值**，不是把两份主 KV 都长期存进缓存。

对比两处真实调用，最后一个位置参数是 [`from_indexer`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L1153-L1202)，不是量化开关：

```python
# _low_ratio_compress：主 KV 的 scale 由 epilog 生成并写入 608 B 行内。
self.token_to_kv_pool.set_compress_buffer(layer.layer_id, slot, kv, None, False)
# _dsv41_index_k_store：若选了 INT8 索引，scale 单独存；否则是 None。
pool.set_compress_buffer(layer.layer_id, cache_index, index_k, scale, True)
```

回到第 2 层的例子，窗口内容写窗口槽 641；配好的压缩内容写 C2 槽 192；新生成的索引 K 写**索引池**的槽 192。两个 `192` 是不同张量里的地址，互不覆盖。

<a id="writer"></a>
### 5.4 两个主池最终进入同一个写入器

读 [`_write_dsv41_packed_kv`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L1060-L1110)。它的 `cache` 参数是**这轮待写的浮点向量**，`buf` 才是**已经申请好的历史缓存**。先分清这两个名字，后面就容易了。

```python
cache_2d = cache.reshape(-1, cache_dim).to(torch.bfloat16).contiguous()
slot_mapping = loc.reshape(-1).contiguous()
```

- `cache_dim = 448 + 64 = 512`。`reshape(-1, 512)` 让 PyTorch 根据元素总数推算行数，`-1` 在这里不是无效槽。`.contiguous()` 确保给算子的输入连续，必要时会复制。
- 每行必须有一个目标槽，长度不对就报错。没有待写行直接返回。BF16 路径在前面就已经用 `_write_dsv41_rows` 写完了。

摘录，真正进入 A3 主 KV 量化的位置：

```python
quant_mode, quant_group_size = layout.quant
if layout is NPUDSV4KVLayout.V41_C8:
    kv_compress_epilog(
        buf,
        cache_2d,
        slot_mapping.masked_fill(slot_mapping <= 0, -1),
        quant_mode=quant_mode,
        quant_group_size=quant_group_size,
        impl=A3_INT8_IMPL,
    )
    return
```

`layout.quant` 从[布局定义](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py#L68-L97)取回 `("int8_bf16", 64)`。`masked_fill` 把填充槽 `0` 和已有的跳过槽统一成 `-1`。**SGLang 保留第 0 页，但 Kernel 的通用接口允许合法的槽 0**，只认 `-1` 为跳过；这里的适配不能省。真实正槽要唯一，不能让一批填充行争写同一个地址。

`return` 退出当前写入函数，不是退出整层计算。后面的 `kv_compress_epilog_v2` 是 A5 的另一套打包方式；去掉 `return` 会让同一批数据再按另一种格式写一次。写算子把结果原地放进 `buf`，所以调用方不需要 `buf = ...`。

### 5.5 把一行 608 字节拆给你看

输入顺序是 `NoPE[448] + RoPE[64]`。NoPE 是不做旋转的分量，RoPE 是做过位置旋转的分量。**写入显存时顺序变了，RoPE 在前面。** 区间 `[a,b)` 指从字节 `a` 到 `b-1`。

| 字节区间 | 字节数 | 实际解释 | 怎么算 |
| --- | ---: | --- | --- |
| `[0,128)` | 128 | 已旋转的 64 个 BF16 RoPE 值 | `64 × 2` |
| `[128,576)` | 448 | 448 个有符号 INT8 NoPE 码 | `448 × 1` |
| `[576,590)` | 14 | 每 64 个 NoPE 值共享一个 BF16 scale | `448 / 64 × 2` |
| `[590,608)` | 18 | 对齐补零，不是第 8 个 scale | 590 向上对齐到 32 的倍数 |

一个 scale 就像一把刻度尺。例如一组绝对值最大是 `31.75`，每格 `31.75 / 127 = 0.25`，`-3.5` 对应 `-14`。解码时 `-14 × 0.25 = -3.5`。一般会有舍入误差，尤其 scale 自身还要存成 BF16。对照[设备测试的字节核验](../validation/results.md#kernel)：非零组的参考码按 `round(127 × x / amax)` 算，恰好半格时取最近偶数；全零组的 scale 约定为 1。

**再看旧动画里的第 450 维（从 0 开始）。** 当前它是 RoPE 的第 `450−448=2` 个下标，直接读字节 `[4,6)` 的 BF16，根本不需要 scale。若换成第 130 维，则读整数码 `128+130=258`，再取第 `130//64=2` 组的 scale，即 `[580,582)`。先问「这是输入的哪一维」，不要直接按相同数字索引输出字节。

### CPU 实验 B：把一行写到 641，再取回第 130、450 维

这里用 CPU 手工拼一行，模拟**存储约定**。生产环境不会让 Python 逐行执行这些操作。

```python
import torch

x = torch.zeros(512, dtype=torch.bfloat16)
x[128], x[130], x[450] = 31.75, -3.5, 0.375
nope = x[:448].double().view(7, 64)
amax = nope.abs().amax(dim=1, keepdim=True)
scale = torch.where(amax == 0, 1.0, amax / 127)
codes = (nope / scale).round().clamp(-127, 127).to(torch.int8)

pool = torch.zeros((6, 128, 1, 608), dtype=torch.int8)
row = pool.view(-1, 608)[641]
row[:128] = x[448:].view(torch.int8)
row[128:576] = codes.flatten()
row[576:590] = scale.flatten().bfloat16().view(torch.int8)

raw = row.view(torch.uint8)
assert raw.data_ptr() == row.data_ptr() == pool[5, 1, 0].data_ptr()
assert (row[258].item(), raw[258].item()) == (-14, 242)
assert not raw[590:].any()
a = row[258].item() * raw[580:582].view(torch.bfloat16).item()
b = raw[4:6].view(torch.bfloat16).item()
assert (a, b) == (-3.5, 0.375)
print(row.numel(), a, b)  # 608 -3.5 0.375
```

`view(-1, 608)` 改变的是形状；`view(torch.uint8)` 改变的是解释字节的方式。`-14` 和 `242` 是同一字节的两种读法。`.to(torch.uint8)` 是数值类型转换，会另分配存储，即使某些转换后的字节碰巧一样，写那份副本也不会更新原来的池。看 [Kernel 的 `cache.view(torch.uint8)`](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/python/sgl_kernel_npu/sgl_kernel_npu/operators/mem_cache/kv_compress_epilog.py#L58-L69) 和[原地共享测试](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/tests/cpu/test_a3_int8.py#L55-L73)。

<a id="indexer"></a>
## 6. 索引 K：写的是目录，读出来的是编号

### 6.1 跟着第 2 层走：先存 K，再用 Q 选位置

打开 [`_low_ratio_index_topk`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1575-L1636)。这段代码只在当前层有索引器时运行。`fm = self.forward_metadata` 指向这轮前向共用的记录本，放长度、槽号、页表、候选和调度表；真正的历史向量放在 `pool` 中，不在 `fm` 里。

| 源码 | 输入 → 输出 | 为什么在这里做 |
| --- | --- | --- |
| [`if indexer.owns_k`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1595-L1603) | 本层是 K 的来源才写 K | 第 24 层只用自己的 Q 检索共享的 K，不能把第 20 层写好的 K 覆盖掉。空批次的 INT8 分支直接发布 `[0, topk]` 空结果。 |
| [`_dsv41_index_k_store`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1687-L1700) | 旋转前的 `latent` → `wk` 投影 → 归一化 → 索引自己的 RoPE → K | 主缓存和索引的投影不同，不能拿打包后的 608 B 前 128 字节当索引 K。那恰好是主 KV 的位置分量。 |
| [`quantize`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/dsv41_int8_indexer.py#L45-L49) → [`set_index_k_scale`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L396-L402) | 浮点 K → INT8 K 和 FP16 scale，按相同 `loc` 写两块缓冲区 | 开启索引量化才走这一步。BF16 索引的 `scale` 是 `None`，不会有独立刻度数据。 |
| [`_dsv41_rotated_index_q`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1719-L1747) | `q_lora` → 索引器的 `wq_b` 投影 → `[T,32,128]` → RoPE | 这里是索引 Q，不是 `[T,64,512]` 的主注意力 Q。它用每个查询自己的位置，不用配对起点。 |
| [`A3Int8Indexer.select`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/dsv41_int8_indexer.py#L51-L73) | 量化索引 Q，取历史 K 和各自 scale，算每个头的权重 | 组装调度和计算共同需要的参数，随后的分支选择普通检索或候选重排。 |

关键摘录，`A3Int8Indexer.select`：

```python
q, q_scale = self.quantize(query)
k = self.pool.get_index_k(layer.layer_id)
k_scale = self.pool.get_index_scale(layer.layer_id).squeeze(-1)
weights = (
    indexer.head_weights_raw(hidden_states).float() * indexer.head_weight_scale
)
inputs = (q, k, weights.half(), q_scale, k_scale, self.topk, 2)
schedule = (self.num_heads, 1, self.head_dim, self.topk, 2)
```

- `squeeze(-1)` 只去掉最后一个长度为 1 的维度：`[P,S,1,1] → [P,S,1]`，数据没变。`q_scale` 是 `[T,32]`，而不是所有头共用一个值。
- [`head_weights_raw`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py#L308-L320) 给每个查询的每个索引头一个权重。代码先转成 FP32 做缩放，再用 `.half()` 转成接口要的 FP16。这个权重不是反量化的 `scale`，也不是最后的注意力概率。
- `inputs` 是实际打分需要的张量与参数；`schedule` 是给调度算子看的形状参数。两处最后的 `2` 都是索引算子的 `quant_mode=2`，代表这里的 INT8 方案。**不是 C2**，第 20 层做 C1 也传 2。真正的压缩比在 [`_dsv41_a3_index_kwargs`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1865-L1878) 的 `cmp_ratio` 里。

索引 K 的写入还会经过 [`_write_dsv41_rows`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L123-L133)：把无效槽对应的值置零、负槽裁到 0，使用 `index_copy_` 写 K 或 scale。不要和第 5 节混淆：**主 KV 的 C8 写入已经交给 epilog，但索引 K 仍有自己的分散写入**。因此在 trace 里看到 `index_copy_`，不能单凭算子名断言主 KV 退回了 528 B 路径。

### 6.2 第 20 层和第 24 层为什么调用不同的算子

Top-K 就是挑出分数最高的 K 个位置，这里的 K 是数量 512，不是 K 向量。QLI 指量化 Lightning Indexer；QSLI 多了 Sparse，表示只在给出的候选块里重新打分。下面的「块」是每 8 条压缩记录组成的逻辑分组，和存储用的 64/128 行物理页不是同一个东西。

| 模型层示例 | [`select()` 的分支](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/dsv41_int8_indexer.py#L73-L113) | 算子返回什么 | 后面用在哪里 |
| --- | --- | --- | --- |
| 2、8、14：普通 C2 来源 | 无候选输入，也不发布候选 | QLI 返回 `(indices, values)` | 取 `indices` 供这一组注意力读取 |
| 20：C1 候选来源 | `is_candidate_source=True`，给调度和计算都传 `candidate_topk_blocks=2048`、`candidate_block_size=8` | QLI 返回 `(indices, values, blocks, lengths)` | 自己用 `indices`；另将 `result[2:]`，也就是后两项，交给后续层 |
| 24、28、32、36：C1 候选消费者 | `candidates is not None` | QSLI 根据当前层的 Q 重新选出 `(indices, values)` | 仅更新本层产生的 Top-K，不改写来源的两项候选信息 |

把第 20 层的两个输出分开画：

```text
第 20 层 QLI
  ├─ indices [T,1,512] ──→ 这一组要读的压缩记录编号
  └─ blocks  [T,1,2048] + lengths [T,1] ──→ fm.dsv41_candidate_blocks
                     │
                     └─ 第 24 层用新的索引 Q + 共享的 K，在这些块中重新选 512 个位置
```

`blocks` 里编号 `3` 对应压缩逻辑行 `24…31`，不是编号 `3` 那一行。`lengths` 表示这一行查询有多少个**有效候选块**，不是 512 个最终位置的个数。最多 `2048 × 8 = 16384` 条候选记录；对短历史，很多块是无效占位。

看[框架如何发布](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1604-L1618)和[取回时如何校验](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1880-L1894)。`select()` 返回 `topk, published`，由后端把候选放进 `fm`。消费者如果没有来源，或来源的查询行数与本层不同，会报错而不是使用上一批的结果。主 KV 和索引 K 的有效期跨多轮请求处理，**这组候选只对应当前批次的查询**。

### 6.3 为什么选完还要排序？会不会改变 Top-K？

[`_visible_topk`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/dsv41_int8_indexer.py#L20-L33) 做的是筛掉不可见位置、把有效位置按历史先后重新排好，不再做相关性打分。这里有两个约束：

1. 位置 `p` 的查询最多看见 `(p+1)//ratio` 行完整压缩历史。位置 128 能看到 C2 逻辑编号 `0…63`，位置 129 才能看到 `64`。即使同一批后面的查询已经把它写进去了，前面的查询也不能提前使用它，这叫**因果可见性**。
2. 读取器遇到 `-1` 就停止。如果直接排序，`-1` 会跑到最前面。先把无效值换成大数，排序后再变回 `-1`，就能把有效编号集中到前面。容量不超过 `2**24` 时先转 FP32 排序，以避开 A3 上 INT32 排序的 AiCPU 路径；更大容量保留 INT32，避免相邻大整数被舍入成同一个数。

### CPU 实验 C：只改查询位置，看同一份候选为什么产生两个结果

```python
raw = [64, 2, -1, 0, 65]

def visible_topk(p, ratio):
    visible = (p + 1) // ratio
    live = sorted(i for i in raw if 0 <= i < visible)
    return live + [-1] * (len(raw) - len(live))

assert visible_topk(128, 2) == [0, 2, -1, -1, -1]
assert visible_topk(129, 2) == [0, 2, 64, -1, -1]
assert visible_topk(130, 2) == [0, 2, 64, -1, -1]
assert visible_topk(0, 2) == [-1] * 5
# 两个相邻查询刚好跨过一组 8 行的边界，不能共用最后一行的块数。
assert [(n + 7) // 8 for n in (520, 521)] == [65, 66]
print(visible_topk(129, 2))
```

上面只用 5 个位置方便手算。真正的框架输出是 `[T,512]`，进入主注意力前才 `view` 成 `[T,1,512]`。这一步只处理 INT8 索引的输出，不能由此推断 BF16 索引也调用这个函数。

<a id="reader"></a>
## 7. 读回历史：一层为什么只调一次注意力

### 7.1 先找到真正执行的函数，而不是名字最像的函数

从 [模型传入 `compress_ratio`、`attn_sink` 和 `save_kv_cache`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/models/deepseek_v4.py#L3128-L3144) 到[后端 `forward`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L5724-L5768)。在 V4.1 主模型上，`_dsv4_has_low_ratio` 表示本后端要处理含 C1/C2 的模型层集合，**不表示当前层一定有压缩历史，也不表示开启 INT8**。所以即使当前层 `ratio=0`，也先进入 `_forward_low_ratio_attention`，并非直接走下面的 `_forward_swa`。

打开 [`_resolve_dsv41_a3_attention_ops`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2491-L2510)，先看初始化时的选择。

```python
if layout is not NPUDSV4KVLayout.V41_C8:
    return _dsv41_a3_ops()

encoding = dict(quant_mode=1, rope_head_dim=64, impl=A3_INT8_IMPL)
```

[BF16 算子组](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L206-L222)使用 `sparse_flash_mla`。C8 将 `encoding` 同时交给调度和计算函数，计算时额外指定 `topk_value_mode=1`。`functools.partial` 像预填表单，先填好几项固定参数。后续每批仍会传入自己的长度和页表，直接调用 `self._a3_attention_ops.metadata(...)` 与 `.attention(...)`。

> 文件很长，沿代码分支读比只看注释可靠。`forward` 附近能看到 `ds41.*_dsl` 的注释，但进函数后，A3 在 `if not is_npu_arch35()` 内算完就返回了。后面的显式 `win_indices`、`win_lengths` 和 DSL 调用属于另一条路径。`not arch35` 也不等于「一定是 A3」，显式 A3 实现还会在 Kernel 检查 SoC。

### 7.2 `metadata` 和 `**kwargs` 里到底装了什么

`metadata` 在这里是给设备的任务调度表，不是历史向量，不是页表，也不是 Top-K。先看[公共长度和掩码](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2524-L2539)。`**kwargs` 就是把字典按键名拆成一组具名参数；读代码时可以把它展开写在纸上。

回到 A 新增 3 个位置、B 新增 1 个位置的例子。对同一批，A3 主注意力的 `cu_seqlens_q=[0,3,4]`，`seqused_ori_kv=[131,1]`。窗口向左最多看 `127`，向右看 `0`，加上自己一共最多 `128`。三种层的差异如下：

| 当前层 | 调度项 | `has_cmp_kv` / `cmp_topk` | `cmp_ratio` / `cmp_mask_mode` | `seqused_cmp_kv` | `cmp_residual_kv` |
| --- | --- | --- | --- | --- | --- |
| 纯窗口 | `win_metadata` | `False / 0` | `1 / 0` | `None` | `None` |
| 窗口 + C1 | `c1a_metadata` | `True / 512` | `1 / 3` | `[131,1]` | `None` |
| 窗口 + C2 | `c2a_metadata` | `True / 512` | `2 / 3` | `[65,0]` | `[1,1]` |

两个容易错的地方：

- Python 的 `ratio or 1` 在 `ratio=0` 时给算子传 `1`，但没有压缩缓冲区和候选，`has_cmp_kv=False`。不能看见 `cmp_ratio=1` 就认定有 C1。
- `[65,0]` 是两条请求**本轮结束时**拥有的完整对数，`[1,1]` 表示两条请求各有一个未完成的位置。A 的第一行查询仍只能看 64 对。不能把请求总长度当成每个查询都能使用的上限。

### 7.3 真正消费那一行的地方

[后端读取器](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2563-L2607) 根据当前层选择调度项。如果有压缩分支，先往 `kwargs` 放 `cmp_kv`、`cmp_block_table`、`cmp_sparse_indices`，然后只调下面这一次。摘录：

```python
attn_out, _ = self._a3_attention_ops.attention(
    attention_q,
    ori_kv=pool.get_swa_buffer(layer.layer_id),
    ori_block_table=fm.swa_page_table.to(torch.int32),
    sinks=None if attn_sink is None else attn_sink.reshape(-1).float(),
    metadata=metadata,
    softmax_scale=layer.scaling,
    **kwargs,
)
```

把 A 的位置 129 代入：`attention_q[1]` 发出查询。窗口侧根据 `ori_block_table` 和长度看 `2…129`，其中位置 129 落到槽 641；压缩侧若选中逻辑编号 64，就按 `cmp_block_table` 找到本组第 192 槽。索引 K 和它的 scale **都不传入**这次调用。它们的工作已在选出编号时结束。

A3 目标模型不需要另给 `ori_sparse_indices` 列出 128 个窗口位置。窗口由长度和掩码决定，只有压缩侧显式给逻辑编号。`_` 表示调用方不取第二个结果；验证时可以请求 LSE，即归一化分母的自然对数。读完还要把非真实查询行清零，必要时补回原批次形状，再交给模型后续投影。这里「一次」只数每层的主注意力计算，不包括写入、索引、准备调度表和后续投影。

### 7.4 旧例子中的 7.5 到哪里去了

只看一个头的一个输出分量。注意力把 Q 和候选 K 的点积乘以缩放系数得到分数，再取指数并除以所有指数之和，这叫 **softmax**。为便于手算，直接给出取完指数、尚未归一化的权重：

| 来源 | 权重 | V 的这一维 | 贡献 |
| --- | ---: | ---: | ---: |
| 窗口甲 | 1 | 2 | 2 |
| 窗口乙 | 3 | 6 | 18 |
| 压缩候选 | 2 | 20 | 40 |
| sink | 2 | 0 | 0 |

`sink` 是只占权重、不贡献内容的虚拟项，可以理解为模型给「谁也不选」留的一票。正确结果仍是 `(2 + 18 + 40) / (1 + 3 + 2 + 2) = 7.5`。分别算出窗口的 `5`、压缩侧的 `20` 再平均会得到 `12.5`，因为丢掉了两边各自的权重总量和 sink。

旧实现需要在 Python 里恢复权重。现在传入两侧数据和同一份 sink，由**融合算子**在一次注意力中完成这个归一化。实际传的是 sink 的分数，这个例子应传 `ln(2)`，不是直接传 `2`。再看 [`_dsv41_attention_sinks`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2542-L2550)：有 sink 时，调用方将它整理为每头一个 FP32 值。缺省时只有 C8 适配函数补上缓存的全零分数，普通 A3 BF16 调用仍传 `None`。**零分数不是零权重**，`exp(0)=1`，不要把缺省零张量理解为移除了 sink。

<a id="replay"></a>
## 8. DSpark 和图回放：同一段代码如何服务下一批

### 8.1 草稿与验证不是同一个角色

DSpark 先让较小的草稿部分提议若干 token，再由主模型一批验证。这里的三个数字要分清：**3** 是模型的草稿阶段数，影响缓存层数；**5** 是本次设置的草稿块长；**6** 是本次静态验证每个请求的查询行数，包含额外的一个位置。不是每轮一定接受 6 个 token。

看 [`_dsv41_query_row_count` 和 `_dsv41_a3_kv_lengths`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2452-L2489)。有两种「长度」：

- `forward_batch.seq_lens` 在目标验证时可能只反映先前已提交的历史。
- `fm.actual_seq_lengths_kv` 已包含当前验证块。常规验证阶段用它，普通解码用 `forward_batch.seq_lens`。如果做交错上下文并行，优先使用 `fm.dsv41_cp_kv_lens` 中本 rank 的长度。下例使用单机非 CP 路径。

假设已提交 127 个位置，当前验证宽度为 6，验证块位置是 `127…132`。总长度要用 `133`，不是 `127`。C2 侧总长度 `133 // 2 = 66`，余数 `1`，但六个查询能看到的完整对数依次是 **64、64、65、65、66、66**。若误传 `127`，算子只知道 63 对；若让每行都看到 66 对，前几行就会偷看未来。前一个问题由总长度选择解决，后一个由因果掩码与可见性约束解决。

草稿自己并不读主模型的 608 B 行。看[草稿 dtype 回退](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/mem_cache/kv_cache_dtype.py#L221-L241)、[单独的 V4 窗口选择](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/mem_cache/kv_cache_configurator.py#L2509-L2514)和[草稿 `_forward_swa`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L5809-L5835)。本次配置显式传了 `--speculative-draft-kv-cache-dtype bf16`；这个 PR 没有修改 DSpark 的接受规则或 Engram 启动机制。

### 8.2 哪些东西先准备，哪些必须等源层算完

图捕获可以想成录下一串设备操作。回放时，设备可能仍按录制时记下的地址取数据。换一批请求时，要改的是那块内存里的内容，不是把 Python 变量重新指向一个新对象。

| 数据 | 什么时候得到 | 在代码里看什么 |
| --- | --- | --- |
| 窗口 / C1 / C2 注意力调度表 | 捕获前按真实算子输出探测大小，回放前随本轮长度更新 | [首次探测](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2982-L3006) → [刷新入口](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L5017-L5029) → [原地 `copy_`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2374-L2389)。这次 A3 实测为 1,024 个 INT32，代码没有硬编码这个长度。 |
| C1/C2 槽和索引页表 | 本轮位置、请求和物理页确定后 | [更新槽号和索引页表](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L3131-L3184)以及[验证行更新](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L3185-L3233)。换批次时位置、奇偶、有效行都会变。 |
| INT8 索引调度表 | 由 `select` 在执行路径中生成；捕图时这部分也录进图 | [QLI / QSLI 的调度和计算](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/dsv41_int8_indexer.py#L73-L106)。后续层的 `candidate_block_length` 依赖本轮来源层的设备输出，不能拿上一轮的数据提前生成。 |

这解释了一个常见疑问：[为什么 `_dsv41_index_kernel_metadata` 在 A3 返回 `{}`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1991-L2002)？它只表示**在这个提前准备的阶段**不生成索引调度表。真正的 INT8 调度调用在 `A3Int8Indexer.select()` 里。主注意力调度表则仍由 `_dsv41_attention_kernel_metadata` 维护，不能把两个方法的行为混为一谈。

### CPU 实验 D：模拟回放仍握着旧地址

```python
import torch

# 教学用两格表示 [完整对数, 未配对数]，不是真实 CANN 调度表的内部格式。
def pair_info(length):
    return torch.tensor(divmod(length, 2), dtype=torch.int32)

buf = pair_info(130)
captured = buf
new = pair_info(131)
buf = new
assert captured.tolist() == [65, 0]  # Python 换了变量，旧引用没变
address = captured.data_ptr()
captured.copy_(new)
assert captured.data_ptr() == address
assert captured.tolist() == [65, 1]
print(captured.tolist())
```

把 130 改成 131 是个很好的边界测试：C2 行数不变，只有余数变。只比较张量大小或只盯着 `65` 会漏掉这一类错误。

<a id="kernel"></a>
## 9. 跨到 Kernel PR：怎样从一个 Python 名字找到设备实现

### 9.1 不要把 `impl`、`quant_mode` 和 `compress_ratio` 混起来

- `impl` 是实现名。框架在[布局模块](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py#L16-L16)统一指定 `cann_ops_transformer_a3_int8`，Kernel 在 [utils/a3_int8.py](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/python/sgl_kernel_npu/sgl_kernel_npu/operators/utils/a3_int8.py#L10-L34) 识别并检查版本。它解决「找哪一家实现」的问题。
- `quant_mode` 只在**当前算子自己的接口**里解释。主 KV 写用字符串 `"int8_bf16"`，主注意力读用数字 `1`，索引器用 `2`。不能把这三个值统统改成 `int8` 或统统改成 `1`。
- `compress_ratio` 是模型层每多少个位置形成一条压缩记录。它不决定数据类型，也不决定选用哪个硬件库。

### 9.2 七个入口逐个对照

下面链接指向 Kernel 仓 `python/sgl_kernel_npu/sgl_kernel_npu/operators/` 下的函数。框架不直接导入 `_third_party`。`metadata` 后缀表示准备任务分工；不带后缀的接口才进行对应计算。

| 谁调用 | Kernel 公开入口 | 本次最需要检查的约定 |
| --- | --- | --- |
| [`_write_dsv41_packed_kv`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L1089-L1100) | [① `mem_cache.kv_compress_epilog`](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/python/sgl_kernel_npu/sgl_kernel_npu/operators/mem_cache/kv_compress_epilog.py#L125-L179) | A3 分支要求 `int8_bf16`、组长 64。写前把同一块有符号缓存按无符号字节查看，不分配第二份缓存。 |
| [`_dsv41_smla_schedule`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2512-L2522) | [② `attention.mixed_quant_sparse_flash_mla_metadata`](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/python/sgl_kernel_npu/sgl_kernel_npu/operators/attention/mixed_quant_sparse_flash_mla_metadata.py#L199-L208) | 公开签名 `(*, impl="auto", **kwargs)`。`*` 表示只能用具名参数；因此框架明确写 `num_heads_q=...`、`num_heads_kv=1`、`head_dim=...`。 |
| [一次主注意力](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2574-L2607) | [③ `attention.mixed_quant_sparse_flash_mla`](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/python/sgl_kernel_npu/sgl_kernel_npu/operators/attention/mixed_quant_sparse_flash_mla.py#L234-L258) | `q` 是 BF16，`ori_kv` 和可选的 `cmp_kv` 保持有符号 INT8。读和调度都用 `quant_mode=1`；只在计算时给页表、稀疏编号和 sink。 |
| [普通 / 候选来源](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/dsv41_int8_indexer.py#L92-L106) | [④ `indexer.quant_lightning_indexer_metadata`](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/python/sgl_kernel_npu/sgl_kernel_npu/operators/indexer/quant_lightning_indexer_metadata.py#L119-L126) | 传头数、维度、Top-K、模式、长度；若要生成候选块，其参数要和计算一致。 |
| 同上 | [⑤ `indexer.quant_lightning_indexer`](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/python/sgl_kernel_npu/sgl_kernel_npu/operators/indexer/quant_lightning_indexer.py#L103-L125) | 不请求候选返回两项；显式 A3 实现请求候选时返回四项。框架用 `result[2:]` 接出块号和有效块数。 |
| [候选消费者](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/dsv41_int8_indexer.py#L74-L91) | [⑥ `indexer.quant_sparse_lightning_indexer_metadata`](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/python/sgl_kernel_npu/sgl_kernel_npu/operators/indexer/quant_sparse_lightning_indexer.py#L69-L92) | 使用来源产生的 `candidate_block_length` 和块大小。这里不需要块编号本身。 |
| 同上 | [⑦ `indexer.quant_sparse_lightning_indexer`](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/python/sgl_kernel_npu/sgl_kernel_npu/operators/indexer/quant_sparse_lightning_indexer.py#L37-L66) | 真正重排时需要块编号 **和** 有效长度，还需要当前层自己的 Q、权重和索引页表。 |

以第 ③ 项为例，点进公开函数，结尾是 `get_impl_by_name(..., impl)(...)`。可以拆成两步理解：先[按注册名取函数](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/python/sgl_kernel_npu/sgl_kernel_npu/operators/utils/registry.py#L122-L139)，再执行。对应的 [A3 实现](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/python/sgl_kernel_npu/sgl_kernel_npu/operators/attention/mixed_quant_sparse_flash_mla.py#L90-L100) 对两块缓存分别检查 `dtype` 和四维形状，再取专用算子包。A2 和 A3 都可能属于 `arch22`，所以还有 [SoC 家族检查](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/python/sgl_kernel_npu/sgl_kernel_npu/operators/utils/generation.py#L46-L58)。本 PR 的显式实现要求 A3 和 CANN **9.2.0**；不能由此推断所有 9.2 镜像自带这七项能力。

`auto` 不是一个能猜出 608 B 记录语义的开关。A3 的新主 KV 读写需要显式实现。旧的[普通 QLI 路由](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/python/sgl_kernel_npu/sgl_kernel_npu/operators/indexer/indexer_utils.py#L9-L27)在 9.2.0 arch22 上改由同一个提供方承载，但默认用户仍拿两项返回值。这样避免同时注册两个同名 QLI，其他架构和版本仍走已有选择。

### 9.3 为什么有现成 CANN 算子，还要改 Kernel 仓

1. [构建清单 `additional_builds`](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/third_party/profiles/cann-9.2.0/ops_transformer_dsv4.json#L42-L67) 固定 `ops-transformer` 的 `38233565…` 版本和 7 个目标名。`--pkg` 列七项，`--torch_extension` 只列四个主模块：三个 metadata 由对应计算模块一起导出，并非漏编。`quant_lightning_indexer_v2` 是打包名，不代表 Python 公开入口必须叫 `_v2`。
2. [`resolve_plan`](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/python/sgl_kernel_npu/build_tools/third_party.py#L103-L126) 按架构展开构建任务，包括哪一个包提供 AiCPU（设备侧 CPU 执行的调度逻辑）。原来归旧包的普通 QLI 不能同时出现在新旧两份清单中。
3. [`_prepare_a3_int8`](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/third_party/ops_transformer/build.py#L322-L393) 只在专用构建副本上处理两处已验证的上游修复：读端为 9.2 编译器显式转换整数类型，写端从 `5294da10…` 取舍入修复的那个头文件。核验原文件和目标内容，避免上游变了仍悄悄套用旧补丁。另把 AiCPU 库和声明统一为 `libsgl_a3_int8_aicpu_kernels.so`。
4. [`stage_python`](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/third_party/ops_transformer/build.py#L163-L214) 处理导入、Torch 注册和 JIT（首次使用时编译）名称隔离；[已有的动态库隔离机制](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/third_party/opapi.py#L57-L97) 区分多个同名 `libcust_opapi.so`。不隔离的话，能 `import` 不代表最终一定加载正确实现。
5. [完整 wheel 验证](../validation/results.md#kernel)用公开接口跑设备，并在调度进程里检查对应扩展。原装包和新包的版本字符串可以相同，排查时应看 `sgl_kernel_npu.__file__`、构建清单和实际加载路径。

因此，**可以在本次的 CANN 9.2.0 环境使用，不等于只传一个启动参数就能让原装包获得这些算子**。需要配套构建，且框架和 wheel 对布局、名称和签名要一致。这里的链接只指两份 PR 中可见的代码；两项修复的实机文件摘要在验证报告中。

<a id="memory"></a>
## 10. 从一行 608 B 算到整个池，为什么不是省一半

### 10.1 先算一页，再算谁拥有这页

一条 BF16 主 KV 为 `512 × 2 = 1024 B`。一条 C8 为 `608 B`，少 `416 B`，即 **40.625%**。128 行的窗口页占 `128 × 608 = 77,824 B`；64 行的 C2 页占 `38,912 B`。页占用由 [`page_bytes`](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py#L158-L161) 按元素数和 `dtype.itemsize` 计算；不能看 `shape[-1]` 就一律当字节。索引 K 的 `130 B` 则是两块缓冲区相加，`128 × 1 + 1 × 2`。

再看[通用规划器收集来源层](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/model_executor/pool_configurator.py#L1664-L1674)和[按压缩比折算每条完整历史的成本](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/model_executor/pool_configurator.py#L1976-L1982)。40 层都有窗口，但 3 个 C2 来源和 1 个 C1 来源才各拥有一套压缩主 KV 与索引 K，折成 `3/2 + 1 = 2.5` 行。**不能乘 38 个压缩层，也不能乘 8 个执行检索的层。**

### 10.2 用纸笔复算启动日志

设主 KV 一行 `R` 字节，索引 K 一行 `I` 字节。`0.7` 是本次给窗口池配置的容量相对完整池的比例，并不是「只读窗口的 70%」；窗口仍最多看 128 个位置。草稿阶段数为 3，草稿每行 1,024 B。

```text
每个完整 token 的可变缓存预算
= 0.7 × (40 × R + 3 × 1024) + 2.5 × (R + I)
= 0.7 × (40 × 608 + 3072) + 2.5 × (608 + 130)  # 双 INT8
= 19174.4 + 1845 = 21019.4 B
```

| 主 KV / 索引 K | R | I | `bytes_per_full_token` | 相对双 BF16 |
| --- | ---: | ---: | ---: | ---: |
| BF16 / BF16 | 1,024 | 256 | 34,022.40 B | 基线 |
| INT8 / BF16 | 608 | 256 | 21,334.40 B | −37.29% |
| BF16 / INT8 | 1,024 | 130 | 33,707.40 B | −0.93% |
| INT8 / INT8 | 608 | 130 | 21,019.40 B | −38.22% |

只打开索引量化，每条完整历史少 `2.5 × (256−130) = 315 B`，没有动 40 层窗口。为什么主缓存收益更大？它每行少 416 B，且窗口和压缩部分都能省。为什么不把草稿算作 43 层 INT8？那样会少算 `0.7 × 3 × 416 = 873.6 B/完整 token`。看 [NPU 规划器的草稿单独计价](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_pool_configurator.py#L30-L47)和[窗口与索引成本函数](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_pool_configurator.py#L115-L125)。

真实申请还包括[保留页、索引对齐和 C2 状态](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_pool_configurator.py#L127-L184)。本例完整池 163,840、窗口池 114,688，固定容量的四组合验中 DP0 捕图后可用显存 10.90 → 12.90 GB。**预算下降 38.22% 不是整个进程显存下降 38.22%**，权重、图、通信、临时工作区和其他状态不在上面这条公式里。

<a id="tests"></a>
## 11. 读测试、下断点和自查

### 11.1 建议先读四个测试，再回到长函数

| 想验证的现象 | 打开测试 | 重点看什么失败才算抓住问题 |
| --- | --- | --- |
| 地址算对了吗？ | [C2 完整对压紧](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py#L1270-L1296) / [索引页展开](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py#L1351-L1361) | `c2_loc` 和压缩位置是否同序，C1 索引表是否扩成更多列 |
| 真的写进对的地方了吗？ | [窗口和压缩共用 epilog](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/test/registered/unit/npu/dsv4/test_npu_dsv4_memory_pool.py#L883-L907) / [K 和 scale 同槽](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/test/registered/unit/npu/dsv4/test_npu_dsv4_memory_pool.py#L328-L351) | 看写完的缓冲区，别只看函数是否被调用。把 `0` 不加转换地交给主 KV 写算子会怎样？ |
| 先发布再消费了吗？ | [源层、消费者、C2 普通检索](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py#L3450-L3509) / [真实设备跨 520、521 边界](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/tests/python/operators/attention/test_a3_int8_csa.py#L109-L155) | 两行有效块数应为 65、66，重排时用的是消费者自己的查询和权重 |
| 图回放后还读本批数据吗？ | [验证长度 7 与 9、复用调度存储](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py#L1841-L1931) / [设备单次归一化](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/tests/python/operators/attention/test_a3_int8_csa.py#L42-L106) | 地址不变、长度改变、无效输出清零；用全零 Q 让每个真实候选的指数权重都是 1，sink 只能算一次 |

再按需查：[NPU 与非 NPU 默认值](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/test/registered/unit/npu/test_npu_kv_capability.py#L895-L912)、[草稿 BF16 回退](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/test/registered/unit/npu/test_npu_kv_capability.py#L952-L978)、[组合预算与预留页](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/test/registered/unit/npu/dsv4/test_npu_dsv4_memory_pool.py#L148-L220)、[Kernel 只允许一个提供方](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/tests/cpu/test_a3_int8_build.py#L26-L49)、[拒绝不匹配的缓存](https://github.com/kyrotiko/sgl-kernel-npu/blob/5edfbd108d2d46b0b69e10289bc38b2d89e5280e/tests/cpu/test_a3_int8.py#L117-L149)。这些检查分别回答「参数是否保留」「存储是否一致」「设备是否算对」，不要互相代替。

### 11.2 在编辑器里按这张表设断点

先在有 CPU 测试依赖的 SGLang 开发环境打开 `test_npu_dsv41_low_ratio_backend.py` 的小用例。它用模拟算子把编排与设备计算拆开。先看形状、dtype 和槽号，再看真机接口；不要为了打印一个设备值在图捕获中临时插入 `.item()`、`.cpu()` 或 `print(tensor)`，这些操作可能强制同步。

| 停在哪里 | 观察变量 | 双 INT8 时应该看到什么 |
| --- | --- | --- |
| [后端选路](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L3378-L3391) | `pool.swa_kv_pool.layout`、`pool.v41_indexer_layout` | `V41_C8` 与 `INT8`；只开主 KV 时第二项是 `BF16` |
| [量化写入前](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L1073-L1100) | `cache_2d.shape`、`buf.shape`、`slot_mapping` | 末维依次 512、608。注意查看传给算子的 `masked_fill` 结果，不是原张量原地改变了 |
| [索引打分](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/dsv41_int8_indexer.py#L62-L106) | `k.dtype`、`k_scale.shape`、`candidates`、`published` | K 是 INT8，scale 给算子时是三维；来源层发布两项，消费者读取两项 |
| [读取前](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2577-L2595) | `attention_q`、`metadata`、`kwargs` | Q 是 BF16；C2 要有自己的页表、余数和逻辑编号；纯窗口不能夹带压缩输入 |
| [回放刷新](https://github.com/kyrotiko/sglang/blob/5c97b17289492d6399c139d84111cc12bebe293e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2378-L2389) | `buf.data_ptr()`、本轮长度、`metadata` | 分配后地址稳定，内容可以变。不要只检查长度张量的 shape |

想用命令行走读，以下命令都只读；在**对应仓库根目录**执行。`git show 提交:路径` 不会切换分支。若本地没有对应的 Git 对象，直接点正文中的固定链接即可。

```bash
# SGLang 框架 PR 的两个提交
git diff --stat e45c438358 5c97b17289
git show 5c97b17289:python/sglang/srt/hardware_backend/npu/attention/dsv41_int8_indexer.py
git grep -n -e '_resolve_dsv41_a3_attention_ops' -e '_write_dsv41_packed_kv' 5c97b17289 -- python/sglang/srt/hardware_backend/npu
```

```bash
# sgl-kernel-npu：先看专用实现怎么被构建，再看它怎么被定位。
git diff --stat c80ddd5a04 5edfbd108d
git show 5edfbd108d:third_party/profiles/cann-9.2.0/ops_transformer_dsv4.json
git grep -n 'A3_INT8_IMPL' 5edfbd108d -- python/sgl_kernel_npu/sgl_kernel_npu/operators
```

以下是针对性测试入口，第一组在框架仓，第二组在 Kernel 仓。框架测试模块分进程运行，避免模拟模块相互污染。Kernel 的最后一条需要空闲 A3、CANN 环境和配套 wheel，不能在普通 CPU 环境验证实际设备数值。

```bash
# SGLang：每行都是单独一次 pytest。
python3 -m pytest -q test/registered/unit/npu/dsv4/test_npu_dsv4_memory_pool.py -k 'c8 or v41_int8 or TestNPUKVLayoutBudget'
python3 -m pytest -q test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py -k 'int8 or compacts_group_closers or index_page_table or TestA3IndexerConfig'
python3 -m pytest -q test/registered/unit/npu/test_npu_kv_capability.py -k TestConfigureInt8KvCacheDtype
```

```bash
# sgl-kernel-npu
python3 -m pytest -q tests/cpu/test_a3_int8.py tests/cpu/test_a3_int8_build.py
# 下面这条是实机测试。
python3 -m pytest -q --enable-perf=false --skip-acc-check=false tests/python/operators/attention/test_a3_int8_csa.py
```

### 11.3 读完以后，试着不用代码回答

<details>
<summary>只加 --kv-cache-dtype int8，看到索引 K 仍是 BF16，是参数失效吗？</summary>

不是。对 A3 V4.1，要看窗口和压缩池是否都是 `[P,S,1,608]` 的 INT8 缓冲区，并确认读写走配套实现。索引 K 另有参数。

</details>

<details>
<summary>为什么看到 C2 槽 192、Top-K 中却是 64，两个数不应该相同吗？</summary>

64 是请求内部的压缩逻辑编号；经 C2 页表查到物理页 3，页长 64、偏移 0，才得到 192。页表让逻辑顺序不依赖物理分配顺序。

</details>

<details>
<summary>为何 608 B 比 528 B 大，仍改用前者？能从实测推断哪个算子快了多少吗？</summary>

608 B 保留 BF16 位置分量，并与融合读写配套。旧版省下更多字节，但要做两次注意力和显式合并。新方案改变了计算路径。正式实验同时切换了主 KV 和索引 K，不能从两组总吞吐倒推出某个算子单独带来的收益。

</details>

**回到位置 129。** 窗口和压缩主 KV 共用 608 B 写入器。索引器给出逻辑编号，页表把它还原成物理槽。后端按实际布局选出配套算子，一次计算两侧和 sink，返回浮点输出。可继续查看[两仓设计](c8_kv_cache.md)或[实测结果](../validation/results.md)。
