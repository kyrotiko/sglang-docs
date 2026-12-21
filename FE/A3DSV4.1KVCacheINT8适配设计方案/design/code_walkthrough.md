# 从 `--kv-cache-dtype int8` 到一次注意力输出：A3 C8 新手代码走读

[返回需求总览](../README.md) · [离线交互学习页](../learn/dsv41-a3-c8-kv-cache-viz.html) · [48 秒 SVG 动画](../learn/dsv41-a3-c8-flow.svg) · [逐文件改动清单](code_change_plan.md) · [实机验证](../validation/a3_e2e_result_2026-12-19.md)

想边看动画边读代码？第 1 幕对照第 4 节看行宽，第 2、3 幕对照第 7 节看通道 450 的刻度，第 4 幕回到第 5 节算位置 129 的两个槽号，第 5、6 幕对照第 8、9 节算出为什么结果是 `7.5`。

假设你在源码里看到这一行：

```python
_write_dsv41_rows(buf, loc, packed_bytes.view(buf.dtype))
```

它没有写 `int8`，也没有写 `528`。**此时量化已经做完了。** `packed_bytes` 是要存的内容，`loc` 是写到哪里，`buf` 是预先申请好的显存。最后的 `view` 只是换一种方式解释相同的字节。真正把小数变成整数的是上面的 `dynamic_quant`。

这篇文章要回答三个问题：这些变量是从哪里来的？写进去的字节如何被下一步读对？怎么通过测试判断自己真的读懂了？不要求你事先懂注意力公式、NPU 或 PyTorch。第一次读，可以先跟着具体的数字走，第二次再打开链接对照源码。

**阅读版本：** [功能提交 `48cc843e34`](https://github.com/kyrotiko/sglang/commit/48cc843e34728db8ed3ceb9e7fed6f6bd888ba2d)，对比父提交 `c6e55fd03b`。正文的文件名和行号都对应这个版本。这里讲的是纯 C8 提交，不把后来单独试验的 HCCL 启动顺序修复算进来。

## 阅读路线

**第一遍只想跟着一行数据走？** 读完第 1、2 节，直接跳到[算地址](#5-用四行数据追踪地址) → [打包写入](#7-逐行拆开写入器) → [读回历史](#8-从页表读回历史) → [算出结果](#9-手算一次合并)。看懂之后，再回到第 3、4 节看这些对象是如何创建的。第 10、11 节是进阶内容。

| 你想弄懂什么 | 先读这里 |
| --- | --- |
| KV 是什么？为什么不把整个模型转成 INT8？ | [1. 先看一个请求](#1-先看一个请求) |
| `self`、`shape`、`[T,1,512]`、`-1` 怎么读？ | [2. 读代码需要的最少语法](#2-读代码需要的最少语法) |
| 命令行写了 `int8`，谁决定它是否生效？ | [3. 从字符串到实际类型](#3-从字符串到实际类型) |
| 为什么是 528 字节，谁来申请内存？ | [4. 一条记录和一张物理页](#4-一条记录和一张物理页) |
| 同一个 token 为什么有 129、385、641、192 四个编号？ | [5. 用四行数据追踪地址](#5-用四行数据追踪地址) |
| 向量从哪里来？索引和主 KV 是不是写了两次？ | [6. 跟进模型的写入调用](#6-跟进模型的写入调用) |
| 哪一行在量化？为什么不能把 `.view` 改成 `.to`？ | [7. 逐行拆开写入器](#7-逐行拆开写入器) |
| 从几千行后端代码里怎么找到真正读缓存的位置？ | [8. 从页表读回历史](#8-从页表读回历史) |
| 两次注意力为什么不能求平均？ | [9. 手算一次合并](#9-手算一次合并) |
| 开图之后地址为何不能换？草稿为何还是 BF16？ | [10. 图回放和投机验证](#10-图回放和投机验证) |
| 一行少了 496 B，为什么整个服务没有省一半显存？ | [11. 从行宽算到显存](#11-从行宽算到显存) |
| 怎么读单测、查错、确认理解了？ | [12. 跟着测试读源码](#12-跟着测试读源码) · [13. 自测与排查](#13-自测与排查) |

**代码框约定：** “源码摘录”保留仓库写法，去掉了函数外围缩进，需要放回所在函数理解；“简化写法”用来拆解表达式，不可直接替换生产代码；“CPU 实验”各自独立，把该框完整复制进 Python 即可运行。实验只用 CPU 版 PyTorch，不需要权重或昇腾设备。

## 1. 先看一个请求

### 1.1 模型为什么要存东西

用户输入“我住在杭州。我的城市是”，模型要生成下一个词。计算新位置时，模型需要从前文找有用的信息。如果每生成一个新位置都重新计算整段前文，重复工作会越来越多。于是模型把**每一层以后还要读的历史数值**存下来。这就是 KV Cache。

- **Token** 是分词器切出来的单位。不保证一个汉字就是一个 token。后面只用位置编号，不依赖具体分词器。
- **层**是模型的一道处理步骤。这个检查点的主模型有 40 层。同一个位置在不同层产生的向量不同，不能把 40 层当成共用一行。
- **向量**是一串数字，例如 `[0.1, -0.5, 0.3]`。这里用三个数示意，真实主 KV 一行有 512 个数。
- **Q（Query，查询）**表示当前位置要找什么；**K（Key，键）**用来打相关性分数；**V（Value，值）**是按相关性取回的内容。可以把它们想成检索词、用于匹配的条目、匹配后读到的内容。
- **注意力头**是从不同角度查询历史的并行通道。在本例中，64 个查询头可以读取同一份 KV，但每个头得到的权重和输出可以不同。

许多教材里 K 和 V 各是一份缓存。**这段代码所在的模型使用一条共享的 512 维向量**，源码常叫它 `latent`。一条记录既用于计算分数，也用于形成加权结果。这就是为什么缓冲区中有一个大小为 `1` 的 KV 头维度，算显存时也不用再为 K、V 各乘一次。

例如，暂时忽略 sink，假设注意力认为两个历史位置的重要程度分别是 75% 和 25%，它们的值分别为 `[4,0]` 和 `[0,8]`。读出的向量是 `0.75 × [4,0] + 0.25 × [0,8] = [3,2]`。**读缓存是为了算出这个结果，不是为了直接取出下一个字。** 后续还有投影、其他层和选词步骤。

### 1.2 这次到底改哪一步

`W4A8C8` 中，前半部分 `W4A8` 已由现有的量化权重和计算路径提供。此次要做的是最后的 `C8`，也就是改变历史数值在主缓存里的存法。把几个经常同时出现的启动参数分开看：

| 参数 | 它管的是 | 本次怎么理解 |
| --- | --- | --- |
| `--quantization modelslim` | 权重量化的加载与执行方案 | 继续用现有 1017 W4A8 检查点，不改权重文件 |
| `--dtype bfloat16` | 模型计算使用的基础浮点类型 | 给 C8 写入器的向量、给注意力的 Q 仍是 BF16；不代表每个内部算子都用 BF16 |
| `--kv-cache-dtype int8` | **目标主模型**的 KV 存储与配套读取 | 这篇文章的主角。不是只改用来选位置的索引 K |
| `--speculative-draft-kv-cache-dtype bf16` | 投机解码时草稿模型自己的缓存 | 草稿有自己的读取算子，不能假定能读主模型的 C8 格式 |

**旧路径**：得到 512 个 BF16 数 → 按 BF16 存一行 → BF16 读算子读取。

**新路径**：得到同样形状的 BF16 数 → 每 128 个数配一把刻度尺 → 把 512 个 INT8 和 4 把刻度尺存进同一行 → 专用读算子按约定解释这些字节 → 得到 BF16 注意力输出。

额外的四把“刻度尺”叫 `scale`。只写 `.to(torch.int8)` 会丢掉小数信息，而且读算子找不到刻度尺，不能完成这项需求。

### 1.3 为什么有窗口、压缩和索引三种缓存

只看最近 128 个位置，可能忘记很久以前的信息；每次都看所有位置，又需要读很多数据。这个模型把两种方法结合起来：

| 代码里常用的名字 | 存的是什么 | 谁使用 |
| --- | --- | --- |
| `swa`、`win`、`ori` | 最近位置的窗口记录。SWA 是 Sliding Window Attention，即滑动窗口注意力 | 注意力的窗口侧，所有主模型层都有 |
| `cmp`、`c1`、`c2` | 对输入另做投影或聚合后得到的记录。C1 每个位置一行；C2 两个位置形成一行 | 有压缩分支的层，根据选出的候选读其中一部分 |
| `index_k` | 帮助挑选压缩位置的较小向量，1017 的 A3 路径是 128 维 BF16 | 索引器（indexer），输出的是候选位置编号 |

可以把索引想成目录，把主 KV 想成内容。目录告诉你翻哪几页，真正送入注意力的是翻到的内容。C1 虽然不减少行数，仍是另一种表示，不能用窗口行替代。

注意两种“压缩”是独立的：`compress_ratio=2` 减少**位置行数**，C8 减少**每行字节数**。一层的 `compress_ratio=0` 表示只有窗口，`1` 表示窗口加 C1，`2` 表示窗口加 C2。不是每层同时读三个池。`C8` 也不表示 `compress_ratio=8`。

## 2. 读代码需要的最少语法

### 2.1 先认对象，再认函数

源码主要在 `python/sglang/srt/`。第一次读只开这三个文件，其他文件在对应章节再跳转：

| 文件（点击看固定版本） | 可以把它想成 | 优先找的名字 |
| --- | --- | --- |
| [dsv4_kv_layout.py](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py#L25) | 行格式说明书 | `V41_C8`、`kv_info`、`resolve_v41_kv_layout` |
| [dsv4_memory_pool.py](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L1052) | 持有缓存的仓库和写入器 | `_write_dsv41_c8_rows`、`_write_dsv41_rows` |
| [ascend_dsv4_backend.py](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2316) | 按本轮请求组织读写的执行者 | `_forward_dsv41_c8_attention`、`_combine_dsv41_c8_sides` |

看到 `self.token_to_kv_pool.swa_kv_pool.layout` 时，先从左向右读：当前对象 → 它管理的 KV 总池 → 里面专门装窗口数据的子池 → 子池采用的行格式。**同样叫 `self`，在不同类里指的是不同对象**。例如后端方法里的 `self` 是后端，写入器里的 `self` 是总池。

| Python 写法 | 用这里的代码解释 |
| --- | --- |
| `def f(self, *, buf, loc)` | 定义对象的方法。`*` 后的参数用名字传递，例如 `obj.f(buf=x, loc=y)`。Python 会替你传入 `self` |
| `@property` | 下面虽然是函数，却像字段一样读取，例如 `layout.quant_group`，不加括号 |
| `@staticmethod` | 这个函数不需要自动接收 `self`。后面的两路合并只用显式传入的张量 |
| `return {}` | 返回空字典。具体含义由调用方决定，不等价于“函数没有做事” |
| `a, b = f()` | 把两个返回项分别交给 `a` 和 `b`。本例常见的是 `dim, dtype` 和 `quantized, scale` |
| `x is None` | 没有提供这个对象。它与长度为 0 的张量、数值 0、空字典都不同 |
| `layout is NPUDSV4KVLayout.V41_C8` | 判断是否为这个具体的枚举成员。枚举是一组事先命名的可选格式 |
| `getattr(fm, f"c{ratio}_loc")` | `ratio=2` 时与读 `fm.c2_loc` 一样；`setattr` 是对应的写入。动态拼接属性名是搜不到字面量 `c2_loc` 的常见原因 |
| `a // b`、`a % b` | 整除和余数。例如 `129 // 128 = 1`，`129 % 128 = 1`，正好对应页号和页内偏移 |

### 2.2 张量就是带形状和数值类型的多维数组

`shape` 表示沿每个方向有多少个元素，`dtype` 表示每个元素如何解释，`device` 表示放在哪个设备上。数组里的元素总数是各维相乘；紧密存放时，数据字节数是元素总数乘以 `dtype.itemsize`。`B` 在“528 B”里表示字节，在形状 `[B]` 里是请求数，两者不是一个单位。

本篇用两个请求、四条查询行来读源码：

- `B=2`：请求 A 和 B。
- `T=4`：这一轮总共有四个需要计算的 token 位置，不是每个请求各四个。
- `H=64`：以这里的全头配置为例，每个查询位置有 64 个查询头。源码里的 `h` 取实际传入的头数。
- `D=512`：每个头的一条向量有 512 个数。`K` 在 `[T,1,K]` 中是候选个数上限，不是张量 K 的笔误。

| 表达式 | 如果 `x.shape == [4,1,512]`，它表示什么 |
| --- | --- |
| `x.shape[0]`、`x.shape[-1]` | 第一维为 4，最后一维为 512。下标从 0 开始，负号表示从末尾数 |
| `x[2,0,450]` | 第 3 行、唯一一个 KV 头、编号 450 的通道，即第 451 个数 |
| `x[:2]` | 取第 0 和 1 行，右端点 2 不包含在内 |
| `x.reshape(-1,512)` | 让框架推算第一个维度，`2048 / 512 = 4`，所以结果为 `[4,512]` |
| `x.view(-1,128)` | 在内存排布允许时，按每组 128 个数重新看待这块内存，形状为 `[16,128]` |
| `x.contiguous()` | 确保数值按期望顺序紧密排列；如果本来就连续，不需要额外复制 |
| `x.to(torch.float32)` | 把每个数转换成 FP32 数值。和稍后看到的 `view(torch.uint8)` 不是同一件事 |

**特别容易看错的 `-1`：** 在 `shape[-1]` 中它是最后一维；在 `reshape(-1,512)` 中是让框架推算长度；出现在候选列表或写入地址里，则约定为无效值。不要把第三种直接拿去当 Python 下标，否则会选中最后一行。

### 2.3 在文件名和变量名里还会遇到什么

- **CPU、NPU、显存**：CPU 是电脑的通用处理器；NPU 是用来加速神经网络计算的处理器，A3 和 A5 是本文涉及的两类昇腾设备。本文说的显存是设备上能快速读写的内存。PyTorch 是代码中创建、变形和计算张量的工具，源码里的 `torch` 就是它。
- **BF16、FP32、INT8、UINT8**：前两种是可表示小数的浮点格式，每个数分别占 16 位、32 位。后两种都是 8 位整数，INT8 可表示 `−128…127`，UINT8 可表示 `0…255`。存储类型允许的范围与量化算法实际使用的范围不一定完全相同。
- **算子、后端**：算子是执行某项计算的工具，例如把浮点数分组量化；后端则决定何时调用哪个工具、传哪些数据。`ascend_dsv4_backend.py` 主要做组织工作，真正的设备计算可以在 `sgl_kernel_npu` 中，所以看不到一个逐个数字执行的 Python 循环。
- **DSA、DSpark**：DSA 是已有的一类稀疏注意力实现，提供了可借鉴的量化记录和读取算子。DSpark 是用草稿提出候选、主模型验证候选的生成方法。一个决定怎样读历史，一个决定怎样提出和验证接下来的 token。
- **TP、DP、CP**：可以分别理解为多个设备分担一次张量计算、不同组分担不同请求、多个设备分担一段长上下文。`DP0` 指其中第 0 个请求分组。本文不要求先掌握并行算法，看到 CP 专用分支时可以先略过。
- **`nope` 和 `rope`**：这里的 `nope` 指不做旋转位置编码的部分，不是“没有这个字段”。`rope` 是做旋转位置编码的部分。在 1017 中两部分分别是 448 和 64 维。

### 2.4 怎样运行后面的 CPU 实验

在已经装好 PyTorch 的 Python 环境里，先运行 `python3 -c "import torch; print(torch.__version__)"`。能打印版本号就可以把任意一个完整的“CPU 实验”代码框单独存为 `demo.py`，再运行 `python3 demo.py`。也可以直接放进一个 Notebook 单元执行。本文实测使用 `torch 2.10.0+cpu`。

`print` 把中间值显示出来，`assert` 检查一个应该成立的条件。断言没有额外输出是正常的。如果出现 `AssertionError`，先对照该行期望的数和上一行打印的实际数。**不要把“源码摘录”直接存成脚本**，它们依赖 `self`、`fm` 等由框架创建的对象。

## 3. 从字符串到实际类型

这一段发生在**服务启动时**，不是每生成一个 token 都解析一遍命令行。先记住三个不同的对象：

| 在哪一层 | 看到的值 | 能回答什么 |
| --- | --- | --- |
| 命令行和配置 | `"int8"` | 用户希望用什么精度？ |
| PyTorch | `torch.int8` | 申请张量时，一个存储元素占多少字节？ |
| NPU 行布局 | `NPUDSV4KVLayout.V41_C8` | 哪些字节是向量，哪些是 scale，用哪个写入器和读取器？ |

只知道 `torch.int8`，无法判断一行到底是 512 个普通整数，还是包含 16 B 浮点 scale 的 528 B 记录。所以第 3 个对象不能省。

### 3.1 参数原本就存在，为什么还要改代码

先看 [fields/model.py:277](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/arg_groups/fields/model.py#L277)。这次改的是参数帮助文字。旧代码已认识 `int8` 这个字符串，但认识这个词不代表为本模型实现了读写。

启动流程中，[pipeline.py:280](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/arg_groups/pipeline.py#L280) 先执行模型相关调整，[deepseek_v4_hook.py:152](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L152) 调用 `_deepseek_v4_kv_cache_dtype`。再到 [pipeline.py:311](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/arg_groups/pipeline.py#L311) 执行 INT8 兼容性检查。这就是为什么要连续看两个函数。

**第一关：不要覆盖用户的选择。** 打开 [overrides.py:1134–1171](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/arg_groups/overrides.py#L1134-L1171)。`view` 在这个函数中是配置视图，不是张量的 `.view()`。下面是简化写法，省略了错误详情和无关平台：

```python
is_v41 = getattr(hf_config, "model_type", None) == "deepseek_v41"
kv_cache_dtype = view.kv_cache_dtype
if kv_cache_dtype == "auto":
    kv_cache_dtype = "fp8_e4m3"
if kv_cache_dtype == "int8":
    if view.device != "npu" or not is_v41:
        raise ValueError("unsupported INT8 configuration")
elif view.device == "npu":
    kv_cache_dtype = "bfloat16"
if kv_cache_dtype != view.kv_cache_dtype:
    return {"kv_cache_dtype": kv_cache_dtype}
return {}
```

- 前面还有一个架构检查，只处理 `DeepseekV4ForCausalLM` 这条路径。V4 和 V4.1 可以共用这个类名，所以继续看 `model_type` 才能区分。
- 核心是 `elif`。输入为 `int8` 时已经进入前面的 `if`，即使下面的设备也是 NPU，也不会再把它改成 `bfloat16`。如果误写成第二个独立的 `if`，用户选择会再次被覆盖。
- 最后返回的是“需要改写哪些字段”，不是最终配置。用户已经传了 `int8`，没有东西要改，所以会返回 `{}`。**空字典在这里恰恰说明保留了 INT8。**

手工执行一遍 A3 V4.1 的三组输入：

| 输入 | 局部变量的变化 | 函数返回的修改项 | 最终主 KV |
| --- | --- | --- | --- |
| `auto` | `auto` → `fp8_e4m3` → `bfloat16` | `{"kv_cache_dtype": "bfloat16"}` | BF16 |
| `bfloat16` | `bfloat16` → `bfloat16` | `{}` | BF16 |
| `int8` | 通过 NPU 和模型检查，仍然是 `int8` | `{}` | INT8 |

**第二关：只有能正确读出的组合才放行。** [kv_cache_hook.py:184–229](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/arg_groups/kv_cache_hook.py#L184-L229) 先排除非 INT8 配置，再检查 NPU。V4.1 分支要求：

1. `qk_nope_head_dim + qk_rope_head_dim == 512`。本模型是 `448 + 64`。代码检查的是**总和**，这两个具体分量来自检查点。
2. `model_config.dtype == torch.bfloat16`。模型算出的输入和查询要符合读取算子的接口。主缓存是 INT8 并不意味着 `--dtype` 应填 `int8`。
3. 不能同时启用 `--enable-dsa-cache-layer-split`。这条路径的暂存区按 BF16 行准备，不能混写 528 B 的打包行。

通过后直接 `return`，不再执行下方原有 DSA 模型的检查。A5 也属于 NPU，在这里尚未区分 A3 和 A5；硬件布局的拒绝发生在下一节的解析器中。

### 3.2 为什么主模型和草稿能有不同的 dtype

[model_runner.py:1964](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/model_executor/model_runner.py#L1964) 在每个执行器上分别调用 [configure_kv_cache_dtype](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/mem_cache/kv_cache_dtype.py#L100-L147)。执行器可以理解为负责跑一份模型的对象。这里分别保存一个字符串标签和一个真正申请张量时使用的 `torch.dtype`。

源码摘录，`kv_cache_dtype.py:116–118`：

```python
if is_draft_worker and speculative_draft_kv_cache_dtype is not None:
    server_args_kv_cache_dtype = speculative_draft_kv_cache_dtype
kv_cache_dtype_str = server_args_kv_cache_dtype
```

主模型不进入这段 `if`。草稿显式指定 `bf16` 时，先改用自己的参数。接下来 `"bf16"` / `"bfloat16"` 映射为 `torch.bfloat16`，`"int8"` 映射为 `torch.int8`。

如果没显式给草稿指定精度，又继承到主模型的 INT8，[第 190–210 行](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/mem_cache/kv_cache_dtype.py#L190-L210) 还会判断它是否真能读打包的 DSA 格式。这份 V4.1 草稿不能，所以回落到模型计算精度 BF16。**该回落逻辑原本就有，此次主要修改了说明和日志文案**。真正需要为 C8 新做的工作，是后面按不同的行宽算内存。

## 4. 一条记录和一张物理页

### 4.1 同一份说明书给两个人看

计算能放多少行的对象叫规划器，实际分配和持有这些行的对象叫缓存池。它们都要问同一个问题：这层在这台机器上，一行是什么格式？如果一个认为 512 B，另一个实际写 528 B，算出的可用容量就会偏大。

- **算账时**：[create_memory_pool_configurator](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/model_executor/pool_configurator.py#L2248-L2264) 为本模型选 NPU 规划器；[dsv4_pool_configurator.py:30–46](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_pool_configurator.py#L30-L46) 为 0、1、2 三种比例计算每行字节数。
- **建池时**：[kv_cache_configurator.py:2440–2456](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/mem_cache/kv_cache_configurator.py#L2440-L2456) 选择 `DSV4NPUTokenToKVPool`，在[第 2507 行](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/mem_cache/kv_cache_configurator.py#L2507) 传入已决定的 dtype。通用建池代码分别调用[窗口格式函数](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L1318-L1328)和[压缩格式函数](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L1804-L1815)，实际执行的是 [NPU 子类的方法](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L500-L523)。

如果你没接触过继承：通用代码写 `self._window_kv_layout()`，`self` 实际是 NPU 子类的对象，所以会优先使用子类提供的同名方法。只搜父类的定义，容易误以为它走了其他硬件的格式。

两处最后都调用 [resolve_v41_kv_layout](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py#L146-L179)。在这里，`is_arch35=True` 指 A5，本文的 A3 为 `False`。代入这几组值就能看出为什么不应该只凭压缩比选格式：

| 设备 | 传入解析器的类型 | ratio 0（窗口） | ratio 1、2（压缩） |
| --- | --- | --- | --- |
| A3 | `torch.bfloat16` | `V41_BF16` | `V41_BF16` |
| A3 | `torch.int8` | `V41_C8` | `V41_C8` |
| A5 | `torch.int8` | 拒绝 | 拒绝 |
| A5 | 原有非 INT8 配置 | `V41_SWA_FP8` | `V41_CMP_FP4` |

### 4.2 看 `kv_info()`：512 为什么变成了 528

源码摘录，[dsv4_kv_layout.py:100–104](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py#L100-L104)：

```python
if self is NPUDSV4KVLayout.V41_C8:
    head = nope_dim + rope_dim
    assert head == 512, f"V41_C8 requires a 512-dim latent, got {head}"
    scales = head // self.quant_group
    return head + scales * torch.float32.itemsize, torch.int8
```

1. 这里的 `self` 是一项布局枚举。`head` 指一条向量的维度 `448 + 64 = 512`，**不是**查询头数 64。
2. `assert` 检查内部约定。前面的参数检查先给用户一个可读的错误；此处防止内部代码把错误尺寸带进来。
3. [quant_group 属性](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py#L42-L52) 对 C8 返回 `128`。512 个数分 4 组，每组一个 FP32 scale。
4. 8 位等于 1 字节。INT8 占 1 B，BF16 占 2 B，FP32 占 4 B。行内前 `512 × 1 = 512 B` 是数据，后 `4 × 4 = 16 B` 是 scale。合计 `528 B`。
5. 返回的是 `(最后一维的元素数, 存储类型)`。C8 返回 `(528, torch.int8)`；BF16 返回 `(512, torch.bfloat16)`。计算字节数还要乘对应类型的 `itemsize`，分别是 `528 × 1` 和 `512 × 2`。

**为什么末维变大了，反而省显存？** 因为变化的是“格子数”和“每格宽度”两件事。512 格的 BF16 比 528 格的 INT8 更大。这里的 528 也不表示模型突然多了 16 个特征，注意力仍在 512 维上计算。

### 4.3 看 `create_buffer()`：行变成页

[池工厂 `_make_kv_pool`](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L554-L572) 根据上述枚举选中 `DSV41NPUSingleKVPool`。[创建缓冲区](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L174-L195)的核心可以读成下面的简化写法：

```python
kv_dim, kv_dtype = self.layout.kv_info(nope_dim, rope_dim)
S = self.kernel_page_size
self.bytes_per_page_padded = S * kv_dim * kv_dtype.itemsize
P = (self.size + S + 1) // S
buf = torch.zeros(P, S, 1, kv_dim, dtype=kv_dtype, device=self.device)
```

- `self.size` 是要容纳的行数，不是字节数。`S` 是**这个池**一页的物理行数。`P` 是实际分配的页数，含保留空间。
- `[P,S,1,528]` 的四个下标依次是第几页、页内第几行、唯一的 KV 头、行内第几个存储元素。一个层的缓冲区是四维的，层号在外面通过 `kv_buffer[layer_id]` 选择。
- 假设窗口要放 640 行，`S=128`，代入得 `P=(640+128+1)//128=6`。第 0 页留作占位，剩余 5 页正好放 640 行。这个例子用了已对齐容量，不要把表达式当作任意数字都适用的普通向上取整公式。
- 窗口和 C1 一页 128 行，`128 × 528 = 67584 B`。C2 一页 64 行，`64 × 528 = 33792 B`。C2 **减的是行数，不是把向量切成 256 维**。

[第 77–80 行的 `paged_buffer_info`](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L77-L80) 还要告诉外部使用者，这是 `pa_nd`，每页有 `kernel_page_size` 个槽。旧实现见到非 BF16 可能回落到父类布局。只改分配不改导出，会出现“自己按一种格式写，搬运方按另一种格式算页”的问题。

## 5. 用四行数据追踪地址

### 5.1 把两个请求装成一个批次

假设请求 A 已经处理过位置 `0…127`，这轮新增 `128、129、130`。请求 B 刚开始，只处理 `0`。每个请求的编号从 0 开始，因此 A 最新的 `130` 是它的第 131 个位置。

| 批内行号 | 所属请求 | `positions` | 本行能看见的窗口 | 到本行已形成的 C2 记录数 |
| ---: | --- | ---: | --- | ---: |
| 0 | A | 128 | `1…128` | 64 |
| **1** | **A** | **129** | **`2…129`** | **65** |
| 2 | A | 130 | `3…130` | 65 |
| 3 | B | 0 | `0` | 0 |

后文重点看加粗的第 1 行。先在纸上写下这三个数组：

```text
positions                = [128, 129, 130, 0]
actual_seq_lengths_q_pa  = [0, 3, 4]
seq_lens                 = [131, 1]
```

`positions` 有 4 项，因为这一轮有 4 个查询。`[0,3,4]` 像给拼接后的数组加了两段括号：A 占 `[0,3)`，B 占 `[3,4)`。相邻相减得到本轮各自新增 `3、1` 行。`[131,1]` 却包括原来缓存的历史，所以它不是 `[3,1]`。这是新手最容易混淆的一对长度。

### 5.2 逻辑位置不是显存地址

位置 `129` 说的是“第几个 token”，不等于显存中第 129 个槽。框架像给书分配书架一样：书的第 2 页不必放在书架的第 2 格，**页表**负责查它实际放在哪里。下面页号是为讲解选的合法例子，不是实机固定地址。

| 请求 | 完整页表 `block_tables` | 窗口页表 `swa_page_table` |
| --- | --- | --- |
| A | `[1,3]` | `[2,5]` |
| B | `[2,0]` | `[4,0]` |

例如 A 的完整逻辑页 0 放在物理页 1，逻辑页 1 放在物理页 3；窗口的逻辑页 1 却在物理页 5。B 还没有第二页，表中的第二项 `0` 是占位。

对 A 的 `p=129`，先算逻辑页和页内偏移：`129 // 128 = 1`，`129 % 128 = 1`。然后按不同用途查表：

| 名字 | 算法 | 结果 | 哪段代码用它 |
| --- | --- | ---: | --- |
| 请求内位置 `p` | 本请求的第 130 个 token | 129 | 生成窗口候选、判断配对 |
| 完整槽 `out_cache_loc` | `3 × 128 + 1` | 385 | 压缩槽推导、有效行判断 |
| 窗口槽 `swa_loc` | `5 × 128 + 1` | 641 | `set_swa_buffer` 写入 |
| C2 物理槽 `c2_loc` | 该位置刚好配完一对，`385 // 2` | 192 | `set_compress_buffer` 写入 |

真正的窗口写入代码可以直接使用预先准备好的 `swa_loc`，或查 `full_to_swa_index_mapping`，并不要求每层重新手算页表。见 [get_swa_out_cache_loc](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L5229-L5248) 和 [translate_loc_from_full_to_swa](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L1412-L1414)。

### 5.3 C2 为什么不能每行都写 `full_loc // 2`

源码摘录，[_dsv41_ratio_row_values:2612–2617](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2612-L2617)：

```python
keep = ((positions % ratio) == (ratio - 1)) & (out_loc >= page_size)
if row_live is not None:
    keep = keep & (row_live > 0)
if ratio == 1:
    return keep, positions, out_loc
return keep, (positions // ratio) * ratio, out_loc // ratio
```

- `positions` 是一批数，`%` 和 `==` 都对每个元素分别做计算。`&` 把两个布尔条件逐行合并。用 Python 的 `and` 不能代替它，因为这里不是一个单独的真假值。
- C2 的 `ratio=2`。`128 % 2 = 0`，这只是一对的前半条；`129 % 2 = 1`，凑齐了才发布新记录。**如果不看 `keep`，384 和 385 整除 2 都是 192，未完成的前半条也会误写同一个槽。**
- `out_loc >= page_size` 排除完整池的第 0 页。若调用方还提供 `row_live`，也要排除只是为了凑批量而存在的行。
- `(129 // 2) × 2 = 128` 是这一对的起始位置，供压缩侧的位置编码使用。它与结束位置 129、物理槽 192 不能互换。
- C1 的 `ratio=1`，所有真实行都能组成记录，不做两两配对。窗口的 `ratio=0` 根本不进入这段压缩逻辑，绝不能拿 0 做除数。

[普通执行的调用方](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2638-L2665) 还做了一步：C1 保留原行序；C2 把符合条件的行按原顺序移到前面，剩余位置填 `-1`。本例预留 `min(4, 4 // 2 + 2) = 4` 行，实际只生成一条有效记录，所以 `c2_loc = [192,-1,-1,-1]`。**C2 写入行 0 对应原批次行 1**，不是把 `keep` 原样当成写入下标。

### CPU 实验 A：从位置算到槽号，再从槽号反查页

独立运行。只演示地址和筛选规则，不调用 NPU 压缩器。`divmod(a,b)` 同时返回整数商和余数。

```python
import torch

pos = torch.tensor([128, 129, 130, 0])
req = torch.tensor([0, 0, 0, 1])
full_table = torch.tensor([[1, 3], [2, 0]])
swa_table = torch.tensor([[2, 5], [4, 0]])
page, offset = pos // 128, pos % 128
full = full_table[req, page] * 128 + offset
swa = swa_table[req, page] * 128 + offset
keep = (pos % 2 == 1) & (full >= 128)
valid_c2 = (full // 2)[keep]
print(full.tolist(), swa.tolist())
print(keep.tolist(), valid_c2.tolist())
assert divmod(swa[1].item(), 128) == (5, 1)
assert divmod(valid_c2.item(), 64) == (3, 0)
```

预期输出：

```text
[384, 385, 386, 256] [640, 641, 642, 512]
[False, True, False, False] [192]
```

实验用 `[keep]` 方便直接看到有效数字。生产代码还要处理固定长度、补齐和图回放，不能把这段可变长度索引直接抄进图里。

## 6. 跟进模型的写入调用

到这里我们只算清了地址。现在要问：**写到 641 和 192 的是同一串数字吗？** 不是。窗口用当前位置自己的向量；C2 用两个位置经过压缩器产生的向量。它们最后都用同一种 C8 格式存储，但向量的来源不同。

### 6.1 窗口路径：为什么写完后看到 `kv = None`

模型代码有普通准备、多流准备等入口，见 [deepseek_v4.py:2927–2985](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/models/deepseek_v4.py#L2927-L2985)。为读懂职责，先沿普通 NPU 分支走一次，不假定所有运行模式都经过相同的 Python 行号。

打开 [deepseek_v4.py:2556–2595](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/models/deepseek_v4.py#L2556-L2595)。`x` 是当前层收到的特征。`wkv` 是将特征变成 KV 向量的线性变换；若前面已一起计算了 Q 和 KV 的一部分，`qkv_a[..., self.q_lora_rank :]` 就从末维切出 KV，不必再算一次。`...` 表示前面各维保持原样。

1. `kv = self.kv_norm(kv)`：归一化，让数值的整体幅度受控。这时数据仍然是浮点数。
2. `Dsv4NpuRoPE.apply_rotary_mul_inplace(...)`：给 Q 和 KV 的指定通道加入位置信息。`inplace` 表示原地改动，函数调用前面没有 `kv =` 也会改变内容。RoPE 可以先理解为“按 token 位置旋转一部分坐标”。
3. 普通非 CP 路径下 `kv_for_cache = kv`，是给同一份张量再起一个名字。`attn_backend.store_cache(...)` 把它交给缓存管理代码。
4. 最后 `kv = None`，表示这条路径不需要再把临时 KV 交给后面的注意力函数去写第二次。**把一个局部变量改成 `None` 并不会清空已经写入的缓存。**

源码摘录，[ascend_dsv4_backend.py:5250–5258](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L5250-L5258)：

```python
def store_cache(self, *, layer_id: int, swa_k: torch.Tensor, forward_batch):
    pool = self.token_to_kv_pool
    swa_loc = self.get_swa_out_cache_loc(forward_batch)
    pool.set_swa_buffer(
        layer_id=layer_id,
        loc=swa_loc,
        cache=swa_k,
        cp_gathered_full=self._cp_gather_covers_live_rows(forward_batch),
    )
```

`forward_batch` 是这次计算的请求信息包。`swa_loc` 对应实验 A 中的 `[640,641,642,512]`，`swa_k` 是相同顺序的四行数据。`layer_id` 决定选哪一层的缓冲区。最后一个参数与跨设备收集有关，本文的普通单机非 CP 路径可以先略过。

[set_swa_buffer:959–965](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L959-L965) 取出 `pool = self.swa_kv_pool`，再取 `buf = pool.kv_buffer[self._swa_local_layer_id(layer_id)]`。也就是说，**先选子池和层，再把行写到这层的槽号**。另一个入口 [set_swa_key_buffer_radix_fused_norm_rope](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L1107-L1143) 在池里完成归一化和旋转，也会汇入 `set_swa_buffer`。

回看 [deepseek_v4.py:2999–3006](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/models/deepseek_v4.py#L2999-L3006) 的 `attn_k = kv if kv is not None else q`。这里 `kv` 为空时拿 `q` 占位，**不表示拿查询当历史 KV 写进池**。在本文的普通非统一池路径，[第 3047–3084 行](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/models/deepseek_v4.py#L3047-L3084) 已设置 `save_kv_cache=False`，后端会从真实缓存读数。

### 6.2 压缩路径：`clone()` 保住了什么

有压缩器或索引器的层会调用 [forward_low_ratio_sources](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1363-L1396)。`sources` 指提供数据的源层。不是每个读 C2 的层都要重新计算、存一份 C2。只负责读取的层可以复用前面源层的结果。

在 [_low_ratio_compress:1398–1470](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1398-L1470) 中：

- C1 调 `compressor.project(x)`，不配对。C2 使用 `wkv`、`wgate` 和 `state_cache` 等输入计算聚合，它**不是把两行简单算术平均**，也不是只保留奇数位置本身的数值。
- 比如第一批只到位置 128，下一批才有 129。位置 128 的中间信息必须跨批次保留给配对使用。保存它的是原来的 FP32 压缩状态，不是一条已经完成的 528 B 记录。
- 压缩结果也要归一化和旋转。观察中间的 `latent = kv.clone()`：它在旋转**之前**复制出另一份数据，主缓存接收旋转后的 `kv`，索引器以这份旋转前的 `latent` 为输入做自己的变换。

如果只写 `latent = kv`，它们会指向同一块数据，原地旋转 `kv` 时 `latent` 也一起变了。普通赋值与真正复制的区别在这里关系到算法正确性。

### 6.3 同名的 `set_compress_buffer` 为什么最后一个参数不同

比较[主 KV 写入点](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1463-L1470)和[索引 K 写入点](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1548-L1560)。为了看清参数，下面将原来的位置参数改写成了关键字形式：

```python
pool.set_compress_buffer(
    layer_id=layer.layer_id, loc=slot, kv=kv, kv_scale=None, from_indexer=False
)
pool.set_compress_buffer(
    layer_id=layer.layer_id, loc=cache_index, kv=index_k, kv_scale=None, from_indexer=True
)
```

两次调用在不同函数中。把它们放在一起，是为了对照 [set_compress_buffer:1145–1194](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L1145-L1194) 的分支：

| 参数 | 输入 | 最终写到哪里 | 为什么 `kv_scale=None` |
| --- | --- | --- | --- |
| `from_indexer=False` | 旋转后的 512 维主 KV | 该压缩比对应的主池 `compress_pool` | C8 写入器随后才计算 scale，并和数据放在同一行 |
| `from_indexer=True` | 索引器投影、归一化、单独旋转后的 128 维 K | `indexer_pool` | [A3 索引 K 使用 BF16](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L423-L439)，不需要量化 scale |

两者可以用相同的数字作槽号，但指向**不同池**。就像两个班里都可以有学号 12，不能只凭数字认定是同一个人。

### 6.4 真正把窗口和压缩主池接到 C8 的地方

源码摘录，[_write_dsv41_rows_for_layout:131–139](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L123-L139)，略去注释：

```python
if layout is NPUDSV4KVLayout.V41_C8:
    pool._write_dsv41_c8_rows(buf=buf, loc=loc, cache=cache)
elif layout is NPUDSV4KVLayout.V41_BF16:
    _write_dsv41_rows(buf, loc, cache)
else:
    pool._write_dsv41_packed_kv(buf=buf, loc=loc, cache=cache, layout=layout)
```

这是一个分流器，不负责计算。第一条先量化再存；第二条直接存 BF16；第三条给 A5 的原有 FP8/FP4 路径。这里的调用方已限定为 V4.1 池，不能理解为“任何未知布局都会自动得到支持”。

如果你在 IDE 中一路按“转到定义”，注意这个函数**没有 `self`**。它是文件里的普通函数，接收的 `pool` 是有写入方法的总池对象；`buf` 和 `layout` 则来自具体要写的子池。

## 7. 逐行拆开写入器

到达 [dsv4_memory_pool.py:1052–1105](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L1052-L1105) 的 `_write_dsv41_c8_rows`。这一节先只看 A 的位置 129 写入 SWA 的过程。压缩记录经过相同的函数，只是输入向量和地址不同。

### 7.1 先验证形状，不能把 512 和 528 搞反

| 参数 | 本例窗口侧 | 它回答的问题 |
| --- | --- | --- |
| `cache` | `[4,512]` 或 `[4,1,512]`，进入量化前转为 BF16 | 这次送进来多少行原始向量？ |
| `loc` | `[640,641,642,512]` | 每一行分别写到哪个槽？ |
| `buf` | 例如 `[6,128,1,528]`，INT8 | 这层的整个目标缓存池在哪里？ |

[第 1065–1089 行](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L1065-L1089) 先从布局取出 `(528, torch.int8)`，检查目的缓冲区。再检查源向量末维是 512。不能因为 `cache` 变量名里有“缓存”，就以为它已经被量化。

源码摘录：

```python
cache_2d = cache.reshape(-1, cache_dim).to(torch.bfloat16).contiguous()
slot_mapping = loc.reshape(-1)
```

先按 512 个数一行，把其他维度合并。`loc.reshape(-1)` 则变成一维。如果有四行输入但只有三个地址，无法知道最后一行放哪里，所以报 `one slot per token`。如果行数是 0，直接返回，不把空输入交给量化算子。

### 7.2 `dynamic_quant` 真的改变了数字

源码摘录，[第 1090–1094 行](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L1090-L1094)：

```python
rows = cache_2d.shape[0]
group = layout.quant_group
quantized, scale = npu_quant_ops.dynamic_quant(
    cache_2d.view(-1, group), dst_type=torch.int8
)
```

把 `rows=4`、`group=128` 代进去：4 行 × 512 个数，重新排成了 **16 组 × 128 个数**。算子看到 16 组，每组独立产生一个 scale。前四组属于第一条向量，接下来四组属于第二条向量，依此类推。没有把不同请求拼成同一个量化组。

**为什么要分组？** 假设一部分数在 `−1…1`，另一部分数在 `−100…100`。如果强迫两部分共用很粗的刻度，小数之间的差别可能全部消失。每 128 个数单独选择刻度，代价是每组多存一个 FP32。

用一把固定的示例刻度 `scale=0.125` 来理解量化和误差。这里手算的是常见的对称量化近似，真实的刻度、边界值和舍入由 NPU 算子决定，框架不在 Python 里重新算一遍。

| 原浮点数 | 除以刻度 | 取最近整数 | 乘回刻度 | 结果 |
| ---: | ---: | ---: | ---: | --- |
| −2.375 | −19 | −19 | −2.375 | 正好落在刻度上 |
| 1.03125 | 8.25 | 8 | 1.0 | 有 0.03125 的误差 |

这也是为什么“解包代码正确”和“模型精度完全不变”是两个不同问题。前者保证看懂了存进去的字节，后者还取决于这些舍入误差如何影响后续计算。

### 7.3 `.view(torch.uint8)` 只是把内存当作字节看

源码摘录，[第 1095–1105 行](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L1095-L1105)：

```python
packed_bytes = torch.cat(
    (
        quantized.reshape(rows, cache_dim).contiguous().view(torch.uint8),
        scale.to(torch.float32)
        .reshape(rows, cache_dim // group)
        .contiguous()
        .view(torch.uint8),
    ),
    dim=-1,
)
_write_dsv41_rows(buf, loc, packed_bytes.view(buf.dtype))
```

把长表达式分成两条支线，再合起来看：

| 表达式 | 形状和类型 | 每行的内容 |
| --- | --- | --- |
| `quantized.reshape(rows, cache_dim)` | `[4,512]` INT8 | 从每 4 组还原为一条 512 维量化向量 |
| 上一项 `.view(torch.uint8)` | `[4,512]` UINT8 | 同样的 512 个字节，暂时按无符号字节解释 |
| `scale.to(torch.float32).reshape(rows,4)` | `[4,4]` FP32 | 每条记录的 4 个浮点刻度 |
| 上一项 `.contiguous().view(torch.uint8)` | `[4,16]` UINT8 | 每个 FP32 拆成 4 个字节，共 `4 × 4 = 16` 字节 |
| `torch.cat((数据字节, 刻度字节), dim=-1)` | `[4,528]` UINT8 | 按最后一维拼接，每条向量后面紧跟自己的 4 个刻度 |
| `packed_bytes.view(buf.dtype)` | `[4,528]` INT8 | 恢复读算子要求的外层类型。没有重新量化，也没有把刻度变成普通整数 |

这里有两种 `view`：传入 `(-1,128)` 是**变形状**，传入 `(torch.uint8)` 是**换字节解释方式**。`scale.to(torch.uint8)` 则是**数值转换**，例如 `0.125` 会变成整数 `0`，而且原本 4 B 的浮点数只剩 1 B，结果会同时丢掉数值和格式。

继续看位置 129 对应的一行。通道编号 `450` 落在 `450 // 128 = 3` 组，即第四组，组内下标 `450 % 128 = 66`。它的整数在行内字节 450，刻度从字节 `512 + 3 × 4 = 524` 开始，读 `[524:528]`。**512 是行内的字节偏移，不是第 512 个 token。**

### 7.4 如何把四条记录放到不连续的地址

源码摘录，[_write_dsv41_rows:110–120](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L110-L120)，略去注释：

```python
rows = buf.view(-1, 1, buf.shape[-1])
slots = loc.reshape(-1).long()
values = cache.reshape(-1, 1, buf.shape[-1]).to(rows.dtype)
if values.shape[0] != slots.shape[0]:
    raise ValueError("DeepSeek-V4.1 cache write requires one slot per token")
valid = slots > 0
values = torch.where(valid[:, None, None], values, 0)
rows.index_copy_(0, slots.clamp_min(0), values)
```

1. **这里的 `rows` 已经换了含义**。上一个函数的 `rows` 是整数 4；这里是张量视图。原来的 `[6,128,1,528]` 变成 `[768,1,528]`。`rows[641,0]` 和 `buf[5,1,0]` 指向同一行。
2. `.long()` 转为用于下标的 INT64。`values` 中的 `cache` 是上一个函数已经打包的结果，形状变成 `[4,1,528]`。这一步不是把原始 BF16 向量强制转成 INT8。
3. `valid` 是一列真假值。`[:, None, None]` 让 `[4]` 变成 `[4,1,1]`。当它与 `[4,1,528]` 放在一起时，PyTorch 会把每行的一个真假值用于整行 528 个字节，这叫**广播**。
4. `torch.where(条件, 真时用的值, 假时用的值)` 对无效行选择 0。`clamp_min(0)` 把负地址改成 0，所以填充行只会往保留槽 0 写零。
5. `index_copy_` 的第一个参数 `0` 表示按第 0 维选择整行。它按 `slots` 的顺序写，等效于把第 0、1、2、3 条值分别写到第 640、641、642、512 行。结尾的 `_` 表示原地更新，因此原来的 `buf` 也随之改变。

**为什么写入用 `slots > 0`，前面判断却是 `out_loc >= page_size`？** 前者是通用写入工具，只认识传给它的有效槽和 `0/-1` 占位，不负责判断整张保留页。后者在构造压缩地址、屏蔽输出时检查的是完整池地址。别把两个条件互换，也不要误以为写入器会自动挡住保留页内所有正下标。

### CPU 实验 B：真的写到 641，再把第 450 维解出来

这个实验保留真实的 512、128、528 三个尺寸。为了能在 CPU 上运行，用简单的对称量化代替 NPU `dynamic_quant`，**不要用这个实验推断设备算子的舍入细节**。输入缩成两行，一行模拟位置 129，一行专门演示无效地址。每组首个值用来控制该组刻度。

```python
import torch

x = torch.zeros(2, 512, dtype=torch.bfloat16)
x[:, ::128] = torch.tensor([127, 63.5, 31.75, 15.875])
x[0, 450] = -2.375
x[0, 451] = 1.03125

groups = x.float().view(-1, 128)
scales = groups.abs().amax(dim=1, keepdim=True) / 127
scales = torch.where(scales > 0, scales, 1.0)
q8 = (groups / scales).round().clamp(-127, 127).to(torch.int8)
scale_rows = scales.reshape(2, 4).contiguous()
packed = torch.cat((q8.view(2, 512).view(torch.uint8),
                    scale_rows.view(torch.uint8)), dim=-1).view(torch.int8)

buf = torch.zeros(6, 128, 1, 528, dtype=torch.int8)
slots = torch.tensor([641, -1])
values = torch.where((slots > 0)[:, None, None], packed.view(2, 1, 528), 0)
buf.view(-1, 1, 528).index_copy_(0, slots.clamp_min(0), values)

row = buf[5, 1, 0]
scale_back = row[512:].contiguous().view(torch.float32)
restored = row[:512].float() * scale_back.repeat_interleave(128)
print(packed.shape, scale_back.tolist())
print(row[450].item(), row[450:451].view(torch.uint8).item())
print(x[0, 450:452].tolist(), restored[450:452].tolist())
assert torch.equal(row, packed[0])
assert torch.equal(scale_back, scale_rows[0])
assert torch.count_nonzero(buf[0]) == 0
assert restored[450].item() == -2.375
assert restored[451].item() == 1.0
```

预期输出：

```text
torch.Size([2, 528]) [1.0, 0.5, 0.25, 0.125]
-19 237
[-2.375, 1.03125] [-2.375, 1.0]
```

- `x[:, ::128]` 选中每行的 `0、128、256、384` 四个下标。`amax(dim=1, keepdim=True)` 每组取一个最大绝对值，并保留一维，以便把这个刻度广播给组内 128 个数。
- `-19` 和 `237` 是同一个字节的有符号、无符号两种解释。可用 `256 − 19 = 237` 心算。最终按 INT8 读回时仍是 `-19`。
- `repeat_interleave(128)` 把每个刻度连续复制 128 次。若误用 `repeat(128)`，得到的是四个刻度循环排列，绝大多数通道都会乘错刻度。
- 第 450 维精确还原，第 451 维有误差。若你把第二个槽从 `-1` 改成 `642`，并把最后的空页检查改为检查 `buf[5,2,0]`，就能看到第二条记录也被写入。

实验里手工解包是为了能看见结果。**生产读取不会先把整个池还原成一份同样大的 BF16 张量**，而是把打包记录、页表和候选位置交给支持这种格式的读取算子。

## 8. 从页表读回历史

### 8.1 后端为什么知道要走 C8

在编辑器里先搜 [DeepseekV4AscendAttnBackend:3065](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L3065-L3070)。它继承了 `LowRatioCompressAscendBackendMixin`。可以先把 `Mixin` 理解为一组被主类拿来用的方法。因此，在主类里看到 `self._forward_low_ratio_attention(...)`，定义却在文件前面的另一个类里，是正常的。

源码摘录，[后端初始化:3141–3146](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L3129-L3166)：

```python
self._dsv41_c8 = False
if self._dsv4_has_low_ratio:
    swa_pool = self.token_to_kv_pool.swa_kv_pool
    self._dsv41_c8 = (
        swa_pool is not None and swa_pool.layout is NPUDSV4KVLayout.V41_C8
    )
```

这里分三层提问，不要混成一个开关：

1. `_dsv4_has_low_ratio`：当前执行器处理的层中是否存在比例 1 或 2？这是原有的 V4.1 低压缩比路径判断。草稿执行器会清掉自己的压缩比列表。
2. `_dsv41_c8`：真正建出来的窗口池是不是 `V41_C8`？这是**格式判断**。同一个 A3、同一个 V4.1 模型，用户仍可以选 BF16。用窗口池来判定的前提是本方案让窗口和 C1/C2 共用同一个 A3 布局决策。
3. `compress_ratio`：当前这一层除了窗口，还要读哪一侧？这是**逐层判断**。即使这一层的比例是 0，只要主池是 C8，仍要用 C8 读窗口。

[模型调用后端 `forward`](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L4995-L5035) 后，V4.1 主模型进入 [_forward_low_ratio_attention](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2423-L2469)。它开头就判断：

```python
if self._dsv41_c8:
    return self._forward_dsv41_c8_attention(
        q, layer, forward_batch, attn_sink, compress_ratio
    )
```

注意这个 `return` 所在的位置：**先选 C8，再查 BF16 路径需要的 `kernel_metadata`**。如果顺序反过来，C8 没有准备 BF16 的算子调度表，会在还没调用自己的读取器时就被错误拦下。

### 8.2 决定窗口里有哪些位置

`fm = self.forward_metadata` 中的 `fm` 是当前批次的元数据：存位置、长度、页表、候选编号等“怎么找到数据”的信息。数值本身在 `pool` 里。为方便理解，先看如何准备 `fm.dsv41_win_sparse_indices`，再看读函数怎么消费它。

[_dsv41_window_indices:2072–2104](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2072-L2104) 对本例所有行同时计算窗口。简化写法，暂时省略无效行和缓冲区复用：

```python
offsets = torch.arange(128)
valid_len = torch.clamp(positions + 1, max=128)
window_start = positions - valid_len + 1
ids = window_start.unsqueeze(1) + offsets.unsqueeze(0)
valid = offsets.unsqueeze(0) < valid_len.unsqueeze(1)
ids = torch.where(valid, ids, -1)
```

把实验 A 的位置代进去：

| 变量 | 结果 | 为什么 |
| --- | --- | --- |
| `positions` | `[128,129,130,0]` | 请求 A 三行，请求 B 一行 |
| `positions + 1` | `[129,130,131,1]` | 位置从 0 开始，所以数量要加 1 |
| `valid_len` | `[128,128,128,1]` | 上限是窗口宽度 128 |
| `window_start` | `[1,2,3,0]` | 窗口包含当前 token。位置 129 的开头是 `129−128+1=2` |
| `ids[1]` | `[2,3,…,128,129]` | A 的第 2 条查询不能看见同一批里靠后的 130 |
| `ids[3]` | `[0,-1,…,-1]` | B 只有 1 个可见位置，其余 127 个是无效候选 |

`unsqueeze(1)` 在第 1 维加一个长度为 1 的轴。四个起点变成 `[4,1]`，128 个偏移通过 `unsqueeze(0)` 变成 `[1,128]`。相加时对每个起点都加一遍所有偏移，得到 `[4,128]`。最终再在中间插一个轴，结果为读取器要求的 `[4,1,128]`，不是 4 个请求。

**为什么不是给 A 的所有查询都用 `3…130`？** 因为在这一批内部，位置 128 还不知道 129、130 的内容。一个位置不能借助后面的答案预测自己。这条规则叫**因果性**。`seq_lens=[131,1]` 告诉算子每个请求最多有多长，不负责替每个查询选出它能看的全部位置。

### 8.3 谁产生压缩候选

阅读 [_low_ratio_index_topk:1488–1504](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1488-L1504)。有的层创建索引 K，有的层先选一批候选块，有的层在候选块内重新打分。无论如何选择，最后有这一行：

```python
setattr(fm, f"c{ratio}_topk_indices", topk)
```

`ratio=2` 时等价于 `fm.c2_topk_indices = topk`。这个 `topk` 是一批**逻辑编号**，不是 528 B 行、物理槽号或相关性分数。[A3 索引器的参数](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1723-L1736) 包含 `mask_mode=3`、`cmp_ratio`、压缩后的有效长度和需要时的 `cmp_residual_k`。本例 C2 总有效长度是 `[131//2, 1//2] = [65,0]`，未成对余量是 `[1,1]`。

第 0 行 `p=128` 时，完整 C2 记录最多只有 64 条，合法逻辑编号为 `0…63`。第 1 行 `p=129` 才允许出现编号 64。这个限制是在选择候选时保证的，**不是给 C8 阅读器一个 `[65,0]` 它就能自动知道每行的因果边界**。top-k 也不是一定返回排序好的 `0…64`，有多少合法候选和它们怎么排序是两回事。

### 8.4 读函数的前十几行在准备什么

[_forward_dsv41_c8_attention:2324–2349](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2324-L2349) 先取 Q 和长度。下面两段是源码摘录，中间省略检查。

```python
query_tokens = self._dsv41_a3_query_tokens(forward_batch)
attention_q = q if query_tokens is None else q[:query_tokens]
t, h = int(attention_q.shape[0]), int(attention_q.shape[1])
```

真实批次有时为了多设备对齐，分配的 Q 比实际查询多几行。[`_dsv41_a3_query_tokens`](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2188-L2213) 根据运行阶段决定要传给算子的行数。返回 `None` 表示不额外裁剪，不是“没有查询”。若 `t == 0`，返回和 Q 形状相同的零张量。查询不是 BF16 或缺少必要的长度信息，则直接报错。

```python
query_lens = fm.actual_seq_lengths_q_pa[1:].to(torch.int32)
kv_lens = self._dsv41_a3_kv_lengths(forward_batch).to(torch.int32)
query_rope = attention_q.new_empty((t, h, 0))
win_indices = fm.dsv41_win_sparse_indices
```

- `[1:]` 去掉累计长度的第一个 0，所以 `[0,3,4]` 变成 `[3,4]`。**不是**每个请求新增的行数 `[3,1]`，也不是历史总长 `[131,1]`。最后一项 4 应匹配查询总行数。
- 普通预填充时，`kv_lens` 是 `[131,1]`。主模型验证时从 `fm.actual_seq_lengths_kv` 读取，原因见第 10 节。
- `new_empty((t,h,0))` 沿用 Q 的设备和 dtype，结果 `[4,64,0]` 的元素数为 0。RoPE 已经做过，64 个旋转通道也已经包含在那 512 维里。读取接口不再需要一份分开的旋转尾段，这叫 **RoPE0 接口**，并不等于关掉了位置编码。
- 窗口候选是按本轮位置生成的。行数不够会报错；多出来的对齐行随后用 `[:t]` 裁掉。

### 8.5 为什么这里调用两次 `reader`

[`_dsv41_a3_c8_attention_op`](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L200-L205) 返回的是函数 `kv_quant_sparse_flash_attention` 本身。第一次写 `reader = _dsv41_a3_c8_attention_op()` 是拿到工具，第二步 `reader(...)` 才是执行计算。`@functools.cache` 缓存的是查到的函数对象，不是上一次的注意力结果。

源码摘录，[窗口调用:2350–2361](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2350-L2361)：

```python
reader = _dsv41_a3_c8_attention_op()
win_out, win_max, win_sum = reader(
    query=attention_q,
    query_rope=query_rope,
    packed_kv=pool.get_swa_buffer(layer.layer_id),
    sparse_indices=win_indices[:t],
    block_table=fm.swa_page_table.to(torch.int32),
    actual_seq_lengths_query=query_lens,
    actual_seq_lengths_kv=kv_lens,
    scale_value=layer.scaling,
    return_softmax_lse=True,
)
```

这次调用只能传**一套**缓冲区、页表和候选。`compress_ratio > 0` 时，[第 2362–2396 行](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2362-L2396) 再读一次压缩侧。把两次调用并排看，实际改变的只有下面四项：

| 参数 | 第一次：SWA | 第二次：以 C2 为例 |
| --- | --- | --- |
| `packed_kv` | 该层窗口池 `[P_w,128,1,528]` | 对应源层的 C2 池 `[P_c,64,1,528]`，不是索引池 |
| `sparse_indices` | 窗口的 `[4,1,128]` | `c2_topk_indices` 裁行并重排为 `[4,1,K]`，1017 的 top-k 上限是 512 |
| `block_table` | `swa_page_table` | `c2_page_table`，按压缩页大小解释完整页号，不能传 `c2_index_page_table` |
| `actual_seq_lengths_kv` | `[131,1]` | `[65,0]`，即 `kv_lens // 2` |

`query`、`query_rope` 和 `actual_seq_lengths_query` **不变**。即使 C2 的 KV 行数减半，当前四个位置仍要分别提问，所以输出仍有四条查询行。

> **两个 scale 不要混淆。** 行尾那 4 个 `scale` 是每条 KV 记录自己的刻度，用于把整数还原成近似浮点值。这里的 `scale_value=layer.scaling` 是给注意力点积分数用的缩放因子。前者随每条记录而变，后者由层提供；它们不能互换。

`return_softmax_lse=True` 在这个接口上让调用者拿到归一化输出、局部最大值和局部指数和三个结果。`win_out` 是 `[4,64,512]`，`win_max`、`win_sum` 是 `[1,4,64]`。前者每头有 512 个输出数，后两者每头只需要各一个统计量。

### 8.6 检查读写是否对得上

回到 A 的 `p=129`。第 5 节从写入侧算出了 SWA 槽 641 和 C2 槽 192。现在从读取侧独立算一遍：

1. 窗口候选里有逻辑位置 `129`。逻辑页 `129//128=1`，查 A 的 `swa_page_table[1]` 得到物理页 5。页内偏移 1，读 `buf[5,1,0,:]`，就是槽 `5×128+1=641`。
2. 若 C2 候选里选中了逻辑编号 `64`，C2 一页是 64 行，所以逻辑页 `64//64=1`，查 A 的 `c2_page_table[1]` 得到物理页 3。页内偏移 0，读 `buf[3,0,0,:]`，就是槽 `3×64=192`。
3. 若你误把物理槽号 `192` 直接填入稀疏候选，算子会把它当作第 193 个逻辑聚合位置。但请求 A 总共才有 65 条完整聚合，这个编号显然不合法。

这也是定位问题很有效的一招：**写入端从 `loc` 推出页和行，读取端从候选和页表算出页和行，两边必须相遇。**

## 9. 手算一次合并

现在只看一个查询、一个头、输出向量的一维。我们人为给定注意力分数，跳过前面的矩阵乘法。生产代码对每个头和每一维并行做相同的合并。

### 9.1 先看如果一次读完，正确答案是多少

一个候选的打分通常是查询和键的点积再乘 `layer.scaling`，这个尚未归一化的分数叫 **logit**。点积就是对应数字相乘再相加，例如 `[1,2]` 与 `[3,4]` 的点积是 `1×3 + 2×4 = 11`。softmax 把一组分数变成权重：先求指数 `exp(分数)`，再除以所有指数的总和。权重都是非负数，加起来是 1。

为了让例子好算，直接给出求指数之后的数字。`ln(3)` 是“代入指数函数后得到 3 的那个数”，所以 `exp(ln(3)) = 3`。

| 候选 | logit | 归一化前的权重 | 取回的这一维的值 | 对分子的贡献 |
| --- | ---: | ---: | ---: | ---: |
| 窗口候选甲 | `0` | 1 | 2 | 2 |
| 窗口候选乙 | `ln(3)` | 3 | 6 | 18 |
| 压缩候选 | `ln(2)` | 2 | 20 | 40 |
| sink | `ln(2)` | 2 | 0 | 0 |

**sink 是一项只占权重、不贡献输出值的虚拟候选。** 它让模型可以把部分注意力留空，而不是必须把所有权重分给真实候选。这里正确的结果为 `(2 + 18 + 40) / (1 + 3 + 2 + 2) = 60 / 8 = 7.5`。

但 C8 算子分两次调用。每次调用时都没有 sink 参数，并且各自已经归一化：

- 窗口返回 `(1×2 + 3×6) / (1+3) = 5`。
- 压缩侧只看到自己的候选，返回 `2×20 / 2 = 20`。
- 直接相加得到 25，取平均得到 12.5，都不是 7.5。因为单看 `5` 和 `20`，不知道两路原先分别拥有 4 份和 2 份权重，也还没把 sink 算进去。

### 9.2 `max` 和 `sum` 是怎么救回原来的权重的

计算机里，一个很大的正数取指数可能溢出。可以先将**所有分数减去相同的数**。这相当于分子与分母同除一个正数，最终比值不变。通常减去最大分数，这样最大的指数刚好是 1。

麻烦在于两次算子调用各自减了不同的最大值。它们提供的 `sum` 不是原始权重和，而是**减去该路最大分数后**的指数和。继续用上面的数字：

| 统计量 | 窗口 `ori` | 压缩 `cmp` |
| --- | ---: | ---: |
| 已归一化输出 `out` | 5 | 20 |
| 本路最大 logit | `ln(3)` | `ln(2)` |
| 本路减去最大值后的指数和 | `1/3 + 3/3 = 4/3` | `2/2 = 1` |

公共基准 `m = max(ln(3), ln(2), ln(2)) = ln(3)`，最后一个 `ln(2)` 来自 sink。把每路统计量都换到这个基准：

```text
窗口的相对权重 ori_w = exp(ln(3) − ln(3)) × (4/3) = 4/3
压缩的相对权重 cmp_w = exp(ln(2) − ln(3)) × 1     = 2/3
sink 的相对权重      = exp(ln(2) − ln(3))         = 2/3

分子 numer = 5 × (4/3) + 20 × (2/3) = 20
分母 denom = 4/3 + 2/3 + 2/3 = 8/3
最终输出   = 20 / (8/3) = 7.5
```

这就是代码里 `exp(局部最大值 - 公共最大值) * 局部指数和` 的来源。它把分别归一化的两路放回同一把尺子上。只需要两个小统计量，不必把每条候选的分数重新取回来算一遍。

### 9.3 对回 `_combine_dsv41_c8_sides` 的每一个变量

打开 [ascend_dsv4_backend.py:2245–2314](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2245-L2314)。这个函数虽然定义在读取器前面，实际是两路读取之后才调用。窗口在调用处叫 `win_*`，传入合并函数时叫 `ori_*`，它们是同一份结果。

| 行号 | 关键代码 | 它在保护什么 |
| --- | --- | --- |
| 2263–2274 | `stats_max.shape != (1,t,h)` | 统计量应为每条查询、每个头各一个数。如果把 `T` 和 `H` 颠倒，广播可能把别的头的权重用过来 |
| 2275–2281 | `valid = stats_sum[0] > 0` | `[0]` 去掉最前面的单例维，得到 `[T,H]`。靠指数和判断是否为空，不能用最大值是否为 0 判断 |
| 2276–2280 | `torch.where(valid, ..., -inf)` 的等价逻辑 | 空路不参与最大值比较，即使空路最大值字段里碰巧有很大的数字 |
| 2283–2295 | `torch.maximum(...)` | 先比较窗口和每个头的 sink，若有压缩侧，再比较压缩最大值。公共基准包含 sink |
| 2296–2300 | `ori_w`、`numer`、`denom` | 还原窗口在公共基准下的相对权重，初始化分子和分母 |
| 2301–2306 | `cmp_w` | 有压缩侧才加上它；不能直接在分子上加 `cmp_out` |
| 2307–2308 | `denom = denom + torch.exp(sink_max - m)` | sink 只加到总分母一次，不能每路算一次 |
| 2309–2314 | `clamp_min`、`torch.where`、`.to(ori_out.dtype)` | 防止除以 0，分母不为正时选择零值。权重和累加用 FP32，最后回到原输出类型 BF16 |

把源码第 2301–2308 行中计算 `cmp_w` 的细节暂时折起来，注意剩下几行的缩进：

```python
if cmp_out is not None:
    cmp_w = ...
    numer = numer + cmp_out.to(fp32) * cmp_w.unsqueeze(-1)
    denom = denom + cmp_w
sink_max = sinks.to(fp32).reshape(1, h)
denom = denom + torch.exp(sink_max - m)
```

压缩侧只在 `if` 内累加，最后两行在这个条件之外。`cmp_w` 是 `[T,H]`，`unsqueeze(-1)` 后变为 `[T,H,1]`，这样同一个查询头的 512 个通道都乘同一份权重。`sinks` 的 `[1,H]` 则让每个头的 sink 跨查询行复用。

**三个容易漏掉的边界：**

- `ratio=0`：压缩侧根本没调用，`cmp_out is None`。仍要把 sink 加到窗口的分母里。
- `ratio=2`、请求 B 只有一个位置：整个批次调用了压缩读取，但 B 没有完整配对，B 这一行的 `cmp_sum` 为 0，压缩权重必须是 0。**“整路不存在”和“这一行暂时为空”不同。**
- 没有传 `attn_sink`：这条 C8 路径的 [_dsv41_attention_sinks](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2234-L2242) 会补一个每头为 0 的浮点张量。零 logit 在原始尺度对应 `exp(0)=1`，不是完全去掉 sink。两路都为空且 sink 有限时，分子为 0，结果仍为 0。

### CPU 实验 C：让两种计算互相检验

这一段用 PyTorch 的 `softmax` 直接算一次，再只用分路返回的三个量算一次。为了突出公式，采用 FP32 标量，不模拟算子输出转 BF16 时的额外舍入。

```python
import torch

logits = torch.tensor([1.0, 3.0, 2.0, 2.0]).log()
values = torch.tensor([2.0, 6.0, 20.0, 0.0])
direct = (logits.softmax(dim=0) * values).sum()


def side(scores, v):
    local_max = scores.max()
    weights = (scores - local_max).exp()
    return (weights * v).sum() / weights.sum(), local_max, weights.sum()


win, wm, ws = side(logits[:2], values[:2])
cmp, cm, cs = side(logits[2:3], values[2:3])
sink = logits[3]
m = torch.stack([wm, cm, sink]).max()
ww = (wm - m).exp() * ws
cw = (cm - m).exp() * cs
merged = (win * ww + cmp * cw) / (ww + cw + (sink - m).exp())
print(round(win.item(), 2), round(cmp.item(), 2))
print(round(direct.item(), 2), round(merged.item(), 2))
torch.testing.assert_close(merged, direct)
assert round(merged.item(), 2) == 7.5
```

预期第一行是 `5.0 20.0`，第二行是 `7.5 7.5`。可以只删掉 `merged` 分母里的 `(sink - m).exp()` 再试，断言就会失败。这样你知道断言在防什么，而不仅是看到它变绿。

### 9.4 最后把结果还给模型

源码摘录，[第 2414–2421 行](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2414-L2421)：

```python
live = (
    forward_batch.out_cache_loc.reshape(-1)[: attention_q.shape[0]]
    >= self.page_size
)
attn_out = attn_out.masked_fill(~live[:, None, None], 0)
if attn_out.shape[0] < q.shape[0]:
    attn_out = F.pad(attn_out, (0, 0, 0, 0, 0, q.shape[0] - attn_out.shape[0]))
return attn_out
```

这里有两个不同的问题：

1. **已经参与计算，但不是真实请求的行**：`live` 是有效标志，`~` 表示取反。用 `masked_fill` 将无效行的所有头、所有通道置零。例如 `[385,0]` 得到 `[True,False]`，只有第二行被清零。
2. **因为对齐，先前没有送入算子的行**：若原 `q` 有 6 行，实际只送了 4 行，返回前还要补 2 行零。`F.pad` 从最后一维往前读，三个数对依次是通道左右、头左右、查询行前后；`(0,0, 0,0, 0,2)` 只在查询维尾部加两行。

`attn_out` 回到模型后还会选择本地查询头并执行输出投影，见 [deepseek_v4.py:3076–3094](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/models/deepseek_v4.py#L3076-L3094)。到这一步，位置 129 的一行从写入到读取就讲完了：**对外还是 512 维的浮点结果，改变的是中间缓存如何保存和取回。**

## 10. 图回放和投机验证

### 10.1 为什么第一次读得对，第二次却可能读错

前几节讲的是一次前向计算。推理服务还要为下一批输入重复很多次。你会在代码里看到三个阶段：

| 术语 | 发生了什么 | C8 需要注意什么 |
| --- | --- | --- |
| Prefill，预填充 | 处理用户输入，可以一次处理多条新位置，也可以把长输入切成多个块 | 每条查询只能看到自己之前及当前位置；未配对的 C2 状态要保留到下一块 |
| Decode，解码 | 普通自回归生成通常每个活跃请求每步处理一条新位置 | 窗口不断往前滑，上一轮正确的候选，本轮未必正确 |
| Verify，验证 | 开启投机后，目标模型同时检查草稿提出的多个位置 | 一条请求对应多行查询；同一批里的较早位置也不能看到未来 |

这些是模型的**计算阶段**。另有一组概念描述计算如何提交给设备：

- **Eager，普通执行**：本轮由程序逐步安排设备操作。
- **Capture，捕获**：把一批固定形状的操作及其使用的缓冲区地址记录下来。把这份可重复执行的记录称为 NPU 图。
- **Replay，回放**：给原来的缓冲区填入新数据，让设备再次执行记录好的操作。目的之一是减少每步重复下发操作的开销。

例子：上一轮处理 `p=129`，窗口候选是 `2…129`。下一轮处理 `p=130`，正确候选应为 `3…130`。两轮形状都是 `[1,1,128]`，所以只看形状、只看“图捕获成功”都发现不了用错上一轮索引的问题。

### 10.2 为什么 C8 返回空字典，却仍要写窗口缓冲

源码摘录，[_dsv41_attention_kernel_metadata:2127–2132](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2124-L2141)，略去注释：

```python
if not is_npu_arch35():
    if self._dsv41_c8:
        self._dsv41_window_indices(forward_batch)
        return {}
```

这里的 `{}` 与第 3 节返回的 `{}` 含义不同。本函数返回的是给某些注意力算子使用的**专用调度表**。BF16 用 `sparse_flash_mla_metadata` 构造表；C8 的 `reader` 直接接收候选和页表，不读它。因此无需返回这类调度表。

但 `self._dsv41_window_indices(forward_batch)` 这一句仍然做了事。它通过 `copy_` 将本轮候选和长度写进 `fm`。可以把 `fm` 想成一本工作簿，函数已经把数字填在工作簿上，最后返回“没有附加文件”。

| 跟到哪里 | 在哪里定位 | 在这一站观察什么 |
| --- | --- | --- |
| 普通执行 | [_compute_kernel_metadata:4849](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L4849-L4859) | 两个字典之间的 `\|` 是字典合并。A3 的[索引元数据函数](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1845-L1853)也不需要生成专用表，但索引器本身仍然要算 top-k |
| 捕获 | [_init_dsv41_graph_metadata:2732](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2732-L2758) | 先创建窗口索引和长度缓冲，**再**在 C8 条件下提前返回。若将 `return` 提前到分配之前，图就没有可用的窗口缓冲了 |
| 回放更新压缩地址 | [_refresh_graph_dsv41_1d:2912](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2912-L2948) | 普通解码回放还会重新计算第 5 节的配对条件和槽号，保留固定容量、更新内容 |
| 回放更新窗口 | [_refresh_graph_kernel_metadata:4467](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L4467-L4479) | 暂时使用本轮的 `ctx.fm` 调用同一个入口；`finally` 保证即使发生异常也恢复之前的 `self.forward_metadata` |

### CPU 实验 D：为什么 `copy_` 和 `=` 不等价

这不是 NPU 图模拟器，只演示另一个对象已经拿住旧缓冲区时，替换名字和更新原内容的区别。为方便打印，窗口宽度缩为 4。

```python
import torch

indices = torch.tensor([126, 127, 128, 129])
held_by_reader = indices
new_ids = torch.tensor([127, 128, 129, 130])

indices = new_ids
print(held_by_reader.tolist())
assert held_by_reader.data_ptr() != indices.data_ptr()

indices = held_by_reader
old_address = indices.data_ptr()
indices.copy_(new_ids)
print(held_by_reader.tolist())
assert indices.data_ptr() == old_address
assert held_by_reader[-1].item() == 130
```

第一行输出 `[126, 127, 128, 129]`，第二行输出 `[127, 128, 129, 130]`。`data_ptr()` 返回第一个元素的地址。第一次只把变量 `indices` 指向了另一块内存，读者还拿着旧对象。第二次改写旧对象里的内容，读者才能看到新数据。生产图还需要保持形状、步幅和执行顺序，不能靠这个小实验代替上机验证。

### 10.3 DSpark 的 3、5、6 分别是什么意思

把 DSpark 想成先有人写一段草稿，再交给主模型检查。**主模型**又叫 target，负责验证候选；**草稿模型**又叫 draft，负责提出候选。它们各自有缓存、读取算子和执行器。

| 数字 | 在这份 1017 配置里的意思 | 影响 |
| ---: | --- | --- |
| 3 | 草稿有 3 个阶段 | 算容量时，每个窗口位置需要预留 3 条草稿 BF16 行 |
| 5 | `--speculative-dspark-block-size 5`，每轮提出 5 个候选 | 一次草稿块有 5 个查询位置，不是草稿有 5 层 |
| 6 | 主模型除候选外还有 1 个额外位置 | 静态验证每请求按 6 行组织；第 1 个候选被拒绝时不保证输出 6 个 token |

比如取两条请求，当前固定宽度验证需要 `2 × 6 = 12` 行，查询累计边界为 `[0,6,12]`，送给 C8 读取器的是 `[6,12]`。第 8 节的 `query_tokens` 此时按批量和验证宽度计算，而不是简单等于请求数 2。

主模型验证时还要区分两种长度：`forward_batch.seq_lens` 可只包含已经确认的历史，`fm.actual_seq_lengths_kv` 已包含本次参与验证的查询行。读取器需要足够大的地址范围，不能把新写的候选误挡在外面；具体每个查询允许看哪里，再由窗口和压缩候选索引约束。

**草稿走另一条路：**

1. [草稿池构建:2431–2456](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/mem_cache/kv_cache_configurator.py#L2431-L2456) 不给草稿配置压缩源层，并固定 `npu_window_generation="v4"`。因此用户给主模型选择 `int8` 不会让草稿按 C8 读。
2. [草稿块索引:3355–3389](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L3355-L3389) 和主模型逐行因果窗口不同。草稿内部可见已确认的窗口和整个新草稿块。最多 `128+5=133` 个位置，[按 128 对齐](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L117-L119) 后索引宽度为 256。这个 256 是索引个数，不是缓存行字节数。
3. [草稿元数据和 `_forward_swa`:5057–5098](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L5057-L5098) 仍调用 BF16 注意力。于是主模型不需要 `SparseFlashMlaMetadata`，不代表整个服务都不会再调用它。

**一个日志阅读练习：** 如果生成 96 个 token，`spec_verify_ct=16`，平均每轮输出 `96/16=6` 个 token，即 `spec_accept_length=6`。额外的 1 个位置计入长度，不计入草稿候选的接受率。不能说“模型每轮猜对了 6 个草稿 token”。

这里讲解的是实机使用的静态验证。代码中还有其他布局分支，见[后端能力校验](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L3240-L3270)。能通过参数校验，不等于本轮已做同等实机验收。

## 11. 从行宽算到显存

这一节回到启动阶段。我们把它放在最后，是因为看懂写入和草稿之后，才容易理解为什么要改两个名叫 `pool_configurator.py` 的文件。

### 11.1 第一个文件定价，第二个文件算用量

**NPU 文件** [hardware_backend/npu/dsv4/dsv4_pool_configurator.py:30–46](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_pool_configurator.py#L30-L46) 负责问清楚每一种物理记录多大。看下面两个表达式：

- `dict.fromkeys((0, *stage_ratios))`：把窗口比例 0 和当前阶段的所有层比例放在一起，按键去重。例如输入包含 `[0,2,2,1,1]`，只需为 0、2、1 分别问一次行宽。这个去重只为了查单价，不会把真实的层数减掉。
- `self._npu_kv_row_bytes[ratio] = dim * dtype.itemsize`：把元素个数乘每个元素的字节数，按比例存入字典。对这份 C8 模型，结果相当于 `{0:528, 1:528, 2:528}`。这并不表示三种池有同样多的行。

**共享文件** [model_executor/pool_configurator.py:1557–1561](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/model_executor/pool_configurator.py#L1557-L1561) 负责算需要多少条记录。`stage_owner_layers` 只收集实际拥有压缩缓存的源层，规则见 [collect_sources_by_ratio](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L110-L131)。这里不能按“有多少层使用压缩侧”收费，同一份压缩记录被多层读也只存一份。

这份模型里 `kv_source_layer_ids=[2,8,14,20]`，其中 2、8、14 是 C2，20 是 C1。若有 100 个完整位置，1 个 C1 源层需要 100 行，3 个 C2 源层各要 50 行，总计 `100+3×50=250` 行。平均每个完整位置是 `2.5` 行，是均摊成本，并不是存半条记录。

### 11.2 为什么改主模型，还要改草稿预算

看 [第 1720–1747 行](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/model_executor/pool_configurator.py#L1720-L1747) 和 [第 1867–1913 行](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/model_executor/pool_configurator.py#L1867-L1913)。在本次 A3 静态部署中：

- `_npu_a3_v41` 负责描述这一组硬件和模型采用的索引、草稿和状态规则，不能再用旧名字 `_npu_low_ratio_bf16` 让人以为它表示“主缓存一定是 BF16”。
- `self._npu_dspark_draft_layers` 在启用 DSpark 时从草稿阶段数取得 3，关闭时为 0。`_npu_dspark_draft_swa_bytes_per_token()` 明确从 `V4_BF16.kv_info(...)` 取得 `512 × 2 = 1024 B`。
- `self._draft_kv_priced_exactly = True` 表示草稿已单独计入，后面不要再用通用比例额外放大一次。

假设当前有一个窗口槽，下面是两种写法的**算术差异**，先不乘窗口容量比例：

```text
旧的共同单价，在 BF16 下恰好正确： (40 + 3) × 1024 = 44032 B
如果 C8 仍然照搬共同单价：         (40 + 3) ×  528 = 22704 B
正确的 C8 窗口和草稿预算：         40 × 528 + 3 × 1024 = 24192 B
每个窗口槽会少算：               24192 − 22704 = 1488 B
```

因此 [NPU 预留页逻辑](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_pool_configurator.py#L51-L83) 也要修改，否则光一张 128 行的窗口保留页就会少算 `1488 × 128 = 190464 B`。容量错误不一定马上报错，可能等到草稿建池、图捕获或长请求时才暴露。

### 11.3 用日志反推自己算得对不对

在 [压缩单价](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/model_executor/pool_configurator.py#L1915-L1922) 和 [完整 token 单价](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/model_executor/pool_configurator.py#L1962-L1971) 中还要考虑两件事：

- `--swa-full-tokens-ratio 0.7` 是窗口池容量与完整容量的比例，不是说每次只看 `128 × 0.7` 个位置。
- 每个压缩源层的主记录旁还要计入一条 `128 × 2 = 256 B` 的 BF16 索引 K。它不因为主记录量化而减少一半。C2 未配对状态则在[固定预算函数](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/model_executor/pool_configurator.py#L2055-L2076)里按请求和环形缓冲区另计，不属于下表的每 token 可变项。

| 本轮 1017 配置 | BF16 主 KV | INT8 主 KV |
| --- | ---: | ---: |
| 窗口与草稿均摊 | `0.7 × 44032 = 30822.4 B` | `0.7 × 24192 = 16934.4 B` |
| 压缩主记录与索引均摊 | `2.5 × (1024+256) = 3200 B` | `2.5 × (528+256) = 1960 B` |
| 相加，对应日志 `bytes_per_full_token` | **34022.4 B** | **18894.4 B** |

单行节省 `(1024−528)/1024 = 48.44%`。每完整 token 的可变项节省 `(34022.4−18894.4)/34022.4 = 44.46%`。相同的 `163840` token 容量下，DP0 建图后可用显存由 10.91 GB 变成 13.17 GB，多出 2.26 GB。**单行、按模型配置均摊的缓存、整台设备的剩余显存，是三件不同的事。** 进一步的页面舍入与对照见[显存预算](memory_budget.md)。

## 12. 跟着测试读源码

### 12.1 先读短用例，再看完整类

单元测试里常用 `patch` 暂时替换一个函数，用 `SimpleNamespace` 把几个需要的字段装进简化对象。这样即便没有 NPU，也能检查框架传给算子的参数，以及拿到返回值后如何处理。读测试时先找三个东西：输入怎么构造、被测函数是哪句、最后断言了什么。

**用例一：为什么打包测试里几乎都是数字 7？**

看 [test_npu_dsv4_memory_pool.py:812–848](https://github.com/kyrotiko/sglang/blob/48cc843e34/test/registered/unit/npu/dsv4/test_npu_dsv4_memory_pool.py#L812-L848)。它输入两行 512 维向量，把真 `dynamic_quant` 替换成一个测试函数：这个函数检查收到 `[8,128]`，然后故意返回全是 7 的整数和 8 个不同的刻度。这样就能专注于验证：

1. 两行是不是拆成了 8 组？输入量化器前是不是 BF16？
2. 选中一行后，前 512 个 INT8 是不是全等于 7？
3. 后 16 个字节按 FP32 解释，是不是第一行自己的 `[1.0,1.5,2.0,2.5]`？
4. 无效槽 0 是不是被清零？

这里人工构造了每页 4 行、槽号 `[3,0]` 的微型缓冲区，只测散写工具。它不是实机页分配示例，更不是说真实请求可以占用保留页。真实量化算子的数值正确性另由[设备算子测试](../validation/a3_operator_probe_2026-12-18.md)检查。

**用例二：不启动读算子，如何知道代码真的读了两次？**

看 [test_npu_dsv41_low_ratio_backend.py:1433–1560](https://github.com/kyrotiko/sglang/blob/48cc843e34/test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py#L1433-L1560)。测试的 `reader(**kwargs)` 每次先执行 `calls.append(kwargs)`，把参数保存下来。第一次返回全为 2 的输出，第二次返回全为 6 的输出，并同时给出各自 `max`、`sum`。

- `self.assertEqual(len(calls), 2)` 检查调用次数；`win, cmp = calls` 再分开检查两组实参。
- `self.assertIs(kwargs["packed_kv"], expected_kv)` 检查用的就是预期的那块缓冲区。只比较数值不够，因为两个测试缓冲区可能碰巧全是 0。
- 两个请求的完整长度 `[5,6]`，C2 必须得到 `[2,3]`。若误用向上取整，第一条请求会多看到一条尚未形成的压缩记录。
- 测试最后按头分别计算期望值，检查不同 sink 能否产生不同的正确结果。它不会真的根据那组模拟页表访问设备内存，因此不是一次端到端的地址正确性验证。

**用例三：怎样证明没有偷偷走回旧的 BF16 算子？**

看 [TestC8GraphMetadata:2877–2938](https://github.com/kyrotiko/sglang/blob/48cc843e34/test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py#L2877-L2938)。测试把 BF16 的元数据调用替换成“一调用就报错”的对象，分别执行建图初始化、普通元数据准备和回放刷新。它一边确认旧函数没被调用，一边检查新窗口索引确实有正确内容，例如位置 3 对应 `[0,1,2,3]` 和 124 个 `-1`。只验证“没报错”不够，因为完全忘记生成新索引也可能不报错。

### 12.2 到真实仓库动手走一次

先在 **`sglang` 的功能工作树根目录**确认版本。`git show` 和 `git diff` 只查看内容，不切换分支或修改文件。`@@` 是一段差异的开头，左边 `-` 表示旧代码，右边 `+` 表示新代码。

```bash
git log -1 --oneline
git diff --stat c6e55fd03b 48cc843e34
git diff c6e55fd03b 48cc843e34 -- python/sglang/srt/arg_groups/overrides.py
git grep -n '_write_dsv41_c8_rows' 48cc843e34 -- python/sglang/srt
git grep -n '_forward_dsv41_c8_attention' 48cc843e34 -- python/sglang/srt
```

**推荐的第一个练习**：在差异中找到 `if view.device == "npu"` 变成 `elif view.device == "npu"` 的位置。用第 3 节的三个输入各走一次。读懂那个 `elif` 后，再去读量化写入器，比从五千多行的后端文件第一行往下读容易得多。

以下命令适用于已配置好 SGLang 测试依赖和 NPU mock 的 CPU 开发环境。只有普通 PyTorch 时，先运行前面的 A、B、C、D 实验即可。下面按文件分进程，避免不同 NPU 测试的模拟模块相互影响。

```bash
set -e
u=test/registered/unit
python3 -m pytest -q -p no:cacheprovider --disable-warnings --tb=short \
    "$u/server_args/test_server_args.py::TestDeepseekV4KvCacheDtype" \
    "$u/server_args/test_server_args.py::TestInt8KvCacheCompatibility::test_v41_c8_needs_the_512_dim_latent_and_bf16_dtype"
python3 -m pytest -q -p no:cacheprovider --disable-warnings --tb=short \
    "$u/npu/dsv4/test_npu_dsv4_memory_pool.py::TestC8Writes"
python3 -m pytest -q -p no:cacheprovider --disable-warnings --tb=short \
    "$u/npu/attention/test_npu_dsv41_low_ratio_backend.py::TestLowRatioC8Attention" \
    "$u/npu/attention/test_npu_dsv41_low_ratio_backend.py::TestLowRatioC8Combine" \
    "$u/npu/attention/test_npu_dsv41_low_ratio_backend.py::TestC8GraphMetadata"
python3 -m pytest -q -p no:cacheprovider --disable-warnings --tb=short \
    "$u/npu/attention/test_npu_ascend_dsv4_backend_unit.py::TestBackendInit::test_v41_c8_pool_layout_selects_the_c8_reader_on_a3"
python3 -m pytest -q -p no:cacheprovider --disable-warnings --tb=short \
    "$u/model_executor/test_pool_configurator.py::TestDSV4LowRatioBudget" -k c8
python3 -m pytest -q -p no:cacheprovider --disable-warnings --tb=short \
    "$u/npu/test_npu_kv_capability.py" -k test_a_v41_draft_keeps_its_bf16_compute_dtype
```

`::` 让 pytest 定位到某个测试类或方法；`-k` 只挑名称匹配的用例。这个版本六条命令分别通过 `3、3、9、1、3、1` 项，共 **20 项**，是[更大范围 CPU 回归](../validation/acceptance_plan.md)的子集，不能相加。`deselected` 表示其他测试没有被选中，不代表失败。

### 12.3 把手算的数字再送回真实框架

为了确认教学例子不是另一套自说自话的实现，整理本文时还在 CPU 测试环境中用 `48cc843e34` 的实际函数核对了相同输入：

| 教程里的输入 | 对照的生产函数 | 实际得到的结果 |
| --- | --- | --- |
| 实验 A 的 `pos` 和 `full`，比例 2 | `_dsv41_ratio_row_values` | `keep=[False,True,False,False]`，有效配对起点 128，槽 192 |
| 实验 A 的四条查询，窗口 128 | `_dsv41_window_indices` | 长度为 `[128,128,128,1]`，A 的位置 129 恰好读 `2…129`，B 除位置 0 外均为 `-1` |
| 实验 B 的两行输入、槽号、量化整数与刻度 | `set_swa_buffer` → `_write_dsv41_c8_rows` | 只替换量化算子，让它返回实验 B 的整数和刻度。框架产生的整个 `[6,128,1,528]` 缓冲区与实验结果逐字节一致 |
| 实验 C 的两路输出、最大值、指数和与 sink | `_combine_dsv41_c8_sides` | 返回 BF16 的 `7.5`，与一次性计算的结果相同 |

### 12.4 每一层测试能证明什么

| 证据 | 能说明 | 不能单独说明 |
| --- | --- | --- |
| 实验 A–D | 地址、字节、公式和原地写入这些概念能算通 | 真实 NPU 算子符合协议 |
| 上述 CPU 单测 | 生产函数的分派、形状、异常和合并符合预期 | NPU 平台实际建图和回放正确 |
| [215 的算子实测](../validation/a3_operator_probe_2026-12-18.md) | 给定相同的已量化记录和合法索引，读取器和稠密参考吻合 | 未量化模型与量化模型的答案一定相同 |
| [单机服务回归](../validation/a3_e2e_result_2026-12-19.md) | 真实请求可走分块、前缀缓存、投机和图回放 | 任意任务上精度无损，或吞吐一定变快 |
| [EvalScope 全量对照](../validation/evalscope_accuracy_2026-12-19.md) | 给定题集和采样条件下的实测正确率差异 | 单轮随机采样里的每一道分歧都能归因于某行代码 |

## 13. 自测与排查

### 13.1 不看前文，试着回答这六个问题

1. 如果把 `--dtype` 也改成 `int8`，能否再省一半 KV 显存？
2. A 的位置 130 会产生第 66 条 C2 记录吗？新一条记录何时出现？
3. 通道 450 的刻度从第几个字节开始读？为什么不是从 450 开始？
4. `fm.kernel_metadata` 是空字典，是否说明窗口索引没有生成？
5. 两路各返回一个归一化向量，还缺什么才能正确合并？
6. 看到调用 `SparseFlashMlaMetadata`，是否一定说明 C8 没有生效？

<details>
<summary>展开答案与应该回看的函数</summary>

1. 不能。本路径要求 BF16 计算输入和 Q，主缓存的 528 B 布局不会因为改变计算精度而再次减半。看 `handle_int8_kv_cache_compatibility`。
2. 不会。位置 130 是下一对的第一条，已有 `131//2=65` 条完整记录。位置 131 才形成第 66 条，逻辑编号为 65。看 `_dsv41_ratio_row_values`。
3. 从偏移 524 开始读 4 B。450 是量化整数自己的位置，第四组的刻度是 `512 + (450//128) × 4`。看 `_write_dsv41_c8_rows`。
4. 不能这样判断。C8 不需要 BF16 专用调度表，但要更新 `fm.dsv41_win_sparse_indices`。看 `_dsv41_attention_kernel_metadata`。
5. 每一路的最大分数和局部指数和，还要知道当前头的 sink。看 `_combine_dsv41_c8_sides`，试着重新算出 7.5。
6. 不一定。先判断调用来自主模型还是草稿。草稿保留 BF16，本来就会走自己的元数据和注意力算子。看 `_dsv41_a3_draft_kernel_metadata`。

</details>

### 13.2 遇到问题，下一步读哪行

| 现象 | 第一个检查点 | 如何缩小范围 |
| --- | --- | --- |
| 传了 `int8`，实际仍是 `bfloat16` | `overrides.py:1144–1171` | 先确认实际导入的 `sglang` 路径和提交，再看架构名、`model_type`、`view.device` 与返回的修改项 |
| `row expects 528` | `dsv4_memory_pool.py:1065–1075` | 对照 `buf.shape[-1]`、`buf.dtype`、`pool.layout`。报的是目标缓冲区，不是量化输入 |
| `expects input last dim 512` | `dsv4_memory_pool.py:1075–1080` | 检查是否误把 128 维索引向量或已打包的 528 B 行送去二次量化 |
| `one slot per token` | `dsv4_memory_pool.py:1081–1089` | 同时看 `cache_2d.shape[0]` 和 `loc.numel()`；C2 尤其要对照聚合后行序和填充槽 |
| 找不到 `c2_topk_indices` | `ascend_dsv4_backend.py:2363–2375` | 向前查第 1504 行谁写入了字段，检查源层是否先执行。不要用一组零索引掩盖缺失 |
| 首轮正常，回放后读到旧位置 | `ascend_dsv4_backend.py:2091–2104,4467–4479` | 比较两轮窗口首尾、页表、长度、有效行，确认应复用的地址没变、应变化的内容真的改变 |
| CPU Engram 场景草稿建图报 `507018` | [启动故障的同机对照](../analysis/hccl_aicpu_507018.md) | 分清 BF16 元数据调用与 C8 读取，核对 HCCL 预热顺序。纯 C8 提交不包含那份独立预热补丁 |

定位时优先在 CPU 单测或普通执行里观察 `shape`、`dtype` 和调用参数。不要为了打印数值就在 NPU 捕获区插入 `.cpu()`、`.item()` 或 `.tolist()`；这些操作可能要求设备与主机同步，干扰原本要观察的行为。

### 13.3 用一句话把整个改动讲给别人

在 A3 的 V4.1 上，**主模型**把已旋转的 512 维向量分成 4 组量化，每行连同刻度共 528 B；**写入器**按物理槽存，**索引器**提供逻辑候选，**读取器**通过页表找回记录，分路计算后只加一次 sink；**规划器**按真实行宽收费，保留 BF16 的索引和草稿不跟着降价。

如果你能从 `p=129` 独立算出窗口槽 641、C2 槽 192，再从候选编号反查回这两个槽，并解释两路为什么合成 7.5，就已经掌握了这次修改中最容易出错的部分。
