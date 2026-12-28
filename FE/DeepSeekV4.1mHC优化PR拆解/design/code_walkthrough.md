# DeepSeek V4.1 的 mHC 代码走读 · 从四条残差流到 77 次融合

[打开离线动画和源码摘录](../learn/dsv41-mhc-code-walkthrough.html) · [特性总览](../README.md) · [32 核实测记录](../validation/a5_mega_mhc_20261224.md) · [28 核对照](../validation/a5_mhc_post1_20261223.md)

先在 `deepseek_v4_mhc.py:942` 停一下。Attention 刚算完，为什么返回的对象里会同时有 `pre` 和另一组包含 `pre` 的 `stats`？

```python
return HcState(updated, pre, HcNormed(normalized), stats)
```

假设当前是第 0 层的 Attention，即 A0，后面紧跟本层的专家网络 M0。`pre` 来自 **A0**，用来把更新后的四条流合成 M0 的输入。`stats[0]` 来自 **M0**，要等 M0 做完，才用来合成再下一个输入。两个变量相差一个子层。把这个时间差弄清楚，就能读懂为什么融合要读下一组权重，哪里可以少调一次算子，哪里必须停下来。

> **版本和读法**　2026-12-25，按 `perf/npu-dsv41-mhc` 本地剥离 NPU MXFP8 handoff 后的 8 文件补丁走读，比较基线为 `ec69c20498`。`2d6b89baf4` 是剥离前的提交。下文行号指本地剥离版，文件名简写见末尾索引。动画内置这一版的带行号源码，可脱离源码仓阅读。12 月 24 日的 32 核实测使用另一棵树，详见第 9 节。

## 0. 先跟一个 token 走一遍

一次 `forward` 是模型针对当前一批输入执行一次前向计算。一个请求可能分块处理长提示词（Prefill），随后多次生成新 token（Decode）。每一次前向经过模型入口和出口各一次。下面只跟踪其中一个 token 的一行数据，忽略并行调度细节。

- **一行**指一个 token 此时的特征向量。`T` 是当前处理的行数，`H` 是一行的特征数。Flash-1017 的 `H=5120`。一次请求有 64K 输入，命中前缀缓存后，当前参与计算的行数可以只有 6558。
- **残差**是子层计算前保留下来的信息。普通残差可以写作 `下一份状态 = 旧状态 + 子层输出`。mHC（manifold-constrained hyper-connections）在这里保留四条向量，允许它们重新混合，也允许新输出按不同权重写入四条流。四条流属于同一个 token。
- **一层**含两个子层。Attention 让当前位置结合上下文，FFN 对每行特征做进一步变换，这里由混合专家网络 MoE 执行。记为 `A0 → M0 → A1 → M1 → … → A39 → M39`。图和代码都从 0 编号。下文公式里的 `i` 数**子层**，`ℓ` 数完整层，Aℓ 对应 `i=2ℓ`，Mℓ 对应 `i=2ℓ+1`。
- **边界**是上一个子层输出到下一个子层取得输入之间的工作。一次 kernel 是设备执行一次算子内核。Mega-mHC 把这个位置上的多次计算放到一个内核里。Attention 和 MoE 本体仍各自运行。

```text
一次 forward
  入口         embedding [T,H] ── expand ──► R₀ [T,4,H]
  第 0 层      四流 → 合成单流 → A0 → 写回四流 → 合成单流 → M0 → 写回四流
  第 1 层      Engram 改写四流 → A1 前准备 → A1 → … → M1 → …
  第 2～39 层  依次执行，进入第 14 层时也有 Engram
  出口         四流 + M39 的 pre → tail 合成单流 → 最终 RMSNorm → 输出头
```

先看动画第 1～5 幕，再把第 4 幕从 32 核切到 28 核。第二遍只盯着 `state.input` 和 `state.stats`，观察下一次 `combine()` 各读了什么。

## 1. 先分清权重、每行系数和状态

### 模型加载时固定的参数

`deepseek_v4.py:648–662,3482–3519,3549–3572` 为 A 和 M 分别创建参数并绑定到两个 `HcSubLayer`。`attn_hc` 搭配 `input_layernorm`，`ffn_hc` 搭配 `post_attention_layernorm`。名字里的 `post_attention` 说明它在 Attention 之后执行，也正是 **FFN 的输入归一化**。

| 对象 | Flash-1017 的形状 | 怎样读 |
| --- | --- | --- |
| `R = state.residual` | `[T,4,5120]`，BF16 | 4 条随子层更新的残差流 |
| `hc.fn` | `[24,20480]`，FP32 | 每行展开为 `4×5120` 个数，投影出 `4+4+16` 个分量 |
| `hc.scale`、`hc.base` | `[3]`、`[24]`，FP32 | 三组缩放和逐分量偏置，用于生成系数 |
| `pre_i` | `[T,4]`，FP32 | 四条流合成**下一个**子层单流输入的权重 |
| `post_i` | `[T,4]`，FP32 | 当前 `y_i` 写入每条新流的权重 |
| `comb_i` | `[T,4,4]`，FP32 | 旧流 `j` 对新流 `k` 的贡献，索引顺序为 `[j,k]` |
| `x_i`、`y_i` | `[T,5120]`，此处为 BF16 | 子层主体的输入和输出 |

BF16 和 FP32 是分别用 16 和 32 位表示浮点数的格式。`fn`、`scale`、`base` 是模型学习到的参数。`stats=(pre, post, comb)` 是用这组参数**针对眼前的残差逐行计算**的结果，这里的 stats 与 profiling 统计无关。

### 一行数据的四步公式

只写一行，省略 token 下标。`R_i[j]` 是第 `j` 条长向量，`pre` 和 `post` 的每一项都是标量。

```text
① (pre_i, post_i, comb_i) = MixStats(R_i, fn_i, scale_i, base_i)
② mixed_i = Σⱼ pre_(i−1)[j] · R_i[j]        x_i = RMSNorm_i(mixed_i)
③ y_i = Attention_i(x_i) 或 MoE_i(x_i)
④ R_(i+1)[k] = Σⱼ comb_i[j,k] · R_i[j] + post_i[k] · y_i
```

① 和 ② 都能从进入子层时已有的数据开始算。① 的输入来自四流，② 里的权重由上一次提供。① 的 `post_i`、`comb_i` 在④消费，`pre_i` 在下一次②消费。这就是 `hc_pre_from_prev_sublayer`，也叫 shifted pre-mix。首个子层用 `[1,0,0,0]` 代替缺失的前一组，最后一组 `pre` 在出口消费。

`MixStats` 代表对残差做投影、归一化和系数变换。可以把 Sinkhorn 理解成反复按行、按列归一化一张非负的 4×4 表，让每行、每列的总和都接近 1，限制旧流在反复混合时被放大。本配置迭代 20 次。这个约束针对 `comb`，不能据此假设四个 `pre` 永远加起来等于 1。RMSNorm 则针对一整行特征，近似写成 `z / sqrt(mean(z²) + ε) * weight`，它与生成系数时的归一化有不同的输入和用途。

## 2. 入口之前，先看下一组权重怎么找

`deepseek_v4.py:3496–3509` 在 shifted 模式下关闭了假设“本次生成、本次使用 pre”的旧融合。新路径走独立的 `_post_fusion`。跟踪下一组参数时分三次看。

1. **装载或重载权重**。`deepseek_v4.py:5745–5750` 先刷新每层缓存，再 `layer.bind_next(...)`。`deepseek_v4_platform_stage.py:126–142` 用 `object.__setattr__` 保存后继引用，避免 PyTorch 把下一层当成本层的子模块重复注册。末层、类型不匹配、下一层含 Engram 时不建立跨层连接。
2. **首次 forward**。`deepseek_v4_platform_stage.py:244–267` 的 `_init_boundaries()` 在权重处理完成后构造描述对象。`local_boundary` 面向本层 FFN，带 `self.ffn_hc`。`next_boundary` 面向后继 Attention，带 `self._next_layer.attn_hc`。重新加载时缓存失效，下一次按新权重构造。
3. **每次 forward**。`:167–172` 根据当前批次取普通或 `extend=True` 的描述。`deepseek_v4_mhc.py:311–337` 的 `make_boundary()` 已把归一化能否一并执行记录为 `norm_fusable`。运行时还要检查设备和行数。

| 当前输出 | `next` 来自哪里 | 融合时读哪组参数 |
| --- | --- | --- |
| A0 → M0 | 第 0 层 `local_boundary` | M0 的 `fn/scale/base` 和第 0 层 `post_attention_layernorm.weight` |
| M0 → A1 | `None` | 先让 Engram 改完残差，A1 再读自己的参数 |
| M1 → A2 | 第 1 层 `next_boundary` | A2 的 `fn/scale/base` 和第 2 层 `input_layernorm.weight` |
| M39 → 出口 | `None` | 最后一组 `pre` 交给 tail，无下一子层的系数要预测 |

## 3. 在模型里找到第一条流

从 `DeepseekV4Model._forward_impl` 往下走。以下为**控制流简写**，只保留这次 NPU 主模型非空路径，省略并行调度、可选采集和其他平台。

```python
# deepseek_v4.py:4906–4937,5000–5024,4497–4502,4646–4667,4706–4727
hidden_states = expand(embed_tokens(input_ids))            # [T,H] → [T,4,H]
state = mhc.HcState(hidden_states)
for layer in layers:
    if layer.engram is not None:
        state = state.with_residual(layer.engram(state.residual, ...))
    state = layer.forward_hc_pre_from_prev(state=state, ...)
return state.residual, state.pre, tail
```

- 首次展开把同一向量放到四个位置，随后各条流会因不同的 `post` 和 `comb` 分化。这里的 `expand` 是教学简称，源码实际调 `expand_to_mhc_fwd` 或 `hc_broadcast`。
- `:5002,5015` 选择 `_forward_layers_hc_pre_from_prev`。这条主循环要求单个流水线阶段、没有 LayerNorm 的序列并行，且不走两批重叠路径。`:4498` 的 `fused_step` 是 HIP 分支，跟 NPU 时看 `:4706`。
- `deepseek_v4_platform_stage.py:242` 的真实代码只有 `return run_ffn_hc(run_attn_hc(state))`。从内层调用先读 A0，再把它返回的整个 `HcState` 交给 M0。

### 第一次 combine 到底做了几件事

`deepseek_v4_mhc.py:545–572` 先检查是否已经有 `HcNormed`。初次没有，走 `_combine()`。下面是 NPU 路径的两行原码。

```python
mixed, state.stats = _model_ops.mhc.pre_with_stats(hc, x, apply_pre)
return norm(mixed)
```

这里局部的 `x` 是四流残差。继续到 `hardware_backend/npu/dsv4/dsv4_mhc.py:22–50`。`previous_pre=None` 时创建 FP32 的首流选择器，传 `pre_mix=previous_pre, return_pre=True`。普通调用沿用算子默认选择 `auto`。底层返回 `mixed, post_mix, comb, pre`，适配层重排成 `mixed, (pre, post_mix, comb)`。`mixed` 再归一化得到 A0 的单流输入，A0 自己的三元组留给写回。空行数在适配层直接返回空张量，避免调用非空内核。

### 何时能清掉状态

`deepseek_v4_platform_stage.py:183–210,215–240` 先取 `residual` 引用，执行 `combine()`，再保存 `precomputed = state.stats`，最后 `state.release()`。次序不能颠倒，普通路径会在 `combine` 内填充 `stats`。`release()` 将原对象的四个字段清空，以免上一层调用栈长期引用大张量。局部变量仍持有写回需要的残差和系数，所以不会在此处清零设备内存。

`self.self_attn` 或 `_run_moe_ffn_dp_sync` 接收单流，得到 `y`。普通张量输出经 `run_attn_post` 的 `:1026–1027` 或 `run_moe_post` 的 `:1100–1101` 进入 `_post_fusion`。`_compute_triplet` 在 `:749–750` 发现 `precomputed` 就直接返回。源码里还有涉及通信的特殊返回类型，读本例时只需跟踪普通张量分支。

## 4. 同一条 A0 → M0 边界，两种执行顺序

| 时刻 | 分步执行 | Mega-mHC 命中 |
| --- | --- | --- |
| A0 刚返回 `y` | 用 A0 的 `post/comb` 更新残差 | 一次调用，完成左列这三行的工作 |
| 准备 M0 | 用 A0 的 `pre` 合流，同时从更新后的 `R` 预测 M0 的三元组 | 同一次调用 |
| 得到 M0 输入 | 用 M0 的权重做 RMSNorm | 同一次调用 |
| 执行 M0 | 运行专家网络 | 运行同一个专家网络 |

**分步。** `deepseek_v4_mhc.py:996` 返回 `HcState(post(cfg, y, residual, post_mix, comb), pre)`。在本例 950 上，`dsv4_mhc.py:61–63` 调 `torch.ops.cann_ops_transformer.mhc_post`。下一次 `combine()` 执行第 3 节的两行。`post_torch` 是读公式和做 CPU 测试的好入口，不能据此推断 950 热路径执行了那段 Python 矩阵乘。

**融合。** `deepseek_v4_mhc.py:919–942` 把当前输出、旧残差、当前系数和下一组参数交给 `kernels/ops/layernorm/mhc_mega.py:10–81`。注意调用者的 `y` 到这个函数里改名为 `x`。下面只摘关键实参，省略项以注释标出。

```python
# mhc_mega.py:52–80，当前子层刚结束，正准备下一子层
deep_gemm.mega_mhc(
    x=x, residual=residual,
    shifted_prev_mix=pre.unsqueeze(-1),
    post_mix=post.unsqueeze(-1), comb_res_mix=comb,
    fn=fn, mix_scales=scale, mix_bases=base,
    # ... 归一化、Sinkhorn 等参数
    rmsnorm_weight=weight,
    # ...
    new_residual=updated, new_prev_mix=next_pre,
    new_post_mix=next_post, new_comb_res_mix=next_comb,
    y_bf16=normalized,
    # ... 共享封装保留的可选输出
)
```

`shifted_prev_mix` 的“上一组”以接收方 **M0** 为参照，所以放 A0 的 `pre`。`unsqueeze(-1)` 把 `[T,4]` 变成内核要求的 `[T,4,1]`。`next_pre` 和 `next_post` 在返回时去掉末维，回到 `[T,4]`。一次调用有三类成果，更新后的四流、M0 的归一化单流、M0 的三元组。

| `HcState` 字段 | A0 分步写回后 | A0 融合写回后 | M0 怎样消费 |
| --- | --- | --- | --- |
| `streams`，通过 `residual` 取出 | `R₁` | `R₁` | 保存局部引用，留给 M0 的 post |
| `pre` | `pre_A0` | `pre_A0` | 分步用它合流，融合已用过 |
| `input` | `None` | `HcNormed(x_M0)` | `combine` 直接返回 `.rows`，跳过重复合流和 norm |
| `stats` | `None` | `(pre_M0, post_M0, comb_M0)` | 分步在 `combine` 填入，融合直接取现成值 |

这也解释了为什么只加一个 kernel 调用还不够。下游还要认得 `HcNormed` 并复用系数，否则会重新计算已完成的工作。主线已有这套状态协议，本次让满足条件的 NPU 使用它。

## 5. 手算一个通道，验证矩阵方向

[打开可编辑实验](../learn/dsv41-mhc-code-walkthrough.html#lab)。下例取中间某个子层的一行、一个通道，数值只用于教学。把子层输出 `y=2` 和三组系数视为已知。真实 RMSNorm 需要整行 5120 个通道，因此手算只报归一化前的数值。

```text
R = [2, 4, 6, 8]                 previous_pre = [.5, .25, .25, 0]
pre = [.1, .2, .3, .4]           post = [.5, 1, 1.5, .25]
             新 0   新 1   新 2   新 3
旧 0         .75    .25     0      0
旧 1          0     .75    .25     0
旧 2          0      0     .75    .25
旧 3         .25     0      0     .75
```

1. 当前 `mixed = 2×.5 + 4×.25 + 6×.25 + 8×0 = 3.5`。若提前用当前刚生成的 `pre`，会算成 `6`。
2. 新流 0 收集矩阵**第 0 列**。旧流贡献 `2×.75 + 8×.25 = 3.5`，再加 `post[0]×y = 1`，得到 `4.5`。误读成第 0 行会得到 `3.5`，差异来自把旧流 3 换成了旧流 1。
3. 四个新值为 `[4.5, 5.5, 8.5, 8]`。这时轮到新 `pre` 上场，下一次 `mixed = .45 + 1.1 + 2.55 + 3.2 = 7.3`。

以下是只用 Python 标准功能的可运行小实验。把 `C[j][k]` 交换成 `C[k][j]`，检查哪条断言会失败。

```python
R = [2, 4, 6, 8]
previous_pre = [.5, .25, .25, 0]
pre, post, y = [.1, .2, .3, .4], [.5, 1, 1.5, .25], 2
C = [[.75, .25, 0, 0], [0, .75, .25, 0], [0, 0, .75, .25], [.25, 0, 0, .75]]

def mix(weights, values):
    return sum(w * v for w, v in zip(weights, values))

updated = [sum(C[j][k] * R[j] for j in range(4)) + post[k] * y for k in range(4)]
assert mix(previous_pre, R) == 3.5
assert updated == [4.5, 5.5, 8.5, 8]
assert abs(mix(pre, updated) - 7.3) < 1e-6
print(mix(previous_pre, R), updated, mix(pre, updated))
```

## 6. 为什么留下三次单独的 pre 和三次 post

[打开 40 层地图](../learn/dsv41-mhc-code-walkthrough.html#map)。Flash-1017 有两个 Engram 模块，它们会查取额外信息并在进入 Attention 前改写残差。`bind_next()` 提前断开相应连接，主循环 `deepseek_v4.py:4646–4667` 真正执行改写。`HcState.with_residual()` 在 `deepseek_v4_mhc.py:243–246` 返回 `HcState(residual, self.pre)`。新残差仍然需要上一组流权重，但原先依据旧残差预测的 `stats` 和 `input` 都失效了。

```text
        独立 pre + norm            独立 post
段一    A0  ───── 1 次融合 ─────── M0     → Engram[1]
段二    A1  ──── 25 次融合 ─────── M13    → Engram[14]
段三    A14 ──── 51 次融合 ─────── M39    → tail
```

每段 `n` 个子层有 `n−1` 个相邻边界，三段共有 `80−3=77` 个。换一个角度，层内有 40 个 A→M，跨层有 39 个 M→A，扣掉 M0→A1、M13→A14 两个断点，得到 `40+39−2=77`。M39 原本就没有后继，不能再扣一次。A1→M1 和 A14→M14 仍能融合。

按本次 profiling 口径，仅统计 `MhcPreSinkhornV2`、与它相邻匹配的 `RmsNorm`、`MhcPost` 和 Mega。分步为 `80×3=240` 次，全部可用边界融合后为 `77+3×3=86` 次。每个 Mega 对应一个 post、一个下一子层 pre 和一次配套 norm。最终输出的 `self.norm`、Attention、专家和通信均不计入这 86 次。

## 7. 哪些条件会改走普通路径

| 决策位置 | 要满足的条件 | 不满足时的表现 |
| --- | --- | --- |
| `deepseek_v4.py:4913–4937` 入口 | NPU、shifted、4 流、`T≥2048`、BF16、末维是 128 倍数、连续、可获取算子 | `hc_broadcast` |
| `deepseek_v4_mhc.py:325–332` 下一组 norm | 不提前 cast、无 `variance_size_override`、权重为连续 BF16 `[5120]` | `norm_fusable=False`，这个边界不调用 Mega |
| `:757–782` 算子能力 | 没有 CP Prefill、4 流、H=5120、关闭批次不变模式、arch35、可调用的 `deep_gemm.mega_mhc`、`get_num_sms()==32` | 普通 NPU 路径。探测捕获 `ImportError/AttributeError/OSError/RuntimeError` |
| `:899–906` 本次调用 | 有 `next` 和 `next.hc`、norm 可融合、上述能力满足、`T>0`。NPU 允许 `extend=False` | 非空本例分步写回，空行按空张量路径处理 |
| `deepseek_v4.py:5101–5141` 出口 | shifted、NPU、4 流、非空、连续 BF16、算子和 `last_pre` 均存在 | `mhc_combine`，随后仍执行最终 `self.norm` |

CP Prefill 指把同一段上下文拆给多卡处理。批次不变模式要求结果不因组批方式改变。arch35 是代码对 Ascend 950 架构的判断，另有 AI 核数限制。已验证的算子包在 28 核设备执行非空 Mega 调用时也会拒绝。32 核仅满足其中一个条件。`SGLANG_OPT_DSV41_MEGA_MHC_PREFILL` 的检查在 NPU 分支返回之后。框架允许 NPU Decode 进入判断，历史吞吐数据只覆盖指定 Prefill 场景。

`dsv41_tile_kernels.py:13–28` 为首尾单独检查 arch35、`tile_kernels`、`tilelang` 和 `tilelang.ascend`，缓存查找结果。找到算子时日志有 `DSV41_TILE_KERNELS=...`，实际执行次数看 trace。缺入口和尾部算子不妨碍可用的 Mega，反过来也一样。探测时缺依赖和执行时内核报错是两种情况，代码没有承诺吞掉任意运行时错误。`2048` 只管 expand，旧 1202 实验里的 `8192` 门槛不在当前路径。

`tail` 容易混淆。主循环返回的 `tail` 对象可描述后段只保留哪些行，`state.take_rows()` 按行同步选择残差、`pre`、已归一化输入和 stats。优化表里说的 **tail 算子** 是把最后四流沿流维合成单流，使用 M39 的 `last_pre`。行选择和流合并沿不同的维度进行。

## 8. 可选的 DSpark 草稿路径

DSpark 是推测解码中的草稿模型。它先提出候选 token，再由主模型验证。`environ.py:1537` 新增的 `SGLANG_NPU_DSPARK_MEGA_MHC` 默认关闭。主模型 A0→M0 无需打开它。

- `deepseek_v4_dspark.py:810–815,1000–1022` 在开启开关、shifted、NPU、arch35 时启用草稿状态传递。首次使用时按 stage 构建本级 FFN 和下一级 Attention 描述，最后一级后继为 `None`。真正调用 Mega 仍由共享检查决定。
- `:1024–1038` 用 `(device, 向上取整的 2 的幂容量)` 缓存不可变的入口选择器。例如 5 行和 7 行复用容量为 8 的张量，各自截取所需行。保留旧桶，已捕获的图可能仍引用其地址。图捕获期间若没有对应桶就返回 `None`，让普通入口处理首流。
- `:1051–1063` 把 `HcState` 交给 `deepseek_v4_platform_stage.py:608–670`。`forward_with_mhc_state()` 在有后继描述时复用 `run_attn_post/run_moe_post`，没有描述时普通写回。重载时 `deepseek_v4_dspark.py:1241–1245` 刷新各 stage 并丢弃旧边界缓存。入口选择器与权重无关。

本地补丁保留 BF16 状态，未引入 NPU MXFP8 handoff、专用 `stage/take` 或 packed QKV 消费端。共享封装还保留原来其他后端使用的 `y_fp8` 等可选参数。要查 1202 的后续设计可单独看[依赖文档](dependency_contracts.md)。

## 9. 对着 trace 验证，别把局部时间当整机吞吐

[在动画里对照原图](../learn/dsv41-mhc-code-walkthrough.html#profile) · [实际测试条件和原始路径](../validation/a5_mega_mhc_20261224.md)

**历史样本**　2026-12-24，Flash-1017，Ascend 950 的 32 核版本，8 卡，`735a02ceeb` 和同基线上的 10 文件补丁。该补丁已移除强制 `torch_native`，仍含未命中的 handoff 生产者。两组每卡 `DynamicMxQuant` 均为 218。此后本地移除 handoff，8 文件版尚未在 A5 重测。

| 每卡新增行数 | 主线边界总时长 | 当日补丁边界总时长 | 其中 Mega | 节省 |
| --- | ---: | ---: | ---: | ---: |
| 6558 | 45.715 ms | 19.544 ms | 17.815 ms | 26.171 ms，57.25% |
| 13184 | 91.133 ms | 38.268 ms | 34.842 ms | 52.865 ms，58.01% |

先在每张卡上累加相关 kernel 的时间，再取 8 张卡的中位数。设备 0 截图的 `Total Time(μs)` 是单卡同类内核的累计值，已经包含 `Count` 次调用。若只把截图里的 pre 和 post 相加，还少了配套 norm。分析时按流、先后顺序和形状识别配套 norm。逐卡应有 `独立 pre 数 + Mega 数 = 独立 post 数 + Mega 数 = 配套 norm 数 + Mega 数 = 80`。

同轮 AISBench 正式测试使用 65536 输入、输出 1、并发 32，实际前缀命中约 89.9971%。两组各成功 128/128，官方稳态窗口各 96 条。总输入吞吐 `288937.62 → 298615.58 token/s`（+3.35%），稳态 `382653.84 → 398615.01 token/s`（+4.17%），稳态首 token 延迟中位数 `5759.6 → 5539.9 ms`。边界累计时间只涵盖部分计算。Attention、MoE、跨卡通信、排队和负载均衡仍花时间，且计算与通信可重叠。不能用 `57.25%` 推算整机提速。

测试期间允许其他小作业并跑，可用 KV 池不同。正式两组输入文本有差异，逐请求对齐的是另采的 profiling。这是一轮特定场景的性能观察，未覆盖 DSpark、模型精度或所有 Decode 配置。28 核旧实验中强制 `torch_native` 的稳态吞吐比当时主线低 33.27%，恢复 `auto` 后差 −0.07%，所以普通路径保留主线选择逻辑。

## 10. 打断点和做回归

源码以 SGLang 仓库根为起点，表里 `models/`、`hardware_backend/` 和 `environ.py` 均相对 `python/sglang/srt/`。行号漂移时用函数名搜索。[离线源码浏览器](../learn/dsv41-mhc-code-walkthrough.html#source) 可按调用顺序查看原始行。

| 文件与行号 | 在这里观察什么 | 本地补丁的角色 |
| --- | --- | --- |
| `models/deepseek_v4.py:4906,5015,4497,4667,4706,5101,5141` | 模型入口、循环、Engram、出口 | 改动在首尾算子选择，循环为阅读上下文 |
| `models/deepseek_v4_platform_stage.py:126,157,186,217,242,244,608` | 后继、两个子层、草稿状态 | 主模型已有边界，草稿增加状态传递 |
| `models/deepseek_v4_mhc.py:207,311,545,740,757,887,942,996` | 状态、合流、系数、分派、两个返回点 | 增加 NPU 能力判断和非 extend 入口 |
| `hardware_backend/npu/dsv4/dsv4_mhc.py:22,53,80` | `pre_with_stats`、`post`、`post_torch` | 主线已有普通实现，保持原样 |
| `python/sglang/kernels/ops/layernorm/mhc_mega.py:38,52,81` | 延迟导入、传参、三个返回值 | 复用共享封装，未在这里重写设备内核 |
| `hardware_backend/npu/dsv41_tile_kernels.py:14,25` | 可选依赖和日志 | 新增首尾算子查找 |
| `models/deepseek_v4_dspark.py:810,1000,1024,1051,1241`、`environ.py:1537` | 草稿开关、入口、边界、重载 | 可选草稿路径 |
| `test/registered/unit/npu/dsv4/test_npu_dsv4_mhc.py:18,37,67` | 写回公式、设备能力、旧 pre 和默认选择 | 后两个是新增回归用例 |

在已配置 SGLang 的 CPU 测试环境，从源码仓根执行最小相关文件。

```bash
python3 -m pytest -q test/registered/unit/npu/dsv4/test_npu_dsv4_mhc.py
```

用例替换外部算子入口来验证分派和数据含义，真实设备能否运行、精度和吞吐要另外验证。剥离版的 70 个 CPU 测试覆盖 10 个相关测试文件，以上单文件只含 3 个测试。

**走读结束前试着回答**　如果 A0 的 `pre` 和 M0 的 `pre` 互换，手算里的哪个值会变？如果下一层有 Engram，`with_residual()` 留下什么？如果 32 核设备只处理 8 行，哪条路径确定不会走？可在[自测区](../learn/dsv41-mhc-code-walkthrough.html#quiz)逐题核对。
