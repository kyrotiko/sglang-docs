# A3 DeepSeek-V4.1 `--kv-cache-dtype int8`（W4A8C8）适配设计方案

基线：`sglang@main`（`025d7e90dd`）、`sgl-kernel-npu@main`（`0abed04`）、`refs/ops-transformer`（`2eb5038daf`，2026-11-12）。

> 配套新手图解：[A3 DeepSeek-V4.1 KV Cache INT8（W4A8C8）学习页](../../learn/dsv41-a3-c8-kv-cache-viz.html)

## 0. 结论摘要与参数说明

### 0.1 `--kv-cache-dtype` 是什么

`--kv-cache-dtype` 选择 **KV cache 的存储/读取精度与布局**，与权重/激活量化（W4A8/W8A8）独立：

- `auto` / `bf16` / `bfloat16`：当前 V4.1 NPU 的实际行为（BF16 行）；
- `fp8_e4m3` 等：CUDA/其他平台的 KV 量化格式；
- `int8`：Ascend NPU 上的 **C8（8-bit cache）packed INT8 记录**。仓库现有实现是为 DSA 模型在 A3（arch22）上提供的：
  - capability：`python/sglang/srt/hardware_backend/npu/kv_capability.py:78-102`（`main_kv_packed=True`、`main_kv_scale_dtype=fp32`）；
  - 写入：`python/sglang/srt/hardware_backend/npu/memory_pool_npu.py:47`（`pack_dsa_quant_kv_cache`，`dynamic_quant` 按 128 维 tile 量化 + FP32 scale 拼接）；
  - 读取：`python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:2228-2241`（RoPE0 528 B 记录直接调 `kv_quant_sparse_flash_attention`）；
  - 参数入口校验：`python/sglang/srt/arg_groups/kv_cache_hook.py:184`（当前只放行 DSA 模型）。
- 仓库中 DSV4/V4.1 的 A3 主 KV 都还是 BF16；V4.1 A5 的量化主 KV 是 `V41_SWA_FP8`（544 B）+ `V41_CMP_FP4`（320 B）。现有 `--kv-cache-dtype int8` 的 packed INT8 读写代码和 V4.1 的 layout/writer/configurator 结构可直接复用。

### 0.2 当前 V4.1 为什么不能传 `--kv-cache-dtype int8`

1. `python/sglang/srt/arg_groups/kv_cache_hook.py:184` 的 `handle_int8_kv_cache_compatibility` 要求 `is_deepseek_dsa(hf_config)`；V4.1 的 `DeepseekV4ForCausalLM` 不在 `_DSA_ARCHITECTURES` 中（`configs/model_config.py:236-272`），直接报 “not a DSA model”。
2. `python/sglang/srt/arg_groups/overrides.py:1134` 的 `_deepseek_v4_kv_cache_dtype` 在 NPU 上无条件把 `kv_cache_dtype` 改成 `bfloat16`，即使显式传了 `int8` 也会被静默覆盖。

### 0.3 需求 `W4A8C8` 的落点

- **W4A8**：权重 W4、激活 A8，V4.1 A3 模型路径已支持，不在本方案范围。
- **C8**：KV cache 8-bit，即 `--kv-cache-dtype int8`。本方案把 **A3 V4.1 主 KV（SWA + C1/C2）** 适配为 C8 INT8 packed 记录：
  - 每行 512 个 latent（448 nope + 64 rope，已做完 RoPE）量化为 INT8，按 128 维分组配 4 个 FP32 scale，加 16 B scale 后共 **528 B/行**（记录布局与 DSA RoPE0 C8 一致）；
  - BF16 1024 B/行 → 528 B/行，主 KV 访存/占用约减半（SWA 每层每 token；C1/C2 每压缩 token，C2 均摊还需除以 ratio）；
  - 查询 Q 保持 BF16，不量化；indexer cache 本期保持 BF16（与 `--kv-cache-dtype` 解耦，见 §7）。
- 读取复用 **`kv_quant_sparse_flash_attention`** 的 arch22 INT8 RoPE0 模式（sgl-kernel-npu 已有算子与 wrapper，无新增算子需求）；V4.1 采用 window + compressed 两路调用再用 online-softmax 合并（含 attention sink）。

---

## 1. 现状梳理

### 1.1 V4.1 A3 主 KV 链路

| 环节 | 位置（`sglang/`） | 现状 |
| --- | --- | --- |
| 参数解析/校验 | `arg_groups/overrides.py:1134`；`arg_groups/kv_cache_hook.py:184`；`arg_groups/fields/model.py:277` | NPU 强制 `bfloat16`；`int8` 仅 DSA |
| 布局定义 | `hardware_backend/npu/dsv4/dsv4_kv_layout.py:25`（`NPUDSV4KVLayout`）、`:81`（`kv_info`） | A3 V4.1 为 `V41_BF16` → `(512, bf16)` = 1024 B/行 |
| SWA/C1/C2 池 | `hardware_backend/npu/dsv4/dsv4_memory_pool.py:126`（`DSV41NPUSingleKVPool`）、`:507`（`_make_kv_pool`）、`:925`（`set_swa_buffer`）、`:1072`（`set_compress_buffer`） | `create_buffer` 按 layout 生成 PA_ND `[pages, page_size, 1, 512]` bf16；写入走 `_write_dsv41_bf16_rows`（`:113`） |
| 配置容量 | `hardware_backend/npu/dsv4/dsv4_pool_configurator.py:14`；`model_executor/pool_configurator.py:1484` | 从 layout 算 row bytes（1024）、padding、DSpark draft 预算 |
| attention 读取 | `hardware_backend/npu/attention/ascend_dsv4_backend.py:2230`（`_forward_low_ratio_attention`）、`:2063`（`_dsv41_window_indices`）、`:2115`（`_dsv41_attention_kernel_metadata`）、`:2490`（`_init_dsv41_graph_metadata`）、`:4263`（`_refresh_graph_kernel_metadata`） | A3 调 BF16 `sparse_flash_mla`（带 `ori_mask_mode=4`/`cmp_sparse_indices`/`sinks`），metadata 为 `sparse_flash_mla_metadata` |
| Compressor 写回 | `ascend_dsv4_backend.py:1389`（`_low_ratio_compress`） | 产出 post-RoPE BF16 latent 后 `set_compress_buffer(..., None, False)` |
| PD/HiCache | `mem_cache/deepseek_v4_memory_pool.py:1533/1573`（`paged_buffer_info`）；`mem_cache/hybrid_cache/hybrid_pool_assembler.py:892` | 按 `DSV4PagedBufferInfo` 的 page bytes / `pa_nd` 字节搬运 |

### 1.2 可直接复用的代码（`--kv-cache-dtype int8` / C8 既有实现）

| 能力 | 位置 | 可复用点 |
| --- | --- | --- |
| INT8 per-128-tile 量化 + 记录打包 | `hardware_backend/npu/memory_pool_npu.py:47-68`（`pack_dsa_quant_kv_cache`） | `dynamic_quant(latent.reshape(-1, 128), dst_type=torch.int8)` 得 INT8 latent + FP32 scales；拼 `[int8 latent bytes | fp32 scales bytes]`；V4.1 RoPE0 记录去掉 rope 段即可得 528 B |
| C8 记录读取（arch22） | `hardware_backend/npu/attention/ascend_backend.py:2228-2241`；`sgl-kernel-npu/.../operators/attention/kv_quant_sparse_flash_attention.py`；`csrc/attention/sparse_flash_attention/torch_adapter.cpp:268` | `kv_quant_sparse_flash_attention(query, query_rope, packed_kv, sparse_indices, block_table, actual_seq_lengths_query, actual_seq_lengths_kv, scale_value, return_softmax_lse=True)`，A3 INT8，528 B RoPE0 路径已实现并有 NPUGraph replay 用例（`sgl-kernel-npu/tests/python/operators/attention/test_kv_quant_sparse_flash_attention.py:153`） |
| 参数解析与能力开关 | `arg_groups/kv_cache_hook.py:184`；`mem_cache/kv_cache_dtype.py:145/186`；`model_executor/pool_configurator.py:1601` | `--kv-cache-dtype int8` → `torch.int8`；draft worker 自动回落 model dtype（BF16）；布局/容量从统一 layout 几何推导 |
| V4.1 量化 layout 接入模式（A5） | `dsv4_kv_layout.py`（`V41_SWA_FP8`/`V41_CMP_FP4`）；`dsv4_memory_pool.py:925/991/1072`（按 layout 选 writer）；`ascend_dsv4_backend.py:2230`（按 generation/arch 选 attention 元数据与算子） | A3 C8 按同一扩展点新增 layout + writer + attention 分支，A5/V4/BF16 路径不动 |

> 说明：当前 DSV4（V4）和 V4.1 的 A3 主 KV 都是 BF16，V4 在 A3 上是 “LI cache INT8 + 主 KV BF16（C16）”；本方案复用的是仓库现有 `--kv-cache-dtype int8`（C8 packed INT8）的读写链路，以及 V4.1 A5 量化 KV 的布局/写回结构。

---

## 2. 可用算子与契约

### 2.1 `kv_quant_sparse_flash_attention`（sgl-kernel-npu，arch22 已封装）

- 输入：`query` BF16 `[T,H,512]`、`query_rope` BF16 `[T,H,0]`（RoPE0）、`packed_kv` INT8 `[pages,page_size,1,528]`、`sparse_indices` INT32 `[T,1,K]`（尾部 `-1` padding）、`block_table` INT32 `[B,max_pages]`、`actual_seq_lengths_query` INT32 `[B]`（**无前导 0 的前缀和**）、`actual_seq_lengths_kv` INT32 `[B]`、`scale_value` float、`return_softmax_lse=True`。
- 输出：`attention_out` BF16 `[T,H,512]`、`softmax_max` FP32 `[1,T,H]`、`softmax_sum` FP32 `[1,T,H]`。空选择（全 `-1`）行返回 out/max/sum 全 0。
- 布局：query 为 TND、KV 为 `PA_BSND`；`page_size` 为 16 的倍数、≤1024（V4.1 的 SWA/C1 page 128、C2 page 64 等满足）；A2/A3 上 `packed_kv` 为 `torch.int8`；H 支持 1–64 或 128（V4.1 本地 head 数 ≤64）。
- 记录语义：`latent[d] = BF16(FP32(int8[d]) * scale[d // 128])`；latent 乘法 FP32，结果 BF16 后参与 attention；`logit = (dot(query, latent) + dot(query_rope, rope)) * scale_value`。RoPE0 时 `query_rope` 末维为 0，记录仅 512 B 量化 latent + 16 B FP32 scales（偏移 512 起 4 个 fp32）。
- **无 `sinks` 参数**（sgl-kernel-npu torch wrapper / `torch_adapter.cpp:268`），attention sink 需在两路合并时按等价公式计入（§3.3）。
- 已具备 NPUGraph capture/replay 测试（`test_kv_quant_sparse_flash_attention_rope0_graph_replay`）；`dynamic_quant` 也是 V4 C4 A3 epilog 在录图内使用的算子，量化+打包+scatter 可保持 capture-safe。

### 2.2 V4.1 映射到 RoPE0 528 B 记录的说明

V4.1 的 KV latent 是 512 维（448 nope + 64 rope），模型在写入前已对最后 64 维执行 RoPE（`_low_ratio_compress`、`_forward_prepare` 中 `Dsv4NpuRoPE.apply_rotary_mul_inplace`），查询 Q 同样为 roped 后的 BF16 `[T,H,512]`。因此：

- 把 512 维整体按 128 维一组量化（4 scales），作为 RoPE0 记录的 512 B latent；`query_rope` 传空；
- `dot(Q_512, dequant(KV_512))` 等价于 V4.1 的 512 维 latent attention 点积（rope 通道已包含在 512 维内），不需要拆出 64 维 BF16 rope；
- 量化在 RMSNorm + RoPE 之后执行，与 A5 V4.1（全 512 维量化）语义一致；A3 INT8 的组大小固定 128（记录契约/`tile_size=128`）。

### 2.3 两路 attention 与合并

V4.1 每层 attention 由两路组成：SWA 窗口（`swa_kv_pool` / `swa_page_table`，显式滑动窗口索引）+ 压缩 top-k（`c{ratio}_kv_pool` / `c{ratio}_page_table` / `c{ratio}_topk_indices`）。`kv_quant_sparse_flash_attention` 单次只接受一套 `packed_kv`/`block_table`/`sparse_indices`，因此：

1. 对 SWA 路调用一次，得到 `(out_w, max_w, sum_w)`；
2. 当 `compress_ratio > 0` 时对压缩路调用一次，得到 `(out_c, max_c, sum_c)`；
3. 用两路返回的 `softmax_max/softmax_sum` 做 online-softmax 合并，并把 `attn_sink` 计入一次总分母（§3.3）。`compress_ratio == 0` 的层只做单路（仍可复用同一合并函数加 sink）。

---

## 3. 方案设计

### 3.1 数据格式与布局

- 在 `dsv4_kv_layout.py` 的 `NPUDSV4KVLayout` 新增成员（暂命名 `V41_C8`，注释写明 A3 C8 INT8 packed 记录）：
  - `kv_info(nope_dim, rope_dim)`：要求 `head = nope_dim + rope_dim == 512` 且 `head % 128 == 0`，返回 `(head + (head // 128) * 4, torch.int8)` = `(528, torch.int8)`；行内布局为 `[512 int8 latent | 4 fp32 scales]`；
  - 该 layout 只用于 A3 V4.1 的 SWA 和 C1/C2 池（ratio 0/1/2），不用于 V4、A5 或 indexer 池；`quant_group/quant_mode/row_alignment` 增加占位映射（由专门 writer 处理，不走 `kv_compress_epilog_v2`）；`is_compressed` 保持 False。
- 布局解析集中到 `dsv4_kv_layout.py` 的单一 resolver（输入：`is_arch35`、是否 V4.1、请求的 kv cache dtype），由 `DSV4NPUTokenToKVPool._window_kv_layout`/`compressed_kv_layout` 和 `DSV4NPUPoolConfigurator` 共用，避免两处各写一套分支导致几何漂移。
- 池几何：`DSV41NPUSingleKVPool.create_buffer` 走 layout 生成 `torch.zeros(npu_num_pages, kernel_page_size, 1, 528, dtype=torch.int8)`（SWA/C1 `kernel_page_size=page_size`，C2 `page_size // 2`）；`bytes_per_page_padded = kernel_page_size * 528`。记录大小/页字节/尺寸预算都从 layout 派生。

### 3.2 写入与量化（SWA / C1/C2）

在 `dsv4_memory_pool.py`：

1. 新增 `pack_dsv41_c8_rows(cache_bf16)`（名称待定）：输入 post-RoPE BF16 `[T, 512]`，按 DSA `pack_dsa_quant_kv_cache` 同一方式量化：
   - `q, scale = npu_quant_ops.dynamic_quant(cache.reshape(-1, 128), dst_type=torch.int8)`（即 `[T*4,128]` 每 128 维一组；`q` 回 `[T,512]` int8，`scale` 回 `[T,4]` fp32）；
   - `record = cat(q.view(uint8)[T,512], scale.view(uint8)[T,16], dim=-1).view(torch.int8)` → `[T,528]`。
   - 输入保证最后一维为 512、行数为 1 slot/token；`cache` 若为非连续切片先 `.contiguous()`。
2. 新增固定形状 scatter `_write_dsv41_c8_rows(buf, loc, record)`：有效 slot 判定沿用 `_write_dsv41_bf16_rows`（`loc > 0`；page 0 为保留 padding），非法/占位 loc 行写 0 到 page 0；用 `torch.where` 做零化 + `index_copy_`/`scatter_nd_update_` 按 `loc` 写入，避免动态形状/布尔索引，保证 aclconv graph 捕获安全。
3. `set_swa_buffer` / `set_compress_buffer`：当目标池 `layout is V41_C8` 时走上述 pack+scatter；BF16（A3 非 C8）和 A5 packed（`_write_dsv41_packed_kv`）分支保持不变。`set_swa_key_buffer_radix_fused_norm_rope` 最终也走 `set_swa_buffer`，自然覆盖。
4. Draft worker：`_build_dsv4_kv_pool` 对 draft 固定 `npu_window_generation="v4"`，A3 上仍是 V4_BF16（BF16 1024 B）；C8 writer 只对 V41_C8 生效，draft 不受影响。
5. 量化精度注意：全 512 维（含 64 维 rope 通道）都以 per-128-tile INT8 + FP32 scale 存储；若 A3 精度验证发现 rope 通道量化误差不可接受，备选是用同一算子的 **RoPE64 656 B 记录**（`query` 前 448 维 + 末尾 64 维补 0、`query_rope` 放 64 维 rope、packed KV 前 448 nope + 余 64 零 + BF16 rope 64 + 4 scales；记录 656 B，代价 +128 B/行和 query 切分/拼接），见 §7。

### 3.3 Attention 读取与两路合并

在 `ascend_dsv4_backend.py`：

1. **能力/分支**：由 pool layout（`token_to_kv_pool.swa_kv_pool.layout is NPUDSV4KVLayout.V41_C8` 或解析出的 capability）显式标记 `self._dsv41_a3_c8`，在 `_forward_low_ratio_attention` 中分支到新 helper（如 `_forward_dsv41_c8_attention`）；`metadata` 查找、`sparse_flash_mla` 调用移入 BF16/A5 分支，C8 分支不再依赖 `win_metadata/c{r}a_metadata`。
2. **每 forward 共享元数据**（避免每层重复构造、且保证图内地址稳定）：
   - 窗口显式索引：复用 `_dsv41_window_indices(forward_batch)`（`ascend_dsv4_backend.py:2063`，已产出 `[T,1,W]` int32 尾部 `-1` 和长度），在 `_dsv41_attention_kernel_metadata` 的 A3 C8 分支调用并返回 `{}`；该函数同时被 `_compute_kernel_metadata`（eager）与 `_refresh_graph_kernel_metadata`（graph replay）调用。
     - 需确认/修正 `T` 与 `attention_q` 行数一致：A3 的 `attention_q = q[:query_tokens]`（`_dsv41_a3_query_tokens`），尤其 ragged verify/TP padding 时 `forward_batch.positions` 的行数可能大于 `query_tokens`；窗口索引只保留/生成前 `attention_q.shape[0]` 行（以及 `actual_seq_lengths_query` 前缀和最后一项等于该行数）。
   - 查询长度：`actual_seq_lengths_query = fm.actual_seq_lengths_q_pa[1:].to(torch.int32)`（算子要 `[B]` 无前导 0 的前缀和，`decode` 为 `[1..B]`，verify 为 `[w,2w,..]`）。
   - KV 长度：窗口侧 `seq_lens = self._dsv41_a3_kv_lengths(forward_batch).to(torch.int32)`（target verify 用 `fm.actual_seq_lengths_kv`，其他用 `forward_batch.seq_lens`，与现 BF16 路径一致）；压缩侧 `(seq_lens // ratio).to(torch.int32)`（ratio=1 同窗口；与现 `seqused_cmp_kv` 一致）。
   - `query_rope`：按需缓存一个 `(T, H, 0)` BF16 空张量（同一 metadata 复用，避免 capture 期间临时对象生命周期问题）。
   - 图捕获/回放：`_init_dsv41_graph_metadata` 的 A3 C8 分支不再 probe SMLA metadata，只需保留 `dsv41_win_sparse_indices`/`dsv41_win_topk_length` 缓冲（已有分配逻辑）并保证 replay 前 `_refresh_graph_kernel_metadata` 刷新窗口索引；`_dsv41_a3_query_tokens` 对 TP padding 的裁剪逻辑沿用。A3 V4.1 的 breakable prefill graph 已禁用（`_supports_dsv4_prefill_graph_capture` 对 low-ratio A3 返回 False），decode 仍走 NPUGraph，需验证捕获/回放。
3. **单层调用**：
   - 窗口路：
     - `query=attention_q`（BF16 `[T,H,512]`）；
     - `packed_kv=pool.get_swa_buffer(layer.layer_id)`（int8 `[pages,page_size,1,528]`）；
     - `sparse_indices=fm.dsv41_win_sparse_indices[:T]`（int32 `[T,1,W]`）；
     - `block_table=fm.swa_page_table.to(torch.int32)`；
     - `actual_seq_lengths_query` / `actual_seq_lengths_kv=seq_lens`；
     - `scale_value=layer.scaling`，`return_softmax_lse=True` → `(out_w, max_w, sum_w)`。
   - 压缩路（`compress_ratio > 0`）：
     - `packed_kv=pool.get_compress_buffer(layer.layer_id, False)`；
     - `sparse_indices=getattr(fm, f"c{ratio}_topk_indices")[:T].view(T,1,K)`（int32；尾部 `-1` 由 indexer 填充）；
     - `block_table=getattr(fm, f"c{ratio}_page_table").to(torch.int32)`；
     - `actual_seq_lengths_kv=(seq_lens // ratio)`；
     - 其余同窗口路 → `(out_c, max_c, sum_c)`。
   - 若 `T == 0`（空闲批次等）直接返回空输出；`forward_mode.is_idle()` 已在 `forward()` 入口提前返回。
4. **两路合并（含 sink）**：新增纯函数式 helper（如 `_combine_dsv41_attention_sides`），输入各路 `(out, max, sum)` 与可选 `attn_sink`（`attn_sink.reshape(-1).float()`，shape `[H]`），输出 BF16 `[T,H,512]`：
   - `m = max(max_w, max_c)`（单路时 `m = max_w`）；
   - 路权重：`ww = where(sum_w > 0, exp(max_w - m) * sum_w, 0)`，`wc` 同理（防止空路 `sum=0` 的 `0 * inf`/NaN；空选择返回 `max=0,sum=0` 也自然得 0 权重）；
   - sink 权重：`ws = exp(sink[None,None,:] - m)`（若 `attn_sink is None` 则 0），**只加一次总分母**（语义与 `sparse_flash_mla` 的 `Z = sum exp(logit) + exp(sink)` 一致）；
   - `denom = ww + wc + ws`；`out = where(denom > 0, (out_w.float()*ww[...,None] + out_c.float()*wc[...,None]) / denom[...,None], 0)` → BF16；单路无 sink 可退化返回 `out_w`（避免多余乘除）；
   - 合并按 FP32 做权重/分子累加，最后转 BF16；用 CPU 参考单测覆盖两路/单路、有/无 sink、空路、全空行、dead row 与数值稳定性。
5. **输出收尾**：沿用现有 A3 逻辑：`live = out_cache_loc[:T] >= page_size` 对 padding/dead graph 行 `masked_fill` 置 0；若 `attention_q` 行数 < `q` 行数，按原逻辑 `F.pad` 回 `q` 行数。
6. **因果/验证语义**：`kv_quant_sparse_flash_attention` 不做 mask（`sparse_mode=0`），因果性完全由传入的 `sparse_indices` 承担：
   - 窗口索引由 `_dsv41_window_indices` 按 position 生成，等价当前 `ori_win_left=W-1, ori_win_right=0, ori_mask_mode=4`；
   - 压缩索引使用 indexer 产出的 `c{ratio}_topk_indices`，indexer 侧已带 `mask_mode=3, cmp_ratio=ratio, cmp_residual_k` 的因果约束；需在 A3 DSpark target verify（static/compact）下验证 indexer 返回的 top-k 在 verify 窗口内确实逐 query 因果；若不满足，需在传入前按 query 行过滤未来压缩位置（置 `-1`）或由算子侧补 mask，作为验证 gate。

### 3.4 参数解析、校验与配置

1. `arg_groups/overrides.py:1134` `_deepseek_v4_kv_cache_dtype`：
   - 识别 V4.1（`hf_config.model_type == "deepseek_v41"`）与 NPU arch22（`is_npu_arch35() == False`）；
   - 当用户显式传 `int8`：仅在 NPU + arch22 + V4.1 时保留 `int8`；其他 NPU/模型组合（A5、V4、非 NPU）给出明确 `ValueError`（不再静默覆盖成 bfloat16）；
   - `auto` 在 NPU 上保持现状（V4.1 仍默认 `bfloat16`，是否把 W4A8 配置的 `auto` 映射到 `int8` 见 §7 待确认）；`bf16/bfloat16` 保持；显式 `fp8_e4m3` 在 NPU 上的原有兼容行为保持不动或按现有测试约定处理。
2. `arg_groups/kv_cache_hook.py:184` `handle_int8_kv_cache_compatibility`：
   - 保留 DSA 现有分支；
   - 新增 V4.1 A3 分支：要求 `device == npu`、非 arch35、`model_type == "deepseek_v41"`、`model_config.dtype == bfloat16`、`head_dim == qk_nope_head_dim + qk_rope_head_dim == 512`（`qk_rope_head_dim == 64`）、`kv_cache_dtype == "int8"`；V4.1 A3 不使用 MLAPO，无需 DSA 的 `rope_dim in (0,64)` RoPE0 限制；错误信息明确列出支持范围（Ascend A3 + DeepSeek-V4.1）。
3. `mem_cache/kv_cache_dtype.py:186-205`：draft worker 的 int8 回落逻辑已能覆盖 V4.1（`is_deepseek_dsa` 为 false → draft 回落到 `model_dtype` BF16）；更新日志文案（“packed INT8 KV record”而非只写 DSA），并补单测确认 V4.1 target int8 + DSpark draft 时 draft runner 的 `kv_cache_dtype` 为 BF16、`draft_kv_budget` 同结论；draft pool 固定 `npu_window_generation="v4"` 仍走 V4_BF16。
4. `arg_groups/fields/model.py:277` 帮助文本：补充 `"int8"` 支持 Ascend A3 上的 DSA 与 DeepSeek-V4.1 packed INT8 KV cache；W4A8C8 部署命令显式带 `--kv-cache-dtype int8`。

### 3.5 池尺寸、预算与生命周期

1. **布局解析**：`DSV4NPUTokenToKVPool._window_kv_layout` / `compressed_kv_layout` 与 `DSV4NPUPoolConfigurator.__init__` 共用 `dsv4_kv_layout` 的 resolver；A3 V4.1 且 `dtype == torch.int8` → 所有 ratio（0/1/2）均用 `V41_C8`，row bytes = 528；`swa_kv_bytes=528`，`_npu_kv_row_bytes[ratio]=528`。
2. **修复 NPU 池对 `store_dtype == bf16` 的隐含假设**：
   - `dsv4_memory_pool.py:75` `NPUDeepSeekV4SingleKVPool.paged_buffer_info` 当前 `store_dtype != bfloat16` 会回落到 base（返回 `v4` layout），对 `dtype=int8` 是错的；改为 NPU PA_ND 池始终返回 `layout="pa_nd"`、`page_slots=kernel_page_size`（A5 现有 `store_dtype=bf16` 实际也是 pa_nd，行为等价；需更新对应的旧单测）。
   - `dsv4_memory_pool.py:90` `NPUDeepSeekV4SingleKVPool.create_buffer` 的 `store_dtype != bfloat16` 回落分支移除/改为按 layout 创建；`DSV41NPUSingleKVPool.create_buffer` 已是 layout 驱动；`get_bytes_per_token` 覆写为 layout row bytes（528/1024），作为几何单一来源。
3. **Configurator**：
   - `DSV4NPUPoolConfigurator`：用 resolver 选择 layout 计算 `_npu_kv_row_bytes`、`swa_kv_bytes`；`c4_indexer_bytes`/indexer 预算不变（V4.1 indexer 仍 BF16）；`row_bytes=(swa_kv_bytes, c4_indexer_bytes)` 传入父类使 `self.kv_bytes=528`。
   - `DSV4PoolConfigurator._npu_low_ratio_bf16` 当前同时承担“indexer BF16”“A3 padding 不乘 spec 系数”“A3 C2 state 对齐”“DSpark draft BF16 计价”多个含义；随 C8 引入拆分/重命名：主 KV C8 时 `low_ratio_index_bytes` 仍 BF16 256（除非后续同时改 indexer），padding/state 的 A3 行为保持，DSpark draft 改用独立 draft 行字节数。
   - **DSpark draft 计价**：target SWA 为 528 B，而 draft SWA（`npu_window_generation="v4"`、BF16）为 1024 B；`DSV4PoolConfigurator._get_bytes_per_swa_token` 与 `DSV4NPUPoolConfigurator._get_low_ratio_kv_padding_bytes` 目前用 target `kv_bytes` 乘 `(num_swa_layers + _npu_dspark_draft_layers)`，C8 下会低估 draft 预留；需为 draft 层使用 `draft_swa_row_bytes=1024` 单独计价（V4.1 target 528）。
   - 低 ratio padding：`main_padding = page * _get_paged_kv_bytes_per_token(ratio)` 自动随 528 变化；`low_ratio_index_bytes` 不变；A3 不乘 `_spec_infl` 的既有逻辑保留。
4. **PD / HiCache**：
   - `paged_buffer_info` 返回 `pa_nd`、`page_bytes = kernel_page_size * 528`；`DeepSeekV4PagedHostPool` 以字节行处理（`item_bytes=page_bytes`、`uint8` 视图），4-D `[pages, page_size, 1, 528]` int8 与现有 A5 PA_ND 路径同构；
   - `DSV4NPUTokenToKVPool.get_contiguous_buf_infos` V4.1 循环按 `kv_pool.kv_buffer` 每个 layer 注册 `buf[0].nbytes`，自动适配 528 B 行；PD 对端必须同样传 `--kv-cache-dtype int8`（布局/字节一致）；
   - HiCache `_dsv4_low_ratio_regions`/`C1_INDEXER_SCALE` 等对主 KV 直接用 device buffer，字节模型不变；`base_spec_worker._packed_swa_rows_match_target` 会比较 target(528) 与 draft(1024) 的 `page_bytes`，不等时自动走 `DRAFT_SWA` sidecar（符合预期）；只需更新/验证相关文案与测试；
   - 旧 BF16 布局写出的 host/磁盘缓存与 C8 不兼容，切换 dtype 前应清空或由现有缓存清理机制处理（设计上不混用）。
5. **明确不支持的组合**：V4.1 layer split（本来只支持 0/4/128）、DCP、`--enable-hisparse`（已有检查）、A5 上 `int8`（拒绝并提示用 FP8/FP4 默认布局）；V4 A3 暂不开放 `int8`（只改 V4.1，若后续需要可复用同一 layout/mech但需另评估其 compressed/state 语义）。

### 3.6 不影响面

- A5 V4.1（`V41_SWA_FP8`/`V41_CMP_FP4`）、V4 A3/A5、GPU V4/V4.1、DSA `--kv-cache-dtype int8` 共享路径（`kv_capability`/`memory_pool_npu`/`MLAProlog`）代码不改语义；
- V4.1 A3 默认/`--kv-cache-dtype bf16` 行为不变；V4.1 indexer cache 仍 BF16；DSpark draft 仍 BF16；
- `--kv-cache-dtype int8` 与 `--indexer-kv-cache-dtype` 解耦，V4.1 暂不改变 indexer。

---

### 3.7 A3 多卡 DSpark 的启动顺序（2026-12-18 实机补充）

`dsv4` 的 BF16 草稿通过自定义 AiCPU 算子 `SparseFlashMlaMetadata` 生成注意力元数据。HCCL 是昇腾的集合通信库，第一次在 TP 组上执行 `all_reduce` 才会拉起通信进程 HCCP。A3 在加载权重时就可能启动自定义 AiCPU 进程。等到建图才初始化 HCCP，会导致后续自定义任务发到错误的进程。

215 的 CANN 9.2.0 设备日志中，自定义 AiCPU 的 PID 是 32274，HCCP 的 PID 是 1773。失败时设备调度表中的 `device pid user` 是 1773，驱动报 `Grp sched_mode does not match`。在不加载模型、不创建图的八路对照中，输入张量保持不变，结果如下。

| 调用顺序 | 第二次元数据调用 |
| --- | --- |
| `all_reduce` → 元数据 → 元数据 | 8/8 成功 |
| 元数据 → `all_reduce` → 元数据 | 8/8 报 `507018`，`SparseFlashMlaMetadata` 返回 `0x2a` |

将原有的 A3 `dsv4` 多卡预热从每个图后端的构造函数提前到并行组初始化完成时，复用 `--pre-warm-nccl` 对应的预热路径。每个 TP 组只需在这一阶段完成一次同步。显式指定该参数时仍走原来的预热路径。单卡、其他注意力后端和 A5 保留原有默认行为。这个顺序约束不依赖 KV 精度，主模型 C8 和草稿 BF16 的缓存格式、预算及算子保持不变。

原提交 `48cc843e34` 可显式加 `--pre-warm-nccl` 复现成功配置。215 上保留的启动脚本使用带自动预热补丁的检出，直接运行即可。独立顺序实验记录在 `$HOME/logs/trial-dspark-hccl-rFDaGj/`。

## 4. 代码改动清单（主要均为 `sglang/`）

1. `python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py`
   - 新增 `V41_C8` layout 与 `kv_info`（528 B int8）、布局 resolver（arch/gen/kv_cache_dtype）。
2. `python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py`
   - `DSV41NPUSingleKVPool` 支持 `V41_C8`（create_buffer / paged_buffer_info 修复 / row bytes）；`set_swa_buffer`、`set_compress_buffer` 增 C8 writer；新增 `pack_*`/`_write_dsv41_c8_rows`（复用 `dynamic_quant` 与固定形状 scatter）；`_window_kv_layout`/`compressed_kv_layout` 按池 dtype 选 layout；`_make_kv_pool` 允许新成员。
3. `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py`
   - C8 能力标记与 `_forward_dsv41_c8_attention`：窗口/压缩两路 `kv_quant_sparse_flash_attention` 调用、`_combine_dsv41_attention_sides`（含 sink）、live mask/pad；
   - `_dsv41_window_indices`/`_dsv41_attention_kernel_metadata` 在 A3 C8 下刷新窗口索引并跳过 SMLA metadata；`_init_dsv41_graph_metadata` A3 C8 分支调整；`_refresh_graph_kernel_metadata` 复用现有入口；
   - 初始化校验（`head_dim==512`、`heads` 约束、pool layout 与 dtype 一致性）。
4. `python/sglang/srt/arg_groups/overrides.py`、`python/sglang/srt/arg_groups/kv_cache_hook.py`、`python/sglang/srt/arg_groups/fields/model.py`
   - 接受 V4.1 A3 `--kv-cache-dtype int8`；错误信息/帮助文本；保留 DSA 规则。
5. `python/sglang/srt/model_executor/pool_configurator.py`、`python/sglang/srt/hardware_backend/npu/dsv4/dsv4_pool_configurator.py`
   - resolver 接入 row bytes；拆分 `_npu_low_ratio_bf16` 语义；DSpark target/draft SWA 分别计价；padding 随 528。
6. `python/sglang/srt/mem_cache/kv_cache_dtype.py`（文案/契约确认，draft 回落 BF16 已可工作）、`python/sglang/srt/speculative/base_spec_worker.py`（可选文案/测试）
   - 确认 V4.1 target int8 + DSpark draft BF16 路径与日志准确。
7. 测试（CPU 为主，见 §5）。
8. `sgl-kernel-npu`：**复用现有** `kv_quant_sparse_flash_attention`（arch22，RoPE0 528 B，NPUGraph 已验证）与 `dynamic_quant`；无需新增 kernel。仅需确认部署镜像/构建包含该算子与测试通过的版本（sgl-kernel-npu 现有 RoPE0/graph 测试即可作为验证，必要时在算子测试中补 K=128/512 的窗口/压缩组合与多 batch 预填充覆盖）；如后续 profile 显示两路合并或量化打包成为瓶颈，再另立优化项（如融合 combine/pack kernel）。

---

## 5. 验证计划

### 5.1 CPU 单测（无 NPU，stub 掉 torch_npu/算子）

- 布局/几何：`NPUDSV4KVLayout.V41_C8.kv_info(448,64) == (528,int8)`；V4/V4.1 BF16/A5 布局不变；池 `create_buffer` 形状/dtype/`bytes_per_page_padded`；`paged_buffer_info` 返回 `pa_nd`；
- 打包/量化 oracle：`[T,512]` BF16 → `[T,528]` int8 记录，按 128 维 4 组独立 dequant 回 BF16 与参考公式一致（`scale` FP32 字节序偏移 512）；行数/末维校验；非法 loc 写 page0 零值、正 loc 写入（fake `dynamic_quant`/`index_copy_`）；空输入；
- 配置/预算：A3 V4.1 int8 `row_bytes=528`（SWA/C1/C2）、padding 公式；DSpark target 528/draft 1024 分别计价；`--kv-cache-dtype int8` 解析与 hook：V4.1 A3 通过、A5/V4/非 NPU 报明确错误、`auto/bf16` 不变、draft runner 回落 BF16；DSA 现有 int8 测试回归；
- 后端合并：`_combine_dsv41_attention_sides` 对照直接 softmax（两路/单路、有/无 sink、空路 `sum=0`、全空行、dead row、输出 BF16/形状）；dispatch 测试（fake `kv_quant_sparse_flash_attention`）：窗口/压缩两路的 shape/dtype/kwargs（`query_rope` 末维 0、`actual_seq_lengths_query` 为去掉前导 0 的前缀和、kv lengths、block_table、sparse_indices、scale）、`compress_ratio=0` 单路、live mask/pad、`_dsv41_window_indices` 在 A3 C8 metadata/replay 刷新且跳过 SMLA probe、TP/ragged verify 行数裁剪；
- PD/HiCache：`get_contiguous_buf_infos` V4.1 主 KV 的 item_len/page_bytes 使用 528；`DeepSeekV4PagedHostPool` 4-D int8 视图/传输参数；`C1/C2` host 区域字节数；`base_spec_worker` DRAFT_SWA 判定；
- 现有 V4.1 A3 BF16、A5、V4 单测保持通过（更新因 `paged_buffer_info`/`_npu_low_ratio_bf16` 拆分而变化的旧断言）。

### 5.2 A3 实机验证（先 gate，再全量）

1. **算子级 gate**（A3，CANN 9.2 + 当前/sgl-kernel-npu wheel）：
   - `kv_quant_sparse_flash_attention` RoPE0 INT8：K=128（窗口）/512/2048（压缩）、多 batch prefill TND、page size 64/128、空选择/尾部 `-1`、NPUGraph capture/replay；用 `torch_native`/CPU 参考或 BF16 `sparse_flash_mla` 对比（含 sink 合并后的输出误差，量化误差范围内）；
   - 确认镜像已有该 RoPE0/graph 版本算子；若不满足先升级 sgl-kernel-npu wheel。
2. **后端/模型级**：
   - A3 DSV4.1-Flash W4A8 沿用原 CP8、MegaMoE 和 Mooncake 配置，加 `--kv-cache-dtype int8`，对照同配置 BF16 KV 基线。
     - 精度：GPQA Diamond 198 题、GSM8K 200 题（同 harness/采样）；检查 KV cache 量化是否造成超阈值退化（同时验证 DSpark verify 的 causal topk 行为）；不达标时评估 §7 的 656 B RoPE64 备选；
     - 功能：prefill/decode/verify（DSpark static/compact）、长上下文（128K/1M）、prefix/radix cache、CP8（脚本启用 `--enable-prefill-cp`）以及 PD/HiCache（若组合使用）；
     - 性能/显存：KV 池占用按 528/1024 下降、decode TPOT/TTFT/prefill 吞吐对比 BF16 基线；观察两路 attention 调用与 combine 的额外开销、图捕获/回放无 host sync、无回退 eager；记录量化+打包+scatter 对 decode step 的耗时；
     - 回归：同机跑 BF16 基线、V4.1 A5 冒烟、DSA `--kv-cache-dtype int8` 单测/冒烟。

---

### 5.3 215 上的 DSpark 历史验证配置

本节及 §5.4 记录 2026-12-18 的 8K 验证。原入口保存在文档仓提交 `51ea1af` 的 `scripts/DeepSeek-V4.1-Flash-1017-w4a8/serve/serve_a3_c8_dspark.sh`。当前 [serve_c8.sh](../../scripts/DeepSeek-V4.1-Flash-1017-w4a8/serve/mix/serve_c8.sh) 已按同目录 `serve.sh` 对齐，上下文上限为 139264，Prefill 关图，Decode 配置全图批量 `1 2 4 8 10`。下列建图和输出结果仅适用于当时的配置。

设备为 8 张 A3 卡共 16 个 NPU，容器 `yy_test` 使用 `cann9.2.0-a3-B069.post2` 和 `sgl-kernel-npu 2026.11.0.post4`。本轮使用 1017 W4A8 权重，TP16、EP16、注意力 DP16，主 KV 为 INT8，索引和草稿 KV 为 BF16。每页 128 个位置，静态验证，单请求每轮提出 5 个草稿 token，主模型一次验证 6 个位置。预填充走普通执行，主模型和草稿模型都捕获 batch 1、2 的验证图。

与 cookbook 的 A3 W8A8、注意力 DP8 示例相比，这里将 Engram 表放在主机内存，开启前缀缓存，设置 `DEEPEP_HCCL_BUFFSIZE=1400`，按每路最多 2 个请求、每个请求 6 个位置设置 `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=16`。上下文上限 8192，实际每路预填充分块 256。提高图的批量或草稿块宽度时，需要重新核算通信容量。

如需复查历史结果，可在文档仓根目录查看当时的完整启动脚本。其 `REPO` 指向带 HCCL 自动预热补丁的检出。

```bash
git show 51ea1af:scripts/DeepSeek-V4.1-Flash-1017-w4a8/serve/serve_a3_c8_dspark.sh
```

日志中 `HCCL warmup completed` 应早于 `Load weight begin`。看到 `ready to roll` 后，在同机另一个终端访问 `http://127.0.0.1:30000/server_info`，核对 `kv_cache_dtype=int8` 和 `speculative_algorithm=DSPARK`。结束时在启动终端按 Ctrl+C 停止服务。

`spec_verify_ct` 记录主模型验证了多少轮。`spec_accept_length` 包含主模型给出的额外 token，所以草稿块大小为 5 时，每轮最多可以输出 6 个 token。连续列数非常容易预测，这类请求用于验证执行路径，接受率不代表日常对话表现。

原始列数提示只给出了前两个数。一次中间版本测试中，模型在第 4 个输出 token 写了省略号，原样重试又逐个列数。候选诊断显示第二个提示在该位置的两个最高对数概率相等。跨页用例额外给出前八个数字并明确要求逐个列数。原始请求和输出保存在下节的实机记录中。以上功能检查不能用来判断量化引入的精度变化。

### 5.4 2026-12-18 最终验证记录（215，UTC）

源码为 `48cc843e34` 加运行时补丁。补丁 SHA256 为 `b58d918665913a7a5e7b654f6bbac12e52988d482703c0bfaba04f74efd55b22`。完整记录位于 `$HOME/logs/serve-a3-c8-dspark-20261218-081752-WmRM4Z/`，以下目录均相对该路径。启动进程和 5 个客户端任务退出码均为 0。

| 记录 | 结果 |
| --- | --- |
| `startup.log`、`trial-q1jrNt/runtime.patch` | 16 路均先预热再加载，主图和草稿图全部捕获。DP0 主图耗时 9.77 秒，草稿图 1.76 秒，捕获后剩余 18.56 GB。 |
| `trial-ALMwkB/` | 算术返回 `17×23=391`。2157 token 的长文两次均返回 `73426。`，第二次在设备命中 2048 token。两个 96 token 请求各验证 16 轮。 |
| `trial-0vmsig/match.json` | 对照无投机 C8 的 `serve-a3-c8-tp16-20261218-071024-Kh10M3/trial-MX2PJG`，聊天文本、长文、重复请求和两路续写的输出一致。 |
| `trial-KENONk/` | 原始提示两路各 384 token，分别验证 65、64 轮，DP0 解码图计数增加 65。 |
| `trial-JY0EIN/`、`trial-lo1e7N/` | 明确列数的两轮输出 token ID 完全一致。每轮两路各验证 64 次，DP0 图计数每轮增加 64，回退次数为 0。 |

本轮只覆盖单机静态验证和上述请求。未做 BF16 主 KV 精度基准、正式吞吐测试、compact 模式、分离部署或 HiCache 实机验收。

## 6. 风险与待确认项

1. **精度（最大风险）**：V4.1 的 512 维 latent 全部（含 64 维已 RoPE 通道）按 128 维一组做 INT8 per-tile 量化，A5 对应的是 32 组 FP8/16 组 FP4；rope 通道幅度较大可能放大误差。备选：同算子 RoPE64 656 B 记录（nope 448 量化、rope 64 保持 BF16，query 拆 nope+rope），代价 656 B/行（仍比 BF16 1024 B 少 36%）和额外的切片/补零开销；先按 528 B 验证，不达标再切换。
2. **两路调用 + 合并的性能**：BF16 原路径是单次融合 `sparse_flash_mla`；C8 需要 2 次 `kv_quant_sparse_flash_attention`（窗口 K=128 的小查询一次）+ 外部 FP32 combine（exp/max/缩放），可能吃掉部分带宽收益，且窗口 K 较小时算子效率需实测；如 profile 显示瓶颈，后续另立融合优化（合并两路或融合量化打包）。
3. **Sink 语义**：`kv_quant_sparse_flash_attention` binding 没有 sinks 入参，需在合并中按 `softmax_mla` 定义把 `exp(sink)` 只加一次总分母；必须用参考实现/真机对照验证（含 `attn_sink` 非零、单路/双路、空路）。
4. **候选/verify 因果性**：`kv_quant_sparse_flash_attention` 不做 mask，完全依赖 `sparse_indices` 已编码因果；A3 DSpark target verify/compact 下需验证 indexer 产出的 top-k 逐 query 因果（prefill 普通 token 由 `mask_mode=3` 保证）；若不满足需在传参前按行 mask 或补 mask。
5. **`--kv-cache-dtype int8` 的默认策略**：建议显式传参启用（`auto` 保持 BF16，不改变现有 V4.1 A3 默认行为/精度）；若 W4A8C8 验收要求默认 `auto` 在 A3 V4.1 自动选 `int8`，需改 `_deepseek_v4_kv_cache_dtype` 的 `auto` 语义并评估对所有现有 A3 脚本/精度基线的影响（待确认）。
6. **indexer cache 是否纳入 C8**：`--kv-cache-dtype int8` 控制主 KV；V4.1 A3 indexer K 仍 BF16。若 W4A8C8 规格也要求 indexer cache 8-bit，可复用 `--indexer-kv-cache-dtype int8`（DSA 已有）或另做 indexer INT8（`QuantLightningIndexerV2` 系列），建议作为独立提交。
7. **DSpark draft KV**：draft 固定 V4_BF16（1024 B）仍 BF16（`configure_kv_cache_dtype` 当前自动回落）；若要求 draft 也 C8，需要同步改 draft attention 路径并重新计价；需确认验收口径。
8. **Draft 侧校验/词表**：`configure_kv_cache_dtype` 里 int8 回落逻辑和日志文案目前按 DSA 写（“packed DSA KV record”），需改成通用 packed INT8 表述并补 V4.1 测试（功能上 V4.1 已走回落 BF16）。
9. **图/CP/部署模式**：A3 V4.1 prefill breakable graph 本就不支持；decode NPUGraph、TP>1（本地 head 数 ≤64）、CP8 预填充、PD、HiCache、DSpark 都需要在 A3 实测覆盖；`--kv-cache-dtype int8` 与 HiCache/旧持久化缓存不兼容时需清理缓存。
10. **上游可用性**：依赖 sgl-kernel-npu 当前 `kv_quant_sparse_flash_attention` 的 arch22 INT8 RoPE0/图回放实现（`#1085` 等）；部署镜像若为旧 wheel 需升级；当前设计无 `ops-transformer` 新增算子需求。

---

## 7. 建议实施顺序

1. **A3 spike（先验证可行性/精度）**：直接用现有 `kv_quant_sparse_flash_attention` 跑窗口/压缩两路 + combine 参考（含 sink）的小规模真机对比，确认真实量化精度是否满足 GPQA/GSM8K 门槛（决定 528 B 还是 656 B RoPE64 备选）；同时确认镜像算子的 RoPE0/NPUGraph 能力。
2. **参数/布局/池（PR1，CPU 可验证）**：`dsv4_kv_layout` 新 layout + resolver；`DSV4NPUSingleKVPool` 创建/`paged_buffer_info`/row bytes；`dsv4_memory_pool` C8 pack/scatter 与 `set_swa_buffer`/`set_compress_buffer` 分支；configurator 布局/预算/draft 计价拆分；参数 hook `_deepseek_v4_kv_cache_dtype`/`handle_int8_kv_cache_compatibility`；对应 CPU 单测。
3. **后端 attention（PR2）**：C8 双路调用 + 合并 helper + 窗口索引入口与 A3 C8 metadata/graph seed/refresh；TP/verify 行数处理；对应 CPU/fake 单测。
4. **A3 实机验收**：精度（W4A8C8 对照 BF16 KV）、性能/显存、图回放、DSpark/CP8/PD/HiCache 矩阵回归，按结果决定是否启用备选记录格式或后续融合优化。
