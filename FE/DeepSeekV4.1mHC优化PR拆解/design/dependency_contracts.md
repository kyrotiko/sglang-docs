# mHC 模块的依赖与被依赖关系

这份文档用于向其他模块的同事说明：**mHC PR 依赖谁、谁依赖 mHC、各模块需要接哪一行接口**。配套动画讲解见 [analysis/mhc_dependency_visual.html](../analysis/mhc_dependency_visual.html)。

- 基准分支：`randgun/dsv41-perf-1202 @ fd5cd0a24d`
- 当前迁移分支：`sglang-npu-dsv41-mhc @ perf/npu-dsv41-mhc`（初始基线 `a231680c80`，清理 native 分支时为 `735a02ceeb`；§5 保留初始基线的消费者调查）

**范围更新（2026-12-25）：** 当前 mHC 融合补丁不提供 NPU MXFP8 handoff。以下契约、探测、消费者和依赖图描述的是 **1202 实现与后续独立 PR**，不是当前可 import 的接口。DSpark 跨阶段的 BF16 归一化结果和 mHC 系数仍由 `HcState` 传递，不依赖这些接口。

## 1. 一句话结论

**代码依赖的主方向是「其他模块 → mHC」**：

- mHC 模块定义共享契约 `mxfp8_handoff.py`（`take` / `stage` / `fallback_scale_alg` / `handoff_sf_bytes` / `Mxfp8Handoff`）以及 `npu_*_handoff_of` 能力探测；
- fused QKV、native WQKV、DeepGEMM-Ascend MegaMoE 等模块在消费端 **import mHC 的 helper**，调用 `take(...)` 决定是否跳过自己的 `npu_dynamic_mx_quant`；
- mHC 生产者侧（`_post_fusion` → `mega_mhc_boundary` → `stage(normalized, handoff)`）不 import 这些模块，只通过 duck-typed 能力属性判断 destination 是否存在。

因此：

- **当前融合 PR 不依赖 handoff。** 后续 handoff PR 可在融合代码上实现生产者和协议；即使已获得回调，只要目标不可用，例如 MoE buffer 尚未注册，就不挂 tag，保留原量化路径。
- 其他模块接入时依赖后续 handoff PR 的 helper，通过 `take()` 检查能否复用。

唯一的反向代码依赖是 `#181` 的 `fence_before_attn_post`：它调用 prefill workspace 模块的 `wait_prefill_workspace_fence()`。该 hunk 未迁入 mHC worktree，留给 workspace/MoE 的 PR 处理。

```
       外部运行依赖（包 / 算子库）
   deep_gemm / sgl_kernel_npu / tile_kernels / tilelang
                         │
                         ▼
┌────────────────────────────────────────────────────────────┐
│ mHC 的 MXFP8 handoff 模块（后续 PR）                        │
│  producer: _post_fusion → deep_gemm.mega_mhc → stage()      │
│  contract: mxfp8_handoff.py (take / fallback_scale_alg ...) │
│  probes:   npu_mega_moe_handoff_of / npu_attention_handoff_of│
└────────────────────────────────────────────────────────────┘
          ▲                                  ▲
          │ import take() 等                  │ 提供 capability 属性
          │                                  │ (duck-typed)
┌─────────┴─────────┐  ┌──────────────┐  ┌───┴─────────────────┐
│ fused QKV /       │  │ native WQKV  │  │ DeepGEMM-Ascend     │
│ v41f_qkv_lora     │  │ reuse        │  │ MegaMoE provider    │
└───────────────────┘  └──────────────┘  └─────────────────────┘

反向边（已从本次迁移排除）：
mHC platform_stage.fence_before_attn_post ──> prefill workspace.wait_prefill_workspace_fence()
```

## 2. mHC 依赖什么（我们需要别人/环境提供）

### 2.1 外部运行库与算子（不阻塞迁入 main，运行时缺失自动回退或由开关控制）

| 依赖 | 使用位置 | 缺失/不满足时行为 |
| --- | --- | --- |
| `deep_gemm`（DeepGEMM-Ascend，`mega_mhc` / `get_num_sms`） | `_can_use_mega_mhc` NPU 分支；`mhc_mega_boundary` | `_can_use_mega_mhc` 返回 `False`，退回 `_model_ops.mhc.post` / 普通 combine |
| `deep_gemm.mega_mhc` 的 `y_fp8`/`y_gemm_sf`/`y_routed_sf` 形参 | `mxfp8_handoff.has_mega_mhc_fp8_output()` 签名探测 | probe 返回 `False` → `handoff_enabled()` False → 不挂 handoff |
| `sgl_kernel_npu.operators.hyper_conn.mhc_pre_dpskv4` / `mhc_post_dpskv4` | `dsv4_mhc.py::pre_with_stats` / `post` | 现有 main 已有依赖，不变 |
| `tile_kernels` / `tilelang` / `tilelang.ascend` | `dsv41_tile_kernels.get_tile_kernels_op` | expand/tail 缺包回退 Triton。当前补丁不再包含 FP32 复用与 Decode Sinkhorn 选路 |
| `torch_npu` / arch35 (`is_npu_arch35()`) | TileKernels loader、DSpark draft mega_mhc、native handoff | arch 不满足时返回 None/不启用 |

### 2.2 mHC 对其它模块暴露的 capability（duck-typed，无 import）

mHC 只在运行时探测属性；其它模块合入时需要保留/提供这些名字或能力，handoff 才会激活：

| mHC 探测的属性 | 期望由谁提供 | 探测位置 |
| --- | --- | --- |
| `self_attn.use_v41f_qkv_lora` | fused decode QKV-LoRA 模块 | `deepseek_v4_mhc.py::npu_attention_handoff_of` |
| `self_attn._npu_wqkv_native_mxfp8_mode()`（可调用且返回非 None） | native WQKV reuse 模块 | 同上 |
| `moe.experts.dispatcher.moe_ascend_ops_config.fused_op_provider == "deepgemm"` | DeepGEMM-Ascend MegaMoE provider | `mxfp8_handoff._stages_through_the_buffer` |
| `moe.experts.dispatcher._mega_moe_symm_buffer`（`.x` fp8 / `.x_sf` int16） | DeepGEMM-Ascend MegaMoE provider | `mxfp8_handoff.mega_moe_destination` |
| `get_attn_backend().use_dsv41_flashmla` / `backend.tail_forward_metadata` / `_dsv41_late_layer_start` | NPU attention backend（已存在/对应 PR） | `npu_attention_handoff_of` |

注意：第 2.2 节是**隐式接口契约**。如果某个模块改字段名，handoff 会静默失效退回 fallback（不会错算，但会丢优化收益）。模块 PR 合入时若改名，需要同步改 `npu_attention_handoff_of` / `mxfp8_handoff.py` 中的探测，最好把对应能力做成显式方法而不是继续新增 `getattr`。

### 2.3 已确认的真反向依赖（本次未迁）

| mHC 侧代码 | 调用谁 | 说明 |
| --- | --- | --- |
| `deepseek_v4_platform_stage.py::fence_before_attn_post`（`#181`） | `deepgemm_prefill.py::wait_prefill_workspace_fence()` | Mega-mHC 在 attention post 阶段写 EP buffer，需要 workspace fence 在当层提前等待；该 hunk 属 prefill workspace/MoE 模块，未迁入本 worktree。等 MegaMoE provider 合入时，连同 `_stage_tile` 的 handoff 消费一起落 |

### 2.4 主线自身前提（已满足）

- 主线 `#53221` 重构后，NPU mHC 入口是 `platforms/npu.py::get_dsv4_model_ops()` → `hardware_backend/npu/dsv4/dsv4_mhc.py::{pre_with_stats, post}`；`#138`/`#186` 中原本写在 `deepseek_v4_mhc.py::_npu_combine_premix` 的逻辑已适配到 `pre_with_stats`。
- 主线 `#53057` 已包含 `#1511` 的 CANN V2 pre-mix 改动，不在迁移范围。

## 3. 谁依赖 mHC（其他模块需要做什么）

这些模块都在 `randgun/dsv41-perf-1202` 里有消费端改动；目前 main 没有它们，所以本次只迁了生产者/契约，消费端需要它们的 owner 在合入时把下面几处 `take()` 带过去（接口由我们的 PR 提供，**他们的 PR 依赖我们的 PR**）：

| 消费模块（1202 分支文件） | 需要的改动（1202 位置） | 调用接口 |
| --- | --- | --- |
| **fused decode QKV**：`deepseek_v4.py::_forward_prepare_v41f_qkv_lora` | `staged = take(x, routed=False)`，命中直接用 `staged.x_fp8, staged.sf`（1202 `:2149-2151`）；fallback `npu_dynamic_mx_quant` 用 `fallback_scale_alg()`（`:2172-2174`） | `take(x, routed=False)` |
| **native WQKV prefill**：`deepseek_v4.py::_shared_native_prefill_mx_input`、`_mxfp8_shared_input_quant` | `take(x, routed=True)` + `handoff_sf_bytes(staged).reshape(...,2)`（1202 `:3008-3013`、`:355-361`）；fallback 用 `fallback_scale_alg()`；同时暴露 `_npu_wqkv_native_mxfp8_mode()` 能力 | `take(x, routed=True)` |
| **DeepGEMM-Ascend MegaMoE**：`moe/deepgemm_prefill.py::_stage_tile` | `staged = take(x, buffer=sym_buffer, routed=True)`，命中跳过 quantize 与两次 `copy_`（1202 `:250-267`）；fallback `npu_dynamic_mx_quant(scale_alg=fallback_scale_alg())`；同时提供 `fused_op_provider="deepgemm"` 与 `_mega_moe_symm_buffer` 能力 | `take(x, buffer=sym_buffer, routed=True)` + `fallback_scale_alg()` |
| **DSpark draft FFN / packed boundaries** | DSpark draft 的 FFN 走同一 MegaMoE provider，因此同样依赖上面的 `_stage_tile` 消费；`_packed_mhc_boundaries`（1202 `deepseek_v4_dspark.py:1244-1254`）还需 packed QKV 模块提供 `_can_fuse_swa` / `_V41fQKVIndexCache` 等能力，随该模块一起迁 | `npu_mega_moe_handoff_of` / `attention_destination` |

接入原则（给消费端 owner）：

1. **只在 `take()` 命中时跳过量化/拷贝**；返回 `None` 一律走原路径，不能假设 handoff 一定存在。
2. fallback 的 `npu_dynamic_mx_quant` 必须传 `scale_alg=fallback_scale_alg()`（值为 `SCALE_ALG_CEIL = 1`），否则 hit/miss 两条路径的 E8M0 指数可能不同，数值会随路径变化。
3. 消费端不要复制/重新 view `rows`：tag 挂在原 tensor 对象上，view/copy 后 `take()` 会 miss（这是有意设计，防止读到未写入的 buffer）。
4. 如果模块改了 `_npu_wqkv_native_mxfp8_mode` / `use_v41f_qkv_lora` / `_mega_moe_symm_buffer` / `fused_op_provider` 的命名，需同步更新 mHC 侧探测。

## 4. 迁移状态与 PR 顺序建议

| 状态 | 组件 | 说明 |
| --- | --- | --- |
| ✅ 当前融合补丁 | TileKernels expand/tail、NPU `mega_mhc` 本体、DSpark draft `forward_with_mhc_state` | NPU 传递 BF16 归一化结果；普通 pre-mix 保持主线分派 |
| 后续独立 PR | MXFP8 生产者、`mxfp8_handoff.py`、能力探测、专用开关与测试 | 从初版 `2d6b89baf4` 中剥离；不改变主线 CUDA 路径 |
| 此前移出 | `torch_native` 选择及覆盖、FP32 reuse + TileLang premix、依赖此路径的 Decode fused Sinkhorn、DSpark 入口实现覆盖 | [28 核回归依据](../validation/a5_mhc_post1_20261223.md)；与 native WQKV 的 handoff 接口是两件事 |
| ⏳ 待对应模块 PR 合入并接消费端 | fused decode QKV、native WQKV prefill、DeepGEMM-Ascend MegaMoE provider、DSpark packed QKV | 复用输入时依赖独立 handoff PR，按 §3 接入 `take()` |
| ⏳ 随 workspace/MoE 模块 | `fence_before_attn_post` + `wait_prefill_workspace_fence` | 唯一 mHC→其它模块反向依赖 |
| ✅ 已在 main，无需提 | `#1511` / `#53057` CANN V2 pre-mix | — |

**PR 依赖顺序建议**：先合 mHC 融合，再单独合入 MXFP8 handoff 协议和生产者，最后由消费端接入 `take()`。如果消费端模块先合入，先保留原量化路径，等 handoff PR 合入后再 import，不复制 helper。

## 5. 当前 main `a231` 上缺失的 handoff 消费端模块（对齐用）

> 结论：main `a231` 没有 NPU MXFP8 handoff 生产者、协议或 `take()` 消费端。初版迁移补丁 `2d6b89baf4` 仅提供生产者、契约和能力探测，现已从本地融合补丁中移出。下表保留用于后续 handoff PR 的模块对齐。
> 以下行号均指 1202 分支 `fd5cd0a24d`；main 状态按 `origin/main @ a231680c80` 检查。

### 5.1 消费点对照表

| 消费点 / 模块 | 1202 文件与符号 | main `a231` 状态 | 需要先具备的模块本体 / 依赖 |
| --- | --- | --- | --- |
| **fused decode QKV** | `python/sglang/srt/models/deepseek_v4.py`：`MQALayer._forward_prepare_v41f_qkv_lora()`（`:2131`）里调 `take(x, routed=False)`；能力属性 `self.use_v41f_qkv_lora`（`:1985` 初始化、`:2093` 置 True） | 函数和 `use_v41f_qkv_lora` 均为 0 命中 | DSv4.1 fused QKV-LoRA 本体（含 `deep_gemm.experimental.v41f_qkv_lora` 调用、QKV-LoRA 权重/布局）；只在 decode / target verify 使用 |
| **native WQKV prefill** | `python/sglang/srt/models/deepseek_v4.py`：`_mxfp8_shared_input_quant()`（`:323`）、`MQALayer._npu_wqkv_native_mxfp8_mode()`（`:2946`）、`MQALayer._shared_native_prefill_mx_input()`（`:2988`）、`MQALayer._project_native_mx_activation()`（`:3027`）；调用 `take(x, routed=True)` + `handoff_sf_bytes()` | 以上符号全部 0 命中 | native WQKV reuse / prefill MX 输入路径（来自 `#138` 非 mHC 部分与 `#176`） |
| **DeepGEMM-Ascend MegaMoE** | `python/sglang/srt/hardware_backend/npu/moe/deepgemm_prefill.py`：`_stage_tile()`（`:244`）里调 `take(x, buffer=sym_buffer, routed=True)`；整个文件约 368 行 | **`deepgemm_prefill.py` 文件不存在**；main 没有这个 provider | 见 5.2：DeepGEMM-Ascend MegaMoE provider 的权重打包、`_stage_tile`、配置与 dispatcher/graph 接入 |
| **DSpark draft FFN** | 消费端和上面共用 `deepgemm_prefill.py::_stage_tile`；boundary 侧 `deepseek_v4_dspark.py` 的 `_draft_mhc_boundaries` + `npu_mega_moe_handoff_of(stage.mlp)`、`deepseek_v4_platform_stage.py` 的 `forward_with_mhc_state` / `_run_ffn` token-major identity | boundary 钩子已迁入当前 worktree；**真正消费的 `_stage_tile` 不在 main，所以仍不会命中** | 同 DeepGEMM-Ascend MegaMoE provider；另外 `#155` 的 DSpark FFN 接入依赖该 provider |
| **DSpark packed boundaries（可选 PR-8）** | `python/sglang/srt/models/deepseek_v4_dspark.py`：`_packed_mhc_boundaries()`（`:1245`）、`_can_fuse_swa()`（`:354`）；`python/sglang/srt/models/deepseek_v4.py`：`_V41fQKVIndexCache`（`:1584`）；`environ.py`：`SGLANG_NPU_DSV41_QKV_PACK_MXFP8`（`:1337`） | 以上符号均 0 命中 | packed QKV / SWA 融合模块；还依赖 `PR-4`、`PR-5`、`PR-7` |
| **反向 fence（不是 handoff 消费，但相关）** | `python/sglang/srt/models/deepseek_v4_platform_stage.py`：`fence_before_attn_post`（`:156`，调用 `wait_prefill_workspace_fence()` 在 `:188` / `:212`）；`deepseek_v4.py` 也在 `:200` 定义/导入、`:5401` 调用；目标实现在 `deepgemm_prefill.py::wait_prefill_workspace_fence()`（`:76`） | `fence_before_attn_post` 与 `wait_prefill_workspace_fence` 均 0 命中 | prefill workspace fence / MegaMoE provider（`#138`/`#181` 的 workspace/MoE 部分） |

### 5.2 DeepGEMM-Ascend MegaMoE provider 缺的配套（不只是 `_stage_tile` 32 行）

`#139` 里 `_stage_tile()` 接入 `take()` 的 diff 只有约 32 行，但它依赖的 provider 本体和配置都不在 main：

| 文件 | 1202 中的作用 | main `a231` 状态 |
| --- | --- | --- |
| `python/sglang/srt/hardware_backend/npu/moe/deepgemm_prefill.py` | DeepGEMM-Ascend 的权重打包（`prepare_deepgemm_prefill_weights` / `pack_shared_weights`）、`_stage_tile`、`run_deepgemm_mega_moe`、`wait_prefill_workspace_fence` | 文件不存在 |
| `python/sglang/srt/hardware_backend/npu/moe/config.py` | `AscendOpsConfig.fused_op_provider: str = "cann"`（`:42`），可选 `"deepgemm"`，并校验 `prefill == "fused_op"` | main 的 `AscendOpsConfig` 在 `python/sglang/srt/layers/moe/utils.py:151`，**没有 `fused_op_provider` 字段** |
| `python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py` | 按 `fused_op_provider == "deepgemm"` 选择 DeepGEMM provider（dispatch / combine / 权重准备等） | main 的 `ascend_ops.py` 只有 CANN fused_op 路径，无 deepgemm 分支 |
| `python/sglang/srt/hardware_backend/npu/moe/mega_moe.py` | 1202 中作为 provider 适配层；main 同名文件是 **CANN MegaMoE** 适配（`_get_symm_buffer` / `run_mega_moe`），不是 DeepGEMM provider | 文件存在，但内容不同，不是 handoff 要写的那个 consumer |
| `python/sglang/srt/hardware_backend/npu/graph_runner/breakable_npu_graph_backend.py`、`python/sglang/srt/layers/moe/mega_gate.py`、`python/sglang/srt/hardware_backend/npu/quantization/fp4_moe_methods.py`、`python/sglang/srt/arg_groups/fields/exec_.py`、`python/sglang/srt/models/deepseek_v2.py` | 1202 中引用 `deepgemm_prefill` / `fused_op_provider` 的 provider 选择、权重打包、图接入等配套 | main 没有对应 deepgemm provider 分支/配置 |

因此 main 上 producer 侧的能力探测：

```python
_stages_through_the_buffer(moe)
# 检查 dispatcher.moe_ascend_ops_config.fused_op_provider == "deepgemm"
```

在 main 上永远返回 `False`；即使 main 的 CANN `mega_moe.py` 也定义了 `_mega_moe_symm_buffer`，`mega_moe_destination()` 仍然返回 `None`，不会挂 handoff。

### 5.3 对齐时要确认的问题

1. **消费端模块 PR 的基线**：fused QKV、native WQKV、DeepGEMM-Ascend MegaMoE、packed QKV 分别由哪个 PR 把模块本体带进 main？是否已有分支可以直接作为我们加 `take()` 的基线？
2. **消费端 hunk 归属**：建议由我们提供消费端 `take()` / `fallback_scale_alg()` 改动及测试，但放在对应模块 PR/堆叠 PR 上；如果要求和 mHC 放同一个分支/PR，则需要把上面 5.1/5.2 的模块本体一起带入，范围从 mHC 扩大到多个模块（不推荐）。
3. **能力属性命名必须保持稳定**：`use_v41f_qkv_lora`、`_npu_wqkv_native_mxfp8_mode()`、`fused_op_provider == "deepgemm"`、`_mega_moe_symm_buffer`；如果其他模块改名，要同步更新 mHC 侧的 `npu_attention_handoff_of` / `mxfp8_handoff.py` 探测。
4. **fallback 数值一致性**：消费端 miss 路径必须传 `scale_alg=fallback_scale_alg()`（`SCALE_ALG_CEIL = 1`），与 `mega_mhc` epilogue 相同。
5. **反向 fence**：`fence_before_attn_post → wait_prefill_workspace_fence()` 归 prefill workspace / MoE PR，不放进 mHC PR。
