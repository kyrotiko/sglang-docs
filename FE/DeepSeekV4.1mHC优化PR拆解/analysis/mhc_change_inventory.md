# mHC 改动清单与代码映射

- 分支：`randgun/dsv41-perf-1202` @ `fd5cd0a24d`（下文行号均指该树）
- 共同基线：`fdb172c408`（2026-11-27）
- 主线对照：`origin/main` @ `7ee124b527`（2026-12-19）

## 1. 先看主线上已经有的部分

| 分支内容 | 主线状态 | 结论 |
| --- | --- | --- |
| `94d31dfb01` `[#1511] Fuse A3 and A5 mHC pre-mix with CANN V2`：删除 `dsv4_mhc.mix_stats_torch`，`_npu_combine_premix` 统一走 `mhc_pre_dpskv4` | 主线 `e67f5cc746`（`#53057`）是同一 backport 源 | **不需要再提 PR** |
| NPU mHC 入口 `_npu_combine_premix` / `post` 位于 `models/deepseek_v4_mhc.py` | 主线 `#53221`（`0b35e1ce13`，12-16）重构为 `platforms/npu.py::get_dsv4_model_ops()` → `hardware_backend/npu/dsv4/dsv4_mhc.py::{pre_with_stats,post}`；`deepseek_v4_mhc.py` 通过 `_model_ops.mhc.*` 调用 | 分支里对 `_npu_combine_premix` 的改动在 main 上必须移植到 `dsv4_mhc.py::pre_with_stats`；`post()` 分支结构也不同（main 已有 `#53273`） |
| `94d31dfb01` 改的 `test_deepseek_v4_platform_dispatch.py::TestNpuMhcSeam` | 主线 `#53221`/`#53273` 重构后该测试已变为 `test_npu_v41_non_arch35_post_dispatch` 等形式 | 不重复提 |
| NPU `deep_gemm.mega_mhc`、TileKernels/TileLang mHC kernel、`prefill_mhc_fp32_reuse`、`mxfp8_handoff`、`decode_pre_impl` | 主线 grep 均为 0 命中 | 需要新 PR |
| 消费 handoff 契约的其它模块：`v41f_qkv_lora`、`native WQKV reuse`、`deepgemm_prefill.py`（DeepGEMM-Ascend MegaMoE provider）；以及唯一的反向依赖 `wait_prefill_workspace_fence` | 主线均不存在 | 依赖方向是其它模块 import mHC 的 `mxfp8_handoff` helper（`take()` 等），mHC 侧只做能力探测；fence 是 mHC → workspace 的反向边。详见 [dependency_contracts.md](../design/dependency_contracts.md) |

## 2. 提交清单总表

只列与 mHC 相关的提交/子集。`C*` 列见下一节分类。

| 提交 | PR | 内容 | mHC 相关文件 | 分类 |
| --- | --- | --- | --- | --- |
| `94d31dfb01` | `#1511` | CANN V2 mHC pre-mix 回移 | `dsv4_mhc.py`、`deepseek_v4_mhc.py` | 基线，已在 main |
| `5104196243` | `#51` | `mega_mhc` on NPU + `_mhc_pre_impl` | `mhc_mega.py`、`deepseek_v4_mhc.py`、`environ.py`(无) | C1 |
| `800bf01c97` | `#48` | TileKernels mHC expansion | `dsv41_tile_kernels.py`(新 28)、`deepseek_v4.py` | C2 |
| `394d2b93d4` | `#44` | TileKernels mHC tail mixing | `dsv41_tile_kernels.py`(重复添加)、`deepseek_v4.py` | C5 |
| `be21288f2d` | `#48` 后续 | expand 阈值 `>0` → `>=2048` | `deepseek_v4.py` 1 行 | C2 |
| `6e258a4cca` | `#138` | 大提交：prefill 一批优化 | 新增 `prefill_mhc_fp32_reuse.py`、`prefill_mhc_premix_kernel.py`；`deepseek_v4_mhc.py` `_npu_combine_premix`；`environ.py`；`deepseek_v4_replay_tail.py`（相邻） | C3/C4 + 相邻 |
| `a0ee875f12` | `#139` | Mega-mHC 输出 MXFP8 handoff | 新增 `mxfp8_handoff.py`；`mhc_mega.py`；`deepseek_v4_mhc.py`；`deepseek_v4.py`；`deepseek_v4_platform_stage.py`；`environ.py`；`deepgemm_prefill.py`；新增测试 | H1 |
| `69172d4d2f` | `#149` | DSpark draft mHC boundaries | `deepseek_v4_dspark.py`；`deepseek_v4_platform_stage.py`；`environ.py` | C6 |
| `bc628e6688` | `#155` | DSpark draft FFN 入 MegaMoE（含 handoff） | `deepseek_v4_dspark.py`、`deepseek_v4_platform_stage.py`、测试 | H1/C6 相邻 |
| `d1bbcb80bb` | `#176` | 大提交：prefill metadata/tail | `mxfp8_handoff.py`、`deepseek_v4_mhc.py`、`deepseek_v4.py` | H2 |
| `cae2fbfe6a` | `#181` | 大提交：blocked MoE（8K chunk） | `deepseek_v4_mhc.py` 阈值 16384→8192；`deepseek_v4_platform_stage.py` handoff fence | C3 子集 + H1 相邻 |
| `7984c82f6b` | `#186` | 大提交：DSpark decode 一批优化 | `prefill_mhc_fp32_reuse.py`、`deepseek_v4_mhc.py`、`deepseek_v4_dspark.py`、`deepseek_v4.py`、`environ.py`、新增 `decode_diagnostics.py`、新增测试 | C3 子集 + C6 扩展 + H3 |

> `800bf01c97` 与 `394d2b93d4` 各自都新增了同一个 `dsv41_tile_kernels.py`（两个 PR 平行开发）；合入 1202 后文件只有一份。抽 PR 时以先合的那个带上该文件，后一个只改 `deepseek_v4.py`。

## 3. 按表格 5 行的代码映射

### 3.1 `mega_mhc`：post + mix states + Sinkhorn + combine + norm

**核心开关与分派（`5104196243`）**

- `python/sglang/srt/models/deepseek_v4_mhc.py:938-963` `_can_use_mega_mhc(cfg)` 增加 NPU 分支：
  - `cfg.cp_prefill` 永远 False；
  - NPU 下只要求 `cfg.mult == 4`、`cfg.hidden == 5120`、非 batch-invariant、`deep_gemm.get_num_sms() == 32`；
  - **不检查** `SGLANG_OPT_DSV41_MEGA_MHC_PREFILL`（那是 SM100/AMD 的开关）。
- `python/sglang/srt/models/deepseek_v4_mhc.py:1029-1095` `_post_fusion`：
  - 条件从 `next.extend and _can_use_mega_mhc(cfg)` 改成 `(next.extend or _is_npu) and _can_use_mega_mhc(cfg)`；
  - NPU 上跳过 CUDA 的 `accepts_mxfp8_deepgemm` 与 `mega_moe_input` producer；
  - 调 `mhc_mega_boundary(...)`（`python/sglang/kernels/ops/layernorm/mhc_mega.py:15`），产出 `updated, normalized, stats`，返回 `HcState(updated, pre, HcNormed(normalized), stats)`。
- `python/sglang/kernels/ops/layernorm/mhc_mega.py:9-12` 把模块级 `import deep_gemm` 从 `is_cuda()` 扩为 `is_cuda() or is_npu()`。

**MXFP8 handoff（`a0ee875f12`，后续 `d1bbcb80bb`/`bc628e6688`/`7984c82f6b` 扩展）**

Mega-mHC 在写 BF16 `normalized` 的同时，把同一个 next sublayer 输入再写成 MXFP8，省掉下一层独立的 `npu_dynamic_mx_quant`（MegaMoE 还省两次 `copy_`）。

- 新文件 `python/sglang/srt/hardware_backend/npu/dsv4/mxfp8_handoff.py`（249 行）：
  - `Mxfp8Handoff`（`:63`）与 `covers()`（`:73`）校验 rows/shape/dtype；
  - `has_mega_mhc_fp8_output()`（`:84`）通过 `signature` + `__doc__` 探测 DeepGEMM-Ascend 的 `mega_mhc` 是否接受 `y_fp8/y_gemm_sf/y_routed_sf`；
  - `handoff_enabled()`（`:105`）= `SGLANG_OPT_NPU_MHC_MXFP8_HANDOFF`（默认 True）&& 探测通过；
  - `fallback_scale_alg()`（`:109`）返回 `SCALE_ALG_CEIL=1`，保证 fallback 量化与 Mega-mHC epilogue 指数一致；
  - `stage()`（`:118`）/`take()`（`:123`）在 rows tensor 上挂 `_npu_mhc_mxfp8_handoff` 属性并在消费端校验；
  - 三种 destination：`mega_moe_destination()`（`:169`，row-major，写 DeepGEMM-Ascend `SymmBuffer` 的 `x/x_sf` 行）、`attention_destination()`（`:208`，column-major scratch，给 fused `v41f_qkv_lora`）、`native_attention_destination()`（`:225`，row-major scratch，给 native `wq_a/wkv`，`d1bbcb80bb` 添加）；
  - `handoff_sf_bytes()`（`:243`，`d1bbcb80bb` 添加）。
- `mhc_mega.py:31,85`：`mhc_mega_boundary` 增加 `y_routed_sf` 形参并传给 `deep_gemm.mega_mhc`；`moe_input` 仅 CUDA 路径使用。
- `deepseek_v4_mhc.py`：
  - `HcNextBoundary.npu_mxfp8` 字段（`:271`）与 `make_boundary(..., npu_mxfp8=)`（`:398,417`）；
  - `npu_attention_handoff_ready()`（`:303`，只有 decode/target verify 能用 fused QKV）；
  - `npu_mega_moe_handoff_of(mlp)`（`:316`）返回 `mega_moe_destination` 的 producer；
  - `npu_attention_handoff_of(self_attn)`（`:336`，`d1bbcb80bb` 重写）：`use_v41f_qkv_lora` + FlashMLA backend 走 `attention_destination`；`_npu_wqkv_native_mxfp8_mode()` 支持时走 `native_attention_destination`，并跳过 `late_layer_start` 的整块 tail 行；
  - `_post_fusion`（`:1047-1089`）：`_is_npu` 时先调用 `next.npu_mxfp8(y)` 拿 destination，把 `x_fp8/sf` 传给 `mhc_mega_boundary`，随后 `stage(normalized, handoff)` 挂 tag 并返回 `HcNormed`（不进 `HcQuantized`，避免 NPU linear 误读 tuple）。
- 消费端：
  - `python/sglang/srt/hardware_backend/npu/moe/deepgemm_prefill.py:244-267` `_stage_tile` 调 `take(x, buffer=sym_buffer, routed=True)`，命中则跳过 quantize + copy；
  - `python/sglang/srt/models/deepseek_v4.py:2149-2151` `_forward_prepare_v41f_qkv_lora` 调 `take(x, routed=False)` 直接用 `staged.x_fp8/staged.sf`（`a0ee875f12`）；
  - `deepseek_v4.py:348-367` `_mxfp8_shared_input_quant` NPU 分支支持 `take(x, routed=True)`（`d1bbcb80bb`）；
  - `deepseek_v4.py:2988-3024` `_shared_native_prefill_mx_input` 同样消费 routed handoff（`d1bbcb80bb`），配合 `:2946-2986` `_npu_wqkv_native_mxfp8_mode`；
  - `deepseek_v4_platform_stage.py:239-257` `_init_boundaries` 把 `npu_mega_moe_handoff_of(self.mlp)` 接到 `local_boundary`，`npu_attention_handoff_of(next.self_attn)` 接到 `next_boundary`。
- 与 handoff 配套的 fence（`cae2fbfe6a`）：`deepseek_v4_platform_stage.py:154-160,187-188,210-212` 当 `local_boundary.npu_mxfp8 is not None` 时把 `wait_prefill_workspace_fence()` 提前到 attention post 之前（Mega-mHC 会写 EP buffer）；依赖 `#138` 引入的 prefill workspace fence（`deepgemm_prefill.py`，非 main）。

**DSpark draft 的 mega_mhc（`69172d4d2f` + `bc628e6688` + `7984c82f6b`）**

- `python/sglang/srt/models/deepseek_v4_dspark.py:1001-1006` `use_npu_draft_mega_mhc = hc_pre_from_prev_sublayer and SGLANG_NPU_DSPARK_MEGA_MHC and _is_npu and is_npu_arch35()`；`:995` `_draft_identity_seeds`。
- `:1219-1242` `_draft_mhc_boundaries`（cached_property）：每 stage 一组 `(ffn_boundary, next_attention_boundary)`；`:1237` 给 FFN boundary 挂 `npu_mega_moe_handoff_of(stage.mlp)`（`bc628e6688` 加）。
- `:1244-1254` `_packed_mhc_boundaries`（`7984c82f6b`）：把 next_attention boundary 的 `npu_mxfp8` 替换为 `attention_destination`。
- `:1256-1268` `_entry_premix`（`7984c82f6b`）：按 capacity 缓存 identity pre-mix（`seed[:,0]=1`），图可复读 warmup 分配。
- `:1326-1338` `_forward_impl`：启用时构造 `HcState(x, pre=_entry_premix(...))`，逐 stage 调 `stage.forward_with_mhc_state(...)`；`:1276-1321` 准备 `_V41fQKVIndexCache` / `packed_stages`（含 `SGLANG_NPU_DSV41_QKV_PACK_MXFP8`）。
- `python/sglang/srt/models/deepseek_v4_platform_stage.py:590-664` `NonCudaDSparkMixin._forward_hc_pre_from_prev` 改为委托 `forward_with_mhc_state()`；`forward_with_mhc_state` 把原来的四步重写成 HcState 流程，FFN 边界存在时走 `run_attn_post`，下一 attention 存在时走 `run_moe_post`（`69172d4d2f`）。
- `deepseek_v4_dspark.py:1527-1556` `post_load_weights`：清理两个 cached property，并在 `_is_npu and stage.stage_id == 0` 时从 `SGLANG_NPU_DSPARK_ENTRY_HC_PRE_IMPL` 设置 `stage.attn_hc = stage.attn_hc._replace(decode_pre_impl=...)`（`7984c82f6b`）。

### 3.2 `expand`：`[T,H] → [T,4,H]`

提交：`800bf01c97`（`#48`）+ `be21288f2d`（阈值）。

- 新文件 `python/sglang/srt/hardware_backend/npu/dsv41_tile_kernels.py`（28 行）：
  - `_load_tile_kernels_op(module, name)`（`:14`）：先 `find_spec("tile_kernels")` / `tilelang` / `tilelang.ascend`，缺失返回 None；`import_module("tile_kernels.{module}")` 取 op，命中打 `DSV41_TILE_KERNELS=...` info；
  - `get_tile_kernels_op(device, module, name)`（`:25`）：仅当 `device.type == "npu"` 且 `is_npu_arch35()` 才加载。
- `python/sglang/srt/models/deepseek_v4.py:5803-5829`（`DeepseekV4Model._forward_impl` embedding 展开）：
  - 条件：`device.type == "npu"`、`hc_pre_from_prev_sublayer`、`hc_mult == 4`、`rows >= 2048`、bf16、`hidden % 128 == 0`、contiguous；
  - 调 `op = get_tile_kernels_op(device, "mhc", "expand_to_mhc_fwd")`，命中则 `op(hidden_states, expanded)`（`[T,H]→[T,4,H]`），否则回退现有 Triton `hc_broadcast(hidden_states, hc_mult)`。
- 行数阈值由 `be21288f2d` 从 `> 0` 改为 `>= 2048`（小批量保留 Triton 更快）。
- 无测试。

### 3.3 `mix stats`：从 4 流残差算 `(pre, post, comb)`

**默认路径（已有 + `5104196243` 的 impl 选择）**

- `deepseek_v4_mhc.py:654-736` `_npu_combine_premix`：组装 `apply_pre`（首层 identity one-hot），调 `sgl_kernel_npu.operators.hyper_conn.mhc_pre_dpskv4(..., pre_mix=apply_pre, return_pre=True, impl=impl)`，把返回的 `(pre, post_mix, comb)` 存进 `state.stats`，返回 `hc.norm(y)`。
- `deepseek_v4_mhc.py:639-651` `_mhc_pre_impl()`（`5104196243` 引入）：
  - `SGLANG_MHC_IMPL` 环境变量直接覆盖（注意这是直接读 `os.environ`，不在 `envs` 注册）；
  - 否则 `sgl_kernel_npu.operators.utils.cann.detect_cann_version()`：`9.2.*` → `"cann_recipes_infer_cann920"`，其余（如 9.3）→ `"torch_native"`；异常 → `"auto"`。
  - `#1511` 曾删除 `impl=` 固定 pin，`#51` 又以动态选择重新加回。

**FP32 复用路径（`6e258a4cca` `#138` + `cae2fbfe6a` `#181` 阈值）**

- 新文件 `python/sglang/srt/hardware_backend/npu/prefill_mhc_fp32_reuse.py`（`#138` 版 70 行）：
  - `mhc_pre_reuse_fp32(x, fn, scale, base, hc_mult, sinkhorn_iters, hc_eps, rms_norm_eps, pre_mix)`（`:34`）；
  - 用 `F.linear(flat.float(), fn.float())` 保完整 GEMM 与 FP32 归约顺序，`flat.square_()` 复用原地内存再算 `rsqrt(mean+eps)`；
  - 手写 sigmoid/softmax/Sinkhorn（与 CANN ReduceSum 树一致）；
  - combine 时若 `x.shape[1:] == (4, 5120)` 调 TileLang `prefill_mhc_premix(x, weights)`，否则 FP32 `weighted.sum(1)`。
- `deepseek_v4_mhc.py:692-720`（`#138`）：当 `SGLANG_NPU_PREFILL_MHC_REUSE_FP32`（默认 False）且 `impl == "torch_native"`、`rows >= 8_192`（`#138` 原为 16_384，`#181` 改）、`device.type == "npu"`、bf16、contiguous、非 grad、`get_forward().is_extend_in_batch`、不在 prefill graph scope、非 capture、`apply_pre` 形状匹配时走 `mhc_pre_reuse_fp32`；否则走 `mhc_pre_dpskv4(..., impl=impl)`。
- `environ.py:2301`：`SGLANG_NPU_PREFILL_MHC_REUSE_FP32 = EnvBool(False)`。

**decode fused Sinkhorn（`7984c82f6b` `#186` 子集）**

- `prefill_mhc_fp32_reuse.py` 最终版（94 行，`:34-94`）增加 `fused_sinkhorn: bool = False` 关键字参数（`:45`）：
  - `:58-65` 为 True 时 `from tile_kernels.mhc.sinkhorn_kernel import mhc_sinkhorn_fwd; normalized = torch.empty_like(comb); mhc_sinkhorn_fwd(comb, normalized, sinkhorn_iters, hc_eps)`；注释说明它覆盖 row softmax+eps、首次列归一化、其余 row/col 对；
  - `:72-85` combine 选路：形状 `(4,5120)` 且（非 fused_sinkhorn 或 `SGLANG_NPU_DSV41_DECODE_POSTOPS` 且 `decode_fast_path_enabled(SGLANG_NPU_DSV41_DECODE_FUSED_PREMIX)`）→ `prefill_mhc_premix`；若 fused_sinkhorn 但 decode premix 子开关未开，则走 `(x.float()*weights).sum(1)`。
- `deepseek_v4_mhc.py:149` `HcSubLayer` 增加 `decode_pre_impl: Optional[str] = None`；`:679-680` decode 时用 `hc.decode_pre_impl` 覆盖 `impl`。
- `deepseek_v4_mhc.py:681-691` `decode_sinkhorn = SGLANG_NPU_DSV41_DECODE_FUSED_SINKHORN and impl == "torch_native" and cfg.mult == 4 and x.dtype == bf16 and not grad and not extend_in_batch and not is_in_prefill_graph_scope()`；`:692-720` 满足时走 `mhc_pre_reuse_fp32(..., fused_sinkhorn=True)`。
- `deepseek_v4_dspark.py:1536-1538`：`SGLANG_NPU_DSPARK_ENTRY_HC_PRE_IMPL` 设置 stage-0 的 `decode_pre_impl`（「DSpark 入口跑 native HcPre」）。
- `decode_diagnostics.py`（17 行，`#186` 新增）：`decode_fast_path_enabled(option)` 首次解析 env 并缓存，关闭时打 warning；`prefill_mhc_fp32_reuse.py` 仅为了用这个 helper 而依赖它，抽 PR 时可考虑内联或单独带这个小文件。
- 测试：`test/registered/npu/basic_function/speculative_inference/test_npu_dsv41_decode_sinkhorn.py`（37 行，`#186` 新增）。用 `rows ∈ {1,8,32}` 在 Ascend 950 的 `NPUGraph` 里对比 `mhc_pre_reuse_fp32(..., fused_sinkhorn=True)` 与 `mhc_pre_dpskv4(..., impl="torch_native")`：`comb` 用 atol/rtol=2e-6，其余三项 exact。

### 3.4 `combine`：用上一子层的 pre 收 4 流成 1 流，再 RMSNorm

提交：`6e258a4cca`（`#138`，kernel 新增），后续 `7984c82f6b`（`#186`，decode 子门控）。

- 新文件 `python/sglang/srt/hardware_backend/npu/prefill_mhc_premix_kernel.py`（55 行）：
  - `@tilelang.jit` `_premix(dim, num_cores)` → `fused_mhc_premix(residual[T,4,dim] bf16, weights[T,4] fp32, output[T,dim] bf16)`（`:18`）；
  - `T.Kernel(num_cores)` + `T.Persistent([rows], num_cores, core, num_stages=2)`，双缓冲 `x/scales/out`；
  - 每个 `part` 以 64 为向量宽算 `a=stream0*w0, b=stream1*w1, c=stream2*w2, d=stream3*w3`，按 `(a+c)+(b+d)` 的加法树（匹配 CANN ReduceSum 顺序）再转 bf16 写出；
  - 包装 `prefill_mhc_premix(residual, weights)`（`:50`）要求 residual 为连续 4 流 bf16、weights 为 fp32 连续。
- 调用点只有 `prefill_mhc_fp32_reuse.py:72-85`；**RMSNorm 不在这条 kernel 里**，由 `_npu_combine_premix` 末尾 `hc.norm(y)` 做（即表格备注里与 `mhc_pre_dpskv4+norm` 对比的对象）。分支里没有 A/B 数据，需要实测确认。
- `SGLANG_NPU_DSV41_DECODE_FUSED_PREMIX = EnvBool(True)`（`environ.py:2362`）是 `#186` 新增的 decode 细开关，和 `DECODE_POSTOPS` 一起决定 decode fused_sinkhorn 时是否也用这个 premix kernel。

### 3.5 `tail`：`[T,4,H] → [T,H]`（LM head 前）

提交：`394d2b93d4`（`#44`）。

- `python/sglang/srt/models/deepseek_v4.py:5999-6034`（`DeepseekV4Model._forward_impl` 尾部）：
  - `pre_hc_head = hidden_states.flatten(1)` 后，若 `hc_pre_from_prev_sublayer`：
    - 条件：`pre_hc_head.device.type == "npu"`、`hc_mult == 4`、`rows > 0`、bf16、contiguous；
    - `op = get_tile_kernels_op(pre_hc_head.device, "mhc", "mhc_pre_apply_mix_fwd")`；
    - 命中：`streams = pre_hc_head.view(rows, hc_mult, -1)`，`mix = last_pre.reshape(rows, hc_mult).float().contiguous()`，`op(streams, mix, hidden_states)`（输出 `[rows, hidden]`）；
    - 否则回退 `mhc_combine(pre_hc_head, last_pre, hc_mult, hidden_states.dtype)`。
  - 与 `expand` 不同：**没有 rows 下限**（每次 forward 仅一次，任何 batch 都尝试），但要经过 `dsv41_tile_kernels` 的 `is_npu_arch35()` 门。
- 无测试。

## 4. 支撑链路与横切改动

### 4.1 开关汇总（均为 `dsv41-perf-1202` 最终值）

| 开关 | 默认 | 引入提交 | 用途 |
| --- | --- | --- | --- |
| `SGLANG_NPU_PREFILL_MHC_REUSE_FP32` | False | `#138` | prefill FP32 复用路径（`rows>=8192` + torch_native） |
| `SGLANG_NPU_DSV41_DECODE_FUSED_SINKHORN` | False | `#186` | decode 用 TileKernels `mhc_sinkhorn_fwd` |
| `SGLANG_NPU_DSV41_DECODE_POSTOPS` | False | `#186` | decode 后处理总门；mHC 只把它当时 premix 的子门（同一开关也被 `ascend_dsv4_backend.py:1828,1957` 与 `deepseek_v4.py:6780` 的非 mHC 逻辑使用） |
| `SGLANG_NPU_DSV41_DECODE_FUSED_PREMIX` | True | `#186` | decode premix 子门（默认开，但受 `DECODE_POSTOPS` 约束） |
| `SGLANG_NPU_DSPARK_ENTRY_HC_PRE_IMPL` | `""` | `#186` | DSpark stage-0 的 `decode_pre_impl` 字符串 |
| `SGLANG_NPU_DSPARK_MEGA_MHC` | False | `#149` | DSpark draft 走 mega_mhc boundaries |
| `SGLANG_OPT_NPU_MHC_MXFP8_HANDOFF` | True | `#139` | Mega-mHC 写 next input 的 MXFP8 pair |
| `SGLANG_NPU_DSV41_QKV_PACK_MXFP8` | False | `#186` | 无 handoff 时 fused QKV 用 TileKernels `per_token_cast` 写 column-major scale（handoff 的 fallback/相邻优化） |
| `SGLANG_NPU_DECODER_TAIL_GRAPH_PRESERVE_MHC_STATE` | False | `#138` | NPU tail graph 携带 `HcState` 的 `HcNormed`/`stats` |
| `SGLANG_MHC_IMPL`（直接读 `os.environ`） | 未设 | `#51` | 覆盖 `mhc_pre_dpskv4` 的 impl 选择 |

### 4.2 tail graph 的 mHC 状态（相邻模块）

- `72e724b54c`（`#85`）在 `deepseek_v4_replay_tail.py:928` 增加 `_layer_stack_npu`，用 `mhc_stream_mean(state.residual)`（`:967-970`）与 `forward_hc_pre_from_prev` 让 NPU tail graph 走 HcState 栈。
- `6e258a4cca`（`#138`）在 `deepseek_v4_replay_tail.py` 增加：
  - `_flatten_npu_tail_state(state)`（`:170`）：把 `HcNormed.rows` 与 `state.stats` 的 3 个张量一起作为 graph IO；`_agree_on_mhc_schema`（`:432`）用 CPU all-gather 让 DP ranks 对「是否携带 pre/normed/stats」取得一致，否则回退 eager；
  - `:491-496` `preserve_mhc_state` 门 + `state_key` 纳入 graph key。
- 这些属于 prefill/tail graph 模块的配套，不是表格 5 行的优化本体；拆 PR 时应交给 tail graph 的 PR，或至少保持 `HcState` 字段契约不变。

### 4.3 测试清单（mHC 相关）

| 文件 | 引入 | 覆盖 |
| --- | --- | --- |
| `test/registered/npu/basic_function/speculative_inference/test_npu_dsv41_decode_sinkhorn.py` | `#186` | `mhc_pre_reuse_fp32(fused_sinkhorn=True)` 与 `mhc_pre_dpskv4(torch_native)` 在 NPUGraph 回放下一致（仅 Ascend 950） |
| `test/registered/unit/npu/moe/test_npu_mhc_mxfp8_handoff.py` | `#139` 新增，`#155` 扩展 | destination 校验/取用/stage、vendor 签名探测、fallback scale_alg、`_stage_tile` 跳过 quantize、`mega_mhc` 只接一个 scale destination |
| `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py` | `#1511`（已在 main） | NPU combine/pre/post 分派；**不覆盖**新增的 fp32 reuse / decode sinkhorn / mega_mhc NPU |

未覆盖（分支里无测试）：`expand_to_mhc_fwd`、`mhc_pre_apply_mix_fwd`、`mhc_pre_reuse_fp32`（prefill 路径）、`prefill_mhc_premix`、NPU `_can_use_mega_mhc`、DSpark `forward_with_mhc_state`。

## 5. 主线适配注意点

1. **入口位置变了。** 主线 `deepseek_v4_mhc.py::_combine` 在 `_model_ops is not None and cfg.pre_from_prev` 时调 `_model_ops.mhc.pre_with_stats(hc, x, apply_pre)`，返回 `(mixed, stats)`，由调用方 `norm(mixed)`；NPU 实现是 `hardware_backend/npu/dsv4/dsv4_mhc.py::pre_with_stats`。因此：
   - `_mhc_pre_impl` / `impl=` 选择、`prefill_mhc_fp32_reuse`、`decode_sinkhorn`、`decode_pre_impl` 这些分支都应落在 `dsv4_mhc.py::pre_with_stats`（或从它调用的新模块），而不是复制回 `deepseek_v4_mhc.py`；
   - `pre_with_stats` 返回的 `mixed` 是 **norm 之前** 的 `y`，与分支 `_npu_combine_premix` 直接 `norm(y)` 不同，搬迁时不要重复或漏掉 norm。
2. **`HcSubLayer` 字段。** 主线已有 `sm103_packed: Optional[torch.Tensor] = None`，分支是 `decode_pre_impl: Optional[str] = None`（同位置、不同基线）；合并时要追加字段，不能覆盖 `sm103_packed`。
3. **`mhc_mega.py` 签名。** 主线 `mhc_mega_boundary` 目前只有 `y_fp8/y_gemm_sf/moe_input`；`y_routed_sf`（`a0ee875f12`）与 `is_npu` import（`5104196243`）是分支新增，直接改即可，但注意 CUDA 调用方的关键字参数兼容（`moe_input` 仍保留）。
4. **`_post_fusion` 结构。** 主线 `_post_fusion` 的 CUDA/AMD 分支与分支一致，但分支新增的 `npu_mxfp8` handoff 分支需要保留 `HcQuantized` 仅在 CUDA `y_fp8` 路径的行为；NPU handoff 走 `stage(HcNormed)` 而不是 `HcQuantized`，注释已写明原因。
5. **`deepseek_v4.py` 基线差异大。** 分支 1202 缺主线的 `#53221` 等重构、多了大量非 mHC 的 NPU 优化；`expand`（embedding 处）与 `tail`（`pre_hc_head` 后）在 main 上位置存在（main `deepseek_v4.py:4826`、`:4992` 附近），可以直接按同样条件插入。`_forward_prepare_v41f_qkv_lora`、`_shared_native_prefill_mx_input`、`_npu_wqkv_native_mxfp8_mode` 则 **在 main 不存在**。
6. **消费端模块不在 main（依赖方向：其它模块 → mHC）**：`deepgemm_prefill.py`（MegaMoE DeepGEMM provider）、`v41f_qkv_lora`、native WQKV reuse 这些模块是 handoff 的消费者；它们合入时 import mHC 的 `mxfp8_handoff` helper（`take()` / `fallback_scale_alg()` / `handoff_sf_bytes()`）并暴露能力属性。mHC 的 handoff 框架/生产者可以独立先合，无消费者时返回 None、走原量化 fallback。唯一反向依赖是 `#181` 的 `fence_before_attn_post` → `wait_prefill_workspace_fence()`（prefill workspace 模块）。完整矩阵与消费端接入点见 [dependency_contracts.md](../design/dependency_contracts.md)。

## 6. 风险与待验证

- **性能结论缺口**：`fused_mhc_premix` 相对 `mhc_pre_dpskv4 + norm` 的收益没有记录；`expand` 的 rows>=2048 与 `tail` 全量启用只有提交说明，没有实测表。
- **默认行为变化**：`SGLANG_OPT_NPU_MHC_MXFP8_HANDOFF` 默认 **True**，`SGLANG_NPU_DSV41_DECODE_FUSED_PREMIX` 默认 **True**，且 `mega_mhc` 在 NPU 上不检查 `SGLANG_OPT_DSV41_MEGA_MHC_PREFILL`。上游 review 可能要求全部改为 opt-in 或加 arch 校验。
- **硬依赖缺失时的异常**：`prefill_mhc_premix_kernel.py` 顶层 `import tilelang`/`tile_kernels`；`prefill_mhc_fp32_reuse.py::fused_sinkhorn` 直接 `from tile_kernels.mhc.sinkhorn_kernel import mhc_sinkhorn_fwd` 没有 try/except。默认关闭时不会触发，但若从其它环境开 env 需要明确报错或回退。
- **共享开关耦合**：`prefill_mhc_fp32_reuse.py` 的 decode premix 用了 `SGLANG_NPU_DSV41_DECODE_POSTOPS`，这个开关同时控制非 mHC 的 indexer/decode 后处理逻辑；拆 PR 时可评估是否换成 mHC 自己的开关。
- **大提交拆 hunk 的冲突风险**：`#138`、`#176`、`#186`、`#181` 都同时改 `deepseek_v4.py` / `deepseek_v4_platform_stage.py` / `deepseek_v4_dspark.py`，后续合并顺序若与本文不同，需要按符号（不是按行号）重新摘取。
