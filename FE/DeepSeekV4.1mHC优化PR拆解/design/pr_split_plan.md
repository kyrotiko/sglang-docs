# mHC 优化 PR 拆分方案

- 源分支：`randgun/dsv41-perf-1202` @ `fd5cd0a24d`
- 目标：`sgl-project/sglang:main`（分析时 `7ee124b527`）
- 原则：每个 PR 只承担一个可独立验证的 mHC 能力；大提交里只摘 mHC hunk，其余留给对应模块负责人。

## 0. 当前迁移范围（2026-12-25）

下文的 PR 编号和代码位置保留作 **1202 原始拆分记录**。根据 [P250 post1 的 A/B 和 profiling](../validation/a5_mhc_post1_20261223.md)，本次合入范围调整如下：

- PR-2 只保留 NPU Mega-mHC 融合。无融合时完全沿用 main 的 `pre_with_stats`，不指定 `impl`，让 `sgl-kernel-npu` 选择支持 `pre_mix` 的实现。既不按 CANN 版本强制 `torch_native`，也不另行固定某个 CANN 算子。
- PR-3、PR-4 暂不迁入：FP32 复用、TileLang premix 和 Decode fused Sinkhorn 均依赖 native 分支，连同专用开关、DSpark 入口实现覆盖和相应测试从本次补丁移出。独立的 DSpark draft 边界和权重重载时的边界缓存失效保留。此前的 `native` / `reuse` 试验入口只用于复现历史实验树。
- 当前工作树只包含 PR-1、PR-2 和 PR-7 的 BF16 融合部分。PR-5、PR-6 及 PR-7 中为保留 MXFP8 tag 而改写的 FFN 输入处理留给独立的 handoff PR。初版提交 `2d6b89baf4` 可用于对照。拆分不改变已有 CUDA MXFP8 接口，也不要求先接通 fused QKV、native WQKV 或 MegaMoE。
- [12 月 24 日的 A5 采集](../validation/a5_mega_mhc_20261224.md)来自拆分前的实验树。两组每卡均有 218 次 `DynamicMxQuant`，未测到 handoff 收益；不能把这轮数据标为拆分后的重测结果。

## 1. 依赖关系

```
PR-2 Mega-mHC boundary (NPU) ──┬──> PR-3 prefill FP32 reuse + TileLang premix ──> PR-4 decode fused Sinkhorn
                               │                                                    │
                               ├──> PR-7 DSpark draft Mega-mHC boundaries          │
                               │
                               └──> PR-5 MXFP8 handoff（MegaMoE + fused QKV）──┬──> PR-6 native WQKV handoff（可选）
                                                                              └──> PR-8 DSpark packed boundaries（可选）

PR-1 TileKernels expand / tail（独立，无前置）
```

- PR-1 完全独立。
- PR-2 是 PR-3/4/5/7 的前置（NPU mega_mhc 与 `_mhc_pre_impl`）。
- PR-3 → PR-4 是同一文件（`prefill_mhc_fp32_reuse.py`）的两阶段：先 FP32 复用/premix，再加 decode sinkhorn 与 DSpark entry 覆盖。
- **PR-5 的 handoff 框架/生产者只依赖 PR-2，可以独立先合**：没有消费者时 `npu_*_handoff_of()` 返回 None，自动走原量化 fallback。fused QKV / native WQKV / DeepGEMM MegaMoE / DSpark packed 属于其它模块的消费端，它们 import 本 PR 的 `mxfp8_handoff` helper 并接 `take()`，**依赖方向是它们 → mHC**；完整矩阵与接入点见[依赖与被依赖关系](dependency_contracts.md)。唯一反向依赖是 `#181` 的 `fence_before_attn_post` → `wait_prefill_workspace_fence()`，留给 workspace/MoE PR。
- PR-6/PR-8 的消费端依赖其他模块功能（native WQKV reuse、packed QKV/decode），可以最后做或暂缓；它们同样需要消费本 PR 的 `mxfp8_handoff` 契约。

## 2. 已确认不需要提的改动

| 分支提交 | 原因 |
| --- | --- |
| `94d31dfb01`（`#1511` CANN V2 pre-mix） | main 已有同源 `e67f5cc746`（`#53057`）；相应分派测试已被 `#53221`/`#53273` 重构（见 main 的 `test_deepseek_v4_platform_dispatch.py::test_npu_v41_non_arch35_post_dispatch` 与 `test/registered/unit/npu/dsv4/test_npu_dsv4_mhc.py`） |
| `#138`/`#176`/`#186` 里非 mHC hunk | 属于 prefill workspace、native WQKV reuse、DSpark indexer/decode、blocked MoE 等模块，见 §4 |

## 3. PR 明细

### PR-1：NPU mHC `expand` / `tail` 使用 TileKernels

- **源提交**：`800bf01c97`（`#48`，expand）+ `be21288f2d`（阈值 2048）+ `394d2b93d4`（`#44`，tail）
- **文件**：
  - 新增 `python/sglang/srt/hardware_backend/npu/dsv41_tile_kernels.py`（`get_tile_kernels_op`，仅 `is_npu_arch35()` + tile_kernels/tilelang 存在时返回 op）；
  - `python/sglang/srt/models/deepseek_v4.py`：
    - embedding 展开（分支 `:5803-5829`）：NPU + `hc_pre_from_prev_sublayer` + `hc_mult==4` + `rows>=2048` + bf16 + `hidden%128==0` + contiguous → `expand_to_mhc_fwd`，否则 `hc_broadcast`；
    - LM head 前 tail（分支 `:5999-6034`）：NPU + `hc_mult==4` + bf16 + contiguous → `mhc_pre_apply_mix_fwd`，否则 `mhc_combine`。
- **抽取方式**：`394d2b93d4` 也新增了同一份 `dsv41_tile_kernels.py`，只要保留一份；两个调用点都包在 `if op is not None` 里，缺依赖自动回退。
- **可拆选项**：若 reviewer 嫌一个 PR 两件事，可拆 PR-1a（loader + expand）和 PR-1b（tail，依赖 1a）；由于都只有约 50 行、共享 loader，**推荐一个 PR**。
- **验证**：分支没有测试；建议补 CPU 单测用 fake `tile_kernels` 模块验证条件分支/回退（或至少在 device-free 测试里 patch `get_tile_kernels_op` 返回 fake op，断言输入形状与 fallback 路径）。A5 上分别对 `rows < 2048` / `>= 2048` 与 `hc_broadcast` 对比数值，tail 对比 `mhc_combine`。

### PR-2：NPU Mega-mHC boundary 与 `mhc_pre` impl 选择

- **源提交**：`5104196243`（`#51`）
- **文件与 hunk**：
  - `python/sglang/kernels/ops/layernorm/mhc_mega.py`：`is_npu()` 时也 `import deep_gemm`；
  - `python/sglang/srt/models/deepseek_v4_mhc.py`：
    - `_can_use_mega_mhc` NPU 分支（`:938-963`）：`mult==4 && hidden==5120 && !batch_invariant && deep_gemm.get_num_sms()==32`（注意不查 `SGLANG_OPT_DSV41_MEGA_MHC_PREFILL`）；
    - `_post_fusion`（`:1029-1038`）：条件改为 `(next.extend or _is_npu) and _can_use_mega_mhc(cfg)`；NPU 上跳过 CUDA 的 `accepts_mxfp8_deepgemm` / `mega_moe_input` producer；
    - `_mhc_pre_impl()`（`:639-651`）：按 CANN 版本选择 `cann_recipes_infer_cann920` / `torch_native`，支持 `SGLANG_MHC_IMPL` 覆盖；
  - **主线适配**：`_mhc_pre_impl` 和 `impl=` 参数在 main 上属于 `hardware_backend/npu/dsv4/dsv4_mhc.py::pre_with_stats`（主线 `#53221` 后 `_npu_combine_premix` 已不在 `deepseek_v4_mhc.py`），需要把 `impl` 选择放到 `dsv4_mhc.py` 并由 `pre_with_stats` 传入 `mhc_pre_dpskv4`。
- **依赖**：无（main 已有 `mhc_mega.py` 与 `HcNextBoundary`）。
- **风险 / 待确认**：NPU 路径是否应该受 `SGLANG_OPT_DSV41_MEGA_MHC_PREFILL` 或显式新 env 控制；`deep_gemm.get_num_sms()==32` 是否足够判定 arch（`#1603` 在 release 分支后来另加了 `is_npu_arch35()` 与 decode env，可参考但不在本分支）。
- **验证**：`test/registered/kernels/ops/layernorm/test_mega_mhc_seams_hip.py`（AMD/CUDA 回归）+ CPU 上 mock `deep_gemm` / `is_npu` 的分派测试；A5 上 `SGLANG_OPT_DSV41_MEGA_MHC_PREFILL=1` 与关闭对照。

### PR-3：NPU prefill mHC FP32 复用路径 + TileLang `fused_mhc_premix`

- **源提交**：`6e258a4cca`（`#138`）的 mHC 子集 + `cae2fbfe6a`（`#181`）的阈值 1 行
- **文件与 hunk**：
  - 新增 `python/sglang/srt/hardware_backend/npu/prefill_mhc_fp32_reuse.py`（**取 `#138` 当时的 70 行版本**，不要带 `#186` 的 `fused_sinkhorn` 与 `decode_diagnostics` 依赖）；
  - 新增 `python/sglang/srt/hardware_backend/npu/prefill_mhc_premix_kernel.py`（55 行，TileLang `fused_mhc_premix`）；
  - `deepseek_v4_mhc.py` `_npu_combine_premix` 分支（分支 `:692-720`）：`SGLANG_NPU_PREFILL_MHC_REUSE_FP32 && impl=="torch_native" && rows>=8_192 && npu && bf16 && contiguous && !grad && is_extend_in_batch && !prefill_graph_scope && !capturing && apply_pre 形状匹配` → `mhc_pre_reuse_fp32`；否则 `mhc_pre_dpskv4(..., impl=impl)`；
  - `environ.py`：新增 `SGLANG_NPU_PREFILL_MHC_REUSE_FP32 = EnvBool(False)`（分支 `:2301`）；
  - **主线适配**：如上，这段逻辑要落在 `dsv4_mhc.py::pre_with_stats`（返回 norm 前的 `y, (pre, post, comb)`）。
- **依赖**：PR-2（需要 `_mhc_pre_impl` 与 `impl` 参数）。
- **验证**：分支无测试；建议 CPU 单测 `mhc_pre_reuse_fp32` 的数值路径（可在 CPU torch 上对比原公式）与 gate 条件；A5 上 `rows<8192` / `>=8192`（真实 prefill batch）数值与 `mhc_pre_dpskv4+norm` 对比，并做表格里要求的 `fused_mhc_premix` vs `mhc_pre_dpskv4+norm` A/B（目前没有数据）。
- **风险**：`prefill_mhc_premix_kernel.py` 顶层 import `tilelang`/`tile_kernels`，只在 `(T,4,5120)` 且 gate 命中时才会被 import，但若 A5 镜像缺包会抛 ImportError；建议按需 import 或加 try/except 回退。

### PR-4：NPU decode mHC fused Sinkhorn（+ DSpark entry HcPre）

- **源提交**：`7984c82f6b`（`#186`）的 mHC 子集
- **文件与 hunk**：
  - `python/sglang/srt/hardware_backend/npu/prefill_mhc_fp32_reuse.py`（在 PR-3 之上）：
    - `fused_sinkhorn: bool = False`（`:45`）；`:58-65` 调 `tile_kernels.mhc.sinkhorn_kernel.mhc_sinkhorn_fwd(comb, normalized, sinkhorn_iters, hc_eps)`；
    - `:72-88` combine 选路（`(4,5120)` 且 decode premix 开启时 `prefill_mhc_premix`，否则 torch sum）；
  - `python/sglang/srt/hardware_backend/npu/dsv4/decode_diagnostics.py`（17 行，或把 `decode_fast_path_enabled` 内联，避免为一个 2 行 helper 引新文件；若保留则按原文带入）；
  - `deepseek_v4_mhc.py`：
    - `HcSubLayer` 追加 `decode_pre_impl: Optional[str] = None`（主线已有 `sm103_packed`，不要覆盖）；
    - `_npu_combine_premix`（主线 `dsv4_mhc.pre_with_stats`）：`if hc.decode_pre_impl and not get_forward().is_extend_in_batch: impl = hc.decode_pre_impl`；`decode_sinkhorn` 门（分支 `:683-691`）；`fused_sinkhorn=decode_sinkhorn`；
  - `deepseek_v4_dspark.py:1534-1538`：`post_load_weights` 里对 stage-0 设置 `decode_pre_impl = envs.SGLANG_NPU_DSPARK_ENTRY_HC_PRE_IMPL.get() or None`；
  - `environ.py`：`SGLANG_NPU_DSV41_DECODE_FUSED_SINKHORN`(False)、`SGLANG_NPU_DSV41_DECODE_POSTOPS`(False)、`SGLANG_NPU_DSV41_DECODE_FUSED_PREMIX`(True)、`SGLANG_NPU_DSPARK_ENTRY_HC_PRE_IMPL`("") —— 注意 `DECODE_POSTOPS` 在分支里同时服务非 mHC decode 后处理，若该模块 PR 尚未合入，mHC 这里应改为自己的子开关或先定义 env；
  - 新增测试 `test/registered/npu/basic_function/speculative_inference/test_npu_dsv41_decode_sinkhorn.py`。
- **依赖**：PR-3（`mhc_pre_reuse_fp32`），运行时依赖 Ascend 950 上的 `tile_kernels.mhc.sinkhorn_kernel`。
- **验证**：直接带分支测试到 A5（`register_npu_ci` `extra-a-test-npu`）；注意测试只在 `is_npu_arch35()` 上跑。
- **建议**：上游 review 时把「decode 走 fused sinkhorn + premix」的多个 env 收敛成 mHC 自己的一个开关，避免依赖 `DECODE_POSTOPS`（它控制 indexer/compressed rope 等无关路径）。

### PR-5：Mega-mHC → 下一子层 MXFP8 handoff（核心）

- **源提交**：`a0ee875f12`（`#139`）+ 测试基线（`bc628e6688` 之前的部分）
- **文件与 hunk**：
  - 新增 `python/sglang/srt/hardware_backend/npu/dsv4/mxfp8_handoff.py`（`#139` 的版本；不含 `native_attention_destination`/`handoff_sf_bytes`，那是 PR-6）；
  - `mhc_mega.py`：`y_routed_sf` 形参与 doc；
  - `deepseek_v4_mhc.py`：`HcNextBoundary.npu_mxfp8`、`make_boundary(..., npu_mxfp8=)`、`npu_attention_handoff_ready`、`npu_mega_moe_handoff_of`、`npu_attention_handoff_of`（`#139` 版本：只有 `use_v41f_qkv_lora` 分支）、`_post_fusion` 的 NPU handoff 分支 + `stage(normalized, handoff)`；
  - `deepseek_v4_platform_stage.py`：`_init_boundaries` 给 local/next boundary 传 `npu_mega_moe_handoff_of` / `npu_attention_handoff_of`；
  - `deepseek_v4.py`：`_forward_prepare_v41f_qkv_lora` 里 `take(x, routed=False)` 分支（`#139` 加入）；
  - `hardware_backend/npu/moe/deepgemm_prefill.py::_stage_tile`：`take(x, buffer=sym_buffer, routed=True)`，命中跳过 quantize + copy；
  - `environ.py`：`SGLANG_OPT_NPU_MHC_MXFP8_HANDOFF = EnvBool(True)`；
  - 新增测试 `test/registered/unit/npu/moe/test_npu_mhc_mxfp8_handoff.py`（`#139` 版本；`#155` 扩展部分放 PR-8）。
- **消费端（不在 main，由对应模块 PR 接入；它们依赖本 PR 的 `mxfp8_handoff` helper）**：
  - `deepgemm_prefill.py::_stage_tile`（DeepGEMM-Ascend MegaMoE provider，分支由 `#41/#50/#62/#57/#128` 引入）：消费端在 `_stage_tile` 里 `take(x, buffer=sym_buffer, routed=True)`，并暴露 `fused_op_provider="deepgemm"` / `_mega_moe_symm_buffer` 能力；
  - `_forward_prepare_v41f_qkv_lora`（`v41f_qkv_lora`，非 main）：消费端 `take(x, routed=False)`，并暴露 `use_v41f_qkv_lora`；
  - `wait_prefill_workspace_fence`（`#138` 的 `deepgemm_prefill.py`）：`#181` 的 `fence_before_attn_post` 是唯一反向依赖（mHC → prefill workspace），该 hunk 留给 workspace/MoE PR（`deepseek_v4_platform_stage.py:154-160,187-188,210-212`）。
- **处理建议**：PR-5 先合生产者 + `mxfp8_handoff.py` 契约 + capability 探测；fused QKV / native WQKV / DeepGEMM MegaMoE / DSpark packed 的 PR 合入时在消费端接 `take()`。**不建议**把 `deepgemm_prefill.py` 整体塞进 mHC PR。给同事讲解时直接用 [dependency_contracts.md](dependency_contracts.md) 的矩阵与接入原则。
- **验证**：`test_npu_mhc_mxfp8_handoff.py` 在 CPU 可跑大部分（fake DeepGEMM/buffer）；A5 上确认 `SGLANG_OPT_NPU_MHC_MXFP8_HANDOFF=1` 与 `=0` 数值一致（fallback quantize 用 CEIL 与 mega_mhc epilogue 一致）。

### PR-6（可选）：handoff 到 native WQKV / prefill 投影

- **源提交**：`d1bbcb80bb`（`#176`）的 mHC handoff 子集
- **文件与 hunk**：
  - `mxfp8_handoff.py`：`native_attention_destination`、`handoff_sf_bytes`、`attention_destination(..., enabled_checked=)`；
  - `deepseek_v4_mhc.py`：`npu_attention_handoff_of` 的 `_npu_wqkv_native_mxfp8_mode` 分支、`is_cp_active` 检查、`late_layer_start` 跳过；
  - `deepseek_v4.py`：`_npu_wqkv_native_mxfp8_mode`、`_shared_native_prefill_mx_input` 的 `take(x, routed=True)`、`_mxfp8_shared_input_quant` NPU handoff 分支；
  - `_shared_native_prefill_mx_input` 本体与 native WQKV reuse 功能来自 `#138` 非 mHC 部分，**不在 main**。
- **依赖**：PR-5；外部依赖 `#138` 的 native WQKV reuse / prefill QKV PR。建议在该 PR 合入后再做，或直接合并进 prefill QKV PR 由对应负责人处理。

### PR-7：DSpark draft Mega-mHC boundaries

- **源提交**：`69172d4d2f`（`#149`）
- **文件与 hunk**：
  - `deepseek_v4_dspark.py`：`use_npu_draft_mega_mhc`（`SGLANG_NPU_DSPARK_MEGA_MHC` + `_is_npu` + `is_npu_arch35()` + `hc_pre_from_prev_sublayer`）、`@cached_property _draft_mhc_boundaries`、`_forward_impl` 里的 `if self.use_npu_draft_mega_mhc:` 循环（`#149` 版本：`HcState(x)`，不带 `_entry_premix`）、`post_load_weights` 里清 `_draft_mhc_boundaries`；
  - `deepseek_v4_platform_stage.py`：`NonCudaDSparkMixin._forward_hc_pre_from_prev` 委托 `forward_with_mhc_state`，新增 `forward_with_mhc_state`（`run_attn_post`/`run_moe_post` 边界）；
  - `environ.py`：`SGLANG_NPU_DSPARK_MEGA_MHC = EnvBool(False)`。
- **依赖**：PR-2（NPU `mega_mhc`）。注意 DSpark `forward_with_mhc_state` 没有手写 `defer_npu_pre` 等 release 分支特性，保持 1202 版本即可。
- **验证**：分支无测试；建议 CPU fake `mhc` 模块测边界构造与缓存失效，A5 上 DSpark decode/verify 对比关闭开关。

### PR-8（可选）：DSpark packed mHC boundaries 与 handoff

- **源提交**：`bc628e6688`（`#155`）mHC 子集 + `7984c82f6b`（`#186`）dspark 子集
- **文件与 hunk**：
  - `deepseek_v4_dspark.py`：`_draft_mhc_boundaries` 给 FFN 挂 `npu_mega_moe_handoff_of(stage.mlp)`（`#155`）；`_packed_mhc_boundaries`（`#186`）、`_entry_premix`（`#186`）、`_draft_identity_seeds`、`_forward_impl` 的 `packed_stages` 与 `_V41fQKVIndexCache` 逻辑；`post_load_weights` 清 `_packed_mhc_boundaries` 与 `decode_pre_impl`；
  - `deepseek_v4.py`：`SGLANG_NPU_DSV41_QKV_PACK_MXFP8` 的 `per_token_cast` fallback 分支（`:2152-2170`，与 handoff 二选一；可归到 QKV PR，也可留这里）；
  - `environ.py`：`SGLANG_NPU_DSV41_QKV_PACK_MXFP8 = EnvBool(False)`；
  - 测试扩充（`#155` 加的 draft FFN handoff 用例）。
- **依赖**：PR-4、PR-5、PR-7；以及 packed QKV kernel 相关模块（`_can_fuse_swa`、`prepare_positions_and_mask`、`_V41fQKVIndexCache` 等，不在 main）。**优先级最低**，若其他模块 PR 没合可以先不做。

## 4. 不归 mHC PR 的 hunk（交给对应模块）

| 来源提交 | hunk | 建议归属 |
| --- | --- | --- |
| `6e258a4cca` `#138` | `deepseek_v4_replay_tail.py:170` `_flatten_npu_tail_state`、`:432` `_agree_on_mhc_schema`、`:491` `PRESERVE_MHC_STATE`；`environ.py:2216` | prefill/tail graph PR（需保持 `HcState` 字段契约） |
| `72e724b54c` `#85` | `deepseek_v4_replay_tail.py:928` `_layer_stack_npu`、`mhc_stream_mean` 调用 | NPU tail graph PR |
| `6e258a4cca` `#138` | `deepseek_v4_platform_stage.py` `wait_prefill_workspace_fence`、`deepgemm_prefill.py` 其余部分、`_shared_native_prefill_mx_input` / `_project_native_mx_activation`、tail graph 开关等 | prefill 其他模块 |
| `cae2fbfe6a` `#181` | `deepseek_v4_platform_stage.py` fence 重排（依赖 prefill workspace fence）、blocked MoE 改动 | prefill workspace/MoE PR；mHC PR 只带 `rows>=8_192` 阈值 1 行 |
| `d1bbcb80bb` `#176` | npu wqkv native reuse 主体、prefill metadata 复用、tail attention 捕获、`dsv41_pre_layer0_triton.py` 等 | prefill metadata / QKV PR |
| `7984c82f6b` `#186` | paged indexer、decode compression、MegaGate、early verify metadata、DSpark draft metadata glue、`SGLANG_NPU_DSV41_DECODE_POSTOPS` 的其它使用点 | DSpark / decode PR |

## 5. 落 main 的具体步骤建议

1. 从 `origin/main` 建分支（每个 PR 单独）；不要直接 cherry-pick 大提交，用 `git show <sha> -- <file>` 后手工摘 hunk（或 `git checkout <sha> -- <new file>` 后删掉本 PR 不需要的部分）。
2. PR-2/3/4 的 combine 侧改动写进 `hardware_backend/npu/dsv4/dsv4_mhc.py::pre_with_stats`：
   - 保持「`pre_with_stats` 返回 norm 前 `mixed`、`_combine` 统一 `norm(mixed)`」的主线契约；
   - `impl` 选择 `_mhc_pre_impl()` 放在 `dsv4_mhc.py`；
   - `HcSubLayer` 在 `deepseek_v4_mhc.py` 末尾追加 `decode_pre_impl`，保留 `sm103_packed`。
3. PR-1 在 main 的位置：embedding 展开对应 main `deepseek_v4.py:4826-4828`，tail 对应 `:4992-4999`；main `deepseek_v4.py` 比分支少约 200 行（无 `v41f` 等），用符号定位。
4. PR-5 先只合 `mxfp8_handoff.py` 契约 + handoff 生产者 + capability 探测（无消费者自动 fallback）；fused QKV / native WQKV / DeepGEMM MegaMoE / DSpark packed 的 PR 合入时在消费端接 `take()`（它们依赖 PR-5 的 helper）。若消费端先于 PR-5 合入，不要复制 `mxfp8_handoff.py`，应等 PR-5 后 rebase import。
5. 每个 PR 自检：
   - 新增/修改的 env 默认值与分支一致（尤其 `SGLANG_OPT_NPU_MHC_MXFP8_HANDOFF=True`、`DECODE_FUSED_PREMIX=True` 是否适合上游默认）；
   - 无 `tile_kernels`/`tilelang`/`deep_gemm` 时 fallback 可 import、可回退；
   - `test/registered/unit/models/test_deepseek_v4_platform_dispatch.py`、`test/registered/unit/npu/dsv4/test_npu_dsv4_mhc.py`、`test/registered/kernels/ops/layernorm/test_mega_mhc_seams_hip.py` 等既有测试通过；
   - PR-4/5 带对应新测试，并在 A5 上做一次关闭/打开开关的数值对照。

## 6. 建议验证矩阵

| PR | CPU 单测 | A5 实机 |
| --- | --- | --- |
| PR-1 | 建议补 gate/fallback 单测 | `rows<2048` vs `hc_broadcast`；tail vs `mhc_combine` 数值对照；缺包回退 |
| PR-2 | mock `deep_gemm`/`is_npu` 分派测试；跑 `test_npu_dsv4_mhc.py`、`test_mega_mhc_seams_hip.py` | prefill/decode 开/关 `SGLANG_OPT_DSV41_MEGA_MHC_PREFILL` 数值与性能 |
| PR-3 | `mhc_pre_reuse_fp32` 数值公式 CPU 测试；gate 分支测试 | `rows<8192`/`>=8192` 数值对照；`fused_mhc_premix` vs `mhc_pre_dpskv4+norm` A/B（表格待确认项） |
| PR-4 | `test_npu_dsv41_decode_sinkhorn.py` 逻辑审查 | 直接跑该 NPU 测试（950） |
| PR-5 | `test_npu_mhc_mxfp8_handoff.py`（fake vendor） | `HANDOFF=1/0` 数值一致；MegaMoE/fused QKV 端到端 |
| PR-7 | fake `mhc` 边界与缓存失效 CPU 测试 | DSpark decode/verify 开/关 `SGLANG_NPU_DSPARK_MEGA_MHC` 数值与性能 |

> 以上实测均尚未执行；本文只完成代码级拆解。
