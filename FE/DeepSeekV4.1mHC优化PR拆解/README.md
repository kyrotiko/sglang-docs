# DeepSeek V4.1 mHC 优化 PR 拆解（对标 DeepInfer）

**看当前剥离版，先打开[八幕代码动画与交互实验](learn/dsv41-mhc-code-walkthrough.html)，再读[逐函数走读](design/code_walkthrough.md)。** 动画内置源码和算子截图，可以单独下载后用浏览器打开。第 4 幕可对照 32 核与 28 核，第 6 幕解释 Engram 为什么会断开融合。

本目录把对标 DeepInfer 攻关中 **mHC 模块** 的改动从集成分支里拆出来，回答三件事。

1. 表里的 5 行（`mega_mhc` / `expand` / `mix stats` / `combine` / `tail`）分别对应分支里的哪些代码；
2. 哪些改动其实夹在同时改动多个模块的大提交里，需要按 hunk 抽取；
3. 按什么顺序拆成可独立合入 `sgl-project/sglang:main` 的 PR，以及 mHC 与其它模块的依赖 / 被依赖关系（谁能先合、谁要接接口）。

## 基线与范围

| 项目 | 值 |
| --- | --- |
| 分析分支 | `randgun/dsv41-perf-1202` @ `fd5cd0a24d`（2026-12-11）|
| 分支共同基线 | `fdb172c408`（2026-11-27，`[Fix] CPU: Unlink shared memory after mapping (#53435)`）|
| 主线对照 | `origin/main` @ `7ee124b527`（2026-12-19）|
| 分析日期 | 2026-12-19 |

> **分支说明：** 最初提供的 `randgun/release/20261215` @ `46f94ad22f`（12-14）里 mHC 只有 2 个提交（`#1511`、`#1563`），没有表里的 TileKernels expand/tail、tilelang `fused_mhc_premix`、`mhc_sinkhorn_fwd` 等实现；这些实现全部在 `randgun/dsv41-perf-1202`（12-11）。经确认，本次拆解以 `dsv41-perf-1202` 为准。`Ascend/release/20261215`（12-19）上另有一组 A3 侧 mHC 改动（`#1590`/`#1592`/`#1598`/`#1599`/`#1603`），不在本文范围。

以下分析保留 1202 原始实现。**当前补丁只保留 NPU Mega-mHC、expand / tail 和 DSpark 的 BF16 边界**。普通 pre-mix 沿用 main，不强制 `torch_native`。NPU MXFP8 handoff 的生产者、协议、消费端和专用测试留给后续独立 PR。见[拆分方案 §0](design/pr_split_plan.md)和 [A5 32 核回归与 profiling](validation/a5_mega_mhc_20261224.md)。

## 1202 原始分支的结论摘要

1. **表里的 5 行都能在 `dsv41-perf-1202` 找到对应实现，但边界不完全等于表格。**
   - `mega_mhc`：`#51` 打开 NPU `deep_gemm.mega_mhc`，`#139`/`#176`/`#186` 又把它的输出直接作为下一子层的 MXFP8 输入（handoff）；`#149` 把同一融合用于 DSpark draft。
   - `expand`：`#48` + `be21288f2d`，`rows>=2048` 时走 `tile_kernels.mhc.expand_to_mhc_fwd`，否则回退 Triton `hc_broadcast`。
   - `mix stats`：默认仍在 `mhc_pre_dpskv4`；`#138` 增加预填 `rows>=8192` 的 FP32 复用路径（`prefill_mhc_fp32_reuse.py`），`#186` 在该路径的 decode 分支把 Sinkhorn 段换成 `tile_kernels.mhc.sinkhorn_kernel.mhc_sinkhorn_fwd`。
   - `combine`：`#138` 新增 TileLang kernel `prefill_mhc_premix`，只在 FP32 复用路径、输入形状为 `(T, 4, 5120)` 时使用；RMSNorm 仍由 `combine` 调用方做。表格备注的「是否比 mhc_pre_dpskv4+norm 快」在提交里没有 A/B 证据，需要补测。
   - `tail`：`#44` 在 LM head 前用 `tile_kernels.mhc.mhc_pre_apply_mix_fwd`，回退 `mhc_combine`。
2. **mHC 核心改动集中在若干独立提交，另有一部分夹在 4 个大提交里，需要按 hunk 抽取。**
   - 独立提交：`#51`（NPU mega_mhc + impl 选择）、`#48` + `be21288f2d`（expand）、`#44`（tail）、`#139`（MXFP8 handoff）、`#149`（DSpark draft boundaries）、`#155`（DSpark handoff 接入）。
   - 大提交里要按 hunk 抽的：`#138`（prefill 一批优化里的 mHC 子集）、`#176`（prefill metadata/tail 里的 native WQKV handoff 子集）、`#181`（blocked MoE 里的 mHC 阈值 1 行与 handoff fence）、`#186`（DSpark decode 里的 mHC 子集：sinkhorn、entry pre、packed boundaries）。
3. **`#1511`（CANN V2 pre-mix）已经是 main 的 `#53057`，不需要再提。** 主线 `#53221`（12-16）还把 NPU mHC 入口重构成 `platforms/npu.py::get_dsv4_model_ops()` → `hardware_backend/npu/dsv4/dsv4_mhc.py::{pre_with_stats,post}`，所以 `#138`/`#186` 的 `_npu_combine_premix` 改动在落到 main 时必须改写到 `pre_with_stats`。
4. **可提出来的 PR 建议 6 个核心 + 2 个可选（native WQKV handoff、DSpark packed），依赖关系见[拆分方案](design/pr_split_plan.md)。** 代码依赖的主方向是「其他模块 → mHC」：mHC 提供 `mxfp8_handoff` 契约与 handoff 生产者，fused QKV / native WQKV / DeepGEMM MegaMoE 等消费模块在合入时 import 我们的 helper 并调用 `take()`；因此 mHC handoff 框架可独立先合，无消费者时自动 fallback。完整依赖/被依赖矩阵与消费端接入点见[依赖与被依赖关系](design/dependency_contracts.md)。
5. **测试覆盖不均衡。** 只有 decode sinkhorn 和 MXFP8 handoff 有专用测试；`expand`、`tail`、`prefill_mhc_fp32_reuse`、`prefill_mhc_premix`、NPU `mega_mhc` 在分支里没有单测。

## 文档索引

| 文档 | 内容 |
| --- | --- |
| [当前补丁 · 离线动画](learn/dsv41-mhc-code-walkthrough.html) | 八幕 SVG 动画、可编辑矩阵、40 层边界地图、选路实验、实测截图和带行号源码 |
| [当前补丁 · 逐函数走读](design/code_walkthrough.md) | 从 `HcState` 到 `deep_gemm.mega_mhc` 的调用链、手算、可运行示例与断点清单 |
| [analysis/mhc_optimization_visual.html](analysis/mhc_optimization_visual.html) | 可视化优化对比：基线/优化链路切换、分层执行流、**内嵌 SVG 动画**（双泳道光点/暂停/重播/拖动/阶段跳转）、六组优化前后对比卡片、提交时间线、PR 落点；可离线打开 |
| [analysis/mhc_dependency_visual.html](analysis/mhc_dependency_visual.html) | **依赖关系动画讲解**：层边界 MXFP8 handoff 数据流（MegaMoE / fused QKV / native WQKV 三种 destination）、模块依赖图（生产者/契约/消费端/能力探测/外部依赖/反向 fence）、契约不变量、对 PR 合入顺序的影响；可离线打开 |
| [analysis/mhc_change_inventory.md](analysis/mhc_change_inventory.md) | 表 5 行与代码的逐项映射、提交清单、文件与函数级改动、env 开关、测试、与主线差异 |
| [validation/a5_mega_mhc_20261224.md](validation/a5_mega_mhc_20261224.md) | **17.33 八卡整机回归**：20261223 镜像、AIC32 专用 DeepGEMM、稳态窗口与配对 profiling |
| [validation/a5_mega_mhc_20261223.md](validation/a5_mega_mhc_20261223.md) | 12 月 23 日去掉 native 分派后的回归、28 核算子约束与 32 核 Mega-mHC 对照 |
| [validation/a5_mhc_post1_20261223.md](validation/a5_mhc_post1_20261223.md) | 旧迁移配置的 28 核 A/B、算子和服务 trace、HCCL 建链定位 |
| [design/pr_split_plan.md](design/pr_split_plan.md) | PR 拆分方案、依赖图、每个 PR 的抽取边界/验证/风险、主线适配注意点、需要交给其他模块负责的 hunk |
| [design/dependency_contracts.md](design/dependency_contracts.md) | **给其他模块同事讲依赖用**：mHC 依赖谁（运行库/能力属性/反向 fence）、谁依赖 mHC（`mxfp8_handoff` 契约与各消费端接入点）、PR 先后顺序与迁移状态；§5 列出 **main `a231` 上尚未合入的消费端模块/文件/符号清单**（对齐用） |

## 历史问题与当前进展

- `fused_mhc_premix` 属于 1202 的实验路径。本地补丁保留主线普通 pre-mix，历史性能见 [28 核对照](validation/a5_mhc_post1_20261223.md)。
- 1202 的 `#51` 按核数判断。当前 NPU 路径还检查 arch35、算子能力、模型形状、批次不变模式、CP Prefill 和下一边界布局，见[选路实验](learn/dsv41-mhc-code-walkthrough.html#gates)。
- 大提交 `#138`、`#176`、`#186` 还包含 prefill workspace fence、native WQKV reuse、DSpark indexer 等改动。后续 handoff PR 需与消费端负责人协调。
- 原始拆分分析中的行号来自 `fd5cd0a24d`，新走读行号来自本地剥离版，历史性能记录各自标明实测基线。
