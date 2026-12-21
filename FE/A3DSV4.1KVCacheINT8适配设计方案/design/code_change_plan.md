# 开发方案与提交边界

[返回总览](../README.md) · [改动前的调用链](../analysis/code_map.md) · [方案设计](c8_kv_cache.md) · [验收与单测](../validation/acceptance_plan.md)

本文按实测首版 `48cc843e34` 说明开发步骤、函数名和回归用例。2026-12-21 的[交付版本](../README.md#交付与实测版本)已变基到 `3cee4aad0c`，将窗口和压缩池的写入统一到 `_write_dsv41_kv`，并把草稿 KV 计价留在 NPU 规划器。

第一次读源码，建议先看[新手代码走读](code_walkthrough.md)。它用同一个跨页请求讲解 `loc`、`view`、`index_copy_` 和两路 softmax，再回到本文按文件核对改动。

## 1. 开发顺序与每一步的完成条件

这四步是开发和审查顺序。单独放开参数、改一个池的 dtype 或替换一个算子都不足以提供可用的 C8 服务。

| 顺序 | 工作内容 | 可单独检查的结果 |
| --- | --- | --- |
| 一、先确认已有算子能读 | 用合成的 512 维向量、独立页表和已知候选，验证 `dynamic_quant` 与 `kv_quant_sparse_flash_attention` 的 528 B 契约 | 普通执行和回放都与解包后的稠密参考一致，避免先写一套新算子 |
| 二、接通配置和存储 | 修正参数覆盖与校验；在 `NPUDSV4KVLayout` 定义行的几何；池工厂和规划器同时使用 `resolve_v41_kv_layout` | 对同一配置，窗口、C1 和 C2 记录宽度均为 528 B；A3 索引为 256 B，草稿为 1024 B |
| 三、替换主模型读写 | 窗口和压缩池共用写入分派；读取器按实际布局选择；在批次级更新显式索引；合并两路和 sink | ratio 0 只读一路，ratio 1/2 各读两路。回放使用本轮的逻辑位置、页表和有效长度，空行不污染有效输出 |
| 四、做回归和隔离 | 先关投机验证 C8，再开 DSpark。故障出现时保持权重不变，检查父版本、CPU Engram 开关和通信预热顺序 | 分清 C8 引入的行为和已有运行时问题；同源码切 KV 精度，单独检查精度差值 |

## 2. 从参数走到读取器

以下链接固定到 `48cc843e34`。按表中顺序阅读即可跟踪一个请求，不必先理解整个 NPU 后端。

| 步骤 | 代码入口 | 实际职责 |
| --- | --- | --- |
| 1. 识别模型、保留用户选择 | [模型配置](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/configs/deepseek_v41.py#L43)、[参数覆盖](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/arg_groups/overrides.py#L1134)、[参数帮助](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/arg_groups/fields/model.py#L277) | V4.1 NPU 显式 `int8` 不再被重写；基础 V4 和非 NPU 不走这条新路径 |
| 2. 校验配置 | [kv_cache_hook.py](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/arg_groups/kv_cache_hook.py#L184) | 检查模型 BF16、普通与旋转维度之和为 512、关闭不兼容的 DSA 分层暂存。其余 DSA 校验独立保留 |
| 3. 确定存储协议 | [行格式](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py#L87)、[布局解析](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py#L146) | 解析 ratio 0/1/2、硬件和 dtype。A5 的拒绝发生在布局构建阶段，不在命令行解析时提前查询设备 |
| 4. 分配与预算 | [NPU 规划器](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_pool_configurator.py#L15)、[共享规划器](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/model_executor/pool_configurator.py#L1867)、[源层收集](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L110) | 主池按实际布局分配；A3 的索引、状态和草稿预算不跟随目标精度变化 |
| 5. 写入 | [写入分派](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L110)、[C8 记录打包](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L1052)、[压缩与索引分流](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L1145) | 将 512 维 BF16 输入打包成 528 B 行，窗口、压缩主 KV 共用同一写入器 |
| 6. 读取与合并 | [窗口索引](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2072)、[读取器](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2316)、[合并函数](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2245) | `_dsv41_c8` 取决于已分配的 SWA 布局。缺少 top-k、压缩缓冲或 softmax 统计量时明确报错 |
| 7. 捕获与回放 | [图初始化](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2687)、[回放刷新](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L4467) | C8 保留窗口缓冲，跳过主模型 SMLA 表；A3 BF16 与 A5 仍使用各自路径 |
| 8. 草稿兼容 | [dtype 处理](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/mem_cache/kv_cache_dtype.py#L190)、[草稿池构建](https://github.com/kyrotiko/sglang/blob/48cc843e34/python/sglang/srt/mem_cache/kv_cache_configurator.py#L2456) | 复用已有的非 DSA 草稿回落逻辑，并修正文案；A3 草稿池固定为 V4 BF16，不引入新的投机算法 |

## 3. 关键改动与回归用例的对应关系

| 改动 | 一旦遗漏会发生什么 | 重点回归 |
| --- | --- | --- |
| `NPUDeepSeekV4SingleKVPool.create_buffer` 与 `paged_buffer_info` 都使用真实布局 | INT8 缓冲区可能按另一种布局上报，页大小和传输字节不一致 | `TestDSV41NPUSingleKVPool`、`TestC8Writes` |
| 用 `_write_dsv41_rows_for_layout` 统一窗口和压缩主 KV 写入，索引仍分流 | 写入 512 个原始数值却按 528 字节解包，或把索引 K 当成主 KV | `test_v41_c8_compress_write_routes_to_c8_writer`、`test_c8_write_packs_quantized_latent_and_fp32_scales` |
| `_dsv41_c8` 从实际池布局确定，主模型跳过 SMLA 表，保留显式窗口缓冲 | 草稿误入 C8 路径，或图回放使用第一次捕获时的窗口 | `TestLowRatioC8Attention`、`TestC8GraphMetadata` |
| `_combine_dsv41_c8_sides` 保存每路 softmax 的相对权重 | 空压缩侧引入非有限值，或两路各自加一次 sink | `TestLowRatioC8Combine`、[单算子稠密参考](../validation/a3_operator_probe_2026-12-18.md) |
| 以 `_npu_a3_v41` 表示平台和模型条件，不再用 BF16 主 KV 暗示索引与状态选择 | 主缓存改成 INT8 后，索引预算和草稿行宽被一起错误缩小 | `TestDSV4LowRatioBudget`、`test_npu_kv_capability.py` |

## 4. 交付边界和版本选择

- **功能提交**：工作树 `sglang-dsv41-a3-c8-kv-cache`，分支 `dsv41-a3-c8-kv-cache`。相对 `c6e55fd03b` 共 17 个文件：9 个运行时/参数文件、6 个测试文件和 2 份文档。未修改 `sgl-kernel-npu`、CANN、Engram Offload 或 DSpark 算法。为防止低估草稿池而做的行宽计价属于 C8 本身。
- **实机辅助补丁**：`d750b3f208` 曾将 HCCL 预热提前到加载权重前，现已从功能分支移除。实测使用的 `runtime.patch` 只包含 `distributed/bootstrap.py` 和 `hardware_backend/npu/graph_runner/npu_cudagraph_backend.py` 的差异。原提交上也可显式使用 `--pre-warm-nccl`，这一用法在 8K 对照中已验证。
- **Ascend 发布分支**：`release/20261215` 的 `5bd6c13ed5` 在 Engram 初始化时已有专门预热，验证了 BF16 加 DSpark。它既不是 C8 提交的父版本，也不是全量精度测试的 BF16 源码。不要直接用 [mix/serve.sh](../../../scripts/DeepSeek-V4.1-Flash-1017-w4a8/serve/mix/serve.sh) 和 [mix/serve_c8.sh](../../../scripts/DeepSeek-V4.1-Flash-1017-w4a8/serve/mix/serve_c8.sh) 做单变量精度对照：两者的源码与 MoE 等配置不同。

在 `sglang` 工作树检查功能范围：

```bash
git log --oneline c6e55fd03b..48cc843e34
git diff --stat c6e55fd03b 48cc843e34
git diff c6e55fd03b 48cc843e34 -- python/sglang/srt/distributed/bootstrap.py \
    python/sglang/srt/hardware_backend/npu/modules/engram_offload.py \
    python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py \
    python/sglang/srt/speculative/
```

最后一条应无输出。它比检查提交标题更能说明这次交付没有夹带通信或投机算法修复。
