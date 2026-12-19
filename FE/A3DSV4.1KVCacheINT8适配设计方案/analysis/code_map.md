# 改动前的代码调用链：一条 KV 从哪来，到哪去

[返回总览](../README.md) · [需求与缺口](gap_analysis.md) · [改动后的代码入口](../design/code_change_plan.md)

以下位置均相对 `sglang/python/sglang/srt/`，行号固定在开发基线 `c6e55fd03b`。这里描述 A3 的 BF16 路径，方便对照 C8 改动。阅读时先区分两类信息：**页表和索引描述位置，缓存行保存数值**。改变精度需要同时改行的生产者和消费者，不需要重新发明页表。

## 1. 启动阶段：参数、布局和容量

| 顺序 | 基线代码 | 要看什么 |
| --- | --- | --- |
| 识别模型 | `configs/deepseek_v41.py:43` | HF 配置的 `model_type` 是 `deepseek_v41`，运行时复用 `DeepseekV4ForCausalLM`。只检查架构名会混淆 V4 与 V4.1 |
| 应用模型默认值 | `arg_groups/pipeline.py:280` → `arg_groups/overrides.py:1134` | 先跑模型覆盖，原逻辑会把 NPU 上显式传入的 `int8` 改为 `bfloat16` |
| 校验 INT8 | `arg_groups/pipeline.py:311` → `arg_groups/kv_cache_hook.py:184` | 后跑兼容性检查。即使只修第一处让 INT8 留下来，原来的 DSA 模型白名单仍会挡住 V4.1 |
| 转换 dtype | `mem_cache/kv_cache_dtype.py:100` | 用户字符串变成 `torch.dtype`。草稿不认识目标的打包行时，使用自身计算精度 |
| 计算字节数 | `hardware_backend/npu/dsv4/dsv4_kv_layout.py:81,110`、`model_executor/pool_configurator.py:1866,1933` | 主 KV 行和索引 K 行分别定义。每 token 预算包括窗口、拥有压缩存储的源层和适用的草稿成本 |
| 创建物理池 | `mem_cache/kv_cache_configurator.py:2413,2456` → `hardware_backend/npu/dsv4/dsv4_memory_pool.py:126,507` | 目标按 V4.1 的压缩配置建池；草稿固定 `npu_window_generation="v4"`。两者不应共享行格式假设 |

检查顺序很重要。如果启动成功但 `/server_info` 仍显示 `bfloat16`，先确认是否发生参数覆盖，不要直接怀疑量化算子。

## 2. 一次前向计算

以全局页大小 128、查询位置从 0 开始为例。请求已经有 128 个历史位置，现在要处理第 129 个位置，即 `p=128`。

1. **准备查询和窗口 KV。** `models/deepseek_v4.py:2348,2574` 在 NPU 分支处理 Q 和 KV 的位置编码。`hardware_backend/npu/dsv4/dsv4_memory_pool.py:925` 的 `set_swa_buffer` 收到的是处理后的向量。原 A3 直接散写 BF16 行。
2. **生成压缩记录。** `hardware_backend/npu/attention/ascend_dsv4_backend.py:1389` 的 `_low_ratio_compress` 生成压缩侧的向量，再经 `dsv4_memory_pool.py:1072` 的 `set_compress_buffer` 写入。C1 仍在压缩侧；C2 每两个位置形成一条记录，第 129 个位置还在等待配对。
3. **选择位置。** `_dsv41_a3_index_kwargs`（`ascend_dsv4_backend.py:1714`）提供掩码、压缩比与未配对余量。索引器返回逻辑位置，不直接给出物理地址。此例窗口能看到 `1…128`，C2 只有 `0…63` 共 64 个完整聚合可选。
4. **读取和归一化。** `_dsv41_attention_kernel_metadata`（`:2115`）为 BF16 调度生成元数据，`_forward_low_ratio_attention`（`:2230`）用 `sparse_flash_mla` 读取窗口和该层适用的压缩侧，并计入每头 sink。C8 必须保留相同的候选语义和归一化结果。
5. **更新下一轮。** 图捕获使用 `_init_dsv41_graph_metadata`（`:2490`），回放走 `_refresh_graph_kernel_metadata`（`:4263`）。槽位和有效长度会变化，即使每轮张量的外形和地址相同，也不能复用旧内容。

## 3. 容易遗漏的消费者

| 消费者 | 为什么要查 | 基线位置 |
| --- | --- | --- |
| DSpark 草稿 | `_forward_swa` 读取自己的 BF16 窗口。主模型改成 C8 不应把草稿向量无缩放地转换成 INT8 | `hardware_backend/npu/attention/ascend_dsv4_backend.py:4853,4867` |
| PD 传输 | 传给对端的是实际每页字节，不应按 `512 × 2` 写死大小。两端还要核对物理布局和 dtype | `hardware_backend/npu/dsv4/dsv4_memory_pool.py:688`、`mem_cache/deepseek_v4_memory_pool.py:1910` |
| HiCache | L2 主机缓存按页搬运，目标与草稿行宽不同，需核对独立 `DRAFT_SWA` 区域 | `mem_cache/hybrid_cache/hybrid_pool_assembler.py:892`、`speculative/base_spec_worker.py:83` |
| 分层暂存 | DSA 分层使用的 BF16 暂存并不等价于 C8 行，不能只修改目标池 dtype | `hardware_backend/npu/dsv4/dsv4_cache_layer_split.py` |

这些是接口分析，不是 PD 或 HiCache 的端到端通过记录。完整边界见[验收矩阵](../validation/acceptance_plan.md)。

## 4. 可复用的算子入口

- **写入参考**：`hardware_backend/npu/memory_pool_npu.py:47` 的 `pack_dsa_quant_kv_cache` 展示了 128 维一组的量化和 scale 字节拼接。V4.1 的输入已经完成旋转，不再额外拼一段 RoPE。
- **读取参考**：`hardware_backend/npu/attention/ascend_backend.py:2240` 已调用 `kv_quant_sparse_flash_attention`。V4.1 与它共享记录协议，但有独立的窗口和压缩页表。
- **算子契约**：参考 `sgl-kernel-npu` 仓的 `docs/api/en/operators/attention/kv_quant_sparse_flash_attention.md` 和 `tests/python/operators/attention/test_kv_quant_sparse_flash_attention.py`。本轮直接验证了部署镜像内的算子，结果见[单算子报告](../validation/a3_operator_probe_2026-12-18.md)。
