# 验收矩阵与 CPU 契约测试

[返回总览](../README.md) · [单算子验证](a3_operator_probe_2026-12-18.md) · [服务回归](a3_e2e_result_2026-12-19.md) · [全量精度](evalscope_accuracy_2026-12-19.md)

先用无设备测试固定数据契约，再用真实 NPU 检查读写、图回放和端到端结果。精度与吞吐各有独立的通过条件。

## 1. 哪些结果才算验证了需求

1. **参数生效**：`/server_info` 显示实际 `kv_cache_dtype=int8`，且分配出的主池、写入器和读取器都使用相同物理布局。只让命令行接受参数不够。
2. **读写正确**：检查 4 组 scale 的字节位置，覆盖只有窗口、窗口加 C1、窗口加 C2，以及空候选、跨页、填充行。相同输入下图回放应与普通执行一致。
3. **容量一致**：按实际记录宽度分配和预留页，不能把仍用 BF16 的草稿或索引按 INT8 计价。
4. **服务可用**：真实接口验证分块预填充、增量解码、重复前缀和投机验证。预填充是处理整段输入，解码是逐步生成输出。
5. **精度单独验收**：同权重、同源码、同参数，仅切换主 KV 精度，用相同题目和评测器比较。先报告差值；未约定允许下降的阈值，不能据此宣布精度达标。

## 2. 支持范围与待验收项

| 状态 | 范围 |
| --- | --- |
| 已验证 | A3、1017 W4A8、BF16 计算、INT8 主 KV、单机混合部署、分块预填充、前缀缓存、全图解码、关闭投机及 DSpark 静态验证。各版本所需的启动顺序见[预热与故障对照](../analysis/hccl_aicpu_507018.md) |
| 明确限制 | 本功能不支持 A5 或基础 V4 的 INT8 主 KV，不支持 `--enable-dsa-cache-layer-split` 与 V4.1 C8 组合。V4.1 既有 HiSparse、统一 KV、流水线并行、非 DSpark 投机等限制仍生效 |
| 尚未验收 | C8 的 compact 验证、CP8、PD、HiCache 持久化往返、1M 上下文、A5 设备回归和逐查询压缩索引因果性专项测试。代码中存在相关接口不代表已通过实机验证 |
| 尚未测量 | 同负载下的稳态吞吐、首 token 延迟、逐 token 延迟、量化写入与两次读取的开销。不能由行宽或单次请求耗时推断吞吐收益 |

优先复测 GPQA 的 12 道结果不同的题，再以相同多轮配置重跑全量，最好交换两台机器的 KV 精度，补充关闭 DSpark 的对照。若精度差异稳定，再拆分量化误差、候选选择和验证路径；若性能受限，再分析量化打包、两次读取和 FP32 合并的耗时。当前没有足够证据切换到 656 B 方案，或宣称精度无损。

## 3. 纯 C8 分支的 CPU 回归

在 `48cc843e34` 工作树用 `sglang-a3-c8-dev` CPU 容器复跑，以下 **601 项全部通过**。按文件分进程运行，避免部分 NPU 测试的模块级 mock 和架构缓存相互影响。测试使用 CPU 张量和模拟算子，不加载真实权重。

| 用例（相对 `test/registered/unit/`） | 通过数 | 主要检查内容 |
| --- | ---: | --- |
| `npu/dsv4/test_npu_dsv4_memory_pool.py` | 68 | PA_ND、页宽、量化记录、scale 偏移、占位行、空输入和错误形状 |
| `npu/attention/test_npu_dsv41_low_ratio_backend.py` | 118 | 布局选择、两路读取、空路和 sink 合并、索引刷新、A5 拒绝 C8 |
| `npu/attention/test_npu_ascend_dsv4_backend_unit.py` | 254 | 注意力后端分派、草稿元数据、槽位和填充契约 |
| `npu/attention/test_npu_ascend_dsv4_backend.py` | 68 | 相邻注意力、图元数据及原有路径 |
| `npu/test_npu_kv_capability.py` | 40 | 目标 INT8、草稿 BF16 与原有 DSA 能力 |
| `model_executor/test_pool_configurator.py` | 43 | 源层、主 KV、索引、草稿及保留页的字节计价 |
| `server_args/test_server_args.py` 的两个类 | 10 | 参数保留、默认值、模型与平台边界、错误配置 |

在 `sglang` 仓根目录运行，使用已配置好依赖的测试环境：

```bash
set -e
u=test/registered/unit
for t in \
    npu/dsv4/test_npu_dsv4_memory_pool.py \
    npu/attention/test_npu_dsv41_low_ratio_backend.py \
    npu/attention/test_npu_ascend_dsv4_backend_unit.py \
    npu/attention/test_npu_ascend_dsv4_backend.py \
    npu/test_npu_kv_capability.py \
    model_executor/test_pool_configurator.py; do
    python3 -m pytest -q -p no:cacheprovider --disable-warnings --tb=short "$u/$t"
done
python3 -m pytest -q -p no:cacheprovider --disable-warnings --tb=short \
    "$u/server_args/test_server_args.py::TestInt8KvCacheCompatibility" \
    "$u/server_args/test_server_args.py::TestDeepseekV4KvCacheDtype"
```

这里不把不同版本、重复运行的测试数相加。带预热补丁的版本另跑过 817 项 CPU 测试和 7 项真实 NPU 图捕获测试。早期运行完整 `test_server_args.py` 时，本地旧镜像缺 `transformers.models.glm5_next`，有 1 项与 C8 无关的启动日志测试未通过，不能称为全量单测通过。
