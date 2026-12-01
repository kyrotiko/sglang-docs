# CANN 9.2 kernel metadata ABI 分歧导致 prefill graph capture 失败（EZ0015）

记录 B060（CANN 9.2 / A3）上 breakable prefill graph 首次真机验证时暴露的
kernel metadata 宽度问题：现象、根因、引入 PR、时间线和修复。

## 现象

A3、DSV4-Flash w8a8（`test_npu_deepseek_v4_flash_w8a8_8p_gpqa.py`，镜像
`cann9.2.0-a3-B060`）在 **prefill graph capture** 阶段启动失败：

```
PrefillCudaGraphRunner.capture -> backend.capture_one -> warmup forward
  -> ascend_dsv4_backend.py:_forward_npu_fused
  -> quant_lightning_indexer(metadata=li_quant_metadata)
RuntimeError: call aclnnQuantLightningIndexerV2 failed
  Invalid_Argument_Tensor_Shape_Size(EZ0015):
  Parameter metadata ... incorrect shape size 2048.
  Reason: The shape size of metadata must be 1024.
```

影响：server 起不来，pytest 看到 `Ran 0 tests` / exit code 5，accuracy 用例整体失败。
decode graph 不受影响（decode 侧 metadata buffer 本来就是逐 key 按 ABI 分配的）。

## 直接原因

`dsv4_prefill_graph.py` 在 capture 时给四个 kernel metadata 用**同一个共享宽度**分配：

```python
metadata_ints = _MIN_KERNEL_METADATA_INTS          # 1024
for tensor in seed.kernel_metadata.values():
    metadata_ints = max(metadata_ints, tensor.numel())
state.kernel_metadata = {
    key: torch.zeros(metadata_ints, **int32) for key in _KERNEL_METADATA_KEYS
}
```

CANN 9.2 上各 producer 的 ABI 宽度不再一致：

| metadata | producer | CANN 9.1 | CANN 9.2 |
| --- | --- | --- | --- |
| `c1a_metadata` / `c4a_metadata` / `c128a_metadata` | `sparse_flash_mla_metadata` | 1024 int32 | **2048 int32** |
| `li_quant_metadata` | `quant_lightning_indexer_metadata` | 1024 int32 | 1024 int32 |

共享宽度被 c1a 的 2048 撑大后，`li_quant_metadata` 也被分配成 2048，而
`QuantLightningIndexerV2` 要求 metadata **正好 1024** 个 int32，于是 capture 直接报
`EZ0015`。

## ABI 来源：sgl-kernel-npu #939

2048 不是 sglang 主仓引入的，而是 sgl-kernel-npu 在支持 CANN 9.2 时定下的。
引入提交：

- **sgl-kernel-npu #939**（`f7af95c`，2026-11-10）
  `[Feat] [NPU] dsv4: unify legacy and released Transformer operator APIs`

  `python/sgl_kernel_npu/sgl_kernel_npu/operators/attention/sparse_flash_mla_metadata.py`：

  ```python
  # Fixed metadata ABI: CANN 9.1's SAS_META_SIZE is 1024 int32 entries.
  # The CANN 9.2 mainline binding at e7da181 uses SMLA_METADATA_SIZE=2048.
  _CANN_910_SPARSE_FLASH_MLA_METADATA_INT32_COUNT = 1024
  _CANN_920_SPARSE_FLASH_MLA_METADATA_INT32_COUNT = 2048
  ```

  同一批注册接口里，`quant_lightning_indexer_metadata` 在 9.1/9.2 都返回 1024
  （`get_quant_lightning_indexer_metadata_size()`）。两类 metadata 从此出现宽度分叉。

SGLang 侧的关联提交：

- **#50203**（`9ddaa93234`）开始调用 `get_sparse_flash_mla_metadata_size()`；
  decode graph 是逐 key 分配 buffer，因此安全。
- **#49481**（`2a71304ac5`，2026-11-17）新增 `dsv4_prefill_graph.py`，采用上面的
  “共享宽度 = max(producer numel)” 写法。合入验证在 A5 / CANN 9.1 上完成，四个
  producer 都是 1024，共享宽度恰好正确，问题被掩盖。

## 时间线

| 时间 | 事件 |
| --- | --- |
| 2026-11-10 | sgl-kernel-npu #939 定义 CANN 9.2 的 sparse metadata = 2048，QLI = 1024 |
| 2026-11-17 | sglang #49481 合入 breakable prefill graph 的共享宽度分配（A5 / 9.1 验证通过） |
| 2026-11-28 | B060（CANN 9.2 / A3）nightly 首次真机验证，capture 报 `EZ0015` |
| 2026-11-30 | 修复：逐 producer 按 ABI 宽度分配（sgl-project #53732 / Ascend #1529） |

## 为什么之前的 CI 没发现

- A5 走 `is_npu_arch35()` 分支，使用 `mixed_quant_sparse_flash_mla_metadata`，9.1/9.2
  都是 1024，不触发分叉。
- A3 的 per-commit NPU CI 当时使用 CANN 9.1 镜像，四个 producer 也全是 1024。
- CANN 9.2 / A3 的 prefill graph 只在 B060 的 nightly 验证里首次运行；capture 失败
  发生在 server 启动阶段，所以整条 accuracy 用例直接判为失败。

## 修复

`dsv4_prefill_graph.py` 不再假设所有 kernel metadata 等宽，逐 key 使用 producer
自己的 ABI 宽度：

```python
# Every producer has its own fixed ABI width; on CANN 9.2 the sparse
# attention metadata is 2048 int32 while the lightning indexer rejects
# anything but 1024.
state.kernel_metadata = {
    key: torch.zeros(tensor.numel(), **int32)
    for key, tensor in seed.kernel_metadata.items()
}
```

配套改动：

- 删除 `_KERNEL_METADATA_KEYS` / `_MIN_KERNEL_METADATA_INTS`（key 集合与宽度都来自
  eager builder 的 seed，capture 只做镜像）。
- 新增 CPU 回归用例：混合 2048-int 与 1024-int producer，断言每个 capture buffer
  的宽度与其 producer 一致；修复前该用例失败（`li_quant_metadata` 被分配成 2048）。
- 上游 PR：sgl-project/sglang#53732；Ascend 发布分支 PR：Ascend/sglang#1529
  （`release/20261215`）。

## 约束沉淀

- capture 的 metadata buffer 宽度属于 **producer 的 ABI 契约**，不能按“所有
  metadata 等宽”的隐式约定分配；新增 metadata key 或升级 CANN 时需要逐 key 对齐。
- 涉及 CANN 9.2 新 ABI 的验证必须覆盖 A3 + 9.2 镜像；A5 / 9.1 的绿色结果不能代表
  9.2 的 ABI 行为。
- `QuantLightningIndexerV2` 的 metadata 是精确长度校验（必须 1024），不是最小值
  校验；任何超配都会被拒绝。
