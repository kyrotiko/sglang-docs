# 提单 2｜A3 GLM-5.3-W8A8：AllGather 报 256/1024，修复启动后开图精度仍低

**结论（2026-12-07 核对）：** 这是同一条用例先后暴露的两个缺陷，不是同一处行数错误。第一处修复让服务能够启动；第二处修复让开图推理的结果恢复正常。B060 双节点重新跑 CI，开图 GPQA Diamond **182/198（91.9%），通过**；同配置关图对照是 **184/198（92.9%）**。

## 1. 原因分析

| 阶段 | 原因及引入来源 |
| --- | --- |
| **启动失败：AllGather 收到 256 行，预期 1024 行** | [sglang #49481](https://github.com/sgl-project/sglang/pull/49481) 在录制预填充图时，把整组的图档位宽度当成每张卡的 MoE 输入行数。此配置是 2 节点共 32 卡、8 个注意力数据组，每组 4 卡分摊 token。1024 档切分后，每卡进入专家层（MoE）的实际输入是 `1024 / 4 = 256` 行。AllGather 是把各卡输入收集起来的操作，它发现描述与本卡输入不符便报错；256 不是短提示词偶然产生的长度。 |
| **启动后掉精度：同一行在录图和回放时代表不同 token** | [#42977](https://github.com/sgl-project/sglang/pull/42977) 和 [#42978](https://github.com/sgl-project/sglang/pull/42978) 分别引入索引器与注意力的查询分片优化。它们和 #49481 的开图路径组合后出现布局不一致：录图时用满档样例，卡上只保留本地那段查询及其历史位置清单（top-k）；回放时，真实请求例如 487 个 token 被补到 512 行，图外注意力按实时长度拒绝分片，而图内仍产出本地行。行号对不上，服务不一定报错，却可能答非所问。不是说上述优化在不开图时也有错，也不能把掉分归因于 AllGather 启动检查。 |

## 2. 修改文件清单

[主仓 #53732（两项修复）](https://github.com/sgl-project/sglang/pull/53732/files)；Ascend 的两项修复已分别合入 `release/20261215`。以下路径相对于 SGLang 仓库根目录。

| 发布分支 PR | 修改文件 | 作用 |
| --- | --- | --- |
| [#1529](https://github.com/Ascend/sglang/pull/1529/files) | `python/sglang/srt/hardware_backend/npu/graph_runner/breakable_npu_graph_backend.py`；`python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py` | 移除图后端发布的错误行数，由实际接收输入的 MoE 分发器确定各卡宽度。 |
| [#1529](https://github.com/Ascend/sglang/pull/1529/files) | `test/registered/unit/npu/graph_runner/test_breakable_npu_graph_backend.py`；`test/registered/unit/moe/test_ascend_ops.py`（发布分支） | 删除断言旧行为的测试；新增 32 卡、每卡 256 行的回归。主仓的对应回归在前一个文件。 |
| [#1542](https://github.com/Ascend/sglang/pull/1542/files) | `python/sglang/srt/layers/attention/dsa/dsa_token_shard.py`；`python/sglang/srt/layers/attention/dsa/dsa_npu_indexer.py` | 预填充图内，注意力和索引器都不切查询行。 |
| [#1542](https://github.com/Ascend/sglang/pull/1542/files) | `test/registered/attention/unittests/dsa/test_dsa_token_shard_plan.py`；`test/registered/attention/unittests/dsa/test_dsa_npu_indexer_query_shard.py` | 验证图内即使有缓存的分片计划也不用；离开图后仍可分片。 |

## 3. 处理意见

在两节点都加载 **#1529 和 #1542** 后，重新跑 A3/B060 的 GLM-5.3 双节点 GPQA CI。保持 32 卡、注意力数据组数 8、`ascend_ops` 的 `prefill=allgather`、图档位 `128 512 1024` 不变。先确认三档录图成功，再确认评测日志有 `Prefill batch ... npu graph: True`，最后检查 198 题得分：仅服务启动成功或回退到不开图执行，都不能验收精度修复。发布镜像内置修复后，建议不再覆盖补丁，按同一配置复跑一次。

## 4. 实现说明

1. **每卡送多少行，由分发器判断。** 优先使用已有布局或从当前批次推导；只有在预填充图内没有可用布局、各卡又按同一档位等宽录制时，才用本卡张量的行数代表各卡宽度。保留本卡一致性校验，不需要在录图期间临时向其他卡询问行数。
2. **每行代表哪个 token，录图和回放必须一致。** 两个 NPU 查询分片入口都在读取缓存计划前检查 `is_in_prefill_graph_scope()`。如果在预填充图内，就返回 `None`（不分片），让图内索引器和图外注意力读同一套完整行。不开图的预填充仍可分片；没有修改 GPU、解码或 MoE 的路由策略。

## 5. 开发人员测试报告

| 条件 | CI 链接 | 核对结果 |
| --- | --- | --- |
| 修复前：开图启动 | [主仓原始失败 job](https://github.com/sgl-project/sglang/actions/runs/46096195872/job/140828789539) | 录图预热报 `256 rows, expected 1024`，未进入评测。 |
| 已修行数，未修查询布局：开图 | [主仓 B060 精度失败 job](https://github.com/sgl-project/sglang/actions/runs/46574550394/job/142463255288) | 能录图和答题，但只有 **137/198（69.2%）**，低于用例通过线 88.67%。 |
| 关图对照 | [Ascend B060 关图 job，通过](https://github.com/Ascend/sglang/actions/runs/46624613832/job/142563123865) | **184/198（92.9%）**。这是对照，不是开图验收。 |
| 两项均修复：开图重跑 | [Ascend B060 `temp-glm53-graph-mix-a3`，通过](https://github.com/Ascend/sglang/actions/runs/46801975600/job/143190456397) | 三档录图通过，评测命中预填充图，无 256/1024 报错；**182/198（91.9%）**，超过基线 91.2% 和用例通过线。 |

[原始提单](https://github.com/EdwardXuy/log-doc/blob/main/sglang-prefill-graph-dts-2026-11-28/dts提单-2-glm53-allgather-row-mismatch.txt) · [完整 CI 验证报告](https://github.com/EdwardXuy/log-doc/blob/main/sglang-prefill-graph-pr53732-2026-11-30/PR53732-验证报告-PR2-PR3-2026-11-30.md)
