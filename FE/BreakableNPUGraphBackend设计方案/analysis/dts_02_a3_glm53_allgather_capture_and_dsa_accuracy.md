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

**【代码片段，修改部分用红色字体标出】**

![红字标出修改：删除整档宽度发布，按本卡行数兜底，两个 DSA 入口在预填充图内返回 None。](assets/dts02-glm53-code.svg)

上图只摘录行为变更，省略注释和一次性日志。完整差异：[AllGather 行数修复 #1529](https://github.com/Ascend/sglang/pull/1529/files) · [查询分片修复 #1542](https://github.com/Ascend/sglang/pull/1542/files)。

1. **启动：** 取消录图后端把 1024 当成每卡行数的做法。分发器优先使用已有布局；仅在图内缺少布局且等宽录制时，按本卡真实的 256 行兜底，仍检查本卡输入是否一致。
2. **精度：** 在读取缓存计划之前，两个 NPU 查询分片入口都先判断是否在预填充图内。图内返回 `None`，即录图、回放都不切查询行；普通预填充仍可使用分片优化。

**【代码修改部分是否有注释】** 是。`ascend_ops.py` 说明了录图时不能从设备读回各卡行数，以及等宽条件下为何可用本卡行数；两个 DSA 入口说明了固定查询布局的原因。源码注释未写问题单号、日期或姓名；问题关联见[原始提单](https://github.com/EdwardXuy/log-doc/blob/main/sglang-prefill-graph-dts-2026-11-28/dts提单-2-glm53-allgather-row-mismatch.txt)。修改人均为 `kyrotiko`，修改日期（UTC）和变更分别见 [2026-12-01：AllGather](https://github.com/kyrotiko/sglang/commit/4bac6602be9ce1720472672e5465c5bcae45f30a)、[2026-12-02：查询分片](https://github.com/kyrotiko/sglang/commit/100d6c0166d63c2790e50ee2816978d8a05574a7)。

**【性能验证结果】** 已做影响分析，未做修复前后性能实测。行数修复不新增卡间通信；禁用图内查询分片后，每卡可能需要处理更多查询行，不能由精度通过推断性能无回退。[PR 性能说明](https://github.com/Ascend/sglang/pull/1542#issue-creation-box)已记录此影响，未见独立性能讨论纪要。若项目经理审核要求验收性能，应在同机、同档位和相同请求下，补测首个输出 token 的等待时间及录图峰值显存。

## 5. 开发人员测试报告

**【产品环境自验过程】** 使用 Ascend A3 两节点、每节点 16 卡，B060 镜像，运行 GLM-5.3-W8A8，使用 NEXTN 及 `ascend_ops`（`prefill=allgather`）。先记录未修复和只修行数时的结果；用关图结果作对照，再在两节点应用两项修复，重启并录制 128、512、1024 三档。运行同一套 GPQA Diamond 198 题，检查评测日志确有 `Prefill batch ... npu graph: True`，再比较得分。下表为既有真机 CI 的非串口日志，本次整理报告未重新执行测试。

**【产品环境自验结果及记录】**

| 条件 | CI 链接 | 核对结果 |
| --- | --- | --- |
| 修复前：开图启动 | [主仓原始失败 job](https://github.com/sgl-project/sglang/actions/runs/46096195872/job/140828789539) | 录图预热报 `256 rows, expected 1024`，未进入评测。 |
| 已修行数，未修查询布局：开图 | [主仓 B060 精度失败 job](https://github.com/sgl-project/sglang/actions/runs/46574550394/job/142463255288) | 能录图和答题，但只有 **137/198（69.2%）**，低于用例通过线 88.67%。 |
| 关图对照 | [Ascend B060 关图 job，通过](https://github.com/Ascend/sglang/actions/runs/46624613832/job/142563123865) | **184/198（92.9%）**。这是对照，不是开图验收。 |
| 两项均修复：开图重跑 | [Ascend B060 `temp-glm53-graph-mix-a3`，通过](https://github.com/Ascend/sglang/actions/runs/46801975600/job/143190456397) | 三档录图通过，评测命中预填充图，无 256/1024 报错；**182/198（91.9%）**，超过基线 91.2% 和用例通过线。 |

**【是否需要向其他版本同步该问题】：是（需抄送所有 TSE）。** Ascend `release/20261215` 已合入 [#1529](https://github.com/Ascend/sglang/pull/1529)（启动）和 [#1542](https://github.com/Ascend/sglang/pull/1542)（精度）；SGLang `main` 通过 [#53732](https://github.com/sgl-project/sglang/pull/53732) 同步，核对时尚未合入。本报告未执行抄送。

[原始提单](https://github.com/EdwardXuy/log-doc/blob/main/sglang-prefill-graph-dts-2026-11-28/dts提单-2-glm53-allgather-row-mismatch.txt) · [完整 CI 验证报告](https://github.com/EdwardXuy/log-doc/blob/main/sglang-prefill-graph-pr53732-2026-11-30/PR53732-验证报告-PR2-PR3-2026-11-30.md)
