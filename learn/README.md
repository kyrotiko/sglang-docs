# SGLang 学习资料

通用教程放在本目录。围绕具体特性的学习资料和对应方案放在一起，位于 `FE/<特性目录>/learn/`。交互页可在本地用浏览器打开；如需在页面之间跳转，请保留仓库目录结构。

## 通用原理与环境

| 想了解什么 | 学习资料 |
| --- | --- |
| 一条请求从调度到模型计算要经过哪些进程？ | [推理执行模型与并行同步](sglang-execution-model-viz.html) · [ModelRunner 与注意力后端](sglang-modelrunner-viz.html) |
| 不同请求怎样合成一个批次？ | [批处理动画](sglang-batch-viz.html) · [批次形状与字段速查](sglang-batch-shapes.md) |
| 为什么 Prefill 能并行处理一整段输入？ | [Prefill 并行原理](sglang-prefill-parallel-viz.html) |
| 图捕获与回放省掉了什么？ | [Full 与 Breakable CUDA Graph](sglang-cudagraph-viz.html) |
| DeepSeek-V4.1 相比 V4 有哪些架构变化？ | [文字笔记](sglang-deepseek-v4.1.md) · [交互学习页](sglang-deepseek-v4.1-viz.html) |
| 如何在 Windows 上使用多条 VPN 线路？ | [Docker 与 UniVPN](docker-univpn/README.md) |

## 特性配套学习页

| 特性方案 | 学习资料 |
| --- | --- |
| [MindIE-Agent 自动化开箱](../FE/MindIEAgent自动化开箱工作流设计方案/README.md) | [Ascend 新模型首批支持与后续调优 PR 调研](../FE/MindIEAgent自动化开箱工作流设计方案/learn/npu_bringup_pr_survey_2026-12-26.md) |
| [DeepSeek-V4.1 mHC 算子优化](../FE/DeepSeekV4.1mHC优化PR拆解/README.md) | [八幕代码动画 · 四流手算与 40 层地图](../FE/DeepSeekV4.1mHC优化PR拆解/learn/dsv41-mhc-code-walkthrough.html) · [代码走读 · 从上一组 pre 到 77 次融合](../FE/DeepSeekV4.1mHC优化PR拆解/design/code_walkthrough.md) |
| [A3 DeepSeek-V4.1 KV Cache INT8](../FE/A3DSV4.1KVCacheINT8适配设计方案/README.md) | [608 B 新手代码走读](../FE/A3DSV4.1KVCacheINT8适配设计方案/design/code_walkthrough.md) · [旧版 528 B 交互页与 SVG 动画](../FE/A3DSV4.1KVCacheINT8适配设计方案/analysis/gap_analysis.md#history) |
| [DeepSeek-V4.1 HiCache L2](../FE/DeepSeekV4.1HiCacheL2独立设计方案/README.md) | [KV 池与索引](../FE/DeepSeekV4.1HiCacheL2独立设计方案/learn/dsv41-kv-structure-viz.html) · [L2 卸载与回载](../FE/DeepSeekV4.1HiCacheL2独立设计方案/learn/sglang-hicache-kv-offload-viz.html) · [C1/C2 与 V4 的差异](../FE/DeepSeekV4.1HiCacheL2独立设计方案/learn/dsv41-low-ratio-vs-v4-viz.html) · [整页搬运](../FE/DeepSeekV4.1HiCacheL2独立设计方案/learn/dsv41-fullpage-transfer-viz.html) |
| [去除 EAGLEDraftNpuGraphRunner](../FE/RemoveEAGLEDraftNpuGraphRunner设计方案/remove_eagle_draft_npu_graph_runner_design.md) | [草稿图与 DP 投票](../FE/RemoveEAGLEDraftNpuGraphRunner设计方案/learn/sglang-eagle-draft-npu-graph-runner-viz.html) · [graph.update 与序列长度](../FE/RemoveEAGLEDraftNpuGraphRunner设计方案/learn/sglang-npu-graph-update-viz.html) · [draft-extend](../FE/RemoveEAGLEDraftNpuGraphRunner设计方案/learn/sglang-eagle-draft-extend-viz.html) |
