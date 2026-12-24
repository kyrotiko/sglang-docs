# 知识库检索审计与知识缺口（2026-12-24）

本文记录 `npu-model-bringup` 实测中**是否真的检索了知识库**、检索到了什么、哪些问题检索不到，供知识工程同事补充/修订知识卡片。后续每次运行会在运行目录产出 `KNOWLEDGE_LOG.md`，把查询命令、条件、pinned refs、命中/未命中、适用性判断和 `knowledge_gap` 留痕并汇总到本文/后续同类文档。

## 1. 检索行为审计

结论：已完成的 run8（2.4 静态 S1）、run9（2.3 S1/S2）和 run12（2.4 基础文本 bring-up）**都实际执行了知识库查询和代码仓检索**，不是只读 README 或凭经验猜测：

| 运行 | MindIE KB 查询/精读 | 克隆知识库/算子仓检索 | 证据 |
| --- | --- | --- | --- |
| run8（2.4，静态 E0/S0/S1） | CLI `kb query`：`framework=sglang,intent=apply` 及 `framework=vllm-ascend,intent=reference`；`kb explain` 逐条读取 pinned ref（SGLang CANN executor@2、MoE/GMM/SwiGLU/MC2@1、vLLM W4A8 recipe@1）；`npu_platform=A3` 首次条件不匹配，改用 `Atlas_A3`/reference 口径 | `cannbot-knowledge@fb1d6913...`、`sglang-kb@b5d41032...` 精确检索 MiniMax/M3.1/W4A8/OAI/indexer；`ops-transformer`、`sgl-kernel-npu` 算子候选检索 | `run8` `CONTEXT.md`、`MODEL_CONTRACT.md`、`trials/s0-kb-*`、`trials/s0-explain-*`、`reports/issues.md` |
| run9（2.3，E0/S0/S1/S2） | `mindie kb query` 先 `framework=sglang`（apply）再 `vllm-ascend`（reference）；`ready_to_apply=false` 原样记录；`cannbot-knowledge` 精确 M3.1 命中 131 行，`sglang-kb` 仅 1 条 cookbook 链接；五个仓库搜索和算子 ABI 查询均留日志 | `cannbot-knowledge@fb1d6913...`、`sglang-kb@b8faecc8...`、`sgl-kernel-npu`、`sglang` main、`ops-transformer` 9.2.0 分支搜索；记录 `search-manifest.json` 与源码/知识卡路径 | run9 `CONTEXT.md`、`MODEL_CONTRACT.md`、`OPERATOR_CATALOG.md`、`reports/tool-and-skill-issues.md` |
| run12（2.4，E0–S3 基础文本） | `mindie kb query`（`reports/kb-minimax.json`）：matched 329 / admitted 34 / omitted 295，返回 msModelSlim/量化邻接卡；全部 `ready_to_apply=false`、`applicability_state=unknown`；`kb explain` 读取 `unit-msmodelslim-model-adapter-and-ep-layerwise-quantization-sop@1` 等；`mindie kb distill` 成功生成 local-only 卡片 | 五个仓库按 model/sparse/quant/norm/rope/activation/MoE/cache/graph 搜索；读取 cannbot MiniMax sparse/OAI/indexer 指南和 sglang-kb 运行环境/推理服务/算子页面；结合目标镜像源码/ELF/头文件核验 | run12 `reports/kb-minimax.json`、`kb-explain-modelslim.json`、`reports/tool-skill-issues.md`、`reports/experiments.md`、`MODEL_CONTRACT.md`、`OPERATOR_CATALOG.md` |

说明：run8/run9/run12 的 MindIE MCP 工具未热加载时使用了 CLI fallback（并保留输出）；检索结论没有被当作 `ready_to_apply=true` 或实测设备证据，均结合实际源码/目标镜像核查。

## 2. 检索不到/不足的知识缺口（给知识工程同事）

| ID | 缺口 | 本轮实际检索情况 | 影响 | 建议改进 |
| --- | --- | --- | --- | --- |
| KG-01 | 缺少本模型精确 bring-up recipe：`MiniMax-M3.1-Flash-W4A8` + SGLang Ascend + B091/A3 + ModelSlim + 文本路径 | cannbot 只有 M3/M3.1 邻接的 vLLM-Ascend recipe、通用稀疏 attention/GQA/OAI 卡；sglang-kb 仅 cookbook 链接；没有这份混合量化 checkpoint 在 SGLang A3 的最小可运行配置、参数和补丁说明 | 需要靠读 SDK/模型源码和反复实测拼装；TP/参数/语言路径选择缺少权威入口 | 新增模型卡：checkpoint/量化布局、已验证 SGLang commit/镜像、最小 serve flags（含 `--language-model-only`、auto KV、eager）、已用补丁与已知问题、适用条件 |
| KG-02 | 缺少 ModelSlim 混合量化 attention 元数据处理说明：`fa_quant_type=FAKQuant`、`QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL`、120 个 `fa_v.scale/offset`、INT8 indexer | KB 检索未找到针对该 checkpoint 的明确说明；run9 查询到的 ModelSlim 卡为通用量化/调优流程，`ready_to_apply=false`；auto/BF16 路径下这些可选 FA 元数据如何处理、何时必须启用 INT8 attention 无现成卡片 | 容易误判为强制 `--kv-cache-dtype int8` 或误删必需权重；需要自己审计并解释 120 个可选 key | 新增量化契约卡：列出每种 `quant_type` 与 SGLang/ModelSlim 支持矩阵、auto/BF16 下可选 FA 的处理策略、必须启用/可延后的条件、已知不支持项 |
| KG-03 | 缺少 SGLang Ascend MoE/activation 适配卡：ModelSlim runner 误分发、MiniMax OAI activation（alpha=1.702、limit=7、gated、beta=1）、TP8 D384 宽度约束 | KB 有通用 OAI/SwiGLU 卡但没有 SGLang ModelSlim Ascend runner 路由与 MiniMax 专用语义/宽度选择说明；实际靠 traced error + 源码阅读定位并打 patch | 启动 warmup/TP8 后才暴露，修复成本高 | 新增模型/算子适配卡：错误签名（`AscendQuantInfo has no attribute use_mxfp8`）、正确 runner 选择、OAI 公式与 D%1536 约束、torch_native fallback 适用条件 |
| KG-04 | 缺少独立数值参考/G2 golden：本 checkpoint、混合精度、A3 上无 logits/logprobs/eval 基准 | 多轮检索 cannbot/sglang-kb/模型自带资料均无独立 golden；run12 `REFERENCES.md` 只能列获取计划并标 `G2 unverifiable` | 只能验证内部一致性/chat smoke，无法证明数值正确性 | 增加 reference 数据卡：同精度参考来源、固定 prompt/tokenizer hash、容差规范、可复现导出脚本/输出 artifact 索引 |
| KG-05 | `sglang-kb` 对 MiniMax-M3.1 覆盖薄且 cookbook 过期：仅 cookbook 链接，cookbook 仍写 support PR=TBD、以 NVIDIA/AMD NVFP4 为主，与当前 main/Ascend ModelSlim 路径不一致 | run8/run9/run12 精确搜索只有 cookbook 入口；实际 main 已包含 M3.1 相关类/配置和 Ascend 路径 | 用户按知识库可能得到错误平台/量化配方或怀疑模型不支持 | 更新 sglang-kb 模型支持矩阵（A3/W4A8/ModelSlim/文本路径/已验证版本），加 M3.1 页面并标注与 cookbook 的版本差异 |
| KG-06 | `cannbot-knowledge` MiniMax 相关卡片的版本偏旧：SGLang 稀疏 attention/GQA/indexer/OAI 卡多引用旧 commit（如 `dadff253`/`dda6d36`）和旧 kernel 快照 | run8/run9/run12 读到 `sglang_ascend_model_minimax_qk_oai.md`、API 卡等，但都没有覆盖当前 B091/A3 + 最新 SGLang main 的完整组合；部分 API 名称/布局需重新对源码/ELF | 卡片可能产生 stale 结论，需要额外源码审计 | 给卡片增加 revision/commit/image 兼容区间与最后验证时间；补一条“当前 main/B091 验证快照/差异” |
| KG-07 | MindIE KB 的检索命中/条件元数据不足：`kb query` 返回大量通用/邻接卡，`ready_to_apply=false`，缺 `domain/npu_platform/cann_versions/hardware/workloads` 等条件；精确模型卡难发现 | run12 `kb-minimax.json` 329 matched / 34 admitted，返回 msModelSlim/量化邻接卡而非 MiniMax SGLang bring-up；run8/run9 均出现 conditions 不匹配、`ready_to_apply=false` | 检索结果“看起来有内容”但不可直接应用，模型容易误用邻接经验 | 为模型 bring-up 卡补齐 conditions 和适用性元数据；增加模型/量化/引擎精确别名/标签与失配原因提示；让 query 明确返回“无精确命中 + 最近邻卡” |
| KG-08 | `ops-transformer`/算子库与模型算子族之间缺映射索引：有 attention/MoE/GMM/MHC 等通用实现，但没有 MiniMax-M3.1 所需算子到可用 kernel/已知缺口的映射 | run9/run12 搜索 `ops-transformer` 9.2.0 未命 MiniMax 名称，只得到通用候选；ABI registry 也有部分名称 `not catalogued`（MA-19） | 写算子目录/评估 kernel 适配时需要人工建立映射 | 增加“模型→算子族→候选 kernel/ABI/已知约束”索引卡，并列出未覆盖的量化 attention/indexer 项 |
| KG-09 | 缺少 checkpoint chat template / reasoning parser / `reasoning_effort=none` 兼容说明：checkpoint 模板默认 adaptive thinking；cookbook 示例 `reasoning_effort=none` 在现有 API 返回 400；原始 untemplated 续写不可作为质量探针 | 实际检索与代码/接口测试发现，而非知识库卡片给出；run12 记录 `WO-PROTOCOL` | 基本 smoke 可能因协议假设错误出现 400/乱码，误判模型质量 | 新增 prompt/parser 协议卡：MiniMax M3 模板字段、thinking/parser 参数、greedy 参考提示与已知 400 条件 |

## 3. 给知识工程的改进建议

1. **优先补 KG-01/KG-02/KG-03/KG-04**：它们直接决定新模型能否一次性自动适配并通过基本 bring-up/验收。
2. 每张卡带固定元数据：模型/量化/引擎/平台/版本区间、来源 commit/image、最后验证时间、可复现命令、已知失败模式；让 `mindie kb query` 能区分精确卡、邻接卡、不可应用卡。
3. 给知识库增加“未命中记录回流”流程：运行生成的 `KNOWLEDGE_LOG.md` / `knowledge_gap` 可汇总为知识工程 backlog，定期转换为卡片。
4. 后续运行若确实没有调用知识库，视为流程缺陷；若调用了但只命中邻接/不可应用卡，也要把缺口写清楚，而不是把“查过了”当成“有知识”。
