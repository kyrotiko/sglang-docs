# run20：S5 空转复盘和纯 P 对照（2026-12-26）

[Skill 设计](../design/npu-model-bringup-skill-design.md) · [此前各轮调优](tuning_rounds_summary_2026-12-25.md) · [目录](../README.md)

## 为什么没有推进

同一组官方 AISBench 小规模纯 D 探针，G6 和 V10 各成功 2/2，输入 16,384、输出 2，实际命中都是 16,256。请求成功不代表满足纯 D 要求。旧工单将开发全前缀复用列在所有正式测量之前，导致不依赖缓存的纯 P 也一直没有跑。旧线程没有把已排除的方案、最小复现与可先做的对照分别持久化。

本节时间均为北京时间。旧任务最后一份正式状态在 11:27 更新。12:11 至 15:27 的 Codex 事件中有 43 次上下文压缩，压缩后 43 个窗口均有命令引用 `current-state.json`，41 个窗口引用 `req.py` 和 41 个窗口引用 `dspark_worker`。未发现新一轮服务试验。实际报告的上下文窗口为 258,400，不是配置里写的 1,000,000。现有证据能确认重复调研和没有新实验，但不足以把问题归因于某一个模型、网关或压缩算法。

15:27 确认目标容器只有 `sleep`，只中断旧 Codex 进程，不删除会话、服务代码或试验产物。15:31 使用同一模型和推理强度，换干净上下文，只交接两次纯 P 测量、入口、约束与结果路径。15:33 提交 G6，核验其回执及资源清理后于 15:39 提交 V10。提交前先记录试验 ID，随后记录原作业、租约、结果位置和下一条动作。

## 检测器的回放

[事件回放工具](tools/watch_progress.py) 已移到文档仓，不属于开箱 skill。在本报告所在目录运行 `python3 -I tools/watch_progress.py < events.jsonl`，或用 `--receipt <回执路径>` 指定可变化的小回执文件。工具从标准输入读取 Codex 事件。只比较工具输出的行指纹和小回执的摘要，不输出源码。最近 24 项中，有至少 12 项较长且半数以上有效行在此前 128 项中出现、期间指定回执未变化时，通知 PM 核实。时间长、短心跳、首次扫描大量不同文件都不单独触发。告警不等于失败，不能自动停止在途任务。

离线回放上述区间 3,485 条工具输出（未重建历史回执变化），第一次提示出现在 12:25:32，第 236 条输出。新线程首轮预检回放没有触发。实际接手时另有按命令数的粗筛，25 条命令时曾因核对租约触发，不能将固定条数当硬性终止条件。测试覆盖重复阅读跨压缩、短输出、不同输出、新增或更改回执；15 项离线回归通过。

## 纯 P 的实验条件

MiniMax-M3.1-Flash-W4A8 文本路径，TP8 × DP2，16 个逻辑设备、8 个物理封装。两臂均关闭图和 radix。G6 关闭 overlap，V10 同时启用 DSpark 和 overlap，因此不能分解两者单独贡献。脚本入口为 `work/pm/host23/submit_aisbench_phase.py`，走官方租约、`run_phase.py`、`aisbench_auto_tools_prefix` 和 AISBench。GSM8K normal，输入 16,384、输出 1，并发上限 32、64 条请求。两端配置 SHA256 一致，未使用保留集。原始证据根目录为 `work/runtime_perf/aisbench/runs/<试验 ID>/`，保留 `progress.json`、`analysis.json`、`gate.json`、`cleanup.json`、`outcome.json` 与 `outputs/`。试验 ID 的时间字段不代替实际提交时间。

## 可比性检查

- `run20-g6-p-only-20261226t0733z`：正式请求 64/64 全部为 `16384/1/0`（输入、输出、缓存），官方全程输入吞吐 13,057.4093 tok/s，首 token 延迟 p95 39.7431 s，正式窗口未检测到运行时编译，gate 与清理通过。
- `run20-v10-dspark-p-only-20261226t0741z`：64/64 成功、实际长度一致，但正式窗口中 `_prefill_bnsd_score_kernel` 等发生运行时编译，`formal_no_runtime_compile` 不通过。另外两次抽样只有 3 条题目相同（按多重集合计），同一序号相同的题目为 0。此臂仅留诊断，不计算增益。服务停止后 MindIE 释放钩子还报观测超时，经核对后正常释放本次租约，见 [MA-23、MA-24](mindie_agent_issues_2026-12-22.md)。两臂均已终止才中断第二个 Codex 工作会话，避免自动重试与独立复测重叠。
- 工具仓 `4f47a7cfa4`：`generate_dataset.py:257` 的固定长度 normal 路径不把 seed 传给 `DataPicker`，`data_picker.py:67` 使用 `random.choice`。命令参数、输入长度和 seed 相同并不能证明语料相同。模板现在把实际 JSONL 的路径与摘要写入 `<log>.dataset.json`。后续对照通过 `P_DATASET` 和 `P_DATASET_SHA256` 复用文件，发压前后验哈希；新增语料变化拒绝回归，离线用例增至 16 项。
- `run20-v10-p-frozen-20261226T075002Z`：保留旧脚本，另存 `submit_aisbench_frozen_p.py` / `run_phase_frozen_p.py`，后者两端 SHA256 为 `d6af0e46caa6c89589eee95988a5b4bfd1d387a478ca5d3d608f3064464d6620`。使用官方 `--dataset` 读取 G6 原始语料的独立副本（SHA256 `4a0128197458d15ec759b812cd430160591d1cbbedc8fde497508e04d5520997`）。重新用原 tokenizer 应用 chat 模板，64 条题目的顺序、内容摘要和长度都与基线一致；不是复用旧测试结果。

## 纯 D 的独立复现

现场源码 `82b32b6a4df355a954a7308411a08963a251d1b4`。以普通文本请求、无 logprob 附加限制为条件，隔离执行 `managers/req.py:1276` 的 `_compute_max_prefix_len` 和 `mem_cache/radix_cache.py:217` 的 `page_aligned`。这是 CPU 上限复现，不是发压结果。

| 输入 | 页大小 | 匹配上限 | 对齐后上限 |
| ---: | ---: | ---: | ---: |
| 16384 | 128 | 16383 | 16256 |
| 16384 | 1 | 16383 | 16383 |
| 16385 | 128 | 16384 | 16384 |
| 16383 | 128 | 16382 | 16256 |

调页大小或更改输入长度都不能使这条路径完全命中。沿用逐条 `cached_tokens == prompt_tokens` 的验收要求。下一项限定为验证是否存在可复用末 token 状态、返回正确首 token 且不重算前缀的路径；需验证数值、失效回收和投机回滚，不能只改统计值。缺少能力时保持纯 D 未通过，不将结果归为 DSpark 退化，不阻塞其他独立实验。

知识检索：MindIE KB 查询 `SGLang RadixCache 100% prefix hit max_prefix_len input_len - 1 page alignment cached logits prefill bypass`，`framework=sglang`。4 张导航卡均未达到直接应用条件。`unit-sglang-radix-reanchor-and-prefill-reservation@1` 描述页所有权及预留，针对不同提交。协调端 `sglang-kb@590d33bcb4` 和 `cannbot-knowledge@7c8853a6ca` 检索末 token logits、全前缀命中、`max_prefix_len` 减一和 100% 命中未获直接解法。缺口：如何在保持首 token 与投机验证语义的前提下复用完整前缀。
