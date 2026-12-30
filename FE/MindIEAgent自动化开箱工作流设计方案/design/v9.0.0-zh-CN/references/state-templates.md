# 运行记录模板

记录保存在协调端。E0 初始化上下文，交接之后由 PM 维护共享记录，各试验负责人写自己的元数据。恢复时沿用原目录布局。内容不变的证据直接引用。每次重试都需要新建独立试验，记录改了什么、结果如何、还剩什么问题。不重复写经过。

## 目录与版本约定

- **协调端。** `$SKILL` 是所用 Skill 的绝对路径。`$RUN` 是本轮私有目录。E0 文件、共享状态、工单、草稿、分析和报告均存放于此。每次尝试单独使用 `$LOCAL_TRIAL=$RUN/trials/<trial-id>`，保存 `meta.json`、脚本、补丁和结果。未特别标明的路径均指协调端。
- **目标容器。** 设备锁放在 `$REMOTE_RUN=<work_root>/<run_id>`，执行副本放在 `$REMOTE_TRIAL=$REMOTE_RUN/trials/<trial-id>`。只传必要的脚本、补丁和运行时输入，不维护远端 Agent 状态副本。
- **版本。** 分别记录运行 ID、Skill 的 `VERSION` 及提交号或快照摘要、实际服务端代码版本。用户指定的业务负载、分位数、并发、预算和停止位置按原约定记录。

## 产物传输

1. 先创建工单指定的本地试验目录。远端作业须确认 E0 确定的目标、完整容器 ID、挂载、执行目录和已部署的代码版本。以该版本为基准，在本地准备改动。通过已核验的 SSH 和 `docker exec -i` 只传输明确指定的输入。比对 SHA256，应用补丁前先运行 `git apply --check`，完成后核验实际差异。保留无关改动。
2. 把实际执行进程的真实退出码、日志、结果和门禁证据传回本地试验目录，失败时也要传回。不要分配 TTY。将指定的普通文件流式传到新建的私有暂存区，拒绝链接和路径穿越，比对哈希后再接收。不得传输权重、凭据或超出授权范围的数据。传输中断时，先查清作业状态，只重传缺失的部分。
3. 超大轨迹或转储文件必要时可就地分析。在协调端保存分析结论、相关摘录，以及列明容器 ID、绝对路径、大小和摘要的索引。保留原件。明确记录缺失或受限的证据。无法核验的结果不予接受。处置任何容器前，先确认材料已在本地留存或已按授权导出。

## `STATE.md`

E0 交接完成后由 PM 初始化。以下初始值可直接供 S1 采集器使用。每个字段占一行。凡经授权的范围变更都记入 `waivers`。多项工作交叠时，`stage` 表示当前获准执行的阶段；未完成的辅助工作另列在 `workers` 中。每个在运行的作业都要保留在 `in_flight` 中，直到状态核对清楚。

允许的阶段为 `E0|S1|S2|S3|S3.5|S4|S5|S6|blocked`。状态为 `in_progress`、`waiting_user`、`blocked` 或 `done`。E0 交接前使用协调端绑定记录。作业提交后，在 `in_flight` 中写入作业 ID、PID 和回执；尚未核实时记为 `unknown`。清空该字段前，先记录终态和清理证据。

```markdown
# Bring-up state
- run_id: <run_id>
- stage: S1
- status: in_progress
- updated_at: <ISO8601>
- model: <完整模型名>
- target: <别名> / container <容器> / weight <路径>
- npu_access_mode: <沿用 E0 回执中的 npu_mode>
- stop_after: <阶段或 ->
- gates: G1=pending, G2=pending, G3=pending, G4=pending
- current_trial: -
- workers: <角色、Worker ID 或由当前 Agent 自行执行的原因、本地试验绝对路径、分配的文件、状态>
- in_flight: unsubmitted
- last_evidence: <已证实或证伪的事实、路径:行号或哈希>
- phase_pairs: P=<对照、候选、窗口核验、判定>; D=<对照、候选、窗口核验、判定>; <下一步>
- open_diagnoses: <事项、P/D 侧、对照试验、BOTTLENECKS.md 条目、负责人、下一项测试及外部前提；没有则填 none>
- next_action: <一项具体的下一步行动>
- blockers: <阻塞项及证据路径列表>
- waivers: <none | 用户已确认的范围变更>
```

## `CONTEXT.md`

环境 Worker 链接协调端的原始回执。后续阶段的字段在核实前保持待验证。

```markdown
# Shared anchors
- e0_receipt: <协调端 E0_RESULT.json 路径> sha256=<摘要>
- machine: <IP> (hostname=<主机名>, host_tz=<主机时区>, container_tz=<容器时区>)
- container: <名称> id=<完整容器 ID> image_id=<摘要> image_labels=<...> mounts=<...>
- repo: <目标端运行路径> commit=<sha> dirty=<yes/no> dirty_diff_sha=<...>
- KB_ROOT: <协调端本地知识库根目录>
- knowledge_repo: <cannbot-knowledge 在协调端的路径和已核验版本>
- sglang_kb_repo: <sglang-kb 在协调端的路径和已核验版本>
- ops_transformer_repo: <路径> ref=<匹配 CANN 的分支或 master> commit=<sha>
- aisbench_benchmark: <路径> commit=<sha> cli_verified=<yes/no>
- aisbench_auto_tools_prefix: <路径> commit=<sha> config_sha256=<sha> cli_verified=<yes/no>
- operator_catalog: OPERATOR_CATALOG.md sha256=<...>; missing ops=<数量>; kernel_orders=<数量>
- knowledge_log: KNOWLEDGE_LOG.md sha256=<...>; queries=<数量>; knowledge_gaps=<数量>
- runtime: container_python=<版本> host_python=<版本> torch_npu=<版本> CANN=<版本> sglang=<版本>
- import_paths: sglang=<路径> sgl_kernel_npu=<路径> checkout_drift=<none 或偏离检出版本的证据>
- weights: <已核验的路径、大小，以及可取得的来源版本或清单>
- npu_devices: host=<N> visible=<M> authorized=<逻辑 ID> probe=<ID 与 rank 映射> full_topology=<全部授权 ID，除非另有明确限制>
- host_inventory: <SSH 校验、设备健康、被占用的 ID、证据>
- npu_access_mode: <沿用 E0 回执中的 npu_mode>
- scripts: <本地试验路径> sha256=<...> deployed_path=<如已部署，填目标端副本路径>
- accuracy: <E0 运行环境、EvalScope CLI 与版本、GPQA-Diamond 目录/版本/SHA256、198 个样本>
- kb_refs: [id@rev, ...] (conditions matched: apply|reference)
- run_dir: <协调端 $RUN 的绝对路径>
- remote_run: <容器内的 work_root>/<run_id>
- host_mounts: <仅限用户授权的挂载，如权重只读挂载>
```

## `ENDSTATE.md`

PM 在 S1 记录约定的测量规则和 G2 设置。每次比较前，填入实际负载摘要和服务设置。

```markdown
# Locked end-state contract
- P: <负载、TTFT 上限、输入吞吐目标、初始启动和压测试验、并发搜索或用户明确限制>
- D: <负载、TPOT 上限、输出吞吐目标、初始启动和压测试验、并发搜索或用户明确限制>
- comparison_groups: <按 P/D 侧和负载分组，记录设备集合、精度、有序输入摘要、请求数、并发和请求速率>
- launch_options: <P/D 各自的初始拓扑和允许的变体、不可变更的约束>
- g2: <E0 的 EvalScope 版本和数据集摘要、固定的 G2 设置与门槛>
- generation: <对外服务的模型 ID、模板、固定的生成设置、预算检查和冒烟测试证据>
```

## `BOTTLENECKS.md`

PM 在 S3.5 开始维护此文件。在证据条目上方保留一份简短的整模概况。保留的配置或优先级变化时更新。链接已有试验，只填适用的字段。单纯记录观察结果时，不要求提出候选方案、收益预测或实验。

```markdown
# Whole-model status
- P: <启动和压测试验及哈希、拓扑、特性、已测并发/请求数、最佳达标输入吞吐与 TTFT p95 或未达标情况、停止搜索的依据>
- D: <启动和压测试验及哈希、拓扑、特性、已测并发/请求数、最佳达标输出吞吐与 TPOT p95 或未达标情况、停止搜索的依据>
- Per deployment: <各套部署的正确性与稳定性证据、显存余量、下一项决策和原因>
- Residual costs: <P/D 侧、调用、形状、未被重叠掩盖的开销、证据、复核条件、所选部署上的处理决定>
```

每次实现或启动配置变更都保留原始预测，每个受影响的 P/D 侧各记一条。在 [STATE.md](#statemd) 中，把 `phase_pairs` 和 `open_diagnoses` 链接到相应条目。剩余开销是供后续复核的线索，与未决工作分开记录。

```markdown
# <事项> / <P 或 D> / <负责人>
- Priority: <实际服务形状下可节省的时间、出现频率、风险及选择本项改动的原因>
- Prediction before change: <对照 A、单位工作量上未被重叠掩盖的开销、拟议改动 B、预期轨迹与指标变化、必须守住的条件>
- Comparison: <A/B 试验 ID、负载哈希、实际形状与工作量、正式窗口、吞吐与 p95、漂移或不确定性>
- Capture: <分别记录各组的模式、脱敏命令、退出码、覆盖情况、每个接收端是否停采和完成解析、证据索引或缺口>
- Traces: <官方工具、A/B 两组的 rank、流与时间区间引用、实际调用及回退、相关工具授权>
- Critical path: <最先出现分歧的生产者 → 等待的消费者、已部署文件:行号、单位工作量节省、新增、被重叠掩盖及未解释的时间>
- Diagnosis: <其他可能原因、一项检验、预期信号和实测现象、还存在哪些可能性>
- Repair: <差异及实际加载产物的摘要、检查、重采轨迹、无插桩复测与 B 和 A 的比较，或对照实验确认限制的证据>
- Decision: <met | limited | open | blocked、原因、下一项测试或恢复条件>
- Deployment: <保留的试验、回滚方案和在运行服务的归属、下一项未被重叠掩盖的开销>
```

## 试验元数据 `meta.json`

开始前，在协调端写好 `$LOCAL_TRIAL/meta.json`。`script_path` 和 `outputs` 使用相对该试验目录的本地路径。只有已下发到目标端的作业才设置 `remote_trial`。实际执行进程退出前，退出码保持为 null。只记录确实存在的输出。

在最终报告中，利用已有作业时间戳，分别统计从本轮开始到首次整模启动、首次正确答复、P 和 D 各自首个有效结果的耗时。单列重试间隔、无效窗口和外部等待时间。缺少时间记录时标为未知。不需要新增监控器或时间限制。

```json
{
  "run_id": "<run_id>",
  "trial_id": "<trial-id>",
  "machine_ip": "<ip>",
  "role": "mix|prefill|decode",
  "timezone": "<tz>",
  "container": "<name>",
  "image_id": "<image id>",
  "source_commit": "<sha>",
  "script_path": "<trial-relative script path>",
  "remote_trial": null,
  "script_sha256": "<sha256>",
  "params": {},
  "workload_digest": "<digest>",
  "exit_code": null,
  "outputs": ["serve/startup.log", "profiles/", "results/"]
}
```
