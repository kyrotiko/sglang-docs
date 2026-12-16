# DeepInfer Prefill：如何用 CPU/NPU 流水覆盖批间空泡

供评审。2026-12-03 静态代码分析与已有 trace 对照，未为本文启动新压测、未修改生产 Scheduler。参考版本：DeepInfer [`68f0edb`](https://github.com/deepseek-ai/DeepInfer/tree/68f0edbe7f273b2465303b014a5b763b0d3643df)，SGLang 团队基底 [`ca30f06`](https://github.com/randgun/sglang/tree/ca30f063269bf1e790de1559a9edd28eaff63229)。实测 trace 来自 [已复现的双形状 MegaMoE 21K 配方](README.md)，**不是** `ca30f06` 的原生 `fused_op`。

## 结论

**DeepInfer 的关键不是开 Prefill 图，而是把不依赖上一批结果的 CPU 工作从批间空档搬到设备计算期间。** 开启 ZOS 后，CPU 提交第 N 批、不在步末阻塞，趁设备仍在处理第 N 批时准备第 N+1 批；提交 `forward(N+1)` 后再收 `N` 的结果。SGLang 生产 Scheduler 已有相同的基本顺序，但已测 MegaMoE 离线入口显式禁用了 overlap，而且每步做设备同步。**这说明生产机制可以作为对照，不说明只改一个开关就能消掉实测空泡。**

## DeepInfer 实际怎么做

| 阶段 | 实现与约束 |
| --- | --- |
| CPU 提前排下一批 | `LLMEngine.step()` 先调用 C++ `scheduler.schedule()`，构造请求和设备输入的元数据，再进入 worker。ZOS 上一轮提交后已返回，CPU 不必先等上一轮结果。ZOS 的 scheduler 仍走 CPU DP group 做跨 rank 协调，通信没有被取消。 |
| 先发本批 forward，再收上批 | `Worker.execute_model_step` 依次执行 `execute_main_model(N+1)` → `_post_process_step(N)` → `execute_sample(N+1)`。前向提交后，CPU 仅等上批的 `sample_end_evt`，不要求本批 forward 完成；因此具备覆盖上批 CPU 后处理的条件。若前向下发链路自己阻塞，实际覆盖仍会缩小。 |
| 把本批结果留给下一步 | 提交当前采样后记录事件，把输入、输出和元数据装进 `prev_step_state`。ZOS 不在步末等待；非 ZOS 立即同步并处理当前结果。最后一个在途批用 `flush_inflight_reqs()` 收掉。资源延迟释放走 `DeferredRelease`，它仍保留 clone 等资源的事件依赖。 |
| 异步准备输入 | Prefill 的 `_prepare_input_driver` 走 eager，`h2d_batch()` 批量搬元数据。小张量合并到 pinned host buffer，较大的张量可直传；在独立拷贝流提交，计算流等 ready event，不让 CPU 逐个阻塞等待。`forbid_cuda_sync()` 是 Torch 可见同步的调试约束，不覆盖所有同步（显式事件同步就不在该守卫覆盖范围内）。 |
| 同一请求的 chunk 也能提前排 | `cache.num_tokens + total_inflight_tokens` 计算下一块起点和 KV 预留。在途不等于提交完成：必须保留取消、最后一块交接、页引用与释放约束。**本轮稳态 4K 每步是独立请求，先不用移植整套账本。** |

入口与依赖：[Worker.execute_model_step](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/worker/worker.py#L90-L197) · [上一批事件等待与 drain](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/worker/worker.py#L266-L304) · [CPU DP group](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/engine/llm_engine.py#L308-L325) · [调度/worker 调用](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/engine/llm_engine.py#L889-L994) · [Prefill eager / H2D](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/worker/model_runner.py#L178-L207) · [拷贝流和事件](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/csrc/copy_streams.cpp#L95-L145) · [在途 token](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/csrc/engine/scheduler.hpp#L740-L781)。

`DEEPINFER_ZERO_OVERHEAD_SCHEDULING` 默认随引擎类型：`NORMAL` / `COMPLETION` 默认开启，独立 `PROMPT` 引擎默认关闭；环境变量可显式覆盖。不要从“这是 Prefill 成绩”反推纯 P 服务一定开启了 ZOS。[默认值](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/engine/engine_type.py#L15-L17) · [配置入口](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/engine/arg_utils.py#L48-L55)。

## 对照现有 MegaMoE trace

负载固定为 128K 输入、124K 缓存命中、4K 新算、输出 1 token，8×950DT。Level1 采集零基步骤 18–20，不把这三步纳入无 profiler 的吞吐比较。原图是 **rank 0 的第 18/19 步边界**：

- rank 0 第 18 步的长 Free 在 `scheduler.process_batch_result` 内，**上一批输出的 D2H 同步已经结束**。该段按 `Ascend Hardware` 合并工作区间后的空洞为 **5.78 ms**；第 19、20 步的对应单卡空洞为 **5.25、5.27 ms**。八卡同时空闲的最长段是 **4.36–4.62 ms（均值 4.48 ms）**，统计口径不同，不相加。
- 在第 19 步的 rank 0，`get_next_batch_to_run` 的 host 区间为 **7.43 ms**；进入 `run_batch` 后还有一次约 **1.15 ms** 的 `gloo:all_gather` host 区间。它们是 host span，不等于整段设备空闲；该 Gloo 调用还没有通过调用栈确认归属。
- 三步平均 **8.01 ms** 的八卡共同空闲发生在首个 MegaMoE 核之前，**不是** 8.01 ms 全在 forward 尚未启动时；该口径包含调度、输入准备和 forward 内的首个 MegaMoE 前段。另一侧最后一个 MegaMoE 核之后平均 **7.04 ms**；整步八卡共同空闲 **15.51 ms（7.51%）**，单卡平均 **24.86 ms（12.05%）**。

因此拆成两道题：**能否在第 N 批设备计算期间完成第 N+1 批的 CPU 准入与输入准备？已发出第 N+1 批 forward 后，第 N 批的 KV 提交/释放与结果处理还会不会挡住设备？** 目前只能确认后段大空洞落在 `process_batch_result`，尚未量出哪个子操作是主因。

## SGLang 已支持什么，还需要验证什么

- `event_loop_overlap` 已有“取下一批 → 提交 forward → 处理上一批 → 必要时采样”的顺序；存在提前处理上一批的分支（例如结果依赖、关闭 prefill 后 overlap 的配置），还保留 schedule/forward 两条流之间的共享读写保护。因此**是否真正重叠要看生效参数和 trace**，不能用“没传禁用参数”代替验证。[原生循环](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/managers/scheduler.py#L2278-L2371) · [读写 fence](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/managers/scheduler.py#L2217-L2234)
- 在无 offload 等常规条件下，SGLang 开 overlap 时，DP batch 同步通常选 CPU group，也存在选 device group 的条件。等待如果被覆盖就不是问题；如果实际挡在下一批 forward 前，要按调用链拆出来看，不能为消空闲直接跳过同步。[DP group 选择](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/managers/scheduler_components/dp_attn.py#L707-L763)
- 原项目的历史对照，10 步 **21,463.33 → 22,462.29（+4.65%）**；同一份记录按 19 步取数 **21,071.59 → 20,506.86（−2.68%）**。**原 10 步原生 overlap 窗口明确包含 drain**，不能说短窗口的增益来自漏算收尾；当时只在那段 10 步走 native overlap，其余步骤还走同步入口，19 步结果也不是 19 步连续 overlap 的单变量对照。不能据此认定这次跑长窗口必涨或必跌。

### 为什么离线压测不能只删 `--disable-overlap-schedule`

21K 便携包的 `pure-allgather/bench_meta_holdout.py`（`4k-repeat`）和 `bench_uniform_metadata.py`（`4k`）在启动 worker 前，把 `scheduler.dispatch_event_loop` 替换成自己的 `scheduler_loop`。它仍然调用真实的 SGLang Scheduler、模型和 KV 缓存；**换掉的是驱动批次的循环，不是模型执行**。简化顺序如下（省略 batch 状态更新、计时和校验）：

```python
for _ in range(num_steps):
    plan = scheduler.get_next_batch_to_run(...)
    batch = plan.batch_to_run
    result = scheduler.run_batch(batch)
    scheduler.process_batch_result(batch, result)
    scheduler.device_module.synchronize()
```

**每个 rank 都是第 N 批收尾并等本地 NPU 完成后，才开始准备第 N+1 批。** 这不意味着八卡轮流执行。红框里 token D2H 已经结束，CPU 仍在收尾，但下一批尚未提交：**串行顺序是收尾暴露成设备空泡的直接原因**，不是说步末的 `synchronize()` 调用本身就耗了 5.78 ms，也不代表开 overlap 必然消掉全部 Free。`--disable-overlap-schedule` 只是配置，删掉它不会把自定义循环换回去，反而会触发脚本对同步模式的检查。

因此需要让 **计时段真正走原生 `event_loop_overlap()`**：先提交下一批 forward，再处理上一批的结果；只在窗口末等尾批完成并计入 drain。保留同一模型、MegaMoE 实验内核、输入和逐步校验，才能只比较调度方式。启动与测量见 [内网 Agent 交接](agent-handoff.md)。

## 建议给专家确认的下一轮

1. 用**复现过的 21K MegaMoE 配方**做 A/B，不换专家内核、布局、输入或命中口径。预热后，同样的 **19 步连续窗口**比较同步 vs 原生 `event_loop_overlap`，两组计完最后一批和必要的设备 drain；先用无 profiler 吞吐与首 token 时延判定是否值得继续。
2. 再抓同一批间位置，标记 CPU `schedule_start/end`、`forward_submit`、`post_process` 和设备 kernel。用设备事件验证 `schedule(N+1)` 是否落在 `N` 的设备工作期间、`post_process(N)` 是否落在 `forward(N+1)` 期间。检查空洞是否消失、被挪到 Gloo/输入拷贝前面，或被 KV 读写 fence 截断；同时验证请求数、实际 124K 命中/4K 新算及同输入输出。
3. **先复用，不重写 Scheduler。** 如果原生 overlap 仍遮不住首段，再把确定不依赖上一步输出的 CPU 准备提前，优先核对 DP 元数据和 H2D；只在消费对应数据或复用 KV 页的位置保留必要等待。只有要跨同一请求的多个 Prefill chunk 时，才评估引入或改造在途账本。不要为吞吐跳过已经存在的 KV 释放、引用计数和尾批 drain。
