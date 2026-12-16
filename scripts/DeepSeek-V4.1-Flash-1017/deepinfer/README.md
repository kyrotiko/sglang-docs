# DeepInfer 4K prefill profiling 对照

## A5 无 profiler 的尾部 attention 对照

在原八卡 benchmark 容器的 `sglang-docs` 根目录运行以下命令。`--sglang` 指向要测的 SGLang checkout；默认使用 `$SGLANG_PATH` 或 `$HOME/repos/sglang-pr127`。三组都从同一个 checkout 启动，并在 `summary.json` 中记录提交和已追踪文件的改动指纹。

```bash
python3 -I scripts/DeepSeek-V4.1-Flash-1017/deepinfer/run_tail_attention_ab.py \
  --sglang "$HOME/repos/sglang-pr127"
```

脚本串行跑三组 4K breakable prefill。第一组将 128 行尾部交给 eager，第二组启用尾部图且保留 attention 断点，第三组将 attention 也收入尾部图。第三组使用外层 breakable 路径读取的 `SGLANG_OPT_DSV41_CAPTURE_TAIL_ATTENTION=1`。三组沿用原始日志的 Engram offload 和 DeepMegaMoE 配置，每卡 64 个请求，预热 20 步，计时 40 步。

回传最后打印的 `tail-attention-ab.tar.gz`。报告核对每卡实际计时步、外层图命中、DP0 稳态尾部日志和捕获段数。三个模式只有各一轮，几乎持平时可加 `--reverse` 反序复测。若某组回退，报告会记录命中情况并停止比较，原始日志保存在同一结果目录。若某组运行或校验失败，终端会显示该组日志末尾，回传包会附上该组完整日志。旧版产生的失败目录可直接用 `tar -czf failure.tar.gz -C <结果目录> summary.json <失败组名>.log` 打包。

三组完成后，可在同一份 SGLang checkout 上单独补测全 eager 基线。核对两份报告的 `source.commit` 和 `source.tracked_diff_sha256` 相同。该组关闭外层 prefill 图和内层尾部图，逐批验证 320 条 `npu graph: False`，吞吐可与 `eager-tail` 对照以隔离外层图的净效应。

```bash
python3 -I scripts/DeepSeek-V4.1-Flash-1017/deepinfer/run_tail_attention_ab.py \
  --sglang "$HOME/repos/sglang-pr127" --eager-only
```

### Engram 建池时报 `MallocFromHost` 或 `HalMemCreate ret:6`

在发生失败的同一容器内采集当前内存状态。脚本读取主机和 NUMA 内存、内存与大页 cgroup 限额、NPU 拓扑和可见进程占用。安装了 `mfcli` 时还会运行 `mfcli mem scan -m 2`，估算适合 2 MiB 分配的物理内存。回传末尾打印的 `.tar.gz`。快照反映采集时刻，worker 退出后已释放的内存也会记作可用。

```bash
bash scripts/DeepSeek-V4.1-Flash-1017/deepinfer/collect_engram_host_memory.sh
```

## Windows 离线汇总

在 Windows 的 `sglang-docs` 根目录运行。传入包含 `result.json`、`rank-*.json` 和 `profile/dp*` 的两次 benchmark 目录。

```bash
py -3 -I scripts/DeepSeek-V4.1-Flash-1017/deepinfer/compare_prefill_profiles.py \
  --graph "$HOME/Desktop/22800-4k-graph/20261205-173143" \
  --eager "$HOME/Desktop/24561-4k-nograph/20261205-173925" \
  --out prefill-4k-ab-v2.tar.gz
```

可用 `python -I` 替代 `py -3 -I`。脚本读 Ascend 已导出的 `trace_view.json` 和 `kernel_details.csv`，仅需 Python 3.9 及以上的标准库。回传 `.tar.gz` 即可，包内只有汇总 JSON。把 `--out` 改成 `.json` 文件名可直接输出 JSON。若 `issues` 提示找不到 NPU 执行记录，可先逐个核对 `profile/dp*` 下是否已有文本导出。

- `benchmark` 记录实际计时步数、吞吐和 workload 字段。`profile_token_rows` 来自各 rank 的 profiler 起始迭代号及采样步数，可与 `extend_cpu_spans_bs_tokens_ms` 核对。
- `pre_profile_timing` 按 `pre_profile_timing_columns` 给出采样前每批的完成间隔、距下一批 launch 的时间，以及下一批 launch 到本批完成的时间。Overlap scheduler 通常先 launch 下一批，再收上一批结果。若 `next_forward_iter` 等于 `profile_start_iter`，本批的完成间隔可能包含 profiler 启动时间。
- `runtime_api_count_ms` 的每项是调用次数和累计 CPU 时长。`aclmdlRIExecuteAsync` 表示某段 NPU 图发生 replay。在 `dsv41-perf-1202` 的 `951a9a6f11`，NPU 尾部小图从 breakable prefill 图的断点进入，外层图和尾部小图的 replay 都可能计入此处。用 `Prefill batch [...]` 的 `npu graph` 字段核对外层图，再用 `Prefill tail rows=...` 核对尾部小图。低级别 profiler 导出可能缺少 CANN API 或 Model ID。
- `communication_track_collective_count_ms` 按通信轨上的 HCCL 集合通信类型统计次数与累计毫秒数。Engram column exchange 走两次 AllToAll。若 eager 日志出现 `Engram Prefill column exchange selected`，可结合两组通信轨确认通信路径差异。
- `device` 以首个至末个 NPU 工作任务为窗口，对该 rank 的多流任务取时间并集。排除 NOTIFY、EVENT、MODEL_EXECUTE 和 MODEL_WAIT_COMPLETE，保留通信和拷贝。`model_control_task_sum_ms` 单列图控制事件的累计时长。空档含批内和批间间隔，`top_gap_neighbors` 给出前后任务名、空档次数和累计毫秒数。`longest_gaps` 给出最长的单次空档，每项依次为距首个设备任务的毫秒数、空档毫秒数、前后任务名。算子累计时间可能跨流重叠。
- `comparison` 给出图减 eager 的每步差值。仅比较采样步数、token 序列和设备计时来源一致的 DP rank。如果双方都提供同一个 workload 字段且值不同，报告会列出差异。报告中保留每组原有的分 rank 汇总。
